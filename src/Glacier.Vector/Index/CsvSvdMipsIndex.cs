namespace Glacier.Vector.Index;

using System;
using System.Buffers;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Vector.Clustering;
using Glacier.Vector.Compute;
using Glacier.Vector.Core;
using Glacier.Vector.Storage;

/// <summary>
/// Diagnostic telemetry for a single <see cref="CsvSvdMipsIndex"/> exact query.
/// </summary>
public readonly record struct CsvSvdSearchStats(
    int TotalVectors,
    int RowsEvaluated,
    int InitialCandidates,
    int SurvivorCandidates,
    bool UsedFullScanFallback,
    bool CertifiedExact,
    float KthExactScore,
    float MaxUnselectedUpperBound)
{
    public double PruningRatio => TotalVectors > 0
        ? 1.0 - (RowsEvaluated / (double)TotalVectors)
        : 0.0;
}

/// <summary>
/// Exact Cauchy-Schwarz Variance-Reduced SVD (CSV-SVD) Branch-and-Bound Maximum Inner Product Search (MIPS) index.
/// Adapted from Glacier.Engine <c>CsvSvdLmHead</c> (<c>csv_svd_lmhead.cpp</c> / <c>avx512_kernels.cpp</c>):
/// decomposes each vector into an r-dimensional SVD parallel component (quantized to INT8) plus a cluster-centered
/// FP16 orthogonal residual with ceiling-rounded FP16 residual norms (<c>rho_i</c>, <c>delta_i</c>) so Cauchy-Schwarz
/// upper bounds never round downward, mathematically certifying 100% exact top-k recall.
/// </summary>
public sealed unsafe class CsvSvdMipsIndex : IDisposable
{
    private readonly IVectorStorage _storage;
    private readonly InMemoryVectorStorage? _inMemoryStorage;
    private readonly bool _isZeroCopyStorage;
    private readonly List<string> _metadata;
    private readonly ReaderWriterLockSlim _rwLock = new(LockRecursionPolicy.SupportsRecursion);

    private readonly float[] _vr;              // [Rank * Dimensions] orthonormal rows
    private readonly sbyte[] _wTildeQ8;        // [Count * Rank] INT8 quantized W @ V_r^T
    private readonly float[] _wTildeScales;    // [Count] per-row INT8 scale
    private readonly Half[] _centroidsF16;     // [ClusterCount * Dimensions] FP16 orthogonal centroids
    private readonly ushort[] _clusterIds;     // [Count] assigned cluster ID
    private readonly Half[] _rhoF16;           // [Count] ceiling-rounded orthogonal residual norm ||W_perp - mu_c||_2
    private readonly Half[] _deltaF16;         // [Count] ceiling-rounded parallel quantization error norm

    private bool _disposed;
    private int _disposeFlag;

    public int Dimensions { get; }
    public int Count { get; }
    public int Rank { get; }
    public int ClusterCount { get; }
    public int InitialCandidateCount { get; }
    internal ReadOnlySpan<Half> CentroidsF16 => _centroidsF16;

    [ThreadStatic]
    private static SearchScratch? t_scratch;

    private sealed class SearchScratch
    {
        public float[]? HPar;
        public float[]? HPerp;
        public float[]? ClusterDots;
        public float[]? AllUpperBounds;
        public int[]? EvaluatedGen;
        public int Generation;
        public int[]? CandIds;
        public int[]? ExtraIds;
        public float[]? CandScores;
        public int[]? Histogram;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static SearchScratch GetScratch() => t_scratch ??= new SearchScratch();

    /// <summary>
    /// Builds an exact CSV-SVD Branch-and-Bound MIPS index over all vectors currently stored in <paramref name="storage"/>.
    /// </summary>
    public CsvSvdMipsIndex(
        IVectorStorage storage,
        int rank = 64,
        int clusterCount = 512,
        int initialCandidateCount = 1024,
        int svdPowerIterations = 2,
        int kmeansIterations = 5)
    {
        _storage = storage ?? throw new ArgumentNullException(nameof(storage));
        ArgumentOutOfRangeException.ThrowIfLessThan(rank, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(clusterCount, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(initialCandidateCount, 1);

        Dimensions = storage.Dimensions;
        Count = storage.Count;
        _inMemoryStorage = storage as InMemoryVectorStorage;
        _isZeroCopyStorage = storage is InMemoryVectorStorage;

        Rank = Math.Clamp(rank, 1, Dimensions);
        ClusterCount = Count > 0 ? Math.Clamp(clusterCount, 1, Math.Min(65535, Count)) : 1;
        InitialCandidateCount = Math.Max(1, initialCandidateCount);

        _metadata = new List<string>(Count);
        for (int i = 0; i < Count; i++) _metadata.Add(string.Empty);

        _vr = new float[checked((int)((long)Rank * Dimensions))];
        _wTildeQ8 = new sbyte[checked((int)((long)Math.Max(1, Count) * Rank))];
        _wTildeScales = new float[Math.Max(1, Count)];
        _centroidsF16 = new Half[checked((int)((long)ClusterCount * Dimensions))];
        _clusterIds = new ushort[Math.Max(1, Count)];
        _rhoF16 = new Half[Math.Max(1, Count)];
        _deltaF16 = new Half[Math.Max(1, Count)];

        if (Count > 0)
        {
            BuildIndex(svdPowerIterations, kmeansIterations);
        }
    }

    public void SetMetadata(int index, string metadata)
    {
        if ((uint)index >= (uint)Count)
            throw new ArgumentOutOfRangeException(nameof(index));
        _metadata[index] = metadata ?? string.Empty;
    }

    /// <summary>
    /// Rounds <paramref name="x"/> upward to the smallest IEEE-754 FP16 value <c>&gt;= x</c>
    /// so upper-bound residual norms never underestimate true norms.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Half Float32ToFloat16Ceil(float x)
    {
        if (x <= 0f) return (Half)0f;
        if (float.IsNaN(x) || x > 65504f) return Half.PositiveInfinity;

        Half h = (Half)x;
        if ((float)h < x)
        {
            ushort bits = BitConverter.HalfToUInt16Bits(h);
            if ((bits & 0x7FFFu) < 0x7C00u)
            {
                h = BitConverter.UInt16BitsToHalf((ushort)(bits + 1u));
            }
        }
        return h;
    }

    private void BuildIndex(int svdPowerIterations, int kmeansIterations)
    {
        int n = Count;
        int d = Dimensions;
        int r = Rank;
        int cCount = ClusterCount;

        // Materialize or access contiguous rows via helper
        int sampleCount = Math.Min(n, 4096);
        int[] sampleIndices = new int[sampleCount];
        for (int s = 0; s < sampleCount; s++)
        {
            sampleIndices[s] = (int)(((long)s * n) / sampleCount);
        }

        // 1. Randomized Subspace Iteration for orthonormal V_r [R, D]
        ComputeOrthonormalSubspace(sampleIndices, Math.Max(1, svdPowerIterations));

        // 2. Sample residuals for fast K-Means orthogonal clustering
        int kmSampleCount = Math.Min(n, Math.Max(cCount * 8, 4096));
        kmSampleCount = Math.Min(n, Math.Min(kmSampleCount, 12288));
        float[] kmResiduals = new float[checked((int)((long)kmSampleCount * d))];
        float[] kmResNormSq = new float[kmSampleCount];

        int parallelism = VectorConcurrency.GetEffectiveParallelism();
        Parallel.For(0, kmSampleCount, new ParallelOptions { MaxDegreeOfParallelism = parallelism }, s =>
        {
            int idx = (int)(((long)s * n) / kmSampleCount);
            Span<float> vecBuf = d <= 2048 ? stackalloc float[d] : new float[d];
            ReadOnlySpan<float> w = ReadVectorInto(idx, vecBuf);
            Span<float> res = kmResiduals.AsSpan(s * d, d);
            w.CopyTo(res);

            for (int j = 0; j < r; j++)
            {
                ReadOnlySpan<float> vj = _vr.AsSpan(j * d, d);
                float pj = DistanceKernels.DotProduct(vj, w);
                SubtractScaled(res, vj, pj);
            }
            kmResNormSq[s] = DistanceKernels.DotProduct(res, res);
        });

        // 3. K-Means on orthogonal residuals -> FP16 centroids
        float[] centroidsF32 = new float[checked((int)((long)cCount * d))];
        TrainResidualCentroids(kmResiduals, kmResNormSq, kmSampleCount, centroidsF32, Math.Max(1, kmeansIterations));

        float[] centroidNormSq = new float[cCount];
        for (int c = 0; c < cCount; c++)
        {
            int off = c * d;
            double norm2 = 0.0;
            for (int k = 0; k < d; k++)
            {
                Half h = (Half)centroidsF32[off + k];
                _centroidsF16[off + k] = h;
                float hf = (float)h;
                centroidsF32[off + k] = hf;
                norm2 += (double)hf * hf;
            }
            centroidNormSq[c] = (float)norm2;
        }

        // 4. Encode all N vectors: w_tilde_q8, cluster_id, ceiling-rounded delta_f16 & rho_f16
        double fp32SafetySlope = 4e-6 * Math.Sqrt(d);

        Parallel.For(0, n, new ParallelOptions { MaxDegreeOfParallelism = parallelism }, i =>
        {
            Span<float> vecBuf = d <= 2048 ? stackalloc float[d] : new float[d];
            Span<float> wPar = r <= 256 ? stackalloc float[r] : new float[r];
            Span<float> wPerp = d <= 2048 ? stackalloc float[d] : new float[d];

            ReadOnlySpan<float> w = ReadVectorInto(i, vecBuf);
            w.CopyTo(wPerp);

            double wNormSq = 0.0;
            for (int k = 0; k < d; k++) wNormSq += (double)w[k] * w[k];
            double wNorm = Math.Sqrt(wNormSq);
            double fp32Guard = fp32SafetySlope * wNorm + 1e-5;

            float amax = 0f;
            for (int j = 0; j < r; j++)
            {
                ReadOnlySpan<float> vj = _vr.AsSpan(j * d, d);
                float pj = DistanceKernels.DotProduct(vj, w);
                wPar[j] = pj;
                float ap = MathF.Abs(pj);
                if (ap > amax) amax = ap;
                SubtractScaled(wPerp, vj, pj);
            }

            float scale = amax > 0f ? (amax / 127f) : 0f;
            _wTildeScales[i] = scale;
            int qOff = i * r;
            double deltaSq = 0.0;
            for (int j = 0; j < r; j++)
            {
                int q = scale > 0f ? (int)MathF.Round(wPar[j] / scale) : 0;
                q = Math.Clamp(q, -127, 127);
                _wTildeQ8[qOff + j] = (sbyte)q;
                double diff = wPar[j] - (double)scale * q;
                deltaSq += diff * diff;
            }
            float delta = (float)(Math.Sqrt(deltaSq) + fp32Guard);
            _deltaF16[i] = Float32ToFloat16Ceil(delta);

            // Find nearest FP16 centroid to wPerp
            float wPerpNormSq = DistanceKernels.DotProduct(wPerp, wPerp);
            int bestC = 0;
            float bestDistSq = float.MaxValue;
            for (int c = 0; c < cCount; c++)
            {
                float dot = DistanceKernels.DotProduct(wPerp, centroidsF32.AsSpan(c * d, d));
                float distSq = wPerpNormSq + centroidNormSq[c] - 2.0f * dot;
                if (distSq < bestDistSq)
                {
                    bestDistSq = distSq;
                    bestC = c;
                }
            }
            _clusterIds[i] = (ushort)bestC;

            // Compute exact double-precision residual norm ||wPerp - decode_f16(centroid[bestC])||_2
            int cOff = bestC * d;
            double rhoSq = 0.0;
            for (int k = 0; k < d; k++)
            {
                double diff = (double)wPerp[k] - centroidsF32[cOff + k];
                rhoSq += diff * diff;
            }
            float rho = (float)(Math.Sqrt(rhoSq) + fp32Guard);
            _rhoF16[i] = Float32ToFloat16Ceil(rho);
        });
    }

    private void ComputeOrthonormalSubspace(int[] sampleIndices, int powerIterations)
    {
        int sCount = sampleIndices.Length;
        int d = Dimensions;
        int r = Rank;

        // Deterministic Rademacher initialization
        ulong rng = 0x9E3779B97F4A7C15UL;
        for (int j = 0; j < r; j++)
        {
            int off = j * d;
            for (int k = 0; k < d; k++)
            {
                rng ^= rng >> 12;
                rng ^= rng << 25;
                rng ^= rng >> 27;
                _vr[off + k] = ((rng & 1UL) == 0UL) ? 1.0f : -1.0f;
            }
        }
        OrthonormalizeRowsDouble(_vr, r, d);

        float[] y = new float[checked((int)((long)sCount * r))];
        float[] z = new float[checked((int)((long)r * d))];
        int parallelism = VectorConcurrency.GetEffectiveParallelism();

        for (int iter = 0; iter < powerIterations; iter++)
        {
            // Y = X_S * V_r^T  [sCount, r]
            Parallel.For(0, sCount, new ParallelOptions { MaxDegreeOfParallelism = parallelism }, s =>
            {
                Span<float> vecBuf = d <= 2048 ? stackalloc float[d] : new float[d];
                ReadOnlySpan<float> x = ReadVectorInto(sampleIndices[s], vecBuf);
                int yOff = s * r;
                for (int j = 0; j < r; j++)
                {
                    y[yOff + j] = DistanceKernels.DotProduct(x, _vr.AsSpan(j * d, d));
                }
            });

            // Z = Y^T * X_S  [r, d]
            Array.Clear(z, 0, z.Length);
            object[] rowLocks = new object[r];
            for (int j = 0; j < r; j++) rowLocks[j] = new object();

            Parallel.For(0, sCount, new ParallelOptions { MaxDegreeOfParallelism = parallelism },
                () => new float[r * d],
                (s, _, localZ) =>
                {
                    Span<float> vecBuf = d <= 2048 ? stackalloc float[d] : new float[d];
                    ReadOnlySpan<float> x = ReadVectorInto(sampleIndices[s], vecBuf);
                    int yOff = s * r;
                    for (int j = 0; j < r; j++)
                    {
                        float weight = y[yOff + j];
                        if (weight != 0f)
                        {
                            AddScaled(localZ.AsSpan(j * d, d), x, weight);
                        }
                    }
                    return localZ;
                },
                localZ =>
                {
                    for (int j = 0; j < r; j++)
                    {
                        lock (rowLocks[j])
                        {
                            AddScaled(z.AsSpan(j * d, d), localZ.AsSpan(j * d, d), 1.0f);
                        }
                    }
                });

            Array.Copy(z, _vr, z.Length);
            OrthonormalizeRowsDouble(_vr, r, d);
        }
    }

    private static void OrthonormalizeRowsDouble(float[] basis, int rows, int cols)
    {
        double[] rowBuf = new double[cols];
        double[] otherBuf = new double[cols];

        for (int i = 0; i < rows; i++)
        {
            int iOff = i * cols;
            for (int k = 0; k < cols; k++) rowBuf[k] = basis[iOff + k];

            // Two-pass Modified Gram-Schmidt for tight numerical orthogonality
            for (int pass = 0; pass < 2; pass++)
            {
                for (int prev = 0; prev < i; prev++)
                {
                    int pOff = prev * cols;
                    double dot = 0.0;
                    for (int k = 0; k < cols; k++)
                    {
                        double pv = basis[pOff + k];
                        otherBuf[k] = pv;
                        dot += rowBuf[k] * pv;
                    }
                    for (int k = 0; k < cols; k++)
                    {
                        rowBuf[k] -= dot * otherBuf[k];
                    }
                }
            }

            double normSq = 0.0;
            for (int k = 0; k < cols; k++) normSq += rowBuf[k] * rowBuf[k];
            double norm = Math.Sqrt(normSq);

            if (norm > 1e-12)
            {
                double inv = 1.0 / norm;
                for (int k = 0; k < cols; k++) basis[iOff + k] = (float)(rowBuf[k] * inv);
            }
            else
            {
                // Fallback canonical basis vector orthogonalized against previous rows
                Array.Clear(rowBuf, 0, cols);
                rowBuf[i % cols] = 1.0;
                for (int prev = 0; prev < i; prev++)
                {
                    int pOff = prev * cols;
                    double dot = 0.0;
                    for (int k = 0; k < cols; k++) dot += rowBuf[k] * basis[pOff + k];
                    for (int k = 0; k < cols; k++) rowBuf[k] -= dot * basis[pOff + k];
                }
                double n2 = 0.0;
                for (int k = 0; k < cols; k++) n2 += rowBuf[k] * rowBuf[k];
                double inv = n2 > 1e-24 ? 1.0 / Math.Sqrt(n2) : 0.0;
                for (int k = 0; k < cols; k++) basis[iOff + k] = (float)(rowBuf[k] * inv);
            }
        }
    }

    private void TrainResidualCentroids(float[] samples, float[] sampleNormSq, int sampleCount, float[] centroids, int iterations)
    {
        int d = Dimensions;
        int cCount = ClusterCount;

        // Route sufficiently populated residual slices through Meta e-means (eliminates empty-cluster
        // collapse and tightens Cauchy-Schwarz residual bounds rho_i while staying fast).
        if (sampleCount >= cCount * 4 && sampleCount >= 256 && cCount > 1)
        {
            double epochs = Math.Clamp(iterations * 0.5, 2.0, 3.0);
            EMeansResult res = EMeansClusterer.Fit(
                samples.AsSpan(0, checked((int)((long)sampleCount * d))),
                sampleCount,
                d,
                cCount,
                new EMeansOptions
                {
                    Epochs = epochs,
                    Seed = 1337,
                    RevivalInterval = 5,
                    DeadCountFraction = 0.05f,
                    ValidateFinite = false
                });
            res.Centroids.AsSpan().CopyTo(centroids);
            return;
        }

        int step = Math.Max(1, sampleCount / cCount);
        for (int c = 0; c < cCount; c++)
        {
            int srcIdx = (int)(((long)c * step) % sampleCount);
            Array.Copy(samples, srcIdx * d, centroids, c * d, d);
        }

        int[] assignments = new int[sampleCount];
        int[] counts = new int[cCount];
        float[] sums = new float[checked((int)((long)cCount * d))];
        float[] floatCounts = new float[cCount];
        float[] centroidNormSq = new float[cCount];
        int parallelism = VectorConcurrency.GetEffectiveParallelism();
        var rng = new Random(1337);

        for (int it = 0; it < iterations; it++)
        {
            for (int c = 0; c < cCount; c++)
            {
                centroidNormSq[c] = DistanceKernels.DotProduct(centroids.AsSpan(c * d, d), centroids.AsSpan(c * d, d));
            }

            Parallel.For(0, sampleCount, new ParallelOptions { MaxDegreeOfParallelism = parallelism }, s =>
            {
                ReadOnlySpan<float> x = samples.AsSpan(s * d, d);
                float xNormSq = sampleNormSq[s];
                int bestC = 0;
                float bestDistSq = float.MaxValue;
                for (int c = 0; c < cCount; c++)
                {
                    float dot = DistanceKernels.DotProduct(x, centroids.AsSpan(c * d, d));
                    float distSq = xNormSq + centroidNormSq[c] - 2.0f * dot;
                    if (distSq < bestDistSq)
                    {
                        bestDistSq = distSq;
                        bestC = c;
                    }
                }
                assignments[s] = bestC;
            });

            // Accumulate into separate sums buffer so empty clusters never collapse to the zero vector
            Array.Clear(sums, 0, sums.Length);
            Array.Clear(counts, 0, counts.Length);
            for (int s = 0; s < sampleCount; s++)
            {
                int c = assignments[s];
                counts[c]++;
                AddScaled(sums.AsSpan(c * d, d), samples.AsSpan(s * d, d), 1.0f);
            }
            for (int c = 0; c < cCount; c++)
            {
                floatCounts[c] = counts[c];
                if (counts[c] > 0)
                {
                    float inv = 1.0f / counts[c];
                    Span<float> dst = centroids.AsSpan(c * d, d);
                    ReadOnlySpan<float> src = sums.AsSpan(c * d, d);
                    for (int k = 0; k < d; k++) dst[k] = src[k] * inv;
                }
            }

            if (cCount > 1)
            {
                EMeansClusterer.ReviveDeadClusters(centroids, sums, floatCounts, cCount, d, deadCountFraction: 0.0f, rng);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private ReadOnlySpan<float> ReadVectorInto(int index, Span<float> scratch)
    {
        if (_isZeroCopyStorage)
        {
            return _storage.GetVector(index);
        }
        _storage.ReadVector(index, scratch);
        return scratch;
    }

    /// <summary>
    /// Performs 100% exact top-k Maximum Inner Product Search using CSV-SVD Cauchy-Schwarz Branch-and-Bound pruning.
    /// </summary>
    public SearchResult[] Search(ReadOnlySpan<float> query, int topK = 10)
    {
        return Search(query, topK, out _);
    }

    /// <summary>
    /// Performs 100% exact top-k Maximum Inner Product Search and returns pruning/certification diagnostics.
    /// </summary>
    public SearchResult[] Search(ReadOnlySpan<float> query, int topK, out CsvSvdSearchStats stats)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        if (query.Length != Dimensions)
            throw new ArgumentException($"Expected query dimension {Dimensions}, got {query.Length}.", nameof(query));

        if (topK <= 0 || Count == 0)
        {
            stats = new CsvSvdSearchStats(Count, 0, 0, 0, false, true, float.NegativeInfinity, float.NegativeInfinity);
            return Array.Empty<SearchResult>();
        }

        int kEff = Math.Min(topK, Count);
        var results = new SearchResult[kEff];
        int written = SearchCore(query, results.AsSpan(), out stats);
        if (written < results.Length) Array.Resize(ref results, written);
        return results;
    }

    /// <summary>
    /// Zero-allocation exact top-k Maximum Inner Product Search writing results into <paramref name="destination"/>.
    /// </summary>
    public int Search(ReadOnlySpan<float> query, Span<SearchResult> destination)
    {
        return Search(query, destination, out _);
    }

    /// <summary>
    /// Zero-allocation exact top-k Maximum Inner Product Search writing results into <paramref name="destination"/>.
    /// </summary>
    public int Search(ReadOnlySpan<float> query, Span<SearchResult> destination, out CsvSvdSearchStats stats)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        if (query.Length != Dimensions)
            throw new ArgumentException($"Expected query dimension {Dimensions}, got {query.Length}.", nameof(query));

        if (destination.IsEmpty || Count == 0)
        {
            stats = new CsvSvdSearchStats(Count, 0, 0, 0, false, true, float.NegativeInfinity, float.NegativeInfinity);
            return 0;
        }

        return SearchCore(query, destination, out stats);
    }

    private void EnterReadLockSafe()
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        try { _rwLock.EnterReadLock(); }
        catch (ObjectDisposedException) { throw new ObjectDisposedException(nameof(CsvSvdMipsIndex)); }
        if (_disposed)
        {
            _rwLock.ExitReadLock();
            throw new ObjectDisposedException(nameof(CsvSvdMipsIndex));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private int SearchCore(ReadOnlySpan<float> query, Span<SearchResult> destination, out CsvSvdSearchStats stats)
    {
        EnterReadLockSafe();
        try
        {
            int n = Count;
            int d = Dimensions;
            int r = Rank;
            int cCount = ClusterCount;
            int topK = Math.Min(destination.Length, n);

            var sc = GetScratch();
            int initialM = Math.Min(n, Math.Max(topK * 4, InitialCandidateCount));
        EnsureScratchCapacity(sc, n, d, r, cCount, initialM);
            int gen = ++sc.Generation;
            if (gen == int.MaxValue)
            {
                Array.Clear(sc.EvaluatedGen!, 0, n);
                gen = sc.Generation = 1;
            }

            float[] hPar = sc.HPar!;
            float[] hPerp = sc.HPerp!;
            float[] clusterDots = sc.ClusterDots!;
            float[] allUbs = sc.AllUpperBounds!;
            int[] evalGen = sc.EvaluatedGen!;

            // Step 1: Project h_par = V_r @ h and reconstruct h_perp = h - V_r^T @ h_par
            query.CopyTo(hPerp.AsSpan(0, d));
            for (int j = 0; j < r; j++)
            {
                ReadOnlySpan<float> vj = _vr.AsSpan(j * d, d);
                float pj = DistanceKernels.DotProduct(vj, query);
                hPar[j] = pj;
                SubtractScaled(hPerp.AsSpan(0, d), vj, pj);
            }

            float normHPar = MathF.Sqrt(MathF.Max(0f, DistanceKernels.DotProduct(hPar.AsSpan(0, r), hPar.AsSpan(0, r))));
            float normHPerp = MathF.Sqrt(MathF.Max(0f, DistanceKernels.DotProduct(hPerp.AsSpan(0, d), hPerp.AsSpan(0, d))));

            int parallelism = VectorConcurrency.GetEffectiveParallelism();

            // Step 2: Cluster centroid dots [C] and exact per-vector upper bounds [N]
            ComputeClusterDots(clusterDots, hPerp, d, cCount, parallelism);
            ComputeAllUpperBounds(hPar, clusterDots, normHPar, normHPerp, allUbs, n, r, parallelism);

            // Step 3: Select initial top-M candidates by upper bound (histogram pre-filter + min-heap)
            int[] candIds = sc.CandIds!;
            int nInit = SelectTopMCandidates(allUbs, n, initialM, candIds, sc.Histogram!);

            // Step 4: Evaluate exact dot products on initial M candidates in parallel
            float[] candScores = sc.CandScores!;
            EvaluateExactBatch(query, candIds, nInit, candScores, evalGen, gen, parallelism);

            var topHeap = new PriorityQueue<int, float>(topK + 1);
            float kthScore = float.NegativeInfinity;
            for (int m = 0; m < nInit; m++)
            {
                int id = candIds[m];
                float score = candScores[m];
                if (topHeap.Count < topK)
                {
                    topHeap.Enqueue(id, score);
                    if (topHeap.Count == topK) topHeap.TryPeek(out _, out kthScore);
                }
                else if (score > kthScore)
                {
                    topHeap.Dequeue();
                    topHeap.Enqueue(id, score);
                    topHeap.TryPeek(out _, out kthScore);
                }
            }

            // Step 5: Exact mathematical certification check!
            float maxUnselUb = float.NegativeInfinity;
            int[] extraIds = sc.ExtraIds!;
            int survivorCount = 0;
            bool needFullFallback = false;
            int bailoutLimit = Math.Max(8192, n >> 3);

            for (int i = 0; i < n; i++)
            {
                if (evalGen[i] == gen) continue;
                float u = allUbs[i];
                if (u > maxUnselUb) maxUnselUb = u;
                if (u > kthScore)
                {
                    if (survivorCount < bailoutLimit)
                    {
                        extraIds[survivorCount++] = i;
                    }
                    else
                    {
                        needFullFallback = true;
                        break;
                    }
                }
            }

            int rowsEvaluated = nInit;
            bool usedFullFallback = false;

            if (survivorCount > 0 && !needFullFallback)
            {
                // Branch-and-Bound survivor verification: evaluate only unevaluated rows with ub > kthScore
                EvaluateExactBatch(query, extraIds, survivorCount, candScores, evalGen, gen, parallelism);
                rowsEvaluated += survivorCount;

                for (int s = 0; s < survivorCount; s++)
                {
                    int id = extraIds[s];
                    float score = candScores[s];
                    if (score > kthScore)
                    {
                        topHeap.Dequeue();
                        topHeap.Enqueue(id, score);
                        topHeap.TryPeek(out _, out kthScore);
                    }
                }
            }
            else if (needFullFallback)
            {
                // Guaranteed exact fallback when query cannot prune >87.5% (e.g. unclustered/isotropic vector)
                usedFullFallback = true;
                rowsEvaluated = n;
                EvaluateRemainingExactParallel(query, n, evalGen, gen, topK, topHeap, parallelism);
                topHeap.TryPeek(out _, out kthScore);
            }

            int outCount = topHeap.Count;
            int metaCount = _metadata.Count;
            for (int i = outCount - 1; i >= 0; i--)
            {
                topHeap.TryDequeue(out int id, out float score);
                string meta = id < metaCount ? _metadata[id] : string.Empty;
                destination[i] = new SearchResult(id, score, meta);
            }

            stats = new CsvSvdSearchStats(
                TotalVectors: n,
                RowsEvaluated: rowsEvaluated,
                InitialCandidates: nInit,
                SurvivorCandidates: survivorCount,
                UsedFullScanFallback: usedFullFallback,
                CertifiedExact: true,
                KthExactScore: kthScore,
                MaxUnselectedUpperBound: maxUnselUb);

            return outCount;
        }
        finally
        {
            _rwLock.ExitReadLock();
        }
    }

    private void ComputeClusterDots(float[] clusterDots, float[] hPerp, int d, int cCount, int parallelism)
    {
        fixed (Half* pCentroids = _centroidsF16)
        fixed (float* pHPerp = hPerp)
        fixed (float* pCDots = clusterDots)
        {
            IntPtr centPtr = (IntPtr)pCentroids;
            IntPtr hpPtr = (IntPtr)pHPerp;
            IntPtr cdPtr = (IntPtr)pCDots;

            if (cCount >= 128 && parallelism > 1)
            {
                Parallel.For(0, cCount, new ParallelOptions { MaxDegreeOfParallelism = parallelism }, c =>
                {
                    ((float*)cdPtr)[c] = DotF16F32((Half*)centPtr + (nint)c * d, (float*)hpPtr, d);
                });
            }
            else
            {
                for (int c = 0; c < cCount; c++)
                {
                    pCDots[c] = DotF16F32(pCentroids + (nint)c * d, pHPerp, d);
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void ComputeAllUpperBounds(
        float[] hPar,
        float[] clusterDots,
        float normHPar,
        float normHPerp,
        float[] allUbs,
        int n,
        int r,
        int parallelism)
    {
        fixed (float* pHPar = hPar)
        fixed (float* pCDots = clusterDots)
        fixed (sbyte* pWQ8 = _wTildeQ8)
        fixed (float* pWSc = _wTildeScales)
        fixed (ushort* pCId = _clusterIds)
        fixed (Half* pRho = _rhoF16)
        fixed (Half* pDelta = _deltaF16)
        fixed (float* pUbs = allUbs)
        {
            IntPtr hpPtr = (IntPtr)pHPar;
            IntPtr cdPtr = (IntPtr)pCDots;
            IntPtr wqPtr = (IntPtr)pWQ8;
            IntPtr wsPtr = (IntPtr)pWSc;
            IntPtr cidPtr = (IntPtr)pCId;
            IntPtr rhoPtr = (IntPtr)pRho;
            IntPtr deltaPtr = (IntPtr)pDelta;
            IntPtr ubPtr = (IntPtr)pUbs;

            int numChunks = (n >= 4096 && parallelism > 1) ? Math.Min(parallelism, (n + 1023) / 1024) : 1;
            int chunkSize = (n + numChunks - 1) / numChunks;

            if (numChunks == 1)
            {
                ComputeUpperBoundRange(0, n, r, normHPar, normHPerp,
                    (float*)hpPtr, (float*)cdPtr, (sbyte*)wqPtr, (float*)wsPtr,
                    (ushort*)cidPtr, (Half*)rhoPtr, (Half*)deltaPtr, (float*)ubPtr);
            }
            else
            {
                Parallel.For(0, numChunks, new ParallelOptions { MaxDegreeOfParallelism = numChunks }, t =>
                {
                    int start = t * chunkSize;
                    int end = Math.Min(start + chunkSize, n);
                    if (start < end)
                    {
                        ComputeUpperBoundRange(start, end, r, normHPar, normHPerp,
                            (float*)hpPtr, (float*)cdPtr, (sbyte*)wqPtr, (float*)wsPtr,
                            (ushort*)cidPtr, (Half*)rhoPtr, (Half*)deltaPtr, (float*)ubPtr);
                    }
                });
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ComputeUpperBoundRange(
        int start,
        int end,
        int r,
        float normHPar,
        float normHPerp,
        float* hPar,
        float* clusterDots,
        sbyte* wTildeQ8,
        float* wTildeScales,
        ushort* clusterIds,
        Half* rhoF16,
        Half* deltaF16,
        float* allUbs)
    {
        ushort* rhoBits = (ushort*)rhoF16;
        ushort* deltaBits = (ushort*)deltaF16;
        fixed (float* lut = s_f16ToF32Lut)
        {
            if (r == 64 && Avx512F.IsSupported)
            {
                Vector512<float> hp0 = Vector512.Load(hPar);
                Vector512<float> hp1 = Vector512.Load(hPar + 16);
                Vector512<float> hp2 = Vector512.Load(hPar + 32);
                Vector512<float> hp3 = Vector512.Load(hPar + 48);

                for (int i = start; i < end; i++)
                {
                    sbyte* wRow = wTildeQ8 + (nint)i * 64;
                    var w0 = Avx512F.ConvertToVector512Single(Avx512F.ConvertToVector512Int32(Vector128.Load(wRow)));
                    var w1 = Avx512F.ConvertToVector512Single(Avx512F.ConvertToVector512Int32(Vector128.Load(wRow + 16)));
                    var w2 = Avx512F.ConvertToVector512Single(Avx512F.ConvertToVector512Int32(Vector128.Load(wRow + 32)));
                    var w3 = Avx512F.ConvertToVector512Single(Avx512F.ConvertToVector512Int32(Vector128.Load(wRow + 48)));

                    var acc = Vector512.Multiply(w0, hp0);
                    acc = Avx512F.FusedMultiplyAdd(w1, hp1, acc);
                    acc = Avx512F.FusedMultiplyAdd(w2, hp2, acc);
                    acc = Avx512F.FusedMultiplyAdd(w3, hp3, acc);

                    float parDot = Vector512.Sum(acc) * wTildeScales[i];
                    float cDot = clusterDots[clusterIds[i]];
                    float rem = lut[rhoBits[i]] * normHPerp + lut[deltaBits[i]] * normHPar;
                    allUbs[i] = parDot + cDot + rem;
                }
                return;
            }

            if (r == 48 && Avx512F.IsSupported)
            {
                Vector512<float> hp0 = Vector512.Load(hPar);
                Vector512<float> hp1 = Vector512.Load(hPar + 16);
                Vector512<float> hp2 = Vector512.Load(hPar + 32);

                for (int i = start; i < end; i++)
                {
                    sbyte* wRow = wTildeQ8 + (nint)i * 48;
                    var w0 = Avx512F.ConvertToVector512Single(Avx512F.ConvertToVector512Int32(Vector128.Load(wRow)));
                    var w1 = Avx512F.ConvertToVector512Single(Avx512F.ConvertToVector512Int32(Vector128.Load(wRow + 16)));
                    var w2 = Avx512F.ConvertToVector512Single(Avx512F.ConvertToVector512Int32(Vector128.Load(wRow + 32)));

                    var acc = Vector512.Multiply(w0, hp0);
                    acc = Avx512F.FusedMultiplyAdd(w1, hp1, acc);
                    acc = Avx512F.FusedMultiplyAdd(w2, hp2, acc);

                    float parDot = Vector512.Sum(acc) * wTildeScales[i];
                    float cDot = clusterDots[clusterIds[i]];
                    float rem = lut[rhoBits[i]] * normHPerp + lut[deltaBits[i]] * normHPar;
                    allUbs[i] = parDot + cDot + rem;
                }
                return;
            }

            for (int i = start; i < end; i++)
            {
                sbyte* wRow = wTildeQ8 + (nint)i * r;
                float parDot = DotInt8Float(wRow, hPar, r) * wTildeScales[i];
                float cDot = clusterDots[clusterIds[i]];
                float rem = lut[rhoBits[i]] * normHPerp + lut[deltaBits[i]] * normHPar;
                allUbs[i] = parDot + cDot + rem;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static int SelectTopMCandidates(float[] allUbs, int n, int topM, int[] outCandIds, int[] hist)
    {
        if (topM >= n)
        {
            for (int i = 0; i < n; i++) outCandIds[i] = i;
            return n;
        }

        // Find max_ub via SIMD
        float maxUb = float.NegativeInfinity;
        fixed (float* pUbs = allUbs)
        {
            int i = 0;
            if (Avx512F.IsSupported && n >= 16)
            {
                var vmax = Vector512.Create(float.NegativeInfinity);
                for (; i <= n - 16; i += 16) vmax = Avx512F.Max(vmax, Vector512.Load(pUbs + i));
                for (int lane = 0; lane < 16; lane++)
                {
                    float v = vmax.GetElement(lane);
                    if (v > maxUb) maxUb = v;
                }
            }
            for (; i < n; i++)
            {
                float v = pUbs[i];
                if (v > maxUb) maxUb = v;
            }
        }

        // 256-bin histogram filter matching Strix csv_svd_select_candidates
        const int NBins = 256;
        const float Span = 32.0f;
        float loEdge = maxUb - Span;
        float invBin = (NBins - 1) / Span;
        Array.Clear(hist, 0, NBins + 1);

        fixed (float* pUbs = allUbs)
        {
            for (int i = 0; i < n; i++)
            {
                float u = pUbs[i];
                int bin = u <= loEdge ? 0 : (int)((u - loEdge) * invBin) + 1;
                if (bin > NBins) bin = NBins;
                hist[bin]++;
            }
        }

        int cum = 0;
        int cutBin = NBins;
        for (int b = NBins; b >= 1; b--)
        {
            cum += hist[b];
            cutBin = b;
            if (cum >= topM) break;
        }

        var heap = new PriorityQueue<int, float>(topM + 1);
        float minHeapUb = float.NegativeInfinity;

        if (cum >= topM && cutBin >= 1)
        {
            float thresh = loEdge + (cutBin - 1) / invBin;
            fixed (float* pUbs = allUbs)
            {
                for (int i = 0; i < n; i++)
                {
                    float u = pUbs[i];
                    if (u < thresh) continue;
                    if (heap.Count < topM)
                    {
                        heap.Enqueue(i, u);
                        if (heap.Count == topM) heap.TryPeek(out _, out minHeapUb);
                    }
                    else if (u > minHeapUb)
                    {
                        heap.Dequeue();
                        heap.Enqueue(i, u);
                        heap.TryPeek(out _, out minHeapUb);
                    }
                }
            }
        }
        else
        {
            fixed (float* pUbs = allUbs)
            {
                for (int i = 0; i < n; i++)
                {
                    float u = pUbs[i];
                    if (heap.Count < topM)
                    {
                        heap.Enqueue(i, u);
                        if (heap.Count == topM) heap.TryPeek(out _, out minHeapUb);
                    }
                    else if (u > minHeapUb)
                    {
                        heap.Dequeue();
                        heap.Enqueue(i, u);
                        heap.TryPeek(out _, out minHeapUb);
                    }
                }
            }
        }

        int count = heap.Count;
        for (int k = count - 1; k >= 0; k--)
        {
            heap.TryDequeue(out int id, out _);
            outCandIds[k] = id;
        }
        return count;
    }

    private void EvaluateExactBatch(
        ReadOnlySpan<float> query,
        int[] candIds,
        int count,
        float[] outScores,
        int[] evalGen,
        int gen,
        int parallelism)
    {
        for (int i = 0; i < count; i++) evalGen[candIds[i]] = gen;

        int dims = Dimensions;
        fixed (float* pQuery = query)
        {
            IntPtr queryPtr = (IntPtr)pQuery;
            if (_inMemoryStorage != null && _inMemoryStorage.TryGetSingleChunkArray(out float[]? chunkArr, out int chunkCount) && chunkArr != null)
            {
                fixed (float* pChunk = chunkArr)
                {
                    IntPtr chunkPtr = (IntPtr)pChunk;
                    if (count >= 256 && parallelism > 1)
                    {
                        Parallel.For(0, count, new ParallelOptions { MaxDegreeOfParallelism = parallelism }, i =>
                        {
                            int id = candIds[i];
                            outScores[i] = DistanceKernels.DotProduct(
                                new ReadOnlySpan<float>((float*)queryPtr, dims),
                                new ReadOnlySpan<float>((float*)chunkPtr + (nint)id * dims, dims));
                        });
                    }
                    else
                    {
                        var qSpan = new ReadOnlySpan<float>(pQuery, dims);
                        for (int i = 0; i < count; i++)
                        {
                            int id = candIds[i];
                            outScores[i] = DistanceKernels.DotProduct(qSpan, new ReadOnlySpan<float>(pChunk + (nint)id * dims, dims));
                        }
                    }
                }
                return;
            }

            if (_isZeroCopyStorage && count >= 256 && parallelism > 1)
            {
                Parallel.For(0, count, new ParallelOptions { MaxDegreeOfParallelism = parallelism }, i =>
                {
                    int id = candIds[i];
                    outScores[i] = DistanceKernels.DotProduct(
                        new ReadOnlySpan<float>((float*)queryPtr, dims),
                        _storage.GetVector(id));
                });
            }
            else
            {
                float[]? buf = _isZeroCopyStorage ? null : ArrayPool<float>.Shared.Rent(dims);
                try
                {
                    Span<float> scratch = buf != null ? buf.AsSpan(0, dims) : default;
                    for (int i = 0; i < count; i++)
                    {
                        int id = candIds[i];
                        ReadOnlySpan<float> w = ReadVectorInto(id, scratch);
                        outScores[i] = DistanceKernels.DotProduct(query, w);
                    }
                }
                finally
                {
                    if (buf != null) ArrayPool<float>.Shared.Return(buf);
                }
            }
        }
    }

    private void EvaluateRemainingExactParallel(
        ReadOnlySpan<float> query,
        int n,
        int[] evalGen,
        int gen,
        int topK,
        PriorityQueue<int, float> topHeap,
        int parallelism)
    {
        int dims = Dimensions;
        int numChunks = Math.Min(parallelism, Math.Max(1, n / 1024));
        int chunkSize = (n + numChunks - 1) / numChunks;
        var localHeaps = new (int Id, float Score)[numChunks][];

        fixed (float* pQuery = query)
        {
            IntPtr queryPtr = (IntPtr)pQuery;
            if (_inMemoryStorage != null && _inMemoryStorage.TryGetSingleChunkArray(out float[]? chunkArr, out int chunkCount) && chunkArr != null)
            {
                fixed (float* pChunk = chunkArr)
                {
                    IntPtr chunkPtr = (IntPtr)pChunk;
                    Parallel.For(0, numChunks, new ParallelOptions { MaxDegreeOfParallelism = numChunks }, t =>
                    {
                        int start = t * chunkSize;
                        int end = Math.Min(start + chunkSize, n);
                        var qSpan = new ReadOnlySpan<float>((float*)queryPtr, dims);
                        var lh = new PriorityQueue<int, float>(topK + 1);
                        float lMin = float.NegativeInfinity;
                        for (int i = start; i < end; i++)
                        {
                            if (evalGen[i] == gen) continue;
                            float s = DistanceKernels.DotProduct(qSpan, new ReadOnlySpan<float>((float*)chunkPtr + (nint)i * dims, dims));
                            if (lh.Count < topK)
                            {
                                lh.Enqueue(i, s);
                                if (lh.Count == topK) lh.TryPeek(out _, out lMin);
                            }
                            else if (s > lMin)
                            {
                                lh.Dequeue();
                                lh.Enqueue(i, s);
                                lh.TryPeek(out _, out lMin);
                            }
                        }
                        var arr = new (int Id, float Score)[lh.Count];
                        for (int k = arr.Length - 1; k >= 0; k--)
                        {
                            lh.TryDequeue(out int id, out float score);
                            arr[k] = (id, score);
                        }
                        localHeaps[t] = arr;
                    });
                }
            }
            else
            {
                Parallel.For(0, numChunks, new ParallelOptions { MaxDegreeOfParallelism = numChunks }, t =>
                {
                    int start = t * chunkSize;
                    int end = Math.Min(start + chunkSize, n);
                    var qSpan = new ReadOnlySpan<float>((float*)queryPtr, dims);
                    var lh = new PriorityQueue<int, float>(topK + 1);
                    float lMin = float.NegativeInfinity;
                    float[]? buf = _isZeroCopyStorage ? null : ArrayPool<float>.Shared.Rent(dims);
                    try
                    {
                        Span<float> scratch = buf != null ? buf.AsSpan(0, dims) : default;
                        for (int i = start; i < end; i++)
                        {
                            if (evalGen[i] == gen) continue;
                            ReadOnlySpan<float> w = ReadVectorInto(i, scratch);
                            float s = DistanceKernels.DotProduct(qSpan, w);
                            if (lh.Count < topK)
                            {
                                lh.Enqueue(i, s);
                                if (lh.Count == topK) lh.TryPeek(out _, out lMin);
                            }
                            else if (s > lMin)
                            {
                                lh.Dequeue();
                                lh.Enqueue(i, s);
                                lh.TryPeek(out _, out lMin);
                            }
                        }
                    }
                    finally
                    {
                        if (buf != null) ArrayPool<float>.Shared.Return(buf);
                    }
                    var arr = new (int Id, float Score)[lh.Count];
                    for (int k = arr.Length - 1; k >= 0; k--)
                    {
                        lh.TryDequeue(out int id, out float score);
                        arr[k] = (id, score);
                    }
                    localHeaps[t] = arr;
                });
            }
        }

        float globalMin = float.NegativeInfinity;
        if (topHeap.Count == topK) topHeap.TryPeek(out _, out globalMin);

        for (int t = 0; t < numChunks; t++)
        {
            var arr = localHeaps[t];
            if (arr == null) continue;
            for (int j = 0; j < arr.Length; j++)
            {
                var (id, s) = arr[j];
                if (topHeap.Count < topK)
                {
                    topHeap.Enqueue(id, s);
                    if (topHeap.Count == topK) topHeap.TryPeek(out _, out globalMin);
                }
                else if (s > globalMin)
                {
                    topHeap.Dequeue();
                    topHeap.Enqueue(id, s);
                    topHeap.TryPeek(out _, out globalMin);
                }
            }
        }
    }

    private static readonly float[] s_f16ToF32Lut = BuildF16ToF32Lut();

    private static float[] BuildF16ToF32Lut()
    {
        var lut = new float[65536];
        for (int i = 0; i < 65536; i++)
        {
            lut[i] = (float)BitConverter.UInt16BitsToHalf((ushort)i);
        }
        return lut;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float DotF16F32(Half* a, float* b, int length)
    {
        ushort* u = (ushort*)a;
        int i = 0;
        float sum0 = 0f, sum1 = 0f, sum2 = 0f, sum3 = 0f;
        fixed (float* lut = s_f16ToF32Lut)
        {
            for (; i <= length - 4; i += 4)
            {
                sum0 += lut[u[i]] * b[i];
                sum1 += lut[u[i + 1]] * b[i + 1];
                sum2 += lut[u[i + 2]] * b[i + 2];
                sum3 += lut[u[i + 3]] * b[i + 3];
            }
            float sum = (sum0 + sum1) + (sum2 + sum3);
            for (; i < length; i++)
            {
                sum += lut[u[i]] * b[i];
            }
            return sum;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float DotInt8Float(sbyte* a, float* b, int length)
    {
        int i = 0;
        float sum = 0f;

        if (Avx512F.IsSupported && length >= 16)
        {
            var acc = Vector512<float>.Zero;
            for (; i <= length - 16; i += 16)
            {
                var wf = Avx512F.ConvertToVector512Single(Avx512F.ConvertToVector512Int32(Vector128.Load(a + i)));
                acc = Avx512F.FusedMultiplyAdd(wf, Vector512.Load(b + i), acc);
            }
            sum += Vector512.Sum(acc);
        }
        else if (Avx2.IsSupported && length >= 8)
        {
            var acc = Vector256<float>.Zero;
            for (; i <= length - 8; i += 8)
            {
                var wf = Avx2.ConvertToVector256Single(Avx2.ConvertToVector256Int32(Vector128.CreateScalarUnsafe(*(long*)(a + i)).AsSByte()));
                acc = Fma.IsSupported
                    ? Fma.MultiplyAdd(wf, Vector256.Load(b + i), acc)
                    : Vector256.Add(acc, Vector256.Multiply(wf, Vector256.Load(b + i)));
            }
            sum += Vector256.Sum(acc);
        }

        for (; i < length; i++)
        {
            sum += a[i] * b[i];
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void SubtractScaled(Span<float> dst, ReadOnlySpan<float> src, float scale)
    {
        int n = dst.Length;
        fixed (float* pDst = dst)
        fixed (float* pSrc = src)
        {
            int i = 0;
            if (Avx512F.IsSupported && n >= 16)
            {
                var vs = Vector512.Create(-scale);
                for (; i <= n - 16; i += 16)
                {
                    var d = Vector512.Load(pDst + i);
                    var s = Vector512.Load(pSrc + i);
                    Vector512.Store(Avx512F.FusedMultiplyAdd(vs, s, d), pDst + i);
                }
            }
            else if (Avx2.IsSupported && Fma.IsSupported && n >= 8)
            {
                var vs = Vector256.Create(-scale);
                for (; i <= n - 8; i += 8)
                {
                    var d = Vector256.Load(pDst + i);
                    var s = Vector256.Load(pSrc + i);
                    Vector256.Store(Fma.MultiplyAdd(vs, s, d), pDst + i);
                }
            }
            for (; i < n; i++) pDst[i] -= scale * pSrc[i];
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void AddScaled(Span<float> dst, ReadOnlySpan<float> src, float scale)
    {
        int n = dst.Length;
        fixed (float* pDst = dst)
        fixed (float* pSrc = src)
        {
            int i = 0;
            if (Avx512F.IsSupported && n >= 16)
            {
                var vs = Vector512.Create(scale);
                for (; i <= n - 16; i += 16)
                {
                    var d = Vector512.Load(pDst + i);
                    var s = Vector512.Load(pSrc + i);
                    Vector512.Store(Avx512F.FusedMultiplyAdd(vs, s, d), pDst + i);
                }
            }
            else if (Avx2.IsSupported && Fma.IsSupported && n >= 8)
            {
                var vs = Vector256.Create(scale);
                for (; i <= n - 8; i += 8)
                {
                    var d = Vector256.Load(pDst + i);
                    var s = Vector256.Load(pSrc + i);
                    Vector256.Store(Fma.MultiplyAdd(vs, s, d), pDst + i);
                }
            }
            for (; i < n; i++) pDst[i] += scale * pSrc[i];
        }
    }

    private static void EnsureScratchCapacity(SearchScratch sc, int n, int d, int r, int cCount, int initialM)
    {
        if (sc.HPar == null || sc.HPar.Length < r) sc.HPar = new float[r];
        if (sc.HPerp == null || sc.HPerp.Length < d) sc.HPerp = new float[d];
        if (sc.ClusterDots == null || sc.ClusterDots.Length < cCount) sc.ClusterDots = new float[cCount];
        if (sc.AllUpperBounds == null || sc.AllUpperBounds.Length < n) sc.AllUpperBounds = new float[n];
        if (sc.EvaluatedGen == null || sc.EvaluatedGen.Length < n)
        {
            sc.EvaluatedGen = new int[n];
            sc.Generation = 0;
        }
        int bailoutCap = Math.Min(n, Math.Max(8192, n >> 3));
        int candCap = Math.Max(bailoutCap, initialM);
        if (sc.CandIds == null || sc.CandIds.Length < candCap) sc.CandIds = new int[candCap];
        if (sc.ExtraIds == null || sc.ExtraIds.Length < bailoutCap) sc.ExtraIds = new int[bailoutCap];
        if (sc.CandScores == null || sc.CandScores.Length < candCap) sc.CandScores = new float[candCap];
        sc.Histogram ??= new int[257];
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposeFlag, 1) != 0) return;
        Volatile.Write(ref _disposed, true);
        _rwLock.Dispose();
        GC.SuppressFinalize(this);
    }
}
