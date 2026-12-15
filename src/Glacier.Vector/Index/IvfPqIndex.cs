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
/// Inverted File with Product Quantization (IVF-PQ) index.
/// Features coarse centroid routing, 32x product quantization (8 floats per byte),
/// and Asymmetric Distance Computation (ADC) with precomputed SIMD lookup tables.
/// </summary>
public sealed unsafe class IvfPqIndex : IDisposable
{
    public int Dimensions { get; }
    public int CentroidCount { get; }      // K coarse centroids
    public int SubVectorCount { get; }     // M sub-vectors
    public int SubVectorDim { get; }       // d* = Dimensions / SubVectorCount (typically 8 for 32x compression)
    public int Count => Volatile.Read(ref _totalCount);
    public int DeletedCount => _tombstones.DeletedCount;
    public int ActiveCount => Math.Max(0, Volatile.Read(ref _totalCount) - _tombstones.DeletedCount);
    public bool IsTrained => Volatile.Read(ref _isTrained);

    private readonly float[] _coarseCentroids; // K * Dimensions
    private readonly float[] _pqCodebooks;     // M * 256 * SubVectorDim

    // Inverted lists (contiguous byte arena per coarse centroid to avoid per-vector byte[] heap allocations)
    private readonly List<int>[] _invertedIds;
    private readonly List<byte>[] _invertedCodes;
    private readonly List<string> _metadata = new();
    private readonly TombstoneSet _tombstones = new();
    private readonly ReaderWriterLockSlim _rwLock = new(LockRecursionPolicy.SupportsRecursion);

    private int _totalCount = 0;
    private bool _isTrained = false;
    private bool _disposed = false;
    private int _disposeFlag = 0;

    public IvfPqIndex(int dimensions, int centroidCount = 256, int? subVectorCount = null)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(dimensions, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(centroidCount, 1);
        if (subVectorCount.HasValue)
        {
            ArgumentOutOfRangeException.ThrowIfLessThan(subVectorCount.Value, 1);
        }

        Dimensions = dimensions;
        CentroidCount = centroidCount;

        // Default to d* = 8 (8 floats = 32 bytes -> 1 byte code = 32x compression)
        if (subVectorCount.HasValue)
        {
            SubVectorCount = subVectorCount.Value;
        }
        else
        {
            SubVectorCount = dimensions % 8 == 0 ? dimensions / 8 : (dimensions % 4 == 0 ? dimensions / 4 : dimensions);
        }

        if (dimensions % SubVectorCount != 0)
            throw new ArgumentException($"Dimensions ({dimensions}) must be divisible by SubVectorCount ({SubVectorCount}).");

        SubVectorDim = dimensions / SubVectorCount;

        _coarseCentroids = new float[checked((int)((long)CentroidCount * Dimensions))];
        _pqCodebooks = new float[checked((int)((long)SubVectorCount * 256 * SubVectorDim))];

        _invertedIds = new List<int>[CentroidCount];
        _invertedCodes = new List<byte>[CentroidCount];
        for (int k = 0; k < CentroidCount; k++)
        {
            _invertedIds[k] = new List<int>();
            _invertedCodes[k] = new List<byte>();
        }
    }

    private void EnterReadLockSafe()
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        try
        {
            _rwLock.EnterReadLock();
        }
        catch (ObjectDisposedException)
        {
            throw new ObjectDisposedException(nameof(IvfPqIndex));
        }

        if (_disposed)
        {
            _rwLock.ExitReadLock();
            throw new ObjectDisposedException(nameof(IvfPqIndex));
        }
    }

    private void EnterWriteLockSafe()
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        try
        {
            _rwLock.EnterWriteLock();
        }
        catch (ObjectDisposedException)
        {
            throw new ObjectDisposedException(nameof(IvfPqIndex));
        }

        if (_disposed)
        {
            _rwLock.ExitWriteLock();
            throw new ObjectDisposedException(nameof(IvfPqIndex));
        }
    }

    /// <summary>
    /// Trains coarse centroids and sub-vector codebooks on a sample of training vectors using K-Means.
    /// </summary>
    public void Train(ReadOnlySpan<float> trainingData, int vectorCount, int iterations = 5)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        ArgumentOutOfRangeException.ThrowIfLessThan(vectorCount, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(iterations, 1);
        if ((long)trainingData.Length < (long)vectorCount * Dimensions)
            throw new ArgumentException("trainingData length is smaller than vectorCount * Dimensions.", nameof(trainingData));

        EnterWriteLockSafe();
        try
        {
            TrainCoarseCentroids(trainingData, vectorCount, iterations);
            TrainPqCodebooks(trainingData, vectorCount, iterations);
            Volatile.Write(ref _isTrained, true);
        }
        finally
        {
            _rwLock.ExitWriteLock();
        }
    }

    /// <summary>
    /// Trains coarse centroids and PQ sub-vector codebooks using Meta <c>e-means</c> (arXiv:2611.09501):
    /// mini-batch EMA K-means with empirical Table 2 scaling laws, cosine step-size annealing, and
    /// proportional-split dead-cluster revival. Achieves lower distortion and zero dead clusters
    /// in ~2.0 epochs vs 20+ epochs of full-batch Lloyd's K-means.
    /// </summary>
    public EMeansResult TrainEMeans(
        ReadOnlySpan<float> trainingData,
        int vectorCount,
        double epochs = 2.0,
        int seed = 1337,
        EMeansOptions? options = null)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        ArgumentOutOfRangeException.ThrowIfLessThan(vectorCount, 1);
        if (!double.IsFinite(epochs) || epochs <= 0.0)
            throw new ArgumentOutOfRangeException(nameof(epochs), "epochs must be finite and greater than 0.");
        if ((long)trainingData.Length < (long)vectorCount * Dimensions)
            throw new ArgumentException("trainingData length is smaller than vectorCount * Dimensions.", nameof(trainingData));

        EMeansOptions coarseOpts = options ?? new EMeansOptions { Epochs = epochs, Seed = seed };
        coarseOpts.Validate();

        EnterWriteLockSafe();
        try
        {
            EMeansResult coarseResult = EMeansClusterer.Fit(trainingData, vectorCount, Dimensions, CentroidCount, coarseOpts);
            coarseResult.Centroids.AsSpan().CopyTo(_coarseCentroids);
            TrainPqCodebooksEMeans(trainingData, vectorCount, coarseOpts.Epochs, coarseOpts.Seed);
            Volatile.Write(ref _isTrained, true);
            return coarseResult;
        }
        finally
        {
            _rwLock.ExitWriteLock();
        }
    }

    /// <summary>
    /// Trains coarse centroids and PQ sub-vector codebooks directly from any <see cref="IVectorStorage"/>
    /// (including disk-backed <see cref="MmfVectorStorage"/> and <see cref="PagedVectorStorage"/>)
    /// using streaming mini-batch Meta <c>e-means</c> with <c>O(B * D)</c> peak working memory.
    /// </summary>
    public EMeansResult TrainEMeans(
        IVectorStorage storage,
        double epochs = 2.0,
        int seed = 1337,
        EMeansOptions? options = null)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        ArgumentNullException.ThrowIfNull(storage);
        if (storage.Dimensions != Dimensions)
            throw new ArgumentException($"Storage dimensions ({storage.Dimensions}) do not match index dimensions ({Dimensions}).", nameof(storage));
        ArgumentOutOfRangeException.ThrowIfLessThan(storage.Count, 1);
        if (!double.IsFinite(epochs) || epochs <= 0.0)
            throw new ArgumentOutOfRangeException(nameof(epochs), "epochs must be finite and greater than 0.");

        EMeansOptions coarseOpts = options ?? new EMeansOptions { Epochs = epochs, Seed = seed };
        coarseOpts.Validate();

        // Fast zero-copy path when storage is a single contiguous in-memory chunk
        if (storage is InMemoryVectorStorage inMem &&
            inMem.TryGetSingleChunkArray(out float[]? singleChunk, out int chunkCount) &&
            singleChunk != null &&
            chunkCount == storage.Count)
        {
            return TrainEMeans(
                singleChunk.AsSpan(0, checked((int)((long)chunkCount * Dimensions))),
                chunkCount,
                coarseOpts.Epochs,
                coarseOpts.Seed,
                coarseOpts);
        }

        EnterWriteLockSafe();
        try
        {
            EMeansResult coarseResult = EMeansClusterer.Fit(storage, CentroidCount, coarseOpts);
            coarseResult.Centroids.AsSpan().CopyTo(_coarseCentroids);
            TrainPqCodebooksEMeansFromStorage(storage, coarseOpts.Epochs, coarseOpts.Seed, coarseOpts.ValidateFinite);
            Volatile.Write(ref _isTrained, true);
            return coarseResult;
        }
        finally
        {
            _rwLock.ExitWriteLock();
        }
    }

    private void TrainCoarseCentroids(ReadOnlySpan<float> trainingData, int vectorCount, int iterations)
    {
        // Initialize coarse centroids from training data samples
        int step = Math.Max(1, vectorCount / CentroidCount);
        for (int k = 0; k < CentroidCount; k++)
        {
            int sampleIdx = (int)(((long)k * step) % vectorCount);
            ReadOnlySpan<float> sample = trainingData.Slice(checked((int)((long)sampleIdx * Dimensions)), Dimensions);
            sample.CopyTo(_coarseCentroids.AsSpan(k * Dimensions, Dimensions));
        }

        int centroidFloatLen = checked((int)((long)CentroidCount * Dimensions));
        float[] centroidSums = ArrayPool<float>.Shared.Rent(centroidFloatLen);
        int[] centroidCounts = ArrayPool<int>.Shared.Rent(CentroidCount);

        try
        {
            int parallelism = VectorConcurrency.GetEffectiveParallelism();
            bool useParallel = parallelism > 1 && vectorCount >= 256 && (long)vectorCount * CentroidCount * Dimensions >= 65_536;

            if (!useParallel)
            {
                for (int iter = 0; iter < iterations; iter++)
                {
                    Array.Clear(centroidSums, 0, centroidFloatLen);
                    Array.Clear(centroidCounts, 0, CentroidCount);

                    for (int i = 0; i < vectorCount; i++)
                    {
                        ReadOnlySpan<float> vec = trainingData.Slice(checked((int)((long)i * Dimensions)), Dimensions);
                        int nearestK = FindNearestCoarseCentroid(vec);

                        centroidCounts[nearestK]++;
                        AccumulateVector(centroidSums.AsSpan(nearestK * Dimensions, Dimensions), vec);
                    }

                    UpdateCentroidsFromSums(centroidSums, centroidCounts);
                }
            }
            else
            {
                int numParts = Math.Min(parallelism, Math.Max(1, vectorCount / 64));
                int partSize = (vectorCount + numParts - 1) / numParts;
                float[][] partSums = new float[numParts][];
                int[][] partCounts = new int[numParts][];
                for (int p = 0; p < numParts; p++)
                {
                    partSums[p] = ArrayPool<float>.Shared.Rent(centroidFloatLen);
                    partCounts[p] = ArrayPool<int>.Shared.Rent(CentroidCount);
                }

                try
                {
                    fixed (float* pTrain = trainingData)
                    {
                        float* trainPtr = pTrain;
                        int dims = Dimensions;

                        for (int iter = 0; iter < iterations; iter++)
                        {
                            Parallel.For(0, numParts, new ParallelOptions { MaxDegreeOfParallelism = parallelism }, p =>
                            {
                                float[] localSums = partSums[p];
                                int[] localCounts = partCounts[p];
                                Array.Clear(localSums, 0, centroidFloatLen);
                                Array.Clear(localCounts, 0, CentroidCount);

                                int start = p * partSize;
                                int end = Math.Min(start + partSize, vectorCount);
                                for (int i = start; i < end; i++)
                                {
                                    ReadOnlySpan<float> vec = new ReadOnlySpan<float>(trainPtr + (long)i * dims, dims);
                                    int nearestK = FindNearestCoarseCentroid(vec);

                                    localCounts[nearestK]++;
                                    AccumulateVector(localSums.AsSpan(nearestK * dims, dims), vec);
                                }
                            });

                            Array.Clear(centroidSums, 0, centroidFloatLen);
                            Array.Clear(centroidCounts, 0, CentroidCount);
                            for (int p = 0; p < numParts; p++)
                            {
                                float[] localSums = partSums[p];
                                int[] localCounts = partCounts[p];
                                for (int k = 0; k < CentroidCount; k++)
                                {
                                    centroidCounts[k] += localCounts[k];
                                }
                                AccumulateVector(centroidSums.AsSpan(0, centroidFloatLen), localSums.AsSpan(0, centroidFloatLen));
                            }

                            UpdateCentroidsFromSums(centroidSums, centroidCounts);
                        }
                    }
                }
                finally
                {
                    for (int p = 0; p < numParts; p++)
                    {
                        ArrayPool<float>.Shared.Return(partSums[p]);
                        ArrayPool<int>.Shared.Return(partCounts[p]);
                    }
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(centroidSums);
            ArrayPool<int>.Shared.Return(centroidCounts);
        }
    }

    private void UpdateCentroidsFromSums(float[] centroidSums, int[] centroidCounts)
    {
        for (int k = 0; k < CentroidCount; k++)
        {
            int count = centroidCounts[k];
            if (count > 0)
            {
                int offset = k * Dimensions;
                float invCount = 1.0f / count;
                ScaleInto(centroidSums.AsSpan(offset, Dimensions), _coarseCentroids.AsSpan(offset, Dimensions), invCount);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AccumulateVector(Span<float> dst, ReadOnlySpan<float> src)
    {
        int len = dst.Length;
        int i = 0;
        fixed (float* pDst = dst)
        fixed (float* pSrc = src)
        {
            if (Avx512F.IsSupported && len >= 16)
            {
                for (; i <= len - 16; i += 16)
                    Vector512.Store(Avx512F.Add(Vector512.Load(pDst + i), Vector512.Load(pSrc + i)), pDst + i);
            }
            else if (Avx2.IsSupported && len >= 8)
            {
                for (; i <= len - 8; i += 8)
                    Vector256.Store(Avx.Add(Vector256.Load(pDst + i), Vector256.Load(pSrc + i)), pDst + i);
            }
            for (; i < len; i++) pDst[i] += pSrc[i];
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ScaleInto(ReadOnlySpan<float> src, Span<float> dst, float scale)
    {
        int len = dst.Length;
        int i = 0;
        fixed (float* pSrc = src)
        fixed (float* pDst = dst)
        {
            if (Avx512F.IsSupported && len >= 16)
            {
                var vs = Vector512.Create(scale);
                for (; i <= len - 16; i += 16)
                    Vector512.Store(Avx512F.Multiply(Vector512.Load(pSrc + i), vs), pDst + i);
            }
            else if (Avx2.IsSupported && len >= 8)
            {
                var vs = Vector256.Create(scale);
                for (; i <= len - 8; i += 8)
                    Vector256.Store(Avx.Multiply(Vector256.Load(pSrc + i), vs), pDst + i);
            }
            for (; i < len; i++) pDst[i] = pSrc[i] * scale;
        }
    }

    private void TrainPqCodebooksEMeans(ReadOnlySpan<float> trainingData, int vectorCount, double epochs, int seed)
    {
        int parallelism = VectorConcurrency.GetEffectiveParallelism();
        bool useParallel = parallelism > 1 && SubVectorCount > 1 && (long)SubVectorCount * vectorCount >= 2048;

        fixed (float* pTrain = trainingData)
        {
            float* trainPtr = pTrain;
            int dims = Dimensions;
            int subDim = SubVectorDim;

            if (!useParallel)
            {
                for (int m = 0; m < SubVectorCount; m++)
                {
                    int subSeed = unchecked(seed ^ (m * 16777619 + 31));
                    EMeansClusterer.FitStridedSubspace(
                        trainPtr,
                        vectorCount,
                        dims,
                        m * subDim,
                        subDim,
                        256,
                        _pqCodebooks,
                        m * 256 * subDim,
                        epochs,
                        subSeed);
                }
            }
            else
            {
                Parallel.For(0, SubVectorCount, new ParallelOptions { MaxDegreeOfParallelism = parallelism }, m =>
                {
                    int subSeed = unchecked(seed ^ (m * 16777619 + 31));
                    EMeansClusterer.FitStridedSubspace(
                        trainPtr,
                        vectorCount,
                        dims,
                        m * subDim,
                        subDim,
                        256,
                        _pqCodebooks,
                        m * 256 * subDim,
                        epochs,
                        subSeed);
                });
            }
        }
    }

    private void TrainPqCodebooksEMeansFromStorage(IVectorStorage storage, double epochs, int seed, bool validateFinite)
    {
        int n = storage.Count;
        int d = Dimensions;
        int mCount = SubVectorCount;
        int subDim = SubVectorDim;
        var rng = new Random(unchecked(seed ^ 0x517CC1B7));

        // Stream mini-batches through a single O(B * D) staging buffer, updating all M sub-codebooks in parallel
        int batchSize = n < 1024 ? n : EMeansClusterer.ComputeOptimalBatchSize(n, 256, epochs);
        float alpha0 = n < 1024 ? 1.0f : EMeansClusterer.ComputeInitialAlpha(n, 256, batchSize, epochs);
        int totalSteps = n < 1024 ? 6 : Math.Max(2, (int)Math.Round((epochs * n) / batchSize));
        int revivalCutoff = (int)(totalSteps * 0.75);

        int[] perm = ArrayPool<int>.Shared.Rent(n);
        float[] stage = ArrayPool<float>.Shared.Rent(checked((int)((long)batchSize * d)));
        float[] emaSums = ArrayPool<float>.Shared.Rent(checked((int)((long)mCount * 256 * subDim)));
        float[] emaCounts = ArrayPool<float>.Shared.Rent(mCount * 256);

        try
        {
            Array.Clear(emaSums, 0, mCount * 256 * subDim);
            Array.Clear(emaCounts, 0, mCount * 256);

            for (int i = 0; i < n; i++) perm[i] = i;
            for (int i = n - 1; i > 0; i--)
            {
                int j = rng.Next(i + 1);
                (perm[i], perm[j]) = (perm[j], perm[i]);
            }

            // Seed all M codebooks from the first 256 random vectors
            int seedCount = Math.Min(n, 256);
            for (int c = 0; c < seedCount; c++)
            {
                Span<float> dst = stage.AsSpan(c * d, d);
                storage.ReadVector(perm[c], dst);
                if (validateFinite)
                {
                    for (int k = 0; k < d; k++)
                        if (!float.IsFinite(dst[k]))
                            throw new ArgumentException($"Storage contains non-finite value ({dst[k]}).", nameof(storage));
                }
            }

            for (int m = 0; m < mCount; m++)
            {
                int cbOff = m * 256 * subDim;
                for (int c = 0; c < 256; c++)
                {
                    int srcIdx = c % seedCount;
                    Span<float> dst = _pqCodebooks.AsSpan(cbOff + c * subDim, subDim);
                    stage.AsSpan(srcIdx * d + m * subDim, subDim).CopyTo(dst);
                    if (c >= seedCount)
                    {
                        float delta = 1e-3f * ((c & 1) == 0 ? 1f : -1f) * (1 + (c % 5));
                        dst[c % subDim] += delta;
                    }
                }
            }

            int cursor = 0;
            int parallelism = VectorConcurrency.GetEffectiveParallelism();

            for (int step = 0; step < totalSteps; step++)
            {
                float alpha = n < 1024 ? 1.0f : EMeansClusterer.ComputeCosineAlpha(alpha0, step, totalSteps, 0.1f);
                float gamma = 1.0f - alpha;

                if (cursor + batchSize > n)
                {
                    for (int i = n - 1; i > 0; i--)
                    {
                        int j = rng.Next(i + 1);
                        (perm[i], perm[j]) = (perm[j], perm[i]);
                    }
                    cursor = 0;
                }

                for (int b = 0; b < batchSize; b++)
                {
                    Span<float> dst = stage.AsSpan(b * d, d);
                    storage.ReadVector(perm[cursor + b], dst);
                }
                cursor += batchSize;

                bool doRevive = step >= 2 && (step % 5 == 0) && step < revivalCutoff;
                int stepSeed = unchecked(seed ^ (int)((uint)step * 2654435761u));

                Parallel.For(0, mCount, new ParallelOptions { MaxDegreeOfParallelism = parallelism }, m =>
                {
                    int cbOff = m * 256 * subDim;
                    int cntOff = m * 256;
                    float[] bSums = ArrayPool<float>.Shared.Rent(256 * subDim);
                    int[] bCounts = ArrayPool<int>.Shared.Rent(256);
                    try
                    {
                        Array.Clear(bSums, 0, 256 * subDim);
                        Array.Clear(bCounts, 0, 256);

                        for (int b = 0; b < batchSize; b++)
                        {
                            ReadOnlySpan<float> sub = stage.AsSpan(b * d + m * subDim, subDim);
                            int bestC = FindNearestSubCentroid(sub, cbOff);
                            bCounts[bestC]++;
                            int o = bestC * subDim;
                            for (int j = 0; j < subDim; j++) bSums[o + j] += sub[j];
                        }

                        for (int c = 0; c < 256; c++)
                        {
                            int o = c * subDim;
                            float prevN = emaCounts[cntOff + c];
                            float bN = bCounts[c];
                            if (n < 1024)
                            {
                                emaCounts[cntOff + c] = bN;
                                if (bN > 0f)
                                {
                                    float inv = 1.0f / bN;
                                    for (int j = 0; j < subDim; j++)
                                    {
                                        emaSums[cbOff + o + j] = bSums[o + j];
                                        _pqCodebooks[cbOff + o + j] = bSums[o + j] * inv;
                                    }
                                }
                            }
                            else if (prevN <= 0f)
                            {
                                if (bN > 0f)
                                {
                                    emaCounts[cntOff + c] = bN;
                                    float inv = 1.0f / bN;
                                    for (int j = 0; j < subDim; j++)
                                    {
                                        emaSums[cbOff + o + j] = bSums[o + j];
                                        _pqCodebooks[cbOff + o + j] = bSums[o + j] * inv;
                                    }
                                }
                            }
                            else
                            {
                                float newN = gamma * prevN + alpha * bN;
                                emaCounts[cntOff + c] = newN;
                                float inv = newN > 1e-6f ? 1.0f / newN : 0f;
                                for (int j = 0; j < subDim; j++)
                                {
                                    float s = gamma * emaSums[cbOff + o + j] + alpha * bSums[o + j];
                                    emaSums[cbOff + o + j] = s;
                                    if (inv > 0f) _pqCodebooks[cbOff + o + j] = s * inv;
                                }
                            }
                        }

                        if (doRevive)
                        {
                            var localRng = new Random(unchecked(stepSeed ^ (m * 31)));
                            // Revive strictly starved centroids for sub-codebook m
                            double meanC = 0;
                            for (int c = 0; c < 256; c++) meanC += emaCounts[cntOff + c];
                            meanC /= 256.0;
                            float thresh = (float)(meanC * 0.05);
                            for (int c = 0; c < 256; c++)
                            {
                                if (emaCounts[cntOff + c] <= thresh)
                                {
                                    int donor = -1;
                                    float bestW = 0f;
                                    for (int j = 0; j < 256; j++)
                                    {
                                        if (emaCounts[cntOff + j] > bestW)
                                        {
                                            bestW = emaCounts[cntOff + j];
                                            donor = j;
                                        }
                                    }
                                    if (donor < 0 || bestW <= 0f) break;
                                    float half = bestW * 0.5f;
                                    emaCounts[cntOff + donor] = half;
                                    emaCounts[cntOff + c] = half;
                                    int dOff = cbOff + donor * subDim;
                                    int cOff = cbOff + c * subDim;
                                    for (int j = 0; j < subDim; j++)
                                    {
                                        float eps = (float)((localRng.NextDouble() * 2.0 - 1.0) * 1e-3);
                                        float v = _pqCodebooks[dOff + j];
                                        _pqCodebooks[dOff + j] = v + eps;
                                        _pqCodebooks[cOff + j] = v - eps;
                                        emaSums[dOff + j] = _pqCodebooks[dOff + j] * half;
                                        emaSums[cOff + j] = _pqCodebooks[cOff + j] * half;
                                    }
                                }
                            }
                        }
                    }
                    finally
                    {
                        ArrayPool<float>.Shared.Return(bSums);
                        ArrayPool<int>.Shared.Return(bCounts);
                    }
                });
            }
        }
        finally
        {
            ArrayPool<int>.Shared.Return(perm);
            ArrayPool<float>.Shared.Return(stage);
            ArrayPool<float>.Shared.Return(emaSums);
            ArrayPool<float>.Shared.Return(emaCounts);
        }
    }

    private void TrainPqCodebooks(ReadOnlySpan<float> trainingData, int vectorCount, int iterations)
    {
        int parallelism = VectorConcurrency.GetEffectiveParallelism();
        bool useParallel = parallelism > 1 && SubVectorCount > 1 && (long)SubVectorCount * vectorCount >= 2048;

        fixed (float* pTrain = trainingData)
        {
            float* trainPtr = pTrain;
            if (!useParallel)
            {
                for (int m = 0; m < SubVectorCount; m++)
                {
                    TrainSingleSubCodebook(trainPtr, vectorCount, iterations, m);
                }
            }
            else
            {
                Parallel.For(0, SubVectorCount, new ParallelOptions { MaxDegreeOfParallelism = parallelism }, m =>
                {
                    TrainSingleSubCodebook(trainPtr, vectorCount, iterations, m);
                });
            }
        }
    }

    private void TrainSingleSubCodebook(float* trainPtr, int vectorCount, int iterations, int m)
    {
        int codebookOffset = m * 256 * SubVectorDim;
        int step = Math.Max(1, vectorCount / 256);

        // Initialize centroids
        for (int c = 0; c < 256; c++)
        {
            int sampleIdx = (int)(((long)c * step) % vectorCount);
            var sub = new ReadOnlySpan<float>(trainPtr + (long)sampleIdx * Dimensions + (long)m * SubVectorDim, SubVectorDim);
            sub.CopyTo(_pqCodebooks.AsSpan(codebookOffset + c * SubVectorDim, SubVectorDim));
        }

        int subSumsLen = 256 * SubVectorDim;
        float[] subSums = ArrayPool<float>.Shared.Rent(subSumsLen);
        int[] subCounts = ArrayPool<int>.Shared.Rent(256);

        try
        {
            for (int iter = 0; iter < iterations; iter++)
            {
                Array.Clear(subSums, 0, subSumsLen);
                Array.Clear(subCounts, 0, 256);

                for (int i = 0; i < vectorCount; i++)
                {
                    var sub = new ReadOnlySpan<float>(trainPtr + (long)i * Dimensions + (long)m * SubVectorDim, SubVectorDim);
                    int nearestC = FindNearestSubCentroid(sub, codebookOffset);

                    subCounts[nearestC]++;
                    int offset = nearestC * SubVectorDim;
                    for (int d = 0; d < SubVectorDim; d++)
                    {
                        subSums[offset + d] += sub[d];
                    }
                }

                for (int c = 0; c < 256; c++)
                {
                    int count = subCounts[c];
                    if (count > 0)
                    {
                        int offset = c * SubVectorDim;
                        float invCount = 1.0f / count;
                        for (int d = 0; d < SubVectorDim; d++)
                        {
                            _pqCodebooks[codebookOffset + offset + d] = subSums[offset + d] * invCount;
                        }
                    }
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(subSums);
            ArrayPool<int>.Shared.Return(subCounts);
        }
    }

    /// <summary>
    /// Quantizes and adds a vector to the IVF-PQ inverted index.
    /// </summary>
    public void Add(ReadOnlySpan<float> vector, string metadata = "")
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        if (vector.Length != Dimensions)
            throw new ArgumentException($"Expected vector of dimension {Dimensions}, got {vector.Length}");

        const int StackAllocByteLimit = 256;
        byte[]? rentedCodes = SubVectorCount > StackAllocByteLimit ? ArrayPool<byte>.Shared.Rent(SubVectorCount) : null;

        try
        {
            Span<byte> codes = rentedCodes != null ? rentedCodes.AsSpan(0, SubVectorCount) : stackalloc byte[SubVectorCount];

            EnterWriteLockSafe();
            try
            {
                if (!_isTrained)
                {
                    // Auto-initialize coarse centroids and codebooks from first vector if untrained
                    AutoInitUntrained(vector);
                }

                int id = _totalCount;
                Volatile.Write(ref _totalCount, id + 1);
                _metadata.Add(metadata ?? string.Empty);
                _tombstones.EnsureCapacity(id + 1);

                // 1. Assign to coarse centroid
                int nearestK = FindNearestCoarseCentroid(vector);

                // 2. Quantize sub-vectors to byte codes in stack/pooled buffer (zero per-vector byte[] alloc)
                for (int m = 0; m < SubVectorCount; m++)
                {
                    ReadOnlySpan<float> sub = vector.Slice(m * SubVectorDim, SubVectorDim);
                    int codebookOffset = m * 256 * SubVectorDim;
                    codes[m] = (byte)FindNearestSubCentroid(sub, codebookOffset);
                }

                _invertedIds[nearestK].Add(id);

                List<byte> codeList = _invertedCodes[nearestK];
                int oldLen = codeList.Count;
                CollectionsMarshal.SetCount(codeList, oldLen + SubVectorCount);
                codes.CopyTo(CollectionsMarshal.AsSpan(codeList).Slice(oldLen, SubVectorCount));
            }
            finally
            {
                _rwLock.ExitWriteLock();
            }
        }
        finally
        {
            if (rentedCodes != null) ArrayPool<byte>.Shared.Return(rentedCodes);
        }
    }

    private void AutoInitUntrained(ReadOnlySpan<float> vector)
    {
        // Perturb centroids deterministically so coarse Voronoi cells and PQ codes
        // retain discrimination even if Add() is called before Train().
        for (int k = 0; k < CentroidCount; k++)
        {
            var dst = _coarseCentroids.AsSpan(k * Dimensions, Dimensions);
            vector.CopyTo(dst);
            if (k > 0)
            {
                uint h = (uint)k * 2654435761u;
                int d1 = (int)(h % (uint)Dimensions);
                int d2 = (int)(((h >> 8) ^ (uint)k) % (uint)Dimensions);
                float delta = 0.05f * (1 + (k % 7)) * ((k & 1) == 0 ? 1f : -1f);
                dst[d1] += delta;
                dst[d2] -= delta * 0.5f;
            }
        }
        for (int m = 0; m < SubVectorCount; m++)
        {
            ReadOnlySpan<float> sub = vector.Slice(m * SubVectorDim, SubVectorDim);
            int codebookOffset = m * 256 * SubVectorDim;
            for (int c = 0; c < 256; c++)
            {
                var dst = _pqCodebooks.AsSpan(codebookOffset + c * SubVectorDim, SubVectorDim);
                sub.CopyTo(dst);
                if (c > 0)
                {
                    uint hc = ((uint)c * 2246822519u) ^ ((uint)m * 3266489917u);
                    int d = (int)(hc % (uint)SubVectorDim);
                    float delta = 0.02f * (((c + 1) / 2) * ((c & 1) == 0 ? 1f : -1f));
                    dst[d] += delta;
                }
            }
        }
        Volatile.Write(ref _isTrained, true);
    }

    /// <summary>
    /// Marks <paramref name="id"/> as soft-deleted so it is excluded from all future searches.
    /// </summary>
    public bool Delete(int id)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        EnterWriteLockSafe();
        try
        {
            return _tombstones.MarkDeleted(id, _totalCount);
        }
        finally
        {
            _rwLock.ExitWriteLock();
        }
    }

    public bool IsDeleted(int id)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        EnterReadLockSafe();
        try
        {
            if ((uint)id >= (uint)_totalCount) return false;
            return _tombstones.IsDeleted(id);
        }
        finally
        {
            _rwLock.ExitReadLock();
        }
    }

    /// <summary>
    /// Performs Asymmetric Distance Computation (ADC) search over top-nprobe coarse inverted lists.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public SearchResult[] Search(ReadOnlySpan<float> query, int topK, int nprobe = 16)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        if (query.Length != Dimensions)
            throw new ArgumentException($"Expected query dimension {Dimensions}, got {query.Length}");

        EnterReadLockSafe();
        try
        {
            return SearchCoreLocked(query, topK, nprobe, ReadOnlySpan<ulong>.Empty, predicate: null);
        }
        finally
        {
            _rwLock.ExitReadLock();
        }
    }

    /// <summary>
    /// Performs filtered IVF-PQ ADC search using a precomputed bitmask, boosting <paramref name="nprobe"/>
    /// adaptively when filter selectivity is low.
    /// </summary>
    public SearchResult[] SearchFiltered(
        ReadOnlySpan<float> query,
        int topK,
        ReadOnlySpan<ulong> allowedBitmask,
        int nprobe = 16)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        if (query.Length != Dimensions)
            throw new ArgumentException($"Expected query dimension {Dimensions}, got {query.Length}");
        if (topK <= 0 || allowedBitmask.IsEmpty) return Array.Empty<SearchResult>();

        EnterReadLockSafe();
        try
        {
            int matches = FilteredSearchHelper.CountSetBits(allowedBitmask, _totalCount);
            if (matches == 0) return Array.Empty<SearchResult>();

            double selectivity = matches / (double)Math.Max(1, _totalCount);
            int adaptedProbe = selectivity < FilteredSearchHelper.LowSelectivityThreshold
                ? CentroidCount
                : Math.Clamp((int)Math.Ceiling(nprobe / Math.Max(selectivity, 0.1)), nprobe, CentroidCount);

            return SearchCoreLocked(query, topK, adaptedProbe, allowedBitmask, predicate: null);
        }
        finally
        {
            _rwLock.ExitReadLock();
        }
    }

    /// <summary>
    /// Performs filtered IVF-PQ ADC search evaluating <paramref name="predicate"/> over each candidate's ID and metadata.
    /// </summary>
    public SearchResult[] SearchFiltered(
        ReadOnlySpan<float> query,
        int topK,
        VectorFilterPredicate predicate,
        int nprobe = 16)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        ArgumentNullException.ThrowIfNull(predicate);
        if (query.Length != Dimensions)
            throw new ArgumentException($"Expected query dimension {Dimensions}, got {query.Length}");
        if (topK <= 0) return Array.Empty<SearchResult>();

        EnterReadLockSafe();
        try
        {
            var results = SearchCoreLocked(query, topK, Math.Min(CentroidCount, Math.Max(nprobe * 2, nprobe)), ReadOnlySpan<ulong>.Empty, predicate);
            if (results.Length < topK && nprobe * 2 < CentroidCount)
            {
                results = SearchCoreLocked(query, topK, CentroidCount, ReadOnlySpan<ulong>.Empty, predicate);
            }
            return results;
        }
        finally
        {
            _rwLock.ExitReadLock();
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private SearchResult[] SearchCoreLocked(
        ReadOnlySpan<float> query,
        int topK,
        int nprobe,
        ReadOnlySpan<ulong> allowedBitmask,
        VectorFilterPredicate? predicate)
    {
        if (_totalCount == 0 || topK <= 0) return Array.Empty<SearchResult>();

        int actualProbe = Math.Clamp(nprobe, 1, CentroidCount);
        bool checkDeleted = _tombstones.HasAnyDeleted;
        bool hasBitmask = !allowedBitmask.IsEmpty;
        bool hasPred = predicate is not null;
        int metaCount = _metadata.Count;

        var centroidHeapBuf = ArrayPool<(int Id, float Dist)>.Shared.Rent(actualProbe + 1);
        float[] rentedLut = ArrayPool<float>.Shared.Rent(SubVectorCount * 256);
        var globalHeapBuf = ArrayPool<(int Id, float Dist)>.Shared.Rent(topK + 1);

        try
        {
            // 1. Route to top-nprobe coarse centroids using minimum L2DistanceSquared via zero-alloc ValueMaxHeap.
            var topCentroids = new ValueMaxHeap(centroidHeapBuf);
            for (int k = 0; k < CentroidCount; k++)
            {
                ReadOnlySpan<float> centroid = _coarseCentroids.AsSpan(k * Dimensions, Dimensions);
                float dist = DistanceKernels.L2DistanceSquared(query, centroid);
                if (topCentroids.Count < actualProbe)
                {
                    topCentroids.Enqueue(k, dist);
                }
                else if (topCentroids.Peek(out _, out float worstCentroidDist) && dist < worstCentroidDist)
                {
                    topCentroids.TryDequeue(out _, out _);
                    topCentroids.Enqueue(k, dist);
                }
            }

            // 2. Precompute Asymmetric Distance Lookup Table (LUT): M x 256 floats
            Span<float> lut = rentedLut.AsSpan(0, SubVectorCount * 256);
            PrecomputeLut(query, lut);

            // 3. Scan quantized vectors in top-nprobe inverted lists using LUT and ValueMaxHeap
            var globalQueue = new ValueMaxHeap(globalHeapBuf);
            int mCount = SubVectorCount;
            float worstDist = float.MinValue;

            fixed (float* pLut = lut)
            {
                while (topCentroids.TryDequeue(out int listId, out _))
                {
                    ReadOnlySpan<int> ids = CollectionsMarshal.AsSpan(_invertedIds[listId]);
                    ReadOnlySpan<byte> codes = CollectionsMarshal.AsSpan(_invertedCodes[listId]);
                    int listCount = ids.Length;
                    if (listCount == 0) continue;

                    fixed (int* pIds = ids)
                    fixed (byte* pCodes = codes)
                    {
                        for (int i = 0; i < listCount; i++)
                        {
                            int docId = pIds[i];
                            if (checkDeleted && _tombstones.IsDeleted(docId)) continue;
                            if (hasBitmask && !FilteredSearchHelper.IsBitSet(allowedBitmask, docId)) continue;
                            if (hasPred && !predicate!(docId, docId < metaCount ? _metadata[docId] : string.Empty)) continue;

                            byte* pCode = pCodes + (nint)i * mCount;
                            float d0 = 0f, d1 = 0f, d2 = 0f, d3 = 0f;
                            float* lutPtr = pLut;
                            int m = 0;

                            for (; m <= mCount - 4; m += 4, lutPtr += 1024)
                            {
                                d0 += lutPtr[pCode[m]];
                                d1 += lutPtr[256 + pCode[m + 1]];
                                d2 += lutPtr[512 + pCode[m + 2]];
                                d3 += lutPtr[768 + pCode[m + 3]];
                            }

                            float dist = (d0 + d1) + (d2 + d3);
                            for (; m < mCount; m++, lutPtr += 256)
                            {
                                dist += lutPtr[pCode[m]];
                            }

                            if (globalQueue.Count < topK)
                            {
                                globalQueue.Enqueue(docId, dist);
                                if (globalQueue.Count == topK)
                                {
                                    globalQueue.Peek(out _, out worstDist);
                                }
                            }
                            else if (dist < worstDist)
                            {
                                globalQueue.TryDequeue(out _, out _);
                                globalQueue.Enqueue(docId, dist);
                                globalQueue.Peek(out _, out worstDist);
                            }
                        }
                    }
                }
            }

            var results = new SearchResult[globalQueue.Count];
            for (int i = results.Length - 1; i >= 0; i--)
            {
                globalQueue.TryDequeue(out int id, out float dist);
                string meta = (id < metaCount) ? _metadata[id] : string.Empty;
                results[i] = new SearchResult(id, -dist, meta);
            }
            return results;
        }
        finally
        {
            ArrayPool<(int Id, float Dist)>.Shared.Return(centroidHeapBuf);
            ArrayPool<float>.Shared.Return(rentedLut);
            ArrayPool<(int Id, float Dist)>.Shared.Return(globalHeapBuf);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void PrecomputeLut(ReadOnlySpan<float> query, Span<float> lut)
    {
        int subDim = SubVectorDim;
        int mCount = SubVectorCount;

        fixed (float* pQuery = query)
        fixed (float* pCodebooks = _pqCodebooks)
        fixed (float* pLut = lut)
        {
            if (subDim == 8 && Avx2.IsSupported)
            {
                for (int m = 0; m < mCount; m++)
                {
                    var qv = Vector256.Load(pQuery + m * 8);
                    float* cb = pCodebooks + (nint)m * (256 * 8);
                    float* lutRow = pLut + (nint)m * 256;

                    for (int c = 0; c < 256; c += 4)
                    {
                        float* pC = cb + c * 8;
                        var diff0 = Avx.Subtract(qv, Vector256.Load(pC));
                        var diff1 = Avx.Subtract(qv, Vector256.Load(pC + 8));
                        var diff2 = Avx.Subtract(qv, Vector256.Load(pC + 16));
                        var diff3 = Avx.Subtract(qv, Vector256.Load(pC + 24));

                        lutRow[c] = Vector256.Sum(Avx.Multiply(diff0, diff0));
                        lutRow[c + 1] = Vector256.Sum(Avx.Multiply(diff1, diff1));
                        lutRow[c + 2] = Vector256.Sum(Avx.Multiply(diff2, diff2));
                        lutRow[c + 3] = Vector256.Sum(Avx.Multiply(diff3, diff3));
                    }
                }
                return;
            }

            if (subDim == 4 && Vector128.IsHardwareAccelerated)
            {
                for (int m = 0; m < mCount; m++)
                {
                    var qv = Vector128.Load(pQuery + m * 4);
                    float* cb = pCodebooks + (nint)m * (256 * 4);
                    float* lutRow = pLut + (nint)m * 256;

                    for (int c = 0; c < 256; c += 4)
                    {
                        float* pC = cb + c * 4;
                        var diff0 = Vector128.Subtract(qv, Vector128.Load(pC));
                        var diff1 = Vector128.Subtract(qv, Vector128.Load(pC + 4));
                        var diff2 = Vector128.Subtract(qv, Vector128.Load(pC + 8));
                        var diff3 = Vector128.Subtract(qv, Vector128.Load(pC + 12));

                        lutRow[c] = Vector128.Sum(Vector128.Multiply(diff0, diff0));
                        lutRow[c + 1] = Vector128.Sum(Vector128.Multiply(diff1, diff1));
                        lutRow[c + 2] = Vector128.Sum(Vector128.Multiply(diff2, diff2));
                        lutRow[c + 3] = Vector128.Sum(Vector128.Multiply(diff3, diff3));
                    }
                }
                return;
            }

            for (int m = 0; m < mCount; m++)
            {
                ReadOnlySpan<float> qSub = query.Slice(m * subDim, subDim);
                int codebookOffset = m * 256 * subDim;

                for (int c = 0; c < 256; c++)
                {
                    ReadOnlySpan<float> centroid = _pqCodebooks.AsSpan(codebookOffset + c * subDim, subDim);
                    pLut[m * 256 + c] = DistanceKernels.L2DistanceSquared(qSub, centroid);
                }
            }
        }
    }

    private int FindNearestCoarseCentroid(ReadOnlySpan<float> vector)
    {
        int bestK = 0;
        float bestDist = float.MaxValue;
        for (int k = 0; k < CentroidCount; k++)
        {
            ReadOnlySpan<float> centroid = _coarseCentroids.AsSpan(k * Dimensions, Dimensions);
            float d = DistanceKernels.L2DistanceSquared(vector, centroid);
            if (d < bestDist)
            {
                bestDist = d;
                bestK = k;
            }
        }
        return bestK;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private int FindNearestSubCentroid(ReadOnlySpan<float> subVector, int codebookOffset)
    {
        int bestC = 0;
        float bestDist = float.MaxValue;
        int subDim = SubVectorDim;

        fixed (float* pSub = subVector)
        fixed (float* pCodebooks = _pqCodebooks)
        {
            if (subDim == 8 && Avx2.IsSupported)
            {
                var qv = Vector256.Load(pSub);
                float* cb = pCodebooks + codebookOffset;
                for (int c = 0; c < 256; c += 4)
                {
                    float* pC = cb + c * 8;
                    var diff0 = Avx.Subtract(qv, Vector256.Load(pC));
                    var diff1 = Avx.Subtract(qv, Vector256.Load(pC + 8));
                    var diff2 = Avx.Subtract(qv, Vector256.Load(pC + 16));
                    var diff3 = Avx.Subtract(qv, Vector256.Load(pC + 24));

                    float d0 = Vector256.Sum(Avx.Multiply(diff0, diff0));
                    float d1 = Vector256.Sum(Avx.Multiply(diff1, diff1));
                    float d2 = Vector256.Sum(Avx.Multiply(diff2, diff2));
                    float d3 = Vector256.Sum(Avx.Multiply(diff3, diff3));

                    if (d0 < bestDist) { bestDist = d0; bestC = c; }
                    if (d1 < bestDist) { bestDist = d1; bestC = c + 1; }
                    if (d2 < bestDist) { bestDist = d2; bestC = c + 2; }
                    if (d3 < bestDist) { bestDist = d3; bestC = c + 3; }
                }
                return bestC;
            }

            if (subDim == 4 && Vector128.IsHardwareAccelerated)
            {
                var qv = Vector128.Load(pSub);
                float* cb = pCodebooks + codebookOffset;
                for (int c = 0; c < 256; c += 4)
                {
                    float* pC = cb + c * 4;
                    var diff0 = Vector128.Subtract(qv, Vector128.Load(pC));
                    var diff1 = Vector128.Subtract(qv, Vector128.Load(pC + 4));
                    var diff2 = Vector128.Subtract(qv, Vector128.Load(pC + 8));
                    var diff3 = Vector128.Subtract(qv, Vector128.Load(pC + 12));

                    float d0 = Vector128.Sum(Vector128.Multiply(diff0, diff0));
                    float d1 = Vector128.Sum(Vector128.Multiply(diff1, diff1));
                    float d2 = Vector128.Sum(Vector128.Multiply(diff2, diff2));
                    float d3 = Vector128.Sum(Vector128.Multiply(diff3, diff3));

                    if (d0 < bestDist) { bestDist = d0; bestC = c; }
                    if (d1 < bestDist) { bestDist = d1; bestC = c + 1; }
                    if (d2 < bestDist) { bestDist = d2; bestC = c + 2; }
                    if (d3 < bestDist) { bestDist = d3; bestC = c + 3; }
                }
                return bestC;
            }
        }

        for (int c = 0; c < 256; c++)
        {
            ReadOnlySpan<float> centroid = _pqCodebooks.AsSpan(codebookOffset + c * subDim, subDim);
            float d = DistanceKernels.L2DistanceSquared(subVector, centroid);
            if (d < bestDist)
            {
                bestDist = d;
                bestC = c;
            }
        }
        return bestC;
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposeFlag, 1) != 0) return;

        try
        {
            _rwLock.EnterWriteLock();
        }
        catch (ObjectDisposedException)
        {
            return;
        }

        try
        {
            if (_disposed) return;
            Volatile.Write(ref _disposed, true);
        }
        finally
        {
            _rwLock.ExitWriteLock();
            _rwLock.Dispose();
        }
    }
}
