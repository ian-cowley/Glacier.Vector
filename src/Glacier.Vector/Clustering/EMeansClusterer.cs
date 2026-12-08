namespace Glacier.Vector.Clustering;

using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Threading.Tasks;
using Glacier.Vector.Compute;
using Glacier.Vector.Core;
using Glacier.Vector.Storage;

/// <summary>
/// Configuration options for Meta <c>e-means</c> (arXiv:2611.09501) mini-batch EMA K-means clustering.
/// Default parameters follow the paper's empirical Table 2 scaling laws with zero manual tuning required.
/// </summary>
public sealed class EMeansOptions
{
    /// <summary>
    /// Total pass budget in epochs (paper sweet spot: 1.4 to 2.6; default 2.0).
    /// </summary>
    public double Epochs { get; set; } = 2.0;

    /// <summary>
    /// Deterministic PRNG seed for Fisher-Yates shuffling, initialization, and dead-cluster splitting.
    /// </summary>
    public int Seed { get; set; } = 1337;

    /// <summary>
    /// Number of mini-batch steps between periodic dead-cluster revival checks (paper default: 5).
    /// </summary>
    public int RevivalInterval { get; set; } = 5;

    /// <summary>
    /// Clusters whose EMA count falls at or below <c>DeadCountFraction * meanCount</c> are revived
    /// by splitting a donor cluster chosen proportionally to its EMA count.
    /// </summary>
    public float DeadCountFraction { get; set; } = 0.05f;

    /// <summary>
    /// Fraction of total steps after which dead-cluster revival stops so centroids finalize cleanly.
    /// </summary>
    public double RevivalCutoffFraction { get; set; } = 0.75;

    /// <summary>
    /// Cosine annealing floor factor <c>epsilon</c> (paper default: 0.1).
    /// </summary>
    public float CosineMinFactor { get; set; } = 0.1f;

    /// <summary>
    /// When true, executes one concluding exact-mean finalization pass over all training vectors.
    /// </summary>
    public bool UseFinalizationPass { get; set; } = false;

    /// <summary>
    /// Optional explicit mini-batch size override. When null, computed from Table 2 scaling laws.
    /// </summary>
    public int? BatchSizeOverride { get; set; }

    /// <summary>
    /// Optional explicit initial EMA step size <c>alpha_0</c> override in (0, 1].
    /// When null, computed from Table 2 scaling laws.
    /// </summary>
    public float? InitialAlphaOverride { get; set; }

    /// <summary>
    /// Full-batch Lloyd iterations (with proportional-split revival) used when falling back on
    /// small datasets where <c>vectorCount &lt; 4 * clusterCount</c> or <c>vectorCount &lt; 256</c>.
    /// </summary>
    public int SmallDatasetFullBatchIterations { get; set; } = 8;

    /// <summary>
    /// Validates that input vectors contain only finite values (guards against NaN/Infinity poisoning).
    /// </summary>
    public bool ValidateFinite { get; set; } = true;

    internal void Validate()
    {
        if (!double.IsFinite(Epochs) || Epochs <= 0.0)
            throw new ArgumentOutOfRangeException(nameof(Epochs), "Epochs must be finite and greater than 0.");
        if (RevivalInterval < 0)
            throw new ArgumentOutOfRangeException(nameof(RevivalInterval), "RevivalInterval cannot be negative.");
        if (!float.IsFinite(DeadCountFraction) || DeadCountFraction < 0f || DeadCountFraction >= 1f)
            throw new ArgumentOutOfRangeException(nameof(DeadCountFraction), "DeadCountFraction must be in [0, 1).");
        if (!double.IsFinite(RevivalCutoffFraction) || RevivalCutoffFraction < 0.0 || RevivalCutoffFraction > 1.0)
            throw new ArgumentOutOfRangeException(nameof(RevivalCutoffFraction), "RevivalCutoffFraction must be in [0, 1].");
        if (!float.IsFinite(CosineMinFactor) || CosineMinFactor <= 0f || CosineMinFactor > 1f)
            throw new ArgumentOutOfRangeException(nameof(CosineMinFactor), "CosineMinFactor must be in (0, 1].");
        if (BatchSizeOverride.HasValue && BatchSizeOverride.Value < 1)
            throw new ArgumentOutOfRangeException(nameof(BatchSizeOverride), "BatchSizeOverride must be >= 1.");
        if (InitialAlphaOverride.HasValue && (!float.IsFinite(InitialAlphaOverride.Value) || InitialAlphaOverride.Value <= 0f || InitialAlphaOverride.Value > 1f))
            throw new ArgumentOutOfRangeException(nameof(InitialAlphaOverride), "InitialAlphaOverride must be in (0, 1].");
        if (SmallDatasetFullBatchIterations < 1)
            throw new ArgumentOutOfRangeException(nameof(SmallDatasetFullBatchIterations), "SmallDatasetFullBatchIterations must be >= 1.");
    }
}

/// <summary>
/// Result of an <see cref="EMeansClusterer"/> training run, including learned centroids and diagnostics.
/// </summary>
public sealed class EMeansResult
{
    public float[] Centroids { get; }
    public int ClusterCount { get; }
    public int Dimensions { get; }
    public int BatchSize { get; }
    public float InitialAlpha { get; }
    public int StepsExecuted { get; }
    public int DeadClusterRevivals { get; }
    public bool UsedSmallDatasetFallback { get; }
    public float[] FinalEmaCounts { get; }

    internal EMeansResult(
        float[] centroids,
        int clusterCount,
        int dimensions,
        int batchSize,
        float initialAlpha,
        int stepsExecuted,
        int deadClusterRevivals,
        bool usedSmallDatasetFallback,
        float[] finalEmaCounts)
    {
        Centroids = centroids;
        ClusterCount = clusterCount;
        Dimensions = dimensions;
        BatchSize = batchSize;
        InitialAlpha = initialAlpha;
        StepsExecuted = stepsExecuted;
        DeadClusterRevivals = deadClusterRevivals;
        UsedSmallDatasetFallback = usedSmallDatasetFallback;
        FinalEmaCounts = finalEmaCounts;
    }
}

/// <summary>
/// SIMD-accelerated implementation of Meta <c>e-means</c> (arXiv:2611.09501):
/// mini-batch Exponential Moving Average (EMA) K-means with empirical Table 2 scaling laws,
/// cosine step-size annealing, zero-bias EMA sufficient statistics, proportional-split dead-cluster
/// revival, automatic small-dataset fallback, streaming <see cref="IVectorStorage"/> training,
/// and stateful online <see cref="UpdateBatch"/> support.
/// </summary>
public sealed unsafe class EMeansClusterer
{
    private const double LargeScaleThreshold = 2_000_000.0;
    private const double BatchScaleSmall = 0.035;
    private const double BatchScaleLarge = 0.0044;
    private const double AlphaScale = 0.824;

    public int Dimensions { get; }
    public int ClusterCount { get; }
    public bool IsInitialized { get; private set; }
    public int StepsExecuted { get; private set; }
    public int DeadClusterRevivals { get; private set; }

    public ReadOnlySpan<float> Centroids => _centroids;
    public ReadOnlySpan<float> EmaCounts => _emaCounts;

    private readonly float[] _centroids;
    private readonly float[] _emaSums;
    private readonly float[] _emaCounts;
    private readonly float[] _centroidNormSq;
    private readonly Random _rng;

    public EMeansClusterer(int dimensions, int clusterCount, int seed = 1337)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(dimensions, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(clusterCount, 1);

        Dimensions = dimensions;
        ClusterCount = clusterCount;
        int totalFloats = checked((int)((long)clusterCount * dimensions));
        _centroids = new float[totalFloats];
        _emaSums = new float[totalFloats];
        _emaCounts = new float[clusterCount];
        _centroidNormSq = new float[clusterCount];
        _rng = new Random(seed);
    }

    /// <summary>
    /// Computes the optimal mini-batch size <c>B</c> from Meta e-means Table 2 scaling law:
    /// <c>B = c_B * k^0.13 * n^0.88 * T^0.81</c>, where <c>c_B = 0.035</c> (<c>0.0044</c> for <c>n &gt; 2M</c>).
    /// </summary>
    public static int ComputeOptimalBatchSize(int vectorCount, int clusterCount, double epochs = 2.0)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(vectorCount, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(clusterCount, 1);
        if (!double.IsFinite(epochs) || epochs <= 0.0)
            throw new ArgumentOutOfRangeException(nameof(epochs));

        if (vectorCount <= 256)
            return vectorCount;

        double cB = vectorCount > LargeScaleThreshold ? BatchScaleLarge : BatchScaleSmall;
        double rawB = cB
            * Math.Pow(clusterCount, 0.13)
            * Math.Pow(vectorCount, 0.88)
            * Math.Pow(epochs, 0.81);

        int minB = Math.Min(vectorCount, Math.Max(256, Math.Min(clusterCount * 2, vectorCount)));
        int maxB = Math.Max(minB, vectorCount / 2);
        return (int)Math.Clamp(Math.Round(rawB), minB, maxB);
    }

    /// <summary>
    /// Computes the optimal initial EMA step size <c>alpha_0</c> from Meta e-means Table 2 scaling law:
    /// <c>alpha_0 = min(0.824 * k^-0.46 * B^0.90 * n^-0.45 * T^-0.11, 1.0)</c>.
    /// </summary>
    public static float ComputeInitialAlpha(int vectorCount, int clusterCount, int batchSize, double epochs = 2.0)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(vectorCount, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(clusterCount, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(batchSize, 1);
        if (!double.IsFinite(epochs) || epochs <= 0.0)
            throw new ArgumentOutOfRangeException(nameof(epochs));

        double rawAlpha = AlphaScale
            * Math.Pow(clusterCount, -0.46)
            * Math.Pow(batchSize, 0.90)
            * Math.Pow(vectorCount, -0.45)
            * Math.Pow(epochs, -0.11);

        return (float)Math.Clamp(rawAlpha, 0.05, 1.0);
    }

    /// <summary>
    /// Computes the cosine-annealed EMA step size at step <paramref name="step"/> of <paramref name="totalSteps"/>:
    /// <c>alpha(t) = alpha_0 * (eps + (1 - eps) * 0.5 * (1 + cos(pi * t / (M - 1))))</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float ComputeCosineAlpha(float initialAlpha, int step, int totalSteps, float minFactor = 0.1f)
    {
        double progress = totalSteps > 1 ? Math.Clamp((double)step / (totalSteps - 1), 0.0, 1.0) : 1.0;
        double schedule = minFactor + (1.0 - minFactor) * 0.5 * (1.0 + Math.Cos(Math.PI * progress));
        return (float)Math.Clamp(initialAlpha * schedule, 1e-5, 1.0);
    }

    /// <summary>
    /// Initializes centroids from random samples in <paramref name="samples"/> and resets EMA sufficient statistics to zero.
    /// </summary>
    public void InitializeFromSamples(ReadOnlySpan<float> samples, int sampleCount, bool validateFinite = true)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(sampleCount, 1);
        long required = (long)sampleCount * Dimensions;
        if (samples.Length < required)
            throw new ArgumentException($"samples length ({samples.Length}) is smaller than sampleCount * Dimensions ({required}).", nameof(samples));

        if (validateFinite)
            ValidateSpanFinite(samples.Slice(0, checked((int)required)), nameof(samples));

        Array.Clear(_emaSums);
        Array.Clear(_emaCounts);
        StepsExecuted = 0;
        DeadClusterRevivals = 0;

        int[] perm = ArrayPool<int>.Shared.Rent(sampleCount);
        try
        {
            for (int i = 0; i < sampleCount; i++) perm[i] = i;
            Shuffle(perm.AsSpan(0, sampleCount), _rng);

            for (int c = 0; c < ClusterCount; c++)
            {
                int srcIdx = perm[c % sampleCount];
                ReadOnlySpan<float> src = samples.Slice(checked((int)((long)srcIdx * Dimensions)), Dimensions);
                Span<float> dst = _centroids.AsSpan(c * Dimensions, Dimensions);
                src.CopyTo(dst);

                // When sampleCount < ClusterCount, apply tiny deterministic perturbation to duplicate seeds
                if (c >= sampleCount)
                {
                    PerturbCentroid(dst, c, _rng);
                }
            }

            RefreshCentroidNorms();
            IsInitialized = true;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(perm);
        }
    }

    /// <summary>
    /// Performs one stateful online mini-batch EMA update over <paramref name="batch"/>.
    /// Automatically initializes centroids on the first call if <see cref="IsInitialized"/> is false.
    /// </summary>
    public void UpdateBatch(
        ReadOnlySpan<float> batch,
        int vectorCount,
        float alpha,
        bool allowDeadClusterRevival = true,
        float deadCountFraction = 0.05f,
        bool validateFinite = true)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(vectorCount, 1);
        if (!float.IsFinite(alpha) || alpha <= 0f || alpha > 1f)
            throw new ArgumentOutOfRangeException(nameof(alpha), "alpha must be in (0, 1].");
        if (!float.IsFinite(deadCountFraction) || deadCountFraction < 0f || deadCountFraction >= 1f)
            throw new ArgumentOutOfRangeException(nameof(deadCountFraction), "deadCountFraction must be in [0, 1).");

        long required = (long)vectorCount * Dimensions;
        if (batch.Length < required)
            throw new ArgumentException($"batch length ({batch.Length}) is smaller than vectorCount * Dimensions ({required}).", nameof(batch));

        if (validateFinite)
            ValidateSpanFinite(batch.Slice(0, checked((int)required)), nameof(batch));

        if (!IsInitialized)
        {
            InitializeFromSamples(batch, vectorCount, validateFinite: false);
        }

        int k = ClusterCount;
        int d = Dimensions;
        int centroidFloats = k * d;
        float[] batchSums = ArrayPool<float>.Shared.Rent(centroidFloats);
        int[] batchCounts = ArrayPool<int>.Shared.Rent(k);

        try
        {
            fixed (float* pBatch = batch)
            fixed (float* pCentroids = _centroids)
            fixed (float* pNormSq = _centroidNormSq)
            {
                AssignAndAccumulateContiguous(
                    pBatch,
                    indices: null,
                    startOffset: 0,
                    batchCount: vectorCount,
                    d: d,
                    k: k,
                    pCentroids: pCentroids,
                    pCNormSq: pNormSq,
                    batchSums: batchSums,
                    batchCounts: batchCounts,
                    allowParallel: true);
            }

            ApplyEmaUpdate(batchSums, batchCounts, alpha);
            StepsExecuted++;

            if (allowDeadClusterRevival && k > 1)
            {
                DeadClusterRevivals += ReviveDeadClusters(_centroids, _emaSums, _emaCounts, k, d, deadCountFraction, _rng);
            }

            RefreshCentroidNorms();
        }
        finally
        {
            ArrayPool<float>.Shared.Return(batchSums);
            ArrayPool<int>.Shared.Return(batchCounts);
        }
    }

    /// <summary>
    /// Returns the index of the nearest centroid (minimum squared L2 distance) to <paramref name="vector"/>.
    /// </summary>
    public int AssignNearest(ReadOnlySpan<float> vector)
    {
        if (!IsInitialized)
            throw new InvalidOperationException("Clusterer has not been initialized.");
        if (vector.Length != Dimensions)
            throw new ArgumentException($"Expected vector of dimension {Dimensions}, got {vector.Length}.", nameof(vector));

        fixed (float* pVec = vector)
        fixed (float* pCentroids = _centroids)
        fixed (float* pNormSq = _centroidNormSq)
        {
            return FindNearestCentroidNormTrick(pVec, pCentroids, pNormSq, ClusterCount, Dimensions);
        }
    }

    /// <summary>
    /// Copies the current learned centroids into <paramref name="destination"/>.
    /// </summary>
    public void CopyCentroidsTo(Span<float> destination)
    {
        if (destination.Length < _centroids.Length)
            throw new ArgumentException($"Destination length ({destination.Length}) is smaller than ClusterCount * Dimensions ({_centroids.Length}).", nameof(destination));
        _centroids.AsSpan().CopyTo(destination);
    }

    /// <summary>
    /// Fits <paramref name="clusterCount"/> centroids on a contiguous in-memory dataset using Meta e-means
    /// (with automatic small-dataset fallback and proportional-split dead-cluster revival).
    /// </summary>
    public static EMeansResult Fit(
        ReadOnlySpan<float> data,
        int vectorCount,
        int dimensions,
        int clusterCount,
        EMeansOptions? options = null)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(vectorCount, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(dimensions, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(clusterCount, 1);

        long required = (long)vectorCount * dimensions;
        if (data.Length < required)
            throw new ArgumentException($"data length ({data.Length}) is smaller than vectorCount * dimensions ({required}).", nameof(data));

        EMeansOptions opts = options ?? new EMeansOptions();
        opts.Validate();

        if (opts.ValidateFinite)
            ValidateSpanFinite(data.Slice(0, checked((int)required)), nameof(data));

        // Fast path: K == 1 -> exact arithmetic mean in 1 pass
        if (clusterCount == 1)
        {
            float[] mean = ComputeSingleCentroidMean(data, vectorCount, dimensions);
            return new EMeansResult(
                centroids: mean,
                clusterCount: 1,
                dimensions: dimensions,
                batchSize: vectorCount,
                initialAlpha: 1.0f,
                stepsExecuted: 1,
                deadClusterRevivals: 0,
                usedSmallDatasetFallback: true,
                finalEmaCounts: new[] { (float)vectorCount });
        }

        var rng = new Random(opts.Seed);
        int centroidFloats = checked((int)((long)clusterCount * dimensions));
        float[] centroids = new float[centroidFloats];
        float[] emaSums = new float[centroidFloats];
        float[] emaCounts = new float[clusterCount];
        float[] cNormSq = ArrayPool<float>.Shared.Rent(clusterCount);
        int[] perm = ArrayPool<int>.Shared.Rent(vectorCount);
        float[] batchSums = ArrayPool<float>.Shared.Rent(centroidFloats);
        int[] batchCounts = ArrayPool<int>.Shared.Rent(clusterCount);

        try
        {
            for (int i = 0; i < vectorCount; i++) perm[i] = i;
            Shuffle(perm.AsSpan(0, vectorCount), rng);

            // Random sample initialization (zero initial EMA mass -> zero bias on first update)
            for (int c = 0; c < clusterCount; c++)
            {
                int idx = perm[c % vectorCount];
                ReadOnlySpan<float> src = data.Slice(checked((int)((long)idx * dimensions)), dimensions);
                Span<float> dst = centroids.AsSpan(c * dimensions, dimensions);
                src.CopyTo(dst);
                if (c >= vectorCount)
                    PerturbCentroid(dst, c, rng);
            }

            bool smallDataset = !opts.BatchSizeOverride.HasValue && (vectorCount < 256 || vectorCount < clusterCount * 4);
            int revivals = 0;
            int stepsExecuted = 0;
            int batchSize;
            float alpha0;

            fixed (float* pData = data)
            fixed (float* pCentroids = centroids)
            fixed (float* pNormSq = cNormSq)
            {
                if (smallDataset)
                {
                    batchSize = vectorCount;
                    alpha0 = 1.0f;
                    int iters = opts.SmallDatasetFullBatchIterations;
                    int cutoff = (int)Math.Floor(iters * opts.RevivalCutoffFraction);

                    for (int it = 0; it < iters; it++)
                    {
                        ComputeNormsSquared(pCentroids, pNormSq, clusterCount, dimensions);
                        AssignAndAccumulateContiguous(
                            pData,
                            indices: null,
                            startOffset: 0,
                            batchCount: vectorCount,
                            d: dimensions,
                            k: clusterCount,
                            pCentroids: pCentroids,
                            pCNormSq: pNormSq,
                            batchSums: batchSums,
                            batchCounts: batchCounts,
                            allowParallel: true);

                        for (int c = 0; c < clusterCount; c++)
                        {
                            int cnt = batchCounts[c];
                            emaCounts[c] = cnt;
                            if (cnt > 0)
                            {
                                Span<float> bSum = batchSums.AsSpan(c * dimensions, dimensions);
                                bSum.CopyTo(emaSums.AsSpan(c * dimensions, dimensions));
                                ScaleInto(bSum, centroids.AsSpan(c * dimensions, dimensions), 1.0f / cnt);
                            }
                        }

                        stepsExecuted++;

                        if (it < cutoff && opts.RevivalInterval > 0)
                        {
                            revivals += ReviveDeadClusters(centroids, emaSums, emaCounts, clusterCount, dimensions, 0.0f, rng);
                        }
                    }
                }
                else
                {
                    batchSize = opts.BatchSizeOverride.HasValue
                        ? Math.Clamp(opts.BatchSizeOverride.Value, 1, vectorCount)
                        : ComputeOptimalBatchSize(vectorCount, clusterCount, opts.Epochs);

                    alpha0 = opts.InitialAlphaOverride.HasValue
                        ? opts.InitialAlphaOverride.Value
                        : ComputeInitialAlpha(vectorCount, clusterCount, batchSize, opts.Epochs);

                    int totalSteps = Math.Max(2, (int)Math.Round((opts.Epochs * vectorCount) / batchSize));
                    int revivalCutoff = (int)(totalSteps * opts.RevivalCutoffFraction);
                    int cursor = 0;

                    for (int step = 0; step < totalSteps; step++)
                    {
                        float alpha = ComputeCosineAlpha(alpha0, step, totalSteps, opts.CosineMinFactor);
                        ComputeNormsSquared(pCentroids, pNormSq, clusterCount, dimensions);

                        if (cursor + batchSize > vectorCount)
                        {
                            Shuffle(perm.AsSpan(0, vectorCount), rng);
                            cursor = 0;
                        }

                        int curBase = cursor;
                        cursor += batchSize;

                        AssignAndAccumulateContiguous(
                            pData,
                            indices: perm,
                            startOffset: curBase,
                            batchCount: batchSize,
                            d: dimensions,
                            k: clusterCount,
                            pCentroids: pCentroids,
                            pCNormSq: pNormSq,
                            batchSums: batchSums,
                            batchCounts: batchCounts,
                            allowParallel: true);

                        ApplyEmaUpdateStatic(centroids, emaSums, emaCounts, batchSums, batchCounts, clusterCount, dimensions, alpha);
                        stepsExecuted++;

                        if (opts.RevivalInterval > 0 &&
                            step >= 2 &&
                            (step % opts.RevivalInterval == 0) &&
                            step < revivalCutoff)
                        {
                            revivals += ReviveDeadClusters(centroids, emaSums, emaCounts, clusterCount, dimensions, opts.DeadCountFraction, rng);
                        }
                    }

                    if (opts.UseFinalizationPass)
                    {
                        ComputeNormsSquared(pCentroids, pNormSq, clusterCount, dimensions);
                        AssignAndAccumulateContiguous(
                            pData,
                            indices: null,
                            startOffset: 0,
                            batchCount: vectorCount,
                            d: dimensions,
                            k: clusterCount,
                            pCentroids: pCentroids,
                            pCNormSq: pNormSq,
                            batchSums: batchSums,
                            batchCounts: batchCounts,
                            allowParallel: true);

                        for (int c = 0; c < clusterCount; c++)
                        {
                            int cnt = batchCounts[c];
                            if (cnt > 0)
                            {
                                emaCounts[c] = cnt;
                                ScaleInto(batchSums.AsSpan(c * dimensions, dimensions), centroids.AsSpan(c * dimensions, dimensions), 1.0f / cnt);
                            }
                        }
                    }
                }
            }

            return new EMeansResult(
                centroids: centroids,
                clusterCount: clusterCount,
                dimensions: dimensions,
                batchSize: batchSize,
                initialAlpha: alpha0,
                stepsExecuted: stepsExecuted,
                deadClusterRevivals: revivals,
                usedSmallDatasetFallback: smallDataset,
                finalEmaCounts: emaCounts);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(cNormSq);
            ArrayPool<int>.Shared.Return(perm);
            ArrayPool<float>.Shared.Return(batchSums);
            ArrayPool<int>.Shared.Return(batchCounts);
        }
    }

    /// <summary>
    /// Streams mini-batches directly from any <see cref="IVectorStorage"/> (including disk-backed
    /// <see cref="MmfVectorStorage"/> and <see cref="PagedVectorStorage"/>) without materializing
    /// the entire dataset into a single contiguous array.
    /// </summary>
    public static EMeansResult Fit(
        IVectorStorage storage,
        int clusterCount,
        EMeansOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(storage);
        int vectorCount = storage.Count;
        int dimensions = storage.Dimensions;
        ArgumentOutOfRangeException.ThrowIfLessThan(vectorCount, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(clusterCount, 1);

        // Fast zero-copy path when storage is backed by a single contiguous in-memory chunk
        if (storage is InMemoryVectorStorage inMem &&
            inMem.TryGetSingleChunkArray(out float[]? singleChunk, out int chunkCount) &&
            singleChunk != null &&
            chunkCount == vectorCount)
        {
            return Fit(singleChunk.AsSpan(0, checked((int)((long)vectorCount * dimensions))), vectorCount, dimensions, clusterCount, options);
        }

        EMeansOptions opts = options ?? new EMeansOptions();
        opts.Validate();

        if (clusterCount == 1)
        {
            float[] mean = ComputeSingleCentroidMeanFromStorage(storage, vectorCount, dimensions, opts.ValidateFinite);
            return new EMeansResult(
                centroids: mean,
                clusterCount: 1,
                dimensions: dimensions,
                batchSize: vectorCount,
                initialAlpha: 1.0f,
                stepsExecuted: 1,
                deadClusterRevivals: 0,
                usedSmallDatasetFallback: true,
                finalEmaCounts: new[] { (float)vectorCount });
        }

        var rng = new Random(opts.Seed);
        int centroidFloats = checked((int)((long)clusterCount * dimensions));
        float[] centroids = new float[centroidFloats];
        float[] emaSums = new float[centroidFloats];
        float[] emaCounts = new float[clusterCount];
        float[] cNormSq = ArrayPool<float>.Shared.Rent(clusterCount);
        int[] perm = ArrayPool<int>.Shared.Rent(vectorCount);
        float[] batchSums = ArrayPool<float>.Shared.Rent(centroidFloats);
        int[] batchCounts = ArrayPool<int>.Shared.Rent(clusterCount);

        bool smallDataset = !opts.BatchSizeOverride.HasValue && (vectorCount < 256 || vectorCount < clusterCount * 4);
        int batchSize = smallDataset
            ? vectorCount
            : (opts.BatchSizeOverride.HasValue
                ? Math.Clamp(opts.BatchSizeOverride.Value, 1, vectorCount)
                : ComputeOptimalBatchSize(vectorCount, clusterCount, opts.Epochs));

        // Stage one mini-batch at a time so peak memory is O(B * D), never O(N * D)
        int stageLen = checked((int)((long)batchSize * dimensions));
        float[] batchStage = ArrayPool<float>.Shared.Rent(stageLen);

        try
        {
            for (int i = 0; i < vectorCount; i++) perm[i] = i;
            Shuffle(perm.AsSpan(0, vectorCount), rng);

            for (int c = 0; c < clusterCount; c++)
            {
                int idx = perm[c % vectorCount];
                Span<float> dst = centroids.AsSpan(c * dimensions, dimensions);
                storage.ReadVector(idx, dst);
                if (opts.ValidateFinite) ValidateSpanFinite(dst, nameof(storage));
                if (c >= vectorCount) PerturbCentroid(dst, c, rng);
            }

            int revivals = 0;
            int stepsExecuted = 0;
            float alpha0;

            fixed (float* pCentroids = centroids)
            fixed (float* pNormSq = cNormSq)
            {
                if (smallDataset)
                {
                    alpha0 = 1.0f;
                    // Materialize small dataset into batchStage once (safe since smallDataset => B == N)
                    LoadBatchFromStorage(storage, perm.AsSpan(0, vectorCount), batchStage, dimensions, opts.ValidateFinite);

                    int iters = opts.SmallDatasetFullBatchIterations;
                    int cutoff = (int)Math.Floor(iters * opts.RevivalCutoffFraction);

                    fixed (float* pStage = batchStage)
                    {
                        for (int it = 0; it < iters; it++)
                        {
                            ComputeNormsSquared(pCentroids, pNormSq, clusterCount, dimensions);
                            AssignAndAccumulateContiguous(
                                pStage,
                                indices: null,
                                startOffset: 0,
                                batchCount: vectorCount,
                                d: dimensions,
                                k: clusterCount,
                                pCentroids: pCentroids,
                                pCNormSq: pNormSq,
                                batchSums: batchSums,
                                batchCounts: batchCounts,
                                allowParallel: true);

                            for (int c = 0; c < clusterCount; c++)
                            {
                                int cnt = batchCounts[c];
                                emaCounts[c] = cnt;
                                if (cnt > 0)
                                {
                                    Span<float> bSum = batchSums.AsSpan(c * dimensions, dimensions);
                                    bSum.CopyTo(emaSums.AsSpan(c * dimensions, dimensions));
                                    ScaleInto(bSum, centroids.AsSpan(c * dimensions, dimensions), 1.0f / cnt);
                                }
                            }

                            stepsExecuted++;

                            if (it < cutoff && opts.RevivalInterval > 0)
                                revivals += ReviveDeadClusters(centroids, emaSums, emaCounts, clusterCount, dimensions, 0.0f, rng);
                        }
                    }
                }
                else
                {
                    alpha0 = opts.InitialAlphaOverride.HasValue
                        ? opts.InitialAlphaOverride.Value
                        : ComputeInitialAlpha(vectorCount, clusterCount, batchSize, opts.Epochs);

                    int totalSteps = Math.Max(2, (int)Math.Round((opts.Epochs * vectorCount) / batchSize));
                    int revivalCutoff = (int)(totalSteps * opts.RevivalCutoffFraction);
                    int cursor = 0;

                    fixed (float* pStage = batchStage)
                    {
                        for (int step = 0; step < totalSteps; step++)
                        {
                            float alpha = ComputeCosineAlpha(alpha0, step, totalSteps, opts.CosineMinFactor);
                            ComputeNormsSquared(pCentroids, pNormSq, clusterCount, dimensions);

                            if (cursor + batchSize > vectorCount)
                            {
                                Shuffle(perm.AsSpan(0, vectorCount), rng);
                                cursor = 0;
                            }

                            LoadBatchFromStorage(storage, perm.AsSpan(cursor, batchSize), batchStage, dimensions, opts.ValidateFinite);
                            cursor += batchSize;

                            AssignAndAccumulateContiguous(
                                pStage,
                                indices: null,
                                startOffset: 0,
                                batchCount: batchSize,
                                d: dimensions,
                                k: clusterCount,
                                pCentroids: pCentroids,
                                pCNormSq: pNormSq,
                                batchSums: batchSums,
                                batchCounts: batchCounts,
                                allowParallel: true);

                            ApplyEmaUpdateStatic(centroids, emaSums, emaCounts, batchSums, batchCounts, clusterCount, dimensions, alpha);
                            stepsExecuted++;

                            if (opts.RevivalInterval > 0 &&
                                step >= 2 &&
                                (step % opts.RevivalInterval == 0) &&
                                step < revivalCutoff)
                            {
                                revivals += ReviveDeadClusters(centroids, emaSums, emaCounts, clusterCount, dimensions, opts.DeadCountFraction, rng);
                            }
                        }

                        if (opts.UseFinalizationPass)
                        {
                            ComputeNormsSquared(pCentroids, pNormSq, clusterCount, dimensions);
                            Array.Clear(batchSums, 0, centroidFloats);
                            Array.Clear(batchCounts, 0, clusterCount);

                            float[] chunkSums = ArrayPool<float>.Shared.Rent(centroidFloats);
                            int[] chunkCounts = ArrayPool<int>.Shared.Rent(clusterCount);
                            try
                            {
                                for (int offset = 0; offset < vectorCount; offset += batchSize)
                                {
                                    int take = Math.Min(batchSize, vectorCount - offset);
                                    for (int i = 0; i < take; i++)
                                        storage.ReadVector(offset + i, batchStage.AsSpan(i * dimensions, dimensions));

                                    AssignAndAccumulateContiguous(
                                        pStage,
                                        indices: null,
                                        startOffset: 0,
                                        batchCount: take,
                                        d: dimensions,
                                        k: clusterCount,
                                        pCentroids: pCentroids,
                                        pCNormSq: pNormSq,
                                        batchSums: chunkSums,
                                        batchCounts: chunkCounts,
                                        allowParallel: true);

                                    for (int c = 0; c < clusterCount; c++) batchCounts[c] += chunkCounts[c];
                                    AccumulateVector(batchSums.AsSpan(0, centroidFloats), chunkSums.AsSpan(0, centroidFloats));
                                }

                                for (int c = 0; c < clusterCount; c++)
                                {
                                    int cnt = batchCounts[c];
                                    if (cnt > 0)
                                    {
                                        emaCounts[c] = cnt;
                                        ScaleInto(batchSums.AsSpan(c * dimensions, dimensions), centroids.AsSpan(c * dimensions, dimensions), 1.0f / cnt);
                                    }
                                }
                            }
                            finally
                            {
                                ArrayPool<float>.Shared.Return(chunkSums);
                                ArrayPool<int>.Shared.Return(chunkCounts);
                            }
                        }
                    }
                }
            }

            return new EMeansResult(
                centroids: centroids,
                clusterCount: clusterCount,
                dimensions: dimensions,
                batchSize: batchSize,
                initialAlpha: alpha0,
                stepsExecuted: stepsExecuted,
                deadClusterRevivals: revivals,
                usedSmallDatasetFallback: smallDataset,
                finalEmaCounts: emaCounts);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(batchStage);
            ArrayPool<float>.Shared.Return(cNormSq);
            ArrayPool<int>.Shared.Return(perm);
            ArrayPool<float>.Shared.Return(batchSums);
            ArrayPool<int>.Shared.Return(batchCounts);
        }
    }

    /// <summary>
    /// Internal high-speed helper for training a single PQ sub-vector codebook directly from a strided
    /// matrix <c>[vectorCount, fullDims]</c> without extracting a dense sub-vector copy.
    /// Designed to be called concurrently across sub-vector indices <c>m = 0..M-1</c>.
    /// </summary>
    internal static int FitStridedSubspace(
        float* dataPtr,
        int vectorCount,
        int fullDims,
        int subOffset,
        int subDim,
        int clusterCount,
        float[] destCodebook,
        int destOffset,
        double epochs,
        int seed)
    {
        var rng = new Random(seed);
        int cbLen = clusterCount * subDim;
        float[] emaSums = ArrayPool<float>.Shared.Rent(cbLen);
        float[] emaCounts = ArrayPool<float>.Shared.Rent(clusterCount);
        float[] bSums = ArrayPool<float>.Shared.Rent(cbLen);
        int[] bCounts = ArrayPool<int>.Shared.Rent(clusterCount);
        int[] perm = ArrayPool<int>.Shared.Rent(vectorCount);

        try
        {
            Array.Clear(emaSums, 0, cbLen);
            Array.Clear(emaCounts, 0, clusterCount);
            for (int i = 0; i < vectorCount; i++) perm[i] = i;
            Shuffle(perm.AsSpan(0, vectorCount), rng);

            for (int c = 0; c < clusterCount; c++)
            {
                int idx = perm[c % vectorCount];
                var src = new ReadOnlySpan<float>(dataPtr + (long)idx * fullDims + subOffset, subDim);
                Span<float> dst = destCodebook.AsSpan(destOffset + c * subDim, subDim);
                src.CopyTo(dst);
                if (c >= vectorCount) PerturbCentroid(dst, c, rng);
            }

            bool small = vectorCount < 256 || vectorCount < clusterCount * 4;
            int revivals = 0;

            fixed (float* pCbBase = destCodebook)
            {
                float* pCb = pCbBase + destOffset;

                if (small)
                {
                    int iters = 6;
                    for (int it = 0; it < iters; it++)
                    {
                        Array.Clear(bSums, 0, cbLen);
                        Array.Clear(bCounts, 0, clusterCount);
                        for (int i = 0; i < vectorCount; i++)
                        {
                            float* pSub = dataPtr + (long)i * fullDims + subOffset;
                            int bestC = FindNearestSubVectorFast(pSub, pCb, clusterCount, subDim);
                            bCounts[bestC]++;
                            int o = bestC * subDim;
                            for (int j = 0; j < subDim; j++) bSums[o + j] += pSub[j];
                        }

                        for (int c = 0; c < clusterCount; c++)
                        {
                            int cnt = bCounts[c];
                            emaCounts[c] = cnt;
                            if (cnt > 0)
                            {
                                float inv = 1.0f / cnt;
                                int o = c * subDim;
                                for (int j = 0; j < subDim; j++)
                                {
                                    emaSums[o + j] = bSums[o + j];
                                    pCb[o + j] = bSums[o + j] * inv;
                                }
                            }
                        }

                        if (it < iters - 1)
                        {
                            revivals += ReviveDeadClustersSpan(
                                destCodebook.AsSpan(destOffset, cbLen),
                                emaSums.AsSpan(0, cbLen),
                                emaCounts.AsSpan(0, clusterCount),
                                clusterCount,
                                subDim,
                                deadCountFraction: 0.0f,
                                rng);
                        }
                    }

                    return revivals;
                }

                int batchSize = ComputeOptimalBatchSize(vectorCount, clusterCount, epochs);
                float alpha0 = ComputeInitialAlpha(vectorCount, clusterCount, batchSize, epochs);
                int totalSteps = Math.Max(2, (int)Math.Round((epochs * vectorCount) / batchSize));
                int revivalCutoff = (int)(totalSteps * 0.75);
                int cursor = 0;

                for (int step = 0; step < totalSteps; step++)
                {
                    float alpha = ComputeCosineAlpha(alpha0, step, totalSteps, 0.1f);
                    float gamma = 1.0f - alpha;

                    if (cursor + batchSize > vectorCount)
                    {
                        Shuffle(perm.AsSpan(0, vectorCount), rng);
                        cursor = 0;
                    }

                    int curBase = cursor;
                    cursor += batchSize;

                    Array.Clear(bSums, 0, cbLen);
                    Array.Clear(bCounts, 0, clusterCount);

                    for (int b = 0; b < batchSize; b++)
                    {
                        int idx = perm[curBase + b];
                        float* pSub = dataPtr + (long)idx * fullDims + subOffset;
                        int bestC = FindNearestSubVectorFast(pSub, pCb, clusterCount, subDim);
                        bCounts[bestC]++;
                        int o = bestC * subDim;
                        for (int j = 0; j < subDim; j++) bSums[o + j] += pSub[j];
                    }

                    for (int c = 0; c < clusterCount; c++)
                    {
                        int o = c * subDim;
                        float prevN = emaCounts[c];
                        float bN = bCounts[c];
                        if (prevN <= 0f)
                        {
                            if (bN > 0f)
                            {
                                emaCounts[c] = bN;
                                float inv = 1.0f / bN;
                                for (int j = 0; j < subDim; j++)
                                {
                                    float s = bSums[o + j];
                                    emaSums[o + j] = s;
                                    pCb[o + j] = s * inv;
                                }
                            }
                        }
                        else
                        {
                            float newN = gamma * prevN + alpha * bN;
                            emaCounts[c] = newN;
                            float inv = newN > 1e-6f ? 1.0f / newN : 0f;
                            for (int j = 0; j < subDim; j++)
                            {
                                float s = gamma * emaSums[o + j] + alpha * bSums[o + j];
                                emaSums[o + j] = s;
                                if (inv > 0f) pCb[o + j] = s * inv;
                            }
                        }
                    }

                    if (step >= 2 && (step % 5 == 0) && step < revivalCutoff)
                    {
                        revivals += ReviveDeadClustersSpan(
                            destCodebook.AsSpan(destOffset, cbLen),
                            emaSums.AsSpan(0, cbLen),
                            emaCounts.AsSpan(0, clusterCount),
                            clusterCount,
                            subDim,
                            deadCountFraction: 0.05f,
                            rng);
                    }
                }
            }

            return revivals;
        }
        finally
        {
            ArrayPool<float>.Shared.Return(emaSums);
            ArrayPool<float>.Shared.Return(emaCounts);
            ArrayPool<float>.Shared.Return(bSums);
            ArrayPool<int>.Shared.Return(bCounts);
            ArrayPool<int>.Shared.Return(perm);
        }
    }

    /// <summary>
    /// Revives empty or severely starved clusters by splitting donor clusters selected proportionally
    /// to their current weights, preventing zero-centroid collapse.
    /// </summary>
    internal static int ReviveDeadClusters(
        float[] centroids,
        float[] emaSums,
        float[] emaCounts,
        int k,
        int d,
        float deadCountFraction,
        Random rng)
    {
        return ReviveDeadClustersSpan(
            centroids.AsSpan(0, k * d),
            emaSums.AsSpan(0, k * d),
            emaCounts.AsSpan(0, k),
            k,
            d,
            deadCountFraction,
            rng);
    }

    private static int ReviveDeadClustersSpan(
        Span<float> centroids,
        Span<float> emaSums,
        Span<float> emaCounts,
        int k,
        int d,
        float deadCountFraction,
        Random rng)
    {
        double meanCount = 0.0;
        for (int c = 0; c < k; c++) meanCount += emaCounts[c];
        meanCount /= k;
        if (meanCount <= 0.0) return 0;

        float deadThresh = (float)(meanCount * deadCountFraction);
        int revived = 0;

        for (int c = 0; c < k; c++)
        {
            if (emaCounts[c] <= deadThresh)
            {
                double totalWeight = 0.0;
                for (int j = 0; j < k; j++)
                {
                    if (emaCounts[j] > meanCount)
                        totalWeight += emaCounts[j];
                }

                // Fallback: if no cluster strictly exceeds meanCount (e.g. uniform), pick strictly largest positive
                int donor = -1;
                if (totalWeight > 0.0)
                {
                    double r = rng.NextDouble() * totalWeight;
                    double acc = 0.0;
                    for (int j = 0; j < k; j++)
                    {
                        if (emaCounts[j] > meanCount)
                        {
                            acc += emaCounts[j];
                            if (acc >= r)
                            {
                                donor = j;
                                break;
                            }
                        }
                    }
                }
                else
                {
                    float bestCount = 0f;
                    for (int j = 0; j < k; j++)
                    {
                        if (j != c && emaCounts[j] > bestCount)
                        {
                            bestCount = emaCounts[j];
                            donor = j;
                        }
                    }
                }

                if (donor < 0 || emaCounts[donor] <= 0f)
                    break;

                float halfCount = emaCounts[donor] * 0.5f;
                emaCounts[donor] = halfCount;
                emaCounts[c] = halfCount;

                Span<float> donorCent = centroids.Slice(donor * d, d);
                Span<float> targetCent = centroids.Slice(c * d, d);
                Span<float> donorSum = emaSums.Slice(donor * d, d);
                Span<float> targetSum = emaSums.Slice(c * d, d);

                // Scale perturbation modestly relative to donor norm (safe for both unit and large-scale vectors)
                float donorNormSq = DistanceKernels.DotProduct(donorCent, donorCent);
                float epsScale = MathF.Max(1e-4f, MathF.Sqrt(donorNormSq / d) * 1e-2f);

                for (int j = 0; j < d; j++)
                {
                    float eps = (float)((rng.NextDouble() * 2.0 - 1.0) * epsScale);
                    float v = donorCent[j];
                    float dNew = v + eps;
                    float tNew = v - eps;
                    donorCent[j] = dNew;
                    targetCent[j] = tNew;
                    donorSum[j] = dNew * halfCount;
                    targetSum[j] = tNew * halfCount;
                }

                revived++;
            }
        }

        return revived;
    }

    private void RefreshCentroidNorms()
    {
        fixed (float* pC = _centroids)
        fixed (float* pN = _centroidNormSq)
        {
            ComputeNormsSquared(pC, pN, ClusterCount, Dimensions);
        }
    }

    private void ApplyEmaUpdate(float[] batchSums, int[] batchCounts, float alpha)
    {
        ApplyEmaUpdateStatic(_centroids, _emaSums, _emaCounts, batchSums, batchCounts, ClusterCount, Dimensions, alpha);
    }

    private static void ApplyEmaUpdateStatic(
        float[] centroids,
        float[] emaSums,
        float[] emaCounts,
        float[] batchSums,
        int[] batchCounts,
        int k,
        int d,
        float alpha)
    {
        float gamma = 1.0f - alpha;
        for (int c = 0; c < k; c++)
        {
            float prevN = emaCounts[c];
            float bN = batchCounts[c];
            int offset = c * d;
            Span<float> sSpan = emaSums.AsSpan(offset, d);
            ReadOnlySpan<float> bsSpan = batchSums.AsSpan(offset, d);

            if (prevN <= 0f)
            {
                if (bN > 0f)
                {
                    emaCounts[c] = bN;
                    bsSpan.CopyTo(sSpan);
                    ScaleInto(sSpan, centroids.AsSpan(offset, d), 1.0f / bN);
                }
            }
            else
            {
                float newN = gamma * prevN + alpha * bN;
                emaCounts[c] = newN;
                EmaUpdateVector(sSpan, bsSpan, gamma, alpha);
                if (newN > 1e-6f)
                {
                    ScaleInto(sSpan, centroids.AsSpan(offset, d), 1.0f / newN);
                }
            }
        }
    }

    private static void AssignAndAccumulateContiguous(
        float* pData,
        int[]? indices,
        int startOffset,
        int batchCount,
        int d,
        int k,
        float* pCentroids,
        float* pCNormSq,
        float[] batchSums,
        int[] batchCounts,
        bool allowParallel)
    {
        int centroidFloats = k * d;
        int parallelism = VectorConcurrency.GetEffectiveParallelism();
        bool useParallel = allowParallel &&
                           parallelism > 1 &&
                           batchCount >= 128 &&
                           (long)batchCount * k * d >= 65_536;

        if (!useParallel)
        {
            Array.Clear(batchSums, 0, centroidFloats);
            Array.Clear(batchCounts, 0, k);

            for (int b = 0; b < batchCount; b++)
            {
                int vecIdx = indices != null ? indices[startOffset + b] : (startOffset + b);
                float* pVec = pData + (long)vecIdx * d;
                int bestK = FindNearestCentroidNormTrick(pVec, pCentroids, pCNormSq, k, d);
                batchCounts[bestK]++;
                AccumulateVectorPtr(batchSums.AsSpan(bestK * d, d), pVec, d);
            }
            return;
        }

        int numParts = Math.Min(parallelism, Math.Max(1, batchCount / 64));
        int partSize = (batchCount + numParts - 1) / numParts;
        float[][] partSums = new float[numParts][];
        int[][] partCounts = new int[numParts][];
        for (int p = 0; p < numParts; p++)
        {
            partSums[p] = ArrayPool<float>.Shared.Rent(centroidFloats);
            partCounts[p] = ArrayPool<int>.Shared.Rent(k);
        }

        try
        {
            IntPtr dataPtr = (IntPtr)pData;
            IntPtr centPtr = (IntPtr)pCentroids;
            IntPtr normPtr = (IntPtr)pCNormSq;

            Parallel.For(0, numParts, new ParallelOptions { MaxDegreeOfParallelism = parallelism }, p =>
            {
                float* dPtr = (float*)dataPtr;
                float* cPtr = (float*)centPtr;
                float* nPtr = (float*)normPtr;
                float[] localSums = partSums[p];
                int[] localCounts = partCounts[p];
                Array.Clear(localSums, 0, centroidFloats);
                Array.Clear(localCounts, 0, k);

                int pStart = p * partSize;
                int pEnd = Math.Min(pStart + partSize, batchCount);
                for (int b = pStart; b < pEnd; b++)
                {
                    int vecIdx = indices != null ? indices[startOffset + b] : (startOffset + b);
                    float* pVec = dPtr + (long)vecIdx * d;
                    int bestK = FindNearestCentroidNormTrick(pVec, cPtr, nPtr, k, d);
                    localCounts[bestK]++;
                    AccumulateVectorPtr(localSums.AsSpan(bestK * d, d), pVec, d);
                }
            });

            // Deterministic reduction order p = 0..numParts-1
            Array.Clear(batchSums, 0, centroidFloats);
            Array.Clear(batchCounts, 0, k);
            for (int p = 0; p < numParts; p++)
            {
                int[] lc = partCounts[p];
                for (int c = 0; c < k; c++) batchCounts[c] += lc[c];
                AccumulateVector(batchSums.AsSpan(0, centroidFloats), partSums[p].AsSpan(0, centroidFloats));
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

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static int FindNearestCentroidNormTrick(
        float* pVec,
        float* pCentroids,
        float* pCNormSq,
        int k,
        int d)
    {
        int bestK = 0;
        float bestScore = float.MaxValue;
        int c = 0;

        // 4-way centroid register-blocked AVX-512F FMA kernel: loads pVec once per 4 centroids
        if (Avx512F.IsSupported && d >= 16)
        {
            for (; c <= k - 4; c += 4)
            {
                float* c0 = pCentroids + (nint)c * d;
                float* c1 = c0 + d;
                float* c2 = c1 + d;
                float* c3 = c2 + d;

                var a0 = Vector512<float>.Zero;
                var a1 = Vector512<float>.Zero;
                var a2 = Vector512<float>.Zero;
                var a3 = Vector512<float>.Zero;

                int i = 0;
                for (; i <= d - 16; i += 16)
                {
                    var v = Vector512.Load(pVec + i);
                    a0 = Avx512F.FusedMultiplyAdd(v, Vector512.Load(c0 + i), a0);
                    a1 = Avx512F.FusedMultiplyAdd(v, Vector512.Load(c1 + i), a1);
                    a2 = Avx512F.FusedMultiplyAdd(v, Vector512.Load(c2 + i), a2);
                    a3 = Avx512F.FusedMultiplyAdd(v, Vector512.Load(c3 + i), a3);
                }

                float d0 = Vector512.Sum(a0);
                float d1 = Vector512.Sum(a1);
                float d2 = Vector512.Sum(a2);
                float d3 = Vector512.Sum(a3);

                for (; i < d; i++)
                {
                    float vi = pVec[i];
                    d0 += vi * c0[i];
                    d1 += vi * c1[i];
                    d2 += vi * c2[i];
                    d3 += vi * c3[i];
                }

                float s0 = pCNormSq[c] - 2.0f * d0;
                float s1 = pCNormSq[c + 1] - 2.0f * d1;
                float s2 = pCNormSq[c + 2] - 2.0f * d2;
                float s3 = pCNormSq[c + 3] - 2.0f * d3;

                if (s0 < bestScore) { bestScore = s0; bestK = c; }
                if (s1 < bestScore) { bestScore = s1; bestK = c + 1; }
                if (s2 < bestScore) { bestScore = s2; bestK = c + 2; }
                if (s3 < bestScore) { bestScore = s3; bestK = c + 3; }
            }
        }
        else if (Avx2.IsSupported && d >= 8)
        {
            for (; c <= k - 4; c += 4)
            {
                float* c0 = pCentroids + (nint)c * d;
                float* c1 = c0 + d;
                float* c2 = c1 + d;
                float* c3 = c2 + d;

                var a0 = Vector256<float>.Zero;
                var a1 = Vector256<float>.Zero;
                var a2 = Vector256<float>.Zero;
                var a3 = Vector256<float>.Zero;

                int i = 0;
                if (Fma.IsSupported)
                {
                    for (; i <= d - 8; i += 8)
                    {
                        var v = Vector256.Load(pVec + i);
                        a0 = Fma.MultiplyAdd(v, Vector256.Load(c0 + i), a0);
                        a1 = Fma.MultiplyAdd(v, Vector256.Load(c1 + i), a1);
                        a2 = Fma.MultiplyAdd(v, Vector256.Load(c2 + i), a2);
                        a3 = Fma.MultiplyAdd(v, Vector256.Load(c3 + i), a3);
                    }
                }
                else
                {
                    for (; i <= d - 8; i += 8)
                    {
                        var v = Vector256.Load(pVec + i);
                        a0 = Vector256.Add(a0, Vector256.Multiply(v, Vector256.Load(c0 + i)));
                        a1 = Vector256.Add(a1, Vector256.Multiply(v, Vector256.Load(c1 + i)));
                        a2 = Vector256.Add(a2, Vector256.Multiply(v, Vector256.Load(c2 + i)));
                        a3 = Vector256.Add(a3, Vector256.Multiply(v, Vector256.Load(c3 + i)));
                    }
                }

                float d0 = Vector256.Sum(a0);
                float d1 = Vector256.Sum(a1);
                float d2 = Vector256.Sum(a2);
                float d3 = Vector256.Sum(a3);

                for (; i < d; i++)
                {
                    float vi = pVec[i];
                    d0 += vi * c0[i];
                    d1 += vi * c1[i];
                    d2 += vi * c2[i];
                    d3 += vi * c3[i];
                }

                float s0 = pCNormSq[c] - 2.0f * d0;
                float s1 = pCNormSq[c + 1] - 2.0f * d1;
                float s2 = pCNormSq[c + 2] - 2.0f * d2;
                float s3 = pCNormSq[c + 3] - 2.0f * d3;

                if (s0 < bestScore) { bestScore = s0; bestK = c; }
                if (s1 < bestScore) { bestScore = s1; bestK = c + 1; }
                if (s2 < bestScore) { bestScore = s2; bestK = c + 2; }
                if (s3 < bestScore) { bestScore = s3; bestK = c + 3; }
            }
        }

        // Tail centroids (0..3 remaining, or small-d / non-AVX fallback)
        var vecSpan = new ReadOnlySpan<float>(pVec, d);
        for (; c < k; c++)
        {
            var centSpan = new ReadOnlySpan<float>(pCentroids + (nint)c * d, d);
            float score = pCNormSq[c] - 2.0f * DistanceKernels.DotProduct(vecSpan, centSpan);
            if (score < bestScore)
            {
                bestScore = score;
                bestK = c;
            }
        }

        return bestK;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static int FindNearestSubVectorFast(float* pSub, float* pCodebook, int k, int subDim)
    {
        int bestC = 0;
        float bestDist = float.MaxValue;

        if (subDim == 8 && Avx2.IsSupported)
        {
            var qv = Vector256.Load(pSub);
            int c = 0;
            for (; c <= k - 4; c += 4)
            {
                float* p = pCodebook + (nint)c * 8;
                var d0 = Avx.Subtract(qv, Vector256.Load(p));
                var d1 = Avx.Subtract(qv, Vector256.Load(p + 8));
                var d2 = Avx.Subtract(qv, Vector256.Load(p + 16));
                var d3 = Avx.Subtract(qv, Vector256.Load(p + 24));

                float s0 = Vector256.Sum(Avx.Multiply(d0, d0));
                float s1 = Vector256.Sum(Avx.Multiply(d1, d1));
                float s2 = Vector256.Sum(Avx.Multiply(d2, d2));
                float s3 = Vector256.Sum(Avx.Multiply(d3, d3));

                if (s0 < bestDist) { bestDist = s0; bestC = c; }
                if (s1 < bestDist) { bestDist = s1; bestC = c + 1; }
                if (s2 < bestDist) { bestDist = s2; bestC = c + 2; }
                if (s3 < bestDist) { bestDist = s3; bestC = c + 3; }
            }
            for (; c < k; c++)
            {
                var diff = Avx.Subtract(qv, Vector256.Load(pCodebook + (nint)c * 8));
                float s = Vector256.Sum(Avx.Multiply(diff, diff));
                if (s < bestDist) { bestDist = s; bestC = c; }
            }
            return bestC;
        }

        if (subDim == 4 && Vector128.IsHardwareAccelerated)
        {
            var qv = Vector128.Load(pSub);
            int c = 0;
            for (; c <= k - 4; c += 4)
            {
                float* p = pCodebook + (nint)c * 4;
                var d0 = Vector128.Subtract(qv, Vector128.Load(p));
                var d1 = Vector128.Subtract(qv, Vector128.Load(p + 4));
                var d2 = Vector128.Subtract(qv, Vector128.Load(p + 8));
                var d3 = Vector128.Subtract(qv, Vector128.Load(p + 12));

                float s0 = Vector128.Sum(Vector128.Multiply(d0, d0));
                float s1 = Vector128.Sum(Vector128.Multiply(d1, d1));
                float s2 = Vector128.Sum(Vector128.Multiply(d2, d2));
                float s3 = Vector128.Sum(Vector128.Multiply(d3, d3));

                if (s0 < bestDist) { bestDist = s0; bestC = c; }
                if (s1 < bestDist) { bestDist = s1; bestC = c + 1; }
                if (s2 < bestDist) { bestDist = s2; bestC = c + 2; }
                if (s3 < bestDist) { bestDist = s3; bestC = c + 3; }
            }
            for (; c < k; c++)
            {
                var diff = Vector128.Subtract(qv, Vector128.Load(pCodebook + (nint)c * 4));
                float s = Vector128.Sum(Vector128.Multiply(diff, diff));
                if (s < bestDist) { bestDist = s; bestC = c; }
            }
            return bestC;
        }

        var subSpan = new ReadOnlySpan<float>(pSub, subDim);
        for (int c = 0; c < k; c++)
        {
            float s = DistanceKernels.L2DistanceSquared(subSpan, new ReadOnlySpan<float>(pCodebook + (nint)c * subDim, subDim));
            if (s < bestDist)
            {
                bestDist = s;
                bestC = c;
            }
        }
        return bestC;
    }

    private static void ComputeNormsSquared(float* pCentroids, float* pNormSq, int k, int d)
    {
        for (int c = 0; c < k; c++)
        {
            var span = new ReadOnlySpan<float>(pCentroids + (nint)c * d, d);
            pNormSq[c] = DistanceKernels.DotProduct(span, span);
        }
    }

    private static void LoadBatchFromStorage(
        IVectorStorage storage,
        ReadOnlySpan<int> batchIndices,
        float[] stageBuffer,
        int dims,
        bool validateFinite)
    {
        for (int i = 0; i < batchIndices.Length; i++)
        {
            Span<float> dst = stageBuffer.AsSpan(i * dims, dims);
            storage.ReadVector(batchIndices[i], dst);
            if (validateFinite)
                ValidateSpanFinite(dst, nameof(storage));
        }
    }

    private static float[] ComputeSingleCentroidMean(ReadOnlySpan<float> data, int vectorCount, int dims)
    {
        double[] acc = new double[dims];
        for (int i = 0; i < vectorCount; i++)
        {
            ReadOnlySpan<float> vec = data.Slice(checked((int)((long)i * dims)), dims);
            for (int j = 0; j < dims; j++) acc[j] += vec[j];
        }
        float[] mean = new float[dims];
        double inv = 1.0 / vectorCount;
        for (int j = 0; j < dims; j++) mean[j] = (float)(acc[j] * inv);
        return mean;
    }

    private static float[] ComputeSingleCentroidMeanFromStorage(IVectorStorage storage, int vectorCount, int dims, bool validateFinite)
    {
        double[] acc = new double[dims];
        float[] scratch = ArrayPool<float>.Shared.Rent(dims);
        try
        {
            Span<float> buf = scratch.AsSpan(0, dims);
            for (int i = 0; i < vectorCount; i++)
            {
                storage.ReadVector(i, buf);
                if (validateFinite) ValidateSpanFinite(buf, nameof(storage));
                for (int j = 0; j < dims; j++) acc[j] += buf[j];
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(scratch);
        }

        float[] mean = new float[dims];
        double inv = 1.0 / vectorCount;
        for (int j = 0; j < dims; j++) mean[j] = (float)(acc[j] * inv);
        return mean;
    }

    private static void PerturbCentroid(Span<float> centroid, int seedIndex, Random rng)
    {
        float normSq = DistanceKernels.DotProduct(centroid, centroid);
        float scale = MathF.Max(1e-4f, MathF.Sqrt(normSq / centroid.Length) * 1e-2f);
        for (int j = 0; j < centroid.Length; j++)
        {
            float eps = (float)((rng.NextDouble() * 2.0 - 1.0) * scale);
            centroid[j] += eps + ((seedIndex & 1) == 0 ? 1e-5f : -1e-5f);
        }
    }

    private static void ValidateSpanFinite(ReadOnlySpan<float> values, string paramName)
    {
        for (int i = 0; i < values.Length; i++)
        {
            if (!float.IsFinite(values[i]))
                throw new ArgumentException($"Vector data contains non-finite value ({values[i]}) at index {i}.", paramName);
        }
    }

    private static void Shuffle(Span<int> values, Random rng)
    {
        for (int i = values.Length - 1; i > 0; i--)
        {
            int j = rng.Next(i + 1);
            (values[i], values[j]) = (values[j], values[i]);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AccumulateVector(Span<float> dst, ReadOnlySpan<float> src)
    {
        int len = dst.Length;
        fixed (float* pDst = dst)
        fixed (float* pSrc = src)
        {
            AccumulateVectorPtr(pDst, pSrc, len);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AccumulateVectorPtr(Span<float> dst, float* pSrc, int len)
    {
        fixed (float* pDst = dst)
        {
            AccumulateVectorPtr(pDst, pSrc, len);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AccumulateVectorPtr(float* pDst, float* pSrc, int len)
    {
        int i = 0;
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

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void EmaUpdateVector(Span<float> ema, ReadOnlySpan<float> batch, float gamma, float alpha)
    {
        int len = ema.Length;
        int i = 0;
        fixed (float* pE = ema)
        fixed (float* pB = batch)
        {
            if (Avx512F.IsSupported && len >= 16)
            {
                var vg = Vector512.Create(gamma);
                var va = Vector512.Create(alpha);
                for (; i <= len - 16; i += 16)
                {
                    var scaledEma = Avx512F.Multiply(Vector512.Load(pE + i), vg);
                    Vector512.Store(Avx512F.FusedMultiplyAdd(Vector512.Load(pB + i), va, scaledEma), pE + i);
                }
            }
            else if (Avx2.IsSupported && len >= 8)
            {
                var vg = Vector256.Create(gamma);
                var va = Vector256.Create(alpha);
                if (Fma.IsSupported)
                {
                    for (; i <= len - 8; i += 8)
                    {
                        var scaledEma = Avx.Multiply(Vector256.Load(pE + i), vg);
                        Vector256.Store(Fma.MultiplyAdd(Vector256.Load(pB + i), va, scaledEma), pE + i);
                    }
                }
                else
                {
                    for (; i <= len - 8; i += 8)
                    {
                        var scaledEma = Avx.Multiply(Vector256.Load(pE + i), vg);
                        var scaledBatch = Avx.Multiply(Vector256.Load(pB + i), va);
                        Vector256.Store(Avx.Add(scaledEma, scaledBatch), pE + i);
                    }
                }
            }
            for (; i < len; i++) pE[i] = pE[i] * gamma + pB[i] * alpha;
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
}
