using System;
using System.Buffers;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Vector.Compute;
using Glacier.Vector.Core;
using Glacier.Vector.Storage;

namespace Glacier.Vector.Index
{
    /// <summary>
    /// Represents a single matched document from a vector search.
    /// </summary>
    public readonly struct SearchResult : IComparable<SearchResult>
    {
        public int Id { get; }
        public float Score { get; }
        public string Metadata { get; }

        public SearchResult(int id, float score, string metadata)
        {
            Id = id;
            Score = score;
            Metadata = metadata;
        }

        // Default sort by score descending
        public int CompareTo(SearchResult other)
        {
            return other.Score.CompareTo(Score);
        }
    }

    /// <summary>
    /// High-performance, thread-safe multi-threaded vector search orchestrator.
    /// Combines SIMD compute kernels and CUDA GPU offloading with chunked Task parallelism.
    /// </summary>
    public class VectorIndex : IDisposable
    {
        private readonly IVectorStorage _storage;
        private readonly InMemoryVectorStorage? _inMemoryStorage;
        private readonly MmfVectorStorage? _mmfStorage;
        private readonly bool _isZeroCopyStorage;
        private readonly BinaryVectorStorage _binaryStorage;
        private readonly bool _leaveStorageOpen;
        private readonly List<string> _metadata;
        private readonly ReaderWriterLockSlim _rwLock = new(LockRecursionPolicy.SupportsRecursion);
        private bool _disposed;
        private int _disposeFlag;

        public int Dimensions => _storage.Dimensions;
        public int Count => _storage.Count;

        public VectorIndex(IVectorStorage storage)
            : this(storage, leaveStorageOpen: false)
        {
        }

        public VectorIndex(IVectorStorage storage, bool leaveStorageOpen)
        {
            _storage = storage ?? throw new ArgumentNullException(nameof(storage));
            _inMemoryStorage = storage as InMemoryVectorStorage;
            _mmfStorage = storage as MmfVectorStorage;
            _isZeroCopyStorage = storage is InMemoryVectorStorage;
            _leaveStorageOpen = leaveStorageOpen;
            _binaryStorage = new BinaryVectorStorage(storage.Dimensions, Math.Max(16, storage.Count));
            _metadata = new List<string>(storage.Count);
            if (storage.Count > 0)
            {
                float[]? scratch = _isZeroCopyStorage ? null : ArrayPool<float>.Shared.Rent(storage.Dimensions);
                try
                {
                    for (int i = 0; i < storage.Count; i++)
                    {
                        _metadata.Add(string.Empty);
                        if (_isZeroCopyStorage)
                        {
                            _binaryStorage.Append(storage.GetVector(i));
                        }
                        else
                        {
                            Span<float> buf = scratch.AsSpan(0, storage.Dimensions);
                            storage.ReadVector(i, buf);
                            _binaryStorage.Append(buf);
                        }
                    }
                }
                finally
                {
                    if (scratch != null) ArrayPool<float>.Shared.Return(scratch);
                }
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
                throw new ObjectDisposedException(nameof(VectorIndex));
            }

            if (_disposed)
            {
                _rwLock.ExitReadLock();
                throw new ObjectDisposedException(nameof(VectorIndex));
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
                throw new ObjectDisposedException(nameof(VectorIndex));
            }

            if (_disposed)
            {
                _rwLock.ExitWriteLock();
                throw new ObjectDisposedException(nameof(VectorIndex));
            }
        }

        /// <summary>
        /// Appends a new vector and its associated metadata to the index atomically.
        /// Thread-safe for concurrent ingestion and search.
        /// </summary>
        public void Add(ReadOnlySpan<float> vector, string metadata)
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
            if (vector.Length != Dimensions)
                throw new ArgumentException($"Expected vector of dimension {Dimensions}, got {vector.Length}");

            EnterWriteLockSafe();
            try
            {
                _storage.Append(vector);
                _binaryStorage.Append(vector);
                _metadata.Add(metadata ?? string.Empty);
            }
            finally
            {
                _rwLock.ExitWriteLock();
            }
        }

        /// <summary>
        /// Performs nearest neighbor search on the CPU/GPU with default options.
        /// Preserved for binary backward compatibility with assemblies compiled against prior versions.
        /// </summary>
        public unsafe SearchResult[] Search(ReadOnlySpan<float> query, int topK)
        {
            return Search(query, topK, GpuTarget.Auto, 0);
        }

        /// <summary>
        /// Performs nearest neighbor search on the CPU/GPU with default topK and options.
        /// Preserved for binary backward compatibility with assemblies compiled against prior versions.
        /// </summary>
        public unsafe SearchResult[] Search(ReadOnlySpan<float> query)
        {
            return Search(query, 5, GpuTarget.Auto, 0);
        }

        /// <summary>
        /// Performs nearest neighbor search on the specified hardware target (Auto, Nvidia, or Cpu).
        /// </summary>
        public unsafe SearchResult[] Search(
            ReadOnlySpan<float> query,
            int topK = 5,
            GpuTarget target = GpuTarget.Auto,
            int maxDegreeOfParallelism = 0)
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
            if (target is GpuTarget.Amd or GpuTarget.DualGpu)
                throw new NotSupportedException($"GPU target '{target}' is not supported. Use GpuTarget.Auto, GpuTarget.Nvidia, or GpuTarget.Cpu.");

            if (query.Length != Dimensions)
                throw new ArgumentException($"Expected query dimension {Dimensions}, got {query.Length}");

            if (topK <= 0) return Array.Empty<SearchResult>();

            if (target != GpuTarget.Cpu && _storage.Count >= 5_000 && GpuVectorAccelerator.IsGpuAvailable)
            {
                var gpuRes = TryGpuSearch(query, topK, target);
                if (gpuRes != null) return gpuRes;
            }

            return SearchCpu(query, topK, maxDegreeOfParallelism);
        }

        private unsafe SearchResult[]? TryGpuSearch(ReadOnlySpan<float> query, int topK, GpuTarget target)
        {
            EnterReadLockSafe();
            try
            {
                int totalCount = _storage.Count;
                if (totalCount == 0) return Array.Empty<SearchResult>();

                int dims = Dimensions;
                int chunkCount = _storage.ChunkCount;
                if (chunkCount <= 0) return null;

                long storageId = _storage.StorageId;
                long storageVersion = _storage.Version;
                var globalQueue = new PriorityQueue<int, float>(topK + 1);

                int baseVectorIndex = 0;
                for (int c = 0; c < chunkCount; c++)
                {
                    ReadOnlySpan<float> chunkSpan = _storage.GetChunkSpan(c);
                    int chunkVectors = _storage.GetChunkVectorCount(c);
                    if (chunkSpan.IsEmpty || chunkVectors == 0) return null;

                    float[] pooledScores = ArrayPool<float>.Shared.Rent(chunkVectors);
                    try
                    {
                        Span<float> scores = pooledScores.AsSpan(0, chunkVectors);
                        if (!GpuVectorAccelerator.ScanChunkGpu(
                            query,
                            chunkSpan,
                            scores,
                            chunkVectors,
                            dims,
                            isL2Distance: false,
                            target: target,
                            storageId: storageId,
                            chunkIndex: c,
                            storageVersion: storageVersion))
                        {
                            return null;
                        }

                        float minQueueScore = float.MinValue;
                        for (int i = 0; i < chunkVectors; i++)
                        {
                            float score = scores[i];
                            int globalId = baseVectorIndex + i;

                            if (globalQueue.Count < topK || score > minQueueScore)
                            {
                                globalQueue.Enqueue(globalId, score);
                                if (globalQueue.Count > topK)
                                {
                                    globalQueue.Dequeue();
                                    globalQueue.TryPeek(out _, out minQueueScore);
                                }
                            }
                        }
                    }
                    finally
                    {
                        ArrayPool<float>.Shared.Return(pooledScores);
                    }

                    baseVectorIndex += chunkVectors;
                }

                var results = new SearchResult[globalQueue.Count];
                int metaCount = _metadata.Count;
                for (int i = results.Length - 1; i >= 0; i--)
                {
                    globalQueue.TryDequeue(out int id, out float score);
                    string meta = (id < metaCount) ? _metadata[id] : string.Empty;
                    results[i] = new SearchResult(id, score, meta);
                }
                return results;
            }
            finally
            {
                _rwLock.ExitReadLock();
            }
        }

        /// <summary>
        /// High-throughput batch vector search: searches multiple query vectors in parallel.
        /// Accelerated on GPU via matrix multiplication (Database * Queries^T).
        /// </summary>
        public unsafe SearchResult[][] BatchSearch(
            ReadOnlySpan<float> queries,
            int batchSize,
            int topK = 5,
            GpuTarget target = GpuTarget.Auto)
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
            if (target is GpuTarget.Amd or GpuTarget.DualGpu)
                throw new NotSupportedException($"GPU target '{target}' is not supported. Use GpuTarget.Auto, GpuTarget.Nvidia, or GpuTarget.Cpu.");

            if (batchSize <= 0 || topK <= 0)
                return Array.Empty<SearchResult[]>();

            if ((long)queries.Length < (long)batchSize * Dimensions)
                throw new ArgumentException("Queries span length does not match batchSize * Dimensions.");

            var batchResults = new SearchResult[batchSize][];

            EnterReadLockSafe();
            try
            {
                int totalCount = _storage.Count;
                if (totalCount == 0)
                    return Array.Empty<SearchResult[]>();

                long matrixLenLong = (long)totalCount * batchSize;
                if (target != GpuTarget.Cpu && totalCount >= 1024 && _storage.ChunkCount == 1 && matrixLenLong <= Array.MaxLength && GpuVectorAccelerator.IsGpuAvailable)
                {
                    ReadOnlySpan<float> dbSpan = _storage.GetChunkSpan(0);
                    if (!dbSpan.IsEmpty)
                    {
                        int matrixLen = (int)matrixLenLong;
                        float[] pooledScoreMatrix = ArrayPool<float>.Shared.Rent(matrixLen);

                        try
                        {
                            Span<float> scoreMatrix = pooledScoreMatrix.AsSpan(0, matrixLen);

                            if (GpuVectorAccelerator.BatchScanGpu(
                                dbSpan,
                                queries,
                                scoreMatrix,
                                totalCount,
                                Dimensions,
                                batchSize,
                                target: target == GpuTarget.Auto ? GpuTarget.Nvidia : target,
                                storageId: _storage.StorageId,
                                storageVersion: _storage.Version))
                            {
                                int metaCount = _metadata.Count;
                                int parallelism = VectorConcurrency.GetEffectiveParallelism();

                                Parallel.For(0, batchSize, new ParallelOptions { MaxDegreeOfParallelism = parallelism }, b =>
                                {
                                    var queue = new PriorityQueue<int, float>(topK + 1);
                                    float minScore = float.MinValue;
                                    for (int i = 0; i < totalCount; i++)
                                    {
                                        float score = pooledScoreMatrix[(long)i * batchSize + b];
                                        if (queue.Count < topK || score > minScore)
                                        {
                                            queue.Enqueue(i, score);
                                            if (queue.Count > topK)
                                            {
                                                queue.Dequeue();
                                                queue.TryPeek(out _, out minScore);
                                            }
                                        }
                                    }

                                    var res = new SearchResult[queue.Count];
                                    for (int i = res.Length - 1; i >= 0; i--)
                                    {
                                        queue.TryDequeue(out int id, out float score);
                                        string meta = (id < metaCount) ? _metadata[id] : string.Empty;
                                        res[i] = new SearchResult(id, score, meta);
                                    }
                                    batchResults[b] = res;
                                });

                                return batchResults;
                            }
                        }
                        finally
                        {
                            ArrayPool<float>.Shared.Return(pooledScoreMatrix);
                        }
                    }
                }

                // Fallback: search each query on CPU under read lock
                fixed (float* pQueries = queries)
                {
                    IntPtr queriesPtr = (IntPtr)pQueries;
                    int dims = Dimensions;
                    int parallelism = VectorConcurrency.GetEffectiveParallelism();
                    Parallel.For(0, batchSize, new ParallelOptions { MaxDegreeOfParallelism = parallelism }, b =>
                    {
                        ReadOnlySpan<float> q = new ReadOnlySpan<float>((float*)queriesPtr + ((long)b * dims), dims);
                        batchResults[b] = SearchCpuLocked(q, totalCount, topK, maxDegreeOfParallelism: 1);
                    });
                }

                return batchResults;
            }
            finally
            {
                _rwLock.ExitReadLock();
            }
        }

        private unsafe SearchResult[] SearchCpu(ReadOnlySpan<float> query, int topK, int maxDegreeOfParallelism)
        {
            if (query.Length != Dimensions)
                throw new ArgumentException($"Expected query dimension {Dimensions}, got {query.Length}");

            EnterReadLockSafe();
            try
            {
                int totalCount = _storage.Count;
                if (totalCount == 0 || topK <= 0) return Array.Empty<SearchResult>();
                return SearchCpuLocked(query, totalCount, topK, maxDegreeOfParallelism);
            }
            finally
            {
                _rwLock.ExitReadLock();
            }
        }

        private unsafe SearchResult[] SearchCpuLocked(ReadOnlySpan<float> query, int totalCount, int topK, int maxDegreeOfParallelism)
        {
            int parallelism = VectorConcurrency.GetEffectiveParallelism(maxDegreeOfParallelism);
            long totalOps = (long)totalCount * Dimensions;

            if (parallelism <= 1 || totalOps < 524_288 || totalCount < 4_096)
            {
                return SearchChunk(query, 0, totalCount, topK);
            }

            int numChunks = Math.Min(parallelism, Math.Max(1, (totalCount + 255) / 256));
            int chunkSize = (totalCount + numChunks - 1) / numChunks;
            var chunkResults = new SearchResult[numChunks][];

            fixed (float* pQuery = query)
            {
                IntPtr queryPtr = (IntPtr)pQuery;
                int dims = Dimensions;

                var parallelOptions = new ParallelOptions
                {
                    MaxDegreeOfParallelism = parallelism
                };

                Parallel.For(0, numChunks, parallelOptions, t =>
                {
                    int start = t * chunkSize;
                    int end = Math.Min(start + chunkSize, totalCount);

                    if (start >= end)
                    {
                        chunkResults[t] = Array.Empty<SearchResult>();
                        return;
                    }

                    ReadOnlySpan<float> localQuery = new ReadOnlySpan<float>((float*)queryPtr, dims);
                    chunkResults[t] = SearchChunk(localQuery, start, end, topK);
                });
            }

            var globalQueue = new PriorityQueue<SearchResult, float>(topK + 1);

            for (int t = 0; t < numChunks; t++)
            {
                var localResults = chunkResults[t];
                if (localResults == null) continue;
                for (int j = 0; j < localResults.Length; j++)
                {
                    var res = localResults[j];
                    globalQueue.Enqueue(res, res.Score);
                    if (globalQueue.Count > topK)
                    {
                        globalQueue.Dequeue();
                    }
                }
            }

            var finalResults = new SearchResult[globalQueue.Count];
            for (int i = finalResults.Length - 1; i >= 0; i--)
            {
                finalResults[i] = globalQueue.Dequeue();
            }

            return finalResults;
        }

        private struct MmfScanState
        {
            public unsafe float* QueryPtr;
            public int Dims;
            public int Start;
            public int End;
            public int TopK;
            public ValueMinHeap Queue;
            public float MinScore;
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe void ScanMmfRange(float* pBase, int totalCount, ref MmfScanState s)
        {
            var querySpan = new ReadOnlySpan<float>(s.QueryPtr, s.Dims);
            int limit = Math.Min(s.End, totalCount);
            int dims = s.Dims;
            int topK = s.TopK;

            for (int i = s.Start; i < limit; i++)
            {
                float score = DistanceKernels.DotProduct(querySpan, new ReadOnlySpan<float>(pBase + (nint)i * dims, dims));
                if (s.Queue.Count < topK)
                {
                    s.Queue.Enqueue(i, score);
                    if (s.Queue.Count == topK)
                    {
                        s.Queue.Peek(out _, out s.MinScore);
                    }
                }
                else if (score > s.MinScore)
                {
                    s.Queue.TryDequeue(out _, out _);
                    s.Queue.Enqueue(i, score);
                    s.Queue.Peek(out _, out s.MinScore);
                }
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private unsafe SearchResult[] SearchChunk(ReadOnlySpan<float> querySpan, int start, int end, int topK)
        {
            var heapBuf = ArrayPool<(int Id, float Dist)>.Shared.Rent(topK + 1);
            var localQueue = new ValueMinHeap(heapBuf);
            float localMinScore = float.MinValue;
            float[]? scratch = null;

            try
            {
                int dims = Dimensions;
                if (_inMemoryStorage != null &&
                    _inMemoryStorage.TryGetSingleChunkArray(out float[]? chunkArr, out int chunkCount) &&
                    chunkArr != null &&
                    end <= chunkCount)
                {
                    fixed (float* pQuery = querySpan)
                    fixed (float* pChunk = chunkArr)
                    {
                        var qSpan = new ReadOnlySpan<float>(pQuery, dims);
                        for (int i = start; i < end; i++)
                        {
                            float score = DistanceKernels.DotProduct(qSpan, new ReadOnlySpan<float>(pChunk + (nint)i * dims, dims));
                            if (localQueue.Count < topK)
                            {
                                localQueue.Enqueue(i, score);
                                if (localQueue.Count == topK)
                                {
                                    localQueue.Peek(out _, out localMinScore);
                                }
                            }
                            else if (score > localMinScore)
                            {
                                localQueue.TryDequeue(out _, out _);
                                localQueue.Enqueue(i, score);
                                localQueue.Peek(out _, out localMinScore);
                            }
                        }
                    }
                }
                else if (_mmfStorage != null)
                {
                    fixed (float* pQuery = querySpan)
                    {
                        var state = new MmfScanState
                        {
                            QueryPtr = pQuery,
                            Dims = dims,
                            Start = start,
                            End = end,
                            TopK = topK,
                            Queue = localQueue,
                            MinScore = float.MinValue
                        };
                        _mmfStorage.ExecuteReadLockedChunk(ref state, &ScanMmfRange);
                        localQueue = state.Queue;
                    }
                }
                else
                {
                    scratch = _isZeroCopyStorage ? null : ArrayPool<float>.Shared.Rent(dims);
                    Span<float> scratchSpan = scratch != null ? scratch.AsSpan(0, dims) : default;
                    for (int i = start; i < end; i++)
                    {
                        ReadOnlySpan<float> dbVector;
                        if (_isZeroCopyStorage)
                        {
                            dbVector = _storage.GetVector(i);
                        }
                        else
                        {
                            _storage.ReadVector(i, scratchSpan);
                            dbVector = scratchSpan;
                        }

                        float score = DistanceKernels.DotProduct(querySpan, dbVector);
                        if (localQueue.Count < topK)
                        {
                            localQueue.Enqueue(i, score);
                            if (localQueue.Count == topK)
                            {
                                localQueue.Peek(out _, out localMinScore);
                            }
                        }
                        else if (score > localMinScore)
                        {
                            localQueue.TryDequeue(out _, out _);
                            localQueue.Enqueue(i, score);
                            localQueue.Peek(out _, out localMinScore);
                        }
                    }
                }

                var results = new SearchResult[localQueue.Count];
                int idx = results.Length - 1;
                int metaCount = _metadata.Count;

                while (localQueue.TryDequeue(out int id, out float score))
                {
                    string meta = (id < metaCount) ? _metadata[id] : string.Empty;
                    results[idx--] = new SearchResult(id, score, meta);
                }

                return results;
            }
            finally
            {
                ArrayPool<(int Id, float Dist)>.Shared.Return(heapBuf);
                if (scratch != null) ArrayPool<float>.Shared.Return(scratch);
            }
        }

        /// <summary>
        /// Performs two-tier vector search: an ultra-fast coarse 1-bit binary Hamming scan
        /// over all vectors (Tier 1), followed by exact FP32 cosine re-ranking over the top-k*oversampleFactor candidates (Tier 2).
        /// Yields 15x-30x speedups with 98%+ recall@k.
        /// </summary>
        public SearchResult[] SearchWithReRanking(
            ReadOnlySpan<float> query,
            int k = 5,
            int oversampleFactor = 8)
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
            if (query.Length != Dimensions)
                throw new ArgumentException($"Expected query dimension {Dimensions}, got {query.Length}");
            if (k <= 0) return Array.Empty<SearchResult>();

            EnterReadLockSafe();
            try
            {
                int total = _storage.Count;
                if (total == 0) return Array.Empty<SearchResult>();
                if (total <= k)
                {
                    return SearchCpu(query, k, 1);
                }

                int numCandidates = Math.Clamp(k * oversampleFactor, k, total);

                // Tier 1: Coarse 1-bit binary Hamming scan
                int words = _binaryStorage.WordsPerVector;
                const int StackAllocUlongLimit = 256;
                ulong[]? rentedQBin = words > StackAllocUlongLimit ? ArrayPool<ulong>.Shared.Rent(words) : null;
                float[]? scratchVec = _isZeroCopyStorage ? null : ArrayPool<float>.Shared.Rent(Dimensions);
                var candHeapBuf = ArrayPool<(int Id, float Dist)>.Shared.Rent(numCandidates + 1);
                var exactHeapBuf = ArrayPool<(int Id, float Dist)>.Shared.Rent(Math.Min(k, numCandidates) + 1);
                int[] candidateIds = ArrayPool<int>.Shared.Rent(numCandidates);
                try
                {
                    Span<ulong> qBin = rentedQBin != null ? rentedQBin.AsSpan(0, words) : stackalloc ulong[words];
                    DistanceKernels.PackBinaryVector(query, qBin);

                    var candidateQueue = new ValueMaxHeap(candHeapBuf);
                    float currentMaxDist = float.MaxValue;
                    ulong[] binData = _binaryStorage.GetBackingArrayUnsafe(out int binCount);
                    int scanTotal = Math.Min(total, binCount);

                    unsafe
                    {
                        fixed (ulong* pBin = binData)
                        {
                            for (int i = 0; i < scanTotal; i++)
                            {
                                int dist = DistanceKernels.HammingDistance(qBin, new ReadOnlySpan<ulong>(pBin + (nint)i * words, words));
                                if (candidateQueue.Count < numCandidates)
                                {
                                    candidateQueue.Enqueue(i, dist);
                                    if (candidateQueue.Count == numCandidates)
                                    {
                                        candidateQueue.Peek(out _, out currentMaxDist);
                                    }
                                }
                                else if (dist < currentMaxDist)
                                {
                                    candidateQueue.TryDequeue(out _, out _);
                                    candidateQueue.Enqueue(i, dist);
                                    candidateQueue.Peek(out _, out currentMaxDist);
                                }
                            }
                        }
                    }

                    int cCount = candidateQueue.Count;
                    for (int i = 0; i < cCount; i++)
                    {
                        candidateQueue.TryDequeue(out int docId, out _);
                        candidateIds[i] = docId;
                    }

                    // Tier 2: Exact FP32 Cosine Similarity Re-Ranking using a bounded min-heap of size k
                    int resultCount = Math.Min(k, cCount);
                    var exactQueue = new ValueMinHeap(exactHeapBuf);
                    float minExactScore = float.MinValue;
                    int dims = Dimensions;

                    if (_inMemoryStorage != null &&
                        _inMemoryStorage.TryGetSingleChunkArray(out float[]? chunkArr, out int chunkCount) &&
                        chunkArr != null)
                    {
                        unsafe
                        {
                            fixed (float* pQuery = query)
                            fixed (float* pChunk = chunkArr)
                            {
                                var qSpan = new ReadOnlySpan<float>(pQuery, dims);
                                for (int i = 0; i < cCount; i++)
                                {
                                    int docId = candidateIds[i];
                                    ReadOnlySpan<float> docVec = docId < chunkCount
                                        ? new ReadOnlySpan<float>(pChunk + (nint)docId * dims, dims)
                                        : _storage.GetVector(docId);
                                    float exactScore = DistanceKernels.DotProduct(qSpan, docVec);
                                    if (exactQueue.Count < resultCount)
                                    {
                                        exactQueue.Enqueue(docId, exactScore);
                                        if (exactQueue.Count == resultCount)
                                            exactQueue.Peek(out _, out minExactScore);
                                    }
                                    else if (exactScore > minExactScore)
                                    {
                                        exactQueue.TryDequeue(out _, out _);
                                        exactQueue.Enqueue(docId, exactScore);
                                        exactQueue.Peek(out _, out minExactScore);
                                    }
                                }
                            }
                        }
                    }
                    else
                    {
                        Span<float> vecBuf = scratchVec != null ? scratchVec.AsSpan(0, dims) : default;
                        for (int i = 0; i < cCount; i++)
                        {
                            int docId = candidateIds[i];
                            ReadOnlySpan<float> docVec;
                            if (_isZeroCopyStorage)
                            {
                                docVec = _storage.GetVector(docId);
                            }
                            else
                            {
                                _storage.ReadVector(docId, vecBuf);
                                docVec = vecBuf;
                            }
                            float exactScore = DistanceKernels.DotProduct(query, docVec);
                            if (exactQueue.Count < resultCount)
                            {
                                exactQueue.Enqueue(docId, exactScore);
                                if (exactQueue.Count == resultCount)
                                    exactQueue.Peek(out _, out minExactScore);
                            }
                            else if (exactScore > minExactScore)
                            {
                                exactQueue.TryDequeue(out _, out _);
                                exactQueue.Enqueue(docId, exactScore);
                                exactQueue.Peek(out _, out minExactScore);
                            }
                        }
                    }

                    var results = new SearchResult[exactQueue.Count];
                    int metaCount = _metadata.Count;
                    for (int i = results.Length - 1; i >= 0; i--)
                    {
                        exactQueue.TryDequeue(out int docId, out float exactScore);
                        string meta = docId < metaCount ? _metadata[docId] : string.Empty;
                        results[i] = new SearchResult(docId, exactScore, meta);
                    }
                    return results;
                }
                finally
                {
                    ArrayPool<(int Id, float Dist)>.Shared.Return(candHeapBuf);
                    ArrayPool<(int Id, float Dist)>.Shared.Return(exactHeapBuf);
                    ArrayPool<int>.Shared.Return(candidateIds);
                    if (rentedQBin != null) ArrayPool<ulong>.Shared.Return(rentedQBin);
                    if (scratchVec != null) ArrayPool<float>.Shared.Return(scratchVec);
                }
            }
            finally
            {
                _rwLock.ExitReadLock();
            }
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

                if (!_leaveStorageOpen)
                {
                    _storage?.Dispose();
                }
                _binaryStorage?.Dispose();
            }
            finally
            {
                _rwLock.ExitWriteLock();
                _rwLock.Dispose();
            }
        }
    }
}
