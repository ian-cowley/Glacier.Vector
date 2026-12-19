namespace Glacier.Vector.Index;

using System;
using System.Buffers;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics.X86;
using System.Threading;
using Glacier.Vector.Compute;
using Glacier.Vector.Storage;

/// <summary>
/// High-performance, zero-allocation Hierarchical Navigable Small World (HNSW) index.
/// Employs contiguous flat adjacency arrays, generation-tagged visited tracking,
/// and AVX-512 / AVX2 hardware intrinsic distance kernels.
/// </summary>
public sealed unsafe class HnswVectorIndex : IDisposable
{
    private IVectorStorage _storage;
    private InMemoryVectorStorage? _inMemoryStorage;
    private bool _isZeroCopyStorage;
    private readonly int _m;
    private readonly int _m0;
    private readonly int _efConstruction;
    private readonly double _mL;
    private readonly bool _leaveStorageOpen;
    private readonly ReaderWriterLockSlim _rwLock = new(LockRecursionPolicy.SupportsRecursion);
    private List<string> _metadata = new();
    private TombstoneSet _tombstones = new();
    private long _version = 1;
    private bool _disposed;
    private int _disposeFlag;

    // Contiguous graph adjacency storage:
    // Node ID * M0 -> list of neighbor IDs (terminated by -1)
    private int[] _layer0Edges;
    // Per upper layer (layer - 1): Node ID * M -> neighbor IDs (terminated by -1)
    private List<int[]> _upperLayers = new();
    private int[] _nodeMaxLayers;
    private int _enterNodeId = -1;
    private int _maxLayer = -1;

    // Thread-static scratch context for zero-allocation, thread-safe search traversal
    [ThreadStatic]
    private static HnswSearchScratch? t_scratch;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static HnswSearchScratch GetScratch() => t_scratch ??= new HnswSearchScratch();

    public int Dimensions => _storage.Dimensions;
    public int Count => _storage.Count;
    public int DeletedCount => _tombstones.DeletedCount;
    public int ActiveCount => Math.Max(0, _storage.Count - _tombstones.DeletedCount);
    public int M => _m;
    public int EfConstruction => _efConstruction;

    public HnswVectorIndex(
        IVectorStorage storage,
        int m = 16,
        int efConstruction = 100,
        int initialCapacity = 65536)
        : this(storage, m, efConstruction, initialCapacity, leaveStorageOpen: true)
    {
    }

    public HnswVectorIndex(
        IVectorStorage storage,
        int m,
        int efConstruction,
        int initialCapacity,
        bool leaveStorageOpen)
    {
        _storage = storage ?? throw new ArgumentNullException(nameof(storage));
        _inMemoryStorage = storage as InMemoryVectorStorage;
        ArgumentOutOfRangeException.ThrowIfLessThan(m, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(efConstruction, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(initialCapacity, 1);

        _isZeroCopyStorage = storage is InMemoryVectorStorage;
        _leaveStorageOpen = leaveStorageOpen;
        _m = m;
        _m0 = checked(2 * m);
        _efConstruction = efConstruction;
        _mL = 1.0 / Math.Log(m > 1 ? m : 2);

        int cap = Math.Max(initialCapacity, storage.Count + 16);
        _layer0Edges = new int[checked((int)((long)cap * _m0))];
        Array.Fill(_layer0Edges, -1);
        _nodeMaxLayers = new int[cap];
        Array.Fill(_nodeMaxLayers, -1);
        _tombstones = new TombstoneSet(cap);

        // If storage already contains vectors, index them
        if (storage.Count > 0)
        {
            float[]? initBuf = _isZeroCopyStorage ? null : new float[Dimensions];
            for (int i = 0; i < storage.Count; i++)
            {
                _metadata.Add(string.Empty);
                ReadOnlySpan<float> vec;
                if (_isZeroCopyStorage)
                {
                    vec = storage.GetVector(i);
                }
                else
                {
                    storage.ReadVector(i, initBuf);
                    vec = initBuf.AsSpan(0, Dimensions);
                }
                InsertInternal(i, vec);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private ReadOnlySpan<float> ReadVectorInto(int index, float[] scratchBuffer)
    {
        if (_isZeroCopyStorage)
        {
            return _storage.GetVector(index);
        }

        _storage.ReadVector(index, scratchBuffer);
        return scratchBuffer.AsSpan(0, Dimensions);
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
            throw new ObjectDisposedException(nameof(HnswVectorIndex));
        }

        if (_disposed)
        {
            _rwLock.ExitReadLock();
            throw new ObjectDisposedException(nameof(HnswVectorIndex));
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
            throw new ObjectDisposedException(nameof(HnswVectorIndex));
        }

        if (_disposed)
        {
            _rwLock.ExitWriteLock();
            throw new ObjectDisposedException(nameof(HnswVectorIndex));
        }
    }

    /// <summary>
    /// Appends a new vector to storage and indexes it in the HNSW graph.
    /// </summary>
    public void Add(ReadOnlySpan<float> vector, string metadata = "")
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        if (vector.Length != Dimensions)
            throw new ArgumentException($"Expected vector of dimension {Dimensions}, got {vector.Length}");

        EnterWriteLockSafe();
        try
        {
            int id = _storage.Count;
            _storage.Append(vector);
            _metadata.Add(metadata ?? string.Empty);
            _tombstones.EnsureCapacity(_storage.Count);
            InsertInternal(id, vector);
            _version++;
        }
        finally
        {
            _rwLock.ExitWriteLock();
        }
    }

    /// <summary>
    /// Marks <paramref name="id"/> as soft-deleted. Deleted nodes remain traversable in the HNSW graph
    /// to preserve routing connectivity until <see cref="Compact"/> runs, and are never returned in results.
    /// </summary>
    public bool Delete(int id)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        EnterWriteLockSafe();
        try
        {
            bool marked = _tombstones.MarkDeleted(id, _storage.Count);
            if (marked) _version++;
            return marked;
        }
        finally
        {
            _rwLock.ExitWriteLock();
        }
    }

    /// <summary>
    /// Returns true if <paramref name="id"/> has been soft-deleted.
    /// </summary>
    public bool IsDeleted(int id)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        EnterReadLockSafe();
        try
        {
            if ((uint)id >= (uint)_storage.Count) return false;
            return _tombstones.IsDeleted(id);
        }
        finally
        {
            _rwLock.ExitReadLock();
        }
    }

    /// <summary>
    /// Inserts an existing vector from storage by ID into the HNSW graph.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal void Insert(int id, ReadOnlySpan<float> vector)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        if (vector.Length != Dimensions)
            throw new ArgumentException($"Expected vector of dimension {Dimensions}, got {vector.Length}", nameof(vector));

        EnterWriteLockSafe();
        try
        {
            ArgumentOutOfRangeException.ThrowIfNegative(id);
            ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(id, _storage.Count);
            if (id < _nodeMaxLayers.Length && _nodeMaxLayers[id] != -1)
                throw new InvalidOperationException($"Node {id} is already inserted in the HNSW graph.");

            while (_metadata.Count <= id)
            {
                _metadata.Add(string.Empty);
            }

            InsertInternal(id, vector);
        }
        finally
        {
            _rwLock.ExitWriteLock();
        }
    }

    private void InsertInternal(int id, ReadOnlySpan<float> vector)
    {
        EnsureCapacity(id + 1);

        int nodeLayer = SelectRandomLayer();
        _nodeMaxLayers[id] = nodeLayer;

        if (_enterNodeId == -1)
        {
            _enterNodeId = id;
            _maxLayer = nodeLayer;
            return;
        }

        var scratch = GetScratch();
        if (!_isZeroCopyStorage)
        {
            scratch.EnsureVectorBuffers(Dimensions);
        }

        float[]? singleChunk = null;
        if (_inMemoryStorage != null)
        {
            _inMemoryStorage.TryGetSingleChunkArray(out singleChunk, out _);
        }

        fixed (float* pFlat = singleChunk)
        {
            int dims = Dimensions;
            int currObj = _enterNodeId;
            ReadOnlySpan<float> currVec = pFlat != null
                ? new ReadOnlySpan<float>(pFlat + (nint)currObj * dims, dims)
                : ReadVectorInto(currObj, scratch.VecBufA);
            float currDist = ComputeDistance(vector, currVec);

            // Phase 1: Greedy search from top down to nodeLayer + 1
            for (int l = _maxLayer; l > nodeLayer; l--)
            {
                bool changed = true;
                while (changed)
                {
                    changed = false;
                    var neighbors = GetNeighbors(currObj, l);
                    for (int n = 0; n < neighbors.Length; n++)
                    {
                        int neighbor = neighbors[n];
                        if (neighbor == -1) break;
                        ReadOnlySpan<float> nVec = pFlat != null
                            ? new ReadOnlySpan<float>(pFlat + (nint)neighbor * dims, dims)
                            : ReadVectorInto(neighbor, scratch.VecBufA);
                        float d = ComputeDistance(vector, nVec);
                        if (d < currDist)
                        {
                            currDist = d;
                            currObj = neighbor;
                            changed = true;
                        }
                    }
                }
            }

            // Phase 2: From min(maxLayer, nodeLayer) down to layer 0: search efConstruction and connect
            for (int l = Math.Min(_maxLayer, nodeLayer); l >= 0; l--)
            {
                SearchLayer(vector, currObj, _efConstruction, l, scratch, pFlat);
                int bestCandidate = scratch.Results.FindMin().Id;
                SelectAndLinkNeighbors(id, ref scratch.Results, l, scratch);
                if (bestCandidate != -1)
                {
                    currObj = bestCandidate;
                }
            }
        }

        if (nodeLayer > _maxLayer)
        {
            _maxLayer = nodeLayer;
            _enterNodeId = id;
        }
    }

    /// <summary>
    /// Searches the HNSW graph for the top-K nearest neighbors, writing results directly into the destination span.
    /// Performs zero GC heap allocations. Returns the number of results written.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public int Search(ReadOnlySpan<float> query, Span<SearchResult> destination, int efSearch = 64)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        if (query.Length != Dimensions)
            throw new ArgumentException($"Expected query dimension {Dimensions}, got {query.Length}");

        if (destination.Length == 0) return 0;

        EnterReadLockSafe();
        try
        {
            return SearchLocked(query, destination, efSearch, ReadOnlySpan<ulong>.Empty, predicate: null);
        }
        finally
        {
            _rwLock.ExitReadLock();
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private int SearchLocked(
        ReadOnlySpan<float> query,
        Span<SearchResult> destination,
        int efSearch,
        ReadOnlySpan<ulong> allowedBitmask,
        VectorFilterPredicate? predicate)
    {
        if (_enterNodeId == -1) return 0;

        var scratch = GetScratch();
        if (!_isZeroCopyStorage)
        {
            scratch.EnsureVectorBuffers(Dimensions);
        }

        float[]? singleChunk = null;
        if (_inMemoryStorage != null)
        {
            _inMemoryStorage.TryGetSingleChunkArray(out singleChunk, out _);
        }

        int dims = Dimensions;
        fixed (float* pFlat = singleChunk)
        {
            int currObj = _enterNodeId;
            ReadOnlySpan<float> currVec = pFlat != null
                ? new ReadOnlySpan<float>(pFlat + (nint)currObj * dims, dims)
                : ReadVectorInto(currObj, scratch.VecBufA);
            float currDist = ComputeDistance(query, currVec);

            // Greedy routing in upper layers
            for (int l = _maxLayer; l > 0; l--)
            {
                bool changed = true;
                while (changed)
                {
                    changed = false;
                    var neighbors = GetNeighbors(currObj, l);
                    for (int n = 0; n < neighbors.Length; n++)
                    {
                        int neighbor = neighbors[n];
                        if (neighbor == -1) break;
                        ReadOnlySpan<float> nVec = pFlat != null
                            ? new ReadOnlySpan<float>(pFlat + (nint)neighbor * dims, dims)
                            : ReadVectorInto(neighbor, scratch.VecBufA);
                        float d = ComputeDistance(query, nVec);
                        if (d < currDist)
                        {
                            currDist = d;
                            currObj = neighbor;
                            changed = true;
                        }
                    }
                }
            }

            // Beam search at layer 0
            int topK = destination.Length;
            int ef = Math.Max(efSearch, topK);
            SearchLayer(query, currObj, ef, 0, scratch, pFlat, filterDeleted: true, allowedBitmask, predicate);

            ref var w = ref scratch.Results;
            int resultCount = Math.Min(topK, w.Count);

            // Trim w down to topK best results (dequeue the worst results)
            while (w.Count > resultCount)
            {
                w.TryDequeue(out _, out _);
            }

            int metaCount = _metadata.Count;

            // w is a max-heap on distance, so TryDequeue pops the farthest among the topK first.
            // Populating backwards fills destination[resultCount-1 ... 0], placing highest score (closest) at index 0!
            for (int i = resultCount - 1; i >= 0; i--)
            {
                w.TryDequeue(out int id, out _);
                ReadOnlySpan<float> vec = pFlat != null
                    ? new ReadOnlySpan<float>(pFlat + (nint)id * dims, dims)
                    : ReadVectorInto(id, scratch.VecBufA);
                float score = DistanceKernels.DotProduct(query, vec);
                string meta = (id < metaCount) ? _metadata[id] : string.Empty;
                destination[i] = new SearchResult(id, score, meta);
            }

            return resultCount;
        }
    }

    /// <summary>
    /// Searches the HNSW graph for the top-K nearest neighbors.
    /// Allocates the result array once and delegates to the zero-allocation overload.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public SearchResult[] Search(ReadOnlySpan<float> query, int topK, int efSearch = 64)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        if (query.Length != Dimensions)
            throw new ArgumentException($"Expected query dimension {Dimensions}, got {query.Length}");

        if (topK <= 0) return Array.Empty<SearchResult>();

        EnterReadLockSafe();
        try
        {
            if (_enterNodeId == -1) return Array.Empty<SearchResult>();

            int count = Math.Min(topK, _storage.Count);
            if (count <= 0) return Array.Empty<SearchResult>();

            var results = new SearchResult[count];
            int written = SearchLocked(query, results.AsSpan(), efSearch, ReadOnlySpan<ulong>.Empty, predicate: null);
            if (written < count)
            {
                Array.Resize(ref results, written);
            }
            return results;
        }
        finally
        {
            _rwLock.ExitReadLock();
        }
    }

    /// <summary>
    /// Performs adaptive filtered ANN search using a precomputed bitmask:
    /// runs direct SIMD scan over set bits when selectivity is below 5%, or inline pre-filtered HNSW
    /// with selectivity-scaled <c>efSearch</c> and exact fallback otherwise.
    /// </summary>
    public SearchResult[] SearchFiltered(
        ReadOnlySpan<float> query,
        int topK,
        ReadOnlySpan<ulong> allowedBitmask,
        int efSearch = 64)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        if (query.Length != Dimensions)
            throw new ArgumentException($"Expected query dimension {Dimensions}, got {query.Length}");
        if (topK <= 0 || allowedBitmask.IsEmpty) return Array.Empty<SearchResult>();

        EnterReadLockSafe();
        try
        {
            int total = _storage.Count;
            if (total == 0) return Array.Empty<SearchResult>();

            int matchCount = FilteredSearchHelper.CountSetBits(allowedBitmask, total);
            if (matchCount == 0) return Array.Empty<SearchResult>();

            var results = new SearchResult[Math.Min(topK, matchCount)];
            double selectivity = matchCount / (double)total;

            if (selectivity >= FilteredSearchHelper.LowSelectivityThreshold && matchCount > topK * 2 && _enterNodeId != -1)
            {
                int adaptedEf = FilteredSearchHelper.ComputeAdaptiveEf(Math.Max(efSearch, topK), selectivity, total);
                int written = SearchLocked(query, results.AsSpan(), adaptedEf, allowedBitmask, predicate: null);
                if (written >= results.Length) return results;
            }

            int exactWritten = ExactFilteredScanLocked(query, results.AsSpan(), allowedBitmask, predicate: null);
            if (exactWritten < results.Length) Array.Resize(ref results, exactWritten);
            return results;
        }
        finally
        {
            _rwLock.ExitReadLock();
        }
    }

    /// <summary>
    /// Performs adaptive filtered ANN search evaluating <paramref name="predicate"/> over each candidate's ID and metadata.
    /// Falls back automatically to an exact filtered scan if post-filtered traversal finds fewer than <paramref name="topK"/> matches.
    /// </summary>
    public SearchResult[] SearchFiltered(
        ReadOnlySpan<float> query,
        int topK,
        VectorFilterPredicate predicate,
        int efSearch = 64)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        ArgumentNullException.ThrowIfNull(predicate);
        if (query.Length != Dimensions)
            throw new ArgumentException($"Expected query dimension {Dimensions}, got {query.Length}");
        if (topK <= 0) return Array.Empty<SearchResult>();

        EnterReadLockSafe();
        try
        {
            int total = _storage.Count;
            int active = Math.Max(0, total - _tombstones.DeletedCount);
            if (active == 0) return Array.Empty<SearchResult>();

            var results = new SearchResult[Math.Min(topK, active)];
            if (_enterNodeId != -1)
            {
                int adaptedEf = Math.Min(total, Math.Max(efSearch * 4, topK * 8));
                int written = SearchLocked(query, results.AsSpan(), adaptedEf, ReadOnlySpan<ulong>.Empty, predicate);
                if (written >= results.Length) return results;
            }

            int exactWritten = ExactFilteredScanLocked(query, results.AsSpan(), ReadOnlySpan<ulong>.Empty, predicate);
            if (exactWritten < results.Length) Array.Resize(ref results, exactWritten);
            return results;
        }
        finally
        {
            _rwLock.ExitReadLock();
        }
    }

    /// <summary>
    /// ACORN-style 2-hop predicate-aware filtered HNSW search using a precomputed allowed bitmask.
    /// During layer-0 expansion, when a 1-hop neighbor fails the filter, its 2-hop neighbors are
    /// probed directly so sparse predicate subgraphs stay navigable without bloating the candidate heap.
    /// Falls back to an exact filtered scan if fewer than <paramref name="topK"/> matches are discovered.
    /// </summary>
    public SearchResult[] SearchFilteredAcorn(
        ReadOnlySpan<float> query,
        int topK,
        ReadOnlySpan<ulong> allowedBitmask,
        int efSearch = 64)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        if (query.Length != Dimensions)
            throw new ArgumentException($"Expected query dimension {Dimensions}, got {query.Length}");
        if (topK <= 0 || allowedBitmask.IsEmpty) return Array.Empty<SearchResult>();

        EnterReadLockSafe();
        try
        {
            int total = _storage.Count;
            if (total == 0) return Array.Empty<SearchResult>();

            int matchCount = FilteredSearchHelper.CountSetBits(allowedBitmask, total);
            if (matchCount == 0) return Array.Empty<SearchResult>();

            var results = new SearchResult[Math.Min(topK, matchCount)];
            if (_enterNodeId != -1 && matchCount > topK)
            {
                int adaptedEf = Math.Min(total, Math.Max(efSearch, topK * 4));
                int written = SearchAcornLocked(query, results.AsSpan(), adaptedEf, allowedBitmask, predicate: null);
                if (written >= results.Length) return results;
            }

            int exactWritten = ExactFilteredScanLocked(query, results.AsSpan(), allowedBitmask, predicate: null);
            if (exactWritten < results.Length) Array.Resize(ref results, exactWritten);
            return results;
        }
        finally
        {
            _rwLock.ExitReadLock();
        }
    }

    /// <summary>
    /// ACORN-style 2-hop predicate-aware filtered HNSW search evaluating <paramref name="predicate"/>.
    /// Expands 2-hop neighbors through predicate-failing bridge nodes on layer 0 to maintain connectivity
    /// under selective filters, with exact filtered scan fallback if fewer than <paramref name="topK"/> matches are found.
    /// </summary>
    public SearchResult[] SearchFilteredAcorn(
        ReadOnlySpan<float> query,
        int topK,
        VectorFilterPredicate predicate,
        int efSearch = 64)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        ArgumentNullException.ThrowIfNull(predicate);
        if (query.Length != Dimensions)
            throw new ArgumentException($"Expected query dimension {Dimensions}, got {query.Length}");
        if (topK <= 0) return Array.Empty<SearchResult>();

        EnterReadLockSafe();
        try
        {
            int total = _storage.Count;
            int active = Math.Max(0, total - _tombstones.DeletedCount);
            if (active == 0) return Array.Empty<SearchResult>();

            var results = new SearchResult[Math.Min(topK, active)];
            if (_enterNodeId != -1)
            {
                int adaptedEf = Math.Min(total, Math.Max(efSearch * 2, topK * 4));
                int written = SearchAcornLocked(query, results.AsSpan(), adaptedEf, ReadOnlySpan<ulong>.Empty, predicate);
                if (written >= results.Length) return results;
            }

            int exactWritten = ExactFilteredScanLocked(query, results.AsSpan(), ReadOnlySpan<ulong>.Empty, predicate);
            if (exactWritten < results.Length) Array.Resize(ref results, exactWritten);
            return results;
        }
        finally
        {
            _rwLock.ExitReadLock();
        }
    }

    private int SearchAcornLocked(
        ReadOnlySpan<float> query,
        Span<SearchResult> destination,
        int efSearch,
        ReadOnlySpan<ulong> allowedBitmask,
        VectorFilterPredicate? predicate)
    {
        int total = _storage.Count;
        if (total == 0 || _enterNodeId == -1) return 0;

        var scratch = GetScratch();
        if (!_isZeroCopyStorage) scratch.EnsureVectorBuffers(Dimensions);

        int dims = Dimensions;
        float[]? singleChunk = null;
        if (_storage is InMemoryVectorStorage inMem)
            inMem.TryGetSingleChunkArray(out singleChunk, out _);

        fixed (float* pFlat = singleChunk)
        {
            int currObj = _enterNodeId;
            float currDist = ComputeDistance(query, pFlat != null
                ? new ReadOnlySpan<float>(pFlat + (nint)currObj * dims, dims)
                : ReadVectorInto(currObj, scratch.VecBufA));

            // Greedy descent on upper layers (unfiltered bridge traversal).
            for (int lc = _maxLayer; lc > 0; lc--)
            {
                bool changed = true;
                while (changed)
                {
                    changed = false;
                    ReadOnlySpan<int> neighbors = GetNeighbors(currObj, lc);
                    for (int n = 0; n < neighbors.Length; n++)
                    {
                        int e = neighbors[n];
                        if (e == -1) break;
                        float d = ComputeDistance(query, pFlat != null
                            ? new ReadOnlySpan<float>(pFlat + (nint)e * dims, dims)
                            : ReadVectorInto(e, scratch.VecBufA));
                        if (d < currDist)
                        {
                            currDist = d;
                            currObj = e;
                            changed = true;
                        }
                    }
                }
            }

            // ACORN 2-hop predicate-aware expansion on layer 0.
            int ef = Math.Max(efSearch, destination.Length);
            scratch.EnsureCapacity(total, ef);
            uint tag = ++scratch.CurrentTag;
            if (tag == 0)
            {
                Array.Clear(scratch.VisitedTags, 0, scratch.VisitedTags.Length);
                tag = ++scratch.CurrentTag;
            }

            ref var candidates = ref scratch.Candidates;
            ref var results = ref scratch.Results;
            candidates.Clear();
            results.Clear();

            bool checkDeleted = _tombstones.HasAnyDeleted;
            bool hasBitmask = !allowedBitmask.IsEmpty;
            bool hasPred = predicate is not null;
            int metaCount = _metadata.Count;
            int[] layer0 = _layer0Edges;
            int m0 = _m0;

            fixed (uint* pVisited = scratch.VisitedTags)
            {
                pVisited[currObj] = tag;
                candidates.Enqueue(currObj, currDist);
                bool enterMatch = (!checkDeleted || !_tombstones.IsDeleted(currObj))
                    && (!hasBitmask || FilteredSearchHelper.IsBitSet(allowedBitmask, currObj))
                    && (!hasPred || predicate!(currObj, currObj < metaCount ? _metadata[currObj] : string.Empty));
                if (enterMatch) results.Enqueue(currObj, currDist);
                float worstDist = enterMatch ? currDist : float.MaxValue;
                int traversed = 1;
                int maxBridgeExpansions = Math.Max(ef * 8, 256);

                while (candidates.Count > 0)
                {
                    candidates.TryDequeue(out int c, out float dC);
                    if (results.Count >= ef && dC > worstDist) break;
                    if (traversed > maxBridgeExpansions && results.Count == 0) break;

                    ReadOnlySpan<int> neighbors = new ReadOnlySpan<int>(layer0, c * m0, m0);
                    for (int n = 0; n < neighbors.Length; n++)
                    {
                        int e = neighbors[n];
                        if (e == -1) break;
                        if (pVisited[e] == tag) continue;
                        pVisited[e] = tag;

                        bool eMatches = (!checkDeleted || !_tombstones.IsDeleted(e))
                            && (!hasBitmask || FilteredSearchHelper.IsBitSet(allowedBitmask, e))
                            && (!hasPred || predicate!(e, e < metaCount ? _metadata[e] : string.Empty));
                        if (eMatches)
                        {
                            float dE = ComputeDistance(query, pFlat != null
                                ? new ReadOnlySpan<float>(pFlat + (nint)e * dims, dims)
                                : ReadVectorInto(e, scratch.VecBufA));
                            if (dE < worstDist || results.Count < ef)
                            {
                                candidates.Enqueue(e, dE);
                                results.Enqueue(e, dE);
                                if (results.Count > ef) results.TryDequeue(out _, out _);
                                if (results.Count >= ef) results.Peek(out _, out worstDist);
                                traversed++;
                            }
                        }
                        else
                        {
                            // 2-hop ACORN expansion through non-matching 1-hop neighbor e.
                            ReadOnlySpan<int> hop2 = new ReadOnlySpan<int>(layer0, e * m0, m0);
                            for (int h = 0; h < hop2.Length; h++)
                            {
                                int f = hop2[h];
                                if (f == -1) break;
                                if (pVisited[f] == tag) continue;
                                pVisited[f] = tag;
                                bool fMatches = (!checkDeleted || !_tombstones.IsDeleted(f))
                                    && (!hasBitmask || FilteredSearchHelper.IsBitSet(allowedBitmask, f))
                                    && (!hasPred || predicate!(f, f < metaCount ? _metadata[f] : string.Empty));
                                if (!fMatches) continue;

                                float dF = ComputeDistance(query, pFlat != null
                                    ? new ReadOnlySpan<float>(pFlat + (nint)f * dims, dims)
                                    : ReadVectorInto(f, scratch.VecBufA));
                                if (dF < worstDist || results.Count < ef)
                                {
                                    candidates.Enqueue(f, dF);
                                    results.Enqueue(f, dF);
                                    if (results.Count > ef) results.TryDequeue(out _, out _);
                                    if (results.Count >= ef) results.Peek(out _, out worstDist);
                                    traversed++;
                                }
                            }
                            traversed++;
                        }
                    }
                }
            }

            int found = results.Count;
            while (results.Count > destination.Length)
                results.TryDequeue(out _, out _);

            int written = results.Count;
            for (int i = written - 1; i >= 0; i--)
            {
                results.TryDequeue(out int id, out float dist);
                string meta = id < metaCount ? _metadata[id] : string.Empty;
                destination[i] = new SearchResult(id, 1.0f - dist, meta);
            }
            return Math.Min(found, written);
        }
    }

    private int ExactFilteredScanLocked(
        ReadOnlySpan<float> query,
        Span<SearchResult> destination,
        ReadOnlySpan<ulong> allowedBitmask,
        VectorFilterPredicate? predicate)
    {
        int total = _storage.Count;
        int topK = destination.Length;
        var scratch = GetScratch();
        if (!_isZeroCopyStorage) scratch.EnsureVectorBuffers(Dimensions);

        float[]? singleChunk = null;
        _inMemoryStorage?.TryGetSingleChunkArray(out singleChunk, out _);

        var heapBuf = ArrayPool<(int Id, float Dist)>.Shared.Rent(topK + 1);
        var queue = new ValueMinHeap(heapBuf);
        float minScore = float.MinValue;
        bool hasBitmask = !allowedBitmask.IsEmpty;
        bool checkDeleted = _tombstones.HasAnyDeleted;
        int metaCount = _metadata.Count;
        int dims = Dimensions;

        try
        {
            fixed (float* pFlat = singleChunk)
            {
                if (hasBitmask)
                {
                    int maxWords = Math.Min(allowedBitmask.Length, (total + 63) >> 6);
                    for (int w = 0; w < maxWords; w++)
                    {
                        ulong word = allowedBitmask[w];
                        int baseId = w << 6;
                        while (word != 0UL)
                        {
                            int bit = BitOperations.TrailingZeroCount(word);
                            word &= word - 1UL;
                            int id = baseId + bit;
                            if (id >= total) break;
                            if (checkDeleted && _tombstones.IsDeleted(id)) continue;

                            ReadOnlySpan<float> vec = pFlat != null
                                ? new ReadOnlySpan<float>(pFlat + (nint)id * dims, dims)
                                : ReadVectorInto(id, scratch.VecBufA);
                            float score = DistanceKernels.DotProduct(query, vec);
                            if (queue.Count < topK)
                            {
                                queue.Enqueue(id, score);
                                if (queue.Count == topK) queue.Peek(out _, out minScore);
                            }
                            else if (score > minScore)
                            {
                                queue.TryDequeue(out _, out _);
                                queue.Enqueue(id, score);
                                queue.Peek(out _, out minScore);
                            }
                        }
                    }
                }
                else
                {
                    for (int id = 0; id < total; id++)
                    {
                        if (checkDeleted && _tombstones.IsDeleted(id)) continue;
                        if (predicate is not null)
                        {
                            string m = id < metaCount ? _metadata[id] : string.Empty;
                            if (!predicate(id, m)) continue;
                        }

                        ReadOnlySpan<float> vec = pFlat != null
                            ? new ReadOnlySpan<float>(pFlat + (nint)id * dims, dims)
                            : ReadVectorInto(id, scratch.VecBufA);
                        float score = DistanceKernels.DotProduct(query, vec);
                        if (queue.Count < topK)
                        {
                            queue.Enqueue(id, score);
                            if (queue.Count == topK) queue.Peek(out _, out minScore);
                        }
                        else if (score > minScore)
                        {
                            queue.TryDequeue(out _, out _);
                            queue.Enqueue(id, score);
                            queue.Peek(out _, out minScore);
                        }
                    }
                }
            }

            int written = queue.Count;
            for (int i = written - 1; i >= 0; i--)
            {
                queue.TryDequeue(out int id, out float score);
                string meta = id < metaCount ? _metadata[id] : string.Empty;
                destination[i] = new SearchResult(id, score, meta);
            }
            return written;
        }
        finally
        {
            ArrayPool<(int Id, float Dist)>.Shared.Return(heapBuf);
        }
    }

    private void SearchLayer(
        ReadOnlySpan<float> query,
        int enterNode,
        int ef,
        int layer,
        HnswSearchScratch scratch,
        float* pFlat)
        => SearchLayer(query, enterNode, ef, layer, scratch, pFlat, filterDeleted: false, ReadOnlySpan<ulong>.Empty, predicate: null);

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void SearchLayer(
        ReadOnlySpan<float> query,
        int enterNode,
        int ef,
        int layer,
        HnswSearchScratch scratch,
        float* pFlat,
        bool filterDeleted,
        ReadOnlySpan<ulong> allowedBitmask,
        VectorFilterPredicate? predicate)
    {
        scratch.EnsureCapacity(_storage.Count, ef);

        uint tag = ++scratch.CurrentTag;
        if (tag == 0)
        {
            Array.Clear(scratch.VisitedTags, 0, scratch.VisitedTags.Length);
            tag = ++scratch.CurrentTag;
        }

        ref var candidates = ref scratch.Candidates;
        ref var results = ref scratch.Results;

        candidates.Clear();
        results.Clear();

        int dims = Dimensions;
        int[]? layer0 = layer == 0 ? _layer0Edges : null;
        int m0 = _m0;
        bool checkDeleted = filterDeleted && _tombstones.HasAnyDeleted;
        bool hasBitmask = !allowedBitmask.IsEmpty;
        bool hasPred = predicate is not null;
        int metaCount = _metadata.Count;

        fixed (uint* pVisited = scratch.VisitedTags)
        {
            ReadOnlySpan<float> enterVec = pFlat != null
                ? new ReadOnlySpan<float>(pFlat + (nint)enterNode * dims, dims)
                : ReadVectorInto(enterNode, scratch.VecBufA);
            float dEnter = ComputeDistance(query, enterVec);
            candidates.Enqueue(enterNode, dEnter);
            pVisited[enterNode] = tag;

            bool enterEligible = (!checkDeleted || !_tombstones.IsDeleted(enterNode))
                              && (!hasBitmask || FilteredSearchHelper.IsBitSet(allowedBitmask, enterNode))
                              && (!hasPred || predicate!(enterNode, enterNode < metaCount ? _metadata[enterNode] : string.Empty));
            if (enterEligible)
            {
                results.Enqueue(enterNode, dEnter);
            }

            float worstDist = enterEligible ? dEnter : float.MaxValue;
            int traversed = 1;

            while (candidates.Count > 0)
            {
                candidates.TryDequeue(out int c, out float dC);
                if (results.Count >= ef && dC > worstDist) break;
                if (traversed > ef * 4 && results.Count == 0 && (hasBitmask || hasPred)) break;

                ReadOnlySpan<int> neighbors = layer0 != null
                    ? new ReadOnlySpan<int>(layer0, c * m0, m0)
                    : GetNeighbors(c, layer);

                for (int n = 0; n < neighbors.Length; n++)
                {
                    int e = neighbors[n];
                    if (e == -1) break;

                    if (pVisited[e] != tag)
                    {
                        pVisited[e] = tag;
                        if (pFlat != null && Sse.IsSupported && n + 1 < neighbors.Length)
                        {
                            int next = neighbors[n + 1];
                            if (next >= 0 && pVisited[next] != tag)
                            {
                                Sse.Prefetch0(pFlat + (nint)next * dims);
                            }
                        }

                        ReadOnlySpan<float> vecE = pFlat != null
                            ? new ReadOnlySpan<float>(pFlat + (nint)e * dims, dims)
                            : ReadVectorInto(e, scratch.VecBufA);
                        float dE = ComputeDistance(query, vecE);

                        bool eDeleted = checkDeleted && _tombstones.IsDeleted(e);
                        bool eMatches = !eDeleted
                                     && (!hasBitmask || FilteredSearchHelper.IsBitSet(allowedBitmask, e))
                                     && (!hasPred || predicate!(e, e < metaCount ? _metadata[e] : string.Empty));

                        if (eMatches && (dE < worstDist || results.Count < ef))
                        {
                            candidates.Enqueue(e, dE);
                            results.Enqueue(e, dE);
                            if (results.Count > ef)
                            {
                                results.TryDequeue(out _, out _);
                            }
                            if (results.Count >= ef)
                            {
                                results.Peek(out _, out worstDist);
                            }
                            traversed++;
                        }
                        else if (eDeleted || hasBitmask || hasPred)
                        {
                            if (dE < worstDist || traversed < ef * 2)
                            {
                                candidates.Enqueue(e, dE);
                                traversed++;
                            }
                        }
                    }
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float ComputeDistance(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        return DistanceKernels.CosineDistance(a, b);
    }

    private ReadOnlySpan<int> GetNeighbors(int id, int layer)
    {
        if (layer == 0)
        {
            int offset = checked((int)((long)id * _m0));
            return _layer0Edges.AsSpan(offset, _m0);
        }
        if (layer - 1 < _upperLayers.Count)
        {
            var layerArr = _upperLayers[layer - 1];
            int offset = checked((int)((long)id * _m));
            if (offset + _m <= layerArr.Length)
                return layerArr.AsSpan(offset, _m);
        }
        return ReadOnlySpan<int>.Empty;
    }

    private Span<int> GetNeighborsSpan(int id, int layer)
    {
        if (layer == 0)
        {
            int offset = checked((int)((long)id * _m0));
            return _layer0Edges.AsSpan(offset, _m0);
        }
        while (_upperLayers.Count < layer)
        {
            var newL = new int[checked((int)((long)_nodeMaxLayers.Length * _m))];
            Array.Fill(newL, -1);
            _upperLayers.Add(newL);
        }
        var arr = _upperLayers[layer - 1];
        int upperOffset = checked((int)((long)id * _m));
        return arr.AsSpan(upperOffset, _m);
    }

    private void SelectAndLinkNeighbors(int id, ref ValueMaxHeap results, int layer, HnswSearchScratch scratch)
    {
        int maxConn = layer == 0 ? _m0 : _m;

        // results is a max-heap on distance (worst node at root).
        // Truncate to keep the maxConn closest items (those with smallest distance).
        while (results.Count > maxConn)
        {
            results.TryDequeue(out _, out _);
        }

        int count = results.Count;
        const int StackAllocIntLimit = 256;
        int[]? rented = count > StackAllocIntLimit ? ArrayPool<int>.Shared.Rent(count) : null;
        try
        {
            Span<int> selected = rented != null ? rented.AsSpan(0, count) : stackalloc int[count];
            for (int i = count - 1; i >= 0; i--)
            {
                results.TryDequeue(out int neighbor, out _);
                selected[i] = neighbor;
            }

            var myNeighbors = GetNeighborsSpan(id, layer);
            selected.CopyTo(myNeighbors);
            if (selected.Length < maxConn)
            {
                myNeighbors.Slice(selected.Length).Fill(-1);
            }

            for (int i = 0; i < selected.Length; i++)
            {
                AddBidirectionalEdge(selected[i], id, layer, maxConn, scratch);
            }
        }
        finally
        {
            if (rented != null)
            {
                ArrayPool<int>.Shared.Return(rented);
            }
        }
    }

    private void AddBidirectionalEdge(int from, int to, int layer, int maxConn, HnswSearchScratch scratch)
    {
        var existing = GetNeighborsSpan(from, layer);
        int freeSlot = -1;
        int worstSlot = -1;
        float worstDist = float.MinValue;
        ReadOnlySpan<float> fromVec = ReadVectorInto(from, scratch.VecBufA);
        float distToTo = ComputeDistance(fromVec, ReadVectorInto(to, scratch.VecBufB));

        for (int i = 0; i < maxConn; i++)
        {
            int neighbor = existing[i];
            if (neighbor == to) return; // already linked
            if (neighbor == -1)
            {
                freeSlot = i;
                break;
            }
            float d = ComputeDistance(fromVec, ReadVectorInto(neighbor, scratch.VecBufB));
            if (d > worstDist)
            {
                worstDist = d;
                worstSlot = i;
            }
        }

        if (freeSlot != -1)
        {
            existing[freeSlot] = to;
        }
        else if (worstSlot != -1 && distToTo < worstDist)
        {
            existing[worstSlot] = to;
        }
    }

    private int SelectRandomLayer()
    {
        double r = Random.Shared.NextDouble();
        if (r <= 0.0) r = 0.0000001;
        return (int)(-Math.Log(r) * _mL);
    }

    private void EnsureCapacity(int requiredCount)
    {
        if (requiredCount <= _nodeMaxLayers.Length) return;
        int oldNodeLen = _nodeMaxLayers.Length;
        int newCap = Math.Max(oldNodeLen * 2, requiredCount);

        Array.Resize(ref _nodeMaxLayers, newCap);
        _nodeMaxLayers.AsSpan(oldNodeLen).Fill(-1);

        int oldL0Len = _layer0Edges.Length;
        Array.Resize(ref _layer0Edges, checked((int)((long)newCap * _m0)));
        _layer0Edges.AsSpan(oldL0Len).Fill(-1);

        for (int l = 0; l < _upperLayers.Count; l++)
        {
            var arr = _upperLayers[l];
            int oldLen = arr.Length;
            Array.Resize(ref arr, checked((int)((long)newCap * _m)));
            arr.AsSpan(oldLen).Fill(-1);
            _upperLayers[l] = arr;
        }
    }

    /// <summary>
    /// Zero-downtime compaction: snapshots active vectors under a brief read lock, builds a fresh compacted
    /// HNSW graph off-lock while readers continue querying uninterrupted, catches up concurrent mutations,
    /// and atomically swaps internal graph and storage references.
    /// Returns an ID map where <c>map[oldId]</c> is the new dense ID or <c>-1</c> if deleted.
    /// </summary>
    private readonly Lock _compactLock = new();

    public int[] Compact()
    {
        lock (_compactLock)
        {
            return CompactCore();
        }
    }

    private int[] CompactCore()
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);

        int snapCount;
        long snapVersion;
        ulong[] snapTombstones;
        float[][] activeVecs;
        List<string> snapMeta;
        int[] idMap;

        EnterReadLockSafe();
        try
        {
            snapCount = _storage.Count;
            snapVersion = _version;
            snapTombstones = _tombstones.SnapshotBits(snapCount);
            snapMeta = new List<string>(snapCount);
            idMap = new int[snapCount];
            Array.Fill(idMap, -1);

            int activeCount = 0;
            for (int i = 0; i < snapCount; i++)
            {
                if (!TombstoneSet.IsBitSet(snapTombstones, i)) activeCount++;
            }

            activeVecs = new float[activeCount][];
            int newId = 0;
            for (int oldId = 0; oldId < snapCount; oldId++)
            {
                if (TombstoneSet.IsBitSet(snapTombstones, oldId)) continue;
                idMap[oldId] = newId;
                var copy = new float[Dimensions];
                _storage.ReadVector(oldId, copy);
                activeVecs[newId] = copy;
                snapMeta.Add(oldId < _metadata.Count ? _metadata[oldId] : string.Empty);
                newId++;
            }
        }
        finally
        {
            _rwLock.ExitReadLock();
        }

        // Build compacted HNSW graph completely off-lock
        var newStorage = new InMemoryVectorStorage(Dimensions);
        using var shadowHnsw = new HnswVectorIndex(newStorage, _m, _efConstruction, Math.Max(65536, activeVecs.Length + 16), leaveStorageOpen: true);
        for (int i = 0; i < activeVecs.Length; i++)
        {
            shadowHnsw.Add(activeVecs[i], snapMeta[i]);
        }

        EnterWriteLockSafe();
        try
        {
            int liveCount = _storage.Count;
            if (_version != snapVersion)
            {
                for (int oldId = 0; oldId < snapCount; oldId++)
                {
                    if (idMap[oldId] >= 0 && _tombstones.IsDeleted(oldId))
                    {
                        shadowHnsw._tombstones.MarkDeleted(idMap[oldId], shadowHnsw.Count);
                        idMap[oldId] = -1;
                    }
                }

                if (liveCount > snapCount)
                {
                    Array.Resize(ref idMap, liveCount);
                    float[] vecBuf = ArrayPool<float>.Shared.Rent(Dimensions);
                    try
                    {
                        for (int oldId = snapCount; oldId < liveCount; oldId++)
                        {
                            if (_tombstones.IsDeleted(oldId))
                            {
                                idMap[oldId] = -1;
                                continue;
                            }

                            Span<float> vec = vecBuf.AsSpan(0, Dimensions);
                            _storage.ReadVector(oldId, vec);
                            int mapped = shadowHnsw.Count;
                            string meta = oldId < _metadata.Count ? _metadata[oldId] : string.Empty;
                            shadowHnsw.Add(vec, meta);
                            idMap[oldId] = mapped;
                        }
                    }
                    finally
                    {
                        ArrayPool<float>.Shared.Return(vecBuf);
                    }
                }
            }

            IVectorStorage oldStorage = _storage;
            _storage = shadowHnsw._storage;
            _inMemoryStorage = newStorage;
            _isZeroCopyStorage = true;
            _layer0Edges = shadowHnsw._layer0Edges;
            _upperLayers = shadowHnsw._upperLayers;
            _nodeMaxLayers = shadowHnsw._nodeMaxLayers;
            _enterNodeId = shadowHnsw._enterNodeId;
            _maxLayer = shadowHnsw._maxLayer;
            _metadata = shadowHnsw._metadata;
            _tombstones = shadowHnsw._tombstones;
            _version++;

            if (!_leaveStorageOpen)
            {
                oldStorage.Dispose();
            }
            return idMap;
        }
        finally
        {
            _rwLock.ExitWriteLock();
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
        }
        finally
        {
            _rwLock.ExitWriteLock();
            _rwLock.Dispose();
        }
    }
}

/// <summary>
/// Thread-static scratch workspace for zero-allocation HNSW graph search.
/// </summary>
internal sealed class HnswSearchScratch
{
    public uint CurrentTag;
    public uint[] VisitedTags;
    public ValueMinHeap Candidates;
    public ValueMaxHeap Results;
    public float[] VecBufA = Array.Empty<float>();
    public float[] VecBufB = Array.Empty<float>();

    public HnswSearchScratch(int initialNodes = 1024, int initialCapacity = 256)
    {
        CurrentTag = 0;
        VisitedTags = new uint[initialNodes];
        Candidates = new ValueMinHeap(new (int, float)[initialCapacity]);
        Results = new ValueMaxHeap(new (int, float)[initialCapacity]);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void EnsureVectorBuffers(int dimensions)
    {
        if (VecBufA.Length < dimensions)
        {
            VecBufA = new float[dimensions];
        }
        if (VecBufB.Length < dimensions)
        {
            VecBufB = new float[dimensions];
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void EnsureCapacity(int nodeCount, int ef)
    {
        if (VisitedTags.Length < nodeCount)
        {
            int newCap = Math.Max(nodeCount + 256, VisitedTags.Length * 2);
            Array.Resize(ref VisitedTags, newCap);
        }
        int minHeapCap = Math.Max(ef + 1, 256);
        Candidates.EnsureCapacity(minHeapCap);
        Results.EnsureCapacity(minHeapCap);
    }
}

/// <summary>
/// Zero-allocation, struct-based binary min-heap for (nodeId, distance) pairs.
/// Root contains the item with the minimum distance.
/// </summary>
internal struct ValueMinHeap
{
    private (int Id, float Dist)[] _buffer;
    private int _count;

    public ValueMinHeap((int Id, float Dist)[] buffer)
    {
        _buffer = buffer;
        _count = 0;
    }

    public readonly int Count => _count;
    public readonly bool IsEmpty => _count == 0;
    public readonly int Capacity => _buffer.Length;
    internal (int Id, float Dist)[] Buffer => _buffer;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void Clear() => _count = 0;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void EnsureCapacity(int minCapacity)
    {
        if (_buffer.Length < minCapacity)
        {
            Array.Resize(ref _buffer, Math.Max(minCapacity, _buffer.Length * 2));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void Enqueue(int id, float dist)
    {
        if (_count == _buffer.Length)
        {
            Array.Resize(ref _buffer, Math.Max(4, _buffer.Length * 2));
        }

        int i = _count++;
        while (i > 0)
        {
            int p = (i - 1) >> 1;
            if (dist >= _buffer[p].Dist) break;
            _buffer[i] = _buffer[p];
            i = p;
        }
        _buffer[i] = (id, dist);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public bool TryDequeue(out int id, out float dist)
    {
        if (_count == 0)
        {
            id = -1;
            dist = float.MaxValue;
            return false;
        }

        id = _buffer[0].Id;
        dist = _buffer[0].Dist;
        _count--;

        if (_count > 0)
        {
            var target = _buffer[_count];
            int i = 0;
            int half = _count >> 1;
            while (i < half)
            {
                int child = (i << 1) + 1;
                int right = child + 1;
                if (right < _count && _buffer[right].Dist < _buffer[child].Dist)
                {
                    child = right;
                }
                if (target.Dist <= _buffer[child].Dist) break;
                _buffer[i] = _buffer[child];
                i = child;
            }
            _buffer[i] = target;
        }

        return true;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public bool Peek(out int id, out float dist)
    {
        if (_count == 0)
        {
            id = -1;
            dist = float.MaxValue;
            return false;
        }
        id = _buffer[0].Id;
        dist = _buffer[0].Dist;
        return true;
    }
}

/// <summary>
/// Zero-allocation, struct-based binary max-heap for (nodeId, distance) pairs.
/// Root contains the item with the maximum distance (worst candidate in top results).
/// </summary>
internal struct ValueMaxHeap
{
    private (int Id, float Dist)[] _buffer;
    private int _count;

    public ValueMaxHeap((int Id, float Dist)[] buffer)
    {
        _buffer = buffer;
        _count = 0;
    }

    public readonly int Count => _count;
    public readonly bool IsEmpty => _count == 0;
    public readonly int Capacity => _buffer.Length;
    internal (int Id, float Dist)[] Buffer => _buffer;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void Clear() => _count = 0;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void EnsureCapacity(int minCapacity)
    {
        if (_buffer.Length < minCapacity)
        {
            Array.Resize(ref _buffer, Math.Max(minCapacity, _buffer.Length * 2));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void Enqueue(int id, float dist)
    {
        if (_count == _buffer.Length)
        {
            Array.Resize(ref _buffer, Math.Max(4, _buffer.Length * 2));
        }

        int i = _count++;
        while (i > 0)
        {
            int p = (i - 1) >> 1;
            if (dist <= _buffer[p].Dist) break;
            _buffer[i] = _buffer[p];
            i = p;
        }
        _buffer[i] = (id, dist);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public bool TryDequeue(out int id, out float dist)
    {
        if (_count == 0)
        {
            id = -1;
            dist = float.MinValue;
            return false;
        }

        id = _buffer[0].Id;
        dist = _buffer[0].Dist;
        _count--;

        if (_count > 0)
        {
            var target = _buffer[_count];
            int i = 0;
            int half = _count >> 1;
            while (i < half)
            {
                int child = (i << 1) + 1;
                int right = child + 1;
                if (right < _count && _buffer[right].Dist > _buffer[child].Dist)
                {
                    child = right;
                }
                if (target.Dist >= _buffer[child].Dist) break;
                _buffer[i] = _buffer[child];
                i = child;
            }
            _buffer[i] = target;
        }

        return true;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public bool Peek(out int id, out float dist)
    {
        if (_count == 0)
        {
            id = -1;
            dist = float.MinValue;
            return false;
        }
        id = _buffer[0].Id;
        dist = _buffer[0].Dist;
        return true;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public readonly (int Id, float Dist) FindMin()
    {
        if (_count == 0) return (-1, float.MaxValue);
        int bestId = _buffer[0].Id;
        float bestDist = _buffer[0].Dist;
        for (int i = 1; i < _count; i++)
        {
            if (_buffer[i].Dist < bestDist)
            {
                bestDist = _buffer[i].Dist;
                bestId = _buffer[i].Id;
            }
        }
        return (bestId, bestDist);
    }
}
