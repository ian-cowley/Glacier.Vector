namespace Glacier.Vector.Index;

using System;
using System.Buffers;
using System.Collections.Generic;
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
    private readonly IVectorStorage _storage;
    private readonly InMemoryVectorStorage? _inMemoryStorage;
    private readonly bool _isZeroCopyStorage;
    private readonly int _m;
    private readonly int _m0;
    private readonly int _efConstruction;
    private readonly double _mL;
    private readonly ReaderWriterLockSlim _rwLock = new(LockRecursionPolicy.SupportsRecursion);
    private readonly List<string> _metadata = new();
    private bool _disposed;
    private int _disposeFlag;

    // Contiguous graph adjacency storage:
    // Node ID * M0 -> list of neighbor IDs (terminated by -1)
    private int[] _layer0Edges;
    // Per upper layer (layer - 1): Node ID * M -> neighbor IDs (terminated by -1)
    private readonly List<int[]> _upperLayers = new();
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
    public int M => _m;
    public int EfConstruction => _efConstruction;

    public HnswVectorIndex(
        IVectorStorage storage,
        int m = 16,
        int efConstruction = 100,
        int initialCapacity = 65536)
    {
        _storage = storage ?? throw new ArgumentNullException(nameof(storage));
        _inMemoryStorage = storage as InMemoryVectorStorage;
        ArgumentOutOfRangeException.ThrowIfLessThan(m, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(efConstruction, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(initialCapacity, 1);

        _isZeroCopyStorage = storage is InMemoryVectorStorage;
        _m = m;
        _m0 = checked(2 * m);
        _efConstruction = efConstruction;
        _mL = 1.0 / Math.Log(m > 1 ? m : 2);

        int cap = Math.Max(initialCapacity, storage.Count + 16);
        _layer0Edges = new int[checked((int)((long)cap * _m0))];
        Array.Fill(_layer0Edges, -1);
        _nodeMaxLayers = new int[cap];
        Array.Fill(_nodeMaxLayers, -1);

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
            InsertInternal(id, vector);
        }
        finally
        {
            _rwLock.ExitWriteLock();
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
            return SearchLocked(query, destination, efSearch);
        }
        finally
        {
            _rwLock.ExitReadLock();
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private int SearchLocked(ReadOnlySpan<float> query, Span<SearchResult> destination, int efSearch)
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
            SearchLayer(query, currObj, ef, 0, scratch, pFlat);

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
            int written = SearchLocked(query, results.AsSpan(), efSearch);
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

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void SearchLayer(
        ReadOnlySpan<float> query,
        int enterNode,
        int ef,
        int layer,
        HnswSearchScratch scratch,
        float* pFlat)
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

        fixed (uint* pVisited = scratch.VisitedTags)
        {
            ReadOnlySpan<float> enterVec = pFlat != null
                ? new ReadOnlySpan<float>(pFlat + (nint)enterNode * dims, dims)
                : ReadVectorInto(enterNode, scratch.VecBufA);
            float dEnter = ComputeDistance(query, enterVec);
            candidates.Enqueue(enterNode, dEnter);
            results.Enqueue(enterNode, dEnter);
            pVisited[enterNode] = tag;

            float worstDist = dEnter;

            while (candidates.Count > 0)
            {
                candidates.TryDequeue(out int c, out float dC);
                if (results.Count >= ef && dC > worstDist) break;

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

                        if (dE < worstDist || results.Count < ef)
                        {
                            candidates.Enqueue(e, dE);
                            results.Enqueue(e, dE);
                            if (results.Count > ef)
                            {
                                results.TryDequeue(out _, out _);
                            }
                            results.Peek(out _, out worstDist);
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
