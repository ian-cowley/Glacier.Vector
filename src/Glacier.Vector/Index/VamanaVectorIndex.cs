using System;
using System.Buffers;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics.X86;
using System.Threading;
using Glacier.Vector.Compute;
using Glacier.Vector.Storage;

namespace Glacier.Vector.Index;

/// <summary>
/// DiskANN-style Vamana graph index featuring <c>RobustPrune</c> (<c>alpha</c>-RNG angular diversity),
/// medoid-rooted greedy beam search with <c>0 B</c> query allocations on <see cref="Span{SearchResult}"/> overloads,
/// inline/adaptive filtered ANN search, online soft-delete, and zero-downtime <see cref="Compact"/>.
/// </summary>
public sealed unsafe class VamanaVectorIndex : IDisposable
{
    private sealed class VamanaState
    {
        public required IVectorStorage Storage;
        public InMemoryVectorStorage? InMemoryStorage;
        public bool IsZeroCopy;
        public required int[] Adjacency; // [Capacity * MaxDegree], -1 terminated
        public required List<string> Metadata;
        public required TombstoneSet Tombstones;
        public int MedoidId = -1;
        public int Count;
        public int Capacity;
        public long Version = 1;
    }

    private sealed class VamanaSearchScratch
    {
        public uint CurrentTag;
        public uint[] VisitedTags = new uint[1024];
        public ValueMinHeap Candidates = new(new (int, float)[256]);
        public ValueMaxHeap Results = new(new (int, float)[256]);
        public readonly List<(int Id, float Dist)> VisitedNodes = new(256);
        public float[] VecBufA = Array.Empty<float>();
        public float[] VecBufB = Array.Empty<float>();

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void EnsureVectorBuffers(int dimensions)
        {
            if (VecBufA.Length < dimensions) VecBufA = new float[dimensions];
            if (VecBufB.Length < dimensions) VecBufB = new float[dimensions];
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void EnsureCapacity(int nodeCount, int beamWidth)
        {
            if (VisitedTags.Length < nodeCount)
            {
                int newCap = Math.Max(nodeCount + 256, VisitedTags.Length * 2);
                Array.Resize(ref VisitedTags, newCap);
            }
            int minHeapCap = Math.Max(beamWidth + 1, 256);
            Candidates.EnsureCapacity(minHeapCap);
            Results.EnsureCapacity(minHeapCap);
        }
    }

    [ThreadStatic]
    private static VamanaSearchScratch? t_scratch;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static VamanaSearchScratch GetScratch() => t_scratch ??= new VamanaSearchScratch();

    private readonly int _dimensions;
    private readonly int _maxDegree;
    private readonly int _buildBeamWidth;
    private readonly float _alpha;
    private readonly VectorDistanceMetric _metric;
    private readonly bool _leaveStorageOpen;
    private readonly ReaderWriterLockSlim _rwLock = new(LockRecursionPolicy.SupportsRecursion);

    private VamanaState _state;
    private bool _disposed;
    private int _disposeFlag;

    public int Dimensions => _dimensions;
    public int MaxDegree => _maxDegree;
    public int BuildBeamWidth => _buildBeamWidth;
    public float Alpha => _alpha;
    public VectorDistanceMetric Metric => _metric;
    public int Count => Volatile.Read(ref _state).Count;
    public int DeletedCount => Volatile.Read(ref _state).Tombstones.DeletedCount;
    public int ActiveCount
    {
        get
        {
            var s = Volatile.Read(ref _state);
            return Math.Max(0, s.Count - s.Tombstones.DeletedCount);
        }
    }
    public int MedoidId => Volatile.Read(ref _state).MedoidId;

    public VamanaVectorIndex(
        IVectorStorage storage,
        int maxDegree = 32,
        int buildBeamWidth = 100,
        float alpha = 1.2f,
        VectorDistanceMetric metric = VectorDistanceMetric.Cosine,
        bool leaveStorageOpen = false,
        int initialCapacity = 65536)
    {
        ArgumentNullException.ThrowIfNull(storage);
        ArgumentOutOfRangeException.ThrowIfLessThan(maxDegree, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(buildBeamWidth, 1);
        if (!float.IsFinite(alpha) || alpha < 1.0f)
            throw new ArgumentOutOfRangeException(nameof(alpha), "Alpha must be finite and >= 1.0.");
        ArgumentOutOfRangeException.ThrowIfLessThan(initialCapacity, 1);

        _dimensions = storage.Dimensions;
        _maxDegree = maxDegree;
        _buildBeamWidth = Math.Max(buildBeamWidth, maxDegree);
        _alpha = alpha;
        _metric = metric;
        _leaveStorageOpen = leaveStorageOpen;

        int cap = Math.Max(initialCapacity, storage.Count + 16);
        int[] adj = new int[checked((int)((long)cap * _maxDegree))];
        Array.Fill(adj, -1);

        var meta = new List<string>(cap);
        for (int i = 0; i < storage.Count; i++) meta.Add(string.Empty);

        _state = new VamanaState
        {
            Storage = storage,
            InMemoryStorage = storage as InMemoryVectorStorage,
            IsZeroCopy = storage is InMemoryVectorStorage,
            Adjacency = adj,
            Metadata = meta,
            Tombstones = new TombstoneSet(cap),
            MedoidId = -1,
            Count = storage.Count,
            Capacity = cap,
            Version = 1
        };

        if (storage.Count > 0)
        {
            BuildTwoPass(_state, seed: 1337);
        }
    }

    private void EnterReadLockSafe()
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        try { _rwLock.EnterReadLock(); }
        catch (ObjectDisposedException) { throw new ObjectDisposedException(nameof(VamanaVectorIndex)); }
        if (_disposed)
        {
            _rwLock.ExitReadLock();
            throw new ObjectDisposedException(nameof(VamanaVectorIndex));
        }
    }

    private void EnterWriteLockSafe()
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        try { _rwLock.EnterWriteLock(); }
        catch (ObjectDisposedException) { throw new ObjectDisposedException(nameof(VamanaVectorIndex)); }
        if (_disposed)
        {
            _rwLock.ExitWriteLock();
            throw new ObjectDisposedException(nameof(VamanaVectorIndex));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private float ComputeDistance(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        return _metric == VectorDistanceMetric.Cosine
            ? DistanceKernels.CosineDistance(a, b)
            : DistanceKernels.L2DistanceSquared(a, b);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private float DistanceToScore(ReadOnlySpan<float> query, ReadOnlySpan<float> doc)
    {
        return _metric == VectorDistanceMetric.Cosine
            ? DistanceKernels.DotProduct(query, doc)
            : -DistanceKernels.L2DistanceSquared(query, doc);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private ReadOnlySpan<float> GetVectorSpan(VamanaState state, int id, float* pFlat, float[] scratchBuf)
    {
        if (pFlat != null)
        {
            return new ReadOnlySpan<float>(pFlat + (nint)id * _dimensions, _dimensions);
        }
        if (state.IsZeroCopy)
        {
            return state.Storage.GetVector(id);
        }
        state.Storage.ReadVector(id, scratchBuf);
        return scratchBuf.AsSpan(0, _dimensions);
    }

    private void EnsureStateCapacity(VamanaState state, int requiredCount)
    {
        if (requiredCount <= state.Capacity) return;
        int oldCap = state.Capacity;
        int newCap = Math.Max(oldCap * 2, requiredCount);
        int oldLen = state.Adjacency.Length;
        Array.Resize(ref state.Adjacency, checked((int)((long)newCap * _maxDegree)));
        state.Adjacency.AsSpan(oldLen).Fill(-1);
        state.Tombstones.EnsureCapacity(newCap);
        state.Capacity = newCap;
    }

    /// <summary>
    /// Updates the metadata string for an existing vector ID.
    /// </summary>
    public void SetMetadata(int id, string metadata)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        EnterWriteLockSafe();
        try
        {
            if ((uint)id >= (uint)_state.Count)
                throw new ArgumentOutOfRangeException(nameof(id));
            while (_state.Metadata.Count <= id) _state.Metadata.Add(string.Empty);
            _state.Metadata[id] = metadata ?? string.Empty;
        }
        finally
        {
            _rwLock.ExitWriteLock();
        }
    }

    /// <summary>
    /// Rebuilds the Vamana graph over all active vectors using two-pass <c>RobustPrune</c> (<c>alpha = 1.0</c>, then <see cref="Alpha"/>).
    /// </summary>
    public void Build(int seed = 1337)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        EnterWriteLockSafe();
        try
        {
            BuildTwoPass(_state, seed);
            _state.Version++;
        }
        finally
        {
            _rwLock.ExitWriteLock();
        }
    }

    /// <summary>
    /// Appends a new vector and metadata to storage and links it incrementally via beam search + <c>RobustPrune</c>.
    /// </summary>
    public int Add(ReadOnlySpan<float> vector, string metadata = "")
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        if (vector.Length != _dimensions)
            throw new ArgumentException($"Expected vector of dimension {_dimensions}, got {vector.Length}.", nameof(vector));

        EnterWriteLockSafe();
        try
        {
            VamanaState state = _state;
            int id = state.Storage.Count;
            state.Storage.Append(vector);
            while (state.Metadata.Count <= id) state.Metadata.Add(string.Empty);
            state.Metadata[id] = metadata ?? string.Empty;
            state.Count = state.Storage.Count;
            EnsureStateCapacity(state, state.Count);

            InsertIncrementalLocked(state, id, vector);
            state.Version++;
            return id;
        }
        finally
        {
            _rwLock.ExitWriteLock();
        }
    }

    private void InsertIncrementalLocked(VamanaState state, int id, ReadOnlySpan<float> vector)
    {
        state.Adjacency.AsSpan(checked((int)((long)id * _maxDegree)), _maxDegree).Fill(-1);

        if (state.MedoidId == -1 || state.Tombstones.IsDeleted(state.MedoidId))
        {
            int replacementMedoid = -1;
            for (int k = 0; k < id; k++)
            {
                if (!state.Tombstones.IsDeleted(k))
                {
                    replacementMedoid = k;
                    break;
                }
            }

            if (replacementMedoid == -1)
            {
                state.MedoidId = id;
                return;
            }

            // Preserve connectivity to existing live nodes before linking the new node.
            state.MedoidId = replacementMedoid;
        }

        var scratch = GetScratch();
        if (!state.IsZeroCopy) scratch.EnsureVectorBuffers(_dimensions);

        float[]? singleChunk = null;
        state.InMemoryStorage?.TryGetSingleChunkArray(out singleChunk, out _);

        fixed (float* pFlat = singleChunk)
        {
            SearchBeamInternal(
                state,
                vector,
                state.MedoidId,
                _buildBeamWidth,
                scratch,
                pFlat,
                collectVisited: true,
                allowedBitmask: ReadOnlySpan<ulong>.Empty,
                predicate: null);

            RobustPrune(state, id, vector, scratch.VisitedNodes, _alpha, scratch, pFlat);

            ReadOnlySpan<int> outNeighbors = state.Adjacency.AsSpan(checked((int)((long)id * _maxDegree)), _maxDegree);
            Span<int> copyNeighbors = stackalloc int[Math.Min(_maxDegree, 128)];
            int[]? rentedCopy = _maxDegree > 128 ? ArrayPool<int>.Shared.Rent(_maxDegree) : null;
            Span<int> myOut = rentedCopy is not null ? rentedCopy.AsSpan(0, _maxDegree) : copyNeighbors;
            outNeighbors.CopyTo(myOut);

            try
            {
                for (int i = 0; i < _maxDegree; i++)
                {
                    int target = myOut[i];
                    if (target == -1) break;
                    AddReverseEdgeWithPrune(state, target, id, _alpha, scratch, pFlat);
                }
            }
            finally
            {
                if (rentedCopy is not null) ArrayPool<int>.Shared.Return(rentedCopy);
            }
        }
    }

    private void BuildTwoPass(VamanaState state, int seed)
    {
        int n = state.Count;
        if (n == 0)
        {
            state.MedoidId = -1;
            return;
        }

        Array.Fill(state.Adjacency, -1, 0, checked((int)((long)n * _maxDegree)));

        var activeIds = new List<int>(n);
        for (int i = 0; i < n; i++)
        {
            if (!state.Tombstones.IsDeleted(i)) activeIds.Add(i);
        }

        if (activeIds.Count == 0)
        {
            state.MedoidId = -1;
            return;
        }

        var rng = new Random(seed);
        int activeCount = activeIds.Count;
        int initDeg = Math.Min(_maxDegree, activeCount - 1);

        // Initialize random R-out-degree graph
        for (int idx = 0; idx < activeCount; idx++)
        {
            int u = activeIds[idx];
            Span<int> row = state.Adjacency.AsSpan(checked((int)((long)u * _maxDegree)), _maxDegree);
            int filled = 0;
            int attempts = 0;
            while (filled < initDeg && attempts < initDeg * 6 + 16)
            {
                attempts++;
                int cand = activeIds[rng.Next(activeCount)];
                if (cand == u) continue;
                bool dup = false;
                for (int k = 0; k < filled; k++)
                {
                    if (row[k] == cand) { dup = true; break; }
                }
                if (!dup) row[filled++] = cand;
            }
        }

        var scratch = GetScratch();
        if (!state.IsZeroCopy) scratch.EnsureVectorBuffers(_dimensions);

        float[]? singleChunk = null;
        state.InMemoryStorage?.TryGetSingleChunkArray(out singleChunk, out _);

        fixed (float* pFlat = singleChunk)
        {
            state.MedoidId = ComputeMedoid(state, activeIds, pFlat, scratch);

            if (activeCount <= 1) return;

            int[] perm = activeIds.ToArray();
            float[] queryVec = new float[_dimensions];

            for (int pass = 0; pass < 2; pass++)
            {
                float passAlpha = pass == 0 ? 1.0f : _alpha;
                for (int i = perm.Length - 1; i > 0; i--)
                {
                    int j = rng.Next(i + 1);
                    (perm[i], perm[j]) = (perm[j], perm[i]);
                }

                for (int idx = 0; idx < perm.Length; idx++)
                {
                    int p = perm[idx];
                    ReadOnlySpan<float> pVec = GetVectorSpan(state, p, pFlat, queryVec);

                    SearchBeamInternal(
                        state,
                        pVec,
                        state.MedoidId,
                        _buildBeamWidth,
                        scratch,
                        pFlat,
                        collectVisited: true,
                        allowedBitmask: ReadOnlySpan<ulong>.Empty,
                        predicate: null);

                    // Union visited nodes with existing neighbors of p
                    Span<int> existing = state.Adjacency.AsSpan(checked((int)((long)p * _maxDegree)), _maxDegree);
                    for (int k = 0; k < _maxDegree; k++)
                    {
                        int nb = existing[k];
                        if (nb == -1) break;
                        if (nb != p && !state.Tombstones.IsDeleted(nb))
                        {
                            bool found = false;
                            for (int v = 0; v < scratch.VisitedNodes.Count; v++)
                            {
                                if (scratch.VisitedNodes[v].Id == nb) { found = true; break; }
                            }
                            if (!found)
                            {
                                float d = ComputeDistance(pVec, GetVectorSpan(state, nb, pFlat, scratch.VecBufB));
                                scratch.VisitedNodes.Add((nb, d));
                            }
                        }
                    }

                    RobustPrune(state, p, pVec, scratch.VisitedNodes, passAlpha, scratch, pFlat);

                    for (int k = 0; k < _maxDegree; k++)
                    {
                        int target = state.Adjacency[checked((int)((long)p * _maxDegree)) + k];
                        if (target == -1) break;
                        AddReverseEdgeWithPrune(state, target, p, passAlpha, scratch, pFlat);
                    }
                }
            }
        }
    }

    private int ComputeMedoid(VamanaState state, List<int> activeIds, float* pFlat, VamanaSearchScratch scratch)
    {
        float[] centroid = new float[_dimensions];
        for (int i = 0; i < activeIds.Count; i++)
        {
            ReadOnlySpan<float> v = GetVectorSpan(state, activeIds[i], pFlat, scratch.VecBufA);
            for (int d = 0; d < _dimensions; d++) centroid[d] += v[d];
        }

        float inv = 1.0f / activeIds.Count;
        for (int d = 0; d < _dimensions; d++) centroid[d] *= inv;

        int bestId = activeIds[0];
        float bestDist = float.MaxValue;
        for (int i = 0; i < activeIds.Count; i++)
        {
            int id = activeIds[i];
            float dist = ComputeDistance(centroid, GetVectorSpan(state, id, pFlat, scratch.VecBufA));
            if (dist < bestDist)
            {
                bestDist = dist;
                bestId = id;
            }
        }
        return bestId;
    }

    private void RobustPrune(
        VamanaState state,
        int p,
        ReadOnlySpan<float> pVec,
        List<(int Id, float Dist)> candidates,
        float alpha,
        VamanaSearchScratch scratch,
        float* pFlat)
    {
        candidates.Sort(static (a, b) => a.Dist.CompareTo(b.Dist));

        Span<int> outEdges = state.Adjacency.AsSpan(checked((int)((long)p * _maxDegree)), _maxDegree);
        int selectedCount = 0;

        bool[]? rentedPruned = candidates.Count > 512 ? ArrayPool<bool>.Shared.Rent(candidates.Count) : null;
        Span<bool> pruned = rentedPruned is not null ? rentedPruned.AsSpan(0, candidates.Count) : stackalloc bool[candidates.Count];
        pruned.Clear();

        try
        {
            for (int i = 0; i < candidates.Count && selectedCount < _maxDegree; i++)
            {
                if (pruned[i]) continue;
                int pStar = candidates[i].Id;
                if (pStar == p || state.Tombstones.IsDeleted(pStar)) continue;

                // Skip duplicate candidate IDs
                bool dup = false;
                for (int s = 0; s < selectedCount; s++)
                {
                    if (outEdges[s] == pStar) { dup = true; break; }
                }
                if (dup) continue;

                outEdges[selectedCount++] = pStar;
                if (selectedCount >= _maxDegree) break;

                ReadOnlySpan<float> pStarVec = GetVectorSpan(state, pStar, pFlat, scratch.VecBufA);

                for (int j = i + 1; j < candidates.Count; j++)
                {
                    if (pruned[j]) continue;
                    int pPrime = candidates[j].Id;
                    if (pPrime == p || pPrime == pStar) { pruned[j] = true; continue; }

                    ReadOnlySpan<float> pPrimeVec = GetVectorSpan(state, pPrime, pFlat, scratch.VecBufB);
                    float dStarPrime = ComputeDistance(pStarVec, pPrimeVec);
                    if (alpha * dStarPrime <= candidates[j].Dist)
                    {
                        pruned[j] = true;
                    }
                }
            }

            if (selectedCount < _maxDegree)
            {
                outEdges.Slice(selectedCount).Fill(-1);
            }
        }
        finally
        {
            if (rentedPruned is not null) ArrayPool<bool>.Shared.Return(rentedPruned);
        }
    }

    private void AddReverseEdgeWithPrune(
        VamanaState state,
        int target,
        int newNeighbor,
        float alpha,
        VamanaSearchScratch scratch,
        float* pFlat)
    {
        if (target == newNeighbor || state.Tombstones.IsDeleted(target)) return;

        int offset = checked((int)((long)target * _maxDegree));
        Span<int> edges = state.Adjacency.AsSpan(offset, _maxDegree);
        for (int i = 0; i < _maxDegree; i++)
        {
            int cur = edges[i];
            if (cur == newNeighbor) return;
            if (cur == -1)
            {
                edges[i] = newNeighbor;
                return;
            }
        }

        // Target is full -> run RobustPrune over existing neighbors + newNeighbor
        ReadOnlySpan<float> targetVec = GetVectorSpan(state, target, pFlat, scratch.VecBufA);
        var candList = new List<(int Id, float Dist)>(_maxDegree + 1);
        for (int i = 0; i < _maxDegree; i++)
        {
            int nb = edges[i];
            if (nb != -1 && !state.Tombstones.IsDeleted(nb))
            {
                float d = ComputeDistance(targetVec, GetVectorSpan(state, nb, pFlat, scratch.VecBufB));
                candList.Add((nb, d));
            }
        }
        float dNew = ComputeDistance(targetVec, GetVectorSpan(state, newNeighbor, pFlat, scratch.VecBufB));
        candList.Add((newNeighbor, dNew));

        RobustPrune(state, target, targetVec, candList, alpha, scratch, pFlat);
    }

    /// <summary>
    /// Searches the Vamana graph for top-K nearest neighbors, writing results directly into <paramref name="destination"/>
    /// with zero GC heap allocations.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public int Search(ReadOnlySpan<float> query, Span<SearchResult> destination, int beamWidth = 64)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        if (query.Length != _dimensions)
            throw new ArgumentException($"Expected query dimension {_dimensions}, got {query.Length}.", nameof(query));
        if (destination.IsEmpty) return 0;

        EnterReadLockSafe();
        try
        {
            return SearchLocked(_state, query, destination, beamWidth, ReadOnlySpan<ulong>.Empty, predicate: null);
        }
        finally
        {
            _rwLock.ExitReadLock();
        }
    }

    public SearchResult[] Search(ReadOnlySpan<float> query, int topK = 5, int beamWidth = 64)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        if (query.Length != _dimensions)
            throw new ArgumentException($"Expected query dimension {_dimensions}, got {query.Length}.", nameof(query));
        if (topK <= 0) return Array.Empty<SearchResult>();

        EnterReadLockSafe();
        try
        {
            VamanaState state = _state;
            if (state.MedoidId == -1 || state.Count == 0) return Array.Empty<SearchResult>();

            int cap = Math.Min(topK, state.Count);
            var results = new SearchResult[cap];
            int written = SearchLocked(state, query, results.AsSpan(), beamWidth, ReadOnlySpan<ulong>.Empty, predicate: null);
            if (written < cap) Array.Resize(ref results, written);
            return results;
        }
        finally
        {
            _rwLock.ExitReadLock();
        }
    }

    public SearchResult[] SearchFiltered(
        ReadOnlySpan<float> query,
        int topK,
        ReadOnlySpan<ulong> allowedBitmask,
        int beamWidth = 64)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        if (query.Length != _dimensions)
            throw new ArgumentException($"Expected query dimension {_dimensions}, got {query.Length}.", nameof(query));
        if (topK <= 0) return Array.Empty<SearchResult>();

        EnterReadLockSafe();
        try
        {
            VamanaState state = _state;
            if (state.Count == 0) return Array.Empty<SearchResult>();
            var results = new SearchResult[Math.Min(topK, state.Count)];
            int written = SearchFilteredLocked(state, query, results.AsSpan(), allowedBitmask, beamWidth);
            if (written < results.Length) Array.Resize(ref results, written);
            return results;
        }
        finally
        {
            _rwLock.ExitReadLock();
        }
    }

    public int SearchFiltered(
        ReadOnlySpan<float> query,
        Span<SearchResult> destination,
        ReadOnlySpan<ulong> allowedBitmask,
        int beamWidth = 64)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        if (query.Length != _dimensions)
            throw new ArgumentException($"Expected query dimension {_dimensions}, got {query.Length}.", nameof(query));
        if (destination.IsEmpty) return 0;

        EnterReadLockSafe();
        try
        {
            return SearchFilteredLocked(_state, query, destination, allowedBitmask, beamWidth);
        }
        finally
        {
            _rwLock.ExitReadLock();
        }
    }

    public SearchResult[] SearchFiltered(
        ReadOnlySpan<float> query,
        int topK,
        VectorFilterPredicate predicate,
        int beamWidth = 64)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        ArgumentNullException.ThrowIfNull(predicate);
        if (query.Length != _dimensions)
            throw new ArgumentException($"Expected query dimension {_dimensions}, got {query.Length}.", nameof(query));
        if (topK <= 0) return Array.Empty<SearchResult>();

        EnterReadLockSafe();
        try
        {
            VamanaState state = _state;
            if (state.Count == 0) return Array.Empty<SearchResult>();

            int active = Math.Max(0, state.Count - state.Tombstones.DeletedCount);
            if (active == 0) return Array.Empty<SearchResult>();

            var results = new SearchResult[Math.Min(topK, active)];
            int adaptedBeam = Math.Min(state.Count, Math.Max(beamWidth * 4, topK * 8));
            int written = SearchLocked(state, query, results.AsSpan(), adaptedBeam, ReadOnlySpan<ulong>.Empty, predicate);
            if (written >= results.Length) return results;

            // Fallback to exact filtered scan if post-filtered graph beam found fewer than topK matches
            int exactWritten = ExactFilteredScanLocked(state, query, results.AsSpan(), ReadOnlySpan<ulong>.Empty, predicate);
            if (exactWritten < results.Length) Array.Resize(ref results, exactWritten);
            return results;
        }
        finally
        {
            _rwLock.ExitReadLock();
        }
    }

    private int SearchFilteredLocked(
        VamanaState state,
        ReadOnlySpan<float> query,
        Span<SearchResult> destination,
        ReadOnlySpan<ulong> allowedBitmask,
        int beamWidth)
    {
        int total = state.Count;
        if (total == 0 || destination.IsEmpty || allowedBitmask.IsEmpty) return 0;

        int matchCount = FilteredSearchHelper.CountSetBits(allowedBitmask, total);
        if (matchCount == 0) return 0;

        double selectivity = matchCount / (double)total;
        if (selectivity < FilteredSearchHelper.LowSelectivityThreshold || matchCount <= destination.Length * 2)
        {
            return ExactFilteredScanLocked(state, query, destination, allowedBitmask, predicate: null);
        }

        int adaptedBeam = FilteredSearchHelper.ComputeAdaptiveEf(Math.Max(beamWidth, destination.Length), selectivity, total);
        int written = SearchLocked(state, query, destination, adaptedBeam, allowedBitmask, predicate: null);
        if (written >= destination.Length || written >= matchCount) return written;

        return ExactFilteredScanLocked(state, query, destination, allowedBitmask, predicate: null);
    }

    private int ExactFilteredScanLocked(
        VamanaState state,
        ReadOnlySpan<float> query,
        Span<SearchResult> destination,
        ReadOnlySpan<ulong> allowedBitmask,
        VectorFilterPredicate? predicate)
    {
        int total = state.Count;
        int topK = destination.Length;
        var scratch = GetScratch();
        if (!state.IsZeroCopy) scratch.EnsureVectorBuffers(_dimensions);

        float[]? singleChunk = null;
        state.InMemoryStorage?.TryGetSingleChunkArray(out singleChunk, out _);

        var heapBuf = ArrayPool<(int Id, float Dist)>.Shared.Rent(topK + 1);
        var queue = new ValueMinHeap(heapBuf);
        float minScore = float.MinValue;
        bool hasBitmask = !allowedBitmask.IsEmpty;
        bool checkDeleted = state.Tombstones.HasAnyDeleted;
        int metaCount = state.Metadata.Count;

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
                            if (checkDeleted && state.Tombstones.IsDeleted(id)) continue;

                            ReadOnlySpan<float> vec = GetVectorSpan(state, id, pFlat, scratch.VecBufA);
                            float score = DistanceToScore(query, vec);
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
                        if (checkDeleted && state.Tombstones.IsDeleted(id)) continue;
                        if (predicate is not null)
                        {
                            string m = id < metaCount ? state.Metadata[id] : string.Empty;
                            if (!predicate(id, m)) continue;
                        }

                        ReadOnlySpan<float> vec = GetVectorSpan(state, id, pFlat, scratch.VecBufA);
                        float score = DistanceToScore(query, vec);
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
                string meta = id < metaCount ? state.Metadata[id] : string.Empty;
                destination[i] = new SearchResult(id, score, meta);
            }
            return written;
        }
        finally
        {
            ArrayPool<(int Id, float Dist)>.Shared.Return(heapBuf);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private int SearchLocked(
        VamanaState state,
        ReadOnlySpan<float> query,
        Span<SearchResult> destination,
        int beamWidth,
        ReadOnlySpan<ulong> allowedBitmask,
        VectorFilterPredicate? predicate)
    {
        if (state.MedoidId == -1 || state.Count == 0) return 0;

        var scratch = GetScratch();
        if (!state.IsZeroCopy) scratch.EnsureVectorBuffers(_dimensions);

        float[]? singleChunk = null;
        state.InMemoryStorage?.TryGetSingleChunkArray(out singleChunk, out _);

        int topK = destination.Length;
        int ef = Math.Max(beamWidth, topK);

        fixed (float* pFlat = singleChunk)
        {
            SearchBeamInternal(
                state,
                query,
                state.MedoidId,
                ef,
                scratch,
                pFlat,
                collectVisited: false,
                allowedBitmask,
                predicate);

            ref var results = ref scratch.Results;
            int resultCount = Math.Min(topK, results.Count);
            while (results.Count > resultCount)
            {
                results.TryDequeue(out _, out _);
            }

            int metaCount = state.Metadata.Count;
            for (int i = resultCount - 1; i >= 0; i--)
            {
                results.TryDequeue(out int id, out _);
                ReadOnlySpan<float> vec = GetVectorSpan(state, id, pFlat, scratch.VecBufA);
                float score = DistanceToScore(query, vec);
                string meta = id < metaCount ? state.Metadata[id] : string.Empty;
                destination[i] = new SearchResult(id, score, meta);
            }
            return resultCount;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void SearchBeamInternal(
        VamanaState state,
        ReadOnlySpan<float> query,
        int startNode,
        int beamWidth,
        VamanaSearchScratch scratch,
        float* pFlat,
        bool collectVisited,
        ReadOnlySpan<ulong> allowedBitmask,
        VectorFilterPredicate? predicate)
    {
        scratch.EnsureCapacity(state.Count, beamWidth);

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
        if (collectVisited) scratch.VisitedNodes.Clear();

        bool hasBitmask = !allowedBitmask.IsEmpty;
        bool hasPred = predicate is not null;
        bool checkDeleted = state.Tombstones.HasAnyDeleted;
        int metaCount = state.Metadata.Count;
        int maxDegree = _maxDegree;
        int[] adjacency = state.Adjacency;

        fixed (uint* pVisited = scratch.VisitedTags)
        {
            ReadOnlySpan<float> startVec = GetVectorSpan(state, startNode, pFlat, scratch.VecBufA);
            float dStart = ComputeDistance(query, startVec);
            candidates.Enqueue(startNode, dStart);
            pVisited[startNode] = tag;

            bool startEligible = (!checkDeleted || !state.Tombstones.IsDeleted(startNode))
                              && (!hasBitmask || FilteredSearchHelper.IsBitSet(allowedBitmask, startNode))
                              && (!hasPred || predicate!(startNode, startNode < metaCount ? state.Metadata[startNode] : string.Empty));
            if (startEligible)
            {
                results.Enqueue(startNode, dStart);
                if (collectVisited) scratch.VisitedNodes.Add((startNode, dStart));
            }

            // Track worst beam distance separately across all traversed nodes so deleted/filtered hops still terminate properly
            float worstBeamDist = float.MaxValue;
            int traversedBeamCount = startEligible ? 1 : 0;
            if (results.Count >= beamWidth) results.Peek(out _, out worstBeamDist);

            while (candidates.Count > 0)
            {
                candidates.TryDequeue(out int c, out float dC);
                if (results.Count >= beamWidth && dC > worstBeamDist) break;
                if (traversedBeamCount > beamWidth * 4 && results.Count == 0 && (hasBitmask || hasPred)) break;

                int rowOffset = checked((int)((long)c * maxDegree));
                for (int n = 0; n < maxDegree; n++)
                {
                    int nb = adjacency[rowOffset + n];
                    if (nb == -1) break;

                    if (pVisited[nb] != tag)
                    {
                        pVisited[nb] = tag;
                        if (pFlat != null && Sse.IsSupported && n + 1 < maxDegree)
                        {
                            int next = adjacency[rowOffset + n + 1];
                            if (next >= 0 && pVisited[next] != tag)
                            {
                                Sse.Prefetch0(pFlat + (nint)next * _dimensions);
                            }
                        }

                        ReadOnlySpan<float> nbVec = GetVectorSpan(state, nb, pFlat, scratch.VecBufA);
                        float dNb = ComputeDistance(query, nbVec);

                        bool nbDeleted = checkDeleted && state.Tombstones.IsDeleted(nb);
                        bool nbMatches = !nbDeleted
                                      && (!hasBitmask || FilteredSearchHelper.IsBitSet(allowedBitmask, nb))
                                      && (!hasPred || predicate!(nb, nb < metaCount ? state.Metadata[nb] : string.Empty));

                        if (nbMatches && (dNb < worstBeamDist || results.Count < beamWidth))
                        {
                            candidates.Enqueue(nb, dNb);
                            results.Enqueue(nb, dNb);
                            if (results.Count > beamWidth)
                            {
                                results.TryDequeue(out _, out _);
                            }
                            if (results.Count >= beamWidth)
                            {
                                results.Peek(out _, out worstBeamDist);
                            }
                            if (collectVisited) scratch.VisitedNodes.Add((nb, dNb));
                            traversedBeamCount++;
                        }
                        else if (nbDeleted || hasBitmask || hasPred)
                        {
                            // Keep routing through deleted or non-matching nodes up to beam radius so graph remains connected
                            if (dNb < worstBeamDist || traversedBeamCount < beamWidth * 2)
                            {
                                candidates.Enqueue(nb, dNb);
                                traversedBeamCount++;
                            }
                        }
                    }
                }
            }
        }
    }

    /// <summary>
    /// Marks <paramref name="id"/> as soft-deleted. Deleted vectors remain traversable for graph connectivity
    /// until <see cref="Compact"/> runs, and are never returned in search results.
    /// </summary>
    public bool Delete(int id)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        EnterWriteLockSafe();
        try
        {
            bool marked = _state.Tombstones.MarkDeleted(id, _state.Count);
            if (marked) _state.Version++;
            return marked;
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
            if ((uint)id >= (uint)_state.Count) return false;
            return _state.Tombstones.IsDeleted(id);
        }
        finally
        {
            _rwLock.ExitReadLock();
        }
    }

    /// <summary>
    /// Zero-downtime compaction: snapshots active vectors under a brief read lock, builds a fresh compacted
    /// Vamana graph off-lock while concurrent queries continue uninterrupted, catches up any concurrent
    /// additions/deletions, and atomically swaps internal state.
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

        VamanaState snapState;
        int snapCount;
        ulong[] snapTombstones;
        long snapVersion;
        List<string> snapMeta;
        float[][] activeVectors;
        int[] idMap;

        EnterReadLockSafe();
        try
        {
            snapState = _state;
            snapCount = snapState.Count;
            snapVersion = snapState.Version;
            snapTombstones = snapState.Tombstones.SnapshotBits(snapCount);
            snapMeta = new List<string>(snapCount);
            idMap = new int[snapCount];
            Array.Fill(idMap, -1);

            int activeCount = 0;
            for (int i = 0; i < snapCount; i++)
            {
                if (!TombstoneSet.IsBitSet(snapTombstones, i)) activeCount++;
            }

            activeVectors = new float[activeCount][];
            int newId = 0;
            float[] scratch = ArrayPool<float>.Shared.Rent(_dimensions);
            try
            {
                for (int oldId = 0; oldId < snapCount; oldId++)
                {
                    if (TombstoneSet.IsBitSet(snapTombstones, oldId)) continue;
                    idMap[oldId] = newId;
                    var copy = new float[_dimensions];
                    snapState.Storage.ReadVector(oldId, copy);
                    activeVectors[newId] = copy;
                    snapMeta.Add(oldId < snapState.Metadata.Count ? snapState.Metadata[oldId] : string.Empty);
                    newId++;
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(scratch);
            }
        }
        finally
        {
            _rwLock.ExitReadLock();
        }

        // Shadow storage + two-pass Vamana build completely off-lock
        var newStorage = new InMemoryVectorStorage(_dimensions);
        for (int i = 0; i < activeVectors.Length; i++)
        {
            newStorage.Append(activeVectors[i]);
        }

        int newCap = Math.Max(65536, activeVectors.Length + 16);
        int[] newAdj = new int[checked((int)((long)newCap * _maxDegree))];
        Array.Fill(newAdj, -1);

        var shadowState = new VamanaState
        {
            Storage = newStorage,
            InMemoryStorage = newStorage,
            IsZeroCopy = true,
            Adjacency = newAdj,
            Metadata = snapMeta,
            Tombstones = new TombstoneSet(newCap),
            MedoidId = -1,
            Count = activeVectors.Length,
            Capacity = newCap,
            Version = snapVersion + 1
        };

        if (shadowState.Count > 0)
        {
            BuildTwoPass(shadowState, seed: 1337);
        }

        EnterWriteLockSafe();
        try
        {
            VamanaState live = _state;
            int liveCount = live.Count;

            if (live.Version != snapVersion)
            {
                for (int oldId = 0; oldId < snapCount; oldId++)
                {
                    if (idMap[oldId] >= 0 && live.Tombstones.IsDeleted(oldId))
                    {
                        shadowState.Tombstones.MarkDeleted(idMap[oldId], shadowState.Count);
                        idMap[oldId] = -1;
                    }
                }

                if (liveCount > snapCount)
                {
                    Array.Resize(ref idMap, liveCount);
                    float[] vecBuf = ArrayPool<float>.Shared.Rent(_dimensions);
                    try
                    {
                        for (int oldId = snapCount; oldId < liveCount; oldId++)
                        {
                            if (live.Tombstones.IsDeleted(oldId))
                            {
                                idMap[oldId] = -1;
                                continue;
                            }

                            Span<float> vec = vecBuf.AsSpan(0, _dimensions);
                            live.Storage.ReadVector(oldId, vec);
                            int mapped = shadowState.Storage.Count;
                            shadowState.Storage.Append(vec);
                            shadowState.Metadata.Add(oldId < live.Metadata.Count ? live.Metadata[oldId] : string.Empty);
                            shadowState.Count = shadowState.Storage.Count;
                            EnsureStateCapacity(shadowState, shadowState.Count);
                            InsertIncrementalLocked(shadowState, mapped, vec);
                            idMap[oldId] = mapped;
                        }
                    }
                    finally
                    {
                        ArrayPool<float>.Shared.Return(vecBuf);
                    }
                }
            }

            IVectorStorage? oldOwned = !_leaveStorageOpen ? live.Storage : null;
            shadowState.Version = live.Version + 1;
            Volatile.Write(ref _state, shadowState);
            oldOwned?.Dispose();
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

        try { _rwLock.EnterWriteLock(); }
        catch (ObjectDisposedException) { return; }

        try
        {
            if (_disposed) return;
            Volatile.Write(ref _disposed, true);
            if (!_leaveStorageOpen)
            {
                _state.Storage.Dispose();
            }
        }
        finally
        {
            _rwLock.ExitWriteLock();
            _rwLock.Dispose();
        }
    }
}
