using System;
using System.Buffers;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Threading;
using Glacier.Vector.Compute;
using Glacier.Vector.Storage;

namespace Glacier.Vector.Index;

/// <summary>
/// Quantization strategy used by <see cref="Int4QuantizedIndex"/>.
/// </summary>
public enum Int4QuantizationMode
{
    /// <summary>Per-vector affine 4-bit scalar quantization (8x memory compression) with SIMD FP32xUINT4 asymmetric scoring.</summary>
    ScalarAffine = 0,

    /// <summary>Orthogonal Randomized Hadamard rotation followed by 4-bit quantization and SIMD FP32xUINT4 asymmetric scoring.</summary>
    HadamardRotated = 1,

    /// <summary>Hadamard-rotated 4-bit bit-sliced quantization scored via hardware <c>PopCount</c> bitwise intersections.</summary>
    BitPlanePopcount = 2
}

/// <summary>
/// 4-bit quantized vector index providing 8x compression over FP32 with SIMD (<c>AVX-512</c> / <c>AVX2</c>)
/// and hardware <c>PopCount</c> asymmetric distance estimation, optional FP32 re-ranking,
/// metadata predicate/bitmask filtering, online soft-delete, and zero-downtime <see cref="Compact"/>.
/// </summary>
public sealed class Int4QuantizedIndex : IDisposable
{
    private sealed class IndexState
    {
        public byte[] PackedCodes = Array.Empty<byte>();
        public float[] Scales = Array.Empty<float>();
        public float[] Mins = Array.Empty<float>();
        public ulong[] BitPlanes = Array.Empty<ulong>();
        public int[] NibbleSums = Array.Empty<int>();
        public List<string> Metadata = new();
        public IVectorStorage? RerankStorage;
        public TombstoneSet Tombstones = new();
        public int Count;
        public int Capacity;
        public long Version = 1;
    }

    private readonly int _dimensions;
    private readonly int _effectiveDimensions;
    private readonly int _bytesPerVector;
    private readonly int _wordsPerVector;
    private readonly Int4QuantizationMode _mode;
    private readonly bool _useHadamard;
    private readonly bool _useBitPlanes;
    private readonly float[]? _hadamardSigns;
    private readonly bool _leaveStorageOpen;
    private readonly ReaderWriterLockSlim _rwLock = new(LockRecursionPolicy.SupportsRecursion);

    private IndexState _state;
    private bool _disposed;
    private int _disposeFlag;

    public int Dimensions => _dimensions;
    public int EffectiveDimensions => _effectiveDimensions;
    public Int4QuantizationMode Mode => _mode;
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

    public Int4QuantizedIndex(
        int dimensions,
        Int4QuantizationMode mode = Int4QuantizationMode.ScalarAffine,
        IVectorStorage? rerankStorage = null,
        bool leaveStorageOpen = true,
        ulong hadamardSeed = 0x517CC1B727220A95UL,
        int initialCapacity = 1024)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(dimensions, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(initialCapacity, 1);
        if (rerankStorage is not null && rerankStorage.Dimensions != dimensions)
            throw new ArgumentException($"Rerank storage dimensions ({rerankStorage.Dimensions}) do not match index dimensions ({dimensions}).", nameof(rerankStorage));

        _dimensions = dimensions;
        _mode = mode;
        _useHadamard = mode is Int4QuantizationMode.HadamardRotated or Int4QuantizationMode.BitPlanePopcount;
        _useBitPlanes = mode == Int4QuantizationMode.BitPlanePopcount;
        _effectiveDimensions = _useHadamard ? HadamardProjection.GetPaddedDimension(dimensions) : dimensions;
        _bytesPerVector = (_effectiveDimensions + 1) >> 1;
        _wordsPerVector = (_effectiveDimensions + 63) >> 6;
        _leaveStorageOpen = leaveStorageOpen;

        if (_useHadamard)
        {
            _hadamardSigns = new float[_effectiveDimensions];
            HadamardProjection.GenerateSigns(_hadamardSigns, hadamardSeed);
        }

        int cap = Math.Max(initialCapacity, (rerankStorage?.Count ?? 0) + 16);
        _state = AllocateState(cap, rerankStorage);

        if (rerankStorage is { Count: > 0 })
        {
            float[] scratch = ArrayPool<float>.Shared.Rent(dimensions);
            try
            {
                for (int i = 0; i < rerankStorage.Count; i++)
                {
                    Span<float> vec = scratch.AsSpan(0, dimensions);
                    rerankStorage.ReadVector(i, vec);
                    AddInternal(_state, vec, string.Empty, appendToRerankStorage: false);
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(scratch);
            }
        }
    }

    private IndexState AllocateState(int capacity, IVectorStorage? rerankStorage)
    {
        return new IndexState
        {
            Capacity = capacity,
            PackedCodes = new byte[checked((int)((long)capacity * _bytesPerVector))],
            Scales = new float[capacity],
            Mins = new float[capacity],
            BitPlanes = _useBitPlanes ? new ulong[checked((int)((long)capacity * 4 * _wordsPerVector))] : Array.Empty<ulong>(),
            NibbleSums = _useBitPlanes ? new int[capacity] : Array.Empty<int>(),
            Metadata = new List<string>(capacity),
            RerankStorage = rerankStorage,
            Tombstones = new TombstoneSet(capacity),
            Count = 0,
            Version = 1
        };
    }

    private void EnsureStateCapacity(IndexState state, int requiredCount)
    {
        if (requiredCount <= state.Capacity) return;
        int newCap = Math.Max(state.Capacity * 2, requiredCount);

        Array.Resize(ref state.PackedCodes, checked((int)((long)newCap * _bytesPerVector)));
        Array.Resize(ref state.Scales, newCap);
        Array.Resize(ref state.Mins, newCap);
        if (_useBitPlanes)
        {
            Array.Resize(ref state.BitPlanes, checked((int)((long)newCap * 4 * _wordsPerVector)));
            Array.Resize(ref state.NibbleSums, newCap);
        }
        state.Tombstones.EnsureCapacity(newCap);
        state.Capacity = newCap;
    }

    private void EnterReadLockSafe()
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        try { _rwLock.EnterReadLock(); }
        catch (ObjectDisposedException) { throw new ObjectDisposedException(nameof(Int4QuantizedIndex)); }
        if (_disposed)
        {
            _rwLock.ExitReadLock();
            throw new ObjectDisposedException(nameof(Int4QuantizedIndex));
        }
    }

    private void EnterWriteLockSafe()
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        try { _rwLock.EnterWriteLock(); }
        catch (ObjectDisposedException) { throw new ObjectDisposedException(nameof(Int4QuantizedIndex)); }
        if (_disposed)
        {
            _rwLock.ExitWriteLock();
            throw new ObjectDisposedException(nameof(Int4QuantizedIndex));
        }
    }

    /// <summary>
    /// Quantizes and adds a vector with metadata to the INT4 index.
    /// </summary>
    public int Add(ReadOnlySpan<float> vector, string metadata = "")
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        if (vector.Length != _dimensions)
            throw new ArgumentException($"Expected vector of dimension {_dimensions}, got {vector.Length}.", nameof(vector));

        EnterWriteLockSafe();
        try
        {
            return AddInternal(_state, vector, metadata, appendToRerankStorage: true);
        }
        finally
        {
            _rwLock.ExitWriteLock();
        }
    }

    private int AddInternal(IndexState state, ReadOnlySpan<float> vector, string metadata, bool appendToRerankStorage)
    {
        int id = state.Count;
        EnsureStateCapacity(state, id + 1);

        if (appendToRerankStorage && state.RerankStorage is not null)
        {
            state.RerankStorage.Append(vector);
        }

        float[]? rotBuf = _useHadamard ? ArrayPool<float>.Shared.Rent(_effectiveDimensions) : null;
        try
        {
            ReadOnlySpan<float> source = vector;
            if (_useHadamard)
            {
                Span<float> rotated = rotBuf.AsSpan(0, _effectiveDimensions);
                HadamardProjection.ApplyRandomRotation(vector, rotated, _hadamardSigns);
                source = rotated;
            }

            Span<byte> dstCode = state.PackedCodes.AsSpan(checked((int)((long)id * _bytesPerVector)), _bytesPerVector);
            DistanceKernels.PackUInt4Affine(source, dstCode, out float scale, out float minVal);
            state.Scales[id] = scale;
            state.Mins[id] = minVal;

            if (_useBitPlanes)
            {
                int bpBase = checked((int)((long)id * 4 * _wordsPerVector));
                Span<ulong> p0 = state.BitPlanes.AsSpan(bpBase, _wordsPerVector);
                Span<ulong> p1 = state.BitPlanes.AsSpan(bpBase + _wordsPerVector, _wordsPerVector);
                Span<ulong> p2 = state.BitPlanes.AsSpan(bpBase + 2 * _wordsPerVector, _wordsPerVector);
                Span<ulong> p3 = state.BitPlanes.AsSpan(bpBase + 3 * _wordsPerVector, _wordsPerVector);
                DistanceKernels.PackUInt4BitPlanes(dstCode, p0, p1, p2, p3, _effectiveDimensions);
                state.NibbleSums[id] = DistanceKernels.SumBitPlane4(p0, p1, p2, p3, _wordsPerVector);
            }

            state.Metadata.Add(metadata ?? string.Empty);
            state.Count = id + 1;
            state.Version++;
            return id;
        }
        finally
        {
            if (rotBuf is not null) ArrayPool<float>.Shared.Return(rotBuf);
        }
    }

    /// <summary>
    /// Marks <paramref name="id"/> as soft-deleted so it is excluded from all future searches until compacted.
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

    /// <summary>
    /// Returns true if <paramref name="id"/> is currently soft-deleted.
    /// </summary>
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
    /// Zero-downtime compaction: snapshots active quantized records under a brief read lock,
    /// constructs compacted arrays off-lock while readers continue serving queries, and atomically swaps state.
    /// Returns an ID mapping array where <c>map[oldId]</c> is the new dense ID or <c>-1</c> if deleted.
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

        IndexState snapState;
        int snapCount;
        ulong[] snapTombstones;
        long snapVersion;

        EnterReadLockSafe();
        try
        {
            snapState = _state;
            snapCount = snapState.Count;
            snapVersion = snapState.Version;
            snapTombstones = snapState.Tombstones.SnapshotBits(snapCount);
        }
        finally
        {
            _rwLock.ExitReadLock();
        }

        int activeSnap = 0;
        for (int i = 0; i < snapCount; i++)
        {
            if (!TombstoneSet.IsBitSet(snapTombstones, i)) activeSnap++;
        }

        var idMap = new int[snapCount];
        Array.Fill(idMap, -1);

        IVectorStorage? newRerank = snapState.RerankStorage is not null && !_leaveStorageOpen
            ? new InMemoryVectorStorage(_dimensions)
            : null;

        var newState = AllocateState(Math.Max(16, activeSnap + 16), newRerank);
        float[]? scratchVec = newRerank is not null ? ArrayPool<float>.Shared.Rent(_dimensions) : null;

        try
        {
            int newId = 0;
            for (int oldId = 0; oldId < snapCount; oldId++)
            {
                if (TombstoneSet.IsBitSet(snapTombstones, oldId)) continue;

                idMap[oldId] = newId;
                ReadOnlySpan<byte> srcCode = snapState.PackedCodes.AsSpan(checked((int)((long)oldId * _bytesPerVector)), _bytesPerVector);
                Span<byte> dstCode = newState.PackedCodes.AsSpan(checked((int)((long)newId * _bytesPerVector)), _bytesPerVector);
                srcCode.CopyTo(dstCode);

                newState.Scales[newId] = snapState.Scales[oldId];
                newState.Mins[newId] = snapState.Mins[oldId];

                if (_useBitPlanes)
                {
                    int srcBp = checked((int)((long)oldId * 4 * _wordsPerVector));
                    int dstBp = checked((int)((long)newId * 4 * _wordsPerVector));
                    snapState.BitPlanes.AsSpan(srcBp, 4 * _wordsPerVector).CopyTo(newState.BitPlanes.AsSpan(dstBp, 4 * _wordsPerVector));
                    newState.NibbleSums[newId] = snapState.NibbleSums[oldId];
                }

                if (newRerank is not null && snapState.RerankStorage is not null)
                {
                    Span<float> vec = scratchVec.AsSpan(0, _dimensions);
                    snapState.RerankStorage.ReadVector(oldId, vec);
                    newRerank.Append(vec);
                }

                newState.Metadata.Add(oldId < snapState.Metadata.Count ? snapState.Metadata[oldId] : string.Empty);
                newId++;
            }

            newState.Count = newId;

            EnterWriteLockSafe();
            try
            {
                // Apply any concurrent mutations/deletes that landed after snapshot
                IndexState live = _state;
                int liveCount = live.Count;
                if (live.Version != snapVersion)
                {
                    for (int oldId = 0; oldId < snapCount; oldId++)
                    {
                        if (idMap[oldId] >= 0 && live.Tombstones.IsDeleted(oldId))
                        {
                            newState.Tombstones.MarkDeleted(idMap[oldId], newState.Count);
                            idMap[oldId] = -1;
                        }
                    }

                    if (liveCount > snapCount)
                    {
                        Array.Resize(ref idMap, liveCount);
                        EnsureStateCapacity(newState, newState.Count + (liveCount - snapCount));
                        for (int oldId = snapCount; oldId < liveCount; oldId++)
                        {
                            if (live.Tombstones.IsDeleted(oldId))
                            {
                                idMap[oldId] = -1;
                                continue;
                            }

                            int mapped = newState.Count;
                            idMap[oldId] = mapped;

                            live.PackedCodes.AsSpan(checked((int)((long)oldId * _bytesPerVector)), _bytesPerVector)
                                .CopyTo(newState.PackedCodes.AsSpan(checked((int)((long)mapped * _bytesPerVector)), _bytesPerVector));
                            newState.Scales[mapped] = live.Scales[oldId];
                            newState.Mins[mapped] = live.Mins[oldId];

                            if (_useBitPlanes)
                            {
                                int srcBp = checked((int)((long)oldId * 4 * _wordsPerVector));
                                int dstBp = checked((int)((long)mapped * 4 * _wordsPerVector));
                                live.BitPlanes.AsSpan(srcBp, 4 * _wordsPerVector).CopyTo(newState.BitPlanes.AsSpan(dstBp, 4 * _wordsPerVector));
                                newState.NibbleSums[mapped] = live.NibbleSums[oldId];
                            }

                            if (newRerank is not null && live.RerankStorage is not null)
                            {
                                Span<float> vec = scratchVec.AsSpan(0, _dimensions);
                                live.RerankStorage.ReadVector(oldId, vec);
                                newRerank.Append(vec);
                            }

                            newState.Metadata.Add(oldId < live.Metadata.Count ? live.Metadata[oldId] : string.Empty);
                            newState.Count++;
                        }
                    }
                }

                // If caller passed an external rerankStorage with leaveStorageOpen=true, preserve it only when no deletions shifted IDs;
                // otherwise detach stale external rerankStorage to prevent ID misalignment.
                if (live.RerankStorage is not null && _leaveStorageOpen && newState.Count == liveCount && !live.Tombstones.HasAnyDeleted)
                {
                    newState.RerankStorage = live.RerankStorage;
                }

                IVectorStorage? oldOwnedStorage = !_leaveStorageOpen ? live.RerankStorage : null;
                newState.Version = live.Version + 1;
                Volatile.Write(ref _state, newState);
                oldOwnedStorage?.Dispose();
                return idMap;
            }
            finally
            {
                _rwLock.ExitWriteLock();
            }
        }
        finally
        {
            if (scratchVec is not null) ArrayPool<float>.Shared.Return(scratchVec);
        }
    }

    public SearchResult[] Search(ReadOnlySpan<float> query, int topK = 5, int oversampleFactor = 4)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        if (query.Length != _dimensions)
            throw new ArgumentException($"Expected query dimension {_dimensions}, got {query.Length}.", nameof(query));
        if (topK <= 0) return Array.Empty<SearchResult>();

        EnterReadLockSafe();
        try
        {
            int count = _state.Count;
            if (count == 0) return Array.Empty<SearchResult>();
            int bufSize = Math.Min(topK, count);
            var buffer = new SearchResult[bufSize];
            int written = SearchCoreLocked(_state, query, buffer, oversampleFactor, allowedBitmask: ReadOnlySpan<ulong>.Empty, predicate: null);
            if (written < buffer.Length) Array.Resize(ref buffer, written);
            return buffer;
        }
        finally
        {
            _rwLock.ExitReadLock();
        }
    }

    public int Search(ReadOnlySpan<float> query, Span<SearchResult> destination, int oversampleFactor = 4)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        if (query.Length != _dimensions)
            throw new ArgumentException($"Expected query dimension {_dimensions}, got {query.Length}.", nameof(query));
        if (destination.IsEmpty) return 0;

        EnterReadLockSafe();
        try
        {
            return SearchCoreLocked(_state, query, destination, oversampleFactor, allowedBitmask: ReadOnlySpan<ulong>.Empty, predicate: null);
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
        int oversampleFactor = 4)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        if (query.Length != _dimensions)
            throw new ArgumentException($"Expected query dimension {_dimensions}, got {query.Length}.", nameof(query));
        if (topK <= 0) return Array.Empty<SearchResult>();

        EnterReadLockSafe();
        try
        {
            int count = _state.Count;
            if (count == 0) return Array.Empty<SearchResult>();
            var buffer = new SearchResult[Math.Min(topK, count)];
            int written = SearchCoreLocked(_state, query, buffer, oversampleFactor, allowedBitmask, predicate: null);
            if (written < buffer.Length) Array.Resize(ref buffer, written);
            return buffer;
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
        int oversampleFactor = 4)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        ArgumentNullException.ThrowIfNull(predicate);
        if (query.Length != _dimensions)
            throw new ArgumentException($"Expected query dimension {_dimensions}, got {query.Length}.", nameof(query));
        if (topK <= 0) return Array.Empty<SearchResult>();

        EnterReadLockSafe();
        try
        {
            int count = _state.Count;
            if (count == 0) return Array.Empty<SearchResult>();
            var buffer = new SearchResult[Math.Min(topK, count)];
            int written = SearchCoreLocked(_state, query, buffer, oversampleFactor, ReadOnlySpan<ulong>.Empty, predicate);
            if (written < buffer.Length) Array.Resize(ref buffer, written);
            return buffer;
        }
        finally
        {
            _rwLock.ExitReadLock();
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private int SearchCoreLocked(
        IndexState state,
        ReadOnlySpan<float> query,
        Span<SearchResult> destination,
        int oversampleFactor,
        ReadOnlySpan<ulong> allowedBitmask,
        VectorFilterPredicate? predicate)
    {
        int total = state.Count;
        int topK = destination.Length;
        if (total == 0 || topK <= 0) return 0;

        bool hasBitmask = !allowedBitmask.IsEmpty;
        bool hasRerank = state.RerankStorage is not null && oversampleFactor > 1 && total > topK;
        int candidateCount = hasRerank ? Math.Clamp(topK * oversampleFactor, topK, total) : topK;

        float[]? rotQueryArr = _useHadamard ? ArrayPool<float>.Shared.Rent(_effectiveDimensions) : null;
        byte[]? qPackedArr = _useBitPlanes ? ArrayPool<byte>.Shared.Rent(_bytesPerVector) : null;
        ulong[]? qPlanesArr = _useBitPlanes ? ArrayPool<ulong>.Shared.Rent(4 * _wordsPerVector) : null;
        float[]? scratchRerank = hasRerank ? ArrayPool<float>.Shared.Rent(_dimensions) : null;
        var candHeapBuf = ArrayPool<(int Id, float Dist)>.Shared.Rent(candidateCount + 1);
        var exactHeapBuf = hasRerank ? ArrayPool<(int Id, float Dist)>.Shared.Rent(topK + 1) : null;

        try
        {
            ReadOnlySpan<float> effQuery = query;
            if (_useHadamard)
            {
                Span<float> rotSpan = rotQueryArr.AsSpan(0, _effectiveDimensions);
                HadamardProjection.ApplyRandomRotation(query, rotSpan, _hadamardSigns);
                effQuery = rotSpan;
            }

            float qScale = 0f, qMin = 0f;
            int qNibbleSum = 0;
            Span<ulong> qp0 = default, qp1 = default, qp2 = default, qp3 = default;

            if (_useBitPlanes)
            {
                Span<byte> qPacked = qPackedArr.AsSpan(0, _bytesPerVector);
                DistanceKernels.PackUInt4Affine(effQuery, qPacked, out qScale, out qMin);
                qp0 = qPlanesArr.AsSpan(0, _wordsPerVector);
                qp1 = qPlanesArr.AsSpan(_wordsPerVector, _wordsPerVector);
                qp2 = qPlanesArr.AsSpan(2 * _wordsPerVector, _wordsPerVector);
                qp3 = qPlanesArr.AsSpan(3 * _wordsPerVector, _wordsPerVector);
                DistanceKernels.PackUInt4BitPlanes(qPacked, qp0, qp1, qp2, qp3, _effectiveDimensions);
                qNibbleSum = DistanceKernels.SumBitPlane4(qp0, qp1, qp2, qp3, _wordsPerVector);
            }

            var candQueue = new ValueMinHeap(candHeapBuf);
            float minCandScore = float.MinValue;
            bool checkDeleted = state.Tombstones.HasAnyDeleted;
            int metaCount = state.Metadata.Count;

            for (int id = 0; id < total; id++)
            {
                if (checkDeleted && state.Tombstones.IsDeleted(id)) continue;
                if (hasBitmask && !FilteredSearchHelper.IsBitSet(allowedBitmask, id)) continue;
                if (predicate is not null)
                {
                    string m = id < metaCount ? state.Metadata[id] : string.Empty;
                    if (!predicate(id, m)) continue;
                }

                float score;
                if (_useBitPlanes)
                {
                    int bpBase = checked((int)((long)id * 4 * _wordsPerVector));
                    ReadOnlySpan<ulong> dp0 = state.BitPlanes.AsSpan(bpBase, _wordsPerVector);
                    ReadOnlySpan<ulong> dp1 = state.BitPlanes.AsSpan(bpBase + _wordsPerVector, _wordsPerVector);
                    ReadOnlySpan<ulong> dp2 = state.BitPlanes.AsSpan(bpBase + 2 * _wordsPerVector, _wordsPerVector);
                    ReadOnlySpan<ulong> dp3 = state.BitPlanes.AsSpan(bpBase + 3 * _wordsPerVector, _wordsPerVector);

                    int dotQ = DistanceKernels.DotBitPlanePopcount4(qp0, qp1, qp2, qp3, dp0, dp1, dp2, dp3, _wordsPerVector);
                    float dScale = state.Scales[id];
                    float dMin = state.Mins[id];
                    double est = (double)qScale * dScale * dotQ
                               + (double)qMin * dScale * state.NibbleSums[id]
                               + (double)dMin * qScale * qNibbleSum
                               + (double)_effectiveDimensions * qMin * dMin;
                    score = (float)est;
                }
                else
                {
                    ReadOnlySpan<byte> dbCode = state.PackedCodes.AsSpan(checked((int)((long)id * _bytesPerVector)), _bytesPerVector);
                    score = DistanceKernels.DotFloatUInt4Asymmetric(effQuery, dbCode, state.Scales[id], state.Mins[id], _effectiveDimensions);
                }

                if (candQueue.Count < candidateCount)
                {
                    candQueue.Enqueue(id, score);
                    if (candQueue.Count == candidateCount)
                        candQueue.Peek(out _, out minCandScore);
                }
                else if (score > minCandScore)
                {
                    candQueue.TryDequeue(out _, out _);
                    candQueue.Enqueue(id, score);
                    candQueue.Peek(out _, out minCandScore);
                }
            }

            if (!hasRerank || candQueue.Count == 0)
            {
                int written = Math.Min(topK, candQueue.Count);
                for (int i = written - 1; i >= 0; i--)
                {
                    candQueue.TryDequeue(out int id, out float score);
                    string meta = id < metaCount ? state.Metadata[id] : string.Empty;
                    destination[i] = new SearchResult(id, score, meta);
                }
                return written;
            }

            var exactQueue = new ValueMinHeap(exactHeapBuf!);
            float minExact = float.MinValue;
            Span<float> vecBuf = scratchRerank.AsSpan(0, _dimensions);
            IVectorStorage rerank = state.RerankStorage!;

            while (candQueue.TryDequeue(out int id, out _))
            {
                rerank.ReadVector(id, vecBuf);
                float exactScore = DistanceKernels.DotProduct(query, vecBuf);
                if (exactQueue.Count < topK)
                {
                    exactQueue.Enqueue(id, exactScore);
                    if (exactQueue.Count == topK) exactQueue.Peek(out _, out minExact);
                }
                else if (exactScore > minExact)
                {
                    exactQueue.TryDequeue(out _, out _);
                    exactQueue.Enqueue(id, exactScore);
                    exactQueue.Peek(out _, out minExact);
                }
            }

            int finalCount = exactQueue.Count;
            for (int i = finalCount - 1; i >= 0; i--)
            {
                exactQueue.TryDequeue(out int id, out float score);
                string meta = id < metaCount ? state.Metadata[id] : string.Empty;
                destination[i] = new SearchResult(id, score, meta);
            }
            return finalCount;
        }
        finally
        {
            ArrayPool<(int Id, float Dist)>.Shared.Return(candHeapBuf);
            if (exactHeapBuf is not null) ArrayPool<(int Id, float Dist)>.Shared.Return(exactHeapBuf);
            if (rotQueryArr is not null) ArrayPool<float>.Shared.Return(rotQueryArr);
            if (qPackedArr is not null) ArrayPool<byte>.Shared.Return(qPackedArr);
            if (qPlanesArr is not null) ArrayPool<ulong>.Shared.Return(qPlanesArr);
            if (scratchRerank is not null) ArrayPool<float>.Shared.Return(scratchRerank);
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
                _state.RerankStorage?.Dispose();
            }
        }
        finally
        {
            _rwLock.ExitWriteLock();
            _rwLock.Dispose();
        }
    }
}
