using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Threading;

namespace Glacier.Vector.Index;

/// <summary>
/// Thread-safe, bit-packed soft-delete tombstone set for vector indexes.
/// Provides O(1) deleted checks without altering dense vector IDs prior to <c>Compact()</c>.
/// </summary>
internal sealed class TombstoneSet
{
    private readonly Lock _resizeLock = new();
    private ulong[] _bits;
    private int _deletedCount;

    public TombstoneSet(int initialCapacity = 1024)
    {
        if (initialCapacity < 0)
            throw new ArgumentOutOfRangeException(nameof(initialCapacity), "Initial capacity must be non-negative.");
        int words = Math.Max(16, (int)(((long)initialCapacity + 63L) >> 6));
        _bits = new ulong[words];
    }

    public int DeletedCount => Volatile.Read(ref _deletedCount);
    public bool HasAnyDeleted => Volatile.Read(ref _deletedCount) > 0;

    public void EnsureCapacity(int requiredIdCount)
    {
        if (requiredIdCount < 0)
            throw new ArgumentOutOfRangeException(nameof(requiredIdCount), "Required ID count must be non-negative.");
        int requiredWords = (int)(((long)requiredIdCount + 63L) >> 6);
        if (requiredWords <= Volatile.Read(ref _bits).Length) return;

        lock (_resizeLock)
        {
            if (requiredWords <= _bits.Length) return;
            int newWords = (int)Math.Min(Math.Max((long)requiredWords, (long)_bits.Length * 2L), int.MaxValue);
            var grown = new ulong[newWords];
            Array.Copy(_bits, grown, _bits.Length);
            Volatile.Write(ref _bits, grown);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public bool IsDeleted(int id)
    {
        if (id < 0 || Volatile.Read(ref _deletedCount) == 0) return false;
        ulong[] bits = Volatile.Read(ref _bits);
        int word = id >> 6;
        if ((uint)word >= (uint)bits.Length) return false;
        return (Volatile.Read(ref bits[word]) & (1UL << (id & 63))) != 0UL;
    }

    public bool MarkDeleted(int id, int currentCount)
    {
        if ((uint)id >= (uint)currentCount)
            throw new ArgumentOutOfRangeException(nameof(id), $"Vector ID {id} is out of range [0, {currentCount}).");

        EnsureCapacity(currentCount);
        int word = id >> 6;
        ulong mask = 1UL << (id & 63);

        // Lock around the CAS target lookup so EnsureCapacity cannot swap _bits mid-update and drop a bit.
        lock (_resizeLock)
        {
            ulong[] bits = _bits;
            while (true)
            {
                ulong cur = Volatile.Read(ref bits[word]);
                if ((cur & mask) != 0UL)
                {
                    return false;
                }
                if (Interlocked.CompareExchange(ref bits[word], cur | mask, cur) == cur)
                {
                    Interlocked.Increment(ref _deletedCount);
                    return true;
                }
            }
        }
    }

    public ulong[] SnapshotBits(int count)
    {
        int words = (int)(((long)Math.Max(0, count) + 63L) >> 6);
        if (words == 0) return Array.Empty<ulong>();
        lock (_resizeLock)
        {
            var copy = new ulong[words];
            Array.Copy(_bits, copy, Math.Min(words, _bits.Length));
            return copy;
        }
    }

    public void Reset(int newCapacity)
    {
        if (newCapacity < 0)
            throw new ArgumentOutOfRangeException(nameof(newCapacity), "Capacity must be non-negative.");
        int words = Math.Max(16, (int)(((long)newCapacity + 63L) >> 6));
        lock (_resizeLock)
        {
            if (_bits.Length < words)
            {
                Volatile.Write(ref _bits, new ulong[words]);
            }
            else
            {
                Array.Clear(_bits, 0, _bits.Length);
            }
            Volatile.Write(ref _deletedCount, 0);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool IsBitSet(ulong[]? snapshot, int id)
    {
        if (snapshot is null) return false;
        int word = id >> 6;
        if ((uint)word >= (uint)snapshot.Length) return false;
        return (snapshot[word] & (1UL << (id & 63))) != 0UL;
    }
}
