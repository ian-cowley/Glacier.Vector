using System;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace Glacier.Vector.Index;

/// <summary>
/// Predicate callback evaluated against a candidate vector's ID and metadata string during filtered ANN search.
/// </summary>
public delegate bool VectorFilterPredicate(int id, string metadata);

/// <summary>
/// Distance metric used by graph and quantized vector indexes.
/// </summary>
public enum VectorDistanceMetric
{
    /// <summary>Cosine distance (<c>1.0 - DotProduct</c>) for normalized embeddings; scores returned as dot/cosine similarity.</summary>
    Cosine = 0,

    /// <summary>Squared Euclidean distance (<c>||a - b||^2</c>); scores returned as negative L2 squared (<c>-d^2</c>) so higher is closer.</summary>
    L2Squared = 1
}

/// <summary>
/// Dense 1-bit-per-vector inclusion bitmask for O(1) filtered ANN search and exact selectivity estimation.
/// </summary>
public sealed class VectorBitmaskFilter
{
    private readonly ulong[] _words;
    private readonly int _capacity;

    public int Capacity => _capacity;

    public VectorBitmaskFilter(int capacity)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(capacity);
        _capacity = capacity;
        _words = new ulong[(capacity + 63) >> 6];
    }

    public ReadOnlySpan<ulong> Words => _words;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void Set(int id)
    {
        if ((uint)id >= (uint)_capacity)
            throw new ArgumentOutOfRangeException(nameof(id));
        _words[id >> 6] |= 1UL << (id & 63);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void Clear(int id)
    {
        if ((uint)id >= (uint)_capacity)
            throw new ArgumentOutOfRangeException(nameof(id));
        _words[id >> 6] &= ~(1UL << (id & 63));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public bool Contains(int id)
    {
        if ((uint)id >= (uint)_capacity) return false;
        return (_words[id >> 6] & (1UL << (id & 63))) != 0UL;
    }

    public int CountMatches(int maxCount)
    {
        int limit = Math.Min(maxCount, _capacity);
        if (limit <= 0) return 0;

        int fullWords = limit >> 6;
        int total = 0;
        for (int w = 0; w < fullWords; w++)
        {
            total += BitOperations.PopCount(_words[w]);
        }

        int rem = limit & 63;
        if (rem > 0)
        {
            total += BitOperations.PopCount(_words[fullWords] & ((1UL << rem) - 1UL));
        }
        return total;
    }

    public double ComputeSelectivity(int totalCount)
    {
        if (totalCount <= 0) return 0.0;
        return CountMatches(totalCount) / (double)totalCount;
    }

    public static VectorBitmaskFilter FromPredicate(int count, IReadOnlyList<string> metadata, VectorFilterPredicate predicate)
    {
        ArgumentNullException.ThrowIfNull(metadata);
        ArgumentNullException.ThrowIfNull(predicate);
        var filter = new VectorBitmaskFilter(count);
        int metaCount = metadata.Count;
        for (int i = 0; i < count; i++)
        {
            string m = i < metaCount ? metadata[i] : string.Empty;
            if (predicate(i, m))
            {
                filter.Set(i);
            }
        }
        return filter;
    }
}

internal static class FilteredSearchHelper
{
    public const double LowSelectivityThreshold = 0.05;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool IsBitSet(ReadOnlySpan<ulong> bitmask, int id)
    {
        int word = id >> 6;
        if ((uint)word >= (uint)bitmask.Length) return false;
        return (bitmask[word] & (1UL << (id & 63))) != 0UL;
    }

    public static int CountSetBits(ReadOnlySpan<ulong> bitmask, int maxCount)
    {
        if (maxCount <= 0 || bitmask.IsEmpty) return 0;
        int fullWords = Math.Min(bitmask.Length, maxCount >> 6);
        int total = 0;
        for (int w = 0; w < fullWords; w++)
        {
            total += BitOperations.PopCount(bitmask[w]);
        }

        int rem = maxCount & 63;
        if (rem > 0 && fullWords < bitmask.Length)
        {
            total += BitOperations.PopCount(bitmask[fullWords] & ((1UL << rem) - 1UL));
        }
        return total;
    }

    public static int ComputeAdaptiveEf(int baseEf, double selectivity, int totalCount)
    {
        double clampedSel = Math.Clamp(selectivity, LowSelectivityThreshold, 1.0);
        int scaled = (int)Math.Ceiling(baseEf / clampedSel);
        int maxCap = Math.Min(totalCount, Math.Max(baseEf * 8, 512));
        return Math.Clamp(scaled, baseEf, Math.Max(baseEf, maxCap));
    }
}
