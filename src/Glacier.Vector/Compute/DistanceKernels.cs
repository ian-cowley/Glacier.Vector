using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Glacier.Vector.Compute;

/// <summary>
/// Hardware-accelerated kernels for vector distance calculations across AVX-512, AVX2/FMA, ARM64/Vector128, and scalar paths.
/// </summary>
public static class DistanceKernels
{
    /// <summary>
    /// Calculates the Dot Product of two equal-length vectors.
    /// For unit-normalized embeddings, Dot Product equals Cosine Similarity.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe float DotProduct(ReadOnlySpan<float> target, ReadOnlySpan<float> databaseVector)
    {
        if (target.Length != databaseVector.Length)
            throw new ArgumentException($"Vector dimension mismatch: {target.Length} vs {databaseVector.Length}.");

        int length = target.Length;
        if (length == 0) return 0f;

        float dotProduct = 0f;

        fixed (float* pTarget = target)
        fixed (float* pDb = databaseVector)
        {
            int i = 0;

            // 1. AVX-512 Fast Path Unrolled (64 floats per iteration)
            if (Avx512F.IsSupported && length >= 64)
            {
                var acc0 = Vector512<float>.Zero;
                var acc1 = Vector512<float>.Zero;
                var acc2 = Vector512<float>.Zero;
                var acc3 = Vector512<float>.Zero;

                for (; i <= length - 64; i += 64)
                {
                    acc0 = Avx512F.FusedMultiplyAdd(Vector512.Load(pTarget + i), Vector512.Load(pDb + i), acc0);
                    acc1 = Avx512F.FusedMultiplyAdd(Vector512.Load(pTarget + i + 16), Vector512.Load(pDb + i + 16), acc1);
                    acc2 = Avx512F.FusedMultiplyAdd(Vector512.Load(pTarget + i + 32), Vector512.Load(pDb + i + 32), acc2);
                    acc3 = Avx512F.FusedMultiplyAdd(Vector512.Load(pTarget + i + 48), Vector512.Load(pDb + i + 48), acc3);
                }
                var sum1 = Vector512.Add(acc0, acc1);
                var sum2 = Vector512.Add(acc2, acc3);
                dotProduct += Vector512.Sum(Vector512.Add(sum1, sum2));
            }
            // 2. AVX2 / FMA Fast Path Unrolled (32 floats per iteration)
            else if (Avx2.IsSupported && length >= 32)
            {
                var acc0 = Vector256<float>.Zero;
                var acc1 = Vector256<float>.Zero;
                var acc2 = Vector256<float>.Zero;
                var acc3 = Vector256<float>.Zero;

                if (Fma.IsSupported)
                {
                    for (; i <= length - 32; i += 32)
                    {
                        acc0 = Fma.MultiplyAdd(Vector256.Load(pTarget + i), Vector256.Load(pDb + i), acc0);
                        acc1 = Fma.MultiplyAdd(Vector256.Load(pTarget + i + 8), Vector256.Load(pDb + i + 8), acc1);
                        acc2 = Fma.MultiplyAdd(Vector256.Load(pTarget + i + 16), Vector256.Load(pDb + i + 16), acc2);
                        acc3 = Fma.MultiplyAdd(Vector256.Load(pTarget + i + 24), Vector256.Load(pDb + i + 24), acc3);
                    }
                }
                else
                {
                    for (; i <= length - 32; i += 32)
                    {
                        acc0 = Vector256.Add(acc0, Vector256.Multiply(Vector256.Load(pTarget + i), Vector256.Load(pDb + i)));
                        acc1 = Vector256.Add(acc1, Vector256.Multiply(Vector256.Load(pTarget + i + 8), Vector256.Load(pDb + i + 8)));
                        acc2 = Vector256.Add(acc2, Vector256.Multiply(Vector256.Load(pTarget + i + 16), Vector256.Load(pDb + i + 16)));
                        acc3 = Vector256.Add(acc3, Vector256.Multiply(Vector256.Load(pTarget + i + 24), Vector256.Load(pDb + i + 24)));
                    }
                }

                var sum1 = Vector256.Add(acc0, acc1);
                var sum2 = Vector256.Add(acc2, acc3);
                dotProduct += Vector256.Sum(Vector256.Add(sum1, sum2));
            }

            if (i == length) return dotProduct;

            // Remainder 16-float chunk for AVX-512
            if (Avx512F.IsSupported && i <= length - 16)
            {
                var acc = Vector512<float>.Zero;
                for (; i <= length - 16; i += 16)
                {
                    acc = Avx512F.FusedMultiplyAdd(Vector512.Load(pTarget + i), Vector512.Load(pDb + i), acc);
                }
                dotProduct += Vector512.Sum(acc);
            }
            // Remainder 8-float chunk for AVX2
            else if (Avx2.IsSupported && i <= length - 8)
            {
                var acc = Vector256<float>.Zero;
                for (; i <= length - 8; i += 8)
                {
                    acc = Fma.IsSupported
                        ? Fma.MultiplyAdd(Vector256.Load(pTarget + i), Vector256.Load(pDb + i), acc)
                        : Vector256.Add(acc, Vector256.Multiply(Vector256.Load(pTarget + i), Vector256.Load(pDb + i)));
                }
                dotProduct += Vector256.Sum(acc);
            }
            // Portable Vector128 (ARM64 Neon / SSE) Fast Path
            else if (Vector128.IsHardwareAccelerated && i <= length - 4)
            {
                var acc = Vector128<float>.Zero;
                for (; i <= length - 4; i += 4)
                {
                    acc = Vector128.FusedMultiplyAdd(Vector128.Load(pTarget + i), Vector128.Load(pDb + i), acc);
                }
                dotProduct += Vector128.Sum(acc);
            }

            // 3. Scalar Cleanup
            for (; i < length; i++)
            {
                dotProduct += pTarget[i] * pDb[i];
            }
        }

        return dotProduct;
    }

    /// <summary>
    /// Calculates the Cosine Distance between two unit-normalized vectors (<c>1.0f - DotProduct(target, databaseVector)</c>).
    /// For arbitrary unnormalized vectors, use <see cref="CosineDistanceUnnormalized"/>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float CosineDistance(ReadOnlySpan<float> target, ReadOnlySpan<float> databaseVector)
    {
        return 1.0f - DotProduct(target, databaseVector);
    }

    /// <summary>
    /// Calculates the true normalized Cosine Distance (<c>1.0f - (a·b / (||a|| * ||b||))</c>) for arbitrary vectors,
    /// returning <c>1.0f</c> safely when either vector has zero L2 norm.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe float CosineDistanceUnnormalized(ReadOnlySpan<float> target, ReadOnlySpan<float> databaseVector)
    {
        if (target.Length != databaseVector.Length)
            throw new ArgumentException($"Vector dimension mismatch: {target.Length} vs {databaseVector.Length}.");

        int length = target.Length;
        if (length == 0)
            return 1.0f;

        float dot = 0f;
        float normTargetSq = 0f;
        float normDbSq = 0f;

        fixed (float* pTarget = target)
        fixed (float* pDb = databaseVector)
        {
            int i = 0;

            if (Avx512F.IsSupported && length >= 32)
            {
                var dot0 = Vector512<float>.Zero;
                var dot1 = Vector512<float>.Zero;
                var na0 = Vector512<float>.Zero;
                var na1 = Vector512<float>.Zero;
                var nb0 = Vector512<float>.Zero;
                var nb1 = Vector512<float>.Zero;

                for (; i <= length - 32; i += 32)
                {
                    var a0 = Vector512.Load(pTarget + i);
                    var b0 = Vector512.Load(pDb + i);
                    var a1 = Vector512.Load(pTarget + i + 16);
                    var b1 = Vector512.Load(pDb + i + 16);

                    dot0 = Avx512F.FusedMultiplyAdd(a0, b0, dot0);
                    na0 = Avx512F.FusedMultiplyAdd(a0, a0, na0);
                    nb0 = Avx512F.FusedMultiplyAdd(b0, b0, nb0);

                    dot1 = Avx512F.FusedMultiplyAdd(a1, b1, dot1);
                    na1 = Avx512F.FusedMultiplyAdd(a1, a1, na1);
                    nb1 = Avx512F.FusedMultiplyAdd(b1, b1, nb1);
                }

                dot += Vector512.Sum(Vector512.Add(dot0, dot1));
                normTargetSq += Vector512.Sum(Vector512.Add(na0, na1));
                normDbSq += Vector512.Sum(Vector512.Add(nb0, nb1));
            }
            else if (Avx2.IsSupported && length >= 16)
            {
                var dot0 = Vector256<float>.Zero;
                var dot1 = Vector256<float>.Zero;
                var na0 = Vector256<float>.Zero;
                var na1 = Vector256<float>.Zero;
                var nb0 = Vector256<float>.Zero;
                var nb1 = Vector256<float>.Zero;

                if (Fma.IsSupported)
                {
                    for (; i <= length - 16; i += 16)
                    {
                        var a0 = Vector256.Load(pTarget + i);
                        var b0 = Vector256.Load(pDb + i);
                        var a1 = Vector256.Load(pTarget + i + 8);
                        var b1 = Vector256.Load(pDb + i + 8);

                        dot0 = Fma.MultiplyAdd(a0, b0, dot0);
                        na0 = Fma.MultiplyAdd(a0, a0, na0);
                        nb0 = Fma.MultiplyAdd(b0, b0, nb0);

                        dot1 = Fma.MultiplyAdd(a1, b1, dot1);
                        na1 = Fma.MultiplyAdd(a1, a1, na1);
                        nb1 = Fma.MultiplyAdd(b1, b1, nb1);
                    }
                }
                else
                {
                    for (; i <= length - 16; i += 16)
                    {
                        var a0 = Vector256.Load(pTarget + i);
                        var b0 = Vector256.Load(pDb + i);
                        var a1 = Vector256.Load(pTarget + i + 8);
                        var b1 = Vector256.Load(pDb + i + 8);

                        dot0 = Avx.Add(dot0, Avx.Multiply(a0, b0));
                        na0 = Avx.Add(na0, Avx.Multiply(a0, a0));
                        nb0 = Avx.Add(nb0, Avx.Multiply(b0, b0));

                        dot1 = Avx.Add(dot1, Avx.Multiply(a1, b1));
                        na1 = Avx.Add(na1, Avx.Multiply(a1, a1));
                        nb1 = Avx.Add(nb1, Avx.Multiply(b1, b1));
                    }
                }

                dot += Vector256.Sum(Vector256.Add(dot0, dot1));
                normTargetSq += Vector256.Sum(Vector256.Add(na0, na1));
                normDbSq += Vector256.Sum(Vector256.Add(nb0, nb1));
            }

            if (Avx512F.IsSupported && i <= length - 16)
            {
                var dotAcc = Vector512<float>.Zero;
                var naAcc = Vector512<float>.Zero;
                var nbAcc = Vector512<float>.Zero;
                for (; i <= length - 16; i += 16)
                {
                    var a = Vector512.Load(pTarget + i);
                    var b = Vector512.Load(pDb + i);
                    dotAcc = Avx512F.FusedMultiplyAdd(a, b, dotAcc);
                    naAcc = Avx512F.FusedMultiplyAdd(a, a, naAcc);
                    nbAcc = Avx512F.FusedMultiplyAdd(b, b, nbAcc);
                }
                dot += Vector512.Sum(dotAcc);
                normTargetSq += Vector512.Sum(naAcc);
                normDbSq += Vector512.Sum(nbAcc);
            }
            else if (Avx2.IsSupported && i <= length - 8)
            {
                var dotAcc = Vector256<float>.Zero;
                var naAcc = Vector256<float>.Zero;
                var nbAcc = Vector256<float>.Zero;
                for (; i <= length - 8; i += 8)
                {
                    var a = Vector256.Load(pTarget + i);
                    var b = Vector256.Load(pDb + i);
                    if (Fma.IsSupported)
                    {
                        dotAcc = Fma.MultiplyAdd(a, b, dotAcc);
                        naAcc = Fma.MultiplyAdd(a, a, naAcc);
                        nbAcc = Fma.MultiplyAdd(b, b, nbAcc);
                    }
                    else
                    {
                        dotAcc = Avx.Add(dotAcc, Avx.Multiply(a, b));
                        naAcc = Avx.Add(naAcc, Avx.Multiply(a, a));
                        nbAcc = Avx.Add(nbAcc, Avx.Multiply(b, b));
                    }
                }
                dot += Vector256.Sum(dotAcc);
                normTargetSq += Vector256.Sum(naAcc);
                normDbSq += Vector256.Sum(nbAcc);
            }

            for (; i < length; i++)
            {
                float a = pTarget[i];
                float b = pDb[i];
                dot += a * b;
                normTargetSq += a * a;
                normDbSq += b * b;
            }
        }

        if (normTargetSq <= 0f || normDbSq <= 0f)
            return 1.0f;

        float denom = MathF.Sqrt(normTargetSq * normDbSq);
        if (denom <= 0f)
            return 1.0f;

        float sim = Math.Clamp(dot / denom, -1.0f, 1.0f);
        return 1.0f - sim;
    }

    /// <summary>
    /// Calculates the L2 (Euclidean) distance squared between two equal-length vectors.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe float L2DistanceSquared(ReadOnlySpan<float> target, ReadOnlySpan<float> databaseVector)
    {
        if (target.Length != databaseVector.Length)
            throw new ArgumentException($"Vector dimension mismatch: {target.Length} vs {databaseVector.Length}.");

        int length = target.Length;
        if (length == 0) return 0f;

        float distance = 0f;

        fixed (float* pTarget = target)
        fixed (float* pDb = databaseVector)
        {
            int i = 0;

            // 1. AVX-512 Fast Path Unrolled (64 floats per iteration)
            if (Avx512F.IsSupported && length >= 64)
            {
                var acc0 = Vector512<float>.Zero;
                var acc1 = Vector512<float>.Zero;
                var acc2 = Vector512<float>.Zero;
                var acc3 = Vector512<float>.Zero;

                for (; i <= length - 64; i += 64)
                {
                    var diff0 = Vector512.Subtract(Vector512.Load(pTarget + i), Vector512.Load(pDb + i));
                    var diff1 = Vector512.Subtract(Vector512.Load(pTarget + i + 16), Vector512.Load(pDb + i + 16));
                    var diff2 = Vector512.Subtract(Vector512.Load(pTarget + i + 32), Vector512.Load(pDb + i + 32));
                    var diff3 = Vector512.Subtract(Vector512.Load(pTarget + i + 48), Vector512.Load(pDb + i + 48));

                    acc0 = Avx512F.FusedMultiplyAdd(diff0, diff0, acc0);
                    acc1 = Avx512F.FusedMultiplyAdd(diff1, diff1, acc1);
                    acc2 = Avx512F.FusedMultiplyAdd(diff2, diff2, acc2);
                    acc3 = Avx512F.FusedMultiplyAdd(diff3, diff3, acc3);
                }
                var sum1 = Vector512.Add(acc0, acc1);
                var sum2 = Vector512.Add(acc2, acc3);
                distance += Vector512.Sum(Vector512.Add(sum1, sum2));
            }
            // 2. AVX2 / FMA Fast Path Unrolled (32 floats per iteration)
            else if (Avx2.IsSupported && length >= 32)
            {
                var acc0 = Vector256<float>.Zero;
                var acc1 = Vector256<float>.Zero;
                var acc2 = Vector256<float>.Zero;
                var acc3 = Vector256<float>.Zero;

                if (Fma.IsSupported)
                {
                    for (; i <= length - 32; i += 32)
                    {
                        var diff0 = Vector256.Subtract(Vector256.Load(pTarget + i), Vector256.Load(pDb + i));
                        var diff1 = Vector256.Subtract(Vector256.Load(pTarget + i + 8), Vector256.Load(pDb + i + 8));
                        var diff2 = Vector256.Subtract(Vector256.Load(pTarget + i + 16), Vector256.Load(pDb + i + 16));
                        var diff3 = Vector256.Subtract(Vector256.Load(pTarget + i + 24), Vector256.Load(pDb + i + 24));

                        acc0 = Fma.MultiplyAdd(diff0, diff0, acc0);
                        acc1 = Fma.MultiplyAdd(diff1, diff1, acc1);
                        acc2 = Fma.MultiplyAdd(diff2, diff2, acc2);
                        acc3 = Fma.MultiplyAdd(diff3, diff3, acc3);
                    }
                }
                else
                {
                    for (; i <= length - 32; i += 32)
                    {
                        var diff0 = Vector256.Subtract(Vector256.Load(pTarget + i), Vector256.Load(pDb + i));
                        var diff1 = Vector256.Subtract(Vector256.Load(pTarget + i + 8), Vector256.Load(pDb + i + 8));
                        var diff2 = Vector256.Subtract(Vector256.Load(pTarget + i + 16), Vector256.Load(pDb + i + 16));
                        var diff3 = Vector256.Subtract(Vector256.Load(pTarget + i + 24), Vector256.Load(pDb + i + 24));

                        acc0 = Vector256.Add(acc0, Vector256.Multiply(diff0, diff0));
                        acc1 = Vector256.Add(acc1, Vector256.Multiply(diff1, diff1));
                        acc2 = Vector256.Add(acc2, Vector256.Multiply(diff2, diff2));
                        acc3 = Vector256.Add(acc3, Vector256.Multiply(diff3, diff3));
                    }
                }

                var sum1 = Vector256.Add(acc0, acc1);
                var sum2 = Vector256.Add(acc2, acc3);
                distance += Vector256.Sum(Vector256.Add(sum1, sum2));
            }

            if (i == length) return distance;

            // Remainder 16-float chunk for AVX-512
            if (Avx512F.IsSupported && i <= length - 16)
            {
                var acc = Vector512<float>.Zero;
                for (; i <= length - 16; i += 16)
                {
                    var diff = Vector512.Subtract(Vector512.Load(pTarget + i), Vector512.Load(pDb + i));
                    acc = Avx512F.FusedMultiplyAdd(diff, diff, acc);
                }
                distance += Vector512.Sum(acc);
            }
            // Remainder 8-float chunk for AVX2
            else if (Avx2.IsSupported && i <= length - 8)
            {
                var acc = Vector256<float>.Zero;
                for (; i <= length - 8; i += 8)
                {
                    var diff = Vector256.Subtract(Vector256.Load(pTarget + i), Vector256.Load(pDb + i));
                    acc = Fma.IsSupported
                        ? Fma.MultiplyAdd(diff, diff, acc)
                        : Vector256.Add(acc, Vector256.Multiply(diff, diff));
                }
                distance += Vector256.Sum(acc);
            }
            // Portable Vector128 (ARM64 Neon / SSE) Fast Path
            else if (Vector128.IsHardwareAccelerated && i <= length - 4)
            {
                var acc = Vector128<float>.Zero;
                for (; i <= length - 4; i += 4)
                {
                    var diff = Vector128.Subtract(Vector128.Load(pTarget + i), Vector128.Load(pDb + i));
                    acc = Vector128.FusedMultiplyAdd(diff, diff, acc);
                }
                distance += Vector128.Sum(acc);
            }

            for (; i < length; i++)
            {
                float diff = pTarget[i] - pDb[i];
                distance += diff * diff;
            }
        }

        return distance;
    }

    /// <summary>
    /// Calculates the Euclidean (L2) distance between two vectors.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float L2Distance(ReadOnlySpan<float> target, ReadOnlySpan<float> databaseVector)
    {
        return MathF.Sqrt(L2DistanceSquared(target, databaseVector));
    }

    /// <summary>
    /// Packs a dense FP32 vector into a 1-bit binary representation (x >= 0 ? 1 : 0),
    /// packing 64 floats into each 64-bit unsigned integer (ulong).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe void PackBinaryVector(ReadOnlySpan<float> source, Span<ulong> destination)
    {
        int words = (source.Length + 63) / 64;
        if (destination.Length < words)
            throw new ArgumentException($"destination buffer too small. Needs {words} ulongs, got {destination.Length}.", nameof(destination));

        if (words == 0) return;
        destination.Slice(0, words).Clear();

        int fullWords = source.Length >> 6;
        fixed (float* pSrc = source)
        {
            int w = 0;
            if (Avx512F.IsSupported && fullWords > 0)
            {
                var zero512 = Vector512<float>.Zero;
                for (; w < fullWords; w++)
                {
                    float* p = pSrc + (w << 6);
                    ulong m0 = Vector512.GreaterThanOrEqual(Vector512.Load(p), zero512).ExtractMostSignificantBits();
                    ulong m1 = Vector512.GreaterThanOrEqual(Vector512.Load(p + 16), zero512).ExtractMostSignificantBits();
                    ulong m2 = Vector512.GreaterThanOrEqual(Vector512.Load(p + 32), zero512).ExtractMostSignificantBits();
                    ulong m3 = Vector512.GreaterThanOrEqual(Vector512.Load(p + 48), zero512).ExtractMostSignificantBits();
                    destination[w] = m0 | (m1 << 16) | (m2 << 32) | (m3 << 48);
                }
            }
            else if (Avx.IsSupported && fullWords > 0)
            {
                var zero256 = Vector256<float>.Zero;
                for (; w < fullWords; w++)
                {
                    float* p = pSrc + (w << 6);
                    ulong m0 = (uint)Avx.MoveMask(Avx.CompareGreaterThanOrEqual(Vector256.Load(p), zero256));
                    ulong m1 = (uint)Avx.MoveMask(Avx.CompareGreaterThanOrEqual(Vector256.Load(p + 8), zero256));
                    ulong m2 = (uint)Avx.MoveMask(Avx.CompareGreaterThanOrEqual(Vector256.Load(p + 16), zero256));
                    ulong m3 = (uint)Avx.MoveMask(Avx.CompareGreaterThanOrEqual(Vector256.Load(p + 24), zero256));
                    ulong m4 = (uint)Avx.MoveMask(Avx.CompareGreaterThanOrEqual(Vector256.Load(p + 32), zero256));
                    ulong m5 = (uint)Avx.MoveMask(Avx.CompareGreaterThanOrEqual(Vector256.Load(p + 40), zero256));
                    ulong m6 = (uint)Avx.MoveMask(Avx.CompareGreaterThanOrEqual(Vector256.Load(p + 48), zero256));
                    ulong m7 = (uint)Avx.MoveMask(Avx.CompareGreaterThanOrEqual(Vector256.Load(p + 56), zero256));
                    destination[w] = m0 | (m1 << 8) | (m2 << 16) | (m3 << 24)
                                   | (m4 << 32) | (m5 << 40) | (m6 << 48) | (m7 << 56);
                }
            }
            else if (Vector128.IsHardwareAccelerated && fullWords > 0)
            {
                var zero128 = Vector128<float>.Zero;
                for (; w < fullWords; w++)
                {
                    float* p = pSrc + (w << 6);
                    ulong word = 0UL;
                    for (int s = 0; s < 16; s++)
                    {
                        ulong m = Vector128.GreaterThanOrEqual(Vector128.Load(p + (s << 2)), zero128).ExtractMostSignificantBits();
                        word |= m << (s << 2);
                    }
                    destination[w] = word;
                }
            }
            else
            {
                for (; w < fullWords; w++)
                {
                    ulong word = 0UL;
                    float* p = pSrc + (w << 6);
                    for (int b = 0; b < 64; b++)
                    {
                        if (p[b] >= 0.0f)
                        {
                            word |= 1UL << b;
                        }
                    }
                    destination[w] = word;
                }
            }

            int remainder = source.Length & 63;
            if (remainder > 0)
            {
                ulong word = 0UL;
                float* pRem = pSrc + (fullWords << 6);
                int b = 0;
                if (Vector128.IsHardwareAccelerated)
                {
                    var zero128 = Vector128<float>.Zero;
                    for (; b <= remainder - 4; b += 4)
                    {
                        ulong m = Vector128.GreaterThanOrEqual(Vector128.Load(pRem + b), zero128).ExtractMostSignificantBits();
                        word |= m << b;
                    }
                }
                for (; b < remainder; b++)
                {
                    if (pRem[b] >= 0.0f)
                    {
                        word |= 1UL << b;
                    }
                }
                destination[fullWords] = word;
            }
        }
    }

    /// <summary>
    /// Packs a dense FP32 vector into a 1-bit binary representation (x >= 0 ? 1 : 0),
    /// packing 32 floats into each 32-bit unsigned integer (uint).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe void PackBinaryVector(ReadOnlySpan<float> source, Span<uint> destination)
    {
        int words = (source.Length + 31) / 32;
        if (destination.Length < words)
            throw new ArgumentException($"destination buffer too small. Needs {words} uints, got {destination.Length}.", nameof(destination));

        if (words == 0) return;
        destination.Slice(0, words).Clear();

        int fullWords = source.Length >> 5;
        fixed (float* pSrc = source)
        {
            int w = 0;
            if (Avx512F.IsSupported && fullWords > 0)
            {
                var zero512 = Vector512<float>.Zero;
                for (; w < fullWords; w++)
                {
                    float* p = pSrc + (w << 5);
                    uint m0 = (uint)Vector512.GreaterThanOrEqual(Vector512.Load(p), zero512).ExtractMostSignificantBits();
                    uint m1 = (uint)Vector512.GreaterThanOrEqual(Vector512.Load(p + 16), zero512).ExtractMostSignificantBits();
                    destination[w] = m0 | (m1 << 16);
                }
            }
            else if (Avx.IsSupported && fullWords > 0)
            {
                var zero256 = Vector256<float>.Zero;
                for (; w < fullWords; w++)
                {
                    float* p = pSrc + (w << 5);
                    uint m0 = (uint)Avx.MoveMask(Avx.CompareGreaterThanOrEqual(Vector256.Load(p), zero256));
                    uint m1 = (uint)Avx.MoveMask(Avx.CompareGreaterThanOrEqual(Vector256.Load(p + 8), zero256));
                    uint m2 = (uint)Avx.MoveMask(Avx.CompareGreaterThanOrEqual(Vector256.Load(p + 16), zero256));
                    uint m3 = (uint)Avx.MoveMask(Avx.CompareGreaterThanOrEqual(Vector256.Load(p + 24), zero256));
                    destination[w] = m0 | (m1 << 8) | (m2 << 16) | (m3 << 24);
                }
            }
            else if (Vector128.IsHardwareAccelerated && fullWords > 0)
            {
                var zero128 = Vector128<float>.Zero;
                for (; w < fullWords; w++)
                {
                    float* p = pSrc + (w << 5);
                    uint word = 0U;
                    for (int s = 0; s < 8; s++)
                    {
                        uint m = (uint)Vector128.GreaterThanOrEqual(Vector128.Load(p + (s << 2)), zero128).ExtractMostSignificantBits();
                        word |= m << (s << 2);
                    }
                    destination[w] = word;
                }
            }
            else
            {
                for (; w < fullWords; w++)
                {
                    uint word = 0U;
                    float* p = pSrc + (w << 5);
                    for (int b = 0; b < 32; b++)
                    {
                        if (p[b] >= 0.0f)
                        {
                            word |= 1U << b;
                        }
                    }
                    destination[w] = word;
                }
            }

            int remainder = source.Length & 31;
            if (remainder > 0)
            {
                uint word = 0U;
                float* pRem = pSrc + (fullWords << 5);
                int b = 0;
                if (Vector128.IsHardwareAccelerated)
                {
                    var zero128 = Vector128<float>.Zero;
                    for (; b <= remainder - 4; b += 4)
                    {
                        uint m = (uint)Vector128.GreaterThanOrEqual(Vector128.Load(pRem + b), zero128).ExtractMostSignificantBits();
                        word |= m << b;
                    }
                }
                for (; b < remainder; b++)
                {
                    if (pRem[b] >= 0.0f)
                    {
                        word |= 1U << b;
                    }
                }
                destination[fullWords] = word;
            }
        }
    }

    /// <summary>
    /// Computes the exact Hamming distance between two packed 64-bit binary vectors
    /// using hardware-accelerated POPCNT and unrolled SIMD intrinsics.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static int HammingDistance(ReadOnlySpan<ulong> a, ReadOnlySpan<ulong> b)
    {
        int length = Math.Min(a.Length, b.Length);
        if (length == 0) return 0;

        ref ulong rA = ref MemoryMarshal.GetReference(a);
        ref ulong rB = ref MemoryMarshal.GetReference(b);

        int t0 = 0, t1 = 0, t2 = 0, t3 = 0;
        int i = 0;

        int limit = length - 4;
        for (; i <= limit; i += 4)
        {
            ulong x0 = Unsafe.Add(ref rA, i) ^ Unsafe.Add(ref rB, i);
            ulong x1 = Unsafe.Add(ref rA, i + 1) ^ Unsafe.Add(ref rB, i + 1);
            ulong x2 = Unsafe.Add(ref rA, i + 2) ^ Unsafe.Add(ref rB, i + 2);
            ulong x3 = Unsafe.Add(ref rA, i + 3) ^ Unsafe.Add(ref rB, i + 3);

            t0 += System.Numerics.BitOperations.PopCount(x0);
            t1 += System.Numerics.BitOperations.PopCount(x1);
            t2 += System.Numerics.BitOperations.PopCount(x2);
            t3 += System.Numerics.BitOperations.PopCount(x3);
        }

        int total = t0 + t1 + t2 + t3;
        for (; i < length; i++)
        {
            total += System.Numerics.BitOperations.PopCount(Unsafe.Add(ref rA, i) ^ Unsafe.Add(ref rB, i));
        }

        return total;
    }

    /// <summary>
    /// Computes the exact Hamming distance between two packed 32-bit binary vectors
    /// using AVX-512 VPOPCNTDQ / BitOperations.PopCount.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static int HammingDistance(ReadOnlySpan<uint> a, ReadOnlySpan<uint> b)
    {
        int length = Math.Min(a.Length, b.Length);
        if (length == 0) return 0;

        ref uint rA = ref MemoryMarshal.GetReference(a);
        ref uint rB = ref MemoryMarshal.GetReference(b);

        int t0 = 0, t1 = 0, t2 = 0, t3 = 0;
        int i = 0;

        int limit = length - 4;
        for (; i <= limit; i += 4)
        {
            uint x0 = Unsafe.Add(ref rA, i) ^ Unsafe.Add(ref rB, i);
            uint x1 = Unsafe.Add(ref rA, i + 1) ^ Unsafe.Add(ref rB, i + 1);
            uint x2 = Unsafe.Add(ref rA, i + 2) ^ Unsafe.Add(ref rB, i + 2);
            uint x3 = Unsafe.Add(ref rA, i + 3) ^ Unsafe.Add(ref rB, i + 3);

            t0 += System.Numerics.BitOperations.PopCount(x0);
            t1 += System.Numerics.BitOperations.PopCount(x1);
            t2 += System.Numerics.BitOperations.PopCount(x2);
            t3 += System.Numerics.BitOperations.PopCount(x3);
        }

        int total = t0 + t1 + t2 + t3;
        for (; i < length; i++)
        {
            total += System.Numerics.BitOperations.PopCount(Unsafe.Add(ref rA, i) ^ Unsafe.Add(ref rB, i));
        }

        return total;
    }

    // =========================================================================
    // QUANTIZED INT8 & 4-BIT PACKED DOT-PRODUCT KERNELS (AVX-512 / AVX2 / SWAR)
    // =========================================================================

    /// <summary>
    /// Computes the exact integer dot product of two signed 8-bit quantized vectors (<c>sum(a[i] * b[i])</c>)
    /// using AVX-512BW, AVX2 (<c>vpmaddwd</c>), or a portable SWAR fallback.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe int DotInt8(ReadOnlySpan<sbyte> a, ReadOnlySpan<sbyte> b)
    {
        if (a.Length != b.Length)
            throw new ArgumentException($"Vector dimension mismatch: {a.Length} vs {b.Length}.");

        int length = a.Length;
        if (length == 0) return 0;

        int sum = 0;
        fixed (sbyte* pA = a)
        fixed (sbyte* pB = b)
        {
            int i = 0;

            if (Avx512BW.IsSupported && length >= 32)
            {
                if (length >= 128)
                {
                    var acc0 = Vector512<int>.Zero;
                    var acc1 = Vector512<int>.Zero;
                    var acc2 = Vector512<int>.Zero;
                    var acc3 = Vector512<int>.Zero;
                    for (; i <= length - 128; i += 128)
                    {
                        var va0 = Avx512BW.ConvertToVector512Int16(Vector256.Load(pA + i));
                        var vb0 = Avx512BW.ConvertToVector512Int16(Vector256.Load(pB + i));
                        var va1 = Avx512BW.ConvertToVector512Int16(Vector256.Load(pA + i + 32));
                        var vb1 = Avx512BW.ConvertToVector512Int16(Vector256.Load(pB + i + 32));
                        var va2 = Avx512BW.ConvertToVector512Int16(Vector256.Load(pA + i + 64));
                        var vb2 = Avx512BW.ConvertToVector512Int16(Vector256.Load(pB + i + 64));
                        var va3 = Avx512BW.ConvertToVector512Int16(Vector256.Load(pA + i + 96));
                        var vb3 = Avx512BW.ConvertToVector512Int16(Vector256.Load(pB + i + 96));
                        acc0 = Avx512F.Add(acc0, Avx512BW.MultiplyAddAdjacent(va0, vb0));
                        acc1 = Avx512F.Add(acc1, Avx512BW.MultiplyAddAdjacent(va1, vb1));
                        acc2 = Avx512F.Add(acc2, Avx512BW.MultiplyAddAdjacent(va2, vb2));
                        acc3 = Avx512F.Add(acc3, Avx512BW.MultiplyAddAdjacent(va3, vb3));
                    }
                    sum += Vector512.Sum(Avx512F.Add(Avx512F.Add(acc0, acc1), Avx512F.Add(acc2, acc3)));
                }

                if (i <= length - 32)
                {
                    var acc = Vector512<int>.Zero;
                    for (; i <= length - 32; i += 32)
                    {
                        var va = Avx512BW.ConvertToVector512Int16(Vector256.Load(pA + i));
                        var vb = Avx512BW.ConvertToVector512Int16(Vector256.Load(pB + i));
                        acc = Avx512F.Add(acc, Avx512BW.MultiplyAddAdjacent(va, vb));
                    }
                    sum += Vector512.Sum(acc);
                }

                if (i == length) return sum;
            }
            else if (Avx2.IsSupported && length >= 32)
            {
                var acc0 = Vector256<int>.Zero;
                var acc1 = Vector256<int>.Zero;
                for (; i <= length - 32; i += 32)
                {
                    var va0 = Avx2.ConvertToVector256Int16(Vector128.Load(pA + i));
                    var vb0 = Avx2.ConvertToVector256Int16(Vector128.Load(pB + i));
                    var va1 = Avx2.ConvertToVector256Int16(Vector128.Load(pA + i + 16));
                    var vb1 = Avx2.ConvertToVector256Int16(Vector128.Load(pB + i + 16));
                    acc0 = Avx2.Add(acc0, Avx2.MultiplyAddAdjacent(va0, vb0));
                    acc1 = Avx2.Add(acc1, Avx2.MultiplyAddAdjacent(va1, vb1));
                }
                sum += Vector256.Sum(Avx2.Add(acc0, acc1));
            }

            if (Avx2.IsSupported && i <= length - 16)
            {
                var acc = Vector256<int>.Zero;
                for (; i <= length - 16; i += 16)
                {
                    var va = Avx2.ConvertToVector256Int16(Vector128.Load(pA + i));
                    var vb = Avx2.ConvertToVector256Int16(Vector128.Load(pB + i));
                    acc = Avx2.Add(acc, Avx2.MultiplyAddAdjacent(va, vb));
                }
                sum += Vector256.Sum(acc);
            }

            if (i < length)
            {
                sum += DotInt8SwarPtr(pA + i, pB + i, length - i);
            }
        }

        return sum;
    }

    /// <summary>
    /// Portable 32-bit SWAR fallback for signed int8 dot product (exposed internally for parity tests).
    /// </summary>
    internal static unsafe int DotInt8Swar(ReadOnlySpan<sbyte> a, ReadOnlySpan<sbyte> b)
    {
        if (a.Length != b.Length)
            throw new ArgumentException($"Vector dimension mismatch: {a.Length} vs {b.Length}.");
        if (a.IsEmpty) return 0;

        fixed (sbyte* pA = a)
        fixed (sbyte* pB = b)
        {
            return DotInt8SwarPtr(pA, pB, a.Length);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe int DotInt8SwarPtr(sbyte* pA, sbyte* pB, int length)
    {
        int sum = 0;
        int i = 0;
        int limit = length - 4;
        for (; i <= limit; i += 4)
        {
            uint wa = *(uint*)(pA + i);
            uint wb = *(uint*)(pB + i);

            int a0 = (sbyte)wa;
            int a1 = (sbyte)(wa >> 8);
            int a2 = (sbyte)(wa >> 16);
            int a3 = (sbyte)(wa >> 24);

            int b0 = (sbyte)wb;
            int b1 = (sbyte)(wb >> 8);
            int b2 = (sbyte)(wb >> 16);
            int b3 = (sbyte)(wb >> 24);

            sum += a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
        }
        for (; i < length; i++)
        {
            sum += pA[i] * pB[i];
        }
        return sum;
    }

    /// <summary>
    /// Computes the horizontal sum of a signed int8 vector using AVX-512BW, AVX2, or portable 32-bit SWAR byte summation.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe int SumInt8(ReadOnlySpan<sbyte> v)
    {
        int length = v.Length;
        if (length == 0) return 0;

        int sum = 0;
        fixed (sbyte* p = v)
        {
            int i = 0;
            if (Avx512BW.IsSupported && length >= 32)
            {
                var ones = Vector512.Create((short)1);
                var acc = Vector512<int>.Zero;
                for (; i <= length - 32; i += 32)
                {
                    var v16 = Avx512BW.ConvertToVector512Int16(Vector256.Load(p + i));
                    acc = Avx512F.Add(acc, Avx512BW.MultiplyAddAdjacent(v16, ones));
                }
                sum += Vector512.Sum(acc);
            }
            else if (Avx2.IsSupported && length >= 16)
            {
                var ones = Vector256.Create((short)1);
                var acc = Vector256<int>.Zero;
                for (; i <= length - 16; i += 16)
                {
                    var v16 = Avx2.ConvertToVector256Int16(Vector128.Load(p + i));
                    acc = Avx2.Add(acc, Avx2.MultiplyAddAdjacent(v16, ones));
                }
                sum += Vector256.Sum(acc);
            }

            // Portable 32-bit SWAR horizontal byte sum: flip MSB to map [-128,127] -> [0,255], sum 4 bytes at once
            int limit = length - 4;
            for (; i <= limit; i += 4)
            {
                uint u = (*(uint*)(p + i)) ^ 0x80808080u;
                uint pairSum = (u & 0x00FF00FFu) + ((u >> 8) & 0x00FF00FFu);
                int blockSum = (int)((pairSum * 0x00010001u) >> 16) - 512;
                sum += blockSum;
            }
            for (; i < length; i++)
            {
                sum += p[i];
            }
        }
        return sum;
    }

    /// <summary>
    /// Computes the symmetric int8 quantized dot product <c>scaleA * scaleB * sum(a[i] * b[i])</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float DotInt8Quantized(ReadOnlySpan<sbyte> a, float scaleA, ReadOnlySpan<sbyte> b, float scaleB)
    {
        return DotInt8(a, b) * (scaleA * scaleB);
    }

    /// <summary>
    /// Computes the asymmetric affine int8 quantized dot product
    /// <c>scaleA * scaleB * sum((a[i] - zeroPointA) * (b[i] - zeroPointB))</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float DotInt8Quantized(
        ReadOnlySpan<sbyte> a,
        float scaleA,
        int zeroPointA,
        ReadOnlySpan<sbyte> b,
        float scaleB,
        int zeroPointB)
    {
        if (a.Length != b.Length)
            throw new ArgumentException($"Vector dimension mismatch: {a.Length} vs {b.Length}.");
        if (a.IsEmpty) return 0f;

        long dot = DotInt8(a, b);
        if (zeroPointB != 0) dot -= (long)zeroPointB * SumInt8(a);
        if (zeroPointA != 0) dot -= (long)zeroPointA * SumInt8(b);
        if (zeroPointA != 0 && zeroPointB != 0) dot += (long)a.Length * zeroPointA * zeroPointB;

        return dot * (scaleA * scaleB);
    }

    /// <summary>
    /// Computes the asymmetric dot product between an FP32 query vector and a signed int8 quantized vector
    /// (<c>scale * sum(query[i] * quantized[i])</c>) using AVX-512F / AVX2+FMA.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe float DotFloatInt8(ReadOnlySpan<float> query, ReadOnlySpan<sbyte> quantized, float scale)
    {
        if (query.Length != quantized.Length)
            throw new ArgumentException($"Vector dimension mismatch: {query.Length} vs {quantized.Length}.");

        int length = query.Length;
        if (length == 0) return 0f;

        float dot = 0f;
        fixed (float* pQ = query)
        fixed (sbyte* pI = quantized)
        {
            int i = 0;
            if (Avx512F.IsSupported && length >= 16)
            {
                if (length >= 64)
                {
                    var acc0 = Vector512<float>.Zero;
                    var acc1 = Vector512<float>.Zero;
                    var acc2 = Vector512<float>.Zero;
                    var acc3 = Vector512<float>.Zero;
                    for (; i <= length - 64; i += 64)
                    {
                        var vf0 = Avx512F.ConvertToVector512Single(Avx512F.ConvertToVector512Int32(Vector128.Load(pI + i)));
                        var vf1 = Avx512F.ConvertToVector512Single(Avx512F.ConvertToVector512Int32(Vector128.Load(pI + i + 16)));
                        var vf2 = Avx512F.ConvertToVector512Single(Avx512F.ConvertToVector512Int32(Vector128.Load(pI + i + 32)));
                        var vf3 = Avx512F.ConvertToVector512Single(Avx512F.ConvertToVector512Int32(Vector128.Load(pI + i + 48)));
                        acc0 = Avx512F.FusedMultiplyAdd(Vector512.Load(pQ + i), vf0, acc0);
                        acc1 = Avx512F.FusedMultiplyAdd(Vector512.Load(pQ + i + 16), vf1, acc1);
                        acc2 = Avx512F.FusedMultiplyAdd(Vector512.Load(pQ + i + 32), vf2, acc2);
                        acc3 = Avx512F.FusedMultiplyAdd(Vector512.Load(pQ + i + 48), vf3, acc3);
                    }
                    dot += Vector512.Sum(Vector512.Add(Vector512.Add(acc0, acc1), Vector512.Add(acc2, acc3)));
                }

                if (i <= length - 16)
                {
                    var acc = Vector512<float>.Zero;
                    for (; i <= length - 16; i += 16)
                    {
                        var vf = Avx512F.ConvertToVector512Single(Avx512F.ConvertToVector512Int32(Vector128.Load(pI + i)));
                        acc = Avx512F.FusedMultiplyAdd(Vector512.Load(pQ + i), vf, acc);
                    }
                    dot += Vector512.Sum(acc);
                }

                if (i == length) return dot * scale;
            }
            else if (Avx2.IsSupported && length >= 16)
            {
                var acc0 = Vector256<float>.Zero;
                var acc1 = Vector256<float>.Zero;
                if (Fma.IsSupported)
                {
                    for (; i <= length - 16; i += 16)
                    {
                        var vf0 = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(pI + i));
                        var vf1 = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(pI + i + 8));
                        acc0 = Fma.MultiplyAdd(Vector256.Load(pQ + i), vf0, acc0);
                        acc1 = Fma.MultiplyAdd(Vector256.Load(pQ + i + 8), vf1, acc1);
                    }
                }
                else
                {
                    for (; i <= length - 16; i += 16)
                    {
                        var vf0 = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(pI + i));
                        var vf1 = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(pI + i + 8));
                        acc0 = Avx.Add(acc0, Avx.Multiply(Vector256.Load(pQ + i), vf0));
                        acc1 = Avx.Add(acc1, Avx.Multiply(Vector256.Load(pQ + i + 8), vf1));
                    }
                }
                dot += Vector256.Sum(Avx.Add(acc0, acc1));
            }

            for (; i < length; i++)
            {
                dot += pQ[i] * pI[i];
            }
        }

        return dot * scale;
    }

    /// <summary>
    /// Packs unsigned 4-bit values (<c>0..15</c>) into dense bytes (2 nibbles per byte:
    /// low nibble = even index, high nibble = odd index).
    /// </summary>
    public static void PackUInt4(ReadOnlySpan<byte> nibbles, Span<byte> destination)
    {
        int packedLen = (nibbles.Length + 1) >> 1;
        if (destination.Length < packedLen)
            throw new ArgumentException($"Destination length ({destination.Length}) must be at least {packedLen}.", nameof(destination));

        int fullBytes = nibbles.Length >> 1;
        for (int i = 0; i < fullBytes; i++)
        {
            destination[i] = (byte)((nibbles[i << 1] & 0x0F) | ((nibbles[(i << 1) + 1] & 0x0F) << 4));
        }

        if ((nibbles.Length & 1) != 0)
        {
            destination[fullBytes] = (byte)(nibbles[nibbles.Length - 1] & 0x0F);
        }
    }

    /// <summary>
    /// Computes the exact integer dot product of two 4-bit packed unsigned vectors (2 nibbles/byte:
    /// low nibble = even index, high nibble = odd index) across <paramref name="dimensions"/> elements
    /// using AVX-512BW, AVX2 (<c>vpmaddubsw</c> + <c>vpmaddwd</c>), or a portable 32-bit SWAR fallback.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe int DotUInt4Packed(ReadOnlySpan<byte> aPacked, ReadOnlySpan<byte> bPacked, int dimensions)
    {
        if (dimensions < 0)
            throw new ArgumentOutOfRangeException(nameof(dimensions), dimensions, "Dimensions must be non-negative.");
        if (dimensions == 0) return 0;

        int requiredBytes = (dimensions + 1) >> 1;
        if (aPacked.Length < requiredBytes || bPacked.Length < requiredBytes)
            throw new ArgumentException($"Packed spans must contain at least {requiredBytes} bytes for {dimensions} dimensions.");

        int fullBytes = dimensions >> 1;
        int sum = 0;

        fixed (byte* pA = aPacked)
        fixed (byte* pB = bPacked)
        {
            int i = 0;

            if (Avx512BW.IsSupported && fullBytes >= 64)
            {
                var mask0F = Vector512.Create((byte)0x0F);
                var ones16 = Vector512.Create((short)1);
                var acc = Vector512<int>.Zero;

                for (; i <= fullBytes - 64; i += 64)
                {
                    var va = Vector512.Load(pA + i);
                    var vb = Vector512.Load(pB + i);

                    var aLo = Vector512.BitwiseAnd(va, mask0F);
                    var bLo = Vector512.BitwiseAnd(vb, mask0F);
                    var aHi = Vector512.BitwiseAnd(Avx512BW.ShiftRightLogical(va.AsUInt16(), 4).AsByte(), mask0F);
                    var bHi = Vector512.BitwiseAnd(Avx512BW.ShiftRightLogical(vb.AsUInt16(), 4).AsByte(), mask0F);

                    var pLo = Avx512BW.MultiplyAddAdjacent(aLo, bLo.AsSByte());
                    var pHi = Avx512BW.MultiplyAddAdjacent(aHi, bHi.AsSByte());
                    var pSum16 = Avx512BW.Add(pLo, pHi);
                    acc = Avx512F.Add(acc, Avx512BW.MultiplyAddAdjacent(pSum16, ones16));
                }
                sum += Vector512.Sum(acc);
            }

            if (Avx2.IsSupported && i <= fullBytes - 32)
            {
                var mask0F = Vector256.Create((byte)0x0F);
                var ones16 = Vector256.Create((short)1);
                var acc = Vector256<int>.Zero;

                for (; i <= fullBytes - 32; i += 32)
                {
                    var va = Vector256.Load(pA + i);
                    var vb = Vector256.Load(pB + i);

                    var aLo = Avx2.And(va, mask0F);
                    var bLo = Avx2.And(vb, mask0F);
                    var aHi = Avx2.And(Avx2.ShiftRightLogical(va.AsUInt16(), 4).AsByte(), mask0F);
                    var bHi = Avx2.And(Avx2.ShiftRightLogical(vb.AsUInt16(), 4).AsByte(), mask0F);

                    var pLo = Avx2.MultiplyAddAdjacent(aLo, bLo.AsSByte());
                    var pHi = Avx2.MultiplyAddAdjacent(aHi, bHi.AsSByte());
                    var pSum16 = Avx2.Add(pLo, pHi);
                    acc = Avx2.Add(acc, Avx2.MultiplyAddAdjacent(pSum16, ones16));
                }
                sum += Vector256.Sum(acc);
            }

            if (i < fullBytes)
            {
                sum += DotUInt4FullBytesSwarPtr(pA + i, pB + i, fullBytes - i);
            }

            if ((dimensions & 1) != 0)
            {
                sum += (pA[fullBytes] & 0x0F) * (pB[fullBytes] & 0x0F);
            }
        }

        return sum;
    }

    /// <summary>
    /// Portable 32-bit SWAR fallback for 4-bit packed dot product (exposed internally for parity tests).
    /// </summary>
    internal static unsafe int DotUInt4PackedSwar(ReadOnlySpan<byte> aPacked, ReadOnlySpan<byte> bPacked, int dimensions)
    {
        if (dimensions < 0)
            throw new ArgumentOutOfRangeException(nameof(dimensions), dimensions, "Dimensions must be non-negative.");
        if (dimensions == 0) return 0;

        int requiredBytes = (dimensions + 1) >> 1;
        if (aPacked.Length < requiredBytes || bPacked.Length < requiredBytes)
            throw new ArgumentException($"Packed spans must contain at least {requiredBytes} bytes for {dimensions} dimensions.");

        int fullBytes = dimensions >> 1;
        fixed (byte* pA = aPacked)
        fixed (byte* pB = bPacked)
        {
            int sum = DotUInt4FullBytesSwarPtr(pA, pB, fullBytes);
            if ((dimensions & 1) != 0)
            {
                sum += (pA[fullBytes] & 0x0F) * (pB[fullBytes] & 0x0F);
            }
            return sum;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe int DotUInt4FullBytesSwarPtr(byte* pA, byte* pB, int fullBytes)
    {
        int sum = 0;
        int i = 0;
        int limit = fullBytes - 4;
        for (; i <= limit; i += 4)
        {
            uint wa = *(uint*)(pA + i);
            uint wb = *(uint*)(pB + i);

            uint aLo = wa & 0x0F0F0F0Fu;
            uint bLo = wb & 0x0F0F0F0Fu;
            uint aHi = (wa >> 4) & 0x0F0F0F0Fu;
            uint bHi = (wb >> 4) & 0x0F0F0F0Fu;

            sum += (int)(
                (aLo & 0xFFu) * (bLo & 0xFFu) +
                ((aLo >> 8) & 0xFFu) * ((bLo >> 8) & 0xFFu) +
                ((aLo >> 16) & 0xFFu) * ((bLo >> 16) & 0xFFu) +
                (aLo >> 24) * (bLo >> 24) +
                (aHi & 0xFFu) * (bHi & 0xFFu) +
                ((aHi >> 8) & 0xFFu) * ((bHi >> 8) & 0xFFu) +
                ((aHi >> 16) & 0xFFu) * ((bHi >> 16) & 0xFFu) +
                (aHi >> 24) * (bHi >> 24));
        }
        for (; i < fullBytes; i++)
        {
            byte ba = pA[i];
            byte bb = pB[i];
            sum += (ba & 0x0F) * (bb & 0x0F) + (ba >> 4) * (bb >> 4);
        }
        return sum;
    }

    /// <summary>
    /// Computes the horizontal sum of all 4-bit unsigned nibbles in a packed byte span
    /// using AVX2 or portable 32-bit SWAR (<c>(((w &amp; 0x0F0F0F0Fu) + ((w &gt;&gt; 4) &amp; 0x0F0F0F0Fu)) * 0x01010101u) &gt;&gt; 24</c>).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe int SumUInt4Packed(ReadOnlySpan<byte> packed, int dimensions)
    {
        if (dimensions < 0)
            throw new ArgumentOutOfRangeException(nameof(dimensions), dimensions, "Dimensions must be non-negative.");
        if (dimensions == 0) return 0;

        int requiredBytes = (dimensions + 1) >> 1;
        if (packed.Length < requiredBytes)
            throw new ArgumentException($"Packed span must contain at least {requiredBytes} bytes for {dimensions} dimensions.", nameof(packed));

        int fullBytes = dimensions >> 1;
        int sum = 0;

        fixed (byte* p = packed)
        {
            int i = 0;
            if (Avx512BW.IsSupported && fullBytes >= 64)
            {
                var mask0F = Vector512.Create((byte)0x0F);
                var zero = Vector512<byte>.Zero;
                var acc = Vector512<ulong>.Zero;

                for (; i <= fullBytes - 64; i += 64)
                {
                    var v = Vector512.Load(p + i);
                    var lo = Vector512.BitwiseAnd(v, mask0F);
                    var hi = Vector512.BitwiseAnd(Avx512BW.ShiftRightLogical(v.AsUInt16(), 4).AsByte(), mask0F);
                    var byteSums = Avx512BW.Add(lo, hi);
                    acc = Avx512F.Add(acc, Avx512BW.SumAbsoluteDifferences(byteSums, zero).AsUInt64());
                }
                sum += (int)Vector512.Sum(acc);
            }

            if (Avx2.IsSupported && i <= fullBytes - 32)
            {
                var mask0F = Vector256.Create((byte)0x0F);
                var zero = Vector256<byte>.Zero;
                var acc = Vector256<ulong>.Zero;

                for (; i <= fullBytes - 32; i += 32)
                {
                    var v = Vector256.Load(p + i);
                    var lo = Avx2.And(v, mask0F);
                    var hi = Avx2.And(Avx2.ShiftRightLogical(v.AsUInt16(), 4).AsByte(), mask0F);
                    var byteSums = Avx2.Add(lo, hi); // max 30 per byte, zero overflow
                    acc = Avx2.Add(acc, Avx2.SumAbsoluteDifferences(byteSums, zero).AsUInt64());
                }
                sum += (int)Vector256.Sum(acc);
            }

            // Portable 32-bit SWAR horizontal nibble sum (8 nibbles = 4 bytes per iter, max byte sum = 120)
            int limit = fullBytes - 4;
            for (; i <= limit; i += 4)
            {
                uint w = *(uint*)(p + i);
                uint nibblePairs = (w & 0x0F0F0F0Fu) + ((w >> 4) & 0x0F0F0F0Fu);
                sum += (int)((nibblePairs * 0x01010101u) >> 24);
            }
            for (; i < fullBytes; i++)
            {
                byte b = p[i];
                sum += (b & 0x0F) + (b >> 4);
            }
            if ((dimensions & 1) != 0)
            {
                sum += p[fullBytes] & 0x0F;
            }
        }

        return sum;
    }

    /// <summary>
    /// Computes the affine quantized dot product between two 4-bit packed vectors
    /// <c>sum((minA + scaleA * qA[i]) * (minB + scaleB * qB[i]))</c> using SIMD/SWAR nibble dot and sum kernels.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float DotUInt4PackedQuantized(
        ReadOnlySpan<byte> aPacked,
        float scaleA,
        float minA,
        ReadOnlySpan<byte> bPacked,
        float scaleB,
        float minB,
        int dimensions)
    {
        if (dimensions == 0) return 0f;

        int dotQ = DotUInt4Packed(aPacked, bPacked, dimensions);
        double result = (double)scaleA * scaleB * dotQ;

        if (minA != 0f)
        {
            int sumB = SumUInt4Packed(bPacked, dimensions);
            result += (double)minA * scaleB * sumB;
        }
        if (minB != 0f)
        {
            int sumA = SumUInt4Packed(aPacked, dimensions);
            result += (double)minB * scaleA * sumA;
        }
        if (minA != 0f && minB != 0f)
        {
            result += (double)dimensions * minA * minB;
        }

        return (float)result;
    }

    /// <summary>
    /// Quantizes an FP32 vector into affine 4-bit unsigned nibbles (<c>0..15</c>, 2 nibbles/byte)
    /// returning the per-vector <paramref name="scale"/> and <paramref name="minValue"/> such that
    /// <c>x_hat[i] = minValue + scale * q[i]</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void PackUInt4Affine(
        ReadOnlySpan<float> source,
        Span<byte> destination,
        out float scale,
        out float minValue)
    {
        int dims = source.Length;
        int packedLen = (dims + 1) >> 1;
        if (destination.Length < packedLen)
            throw new ArgumentException($"Destination length ({destination.Length}) must be at least {packedLen}.", nameof(destination));

        if (dims == 0)
        {
            scale = 0f;
            minValue = 0f;
            return;
        }

        float min = float.PositiveInfinity;
        float max = float.NegativeInfinity;
        for (int i = 0; i < dims; i++)
        {
            float v = source[i];
            if (v < min) min = v;
            if (v > max) max = v;
        }

        minValue = min;
        float range = max - min;
        if (range <= 1e-12f || !float.IsFinite(range))
        {
            scale = 0f;
            destination.Slice(0, packedLen).Clear();
            return;
        }

        scale = range / 15.0f;
        float invScale = 15.0f / range;
        int fullBytes = dims >> 1;

        for (int b = 0; b < fullBytes; b++)
        {
            int idx = b << 1;
            int q0 = Math.Clamp((int)MathF.Round((source[idx] - min) * invScale), 0, 15);
            int q1 = Math.Clamp((int)MathF.Round((source[idx + 1] - min) * invScale), 0, 15);
            destination[b] = (byte)(q0 | (q1 << 4));
        }

        if ((dims & 1) != 0)
        {
            int qLast = Math.Clamp((int)MathF.Round((source[dims - 1] - min) * invScale), 0, 15);
            destination[fullBytes] = (byte)qLast;
        }
    }

    /// <summary>
    /// Computes the asymmetric dot product between an FP32 query vector and a 4-bit affine-quantized
    /// packed vector (<c>sum(query[i] * (minValue + scale * q[i]))</c>) using AVX-512F / AVX2 SIMD or scalar tail.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe float DotFloatUInt4Asymmetric(
        ReadOnlySpan<float> query,
        ReadOnlySpan<byte> packedNibbles,
        float scale,
        float minValue,
        int dimensions)
    {
        if (dimensions < 0)
            throw new ArgumentOutOfRangeException(nameof(dimensions), dimensions, "Dimensions must be non-negative.");
        if (dimensions == 0) return 0f;
        if (query.Length < dimensions)
            throw new ArgumentException($"Query length ({query.Length}) must be at least {dimensions}.", nameof(query));

        int requiredBytes = (dimensions + 1) >> 1;
        if (packedNibbles.Length < requiredBytes)
            throw new ArgumentException($"Packed nibbles length ({packedNibbles.Length}) must be at least {requiredBytes}.", nameof(packedNibbles));

        int fullBytes = dimensions >> 1;
        float dotQ = 0f;
        float sumQ = 0f;

        fixed (float* pQ = query)
        fixed (byte* pP = packedNibbles)
        {
            int byteIdx = 0;
            int dimIdx = 0;

            if (Avx512F.IsSupported && fullBytes >= 16)
            {
                var mask0F = Vector128.Create((byte)0x0F);
                var accDot0 = Vector512<float>.Zero;
                var accDot1 = Vector512<float>.Zero;
                var accQ0 = Vector512<float>.Zero;
                var accQ1 = Vector512<float>.Zero;

                for (; byteIdx <= fullBytes - 16; byteIdx += 16, dimIdx += 32)
                {
                    var vBytes = Vector128.Load(pP + byteIdx);
                    var lo = Sse2.And(vBytes, mask0F);
                    var hi = Sse2.And(Sse2.ShiftRightLogical(vBytes.AsUInt16(), 4).AsByte(), mask0F);

                    var inter0 = Sse2.UnpackLow(lo, hi);
                    var inter1 = Sse2.UnpackHigh(lo, hi);

                    var vf0 = Avx512F.ConvertToVector512Single(Avx512F.ConvertToVector512Int32(inter0));
                    var vf1 = Avx512F.ConvertToVector512Single(Avx512F.ConvertToVector512Int32(inter1));

                    var qv0 = Vector512.Load(pQ + dimIdx);
                    var qv1 = Vector512.Load(pQ + dimIdx + 16);

                    accDot0 = Avx512F.FusedMultiplyAdd(qv0, vf0, accDot0);
                    accDot1 = Avx512F.FusedMultiplyAdd(qv1, vf1, accDot1);
                    accQ0 = Avx512F.Add(accQ0, qv0);
                    accQ1 = Avx512F.Add(accQ1, qv1);
                }

                dotQ += Vector512.Sum(Avx512F.Add(accDot0, accDot1));
                sumQ += Vector512.Sum(Avx512F.Add(accQ0, accQ1));
            }
            else if (Avx2.IsSupported && fullBytes >= 8)
            {
                var mask0F = Vector128.Create((byte)0x0F);
                var accDot0 = Vector256<float>.Zero;
                var accDot1 = Vector256<float>.Zero;
                var accQ0 = Vector256<float>.Zero;
                var accQ1 = Vector256<float>.Zero;

                for (; byteIdx <= fullBytes - 8; byteIdx += 8, dimIdx += 16)
                {
                    var vBytes = Vector128.CreateScalarUnsafe(*(ulong*)(pP + byteIdx)).AsByte();
                    var lo = Sse2.And(vBytes, mask0F);
                    var hi = Sse2.And(Sse2.ShiftRightLogical(vBytes.AsUInt16(), 4).AsByte(), mask0F);
                    var interleaved = Sse2.UnpackLow(lo, hi);

                    var vf0 = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(interleaved));
                    var vf1 = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(Sse2.ShiftRightLogical128BitLane(interleaved, 8)));

                    var qv0 = Vector256.Load(pQ + dimIdx);
                    var qv1 = Vector256.Load(pQ + dimIdx + 8);

                    if (Fma.IsSupported)
                    {
                        accDot0 = Fma.MultiplyAdd(qv0, vf0, accDot0);
                        accDot1 = Fma.MultiplyAdd(qv1, vf1, accDot1);
                    }
                    else
                    {
                        accDot0 = Avx.Add(accDot0, Avx.Multiply(qv0, vf0));
                        accDot1 = Avx.Add(accDot1, Avx.Multiply(qv1, vf1));
                    }

                    accQ0 = Avx.Add(accQ0, qv0);
                    accQ1 = Avx.Add(accQ1, qv1);
                }

                dotQ += Vector256.Sum(Avx.Add(accDot0, accDot1));
                sumQ += Vector256.Sum(Avx.Add(accQ0, accQ1));
            }

            for (; byteIdx < fullBytes; byteIdx++, dimIdx += 2)
            {
                byte b = pP[byteIdx];
                float q0 = pQ[dimIdx];
                float q1 = pQ[dimIdx + 1];
                sumQ += q0 + q1;
                dotQ += q0 * (b & 0x0F) + q1 * (b >> 4);
            }

            if ((dimensions & 1) != 0)
            {
                float qLast = pQ[dimensions - 1];
                sumQ += qLast;
                dotQ += qLast * (pP[fullBytes] & 0x0F);
            }
        }

        return minValue * sumQ + scale * dotQ;
    }

    /// <summary>
    /// Decomposes a packed 4-bit unsigned nibble vector (<paramref name="packedNibbles"/>) into four bit-sliced
    /// <see cref="ulong"/> planes (<c>plane0..plane3</c>) for hardware <c>PopCount</c> asymmetric distance scoring.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void PackUInt4BitPlanes(
        ReadOnlySpan<byte> packedNibbles,
        Span<ulong> plane0,
        Span<ulong> plane1,
        Span<ulong> plane2,
        Span<ulong> plane3,
        int dimensions)
    {
        if (dimensions < 0)
            throw new ArgumentOutOfRangeException(nameof(dimensions), dimensions, "Dimensions must be non-negative.");
        if (dimensions == 0) return;

        int words = (dimensions + 63) >> 6;
        if (plane0.Length < words || plane1.Length < words || plane2.Length < words || plane3.Length < words)
            throw new ArgumentException($"Bit-plane spans must contain at least {words} ulong words.");

        plane0.Slice(0, words).Clear();
        plane1.Slice(0, words).Clear();
        plane2.Slice(0, words).Clear();
        plane3.Slice(0, words).Clear();

        int fullBytes = dimensions >> 1;
        for (int b = 0; b < fullBytes; b++)
        {
            byte packed = packedNibbles[b];
            int idx0 = b << 1;
            int idx1 = idx0 + 1;
            int w0 = idx0 >> 6;
            int bit0 = idx0 & 63;
            int w1 = idx1 >> 6;
            int bit1 = idx1 & 63;

            int q0 = packed & 0x0F;
            int q1 = packed >> 4;

            if ((q0 & 1) != 0) plane0[w0] |= 1UL << bit0;
            if ((q0 & 2) != 0) plane1[w0] |= 1UL << bit0;
            if ((q0 & 4) != 0) plane2[w0] |= 1UL << bit0;
            if ((q0 & 8) != 0) plane3[w0] |= 1UL << bit0;

            if ((q1 & 1) != 0) plane0[w1] |= 1UL << bit1;
            if ((q1 & 2) != 0) plane1[w1] |= 1UL << bit1;
            if ((q1 & 4) != 0) plane2[w1] |= 1UL << bit1;
            if ((q1 & 8) != 0) plane3[w1] |= 1UL << bit1;
        }

        if ((dimensions & 1) != 0)
        {
            int idx = dimensions - 1;
            int w = idx >> 6;
            int bit = idx & 63;
            int q = packedNibbles[fullBytes] & 0x0F;
            if ((q & 1) != 0) plane0[w] |= 1UL << bit;
            if ((q & 2) != 0) plane1[w] |= 1UL << bit;
            if ((q & 4) != 0) plane2[w] |= 1UL << bit;
            if ((q & 8) != 0) plane3[w] |= 1UL << bit;
        }
    }

    /// <summary>
    /// Computes the exact 4-bit integer dot product between two bit-sliced vectors purely via bitwise AND
    /// and hardware <see cref="System.Numerics.BitOperations.PopCount(ulong)"/>:
    /// <c>Sum_{a=0..3, b=0..3} (1 &lt;&lt; (a + b)) * PopCount(qPlane[a] &amp; dbPlane[b])</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static int DotBitPlanePopcount4(
        ReadOnlySpan<ulong> q0, ReadOnlySpan<ulong> q1, ReadOnlySpan<ulong> q2, ReadOnlySpan<ulong> q3,
        ReadOnlySpan<ulong> d0, ReadOnlySpan<ulong> d1, ReadOnlySpan<ulong> d2, ReadOnlySpan<ulong> d3,
        int words)
    {
        if (words <= 0) return 0;

        int c00 = 0, c01 = 0, c02 = 0, c03 = 0;
        int c10 = 0, c11 = 0, c12 = 0, c13 = 0;
        int c20 = 0, c21 = 0, c22 = 0, c23 = 0;
        int c30 = 0, c31 = 0, c32 = 0, c33 = 0;

        for (int w = 0; w < words; w++)
        {
            ulong qa = q0[w], qb = q1[w], qc = q2[w], qd = q3[w];
            ulong da = d0[w], db = d1[w], dc = d2[w], dd = d3[w];

            c00 += System.Numerics.BitOperations.PopCount(qa & da);
            c01 += System.Numerics.BitOperations.PopCount(qa & db);
            c02 += System.Numerics.BitOperations.PopCount(qa & dc);
            c03 += System.Numerics.BitOperations.PopCount(qa & dd);

            c10 += System.Numerics.BitOperations.PopCount(qb & da);
            c11 += System.Numerics.BitOperations.PopCount(qb & db);
            c12 += System.Numerics.BitOperations.PopCount(qb & dc);
            c13 += System.Numerics.BitOperations.PopCount(qb & dd);

            c20 += System.Numerics.BitOperations.PopCount(qc & da);
            c21 += System.Numerics.BitOperations.PopCount(qc & db);
            c22 += System.Numerics.BitOperations.PopCount(qc & dc);
            c23 += System.Numerics.BitOperations.PopCount(qc & dd);

            c30 += System.Numerics.BitOperations.PopCount(qd & da);
            c31 += System.Numerics.BitOperations.PopCount(qd & db);
            c32 += System.Numerics.BitOperations.PopCount(qd & dc);
            c33 += System.Numerics.BitOperations.PopCount(qd & dd);
        }

        return c00
             + ((c01 + c10) << 1)
             + ((c02 + c11 + c20) << 2)
             + ((c03 + c12 + c21 + c30) << 3)
             + ((c13 + c22 + c31) << 4)
             + ((c23 + c32) << 5)
             + (c33 << 6);
    }

    /// <summary>
    /// Computes the horizontal integer sum of a 4-bit bit-sliced vector via <c>PopCount</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int SumBitPlane4(
        ReadOnlySpan<ulong> p0, ReadOnlySpan<ulong> p1, ReadOnlySpan<ulong> p2, ReadOnlySpan<ulong> p3, int words)
    {
        int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (int w = 0; w < words; w++)
        {
            s0 += System.Numerics.BitOperations.PopCount(p0[w]);
            s1 += System.Numerics.BitOperations.PopCount(p1[w]);
            s2 += System.Numerics.BitOperations.PopCount(p2[w]);
            s3 += System.Numerics.BitOperations.PopCount(p3[w]);
        }
        return s0 + (s1 << 1) + (s2 << 2) + (s3 << 3);
    }
}
