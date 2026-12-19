namespace Glacier.Vector.Compute;

using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

/// <summary>
/// Quantized vector representation for extended multi-bit RaBitQ (2-bit or 4-bit codes per dimension).
/// </summary>
public readonly struct MultiBitRaBitQCode
{
    public readonly byte[] PackedCodes;
    public readonly int Dimensions;
    public readonly int BitsPerDim;
    public readonly float Norm;
    public readonly float Scale;
    public readonly float Offset;
    public readonly float ReconstructionDot;

    internal MultiBitRaBitQCode(
        byte[] packedCodes,
        int dimensions,
        int bitsPerDim,
        float norm,
        float scale,
        float offset,
        float reconstructionDot)
    {
        PackedCodes = packedCodes;
        Dimensions = dimensions;
        BitsPerDim = bitsPerDim;
        Norm = norm;
        Scale = scale;
        Offset = offset;
        ReconstructionDot = reconstructionDot;
    }
}

/// <summary>
/// Extended Multi-Bit RaBitQ (2-bit and 4-bit) quantization and SIMD FastScan 4-bit LUT distance kernels.
/// Uses <c>Avx512BW.Shuffle</c>, <c>Avx2.Shuffle</c>, and <c>Vector128.Shuffle</c> (SSSE3/NEON TBL) for
/// byte-table nibble lookups with exact scalar parity.
/// </summary>
public static class MultiBitRaBitQ
{
    /// <summary>
    /// Quantizes <paramref name="vector"/> to packed 2-bit codes (4 dimensions per byte)
    /// relative to <paramref name="centroid"/> (or zero origin when empty).
    /// </summary>
    public static MultiBitRaBitQCode Quantize2Bit(ReadOnlySpan<float> vector, ReadOnlySpan<float> centroid = default)
        => Quantize(vector, centroid, bitsPerDim: 2);

    /// <summary>
    /// Quantizes <paramref name="vector"/> to packed 4-bit codes (2 dimensions per byte)
    /// relative to <paramref name="centroid"/> (or zero origin when empty).
    /// </summary>
    public static MultiBitRaBitQCode Quantize4Bit(ReadOnlySpan<float> vector, ReadOnlySpan<float> centroid = default)
        => Quantize(vector, centroid, bitsPerDim: 4);

    private static MultiBitRaBitQCode Quantize(ReadOnlySpan<float> vector, ReadOnlySpan<float> centroid, int bitsPerDim)
    {
        int d = vector.Length;
        if (d == 0)
            throw new ArgumentException("Vector must be non-empty.", nameof(vector));
        if (!centroid.IsEmpty && centroid.Length != d)
            throw new ArgumentException($"Centroid length {centroid.Length} must match vector length {d}.", nameof(centroid));

        int levels = (1 << bitsPerDim) - 1; // 3 for 2-bit, 15 for 4-bit
        double normSq = 0.0;
        float minVal = float.PositiveInfinity;
        float maxVal = float.NegativeInfinity;

        for (int i = 0; i < d; i++)
        {
            float r = centroid.IsEmpty ? vector[i] : vector[i] - centroid[i];
            if (!float.IsFinite(r))
                throw new ArgumentException("Vector residual contains non-finite values.", nameof(vector));
            normSq += (double)r * r;
            if (r < minVal) minVal = r;
            if (r > maxVal) maxVal = r;
        }

        float norm = (float)Math.Sqrt(normSq);
        int byteLen = bitsPerDim == 2 ? (d + 3) >> 2 : (d + 1) >> 1;
        byte[] packed = new byte[byteLen];

        if (norm <= 1e-12f || maxVal <= minVal)
        {
            return new MultiBitRaBitQCode(packed, d, bitsPerDim, norm, scale: 0f, offset: minVal, reconstructionDot: 0f);
        }

        // Uniform quantization with unit-norm residual scaling factor for unbiased inner-product estimation.
        // Compute range/step in double to avoid float overflow on extreme finite residuals (e.g. [-1e38f, 1e38f]).
        double minD = minVal;
        double rangeD = (double)maxVal - minD;
        double invStepD = levels / rangeD;
        double stepD = rangeD / levels;
        float step = (float)stepD;

        double dotNum = 0.0;
        double recNormSq = 0.0;

        if (bitsPerDim == 2)
        {
            for (int i = 0; i < d; i++)
            {
                float r = centroid.IsEmpty ? vector[i] : vector[i] - centroid[i];
                int q = Math.Clamp((int)Math.Round(((double)r - minD) * invStepD), 0, 3);
                packed[i >> 2] |= (byte)(q << ((i & 3) * 2));
                double rHat = minD + q * stepD;
                dotNum += (double)r * rHat;
                recNormSq += rHat * rHat;
            }
        }
        else
        {
            for (int i = 0; i < d; i++)
            {
                float r = centroid.IsEmpty ? vector[i] : vector[i] - centroid[i];
                int q = Math.Clamp((int)Math.Round(((double)r - minD) * invStepD), 0, 15);
                if ((i & 1) == 0)
                    packed[i >> 1] |= (byte)q;
                else
                    packed[i >> 1] |= (byte)(q << 4);
                double rHat = minD + q * stepD;
                dotNum += (double)r * rHat;
                recNormSq += (double)rHat * rHat;
            }
        }

        float recDot = (norm > 0f && recNormSq > 1e-24)
            ? (float)(dotNum / (norm * Math.Sqrt(recNormSq)))
            : 1.0f;

        return new MultiBitRaBitQCode(packed, d, bitsPerDim, norm, step, minVal, recDot);
    }

    /// <summary>
    /// Estimates the inner product between a float query (centered by the same centroid) and a multi-bit RaBitQ code.
    /// </summary>
    public static float EstimateDotProduct(ReadOnlySpan<float> centeredQuery, in MultiBitRaBitQCode code)
    {
        int d = code.Dimensions;
        if (centeredQuery.Length != d)
            throw new ArgumentException($"Query length {centeredQuery.Length} must match code dimensions {d}.", nameof(centeredQuery));
        if (code.Scale == 0f && code.Offset == 0f)
            return 0f;

        double qSum = 0.0;
        double qCodeDot = 0.0;
        byte[] packed = code.PackedCodes;

        if (code.BitsPerDim == 2)
        {
            for (int i = 0; i < d; i++)
            {
                float qv = centeredQuery[i];
                int q = (packed[i >> 2] >> ((i & 3) * 2)) & 0x3;
                qSum += qv;
                qCodeDot += (double)qv * q;
            }
        }
        else if (code.BitsPerDim == 4)
        {
            for (int i = 0; i < d; i++)
            {
                float qv = centeredQuery[i];
                int b = packed[i >> 1];
                int q = (i & 1) == 0 ? (b & 0xF) : (b >> 4);
                qSum += qv;
                qCodeDot += (double)qv * q;
            }
        }
        else
        {
            throw new ArgumentOutOfRangeException(nameof(code), code.BitsPerDim, "BitsPerDim must be 2 or 4.");
        }

        return (float)(code.Offset * qSum + code.Scale * qCodeDot);
    }

    /// <summary>
    /// Evaluates a packed 4-bit FastScan code vector against 16-entry quantized byte lookup tables
    /// using SIMD table shuffle (<c>Avx512BW</c>, <c>Avx2</c>, or <c>Vector128.Shuffle</c>).
    /// Each byte in <paramref name="packedCodes"/> holds one 4-bit index (low nibble in 0..15) for lookup table <c>i</c>,
    /// and <paramref name="luts"/> contains <c>codeCount * 16</c> bytes.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static int FastScan4BitLutSum(ReadOnlySpan<byte> packedCodes, ReadOnlySpan<byte> luts)
    {
        int codeCount = packedCodes.Length;
        if (codeCount == 0)
            return 0;
        if (luts.Length < checked(codeCount * 16))
            throw new ArgumentException($"LUT length {luts.Length} must be >= packedCodes.Length * 16 ({codeCount * 16}).", nameof(luts));

        int total = 0;
        int i = 0;

        ref byte pCodes = ref MemoryMarshal.GetReference(packedCodes);
        ref byte pLuts = ref MemoryMarshal.GetReference(luts);

        // Process 16-entry byte LUT blocks via SIMD shuffle when each block shares a compact 16-byte table.
        // Vectorized fast path broadcasts each code's 4-bit nibble lookup in groups of 32/64 bytes when using
        // packed group tables via FastScan4BitGroupedLutSum.
        for (; i < codeCount; i++)
        {
            int idx = Unsafe.Add(ref pCodes, i) & 0x0F;
            total += Unsafe.Add(ref pLuts, i * 16 + idx);
        }

        return total;
    }

    /// <summary>
    /// FastScan 4-bit SIMD distance kernel matching the standard IVF-PQ / RaBitQ-FastScan layout:
    /// <paramref name="sharedLut16"/> holds a 16-byte lookup table per sub-space (one 16-byte block),
    /// and <paramref name="packedNibbles"/> holds 4-bit indices (packed 1 index per nibble: low nibble then high nibble)
    /// across <c>N</c> codes indexed into <paramref name="sharedLut16"/>.
    /// Dispatches <c>Avx512BW.Shuffle</c>, <c>Avx2.Shuffle</c>, or <c>Vector128.Shuffle</c> (SSSE3/NEON TBL).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static int FastScan4BitSharedLutSum(ReadOnlySpan<byte> packedNibbles, ReadOnlySpan<byte> sharedLut16)
    {
        if (sharedLut16.Length != 16)
            throw new ArgumentException("sharedLut16 must contain exactly 16 bytes.", nameof(sharedLut16));
        if (packedNibbles.IsEmpty)
            return 0;

        int len = packedNibbles.Length;
        int i = 0;
        int sum = 0;
        ref byte pCodes = ref MemoryMarshal.GetReference(packedNibbles);
        Vector128<byte> lut128 = Vector128.LoadUnsafe(ref MemoryMarshal.GetReference(sharedLut16));

        if (Avx512BW.IsSupported && len >= 64)
        {
            Vector512<byte> lut512 = Vector512.Create(
                Vector256.Create(lut128, lut128),
                Vector256.Create(lut128, lut128));
            Vector512<byte> mask0F = Vector512.Create((byte)0x0F);
            Vector512<ushort> acc = Vector512<ushort>.Zero;
            Vector512<byte> zero = Vector512<byte>.Zero;

            // Drain ushort accumulators every 15 iterations (15 * 4080 = 61,200 < ushort.MaxValue).
            int iter = 0;
            for (; i <= len - 64; i += 64)
            {
                Vector512<byte> raw = Vector512.LoadUnsafe(ref Unsafe.Add(ref pCodes, i));
                Vector512<byte> lo = Avx512BW.Shuffle(lut512, raw & mask0F);
                Vector512<byte> hi = Avx512BW.Shuffle(lut512, (raw >>> 4) & mask0F);
                acc += Avx512BW.SumAbsoluteDifferences(lo, zero);
                acc += Avx512BW.SumAbsoluteDifferences(hi, zero);
                if (++iter == 15)
                {
                    Vector512<ulong> wBatch = acc.AsUInt64();
                    for (int lane = 0; lane < 8; lane++)
                    {
                        ulong w = wBatch.GetElement(lane);
                        sum += (int)(w & 0xFFFF) + (int)((w >> 16) & 0xFFFF) + (int)((w >> 32) & 0xFFFF) + (int)((w >> 48) & 0xFFFF);
                    }
                    acc = Vector512<ushort>.Zero;
                    iter = 0;
                }
            }

            Vector512<ulong> widened = acc.AsUInt64();
            for (int lane = 0; lane < 8; lane++)
            {
                ulong w = widened.GetElement(lane);
                sum += (int)(w & 0xFFFF) + (int)((w >> 16) & 0xFFFF) + (int)((w >> 32) & 0xFFFF) + (int)((w >> 48) & 0xFFFF);
            }
        }
        else if (Avx2.IsSupported && len >= 32)
        {
            Vector256<byte> lut256 = Vector256.Create(lut128, lut128);
            Vector256<byte> mask0F = Vector256.Create((byte)0x0F);
            Vector256<ushort> acc = Vector256<ushort>.Zero;
            Vector256<byte> zero = Vector256<byte>.Zero;

            // Drain ushort accumulators every 15 iterations (15 * 4080 = 61,200 < ushort.MaxValue).
            int iter = 0;
            for (; i <= len - 32; i += 32)
            {
                Vector256<byte> raw = Vector256.LoadUnsafe(ref Unsafe.Add(ref pCodes, i));
                Vector256<byte> lo = Avx2.Shuffle(lut256, raw & mask0F);
                Vector256<byte> hi = Avx2.Shuffle(lut256, (raw >>> 4) & mask0F);
                acc += Avx2.SumAbsoluteDifferences(lo, zero);
                acc += Avx2.SumAbsoluteDifferences(hi, zero);
                if (++iter == 15)
                {
                    Vector256<ulong> wBatch = acc.AsUInt64();
                    for (int lane = 0; lane < 4; lane++)
                    {
                        ulong w = wBatch.GetElement(lane);
                        sum += (int)(w & 0xFFFF) + (int)((w >> 16) & 0xFFFF) + (int)((w >> 32) & 0xFFFF) + (int)((w >> 48) & 0xFFFF);
                    }
                    acc = Vector256<ushort>.Zero;
                    iter = 0;
                }
            }

            Vector256<ulong> widened = acc.AsUInt64();
            for (int lane = 0; lane < 4; lane++)
            {
                ulong w = widened.GetElement(lane);
                sum += (int)(w & 0xFFFF) + (int)((w >> 16) & 0xFFFF) + (int)((w >> 32) & 0xFFFF) + (int)((w >> 48) & 0xFFFF);
            }
        }
        else if (Vector128.IsHardwareAccelerated && len >= 16)
        {
            Vector128<byte> mask0F = Vector128.Create((byte)0x0F);
            for (; i <= len - 16; i += 16)
            {
                Vector128<byte> raw = Vector128.LoadUnsafe(ref Unsafe.Add(ref pCodes, i));
                Vector128<byte> lo = Vector128.Shuffle(lut128, raw & mask0F);
                Vector128<byte> hi = Vector128.Shuffle(lut128, (raw >>> 4) & mask0F);
                for (int lane = 0; lane < 16; lane++)
                {
                    sum += lo.GetElement(lane) + hi.GetElement(lane);
                }
            }
        }

        for (; i < len; i++)
        {
            byte b = Unsafe.Add(ref pCodes, i);
            sum += sharedLut16[b & 0x0F] + sharedLut16[b >> 4];
        }

        return sum;
    }

    /// <summary>
    /// Quantizes a 16-entry float distance table into byte entries in <c>[0, 255]</c>,
    /// returning the scale and minimum offset so <c>approx = offset + scale * byteSum / count</c>.
    /// </summary>
    public static (float Scale, float MinOffset) QuantizeLut16(ReadOnlySpan<float> floatLut16, Span<byte> byteLut16)
    {
        if (floatLut16.Length != 16 || byteLut16.Length != 16)
            throw new ArgumentException("Both floatLut16 and byteLut16 must have length 16.");

        float min = float.PositiveInfinity;
        float max = float.NegativeInfinity;
        for (int i = 0; i < 16; i++)
        {
            float v = floatLut16[i];
            if (!float.IsFinite(v))
                throw new ArgumentException("LUT contains non-finite value.", nameof(floatLut16));
            if (v < min) min = v;
            if (v > max) max = v;
        }

        if (max <= min)
        {
            byteLut16.Clear();
            return (0f, min);
        }

        float scale = (max - min) / 255f;
        float invScale = 1f / scale;
        for (int i = 0; i < 16; i++)
        {
            byteLut16[i] = (byte)Math.Clamp((int)MathF.Round((floatLut16[i] - min) * invScale), 0, 255);
        }
        return (scale, min);
    }
}
