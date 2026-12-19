namespace Glacier.Vector.Tests;

using System;
using CsCheck;
using Glacier.Vector.Compute;
using Xunit;

/// <summary>
/// Deterministic CsCheck property-based SIMD == scalar equivalence and algebraic invariant suite
/// for HadamardProjection, MultiBitRaBitQ FastScan, and DistanceKernels (Phase 2).
/// </summary>
public sealed class CsCheckSimdVectorPropertyTests
{
    private static readonly int[] PrimeDims = [1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 257, 1021];
    private static readonly int[] FastScanLengths = [0, 1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 257, 960, 1021, 1025];
    private static readonly int[] Pow2Dims = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024];

    [Fact]
    public void HadamardProjection_FwhtInvolution_Parseval_And_RandomRotationInverse()
    {
        var fwhtGen = Gen.OneOf(Pow2Dims).SelectMany(dim =>
            Gen.Select(
                Gen.Float[-10f, 10f].Array[dim],
                Gen.Float[-10f, 10f].Array[dim]));

        fwhtGen.Sample((x, y) =>
        {
            float[] hx = (float[])x.Clone();
            float[] hy = (float[])y.Clone();
            HadamardProjection.ApplyFwhtInPlace(hx);
            HadamardProjection.ApplyFwhtInPlace(hy);

            double dotOrig = 0, dotRot = 0;
            for (int i = 0; i < x.Length; i++)
            {
                dotOrig += (double)x[i] * y[i];
                dotRot += (double)hx[i] * hy[i];
            }
            double scale = Math.Max(1.0, Math.Abs(dotOrig));
            Assert.True(Math.Abs(dotOrig - dotRot) <= 1e-3 * scale,
                $"Parseval inner-product drift: orig={dotOrig}, rotated={dotRot}, dim={x.Length}");

            // Self-inverse: H(H(x)) == x
            HadamardProjection.ApplyFwhtInPlace(hx);
            for (int i = 0; i < x.Length; i++)
            {
                float tol = 1e-3f * Math.Max(1f, Math.Abs(x[i]));
                Assert.True(Math.Abs(x[i] - hx[i]) <= tol, $"FWHT involution mismatch at {i}: {x[i]} vs {hx[i]}");
            }
        }, seed: "000000000021", iter: 120);

        var rotGen = Gen.OneOf(PrimeDims).SelectMany(dim =>
            Gen.Select(Gen.Float[-10f, 10f].Array[dim], Gen.ULong));

        rotGen.Sample((src, seed) =>
        {
            int padded = HadamardProjection.GetPaddedDimension(src.Length);
            float[] signs = new float[padded];
            HadamardProjection.GenerateSigns(signs, seed);

            float[] rotated = new float[padded];
            float[] recovered = new float[src.Length];
            HadamardProjection.ApplyRandomRotation(src, rotated, signs);
            HadamardProjection.ApplyRandomRotationInverse(rotated, recovered, signs);

            for (int i = 0; i < src.Length; i++)
            {
                float tol = 1e-3f * Math.Max(1f, Math.Abs(src[i]));
                Assert.True(Math.Abs(src[i] - recovered[i]) <= tol,
                    $"Random rotation inverse mismatch at {i} (dim={src.Length}): {src[i]} vs {recovered[i]}");
            }
        }, seed: "000000000022", iter: 120);
    }

    [Fact]
    public void MultiBitRaBitQ_FastScan4BitSharedLutSum_SimdMatchesScalarAcrossPrimeAndDrainLengths()
    {
        var gen = Gen.OneOf(FastScanLengths).SelectMany(len =>
            Gen.Select(Gen.Byte.Array[len], Gen.Byte.Array[16]));

        gen.Sample((packedNibbles, lut16) =>
        {
            int actual = MultiBitRaBitQ.FastScan4BitSharedLutSum(packedNibbles, lut16);
            int expected = 0;
            for (int i = 0; i < packedNibbles.Length; i++)
            {
                byte b = packedNibbles[i];
                expected += lut16[b & 0x0F];
                expected += lut16[(b >> 4) & 0x0F];
            }
            Assert.Equal(expected, actual);
        }, seed: "000000000023", iter: 200);

        // Explicit worst-case 15-iteration ushort accumulator drain margin (15 * 64 * 2 nibbles * 255 = 489,600).
        byte[] maxCodes = new byte[960];
        Array.Fill(maxCodes, (byte)0xFF);
        byte[] maxLut = new byte[16];
        Array.Fill(maxLut, (byte)255);
        Assert.Equal(960 * 2 * 255, MultiBitRaBitQ.FastScan4BitSharedLutSum(maxCodes, maxLut));
    }

    [Fact]
    public void DistanceKernels_Dot_L2_Int8_UInt4_And_BinaryHamming_MatchScalarOracles()
    {
        var gen = Gen.OneOf(PrimeDims).SelectMany(dim =>
            Gen.Select(
                Gen.Float[-10f, 10f].Array[dim],
                Gen.Float[-10f, 10f].Array[dim],
                Gen.Frequency((4, Gen.SByte), (1, Gen.OneOf((sbyte)-128, (sbyte)127, (sbyte)0))).Array[dim],
                Gen.Frequency((4, Gen.SByte), (1, Gen.OneOf((sbyte)-128, (sbyte)127, (sbyte)0))).Array[dim],
                Gen.Byte[(byte)0, (byte)15].Array[dim],
                Gen.Byte[(byte)0, (byte)15].Array[dim]));

        gen.Sample((fa, fb, sa, sb, na, nb) =>
        {
            int dim = fa.Length;

            // FP32 DotProduct & L2DistanceSquared
            double refDot = 0, refL2 = 0;
            for (int i = 0; i < dim; i++)
            {
                refDot += (double)fa[i] * fb[i];
                double d = (double)fa[i] - fb[i];
                refL2 += d * d;
            }
            float simdDot = DistanceKernels.DotProduct(fa, fb);
            float simdL2 = DistanceKernels.L2DistanceSquared(fa, fb);
            Assert.True(Math.Abs(simdDot - refDot) <= 1e-3 * Math.Max(1.0, Math.Abs(refDot)), $"Dot mismatch dim={dim}");
            Assert.True(Math.Abs(simdL2 - refL2) <= 1e-3 * Math.Max(1.0, refL2), $"L2 mismatch dim={dim}");

            // Signed INT8 dot (including -128 * -128 saturation hazards)
            int refInt8 = 0;
            for (int i = 0; i < dim; i++) refInt8 += sa[i] * sb[i];
            Assert.Equal(refInt8, DistanceKernels.DotInt8(sa, sb));
            Assert.Equal(refInt8, DistanceKernels.DotInt8Swar(sa, sb));

            // Packed UInt4 dot
            int packedLen = (dim + 1) >> 1;
            byte[] pa = new byte[packedLen];
            byte[] pb = new byte[packedLen];
            DistanceKernels.PackUInt4(na, pa);
            DistanceKernels.PackUInt4(nb, pb);
            int refU4 = 0;
            for (int i = 0; i < dim; i++) refU4 += na[i] * nb[i];
            Assert.Equal(refU4, DistanceKernels.DotUInt4Packed(pa, pb, dim));
            Assert.Equal(refU4, DistanceKernels.DotUInt4PackedSwar(pa, pb, dim));

            // Binary packing + HammingDistance (ulong & uint)
            int words64 = (dim + 63) >> 6;
            int words32 = (dim + 31) >> 5;
            ulong[] ba64 = new ulong[words64];
            ulong[] bb64 = new ulong[words64];
            uint[] ba32 = new uint[words32];
            uint[] bb32 = new uint[words32];
            DistanceKernels.PackBinaryVector(fa, ba64);
            DistanceKernels.PackBinaryVector(fb, bb64);
            DistanceKernels.PackBinaryVector(fa, ba32);
            DistanceKernels.PackBinaryVector(fb, bb32);

            int refHam = 0;
            for (int i = 0; i < dim; i++)
            {
                if ((fa[i] >= 0f) != (fb[i] >= 0f)) refHam++;
            }
            Assert.Equal(refHam, DistanceKernels.HammingDistance(ba64, bb64));
            Assert.Equal(refHam, DistanceKernels.HammingDistance(ba32, bb32));
        }, seed: "000000000024", iter: 150);
    }
}
