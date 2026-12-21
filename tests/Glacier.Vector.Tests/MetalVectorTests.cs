using System;
using Glacier.Vector.Compute;
using Glacier.Vector.Core;
using Glacier.Vector.Index;
using Glacier.Vector.Storage;
using Xunit;
using Xunit.Abstractions;

namespace Glacier.Vector.Tests;

[Collection("Gpu")]
public class MetalVectorTests
{
    private readonly ITestOutputHelper _output;

    public MetalVectorTests(ITestOutputHelper output)
    {
        _output = output;
    }

    [Fact]
    public void MetalBackend_OnNonAppleHosts_ReturnsSafeDefaultsWithoutProbing()
    {
        if (OperatingSystem.IsMacOS())
        {
            Assert.True(GpuVectorAccelerator.IsMetalAvailable);
            Assert.False(GpuVectorAccelerator.IsNvidiaAvailable);
            Assert.False(GpuVectorAccelerator.IsAmdHipAvailable);
            return;
        }

        Assert.False(GpuVectorAccelerator.IsMetalAvailable);
        Assert.False(MetalVectorBackend.IsAvailable);
        Assert.Equal(string.Empty, MetalVectorBackend.DeviceName);
        Assert.Equal(0u, MetalVectorBackend.ThreadExecutionWidth);
        Assert.Equal(0, MetalVectorBackend.CachedEntryCount);
        Assert.False(MetalVectorBackend.IsEntryCached(1, 0, isInt8: false));

        float[] q = new float[16];
        float[] db = new float[64];
        float[] scores = new float[4];
        sbyte[] iq = new sbyte[16];
        sbyte[] idb = new sbyte[64];

        Assert.False(GpuVectorAccelerator.ScanChunkGpu(q, db, scores, 4, 16, false, GpuTarget.Metal));
        Assert.False(GpuVectorAccelerator.ScanChunkInt8Gpu(iq, 0.5f, idb, 0.5f, scores, 4, 16, GpuTarget.Metal));
        Assert.False(GpuVectorAccelerator.BatchScanGpu(db, q, scores, 4, 16, 1, GpuTarget.Metal));
        Assert.False(MetalVectorBackend.ScanFp32(q, db, scores, 4, 16, isL2Distance: false, useSplitK: true));
        Assert.False(MetalVectorBackend.ScanInt8(iq, 0.5f, idb, 0.5f, scores, 4, 16));
        Assert.False(MetalVectorBackend.BatchScanFp32(q, db, scores, 4, 16, 1));

        MetalVectorBackend.ReleaseResources();
    }

    [Fact]
    [Trait("Hardware", "Metal")]
    public void MetalHardware_AllSixKernels_MatchCpuReferenceParity()
    {
        if (!OperatingSystem.IsMacOS())
        {
            _output.WriteLine("[SKIP] Non-macOS host; Metal hardware parity test runs on Apple Silicon.");
            return;
        }

        Assert.True(GpuVectorAccelerator.IsMetalAvailable);
        _output.WriteLine($"[METAL] device={MetalVectorBackend.DeviceName}, simdWidth={MetalVectorBackend.ThreadExecutionWidth}");

        const int dims = 128;
        const int count = 1024;
        const int batchSize = 8;

        var rng = new Random(20261221);
        float[] query = CreateRandomVector(rng, dims);
        float[] db = CreateRandomVector(rng, count * dims);
        float[] batchQueries = CreateRandomVector(rng, batchSize * dims);

        float[] refDot = new float[count];
        float[] refL2 = new float[count];
        for (int i = 0; i < count; i++)
        {
            var row = db.AsSpan(i * dims, dims);
            refDot[i] = DotRef(query, row);
            refL2[i] = L2SqRef(query, row);
        }

        // 1. vector_dot_scan_fp32
        float[] actual = new float[count];
        Assert.True(MetalVectorBackend.ScanFp32(query, db, actual, count, dims, isL2Distance: false, useSplitK: false, storageId: 101, chunkIndex: 0, storageVersion: 1));
        AssertParity("vector_dot_scan_fp32", refDot, actual);
        Assert.True(MetalVectorBackend.IsEntryCached(101, 0, isInt8: false));

        // 2. vector_dot_scan_splitk_fp32 (aligned dims=128 float4 path)
        Array.Clear(actual);
        Assert.True(MetalVectorBackend.ScanFp32(query, db, actual, count, dims, isL2Distance: false, useSplitK: true, storageId: 101, chunkIndex: 0, storageVersion: 1));
        AssertParity("vector_dot_scan_splitk_fp32", refDot, actual);

        // 3. vector_l2_scan_fp32
        Array.Clear(actual);
        Assert.True(MetalVectorBackend.ScanFp32(query, db, actual, count, dims, isL2Distance: true, useSplitK: false, storageId: 101, chunkIndex: 0, storageVersion: 1));
        AssertParity("vector_l2_scan_fp32", refL2, actual);

        // 4. vector_l2_scan_splitk_fp32 (aligned dims=128 float4 path)
        Array.Clear(actual);
        Assert.True(MetalVectorBackend.ScanFp32(query, db, actual, count, dims, isL2Distance: true, useSplitK: true, storageId: 101, chunkIndex: 0, storageVersion: 1));
        AssertParity("vector_l2_scan_splitk_fp32", refL2, actual);

        // Also check unaligned tail dims (e.g. dims=67) for splitk scalar branch
        const int tailDims = 67;
        float[] qTail = CreateRandomVector(rng, tailDims);
        float[] dbTail = CreateRandomVector(rng, count * tailDims);
        float[] refDotTail = new float[count];
        float[] refL2Tail = new float[count];
        for (int i = 0; i < count; i++)
        {
            var row = dbTail.AsSpan(i * tailDims, tailDims);
            refDotTail[i] = DotRef(qTail, row);
            refL2Tail[i] = L2SqRef(qTail, row);
        }

        Assert.True(MetalVectorBackend.ScanFp32(qTail, dbTail, actual, count, tailDims, isL2Distance: false, useSplitK: true));
        AssertParity("vector_dot_scan_splitk_fp32_tail67", refDotTail, actual);
        Assert.True(MetalVectorBackend.ScanFp32(qTail, dbTail, actual, count, tailDims, isL2Distance: true, useSplitK: true));
        AssertParity("vector_l2_scan_splitk_fp32_tail67", refL2Tail, actual);

        // 5. vector_dot_scan_int8
        const float qScale = 0.015f;
        const float dbScale = 0.025f;
        sbyte[] iq = new sbyte[dims];
        sbyte[] idb = new sbyte[count * dims];
        for (int i = 0; i < dims; i++) iq[i] = (sbyte)rng.Next(-127, 128);
        for (int i = 0; i < idb.Length; i++) idb[i] = (sbyte)rng.Next(-127, 128);

        float[] refInt8 = new float[count];
        for (int i = 0; i < count; i++)
        {
            int acc = 0;
            int offset = i * dims;
            for (int d = 0; d < dims; d++)
            {
                acc += iq[d] * idb[offset + d];
            }
            refInt8[i] = acc * (qScale * dbScale);
        }

        Array.Clear(actual);
        Assert.True(MetalVectorBackend.ScanInt8(iq, qScale, idb, dbScale, actual, count, dims, storageId: 102, chunkIndex: 0, storageVersion: 1));
        AssertParity("vector_dot_scan_int8", refInt8, actual);
        Assert.True(MetalVectorBackend.IsEntryCached(102, 0, isInt8: true));

        // 6. vector_batch_dot_scan_fp32
        float[] refBatch = new float[count * batchSize];
        for (int i = 0; i < count; i++)
        {
            var row = db.AsSpan(i * dims, dims);
            for (int b = 0; b < batchSize; b++)
            {
                var qRow = batchQueries.AsSpan(b * dims, dims);
                refBatch[i * batchSize + b] = DotRef(qRow, row);
            }
        }

        float[] actualBatch = new float[count * batchSize];
        Assert.True(MetalVectorBackend.BatchScanFp32(batchQueries, db, actualBatch, count, dims, batchSize, storageId: 101, storageVersion: 1));
        AssertParity("vector_batch_dot_scan_fp32", refBatch, actualBatch);

        // Verify GpuTarget.Metal end-to-end via public GpuVectorAccelerator + VectorIndex APIs
        using var storage = new InMemoryVectorStorage(dims, vectorsPerChunk: 5_120);
        using var index = new VectorIndex(storage);
        float[] tmp = new float[dims];
        for (int i = 0; i < 5_120; i++)
        {
            for (int d = 0; d < dims; d++) tmp[d] = (float)(rng.NextDouble() * 2.0 - 1.0);
            index.Add(tmp, $"Vec_{i}");
        }
        var cpuTop = index.Search(query, topK: 5, target: GpuTarget.Cpu);
        var metalTop = index.Search(query, topK: 5, target: GpuTarget.Metal);
        var autoTop = index.Search(query, topK: 5, target: GpuTarget.Auto);
        Assert.Equal(cpuTop[0].Id, metalTop[0].Id);
        Assert.Equal(cpuTop[0].Id, autoTop[0].Id);
        Assert.True(MathF.Abs(cpuTop[0].Score - metalTop[0].Score) < 1e-3f);

        // Verify clean resource release & re-init
        GpuVectorAccelerator.ReleaseGpuResources();
        Assert.Equal(0, MetalVectorBackend.CachedEntryCount);
        Assert.True(GpuVectorAccelerator.ScanChunkGpu(query, db, actual, count, dims, false, GpuTarget.Metal));
        AssertParity("vector_dot_scan_splitk_fp32_reinit", refDot, actual);
    }

    private void AssertParity(string kernelName, ReadOnlySpan<float> expected, ReadOnlySpan<float> actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        double maxAbsErr = 0.0;
        int worstIdx = 0;
        double dot = 0.0;
        double normE = 0.0;
        double normA = 0.0;

        for (int i = 0; i < expected.Length; i++)
        {
            float e = expected[i];
            float a = actual[i];
            Assert.False(float.IsNaN(a) || float.IsInfinity(a), $"{kernelName}: non-finite value {a} at index {i}");

            double absErr = Math.Abs((double)e - a);
            if (absErr > maxAbsErr)
            {
                maxAbsErr = absErr;
                worstIdx = i;
            }

            dot += (double)e * a;
            normE += (double)e * e;
            normA += (double)a * a;
        }

        double cosSim = (normE == 0.0 || normA == 0.0) ? 1.0 : dot / (Math.Sqrt(normE) * Math.Sqrt(normA));
        _output.WriteLine($"[PARITY] {kernelName}: maxAbsErr={maxAbsErr:E3} (idx={worstIdx}), cosSim={cosSim:F7}");
        Assert.True(cosSim >= 0.9999, $"{kernelName}: cosSim={cosSim:F7} < 0.9999 (maxAbsErr={maxAbsErr:E3})");
    }

    private static float[] CreateRandomVector(Random rng, int len)
    {
        float[] v = new float[len];
        for (int i = 0; i < len; i++) v[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        return v;
    }

    private static float DotRef(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        double sum = 0.0;
        for (int i = 0; i < a.Length; i++) sum += (double)a[i] * b[i];
        return (float)sum;
    }

    private static float L2SqRef(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        double sum = 0.0;
        for (int i = 0; i < a.Length; i++)
        {
            double d = (double)a[i] - b[i];
            sum += d * d;
        }
        return (float)sum;
    }
}
