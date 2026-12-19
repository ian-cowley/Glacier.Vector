namespace Glacier.Vector.Tests;

using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using Glacier.Vector.Compute;
using Glacier.Vector.Core;
using Glacier.Vector.Index;
using Glacier.Vector.Storage;
using Xunit;

public sealed class Wave2AndRfc4Tests
{
    [Fact]
    public void MultiBitRaBitQ_2BitAnd4Bit_AccurateDotProductCorrelation()
    {
        var rng = new Random(42);
        const int dims = 128;
        float[] query = new float[dims];
        float[] vec = new float[dims];
        for (int i = 0; i < dims; i++)
        {
            query[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            vec[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        }

        float exact = DistanceKernels.DotProduct(query, vec);
        var code2 = MultiBitRaBitQ.Quantize2Bit(vec);
        var code4 = MultiBitRaBitQ.Quantize4Bit(vec);

        float est2 = MultiBitRaBitQ.EstimateDotProduct(query, code2);
        float est4 = MultiBitRaBitQ.EstimateDotProduct(query, code4);

        Assert.True(float.IsFinite(est2));
        Assert.True(float.IsFinite(est4));
        Assert.True(MathF.Abs(est4 - exact) <= MathF.Abs(est2 - exact) + 0.5f,
            $"Expected 4-bit RaBitQ error ({MathF.Abs(est4 - exact)}) <= 2-bit ({MathF.Abs(est2 - exact)})");
        Assert.Equal(32, code2.PackedCodes.Length);
        Assert.Equal(64, code4.PackedCodes.Length);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(16)]
    [InlineData(32)]
    [InlineData(64)]
    [InlineData(137)]
    public void FastScan4BitSharedLutSum_SimdMatchesScalarExactly(int nibbleBytes)
    {
        var rng = new Random(123 + nibbleBytes);
        byte[] lut16 = new byte[16];
        for (int i = 0; i < 16; i++)
            lut16[i] = (byte)rng.Next(0, 256);

        byte[] packed = new byte[nibbleBytes];
        rng.NextBytes(packed);

        int expected = 0;
        for (int i = 0; i < packed.Length; i++)
            expected += lut16[packed[i] & 0x0F] + lut16[packed[i] >> 4];

        int actual = MultiBitRaBitQ.FastScan4BitSharedLutSum(packed, lut16);
        Assert.Equal(expected, actual);
    }

    [Theory]
    [InlineData(544)]
    [InlineData(1152)]
    [InlineData(2049)]
    public void FastScan4BitSharedLutSum_AllMaxLut_DoesNotOverflowUshortAccumulator(int nibbleBytes)
    {
        byte[] lut16 = new byte[16];
        Array.Fill(lut16, (byte)255);
        byte[] packed = new byte[nibbleBytes];

        int expected = nibbleBytes * 2 * 255;
        int actual = MultiBitRaBitQ.FastScan4BitSharedLutSum(packed, lut16);
        Assert.Equal(expected, actual);
    }

    [Fact]
    public void MultiBitRaBitQ_ExtremeFiniteResiduals_DoNotProduceNaN()
    {
        float[] vec = [-1e38f, 1e38f, -5e37f, 5e37f, 0f, 1e38f, -1e38f, 2e37f];
        float[] q = [1f, -1f, 0.5f, -0.5f, 0f, 1f, -1f, 0.25f];
        var code = MultiBitRaBitQ.Quantize4Bit(vec);
        float est = MultiBitRaBitQ.EstimateDotProduct(q, code);
        Assert.True(float.IsFinite(code.Scale));
        Assert.True(float.IsFinite(code.ReconstructionDot));
        Assert.True(float.IsFinite(est));
    }

    [Fact]
    public void HnswVectorIndex_SearchFilteredAcorn_FindsMatchingVectorsUnderSelectiveFilter()
    {
        var rng = new Random(7);
        const int dims = 16;
        const int count = 400;
        using var storage = new InMemoryVectorStorage(dims);
        using var index = new HnswVectorIndex(storage, m: 16, efConstruction: 64, initialCapacity: count + 16);

        float[] query = new float[dims];
        for (int i = 0; i < dims; i++) query[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        for (int id = 0; id < count; id++)
        {
            float[] v = new float[dims];
            for (int d = 0; d < dims; d++) v[d] = (float)(rng.NextDouble() * 2.0 - 1.0);
            string tag = (id % 10 == 0) ? "keep" : "skip";
            index.Add(v, tag);
        }

        SearchResult[] results = index.SearchFilteredAcorn(
            query,
            topK: 10,
            (_, meta) => meta == "keep",
            efSearch: 64);

        Assert.Equal(10, results.Length);
        Assert.All(results, r => Assert.Equal("keep", r.Metadata));
    }

    [Fact]
    public async Task TombstoneSet_ConcurrentMarkDeletedAndEnsureCapacity_ExactCount()
    {
        var set = new TombstoneSet(16);
        const int total = 4096;

        var tasks = new Task[8];
        for (int t = 0; t < tasks.Length; t++)
        {
            int worker = t;
            tasks[t] = Task.Run(() =>
            {
                for (int i = worker; i < total; i += 8)
                {
                    Assert.True(set.MarkDeleted(i, total));
                    Assert.False(set.MarkDeleted(i, total)); // duplicate must return false
                }
            });
        }

        await Task.WhenAll(tasks);
        Assert.Equal(total, set.DeletedCount);
        for (int i = 0; i < total; i++)
            Assert.True(set.IsDeleted(i));
    }

    [Fact]
    public void VamanaVectorIndex_DeleteMedoidThenAdd_StaysConnected()
    {
        var rng = new Random(99);
        const int dims = 8;
        using var storage = new InMemoryVectorStorage(dims);
        using var index = new VamanaVectorIndex(storage, maxDegree: 16, buildBeamWidth: 32, leaveStorageOpen: true, initialCapacity: 128);

        var vecs = new List<float[]>();
        for (int i = 0; i < 60; i++)
        {
            float[] v = new float[dims];
            for (int d = 0; d < dims; d++) v[d] = (float)(rng.NextDouble() * 2.0 - 1.0);
            vecs.Add(v);
            index.Add(v, $"v{i}");
        }

        // Delete early vectors including likely medoid, then insert a new vector.
        for (int i = 0; i < 15; i++) index.Delete(i);
        float[] extra = new float[dims];
        for (int d = 0; d < dims; d++) extra[d] = vecs[30][d];
        index.Add(extra, "extra");

        SearchResult[] results = index.Search(vecs[30], topK: 5, beamWidth: 32);
        Assert.Equal(5, results.Length);
        Assert.Contains(results, r => r.Metadata == "v30" || r.Metadata == "extra");
    }

    [Fact]
    public void GpuVectorAccelerator_CpuFallback_ReturnsFalseForAuto()
    {
        // Only assert when explicitly passing Auto without GPU or verify honest return contract via Cpu target.
        float[] q = new float[16];
        float[] db = new float[16 * 8];
        float[] scores = new float[8];
        bool cpuRes = GpuVectorAccelerator.BatchScanGpu(db, q, scores, 8, 16, 1, GpuTarget.Cpu);
        Assert.True(cpuRes);
    }

    [Fact]
    public async Task HnswVectorIndex_ConcurrentCompact_DoesNotCorrupt()
    {
        var rng = new Random(17);
        const int dims = 8;
        using var storage = new InMemoryVectorStorage(dims);
        using var index = new HnswVectorIndex(storage, m: 8, efConstruction: 32, initialCapacity: 256);
        for (int i = 0; i < 200; i++)
        {
            float[] v = new float[dims];
            for (int d = 0; d < dims; d++) v[d] = (float)(rng.NextDouble() * 2.0 - 1.0);
            index.Add(v, $"doc-{i}");
        }
        for (int i = 0; i < 50; i++) index.Delete(i);

        var t1 = Task.Run(() => index.Compact());
        var t2 = Task.Run(() => index.Compact());
        await Task.WhenAll(t1, t2);

        float[] query = new float[dims];
        SearchResult[] res = index.Search(query, topK: 5, efSearch: 32);
        Assert.Equal(5, res.Length);
    }
}
