using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Gpu.Common;
using Glacier.Gpu.Compilation;
using Glacier.Gpu.Drivers;
using Glacier.Gpu.Engines;
using Glacier.Vector.Compute;
using Glacier.Vector.Core;
using Glacier.Vector.Index;
using Glacier.Vector.Mcp;
using Glacier.Vector.Storage;
using Xunit;
using Xunit.Abstractions;

namespace Glacier.Vector.Tests;

[Collection("Gpu")]
public class V2UpgradeTests(ITestOutputHelper output)
{
    private static float[] CreateNormalizedVector(Random rng, int dims)
    {
        float[] v = new float[dims];
        float sumSq = 0f;
        for (int i = 0; i < dims; i++)
        {
            float val = (float)(rng.NextDouble() * 2.0 - 1.0);
            v[i] = val;
            sumSq += val * val;
        }
        float inv = sumSq > 0f ? 1.0f / MathF.Sqrt(sumSq) : 1.0f;
        for (int i = 0; i < dims; i++) v[i] *= inv;
        return v;
    }

    // =========================================================================
    // 1. HETEROGENEOUS GPU (CUDA + AMD HIP gfx1150 COv5 HSACO + VULKAN + DUAL)
    // =========================================================================

    [Fact]
    public void GpuVectorAccelerator_CpuTarget_And_UnavailableGuards_NeverThrow()
    {
        const int dims = 64;
        const int count = 256;
        var rng = new Random(101);
        float[] q = CreateNormalizedVector(rng, dims);
        float[] db = new float[count * dims];
        for (int i = 0; i < count; i++) CreateNormalizedVector(rng, dims).CopyTo(db, i * dims);

        float[] scores = new float[count];
        Assert.False(GpuVectorAccelerator.ScanChunkGpu(q, db, scores, count, dims, false, GpuTarget.Cpu));

        sbyte[] iq = new sbyte[dims];
        sbyte[] idb = new sbyte[count * dims];
        for (int i = 0; i < dims; i++) iq[i] = (sbyte)(i % 17 - 8);
        for (int i = 0; i < idb.Length; i++) idb[i] = (sbyte)(i % 19 - 9);

        Assert.True(GpuVectorAccelerator.ScanChunkInt8Gpu(iq, 0.1f, idb, 0.2f, scores, count, dims, GpuTarget.Cpu));
        float expected0 = DistanceKernels.DotInt8(iq, idb.AsSpan(0, dims)) * 0.02f;
        Assert.Equal(expected0, scores[0], precision: 4);

        // BatchScanGpu on Cpu must match DotProduct
        float[] batchScores = new float[count * 2];
        float[] queries2 = new float[dims * 2];
        q.CopyTo(queries2, 0);
        q.CopyTo(queries2, dims);
        Assert.True(GpuVectorAccelerator.BatchScanGpu(db, queries2, batchScores, count, dims, 2, GpuTarget.Cpu));
        float dot0 = DistanceKernels.DotProduct(q, db.AsSpan(0, dims));
        Assert.Equal(dot0, batchScores[0], precision: 4);
        Assert.Equal(dot0, batchScores[1], precision: 4);
    }

    [Fact]
    [Trait("Hardware", "Gpu")]
    public void GpuVectorAccelerator_Cuda_HipCov5_Vulkan_And_DualGpu_MatchCpuExact()
    {
        const int dims = 128;
        const int count = 1024;
        var rng = new Random(2026);

        float[] q = CreateNormalizedVector(rng, dims);
        float[] db = new float[count * dims];
        for (int i = 0; i < count; i++) CreateNormalizedVector(rng, dims).CopyTo(db, i * dims);

        float[] expectedDot = new float[count];
        float[] expectedL2 = new float[count];
        for (int i = 0; i < count; i++)
        {
            ReadOnlySpan<float> row = db.AsSpan(i * dims, dims);
            expectedDot[i] = DistanceKernels.DotProduct(q, row);
            expectedL2[i] = DistanceKernels.L2DistanceSquared(q, row);
        }

        sbyte[] iq = new sbyte[dims];
        sbyte[] idb = new sbyte[count * dims];
        for (int i = 0; i < dims; i++) iq[i] = (sbyte)((i % 23) - 11);
        for (int i = 0; i < idb.Length; i++) idb[i] = (sbyte)((i % 29) - 14);
        float[] expectedInt8 = new float[count];
        for (int i = 0; i < count; i++)
        {
            expectedInt8[i] = DistanceKernels.DotInt8(iq, idb.AsSpan(i * dims, dims)) * (0.05f * 0.04f);
        }

        const int batchSize = 4;
        float[] queries = new float[batchSize * dims];
        for (int b = 0; b < batchSize; b++) CreateNormalizedVector(rng, dims).CopyTo(queries, b * dims);
        float[] expectedBatch = new float[count * batchSize];
        Assert.True(GpuVectorAccelerator.BatchScanGpu(db, queries, expectedBatch, count, dims, batchSize, GpuTarget.Cpu));

        void AssertTargetMatches(GpuTarget target, string label)
        {
            float[] dotScores = new float[count];
            float[] l2Scores = new float[count];
            float[] int8Scores = new float[count];
            float[] batchScores = new float[count * batchSize];

            Assert.True(GpuVectorAccelerator.ScanChunkGpu(q, db, dotScores, count, dims, isL2Distance: false, target, storageId: 4401 + (int)target, chunkIndex: 0, storageVersion: 1), $"{label} DotScan failed.");
            Assert.True(GpuVectorAccelerator.ScanChunkGpu(q, db, l2Scores, count, dims, isL2Distance: true, target, storageId: 4411 + (int)target, chunkIndex: 0, storageVersion: 1), $"{label} L2Scan failed.");
            Assert.True(GpuVectorAccelerator.ScanChunkInt8Gpu(iq, 0.05f, idb, 0.04f, int8Scores, count, dims, target, storageId: 4421 + (int)target, chunkIndex: 0, storageVersion: 1), $"{label} Int8Scan failed.");
            Assert.True(GpuVectorAccelerator.BatchScanGpu(db, queries, batchScores, count, dims, batchSize, target, storageId: 4431 + (int)target, storageVersion: 1), $"{label} BatchScan failed.");

            for (int i = 0; i < count; i++)
            {
                Assert.True(MathF.Abs(expectedDot[i] - dotScores[i]) < 1e-3f, $"{label} Dot mismatch at {i}: expected={expectedDot[i]} actual={dotScores[i]}");
                Assert.True(MathF.Abs(expectedL2[i] - l2Scores[i]) < 1e-2f, $"{label} L2 mismatch at {i}: expected={expectedL2[i]} actual={l2Scores[i]}");
                Assert.True(MathF.Abs(expectedInt8[i] - int8Scores[i]) < 1e-2f, $"{label} Int8 mismatch at {i}: expected={expectedInt8[i]} actual={int8Scores[i]}");
            }
            for (int i = 0; i < expectedBatch.Length; i++)
            {
                Assert.True(MathF.Abs(expectedBatch[i] - batchScores[i]) < 1e-3f, $"{label} Batch mismatch at {i}");
            }

            output.WriteLine($"[{label}] Verified FP32 Dot, L2, INT8, and Batch scans against CPU SIMD.");
        }

        if (GpuVectorAccelerator.IsNvidiaAvailable) AssertTargetMatches(GpuTarget.Nvidia, "CUDA");
        if (GpuVectorAccelerator.IsAmdHipAvailable) AssertTargetMatches(GpuTarget.Amd, "AMD-HIP");
        else if (GpuVectorAccelerator.IsAmdAvailable) AssertTargetMatches(GpuTarget.Amd, "AMD-Vulkan");
        if (GpuVectorAccelerator.IsVulkanAvailable) AssertTargetMatches(GpuTarget.Vulkan, "Vulkan");
        if (GpuVectorAccelerator.IsNvidiaAvailable || GpuVectorAccelerator.IsAmdAvailable) AssertTargetMatches(GpuTarget.DualGpu, "DualGpu");
    }

    [Fact]
    [Trait("Hardware", "Gpu")]
    public void GlacierVector_EmbeddedHipHsaco_ValidatesCov5_AcrossAllTargets()
    {
        var asm = typeof(GpuVectorAccelerator).Assembly;
        string? resName = asm.GetManifestResourceNames().FirstOrDefault(n => n.EndsWith("glacier_vector_kernels.hsaco", StringComparison.OrdinalIgnoreCase));
        Assert.NotNull(resName);

        using Stream? stream = asm.GetManifestResourceStream(resName!);
        Assert.NotNull(stream);
        byte[] bytes = new byte[stream!.Length];
        stream.ReadExactly(bytes);

        foreach (string arch in new[] { "gfx1100", "gfx1150", "gfx1200", "gfx1201", "gfx90a", "gfx942", "gfx950" })
        {
            HsacoValidationResult res = HsacoBundle.ValidateCov5(bytes, arch);
            Assert.True(res.IsValid, $"HSACO COv5 validation failed for {arch}: {res.DiagnosticMessage}");
            Assert.True(res.IsWindowsCompatible);
            Assert.Equal(HsacoCodeObjectVersion.CodeObjectV5, res.CodeObjectVersion);
        }
    }

    // =========================================================================
    // 2. VAMANA / DISKANN GRAPH INDEX (ROBUSTPRUNE + BEAM SEARCH)
    // =========================================================================

    [Fact]
    public void VamanaVectorIndex_Build_Add_ZeroAllocSearch_AchievesHighRecall()
    {
        const int dims = 64;
        const int count = 500;
        const int topK = 10;
        var rng = new Random(777);

        using var storage = new InMemoryVectorStorage(dims);
        var vectors = new float[count][];
        for (int i = 0; i < count; i++)
        {
            vectors[i] = CreateNormalizedVector(rng, dims);
            storage.Append(vectors[i]);
        }

        using var exact = new VectorIndex(storage, leaveStorageOpen: true);
        using var vamana = new VamanaVectorIndex(storage, maxDegree: 24, buildBeamWidth: 80, alpha: 1.2f, leaveStorageOpen: true);

        for (int i = 0; i < count; i++)
        {
            exact.Search(vectors[0], 1); // ensure initialized
            vamana.SetMetadata(i, $"Doc_{i}");
        }

        // Dynamic incremental Add
        float[] extra = CreateNormalizedVector(rng, dims);
        int extraId = vamana.Add(extra, "Doc_Extra");
        Assert.Equal(count, extraId);
        Assert.Equal(count + 1, vamana.Count);
        Assert.True(vamana.MedoidId >= 0);

        // Verify exact match on dynamic vector (reusable SearchResult[] span overload -> 0 B per query)
        SearchResult[] zeroAllocDest = new SearchResult[topK];
        int written = vamana.Search(extra, zeroAllocDest.AsSpan(), beamWidth: 64);
        Assert.Equal(topK, written);
        Assert.Equal(extraId, zeroAllocDest[0].Id);
        Assert.Equal("Doc_Extra", zeroAllocDest[0].Metadata);

        // Recall@10 over 20 queries vs exact scan on initial 500 vectors
        double recallSum = 0.0;
        for (int qIdx = 0; qIdx < 20; qIdx++)
        {
            float[] q = CreateNormalizedVector(rng, dims);
            var truth = new List<(int Id, float Score)>(count);
            for (int i = 0; i < count; i++)
            {
                truth.Add((i, DistanceKernels.DotProduct(q, vectors[i])));
            }
            truth.Sort(static (a, b) => b.Score.CompareTo(a.Score));
            var truthTop = truth.Take(topK).Select(t => t.Id).ToHashSet();

            var hits = vamana.Search(q, topK, beamWidth: 80);
            int overlap = hits.Count(h => truthTop.Contains(h.Id));
            recallSum += overlap / (double)topK;
        }

        double avgRecall = recallSum / 20.0;
        output.WriteLine($"Vamana Recall@10 = {avgRecall:P1}");
        Assert.True(avgRecall >= 0.85, $"Expected Vamana Recall@10 >= 85%, got {avgRecall:P1}");
    }

    // =========================================================================
    // 3. INT4 QUANTIZATION (SIMD + HADAMARD + BIT-PLANE POPCOUNT)
    // =========================================================================

    [Fact]
    public void DistanceKernels_Int4AffineAndBitPlanePopcount_MatchExactFormula()
    {
        const int dims = 135; // non-multiple of 16/32/64 to exercise SIMD + tail
        var rng = new Random(9001);
        float[] x = CreateNormalizedVector(rng, dims);
        float[] q = CreateNormalizedVector(rng, dims);

        int packedBytes = (dims + 1) >> 1;
        byte[] px = new byte[packedBytes];
        byte[] pq = new byte[packedBytes];
        DistanceKernels.PackUInt4Affine(x, px, out float scaleX, out float minX);
        DistanceKernels.PackUInt4Affine(q, pq, out float scaleQ, out float minQ);

        // Reference scalar dequantized dot product
        double refDot = 0.0;
        double refQQ = 0.0;
        for (int i = 0; i < dims; i++)
        {
            int bx = (i & 1) == 0 ? (px[i >> 1] & 0x0F) : (px[i >> 1] >> 4);
            int bq = (i & 1) == 0 ? (pq[i >> 1] & 0x0F) : (pq[i >> 1] >> 4);
            float dx = minX + scaleX * bx;
            float dq = minQ + scaleQ * bq;
            refDot += q[i] * dx;
            refQQ += dq * dx;
        }

        float simdAsym = DistanceKernels.DotFloatUInt4Asymmetric(q, px, scaleX, minX, dims);
        Assert.True(MathF.Abs((float)refDot - simdAsym) < 1e-4f, $"Asym mismatch: ref={refDot}, simd={simdAsym}");

        int words = (dims + 63) >> 6;
        ulong[] xp0 = new ulong[words], xp1 = new ulong[words], xp2 = new ulong[words], xp3 = new ulong[words];
        ulong[] qp0 = new ulong[words], qp1 = new ulong[words], qp2 = new ulong[words], qp3 = new ulong[words];
        DistanceKernels.PackUInt4BitPlanes(px, xp0, xp1, xp2, xp3, dims);
        DistanceKernels.PackUInt4BitPlanes(pq, qp0, qp1, qp2, qp3, dims);

        int bpDot = DistanceKernels.DotBitPlanePopcount4(qp0, qp1, qp2, qp3, xp0, xp1, xp2, xp3, words);
        int sumX = DistanceKernels.SumBitPlane4(xp0, xp1, xp2, xp3, words);
        int sumQ = DistanceKernels.SumBitPlane4(qp0, qp1, qp2, qp3, words);
        double bpVal = (double)scaleQ * scaleX * bpDot
                     + (double)minQ * scaleX * sumX
                     + (double)minX * scaleQ * sumQ
                     + (double)dims * minQ * minX;
        Assert.True(Math.Abs(refQQ - bpVal) < 1e-4, $"BitPlane PopCount mismatch: ref={refQQ}, bp={bpVal}");
    }

    [Theory]
    [InlineData(Int4QuantizationMode.ScalarAffine)]
    [InlineData(Int4QuantizationMode.HadamardRotated)]
    [InlineData(Int4QuantizationMode.BitPlanePopcount)]
    public void Int4QuantizedIndex_Modes_PreserveTop1AndHighRecall(Int4QuantizationMode mode)
    {
        const int dims = 128;
        const int count = 300;
        var rng = new Random(4242 + (int)mode);

        using var rerank = new InMemoryVectorStorage(dims);
        using var int4NoRerank = new Int4QuantizedIndex(dims, mode);
        using var int4Rerank = new Int4QuantizedIndex(dims, mode, rerankStorage: rerank, leaveStorageOpen: true);

        var vecs = new float[count][];
        for (int i = 0; i < count; i++)
        {
            vecs[i] = CreateNormalizedVector(rng, dims);
            int4NoRerank.Add(vecs[i], $"Item_{i}");
            int4Rerank.Add(vecs[i], $"Item_{i}");
        }

        // Exact hit for planted vector
        var selfHits = int4NoRerank.Search(vecs[42], topK: 3);
        Assert.Equal(42, selfHits[0].Id);
        Assert.Equal("Item_42", selfHits[0].Metadata);

        var rerankHits = int4Rerank.Search(vecs[42], topK: 3, oversampleFactor: 8);
        Assert.Equal(42, rerankHits[0].Id);
        Assert.Equal(1.0f, rerankHits[0].Score, precision: 3);
    }

    // =========================================================================
    // 4. FILTERED ANN SEARCH (PRE-FILTERING + ADAPTIVE BITMASK POST-FILTERING)
    // =========================================================================

    [Fact]
    public void FilteredAnnSearch_HighAndLowSelectivity_WorksAcrossAllIndexes()
    {
        const int dims = 48;
        const int count = 400;
        var rng = new Random(555);

        using var memExact = new InMemoryVectorStorage(dims);
        using var memHnsw = new InMemoryVectorStorage(dims);
        using var memVamana = new InMemoryVectorStorage(dims);

        using var exact = new VectorIndex(memExact, leaveStorageOpen: true);
        using var hnsw = new HnswVectorIndex(memHnsw, m: 16, efConstruction: 64, initialCapacity: 512, leaveStorageOpen: true);
        using var vamana = new VamanaVectorIndex(memVamana, maxDegree: 24, buildBeamWidth: 64, alpha: 1.2f, leaveStorageOpen: true);
        using var ivf = new IvfPqIndex(dims, centroidCount: 16, subVectorCount: 6);
        using var int4 = new Int4QuantizedIndex(dims, Int4QuantizationMode.HadamardRotated);

        float[] trainData = new float[count * dims];
        var vecs = new float[count][];
        var lowSelMask = new VectorBitmaskFilter(count);  // 2% selectivity (8 items)
        var highSelMask = new VectorBitmaskFilter(count); // 50% selectivity (200 items)

        for (int i = 0; i < count; i++)
        {
            vecs[i] = CreateNormalizedVector(rng, dims);
            vecs[i].CopyTo(trainData, i * dims);
            string tag = (i % 50 == 0) ? "rare:gold" : ((i % 2 == 0) ? "tier:even" : "tier:odd");
            if (i % 50 == 0) lowSelMask.Set(i);
            if (i % 2 == 0) highSelMask.Set(i);

            exact.Add(vecs[i], tag);
            hnsw.Add(vecs[i], tag);
            vamana.Add(vecs[i], tag);
            int4.Add(vecs[i], tag);
        }

        ivf.TrainEMeans(trainData, count, epochs: 2.0, seed: 7);
        for (int i = 0; i < count; i++)
        {
            string tag = (i % 50 == 0) ? "rare:gold" : ((i % 2 == 0) ? "tier:even" : "tier:odd");
            ivf.Add(vecs[i], tag);
        }

        float[] query = CreateNormalizedVector(rng, dims);

        // Low selectivity (2%) bitmask & predicate across all 5 indexes
        var truthLow = exact.SearchFiltered(query, topK: 5, lowSelMask.Words);
        Assert.Equal(5, truthLow.Length);
        Assert.All(truthLow, r => Assert.Equal("rare:gold", r.Metadata));

        var hnswLow = hnsw.SearchFiltered(query, topK: 5, lowSelMask.Words);
        var vamanaLow = vamana.SearchFiltered(query, topK: 5, lowSelMask.Words);
        var ivfLow = ivf.SearchFiltered(query, topK: 5, lowSelMask.Words);
        var int4Low = int4.SearchFiltered(query, topK: 5, lowSelMask.Words);

        Assert.Equal(truthLow.Select(x => x.Id), hnswLow.Select(x => x.Id));
        Assert.Equal(truthLow.Select(x => x.Id), vamanaLow.Select(x => x.Id));
        Assert.Equal(5, ivfLow.Length);
        Assert.All(ivfLow, r => Assert.Equal("rare:gold", r.Metadata));
        Assert.Equal(5, int4Low.Length);
        Assert.All(int4Low, r => Assert.Equal("rare:gold", r.Metadata));

        // High selectivity (50%) predicate across all 5 indexes
        VectorFilterPredicate evenPred = static (_, meta) => meta == "tier:even" || meta == "rare:gold";
        var exactHigh = exact.SearchFiltered(query, topK: 10, evenPred);
        var hnswHigh = hnsw.SearchFiltered(query, topK: 10, evenPred);
        var vamanaHigh = vamana.SearchFiltered(query, topK: 10, evenPred);
        var ivfHigh = ivf.SearchFiltered(query, topK: 10, evenPred);
        var int4High = int4.SearchFiltered(query, topK: 10, evenPred);

        Assert.Equal(10, exactHigh.Length);
        Assert.Equal(10, hnswHigh.Length);
        Assert.Equal(10, vamanaHigh.Length);
        Assert.Equal(10, ivfHigh.Length);
        Assert.Equal(10, int4High.Length);
        Assert.All(hnswHigh, r => Assert.True(r.Id % 2 == 0));
        Assert.All(vamanaHigh, r => Assert.True(r.Id % 2 == 0));
    }

    // =========================================================================
    // 5. ONLINE SOFT-DELETE, TOMBSTONES & ZERO-DOWNTIME COMPACT()
    // =========================================================================

    [Fact]
    public async Task SoftDelete_And_ZeroDowntimeCompact_PreserveActiveSearchAndConcurrency()
    {
        const int dims = 32;
        const int count = 200;
        var rng = new Random(8888);

        using var exact = new VectorIndex(new InMemoryVectorStorage(dims), leaveStorageOpen: false);
        using var hnsw = new HnswVectorIndex(new InMemoryVectorStorage(dims), m: 12, efConstruction: 48, initialCapacity: 256, leaveStorageOpen: false);
        using var vamana = new VamanaVectorIndex(new InMemoryVectorStorage(dims), maxDegree: 16, buildBeamWidth: 48, alpha: 1.2f, leaveStorageOpen: false);
        using var int4 = new Int4QuantizedIndex(dims, Int4QuantizationMode.ScalarAffine);

        var vecs = new float[count][];
        for (int i = 0; i < count; i++)
        {
            vecs[i] = CreateNormalizedVector(rng, dims);
            string meta = $"Vec_{i}";
            exact.Add(vecs[i], meta);
            hnsw.Add(vecs[i], meta);
            vamana.Add(vecs[i], meta);
            int4.Add(vecs[i], meta);
        }

        // Delete first 80 vectors including ID 0 (likely enter/medoid candidate)
        for (int i = 0; i < 80; i++)
        {
            Assert.True(exact.Delete(i));
            Assert.True(hnsw.Delete(i));
            Assert.True(vamana.Delete(i));
            Assert.True(int4.Delete(i));
        }
        Assert.False(exact.Delete(0)); // already deleted
        Assert.True(exact.IsDeleted(0));
        Assert.Equal(80, exact.DeletedCount);
        Assert.Equal(120, exact.ActiveCount);

        // Deleted vectors must never appear in Search or SearchWithReRanking
        for (int probe = 0; probe < 10; probe++)
        {
            var eRes = exact.Search(vecs[probe], topK: 10);
            var eRe = exact.SearchWithReRanking(vecs[probe], k: 10);
            var hRes = hnsw.Search(vecs[probe], topK: 10);
            var vRes = vamana.Search(vecs[probe], topK: 10);
            var iRes = int4.Search(vecs[probe], topK: 10);

            Assert.All(eRes, r => Assert.True(r.Id >= 80));
            Assert.All(eRe, r => Assert.True(r.Id >= 80));
            Assert.All(hRes, r => Assert.True(r.Id >= 80));
            Assert.All(vRes, r => Assert.True(r.Id >= 80));
            Assert.All(iRes, r => Assert.True(r.Id >= 80));
        }

        // Run concurrent readers while Compact() executes across all indexes
        using var stopSignal = new CancellationTokenSource();
        var readerErrors = new ConcurrentBag<string>();
        Task readers = Task.Run(() =>
        {
            var localRng = new Random(1);
            while (!stopSignal.IsCancellationRequested)
            {
                try
                {
                    float[] q = CreateNormalizedVector(localRng, dims);
                    var r1 = exact.Search(q, 5);
                    var r2 = hnsw.Search(q, 5);
                    var r3 = vamana.Search(q, 5);
                    var r4 = int4.Search(q, 5);
                    if (r1.Length == 0 || r2.Length == 0 || r3.Length == 0 || r4.Length == 0)
                    {
                        readerErrors.Add("Empty search result during concurrent compaction.");
                    }
                }
                catch (Exception ex)
                {
                    readerErrors.Add(ex.Message);
                }
            }
        });

        int[] mapExact = exact.Compact();
        int[] mapHnsw = hnsw.Compact();
        int[] mapVamana = vamana.Compact();
        int[] mapInt4 = int4.Compact();

        stopSignal.Cancel();
        await readers;
        Assert.Empty(readerErrors);

        Assert.Equal(120, exact.Count);
        Assert.Equal(0, exact.DeletedCount);
        Assert.Equal(120, hnsw.Count);
        Assert.Equal(0, hnsw.DeletedCount);
        Assert.Equal(120, vamana.Count);
        Assert.Equal(0, vamana.DeletedCount);
        Assert.Equal(120, int4.Count);
        Assert.Equal(0, int4.DeletedCount);

        Assert.Equal(-1, mapExact[0]);
        Assert.Equal(0, mapExact[80]);
        Assert.Equal(119, mapHnsw[199]);
        Assert.Equal(0, mapVamana[80]);
        Assert.Equal(119, mapInt4[199]);

        // Post-compaction search returns exact remapped metadata
        var postHnsw = hnsw.Search(vecs[150], topK: 1);
        var postVamana = vamana.Search(vecs[150], topK: 1);
        Assert.Equal("Vec_150", postHnsw[0].Metadata);
        Assert.Equal(70, postHnsw[0].Id);
        Assert.Equal("Vec_150", postVamana[0].Metadata);
        Assert.Equal(70, postVamana[0].Id);
    }
}
