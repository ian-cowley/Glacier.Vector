namespace Glacier.Vector.Tests;

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Glacier.Vector.Clustering;
using Glacier.Vector.Compute;
using Glacier.Vector.Core;
using Glacier.Vector.Index;
using Glacier.Vector.Storage;
using Xunit;

public class EMeansClustererTests
{
    [Fact]
    public void ScalingLaws_MatchTable2FormulasAndMonotonicBounds()
    {
        // Table 2: B = 0.035 * k^0.13 * n^0.88 * T^0.81
        int b100k = EMeansClusterer.ComputeOptimalBatchSize(vectorCount: 100_000, clusterCount: 512, epochs: 2.0);
        double expectedB = 0.035 * Math.Pow(512, 0.13) * Math.Pow(100_000, 0.88) * Math.Pow(2.0, 0.81);
        Assert.InRange(b100k, (int)Math.Floor(expectedB) - 1, (int)Math.Ceiling(expectedB) + 1);

        // Large-scale regime (n > 2M uses c_B = 0.0044)
        int b3m = EMeansClusterer.ComputeOptimalBatchSize(vectorCount: 3_000_000, clusterCount: 4096, epochs: 2.0);
        double expectedB3m = 0.0044 * Math.Pow(4096, 0.13) * Math.Pow(3_000_000, 0.88) * Math.Pow(2.0, 0.81);
        Assert.InRange(b3m, (int)Math.Floor(expectedB3m) - 2, (int)Math.Ceiling(expectedB3m) + 2);

        // Table 2: alpha_0 = min(0.824 * k^-0.46 * B^0.90 * n^-0.45 * T^-0.11, 1.0)
        float alpha0 = EMeansClusterer.ComputeInitialAlpha(100_000, 512, b100k, 2.0);
        double expectedAlpha = Math.Clamp(0.824 * Math.Pow(512, -0.46) * Math.Pow(b100k, 0.90) * Math.Pow(100_000, -0.45) * Math.Pow(2.0, -0.11), 0.05, 1.0);
        Assert.True(Math.Abs(alpha0 - expectedAlpha) < 1e-4);

        // Cosine schedule decays monotonically from alpha0 to 0.1 * alpha0
        float aStart = EMeansClusterer.ComputeCosineAlpha(alpha0, step: 0, totalSteps: 50, minFactor: 0.1f);
        float aMid = EMeansClusterer.ComputeCosineAlpha(alpha0, step: 25, totalSteps: 50, minFactor: 0.1f);
        float aEnd = EMeansClusterer.ComputeCosineAlpha(alpha0, step: 49, totalSteps: 50, minFactor: 0.1f);
        Assert.True(MathF.Abs(aStart - alpha0) < 1e-5f);
        Assert.True(aStart > aMid && aMid > aEnd);
        Assert.True(MathF.Abs(aEnd - alpha0 * 0.1f) < 1e-4f);
    }

    [Fact]
    public void Fit_StructuredSkewedAndSortedData_ZeroDeadClustersAndBeatsLloyd20()
    {
        const int n = 16_000;
        const int d = 128;
        const int k = 128;

        // 1) Realistic shuffled Zipf-skewed embeddings: e-means beats Lloyd(20) MSE with 0 dead clusters
        float[] data = GenerateStructuredEmbeddings(n, d, trueClusters: k, sorted: false, seed: 101);
        EMeansResult em = EMeansClusterer.Fit(data, n, d, k, new EMeansOptions { Epochs = 2.0, Seed = 1337 });
        Assert.False(em.UsedSmallDatasetFallback);
        Assert.Equal(k * d, em.Centroids.Length);
        Assert.True(em.StepsExecuted >= 2);

        (double emMse, int emDead) = EvaluateCentroids(data, n, d, em.Centroids, k);
        float[] lloyd20 = RunReferenceLloyds(data, n, d, k, iterations: 20);
        (double lloydMse, _) = EvaluateCentroids(data, n, d, lloyd20, k);

        Assert.Equal(0, emDead);
        Assert.True(emMse < lloydMse,
            $"Expected e-means MSE ({emMse:F5}) < Lloyd(20) MSE ({lloydMse:F5}) on skewed structured embeddings.");

        // 2) Order-invariance on cluster-sorted input: Fisher-Yates shuffling preserves 0 dead clusters
        //    and matches shuffled-input MSE within tight tolerance (unlike order-sensitive strided init).
        float[] sortedData = GenerateStructuredEmbeddings(n, d, trueClusters: k, sorted: true, seed: 101);
        EMeansResult emSorted = EMeansClusterer.Fit(sortedData, n, d, k, new EMeansOptions { Epochs = 2.0, Seed = 1337 });
        (double emSortedMse, int emSortedDead) = EvaluateCentroids(sortedData, n, d, emSorted.Centroids, k);
        Assert.Equal(0, emSortedDead);
        Assert.True(Math.Abs(emSortedMse - emMse) <= 0.025,
            $"Expected e-means to be order-invariant: sorted MSE ({emSortedMse:F5}) vs unsorted MSE ({emMse:F5}).");
    }

    [Fact]
    public void Fit_IsDeterministicWithSameSeed()
    {
        const int n = 4096;
        const int d = 64;
        const int k = 32;
        float[] data = GenerateStructuredEmbeddings(n, d, trueClusters: k, sorted: false, seed: 7);

        var r1 = EMeansClusterer.Fit(data, n, d, k, new EMeansOptions { Epochs = 2.0, Seed = 4242 });
        var r2 = EMeansClusterer.Fit(data, n, d, k, new EMeansOptions { Epochs = 2.0, Seed = 4242 });

        Assert.Equal(r1.StepsExecuted, r2.StepsExecuted);
        Assert.Equal(r1.DeadClusterRevivals, r2.DeadClusterRevivals);
        Assert.Equal(r1.Centroids.Length, r2.Centroids.Length);
        for (int i = 0; i < r1.Centroids.Length; i++)
        {
            Assert.Equal(r1.Centroids[i], r2.Centroids[i]);
        }
    }

    [Fact]
    public void Fit_StreamingStorageParity_MultiChunkMmfAndPaged()
    {
        const int n = 2048;
        const int d = 64;
        const int k = 32;
        float[] data = GenerateStructuredEmbeddings(n, d, trueClusters: k, sorted: false, seed: 55);

        EMeansResult memResult = EMeansClusterer.Fit(data, n, d, k, new EMeansOptions { Epochs = 2.0, Seed = 999 });
        (double memMse, int memDead) = EvaluateCentroids(data, n, d, memResult.Centroids, k);
        Assert.Equal(0, memDead);

        // Multi-chunk InMemoryVectorStorage (forces non-single-chunk streaming path)
        using var multiChunk = new InMemoryVectorStorage(d, vectorsPerChunk: 512);
        for (int i = 0; i < n; i++) multiChunk.Append(data.AsSpan(i * d, d));
        Assert.True(multiChunk.ChunkCount > 1);

        EMeansResult chunkResult = EMeansClusterer.Fit(multiChunk, k, new EMeansOptions { Epochs = 2.0, Seed = 999 });
        (double chunkMse, int chunkDead) = EvaluateCentroids(data, n, d, chunkResult.Centroids, k);
        Assert.Equal(0, chunkDead);
        Assert.True(Math.Abs(chunkMse - memMse) < 1e-4, $"Multi-chunk streaming MSE ({chunkMse:F5}) diverged from contiguous ({memMse:F5}).");

        // Disk-backed MmfVectorStorage and PagedVectorStorage
        string tempDir = Path.Combine(Path.GetTempPath(), $"glacier_emeans_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            string mmfPath = Path.Combine(tempDir, "vecs.mmf");
            using (var mmf = new MmfVectorStorage(mmfPath, d))
            {
                for (int i = 0; i < n; i++) mmf.Append(data.AsSpan(i * d, d));
                EMeansResult mmfResult = EMeansClusterer.Fit(mmf, k, new EMeansOptions { Epochs = 2.0, Seed = 999 });
                (double mmfMse, int mmfDead) = EvaluateCentroids(data, n, d, mmfResult.Centroids, k);
                Assert.Equal(0, mmfDead);
                Assert.True(Math.Abs(mmfMse - memMse) < 1e-4);

                using var ivf = new IvfPqIndex(d, centroidCount: k, subVectorCount: 8);
                EMeansResult ivfRes = ivf.TrainEMeans(mmf, epochs: 2.0, seed: 999);
                Assert.True(ivf.IsTrained);
                Assert.Equal(k, ivfRes.ClusterCount);
                for (int i = 0; i < 200; i++) ivf.Add(data.AsSpan(i * d, d), $"mmf_{i}");
                var hits = ivf.Search(data.AsSpan(0, d), topK: 5, nprobe: 8);
                Assert.Contains(hits, r => r.Id == 0);
            }

            string pagedPath = Path.Combine(tempDir, "vecs.paged");
            using (var paged = new PagedVectorStorage(pagedPath, d, maxMemoryBytes: 64 * 1024))
            {
                for (int i = 0; i < n; i++) paged.Append(data.AsSpan(i * d, d));
                EMeansResult pagedResult = EMeansClusterer.Fit(paged, k, new EMeansOptions { Epochs = 2.0, Seed = 999 });
                (double pagedMse, int pagedDead) = EvaluateCentroids(data, n, d, pagedResult.Centroids, k);
                Assert.Equal(0, pagedDead);
                Assert.True(Math.Abs(pagedMse - memMse) < 1e-4);
            }
        }
        finally
        {
            try { Directory.Delete(tempDir, recursive: true); } catch { }
        }
    }

    [Fact]
    public void StatefulUpdateBatch_ConvergesOnStreamingMiniBatches()
    {
        const int d = 32;
        const int k = 8;
        const int totalVecs = 1600;
        const int batchSize = 200;
        float[] data = GenerateStructuredEmbeddings(totalVecs, d, trueClusters: k, sorted: false, seed: 314);

        var clusterer = new EMeansClusterer(d, k, seed: 1337);
        Assert.False(clusterer.IsInitialized);

        int totalSteps = (totalVecs / batchSize) * 2;
        int step = 0;
        for (int epoch = 0; epoch < 2; epoch++)
        {
            for (int offset = 0; offset < totalVecs; offset += batchSize)
            {
                float alpha = EMeansClusterer.ComputeCosineAlpha(0.4f, step, totalSteps);
                clusterer.UpdateBatch(data.AsSpan(offset * d, batchSize * d), batchSize, alpha, allowDeadClusterRevival: step % 3 == 0);
                step++;
            }
        }

        Assert.True(clusterer.IsInitialized);
        Assert.Equal(totalSteps, clusterer.StepsExecuted);

        float[] copied = new float[k * d];
        clusterer.CopyCentroidsTo(copied);
        (_, int dead) = EvaluateCentroids(data, totalVecs, d, copied, k);
        Assert.Equal(0, dead);

        int nearest = clusterer.AssignNearest(data.AsSpan(0, d));
        Assert.InRange(nearest, 0, k - 1);
    }

    [Fact]
    public void IvfPqIndex_TrainEMeans_MultiSeedRecallParityVsLloyds()
    {
        const int n = 4000;
        const int d = 64;
        const int k = 32;
        const int nprobe = 8;
        const int topK = 10;
        const int numQueries = 40;

        int[] seeds = [11, 42, 777];
        double totalLloydRecall = 0;
        double totalEMeansRecall = 0;

        foreach (int seed in seeds)
        {
            float[] data = GenerateStructuredEmbeddings(n, d, trueClusters: k, sorted: false, seed: seed);

            using var ivfLloyd = new IvfPqIndex(d, centroidCount: k, subVectorCount: 8);
            ivfLloyd.Train(data, n, iterations: 5);
            for (int i = 0; i < n; i++) ivfLloyd.Add(data.AsSpan(i * d, d));

            using var ivfEMeans = new IvfPqIndex(d, centroidCount: k, subVectorCount: 8);
            EMeansResult trainRes = ivfEMeans.TrainEMeans(data, n, epochs: 2.0, seed: seed);
            Assert.True(ivfEMeans.IsTrained);
            Assert.Equal(k, trainRes.ClusterCount);
            for (int i = 0; i < n; i++) ivfEMeans.Add(data.AsSpan(i * d, d));

            totalLloydRecall += MeasureIvfRecall(ivfLloyd, data, n, d, numQueries, topK, nprobe, seed + 1000);
            totalEMeansRecall += MeasureIvfRecall(ivfEMeans, data, n, d, numQueries, topK, nprobe, seed + 1000);
        }

        double avgLloyd = totalLloydRecall / seeds.Length;
        double avgEMeans = totalEMeansRecall / seeds.Length;
        Assert.True(avgEMeans >= avgLloyd - 0.015,
            $"Expected multi-seed e-means Recall@10 ({avgEMeans:P2}) within >= -1.5% of Lloyd(5) ({avgLloyd:P2}).");
    }

    [Fact]
    public void CsvSvdMipsIndex_SkewedData_ExactRecallAndZeroDeadZeroNormCentroids()
    {
        const int d = 96;

        // 1) Populated residual slice (routes through EMeansClusterer)
        {
            const int n = 6000;
            const int k = 64;
            float[] data = GenerateStructuredEmbeddings(n, d, trueClusters: k, sorted: false, seed: 2026);
            using var storage = new InMemoryVectorStorage(d);
            for (int i = 0; i < n; i++) storage.Append(data.AsSpan(i * d, d));

            using var idx = new CsvSvdMipsIndex(storage, rank: 16, clusterCount: k, initialCandidateCount: 256, svdPowerIterations: 2, kmeansIterations: 5);
            using var brute = new VectorIndex(storage, leaveStorageOpen: true);

            AssertNoZeroNormCentroids(idx);

            var rng = new Random(88);
            for (int q = 0; q < 10; q++)
            {
                int src = rng.Next(n);
                var expected = brute.Search(data.AsSpan(src * d, d), 10, target: GpuTarget.Cpu);
                var actual = idx.Search(data.AsSpan(src * d, d), 10, out var stats);
                Assert.True(stats.CertifiedExact);
                Assert.Equal(expected.Length, actual.Length);
                for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i].Id, actual[i].Id);
            }
        }

        // 2) Small residual slice (sampleCount < 4 * k -> fallback path with revival, no zero-centroid bug)
        {
            const int n = 120;
            const int k = 48;
            float[] data = GenerateStructuredEmbeddings(n, d, trueClusters: 16, sorted: true, seed: 404);
            using var storage = new InMemoryVectorStorage(d);
            for (int i = 0; i < n; i++) storage.Append(data.AsSpan(i * d, d));

            using var idx = new CsvSvdMipsIndex(storage, rank: 8, clusterCount: k, initialCandidateCount: 64, svdPowerIterations: 2, kmeansIterations: 5);
            using var brute = new VectorIndex(storage, leaveStorageOpen: true);

            AssertNoZeroNormCentroids(idx);

            var expected = brute.Search(data.AsSpan(0, d), 5, target: GpuTarget.Cpu);
            var actual = idx.Search(data.AsSpan(0, d), 5, out var stats);
            Assert.True(stats.CertifiedExact);
            for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i].Id, actual[i].Id);
        }
    }

    [Fact]
    public void EdgeCases_K1_NLessThanK_IdenticalVectors_AndNaNInfGuards()
    {
        // K == 1 -> exact arithmetic mean
        float[] twoVecs = [1f, 3f, 5f, 7f, 3f, 5f, 7f, 9f];
        EMeansResult k1 = EMeansClusterer.Fit(twoVecs, vectorCount: 2, dimensions: 4, clusterCount: 1);
        Assert.Equal([2f, 4f, 6f, 8f], k1.Centroids);

        // N < K -> valid finite perturbed centroids, small-dataset fallback
        float[] tiny = [1f, 0f, 0f, 0f, 0f, 1f, 0f, 0f];
        EMeansResult nLtK = EMeansClusterer.Fit(tiny, vectorCount: 2, dimensions: 4, clusterCount: 6);
        Assert.True(nLtK.UsedSmallDatasetFallback);
        Assert.All(nLtK.Centroids, v => Assert.True(float.IsFinite(v)));

        // All-identical vectors -> no div-by-zero or NaN
        float[] identical = new float[600 * 16];
        Array.Fill(identical, 0.5f);
        EMeansResult identRes = EMeansClusterer.Fit(identical, 600, 16, 8);
        Assert.All(identRes.Centroids, v => Assert.True(float.IsFinite(v)));

        // Finalization pass option executes cleanly
        float[] small = GenerateStructuredEmbeddings(512, 16, trueClusters: 8, sorted: false, seed: 5);
        EMeansResult finRes = EMeansClusterer.Fit(small, 512, 16, 8, new EMeansOptions { Epochs = 2.0, UseFinalizationPass = true });
        Assert.All(finRes.Centroids, v => Assert.True(float.IsFinite(v)));

        // NaN and Infinity guards
        float[] withNaN = [1f, float.NaN, 3f, 4f, 5f, 6f, 7f, 8f];
        Assert.Throws<ArgumentException>(() => EMeansClusterer.Fit(withNaN, 2, 4, 2));

        float[] withInf = [1f, float.PositiveInfinity, 3f, 4f, 5f, 6f, 7f, 8f];
        Assert.Throws<ArgumentException>(() => EMeansClusterer.Fit(withInf, 2, 4, 2));

        // Invalid dimensions / counts / options
        Assert.Throws<ArgumentOutOfRangeException>(() => EMeansClusterer.Fit(twoVecs, 0, 4, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => EMeansClusterer.Fit(twoVecs, 2, 0, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => EMeansClusterer.Fit(twoVecs, 2, 4, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => EMeansClusterer.Fit(twoVecs, 2, 4, 1, new EMeansOptions { Epochs = 0 }));
        Assert.Throws<ArgumentException>(() => EMeansClusterer.Fit(twoVecs.AsSpan(0, 5), 2, 4, 1));
    }

    private static void AssertNoZeroNormCentroids(CsvSvdMipsIndex idx)
    {
        ReadOnlySpan<Half> cF16 = idx.CentroidsF16;
        int d = idx.Dimensions;
        int zeroCentroids = 0;
        for (int c = 0; c < idx.ClusterCount; c++)
        {
            double normSq = 0.0;
            int off = c * d;
            for (int j = 0; j < d; j++)
            {
                float v = (float)cF16[off + j];
                normSq += (double)v * v;
            }
            if (normSq == 0.0) zeroCentroids++;
        }
        Assert.Equal(0, zeroCentroids);
    }

    private static float[] GenerateStructuredEmbeddings(int n, int d, int trueClusters, bool sorted, int seed)
    {
        var rng = new Random(seed);
        int latentRank = Math.Min(24, Math.Max(4, d / 4));

        float[] bases = new float[latentRank * d];
        for (int r = 0; r < latentRank; r++)
        {
            double norm = 0;
            for (int j = 0; j < d; j++) { float v = (float)(rng.NextDouble() * 2 - 1); bases[r * d + j] = v; norm += v * v; }
            float inv = (float)(1.0 / Math.Sqrt(norm));
            for (int j = 0; j < d; j++) bases[r * d + j] *= inv;
        }

        float[] centers = new float[trueClusters * d];
        for (int c = 0; c < trueClusters; c++)
        {
            double norm = 0;
            for (int j = 0; j < d; j++) { float v = (float)(rng.NextDouble() * 2 - 1); centers[c * d + j] = v; norm += v * v; }
            float inv = (float)(1.0 / Math.Sqrt(norm)) * 0.75f;
            for (int j = 0; j < d; j++) centers[c * d + j] *= inv;
        }

        double[] cdf = new double[trueClusters];
        double totalW = 0;
        for (int c = 0; c < trueClusters; c++) { totalW += 1.0 / Math.Pow(c + 5.0, 0.85); cdf[c] = totalW; }
        for (int c = 0; c < trueClusters; c++) cdf[c] /= totalW;

        int[] assign = new int[n];
        for (int i = 0; i < n; i++)
        {
            int c = Array.BinarySearch(cdf, rng.NextDouble());
            if (c < 0) c = ~c;
            if (c >= trueClusters) c = trueClusters - 1;
            assign[i] = c;
        }
        if (sorted) Array.Sort(assign);

        float[] data = new float[n * d];
        for (int i = 0; i < n; i++)
        {
            int c = assign[i];
            int off = i * d;
            Array.Copy(centers, c * d, data, off, d);
            for (int r = 0; r < latentRank; r++)
            {
                float w = (float)((rng.NextDouble() * 2.0 - 1.0) * (0.45 / Math.Sqrt(latentRank)));
                int bOff = r * d;
                for (int j = 0; j < d; j++) data[off + j] += w * bases[bOff + j];
            }
            for (int j = 0; j < d; j++) data[off + j] += (float)((rng.NextDouble() * 2.0 - 1.0) * 0.025);
        }
        return data;
    }

    private static float[] RunReferenceLloyds(float[] data, int n, int d, int k, int iterations)
    {
        float[] centroids = new float[k * d];
        int step = Math.Max(1, n / k);
        for (int c = 0; c < k; c++)
            Array.Copy(data, ((int)(((long)c * step) % n)) * d, centroids, c * d, d);

        float[] sums = new float[k * d];
        int[] counts = new int[k];

        for (int iter = 0; iter < iterations; iter++)
        {
            Array.Clear(sums);
            Array.Clear(counts);
            for (int i = 0; i < n; i++)
            {
                ReadOnlySpan<float> vec = data.AsSpan(i * d, d);
                int bestK = 0;
                float bestD = float.MaxValue;
                for (int c = 0; c < k; c++)
                {
                    float dist = DistanceKernels.L2DistanceSquared(vec, centroids.AsSpan(c * d, d));
                    if (dist < bestD) { bestD = dist; bestK = c; }
                }
                counts[bestK]++;
                int off = bestK * d;
                for (int j = 0; j < d; j++) sums[off + j] += vec[j];
            }

            for (int c = 0; c < k; c++)
            {
                if (counts[c] > 0)
                {
                    float inv = 1.0f / counts[c];
                    int off = c * d;
                    for (int j = 0; j < d; j++) centroids[off + j] = sums[off + j] * inv;
                }
            }
        }
        return centroids;
    }

    private static (double mse, int deadClusters) EvaluateCentroids(float[] data, int n, int d, float[] centroids, int k)
    {
        int[] counts = new int[k];
        double totalSse = 0.0;
        for (int i = 0; i < n; i++)
        {
            ReadOnlySpan<float> vec = data.AsSpan(i * d, d);
            int bestK = 0;
            float bestD = float.MaxValue;
            for (int c = 0; c < k; c++)
            {
                float dist = DistanceKernels.L2DistanceSquared(vec, centroids.AsSpan(c * d, d));
                if (dist < bestD) { bestD = dist; bestK = c; }
            }
            totalSse += bestD;
            counts[bestK]++;
        }

        int dead = 0;
        for (int c = 0; c < k; c++) if (counts[c] == 0) dead++;
        return (totalSse / n, dead);
    }

    private static double MeasureIvfRecall(IvfPqIndex ivf, float[] data, int n, int d, int queries, int topK, int nprobe, int seed)
    {
        var rng = new Random(seed);
        int hits = 0;
        float[] q = new float[d];
        for (int qi = 0; qi < queries; qi++)
        {
            int src = rng.Next(n);
            for (int j = 0; j < d; j++) q[j] = data[src * d + j] + (float)((rng.NextDouble() - 0.5) * 0.04);

            var exact = new (int id, float dist)[n];
            for (int i = 0; i < n; i++)
                exact[i] = (i, DistanceKernels.L2DistanceSquared(q, data.AsSpan(i * d, d)));
            Array.Sort(exact, (a, b) => a.dist.CompareTo(b.dist));

            var gt = new HashSet<int>();
            for (int i = 0; i < topK; i++) gt.Add(exact[i].id);

            var approx = ivf.Search(q, topK, nprobe);
            foreach (var r in approx) if (gt.Contains(r.Id)) hits++;
        }
        return hits / (double)(queries * topK);
    }
}
