using System;
using System.Collections.Generic;
using System.Linq;
using Glacier.Vector.Compute;
using Glacier.Vector.Core;
using Glacier.Vector.Index;
using Glacier.Vector.Storage;
using Xunit;

namespace Glacier.Vector.Tests;

public class CsvSvdMipsIndexTests
{
    [Fact]
    public void Float32ToFloat16Ceil_AlwaysBoundsFromAbove()
    {
        float[] edgeValues =
        [
            0f, -0f, 1e-8f, 1e-5f, 5.9604645e-8f, 6.1035156e-5f,
            0.000123456f, 0.33333334f, 1.0001f, 3.1415927f, 65504f, 70000f,
            -1e-7f, -0.33333334f, -10.123f, -65504f, -70000f
        ];

        foreach (float v in edgeValues)
        {
            Half h = CsvSvdMipsIndex.Float32ToFloat16Ceil(v);
            float decoded = (float)h;
            Assert.True(decoded >= v, $"Ceil invariant violated for {v}: decoded {decoded} < {v}");
        }

        var rng = new Random(42);
        for (int i = 0; i < 5000; i++)
        {
            float v = (float)((rng.NextDouble() * 2.0 - 1.0) * Math.Pow(10.0, rng.Next(-7, 5)));
            Half h = CsvSvdMipsIndex.Float32ToFloat16Ceil(v);
            float decoded = (float)h;
            Assert.True(decoded >= v, $"Ceil invariant violated for random {v}: decoded {decoded} < {v}");
        }

        Assert.Equal(Half.PositiveInfinity, CsvSvdMipsIndex.Float32ToFloat16Ceil(float.PositiveInfinity));
        Assert.Equal(Half.PositiveInfinity, CsvSvdMipsIndex.Float32ToFloat16Ceil(65530f));
        Assert.Equal(Half.PositiveInfinity, CsvSvdMipsIndex.Float32ToFloat16Ceil(float.NaN));
    }

    [Fact]
    public void ExactTopKRecall_StructuredClusteredEmbeddings_HighPruningNoFallback()
    {
        const int dims = 128;
        const int count = 12_000;
        const int latentRank = 16;
        const int numClusters = 64;

        using var storage = CreateStructuredStorage(count, dims, latentRank, numClusters, noiseScale: 0.02f, seed: 2026, out float[,] bases, out float[,] centers);
        using var index = new CsvSvdMipsIndex(storage, rank: 24, clusterCount: 64, initialCandidateCount: 512, svdPowerIterations: 2, kmeansIterations: 5);
        using var brute = new VectorIndex(storage, leaveStorageOpen: true);

        var rng = new Random(777);
        int[] ks = [1, 10, 32];
        double totalPruning = 0;
        int totalQueries = 0;

        foreach (int k in ks)
        {
            for (int qIdx = 0; qIdx < 8; qIdx++)
            {
                float[] query = CreateStructuredQuery(dims, latentRank, numClusters, bases, centers, rng, noiseScale: 0.03f);
                var expected = brute.Search(query, topK: k, target: GpuTarget.Cpu);
                var actual = index.Search(query, topK: k, out var stats);

                Assert.True(stats.CertifiedExact);
                Assert.False(stats.UsedFullScanFallback);
                Assert.True(stats.MaxUnselectedUpperBound <= stats.KthExactScore,
                    $"UB certification failed: maxUnsel={stats.MaxUnselectedUpperBound} > kth={stats.KthExactScore}");

                AssertExactTopKMatch(expected, actual);
                totalPruning += stats.PruningRatio;
                totalQueries++;
            }
        }

        double avgPruning = totalPruning / totalQueries;
        Assert.True(avgPruning >= 0.70, $"Expected high branch-and-bound pruning ratio (>=0.70), got {avgPruning:P2}");
    }

    [Fact]
    public void ExactTopKRecall_AdversarialInSubspaceQuery_ExactWithoutFalseNegatives()
    {
        const int dims = 96;
        const int count = 6_000;
        const int latentRank = 20;
        const int numClusters = 48;

        using var storage = CreateStructuredStorage(count, dims, latentRank, numClusters, noiseScale: 0.04f, seed: 909, out float[,] bases, out _);
        using var index = new CsvSvdMipsIndex(storage, rank: 16, clusterCount: 48, initialCandidateCount: 256);
        using var brute = new VectorIndex(storage, leaveStorageOpen: true);

        var rng = new Random(333);
        for (int qIdx = 0; qIdx < 12; qIdx++)
        {
            // Query strictly inside the latent subspace (small perpendicular component)
            float[] query = new float[dims];
            for (int r = 0; r < latentRank; r++)
            {
                float coeff = (float)(rng.NextDouble() * 2.0 - 1.0);
                for (int d = 0; d < dims; d++)
                    query[d] += coeff * bases[r, d];
            }

            var expected = brute.Search(query, topK: 10, target: GpuTarget.Cpu);
            var actual = index.Search(query, topK: 10, out var stats);

            Assert.True(stats.CertifiedExact);
            AssertExactTopKMatch(expected, actual);
        }
    }

    [Fact]
    public void ExactTopKRecall_IsotropicUnclusteredVectors_GuaranteedFallbackExact()
    {
        const int dims = 64;
        const int count = 4_000;
        using var storage = new InMemoryVectorStorage(dims);
        var rng = new Random(555);
        float[] vec = new float[dims];
        for (int i = 0; i < count; i++)
        {
            for (int d = 0; d < dims; d++)
                vec[d] = (float)(rng.NextDouble() * 2.0 - 1.0);
            storage.Append(vec);
        }

        using var index = new CsvSvdMipsIndex(storage, rank: 16, clusterCount: 32, initialCandidateCount: 128);
        using var brute = new VectorIndex(storage, leaveStorageOpen: true);

        for (int qIdx = 0; qIdx < 10; qIdx++)
        {
            float[] query = new float[dims];
            for (int d = 0; d < dims; d++)
                query[d] = (float)(rng.NextDouble() * 2.0 - 1.0);

            var expected = brute.Search(query, topK: 10, target: GpuTarget.Cpu);
            var actual = index.Search(query, topK: 10, out var stats);

            Assert.True(stats.CertifiedExact);
            AssertExactTopKMatch(expected, actual);
        }
    }

    [Fact]
    public void SpanSearch_MetadataAndGuards_BehaveCorrectly()
    {
        const int dims = 32;
        using var emptyStorage = new InMemoryVectorStorage(dims);
        using var emptyIndex = new CsvSvdMipsIndex(emptyStorage, rank: 8, clusterCount: 4, initialCandidateCount: 16);
        Assert.Empty(emptyIndex.Search(new float[dims], 5));

        using var storage = new InMemoryVectorStorage(dims);
        var rng = new Random(123);
        float[] v = new float[dims];
        for (int i = 0; i < 64; i++)
        {
            for (int d = 0; d < dims; d++) v[d] = (float)(rng.NextDouble() - 0.5);
            storage.Append(v);
        }

        using var index = new CsvSvdMipsIndex(storage, rank: 8, clusterCount: 8, initialCandidateCount: 16);
        index.SetMetadata(0, "first-doc");
        Assert.Throws<ArgumentException>(() => index.Search(new float[dims - 1], 5));

        Span<SearchResult> dest = new SearchResult[5];
        int written = index.Search(storage.GetVector(0), dest, out var stats);
        Assert.Equal(5, written);
        Assert.True(stats.CertifiedExact);
        Assert.Equal(0, dest[0].Id);
        Assert.Equal("first-doc", dest[0].Metadata);

        index.Dispose();
        Assert.Throws<ObjectDisposedException>(() => index.Search(new float[dims], 5));
    }

    private static void AssertExactTopKMatch(SearchResult[] expected, SearchResult[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.Equal(expected[i].Id, actual[i].Id);
            Assert.True(MathF.Abs(expected[i].Score - actual[i].Score) <= 1e-3f,
                $"Score mismatch at rank {i}: expected {expected[i].Score} (id={expected[i].Id}), actual {actual[i].Score} (id={actual[i].Id})");
        }
    }

    private static InMemoryVectorStorage CreateStructuredStorage(
        int count, int dims, int latentRank, int numClusters, float noiseScale, int seed,
        out float[,] bases, out float[,] centers)
    {
        var rng = new Random(seed);
        bases = new float[latentRank, dims];
        for (int r = 0; r < latentRank; r++)
        {
            double norm = 0;
            for (int d = 0; d < dims; d++)
            {
                double x = rng.NextDouble() * 2.0 - 1.0;
                bases[r, d] = (float)x;
                norm += x * x;
            }
            float inv = (float)(1.0 / Math.Sqrt(norm));
            for (int d = 0; d < dims; d++) bases[r, d] *= inv;
        }

        centers = new float[numClusters, dims];
        for (int c = 0; c < numClusters; c++)
        {
            double norm = 0;
            for (int d = 0; d < dims; d++)
            {
                double x = rng.NextDouble() * 2.0 - 1.0;
                centers[c, d] = (float)x;
                norm += x * x;
            }
            float inv = (float)(1.0 / Math.Sqrt(norm));
            for (int d = 0; d < dims; d++) centers[c, d] *= inv * 0.65f;
        }

        var storage = new InMemoryVectorStorage(dims);
        float[] vec = new float[dims];
        for (int i = 0; i < count; i++)
        {
            int c = i % numClusters;
            for (int d = 0; d < dims; d++) vec[d] = centers[c, d];

            for (int r = 0; r < latentRank; r++)
            {
                float w = (float)((rng.NextDouble() * 2.0 - 1.0) * (1.2 / Math.Sqrt(latentRank)));
                for (int d = 0; d < dims; d++) vec[d] += w * bases[r, d];
            }

            for (int d = 0; d < dims; d++)
                vec[d] += (float)((rng.NextDouble() * 2.0 - 1.0) * noiseScale);

            storage.Append(vec);
        }

        return storage;
    }

    private static float[] CreateStructuredQuery(
        int dims, int latentRank, int numClusters, float[,] bases, float[,] centers, Random rng, float noiseScale)
    {
        float[] q = new float[dims];
        int c = rng.Next(numClusters);
        for (int d = 0; d < dims; d++) q[d] = centers[c, d] * 1.5f;

        for (int r = 0; r < latentRank; r++)
        {
            float w = (float)((rng.NextDouble() * 2.0 - 1.0) * (1.4 / Math.Sqrt(latentRank)));
            for (int d = 0; d < dims; d++) q[d] += w * bases[r, d];
        }

        for (int d = 0; d < dims; d++)
            q[d] += (float)((rng.NextDouble() * 2.0 - 1.0) * noiseScale);

        return q;
    }
}
