namespace Glacier.Vector.Benchmarks;

using System;
using System.Diagnostics;
using BenchmarkDotNet.Running;
using Glacier.Vector.Clustering;
using Glacier.Vector.Compute;
using Glacier.Vector.Core;
using Glacier.Vector.Index;
using Glacier.Vector.Storage;

public static class Program
{
    public static void Main(string[] args)
    {
        if (args.Length > 0 && args[0].Equals("--bdn", StringComparison.OrdinalIgnoreCase))
        {
            BenchmarkSwitcher.FromAssembly(typeof(Program).Assembly).Run(args);
            return;
        }

        if (args.Length > 0 && args[0].Equals("--emeans", StringComparison.OrdinalIgnoreCase))
        {
            RunEMeansBenchmarks();
            return;
        }

        if (args.Length > 0 && args[0].Equals("--v2", StringComparison.OrdinalIgnoreCase))
        {
            RunV2Benchmarks();
            return;
        }

        Console.WriteLine("================================================================================");
        Console.WriteLine("          GLACIER.VECTOR MICROBENCHMARK & VERIFICATION SUITE                    ");
        Console.WriteLine("================================================================================");

        RunDistanceKernelBenchmarks();
        RunQuantizedAndHadamardBenchmarks();
        RunHnswSearchBenchmarks();
        RunStorageAndIvfPqBenchmarks();
        RunCsvSvdMipsBenchmarks();
        RunEMeansBenchmarks();
        RunV2Benchmarks();

        Console.WriteLine("================================================================================");
        Console.WriteLine("          ALL MICROBENCHMARKS COMPLETED SUCCESSFULLY                            ");
        Console.WriteLine("================================================================================");
    }

    private static void RunDistanceKernelBenchmarks()
    {
        Console.WriteLine("\n[1] SIMD Distance Kernels Throughput (DotProduct, Cosine, L2, L2Squared):");
        int[] dims = [64, 128, 768, 1536];
        var rand = new Random(42);

        foreach (int dim in dims)
        {
            float[] a = new float[dim];
            float[] b = new float[dim];
            for (int i = 0; i < dim; i++)
            {
                a[i] = (float)rand.NextDouble();
                b[i] = (float)rand.NextDouble();
            }

            const int warmup = 50_000;
            for (int i = 0; i < warmup; i++)
            {
                _ = DistanceKernels.DotProduct(a, b);
                _ = DistanceKernels.CosineDistance(a, b);
                _ = DistanceKernels.L2Distance(a, b);
                _ = DistanceKernels.L2DistanceSquared(a, b);
            }

            const int iterations = 1_000_000;
            var swDot = Stopwatch.StartNew();
            for (int i = 0; i < iterations; i++) _ = DistanceKernels.DotProduct(a, b);
            swDot.Stop();

            var swCos = Stopwatch.StartNew();
            for (int i = 0; i < iterations; i++) _ = DistanceKernels.CosineDistance(a, b);
            swCos.Stop();

            var swL2 = Stopwatch.StartNew();
            for (int i = 0; i < iterations; i++) _ = DistanceKernels.L2Distance(a, b);
            swL2.Stop();

            var swL2Sq = Stopwatch.StartNew();
            for (int i = 0; i < iterations; i++) _ = DistanceKernels.L2DistanceSquared(a, b);
            swL2Sq.Stop();

            double dotMops = (iterations / swDot.Elapsed.TotalSeconds) / 1_000_000.0;
            double cosMops = (iterations / swCos.Elapsed.TotalSeconds) / 1_000_000.0;
            double l2Mops = (iterations / swL2.Elapsed.TotalSeconds) / 1_000_000.0;
            double l2SqMops = (iterations / swL2Sq.Elapsed.TotalSeconds) / 1_000_000.0;

            Console.WriteLine($"    Dim {dim,4}: Dot={dotMops:F1} MOps/s | Cosine={cosMops:F1} MOps/s | L2={l2Mops:F1} MOps/s | L2Sq={l2SqMops:F1} MOps/s");
        }
    }

    private static void RunHnswSearchBenchmarks()
    {
        Console.WriteLine("\n[2] HNSW Index Search Latency & Allocation (Allocating vs ZeroAlloc):");
        const int dims = 128;
        const int count = 2000;
        var rand = new Random(42);

        using var storage = new InMemoryVectorStorage(dims);
        using var index = new HnswVectorIndex(storage, m: 16, efConstruction: 64, initialCapacity: count + 64);

        for (int i = 0; i < count; i++)
        {
            float[] vec = new float[dims];
            float sumSq = 0f;
            for (int d = 0; d < dims; d++)
            {
                vec[d] = (float)rand.NextDouble();
                sumSq += vec[d] * vec[d];
            }
            float norm = MathF.Sqrt(sumSq);
            for (int d = 0; d < dims; d++) vec[d] /= norm;
            index.Add(vec, $"doc_{i}");
        }

        float[] query = new float[dims];
        for (int d = 0; d < dims; d++) query[d] = 1.0f / MathF.Sqrt(dims);

        var destArray = new SearchResult[10];
        Span<SearchResult> destination = destArray.AsSpan();

        // Warmup
        for (int i = 0; i < 100; i++)
        {
            _ = index.Search(query, 10, efSearch: 64);
            _ = index.Search(query, destination, efSearch: 64);
        }

        const int queries = 10_000;

        // Baseline: Search with SearchResult[] allocation
        long allocBeforeAllocating = GC.GetAllocatedBytesForCurrentThread();
        var swAlloc = Stopwatch.StartNew();
        for (int i = 0; i < queries; i++)
        {
            _ = index.Search(query, 10, efSearch: 64);
        }
        swAlloc.Stop();
        long allocAfterAllocating = GC.GetAllocatedBytesForCurrentThread();
        long totalAllocatingBytes = allocAfterAllocating - allocBeforeAllocating;

        // Zero-Alloc: Search with Span<SearchResult> destination
        long allocBeforeZero = GC.GetAllocatedBytesForCurrentThread();
        var swZero = Stopwatch.StartNew();
        for (int i = 0; i < queries; i++)
        {
            _ = index.Search(query, destination, efSearch: 64);
        }
        swZero.Stop();
        long allocAfterZero = GC.GetAllocatedBytesForCurrentThread();
        long totalZeroAllocBytes = allocAfterZero - allocBeforeZero;

        double allocQps = queries / swAlloc.Elapsed.TotalSeconds;
        double zeroQps = queries / swZero.Elapsed.TotalSeconds;
        double allocLatencyUs = swAlloc.Elapsed.TotalMilliseconds / queries * 1000.0;
        double zeroLatencyUs = swZero.Elapsed.TotalMilliseconds / queries * 1000.0;

        Console.WriteLine($"    Search (Allocating): {allocQps:N0} QPS | Latency: {allocLatencyUs:F1} µs | Total Alloc: {totalAllocatingBytes:N0} bytes ({totalAllocatingBytes / (double)queries:F1} B/query)");
        Console.WriteLine($"    Search (Zero-Alloc): {zeroQps:N0} QPS | Latency: {zeroLatencyUs:F1} µs | Total Alloc: {totalZeroAllocBytes:N0} bytes ({totalZeroAllocBytes / (double)queries:F1} B/query)");
        if (totalAllocatingBytes > 0)
        {
            Console.WriteLine($"    Allocation Drop:     {((totalAllocatingBytes - totalZeroAllocBytes) / (double)totalAllocatingBytes) * 100.0:F1}% reduction");
        }
    }

    private static void RunQuantizedAndHadamardBenchmarks()
    {
        Console.WriteLine("\n[1b] Quantized Dot Products (FP32 vs INT8 vs Packed UINT4) & Hadamard/RaBitQ Kernels:");
        int[] dims = [64, 128, 768, 1536];
        var rand = new Random(123);

        foreach (int dim in dims)
        {
            float[] fa = new float[dim];
            float[] fb = new float[dim];
            sbyte[] i8a = new sbyte[dim];
            sbyte[] i8b = new sbyte[dim];
            byte[] nibA = new byte[dim];
            byte[] nibB = new byte[dim];
            for (int i = 0; i < dim; i++)
            {
                fa[i] = (float)(rand.NextDouble() * 2.0 - 1.0);
                fb[i] = (float)(rand.NextDouble() * 2.0 - 1.0);
                i8a[i] = (sbyte)rand.Next(-127, 128);
                i8b[i] = (sbyte)rand.Next(-127, 128);
                nibA[i] = (byte)rand.Next(0, 16);
                nibB[i] = (byte)rand.Next(0, 16);
            }
            byte[] u4a = new byte[(dim + 1) >> 1];
            byte[] u4b = new byte[(dim + 1) >> 1];
            DistanceKernels.PackUInt4(nibA, u4a);
            DistanceKernels.PackUInt4(nibB, u4b);

            for (int w = 0; w < 50_000; w++)
            {
                _ = DistanceKernels.DotProduct(fa, fb);
                _ = DistanceKernels.DotInt8(i8a, i8b);
                _ = DistanceKernels.DotUInt4Packed(u4a, u4b, dim);
            }

            const int iters = 1_000_000;
            var swFp32 = Stopwatch.StartNew();
            for (int i = 0; i < iters; i++) _ = DistanceKernels.DotProduct(fa, fb);
            swFp32.Stop();

            var swI8 = Stopwatch.StartNew();
            for (int i = 0; i < iters; i++) _ = DistanceKernels.DotInt8(i8a, i8b);
            swI8.Stop();

            var swU4 = Stopwatch.StartNew();
            for (int i = 0; i < iters; i++) _ = DistanceKernels.DotUInt4Packed(u4a, u4b, dim);
            swU4.Stop();

            double fp32Ns = swFp32.Elapsed.TotalNanoseconds / iters;
            double i8Ns = swI8.Elapsed.TotalNanoseconds / iters;
            double u4Ns = swU4.Elapsed.TotalNanoseconds / iters;
            Console.WriteLine(
                $"    Dim {dim,4}: FP32={fp32Ns:F1} ns ({1e3 / fp32Ns:F1} MOps/s) | INT8={i8Ns:F1} ns ({1e3 / i8Ns:F1} MOps/s) | UINT4={u4Ns:F1} ns ({1e3 / u4Ns:F1} MOps/s)");
        }

        Console.WriteLine("\n[1c] Hadamard FWHT & RaBitQ 1-Bit Rotation Throughput:");
        int[] rotDims = [128, 768, 1536, 4096];
        foreach (int dim in rotDims)
        {
            int padded = HadamardProjection.GetPaddedDimension(dim);
            float[] src = new float[dim];
            float[] work = new float[padded];
            float[] signs = new float[padded];
            ulong[] bits = new ulong[HadamardProjection.GetPackedWordCount(dim)];
            HadamardProjection.GenerateSigns(signs, seed: 42UL);
            for (int i = 0; i < dim; i++) src[i] = (float)(rand.NextDouble() * 2.0 - 1.0);

            for (int w = 0; w < 2_000; w++)
            {
                HadamardProjection.ApplyFwhtInPlace(work);
                _ = HadamardProjection.RotateAndBinarize(src, signs, bits);
            }

            const int rotIters = 50_000;
            var swFwht = Stopwatch.StartNew();
            for (int i = 0; i < rotIters; i++) HadamardProjection.ApplyFwhtInPlace(work);
            swFwht.Stop();

            var swRab = Stopwatch.StartNew();
            for (int i = 0; i < rotIters; i++) _ = HadamardProjection.RotateAndBinarize(src, signs, bits);
            swRab.Stop();

            double fwhtUs = swFwht.Elapsed.TotalMicroseconds / rotIters;
            double rabUs = swRab.Elapsed.TotalMicroseconds / rotIters;
            Console.WriteLine(
                $"    Dim {dim,4} (pad {padded,4}): FWHT={fwhtUs:F2} µs ({rotIters / swFwht.Elapsed.TotalSeconds / 1000.0:F1} kVec/s) | RotateAndBinarize={rabUs:F2} µs ({rotIters / swRab.Elapsed.TotalSeconds / 1000.0:F1} kVec/s)");
        }

        Console.WriteLine("\n[1d] Split-K FP32 & Zero-I2F dp4a INT8 GPU vs CPU Scan (100,000 vectors):");
        int[] scanDims = [128, 1536];
        const int vecCount = 100_000;
        float[] scores = new float[vecCount];
        foreach (int dim in scanDims)
        {
            float[] qFp32 = new float[dim];
            float[] dbFp32 = new float[vecCount * dim];
            sbyte[] qI8 = new sbyte[dim];
            sbyte[] dbI8 = new sbyte[vecCount * dim];
            for (int i = 0; i < dim; i++) { qFp32[i] = 0.25f; qI8[i] = (sbyte)((i % 17) - 8); }
            for (int i = 0; i < 1024; i++) { dbFp32[i] = 0.1f; dbI8[i] = (sbyte)(i & 15); }

            // Warmup CPU & GPU (storageId=999 keeps FP32 chunk warm in VRAM across queries)
            ComputeCpuFp32Scan(qFp32, dbFp32, scores, vecCount, dim);
            GpuVectorAccelerator.ScanChunkInt8Gpu(qI8, 0.01f, dbI8, 0.01f, scores, vecCount, dim, GpuTarget.Cpu);

            bool hasGpu = GpuVectorAccelerator.IsNvidiaAvailable;
            if (hasGpu)
            {
                GpuVectorAccelerator.ScanChunkGpu(qFp32, dbFp32, scores, vecCount, dim, isL2Distance: false, GpuTarget.Nvidia, storageId: 999, chunkIndex: 0, storageVersion: 1);
                GpuVectorAccelerator.ScanChunkInt8Gpu(qI8, 0.01f, dbI8, 0.01f, scores, vecCount, dim, GpuTarget.Nvidia);
                GpuVectorAccelerator.ScanChunkInt8Gpu(qI8, 0.01f, dbI8, 0.01f, scores, vecCount, dim, GpuTarget.Nvidia, storageId: 998, chunkIndex: 0, storageVersion: 1);
            }

            const int trials = 20;
            var swCpuFp32 = Stopwatch.StartNew();
            for (int t = 0; t < trials; t++)
                ComputeCpuFp32Scan(qFp32, dbFp32, scores, vecCount, dim);
            swCpuFp32.Stop();

            var swCpuI8 = Stopwatch.StartNew();
            for (int t = 0; t < trials; t++)
                GpuVectorAccelerator.ScanChunkInt8Gpu(qI8, 0.01f, dbI8, 0.01f, scores, vecCount, dim, GpuTarget.Cpu);
            swCpuI8.Stop();

            double cpuFp32Ms = swCpuFp32.Elapsed.TotalMilliseconds / trials;
            double cpuI8Ms = swCpuI8.Elapsed.TotalMilliseconds / trials;
            Console.WriteLine($"    Dim {dim,4} CPU SIMD: FP32={cpuFp32Ms:F2} ms ({vecCount / cpuFp32Ms / 1000.0:F1} M vec/s) | INT8={cpuI8Ms:F2} ms ({vecCount / cpuI8Ms / 1000.0:F1} M vec/s)");

            if (hasGpu)
            {
                var swGpuFp32 = Stopwatch.StartNew();
                for (int t = 0; t < trials; t++)
                    GpuVectorAccelerator.ScanChunkGpu(qFp32, dbFp32, scores, vecCount, dim, isL2Distance: false, GpuTarget.Nvidia, storageId: 999, chunkIndex: 0, storageVersion: 1);
                swGpuFp32.Stop();

                var swGpuI8Cached = Stopwatch.StartNew();
                for (int t = 0; t < trials; t++)
                    GpuVectorAccelerator.ScanChunkInt8Gpu(qI8, 0.01f, dbI8, 0.01f, scores, vecCount, dim, GpuTarget.Nvidia, storageId: 998, chunkIndex: 0, storageVersion: 1);
                swGpuI8Cached.Stop();

                var swGpuI8 = Stopwatch.StartNew();
                for (int t = 0; t < trials; t++)
                    GpuVectorAccelerator.ScanChunkInt8Gpu(qI8, 0.01f, dbI8, 0.01f, scores, vecCount, dim, GpuTarget.Nvidia);
                swGpuI8.Stop();

                double gpuFp32Ms = swGpuFp32.Elapsed.TotalMilliseconds / trials;
                double gpuI8CachedMs = swGpuI8Cached.Elapsed.TotalMilliseconds / trials;
                double gpuI8Ms = swGpuI8.Elapsed.TotalMilliseconds / trials;
                Console.WriteLine($"    Dim {dim,4} NVIDIA GPU: SplitK-FP32(cached)={gpuFp32Ms:F2} ms ({vecCount / gpuFp32Ms / 1000.0:F1} M vec/s) | INT8-dp4a(cached)={gpuI8CachedMs:F2} ms ({vecCount / gpuI8CachedMs / 1000.0:F1} M vec/s) | INT8-dp4a(incl. H2D)={gpuI8Ms:F2} ms ({vecCount / gpuI8Ms / 1000.0:F1} M vec/s)");
            }
        }
    }

    private static void RunStorageAndIvfPqBenchmarks()
    {
        Console.WriteLine("\n[3] Storage Backends & IVF-PQ Index Search (2,000 vectors x 128D):");
        const int dims = 128;
        const int count = 2000;
        var rand = new Random(77);
        float[] flatData = new float[count * dims];
        for (int i = 0; i < flatData.Length; i++) flatData[i] = (float)(rand.NextDouble() * 2.0 - 1.0);
        float[] query = new float[dims];
        Array.Copy(flatData, query, dims);

        string tempDir = System.IO.Path.Combine(System.IO.Path.GetTempPath(), $"vec_bench_{Guid.NewGuid():N}");
        System.IO.Directory.CreateDirectory(tempDir);
        try
        {
            string mmfPath = System.IO.Path.Combine(tempDir, "mmf.vec");
            string pagedPath = System.IO.Path.Combine(tempDir, "paged.vec");

            void MeasureStorage(string label, IVectorStorage storage, int queries)
            {
                var swAdd = Stopwatch.StartNew();
                for (int i = 0; i < count; i++) storage.Append(flatData.AsSpan(i * dims, dims));
                swAdd.Stop();

                using var idx = new VectorIndex(storage, leaveStorageOpen: true);
                for (int w = 0; w < 20; w++) _ = idx.Search(query, 10);
                var swSearch = Stopwatch.StartNew();
                for (int q = 0; q < queries; q++) _ = idx.Search(query, 10);
                swSearch.Stop();

                double qps = queries / swSearch.Elapsed.TotalSeconds;
                double usPerQuery = swSearch.Elapsed.TotalMicroseconds / queries;
                Console.WriteLine($"    {label,-20}: Ingest={swAdd.Elapsed.TotalMilliseconds:F2} ms | Search={usPerQuery:F1} µs/q ({qps:N0} QPS)");
            }

            using (var mem = new InMemoryVectorStorage(dims)) MeasureStorage("InMemoryVectorStorage", mem, 1000);
            using (var mmf = new MmfVectorStorage(mmfPath, dims)) MeasureStorage("MmfVectorStorage", mmf, 1000);
            using (var paged = new PagedVectorStorage(pagedPath, dims, maxMemoryBytes: 256 * 1024)) MeasureStorage("PagedVectorStorage", paged, 200);

            using var bin = new BinaryVectorStorage(dims, count);
            var swBinAdd = Stopwatch.StartNew();
            for (int i = 0; i < count; i++) bin.Append(flatData.AsSpan(i * dims, dims));
            swBinAdd.Stop();
            ulong[] qBin = new ulong[bin.WordsPerVector];
            DistanceKernels.PackBinaryVector(query, qBin);
            int popSum = 0;
            var swBinScan = Stopwatch.StartNew();
            for (int q = 0; q < 1000; q++)
            {
                for (int i = 0; i < count; i++)
                    popSum += DistanceKernels.HammingDistance(qBin, bin.GetPackedVector(i));
            }
            swBinScan.Stop();
            GC.KeepAlive(popSum);
            Console.WriteLine($"    {"BinaryVectorStorage",-20}: Ingest={swBinAdd.Elapsed.TotalMilliseconds:F2} ms | Scan={swBinScan.Elapsed.TotalMicroseconds / 1000.0:F1} µs/q ({1000.0 / swBinScan.Elapsed.TotalSeconds:N0} QPS)");

            using var ivf = new IvfPqIndex(dims, centroidCount: 32);
            var swTrain = Stopwatch.StartNew();
            ivf.Train(flatData, count, iterations: 5);
            swTrain.Stop();
            var swIvfAdd = Stopwatch.StartNew();
            for (int i = 0; i < count; i++) ivf.Add(flatData.AsSpan(i * dims, dims), $"doc_{i}");
            swIvfAdd.Stop();
            for (int w = 0; w < 20; w++) _ = ivf.Search(query, topK: 10, nprobe: 8);
            var swIvfSearch = Stopwatch.StartNew();
            for (int q = 0; q < 1000; q++) _ = ivf.Search(query, topK: 10, nprobe: 8);
            swIvfSearch.Stop();
            Console.WriteLine($"    {"IvfPqIndex (K=32)",-20}: Train={swTrain.Elapsed.TotalMilliseconds:F1} ms | Add={swIvfAdd.Elapsed.TotalMilliseconds:F1} ms | Search={swIvfSearch.Elapsed.TotalMicroseconds / 1000.0:F1} µs/q ({1000.0 / swIvfSearch.Elapsed.TotalSeconds:N0} QPS)");
        }
        finally
        {
            try { System.IO.Directory.Delete(tempDir, recursive: true); } catch { }
        }
    }

    private static void ComputeCpuFp32Scan(float[] query, float[] db, float[] scores, int vectorCount, int dimensions)
    {
        const int blockSize = 1024;
        int blocks = (vectorCount + blockSize - 1) / blockSize;
        System.Threading.Tasks.Parallel.For(0, blocks, b =>
        {
            int start = b * blockSize;
            int end = Math.Min(start + blockSize, vectorCount);
            ReadOnlySpan<float> q = query.AsSpan(0, dimensions);
            for (int i = start; i < end; i++)
            {
                scores[i] = DistanceKernels.DotProduct(q, db.AsSpan(i * dimensions, dimensions));
            }
        });
    }

    private static void RunCsvSvdMipsBenchmarks()
    {
        Console.WriteLine("\n[4] Exact CSV-SVD Cauchy-Schwarz Branch-and-Bound MIPS (100K - 250K vectors):");
        RunCsvSvdSuite(vecCount: 100_000, dims: 384, latentRank: 32, clusterCount: 256, indexRank: 48, indexClusters: 256, initialCand: 512);
        RunCsvSvdSuite(vecCount: 100_000, dims: 768, latentRank: 40, clusterCount: 256, indexRank: 64, indexClusters: 256, initialCand: 512);
        RunCsvSvdSuite(vecCount: 250_000, dims: 384, latentRank: 32, clusterCount: 512, indexRank: 48, indexClusters: 512, initialCand: 512);
        RunCsvSvdSuite(vecCount: 250_000, dims: 768, latentRank: 40, clusterCount: 512, indexRank: 64, indexClusters: 512, initialCand: 512);
    }

    private static void RunCsvSvdSuite(int vecCount, int dims, int latentRank, int clusterCount, int indexRank, int indexClusters, int initialCand)
    {
        var rng = new Random(1337 + vecCount + dims);
        float[,] bases = new float[latentRank, dims];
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

        float[,] centers = new float[clusterCount, dims];
        for (int c = 0; c < clusterCount; c++)
        {
            double norm = 0;
            for (int d = 0; d < dims; d++)
            {
                double x = rng.NextDouble() * 2.0 - 1.0;
                centers[c, d] = (float)x;
                norm += x * x;
            }
            float inv = (float)(1.0 / Math.Sqrt(norm)) * 0.65f;
            for (int d = 0; d < dims; d++) centers[c, d] *= inv;
        }

        using var storage = new InMemoryVectorStorage(dims);
        float[] vec = new float[dims];
        for (int i = 0; i < vecCount; i++)
        {
            int c = i % clusterCount;
            for (int d = 0; d < dims; d++) vec[d] = centers[c, d];
            for (int r = 0; r < latentRank; r++)
            {
                float w = (float)((rng.NextDouble() * 2.0 - 1.0) * (1.1 / Math.Sqrt(latentRank)));
                for (int d = 0; d < dims; d++) vec[d] += w * bases[r, d];
            }
            for (int d = 0; d < dims; d++)
                vec[d] += (float)((rng.NextDouble() * 2.0 - 1.0) * 0.015f);
            storage.Append(vec);
        }

        var swBuild = Stopwatch.StartNew();
        using var csvSvd = new CsvSvdMipsIndex(
            storage,
            rank: indexRank,
            clusterCount: indexClusters,
            initialCandidateCount: initialCand,
            svdPowerIterations: 2,
            kmeansIterations: 4);
        swBuild.Stop();

        using var brute = new VectorIndex(storage, leaveStorageOpen: true);

        const int numQueries = 24;
        float[][] queries = new float[numQueries][];
        for (int q = 0; q < numQueries; q++)
        {
            float[] qr = new float[dims];
            int c = rng.Next(clusterCount);
            for (int d = 0; d < dims; d++) qr[d] = centers[c, d] * 1.4f;
            for (int r = 0; r < latentRank; r++)
            {
                float w = (float)((rng.NextDouble() * 2.0 - 1.0) * (1.3 / Math.Sqrt(latentRank)));
                for (int d = 0; d < dims; d++) qr[d] += w * bases[r, d];
            }
            for (int d = 0; d < dims; d++)
                qr[d] += (float)((rng.NextDouble() * 2.0 - 1.0) * 0.02f);
            queries[q] = qr;
        }

        // Warmup (ensure tiered JIT promotes SIMD hot loops)
        for (int w = 0; w < 10; w++)
        {
            _ = brute.Search(queries[w % numQueries], topK: 10, target: GpuTarget.Cpu);
            _ = csvSvd.Search(queries[w % numQueries], topK: 10, out _);
        }

        const int topK = 10;
        var bruteResults = new SearchResult[numQueries][];
        var swBrute = Stopwatch.StartNew();
        for (int q = 0; q < numQueries; q++)
        {
            bruteResults[q] = brute.Search(queries[q], topK: topK, target: GpuTarget.Cpu);
        }
        swBrute.Stop();

        double sumPruning = 0;
        long sumRows = 0;
        int fallbacks = 0;
        int exactMatches = 0;
        var swCsv = Stopwatch.StartNew();
        for (int q = 0; q < numQueries; q++)
        {
            var res = csvSvd.Search(queries[q], topK: topK, out var stats);
            sumPruning += stats.PruningRatio;
            sumRows += stats.RowsEvaluated;
            if (stats.UsedFullScanFallback) fallbacks++;

            bool match = res.Length == bruteResults[q].Length;
            for (int k = 0; k < topK && match; k++)
            {
                if (res[k].Id != bruteResults[q][k].Id || MathF.Abs(res[k].Score - bruteResults[q][k].Score) > 1e-3f)
                    match = false;
            }
            if (match) exactMatches++;
        }
        swCsv.Stop();

        double bruteMs = swBrute.Elapsed.TotalMilliseconds / numQueries;
        double csvMs = swCsv.Elapsed.TotalMilliseconds / numQueries;
        double avgPruning = (sumPruning / numQueries) * 100.0;
        double avgRows = (double)sumRows / numQueries;

        Console.WriteLine(
            $"    {vecCount:N0} x {dims}D (r={indexRank}, K={indexClusters}, top{topK}): " +
            $"Build={swBuild.Elapsed.TotalSeconds:F2}s | BruteSIMD={bruteMs:F2} ms | CsvSvd={csvMs:F2} ms ({bruteMs / csvMs:F2}x) | " +
            $"Pruned={avgPruning:F1}% (eval={avgRows:F0}) | ExactRecall={exactMatches}/{numQueries} ({100.0 * exactMatches / numQueries:F1}%) | Fallbacks={fallbacks}");
    }

    private static void RunEMeansBenchmarks()
    {
        Console.WriteLine("\n[5] Meta e-means (arXiv:2611.09501) vs Full-Batch Lloyd's K-Means & IVF-PQ Training:");

        // JIT warmup
        float[] warm = GenerateStructuredClusterData(4096, 64, 32, seed: 1);
        _ = EMeansClusterer.Fit(warm, 4096, 64, 32, new EMeansOptions { Epochs = 2.0, Seed = 1337 });

        RunEMeansCoarseSuite(n: 50_000, d: 384, k: 256);
        RunEMeansCoarseSuite(n: 100_000, d: 384, k: 512);
        RunEMeansCoarseSuite(n: 250_000, d: 384, k: 1024);

        // End-to-end IvfPqIndex.Train (Lloyd) vs IvfPqIndex.TrainEMeans with multi-seed Recall@10
        RunIvfPqEMeansEndToEndSuite(n: 20_000, d: 128, k: 256, nprobe: 16);
        RunIvfPqEMeansEndToEndSuite(n: 50_000, d: 384, k: 256, nprobe: 16);
    }

    private static void RunEMeansCoarseSuite(int n, int d, int k)
    {
        float[] data = GenerateStructuredClusterData(n, d, k, seed: 42 + n + k);

        var swL5 = Stopwatch.StartNew();
        float[] cL5 = RunParallelLloyds(data, n, d, k, iterations: 5);
        swL5.Stop();
        (double mseL5, int deadL5) = EvaluateClusterQuality(data, n, d, cL5, k);

        var swL20 = Stopwatch.StartNew();
        float[] cL20 = RunParallelLloyds(data, n, d, k, iterations: 20);
        swL20.Stop();
        (double mseL20, int deadL20) = EvaluateClusterQuality(data, n, d, cL20, k);

        var swE2 = Stopwatch.StartNew();
        EMeansResult em2 = EMeansClusterer.Fit(data, n, d, k, new EMeansOptions { Epochs = 2.0, Seed = 1337 });
        swE2.Stop();
        (double mseE2, int deadE2) = EvaluateClusterQuality(data, n, d, em2.Centroids, k);

        double msL5 = swL5.Elapsed.TotalMilliseconds;
        double msL20 = swL20.Elapsed.TotalMilliseconds;
        double msE2 = swE2.Elapsed.TotalMilliseconds;

        Console.WriteLine($"    Coarse {n:N0} x {d}D (K={k}):");
        Console.WriteLine($"      Lloyd (5 iter)  : {msL5,8:F1} ms | MSE={mseL5:F5} | Dead={deadL5}/{k}");
        Console.WriteLine($"      Lloyd (20 iter) : {msL20,8:F1} ms | MSE={mseL20:F5} | Dead={deadL20}/{k}");
        Console.WriteLine($"      e-means (T=2.0) : {msE2,8:F1} ms | MSE={mseE2:F5} | Dead={deadE2}/{k} | B={em2.BatchSize}, a0={em2.InitialAlpha:F3}, steps={em2.StepsExecuted}, rev={em2.DeadClusterRevivals} | vs L5={msL5 / msE2:F2}x, vs L20={msL20 / msE2:F2}x");
    }

    private static void RunIvfPqEMeansEndToEndSuite(int n, int d, int k, int nprobe)
    {
        int[] seeds = [11, 42, 777];
        double sumMsL5 = 0, sumMsE2 = 0, sumRecL5 = 0, sumRecE2 = 0;

        foreach (int seed in seeds)
        {
            float[] data = GenerateStructuredClusterData(n, d, k, seed: seed);

            using var ivfL5 = new IvfPqIndex(d, centroidCount: k);
            var swL5 = Stopwatch.StartNew();
            ivfL5.Train(data, n, iterations: 5);
            swL5.Stop();
            for (int i = 0; i < n; i++) ivfL5.Add(data.AsSpan(i * d, d));

            using var ivfE2 = new IvfPqIndex(d, centroidCount: k);
            var swE2 = Stopwatch.StartNew();
            ivfE2.TrainEMeans(data, n, epochs: 2.0, seed: seed);
            swE2.Stop();
            for (int i = 0; i < n; i++) ivfE2.Add(data.AsSpan(i * d, d));

            sumMsL5 += swL5.Elapsed.TotalMilliseconds;
            sumMsE2 += swE2.Elapsed.TotalMilliseconds;
            sumRecL5 += MeasureIvfRecall10(ivfL5, data, n, d, queries: 30, nprobe: nprobe, seed: seed + 999);
            sumRecE2 += MeasureIvfRecall10(ivfE2, data, n, d, queries: 30, nprobe: nprobe, seed: seed + 999);
        }

        double avgL5 = sumMsL5 / seeds.Length;
        double avgE2 = sumMsE2 / seeds.Length;
        Console.WriteLine(
            $"    IvfPqIndex E2E ({n:N0} x {d}D, K={k}, M={d / 8}, 3-seed avg): " +
            $"Lloyd(5)={avgL5:F1} ms (R@10={sumRecL5 / seeds.Length:P2}) vs " +
            $"e-means(2.0)={avgE2:F1} ms ({avgL5 / avgE2:F2}x, R@10={sumRecE2 / seeds.Length:P2})");
    }

    private static float[] GenerateStructuredClusterData(int n, int d, int trueClusters, int seed)
    {
        var rng = new Random(seed);
        int latentRank = Math.Min(32, d / 4);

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

        float[] data = new float[checked((int)((long)n * d))];
        for (int i = 0; i < n; i++)
        {
            int c = Array.BinarySearch(cdf, rng.NextDouble());
            if (c < 0) c = ~c;
            if (c >= trueClusters) c = trueClusters - 1;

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

    private static float[] RunParallelLloyds(float[] data, int n, int d, int k, int iterations)
    {
        float[] centroids = new float[k * d];
        int step = Math.Max(1, n / k);
        for (int c = 0; c < k; c++)
            Array.Copy(data, ((int)(((long)c * step) % n)) * d, centroids, c * d, d);

        int parallelism = VectorConcurrency.GetEffectiveParallelism();
        int numParts = Math.Min(parallelism, Math.Max(1, n / 64));
        int partSize = (n + numParts - 1) / numParts;
        float[][] partSums = new float[numParts][];
        int[][] partCounts = new int[numParts][];
        for (int p = 0; p < numParts; p++) { partSums[p] = new float[k * d]; partCounts[p] = new int[k]; }
        float[] sums = new float[k * d];
        int[] counts = new int[k];

        for (int iter = 0; iter < iterations; iter++)
        {
            System.Threading.Tasks.Parallel.For(0, numParts, new System.Threading.Tasks.ParallelOptions { MaxDegreeOfParallelism = parallelism }, p =>
            {
                float[] ls = partSums[p];
                int[] lc = partCounts[p];
                Array.Clear(ls);
                Array.Clear(lc);
                int start = p * partSize;
                int end = Math.Min(start + partSize, n);
                for (int i = start; i < end; i++)
                {
                    ReadOnlySpan<float> vec = data.AsSpan(i * d, d);
                    int bestK = 0;
                    float bestD = float.MaxValue;
                    for (int c = 0; c < k; c++)
                    {
                        float dist = DistanceKernels.L2DistanceSquared(vec, centroids.AsSpan(c * d, d));
                        if (dist < bestD) { bestD = dist; bestK = c; }
                    }
                    lc[bestK]++;
                    int off = bestK * d;
                    for (int j = 0; j < d; j++) ls[off + j] += vec[j];
                }
            });

            Array.Clear(sums);
            Array.Clear(counts);
            for (int p = 0; p < numParts; p++)
            {
                for (int c = 0; c < k; c++) counts[c] += partCounts[p][c];
                for (int j = 0; j < sums.Length; j++) sums[j] += partSums[p][j];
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

    private static (double mse, int deadClusters) EvaluateClusterQuality(float[] data, int n, int d, float[] centroids, int k)
    {
        float[] cNormSq = new float[k];
        for (int c = 0; c < k; c++) cNormSq[c] = DistanceKernels.DotProduct(centroids.AsSpan(c * d, d), centroids.AsSpan(c * d, d));

        int parallelism = VectorConcurrency.GetEffectiveParallelism();
        double[] partSse = new double[parallelism];
        int[][] partCounts = new int[parallelism][];
        for (int p = 0; p < parallelism; p++) partCounts[p] = new int[k];
        int partSize = (n + parallelism - 1) / parallelism;

        System.Threading.Tasks.Parallel.For(0, parallelism, new System.Threading.Tasks.ParallelOptions { MaxDegreeOfParallelism = parallelism }, p =>
        {
            int start = p * partSize;
            int end = Math.Min(start + partSize, n);
            double sse = 0;
            int[] counts = partCounts[p];
            for (int i = start; i < end; i++)
            {
                ReadOnlySpan<float> vec = data.AsSpan(i * d, d);
                float vNorm = DistanceKernels.DotProduct(vec, vec);
                int bestK = 0;
                float bestScore = float.MaxValue;
                for (int c = 0; c < k; c++)
                {
                    float s = cNormSq[c] - 2.0f * DistanceKernels.DotProduct(vec, centroids.AsSpan(c * d, d));
                    if (s < bestScore) { bestScore = s; bestK = c; }
                }
                sse += MathF.Max(0f, vNorm + bestScore);
                counts[bestK]++;
            }
            partSse[p] = sse;
        });

        double totalSse = 0;
        for (int p = 0; p < parallelism; p++) totalSse += partSse[p];
        int dead = 0;
        for (int c = 0; c < k; c++)
        {
            int cnt = 0;
            for (int p = 0; p < parallelism; p++) cnt += partCounts[p][c];
            if (cnt == 0) dead++;
        }
        return (totalSse / n, dead);
    }

    private static double MeasureIvfRecall10(IvfPqIndex ivf, float[] data, int n, int d, int queries, int nprobe, int seed)
    {
        var rng = new Random(seed);
        const int topK = 10;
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

            var gt = new System.Collections.Generic.HashSet<int>();
            for (int i = 0; i < topK; i++) gt.Add(exact[i].id);

            var approx = ivf.Search(q, topK, nprobe);
            foreach (var r in approx) if (gt.Contains(r.Id)) hits++;
        }
        return hits / (double)(queries * topK);
    }

    private static void RunV2Benchmarks()
    {
        Console.WriteLine("\n[7] Glacier.Vector v2.0.0 Benchmarks (Vamana, Int4, Filtered ANN, Compact, Dual GPU):");
        var rng = new Random(2026);
        const int n = 2_000;
        const int dims = 128;
        const int topK = 10;
        const int queryCount = 1_000;

        float[][] data = new float[n][];
        float[] queries = new float[queryCount * dims];
        for (int i = 0; i < n; i++)
        {
            data[i] = new float[dims];
            float s = 0f;
            for (int d = 0; d < dims; d++) { float v = (float)(rng.NextDouble() * 2.0 - 1.0); data[i][d] = v; s += v * v; }
            float inv = 1.0f / MathF.Sqrt(s);
            for (int d = 0; d < dims; d++) data[i][d] *= inv;
        }
        for (int q = 0; q < queryCount; q++)
        {
            float s = 0f;
            for (int d = 0; d < dims; d++) { float v = (float)(rng.NextDouble() * 2.0 - 1.0); queries[q * dims + d] = v; s += v * v; }
            float inv = 1.0f / MathF.Sqrt(s);
            for (int d = 0; d < dims; d++) queries[q * dims + d] *= inv;
        }

        // 1. VamanaVectorIndex build & zero-alloc search
        using var vStorage = new InMemoryVectorStorage(dims);
        for (int i = 0; i < n; i++) vStorage.Append(data[i]);
        var swBuild = Stopwatch.StartNew();
        using var vamana = new VamanaVectorIndex(vStorage, maxDegree: 24, buildBeamWidth: 80, alpha: 1.2f, leaveStorageOpen: true);
        swBuild.Stop();

        var spanBuf = new SearchResult[topK];
        for (int q = 0; q < 50; q++) vamana.Search(queries.AsSpan(q * dims, dims), spanBuf, beamWidth: 64);
        var swVamana = Stopwatch.StartNew();
        for (int q = 0; q < queryCount; q++) vamana.Search(queries.AsSpan(q * dims, dims), spanBuf, beamWidth: 64);
        swVamana.Stop();
        Console.WriteLine($"    Vamana (2k x 128D, R=24, L=80): build={swBuild.Elapsed.TotalMilliseconds:F1} ms | search={swVamana.Elapsed.TotalMilliseconds * 1000.0 / queryCount:F1} us/q ({queryCount / swVamana.Elapsed.TotalSeconds:N0} QPS)");

        // 2. Int4QuantizedIndex modes (ScalarAffine, HadamardRotated, BitPlanePopcount)
        foreach (var mode in new[] { Int4QuantizationMode.ScalarAffine, Int4QuantizationMode.HadamardRotated, Int4QuantizationMode.BitPlanePopcount })
        {
            using var int4 = new Int4QuantizedIndex(dims, mode);
            var swAdd = Stopwatch.StartNew();
            for (int i = 0; i < n; i++) int4.Add(data[i], $"doc_{i}");
            swAdd.Stop();
            for (int q = 0; q < 20; q++) int4.Search(queries.AsSpan(q * dims, dims), spanBuf, oversampleFactor: 1);
            var swInt4 = Stopwatch.StartNew();
            for (int q = 0; q < queryCount; q++) int4.Search(queries.AsSpan(q * dims, dims), spanBuf, oversampleFactor: 1);
            swInt4.Stop();
            Console.WriteLine($"    Int4 [{mode,-16}]: ingest={swAdd.Elapsed.TotalMilliseconds:F1} ms | search={swInt4.Elapsed.TotalMilliseconds * 1000.0 / queryCount:F1} us/q ({queryCount / swInt4.Elapsed.TotalSeconds:N0} QPS)");
        }

        // 3. Filtered ANN (2% vs 50% selectivity)
        var lowMask = new VectorBitmaskFilter(n);
        var highMask = new VectorBitmaskFilter(n);
        for (int i = 0; i < n; i++) { if (i % 50 == 0) lowMask.Set(i); if (i % 2 == 0) highMask.Set(i); }
        using var hStorage = new InMemoryVectorStorage(dims);
        using var hnsw = new HnswVectorIndex(hStorage, m: 16, efConstruction: 64);
        for (int i = 0; i < n; i++) hnsw.Add(data[i], $"doc_{i}");

        var swLow = Stopwatch.StartNew();
        for (int q = 0; q < queryCount; q++) _ = hnsw.SearchFiltered(queries.AsSpan(q * dims, dims), topK, lowMask.Words, efSearch: 64);
        swLow.Stop();
        var swHigh = Stopwatch.StartNew();
        for (int q = 0; q < queryCount; q++) _ = hnsw.SearchFiltered(queries.AsSpan(q * dims, dims), topK, highMask.Words, efSearch: 64);
        swHigh.Stop();
        Console.WriteLine($"    HNSW Filtered: 2% sel={swLow.Elapsed.TotalMilliseconds * 1000.0 / queryCount:F1} us/q | 50% sel={swHigh.Elapsed.TotalMilliseconds * 1000.0 / queryCount:F1} us/q");

        // 4. Soft-delete 25% + Zero-downtime Compact()
        for (int i = 0; i < 500; i++) vamana.Delete(i);
        var swCompact = Stopwatch.StartNew();
        vamana.Compact();
        swCompact.Stop();
        Console.WriteLine($"    Vamana Compact (25% deleted of 2k): {swCompact.Elapsed.TotalMilliseconds:F1} ms (Active={vamana.ActiveCount})");

        // 5. Heterogeneous GPU Chunk Scan (100k x 1536D cached VRAM)
        const int gpuN = 100_000;
        const int gpuD = 1536;
        float[] gpuDb = new float[gpuN * gpuD];
        float[] gpuQ = new float[gpuD];
        float[] gpuScores = new float[gpuN];
        for (int i = 0; i < gpuD; i++) gpuQ[i] = 0.01f;
        for (int i = 0; i < gpuDb.Length; i += 97) gpuDb[i] = 0.02f;

        void BenchGpu(GpuTarget target, string name)
        {
            // Warmup + populate VRAM cache
            if (!GpuVectorAccelerator.ScanChunkGpu(gpuQ, gpuDb, gpuScores, gpuN, gpuD, false, target, 99000 + (int)target, 0, 1))
                return;
            var swG = Stopwatch.StartNew();
            const int iters = 10;
            for (int it = 0; it < iters; it++)
                GpuVectorAccelerator.ScanChunkGpu(gpuQ, gpuDb, gpuScores, gpuN, gpuD, false, target, 99000 + (int)target, 0, 1);
            swG.Stop();
            double avgMs = swG.Elapsed.TotalMilliseconds / iters;
            Console.WriteLine($"    GPU Scan [{name,-10}] (100k x 1536D cached): {avgMs:F2} ms ({gpuN / (avgMs / 1000.0) / 1_000_000.0:F1} M vec/s)");
        }

        if (GpuVectorAccelerator.IsNvidiaAvailable) BenchGpu(GpuTarget.Nvidia, "CUDA");
        if (GpuVectorAccelerator.IsAmdAvailable) BenchGpu(GpuTarget.Amd, GpuVectorAccelerator.IsAmdHipAvailable ? "AMD-HIP" : "AMD-Vk");
        if (GpuVectorAccelerator.IsVulkanAvailable) BenchGpu(GpuTarget.Vulkan, "Vulkan");
    }
}
