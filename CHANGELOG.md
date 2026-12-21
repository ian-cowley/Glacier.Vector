# Changelog

## v2.1.0 (2026-12-21)

- **Apple Silicon Metal 4 Backend:** Added `MetalVectorBackend.cs` and MSL vector scan kernels, wired into `GpuVectorAccelerator.cs` and `GpuTarget.cs`, with `MetalVectorTests.cs`.
- **Naming & Tests:** Updated `Glacier.Strix` reference in `CsvSvdMipsIndex.cs` to `Glacier.Engine`. Added `CsCheckSimdVectorPropertyTests.cs` (SIMD distance, FWHT, and FastScan property tests) since `v2.0.0`.
- **NuGet Dependency Bump:** `Glacier.Gpu` `2.0.0 -> 2.1.0` (`Glacier.Vector.Host` also bumped to `2.1.0`; expected MCP server version test updated in `VectorHostTests.cs`).
- **Verified Apple M6 Benchmarks** (`MTLGPUFamilyApple11`, `macOS 27.3.0`, `.NET 10.0.16`, Release, cached UMA `N=32768,D=128`, `DOTNET_GCHeapHardLimit=0x200000000`):
  - `dot_scan_fp32_public` (auto split-K): `143.97 M vec/s` (`73.71 GB/s`, median `0.2276 ms`).
  - `dot_scan_splitk_fp32` / `dot_scan_nosplitk_fp32`: `143.19 M vec/s` (`73.31 GB/s`, median `0.2288 ms`) / `136.88 M vec/s` (`70.08 GB/s`, median `0.2394 ms`).
  - `l2_scan_fp32` (split-K): `148.34 M vec/s` (`75.95 GB/s`, median `0.2209 ms`).
  - `int8_dot_scan`: `204.03 M vec/s` (`26.12 GB/s`, median `0.1606 ms`).

## v2.0.0

- **Heterogeneous GPU Compute (`Glacier.Gpu v2.0.0`):** Upgraded `Glacier.Gpu` to `2.0.0` and refactored `GpuVectorAccelerator` to use `PinnedHostBuffer<T>`, `GpuBuffer<T>`, `GpuBufferPool<T>`, `DeviceSync`, and `HsacoBundle`. Added native AMD ROCm/HIP (`glacier_vector_kernels.hsaco` multi-arch COv5 bundle including `gfx1150`) and universal Vulkan SPIR-V 1.3 (`VulkanVectorShaders`) execution for FP32 Dot, FP32 L2, INT8, and Batch scans, plus `GpuTarget.Vulkan` and `GpuTarget.DualGpu` workload splitting (eliminating `NotSupportedException` for `Amd` and `DualGpu`).
- **`VamanaVectorIndex` (DiskANN Graph Index):** Added `src/Glacier.Vector/Index/VamanaVectorIndex.cs` with medoid-rooted greedy beam search (`0 B` query allocation on `Span<SearchResult>`), two-pass `RobustPrune` ($\alpha$-RNG angular diversity), incremental `Add`, filtered search, online soft-delete, and zero-downtime `Compact()`.
- **`Int4QuantizedIndex` & SIMD / `PopCount` Asymmetric Kernels:** Added `DistanceKernels.PackUInt4Affine`, `DotFloatUInt4Asymmetric` (AVX-512F / AVX2 nibble unpack + FMA), `PackUInt4BitPlanes`, `DotBitPlanePopcount4`, and `Int4QuantizedIndex` supporting `ScalarAffine`, `HadamardRotated`, and `BitPlanePopcount` modes with optional FP32 re-ranking.
- **Filtered ANN Search (`SearchFiltered`):** Added `VectorBitmaskFilter` and `VectorFilterPredicate` with adaptive selectivity routing (direct `TrailingZeroCount` bitmask scan below `5%` selectivity; connectivity-preserving inline pre-filtering with scaled `efSearch`/`beamWidth` and exact fallback above `5%`) across `VectorIndex`, `HnswVectorIndex`, `VamanaVectorIndex`, `IvfPqIndex`, and `Int4QuantizedIndex`.
- **Online Soft-Delete & Zero-Downtime `Compact()`:** Added `TombstoneSet` (`Delete`, `IsDeleted`, `DeletedCount`, `ActiveCount`) and lock-free shadow-rebuild `Compact()` across `VectorIndex`, `HnswVectorIndex`, `VamanaVectorIndex`, and `Int4QuantizedIndex`.
- **Strict Native AOT Compliance:** Enabled `<EnableTrimAnalyzer>true</EnableTrimAnalyzer>` and `<EnableAotAnalyzer>true</EnableAotAnalyzer>` across `Glacier.Vector` and `Glacier.Vector.Host` (`2.0.0`), verified `PublishAot=true` native binary execution, and added CI-safe hardware-guarded `V2UpgradeTests.cs` (`178/178` Release tests passing).

## v1.5.0

- Added `EMeansClusterer` (`src/Glacier.Vector/Clustering/EMeansClusterer.cs`, `IsAotCompatible`, AVX-512/AVX2): mini-batch exponential-moving-average clustering based on Meta's *e-means* (`arXiv:2611.09501`, Table 2 scaling laws) with zero-allocation pooled scratch, periodic proportional-split dead-cluster revival, automatic small-`N` fallback, streaming `Fit(IVectorStorage, ...)`, and stateful online `UpdateBatch(...)` updates.
- Added `IvfPqIndex.TrainEMeans(ReadOnlySpan<float>, ...)` and `IvfPqIndex.TrainEMeans(IVectorStorage, ...)` while keeping existing `Train(...)` 100% backwards-compatible.
- Fixed the dead-cluster zero-centroid collapse bug in `CsvSvdMipsIndex.TrainResidualCentroids` via proportional-split revival and `EMeansClusterer` routing when `kmSampleCount >= 4 * cCount`, preserving `CertifiedExact == true` and `100%` exact recall.
- Added `EMeansClustererTests` (`168/168` Release tests PASS) and `--emeans` benchmarks (`325.5 ms` on `100K×384D K=512`: `1.71×` faster than 5-iter Lloyd's, `7.67×` faster than 20-iter Lloyd's, `-12.1%` MSE, `0/512` dead clusters).

## v1.4.0

- Added `CsvSvdMipsIndex` + `CsvSvdSearchStats`: exact Cauchy-Schwarz branch-and-bound Maximum Inner Product Search using randomized subspace iteration + MGS2, Q8 `W_tilde` + FP16 orthogonal centroids, ceiling-rounded FP16 residual bounds (`Float32ToFloat16Ceil`), AVX-512 upper bounds, 256-bin histogram filter, and automatic exact fallback (`3.78x–9.93x` faster than multi-core AVX-512 brute-force scan across 100K–250K vectors at `100.0%` exact recall).
- Aligned `Glacier.Gpu` dependency to `1.3.0`.
- Replaced all remaining bare `catch {}` blocks with `TryCudaCleanup`, narrowed cleanup catches, and `Trace.TraceWarning` diagnostics across `GpuVectorAccelerator`, `VectorStorage`, and `McpServer`.
- Extended `Glacier.Vector.Benchmarks` to cover `MmfVectorStorage`, `PagedVectorStorage`, `BinaryVectorStorage`, and `IvfPqIndex`.
- Split detailed architecture, MCP configuration, usage, and benchmark documentation into `docs/` and simplified `README.md`.

## v1.3.0

- **Hadamard & RaBitQ 1-Bit Compression (`HadamardProjection`):** AVX-512F / AVX2 normalized FWHT random rotation (`ApplyFwhtInPlace`, `ApplyRandomRotation`, `RotateAndBinarize`) packing 32x compressed 1-bit codes with asymmetric inner-product/cosine estimation (`EstimateCosineFromHamming`, `EstimateAsymmetricCosine`).
- **INT8 & Packed UINT4 Kernels (`DistanceKernels`):** AVX-512BW / AVX2 (`vpmaddubsw` + `vpmaddwd`) and 32-bit SWAR kernels (`DotInt8`, `SumInt8`, `DotInt8Quantized`, `DotFloatInt8`, `PackUInt4`, `DotUInt4Packed`, `SumUInt4Packed`, `DotUInt4PackedQuantized`).
- **GPU Split-K FP32 & Zero-`I2F` `dp4a` INT8 Scans (`GpuVectorAccelerator`):** Warp-cooperative Split-K FP32 (`dimensions >= 128`) and `ScanChunkInt8Gpu` (`dp4a.s32.s32`) with multi-threaded SIMD CPU fallback.

## v1.1.0

- **Native AOT & Strict Build Hygiene:** Enabled `<IsAotCompatible>true</IsAotCompatible>` and `<TreatWarningsAsErrors>true</TreatWarningsAsErrors>`, replacing reflection JSON serialization in `McpServer` with `Utf8JsonWriter` / `JsonDocument` over stdio.
- **L2 Voronoi Routing in `IvfPqIndex`:** Routed coarse centroid probes via minimum `L2DistanceSquared` matching K-Means Voronoi assignment.
- **Versioned VRAM Cache & `stackalloc` CUDA Launches:** Keyed GPU chunk caching by `(StorageId, ChunkIndex, Version)` and removed `GCHandle` boxing on kernel launches.
- **Storage Bounds & Concurrency Hardening:** Added `ReaderWriterLockSlim` coordination in `VectorIndex` (with `leaveStorageOpen` support), bounds checks across all `IVectorStorage` backends, and 64-bit LRU counters in `PagedVectorStorage`.

## v1.0.8

- **Zero-Allocation HNSW Traversal:** Replaced per-query `PriorityQueue` heap allocations in `HnswVectorIndex.SearchLayer` with bounded struct heaps (`ValueMinHeap`, `ValueMaxHeap`) and `[ThreadStatic]` scratch buffers (`HnswSearchScratch`).
- **Zero-Allocation Search API:** Added `Search(ReadOnlySpan<float> query, Span<SearchResult> destination, int efSearch = 64)` overload.
- **`Glacier.Vector.Benchmarks` Suite:** Added BenchmarkDotNet and Stopwatch suite profiling SIMD kernels and HNSW throughput.

## v1.0.7

- Removed heap allocations from hot HNSW and IVF-PQ traversal loops.
- Used `Volatile.Write` atomic pointer swap in `MmfVectorStorage` for concurrent segment remapping.
