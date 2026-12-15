# Glacier.Vector v2.0.0 Upgrade Plan

## 1. Scope & Compatibility Guarantees

This plan upgrades `Glacier.Vector` and `Glacier.Vector.Host` from `v1.5.0` to `v2.0.0` on branch `feat/v2-major-upgrade` (off `master`) while preserving 100% binary and source backward compatibility with all `v1.5.0` public APIs (`VectorIndex`, `HnswVectorIndex`, `IvfPqIndex`, `CsvSvdMipsIndex`, `EMeansClusterer`, `GpuVectorAccelerator`, `DistanceKernels`, `HadamardProjection`, `BinaryVectorStorage`, `IVectorStorage`, `InMemoryVectorStorage`, `MmfVectorStorage`, `PagedVectorStorage`, `McpServer`, `GpuTarget`, `VectorConcurrency`).

### Non-Negotiable Constraints
- **Target Framework & Native AOT:** `.NET 10.0+`, `<IsAotCompatible>true</IsAotCompatible>`, `<EnableTrimAnalyzer>true</EnableTrimAnalyzer>`, `<EnableAotAnalyzer>true</EnableAotAnalyzer>`, `<TreatWarningsAsErrors>true</TreatWarningsAsErrors>` on `src/Glacier.Vector/Glacier.Vector.csproj` and `src/Glacier.Vector.Host/Glacier.Vector.Host.csproj`.
- **Zero Reflection:** Zero `System.Reflection` usage in `src/`. All MCP JSON serialization remains source-generated via `VectorMcpJsonContext`.
- **Dependency Alignment:** Align `Glacier.Gpu` to `2.0.0` in `Directory.Packages.props` and consume finalized `Glacier.Gpu v2.0.0` primitives (`GpuBuffer<T>`, `PinnedHostBuffer<T>`, `GpuBufferPool<T>`, `DeviceSync`, `HsacoBundle`, `AmdRdnaEngine`, `VulkanEngine`, `NvidiaSassEngine`).
- **CI & Locked-Host Isolation:** Local verification uses `-p:UseArtifactsOutput=true -p:ArtifactsPath=...\Glacier.Vector\.artifacts_tmp` so builds never collide with the running `GlacierVectorEngine` MCP host process locking `src/Glacier.Vector.Host/bin/Release/net10.0/`. `.github/workflows/publish-nuget.yml` continues gating GPU-less runners via `--filter "Hardware!=Gpu"`.

---

## 2. Package & Project Configuration Changes

1. **`Directory.Packages.props`**
   - Update `<PackageVersion Include="Glacier.Gpu" Version="2.0.0" />`.
2. **`src/Glacier.Vector/Glacier.Vector.csproj`**
   - Bump `<Version>2.0.0</Version>` and update `<PackageReleaseNotes>` and `<Description>`.
   - Add `<EnableTrimAnalyzer>true</EnableTrimAnalyzer>` and `<EnableAotAnalyzer>true</EnableAotAnalyzer>`.
   - Embed compiled multi-arch Code Object V5 HIP kernel bundle `<EmbeddedResource Include="Kernels\glacier_vector_kernels.hsaco" />`.
3. **`src/Glacier.Vector.Host/Glacier.Vector.Host.csproj`**
   - Bump `<Version>2.0.0</Version>`.
   - Add `<EnableTrimAnalyzer>true</EnableTrimAnalyzer>` and `<EnableAotAnalyzer>true</EnableAotAnalyzer>`.
4. **`src/Glacier.Vector/Mcp/McpServer.cs` & `tests/Glacier.Vector.Tests/VectorHostTests.cs`**
   - `ResolveServerVersion()` reads assembly version (`2.0.0`), and `VectorHostTests` verifies `serverInfo.version == "2.0.0"`.
   - Expose optional MCP tool arguments/tools cleanly without breaking existing `add_vector`, `search_vectors`, and `ping` schemas.

---

## 3. Dual CUDA + AMD ROCm/HIP + Vulkan `GpuVectorAccelerator` (`Glacier.Gpu 2.0.0`)

### 3.1 `GpuTarget` Extension
- Preserve all existing enum values (`Auto = 0`, `Nvidia = 1`, `Amd = 2`, `DualGpu = 3`, `Cpu = 4`) and add `Vulkan = 5`.
- Eliminate `NotSupportedException` for `GpuTarget.Amd` and `GpuTarget.DualGpu` across `GpuVectorAccelerator` and `VectorIndex`.

### 3.2 Unified `Glacier.Gpu 2.0.0` Buffer & Sync Refactor
- Replace raw `CuDriver.MemHostAlloc` / `CuDriver.MemFreeHost` and raw `CuDriver.MemAlloc` / `CuDriver.MemFree` in `GpuVectorAccelerator` with `Glacier.Gpu.Common`:
  - `PinnedHostBuffer<T>` (`AllocateCuda`, `AllocateOptimal`) for execution slot query/score/staging host buffers.
  - `GpuBuffer<T>` and `GpuBufferPool<T>` for slot device buffers and VRAM cache allocations across CUDA, AMD HIP, and Vulkan.
  - `DeviceSync` (`SynchronizeCuda`, `SynchronizeHip` which uses `hipDeviceSynchronize`, `SynchronizeVulkan`, `WaitForBuffer`) for deterministic cross-backend synchronization.
- Key the bounded LRU VRAM cache (`MaxCacheSlots = 16`, up to 50% VRAM / 2 GB cap) by `(StorageId, ChunkIndex, GpuDataKind, GpuBackendKind)` so CUDA, HIP, and Vulkan allocations never collide or alias.

### 3.3 AMD ROCm/HIP Backend (`gfx1150` COv5 `.hsaco`)
- Author `src/Glacier.Vector/Kernels/glacier_vector_kernels.hip` and `build_hip_kernels.sh`, compiled offline via `hipcc --genco -O3 -mcode-object-version=5` targeting `--offload-arch=gfx1100 --offload-arch=gfx1150 --offload-arch=gfx1200 --offload-arch=gfx1201 --offload-arch=gfx90a --offload-arch=gfx942 --offload-arch=gfx950`.
- Implement Wave32/Wave64-safe kernels using `warpSize` + `__shfl_down` + cross-wave shared memory fold:
  - `vector_dot_scan_fp32` and `vector_dot_scan_splitk_fp32` (one wave per DB vector)
  - `vector_l2_scan_fp32` and `vector_l2_scan_splitk_fp32`
  - `vector_dot_scan_int8` (packed 4-byte INT8 dot product with scale)
  - `vector_batch_dot_scan_fp32`
- Validate embedded `.hsaco` via `HsacoBundle.ValidateCov5(..., engine.GcnArchName)` and load via `AmdRdnaEngine.LoadModuleForCurrentArch(...)`.
- Allocate buffers via `GpuBuffer<T>.AllocateHip(engine, ...)` / `GpuBufferPool<T>` and synchronize via `DeviceSync.SynchronizeHip(stream, engine.DeviceOrdinal)`.

### 3.4 Universal Vulkan Compute Backend
- Embed Native-AOT-safe SPIR-V compute shaders in `src/Glacier.Vector/Compute/VulkanVectorShaders.cs` (zero runtime shader-compiler dependency):
  - `vector_dot_scan_fp32`, `vector_l2_scan_fp32`, `vector_batch_dot_scan_fp32`, and `vector_dot_scan_int8` (unpacked/4-byte packed).
- Execute via `VulkanEngine` + `VulkanComputePipeline` (`DispatchCompute` / `DispatchComputeBda` when BDA is available) backed by `GpuBuffer<T>.AllocateVulkan(engine, ...)`, `GpuBufferPool<T>`, and `DeviceSync.SynchronizeVulkan(engine)`.
- Routing:
  - `GpuTarget.Vulkan`: selects hardware `VulkanEngine` (skipping software CPU adapters).
  - `GpuTarget.Amd`: prefers `AmdRdnaEngine` (HIP COv5 `.hsaco`); falls back to AMD `VulkanEngine` (`vendorId == 0x1002`) if HIP driver is absent.
  - `GpuTarget.Auto`: prefers CUDA -> AMD HIP -> Vulkan hardware -> multi-threaded CPU SIMD fallback.
  - `GpuTarget.DualGpu`: partitions `vectorCount` concurrently across NVIDIA CUDA and AMD (HIP or AMD Vulkan) when both GPUs are present; executes on the single available GPU if only one is present; returns `false` (or CPU fallback on `VectorIndex`) if no GPU is available.
- `IsAmdAvailable`: returns `true` when AMD HIP or an AMD Vulkan device initializes cleanly. `IsVulkanAvailable`: returns `true` when a hardware Vulkan compute device initializes cleanly.

---

## 4. Filtered ANN Search (Pre-Filtering + Adaptive Bitmask Post-Filtering)

1. **Predicate & Bitmask Abstractions (`src/Glacier.Vector/Index/VectorFilter.cs`)**
   - `public delegate bool VectorFilterPredicate(int id, string metadata);`
   - `VectorBitmaskFilter`: dense `ulong[]` bitmask with O(1) bit test, `PopCount` exact selectivity computation, and `BitOperations.TrailingZeroCount` set-bit iteration.
   - Optional `MetadataTagIndex` / tag attachment helpers (`SetTags`, `BuildTagMask`) for zero-allocation key-value / tag bitmask generation without reflection.
2. **Adaptive Execution Engine**
   - **High Selectivity ($s \ge 0.05$):** Inline pre-filtered graph traversal on `HnswVectorIndex` and `VamanaVectorIndex` — traverses all non-tombstoned graph edges to preserve reachability while admitting only matching, non-tombstoned candidates into the result heap, scaling `ef` / `beamWidth` by `clamp(ef / max(s, 0.05), ef, maxEf)`.
   - **Low Selectivity ($s < 0.05$):** Bitmask direct scan — iterates set bits via `TrailingZeroCount` and scores only matching vectors with SIMD `DistanceKernels`, guaranteeing 100% recall and eliminating graph-collapse overhead.
   - **Unknown-Selectivity Predicates:** Adaptive post-filtered candidate expansion (`oversample` loop with bitmask caching or direct predicate check) with automatic exact filtered scan fallback if fewer than `topK` matches are found.
3. **Public Overloads (`v1.5.0` signatures untouched)**
   - Add `SearchFiltered` / `Search(..., VectorFilterPredicate filter, ...)` and `Search(..., ReadOnlySpan<ulong> allowedBitmask, ...)` on `VectorIndex`, `HnswVectorIndex`, `VamanaVectorIndex`, `IvfPqIndex`, and `Int4QuantizedIndex`.

---

## 5. Vamana / DiskANN Graph Index (`VamanaVectorIndex`)

- File: `src/Glacier.Vector/Index/VamanaVectorIndex.cs`
- Backed by any `IVectorStorage` (`InMemoryVectorStorage`, `MmfVectorStorage`, `PagedVectorStorage`) with `leaveStorageOpen` support and `VectorDistanceMetric` (`Cosine` or `L2Squared`).
- Parameters: `maxDegree` ($R$, default `32`), `buildBeamWidth` ($L$, default `100`), `alpha` ($\alpha$, default `1.2f`).
- Core Algorithms:
  - **Medoid Selection:** Computes dataset centroid and selects the nearest non-tombstoned vector as `_medoidId`.
  - **Greedy Beam Search (`SearchBeam`):** Zero-allocation traversal using `[ThreadStatic]` scratch (`VisitedTags` generation tags, `ValueMinHeap` frontier, bounded sorted beam list, `Sse.Prefetch0` on contiguous storage).
  - **`RobustPrune(p, candidates, alpha, R)`:** Sorts candidates by distance to $p$ and enforces the $\alpha$-RNG occlusion rule ($\alpha \cdot d(p^*, p') \le d(p, p')$) to balance short-range precision and long-range shortcuts.
  - **Two-Pass Graph Construction (`Build`):** Initializes random $R$-out-degree graph and runs Pass 1 ($\alpha = 1.0$) + Pass 2 ($\alpha = \text{configured }\alpha$) over shuffled node order, updating reverse edges with `RobustPrune` on overflow.
  - **Dynamic `Add` & Zero-Alloc `Search`:** Incremental `Add(ReadOnlySpan<float>, string)` with reverse-edge pruning, `Search(ReadOnlySpan<float>, Span<SearchResult>, int beamWidth)` (`0 B` heap allocation), `Search(ReadOnlySpan<float>, int topK, int beamWidth)`, filtered search, soft-delete, and `Compact()`.

---

## 6. RaBitQ / Scalar INT4 Quantization (`Int4QuantizedIndex`)

- **SIMD & Bit-Plane Popcount Kernels (`src/Glacier.Vector/Compute/DistanceKernels.cs`)**
  - `DotFloatUInt4Asymmetric(ReadOnlySpan<float> query, ReadOnlySpan<byte> packedNibbles, float scale, float minValue, int dimensions)`: AVX-512F / AVX2 SIMD nibble unpacking (`low = b & 0x0F`, `high = b >> 4`) and FMA dot product with FP32 query.
  - `PackBitPlanes4(ReadOnlySpan<byte> nibbles, Span<ulong> plane0, Span<ulong> plane1, Span<ulong> plane2, Span<ulong> plane3, int dimensions)` & `DotBitPlanePopcount4(...)`: decomposes 4-bit codes into 4 `ulong[]` bit-planes and computes inner products against multi-bit quantized queries purely via bitwise `&` and `BitOperations.PopCount` (`Sum_{a,b} 2^{a+b} * PopCount(qPlane[a] & dbPlane[b])`).
- **`Int4QuantizedIndex` (`src/Glacier.Vector/Index/Int4QuantizedIndex.cs`)**
  - Modes: `Int4QuantizationMode.ScalarAffine` (8x compression, per-vector `min` + `scale`), `Int4QuantizationMode.HadamardRotated` (orthogonal `HadamardProjection.ApplyRandomRotation` prior to 4-bit quantization to suppress coordinate outliers), and `Int4QuantizationMode.BitPlanePopcount` (4-bit bit-sliced `PopCount` asymmetric distance).
  - Optional `IVectorStorage` attachment for exact FP32 top-K re-ranking (`oversampleFactor`), filtered search, online soft-delete, and `Compact()`.

---

## 7. Online Soft-Delete, Tombstones & Zero-Downtime `Compact()`

- **Shared Tombstone Table (`src/Glacier.Vector/Index/TombstoneSet.cs`)**
  - Bit-packed `ulong[]` mask tracking deleted IDs (`IsDeleted(id)` O(1), `DeletedCount`, `ActiveCount = Count - DeletedCount`).
- **Index Support (`VectorIndex`, `HnswVectorIndex`, `VamanaVectorIndex`, `Int4QuantizedIndex`)**
  - `bool Delete(int id)` / `bool IsDeleted(int id)` / `int DeletedCount` / `int ActiveCount`.
  - Tombstones never alter `Count` before `Compact()` so existing IDs remain stable; deleted IDs are never emitted by `Search`, `BatchSearch`, `SearchWithReRanking`, or `SearchFiltered`.
  - Graph indexes (`HnswVectorIndex`, `VamanaVectorIndex`) continue routing *through* tombstoned nodes during traversal to preserve connectivity until `Compact()` runs.
- **Zero-Downtime `Compact()`**
  - Uses copy-on-write shadow rebuild:
    1. Under a brief read lock, snapshots active IDs, vectors, and metadata at version $V_0$.
    2. Lock-free on the side (while concurrent readers continue querying the live index with zero blocking), constructs the compacted dense storage, binary/INT4 codes, metadata list, and HNSW/Vamana graph.
    3. Briefly acquires write lock only to apply any delta `Add`/`Delete` mutations recorded after $V_0$ and atomically swap internal state references, resetting `DeletedCount = 0` and returning an `int[]` old-to-new ID map (`-1` for deleted IDs).
  - Handles `MmfVectorStorage` and `leaveStorageOpen` safely: when `leaveStorageOpen == false`, swaps to a compacted replacement storage and disposes the old one; when `leaveStorageOpen == true`, performs safe in-place storage compaction or rejects external shared-storage mutation cleanly with documented behavior.

---

## 8. Verification, Benchmarks & Documentation Plan

1. **Test Suite (`tests/Glacier.Vector.Tests/V2UpgradeTests.cs` + updated `GpuHardeningTests.cs` & `VectorHostTests.cs`)**
   - GPU tests marked `[Trait("Hardware", "Gpu")]` execute on RTX 4060 CUDA, Radeon 890M HIP (`gfx1150` COv5 `.hsaco`), and Vulkan hardware locally, and guard cleanly on GPU-less CI VMs (`if (!IsAvailable) return;`).
   - Non-GPU tests verify CPU fallback, `VamanaVectorIndex` recall & zero-alloc search, `Int4QuantizedIndex` (`ScalarAffine`, `HadamardRotated`, `BitPlanePopcount`), filtered ANN search across selectivities, online soft-delete + concurrent zero-downtime `Compact()`, and `McpServer` `2.0.0` stdio protocol.
2. **Native AOT & Security Verification**
   - Run `dotnet publish src/Glacier.Vector.Host/Glacier.Vector.Host.csproj -c Release -r win-x64 -p:PublishAot=true ...` with isolated artifacts path and smoke-test the native executable.
   - Verify 0 `System.Reflection` references in `src/`, run `python ../scripts/security_check.py .`, and confirm zero prohibited terms.
3. **Benchmarks & Docs**
   - Add v2.0.0 benchmarks to `benchmarks/Glacier.Vector.Benchmarks/Program.cs` (CUDA vs HIP vs Vulkan scans, `VamanaVectorIndex`, `Int4QuantizedIndex`, filtered search, `Compact()`).
   - Update `README.md`, `CHANGELOG.md`, `docs/benchmarks.md`, `docs/architecture.md`, `docs/manual.md`, and `docs/tutorials/01_getting_started.md` with real measured Release results.
