# Glacier.Vector Architecture

`Glacier.Vector` v2.1.0 compiles under `.NET 10.0` with `<IsAotCompatible>true</IsAotCompatible>`, `<EnableTrimAnalyzer>true</EnableTrimAnalyzer>`, `<EnableAotAnalyzer>true</EnableAotAnalyzer>`, `<TreatWarningsAsErrors>true</TreatWarningsAsErrors>`, and unsafe pointer blocks for SIMD intrinsics, memory-mapped I/O, and heterogeneous GPU drivers via `Glacier.Gpu v2.1.0`.

## Subsystem Overview

1. **Compute Kernels (`DistanceKernels`, `HadamardProjection`, `GpuVectorAccelerator`):**
   - **CPU SIMD:** Dispatches `Vector512`, `Vector256`/FMA, `Vector128`, or scalar/SWAR loops at JIT/AOT runtime using `IsHardwareAccelerated` checks.
   - **Quantized Integer & Bit-Plane Paths:** `DotInt8` / `DotInt8Quantized` / `DotUInt4Packed` use `Avx512BW` / `Avx2` (`vpmaddubsw` + `vpmaddwd`) on x86-64 and portable 32-bit SWAR multiplication elsewhere. `DotFloatUInt4Asymmetric` unpacks packed 4-bit nibbles in SIMD registers (`UnpackLow`/`UnpackHigh` + `vpmovzxbd`), while `DotBitPlanePopcount4` evaluates 4-bit × 4-bit bit-sliced inner products purely via bitwise `&` and `BitOperations.PopCount`.
   - **Hadamard / RaBitQ Compression:** `HadamardProjection` pads vectors to the next power of two, applies pseudo-random diagonal sign flips (`GenerateSigns`), runs an in-place Fast Walsh-Hadamard Transform (`ApplyFwhtInPlace`), and extracts sign bits into 64-bit `ulong[]` words.
   - **Heterogeneous GPU Compute (`GpuVectorAccelerator`):** Built on `Glacier.Gpu v2.1.0` (`PinnedHostBuffer<T>`, `GpuBuffer<T>`, `GpuBufferPool<T>`, `DeviceSync`, `HsacoBundle`, `MetalDriver.NativeRuntime`). Supports NVIDIA CUDA PTX (`NvidiaSassEngine`), AMD ROCm/HIP (`AmdRdnaEngine` loading the embedded 7-arch Code Object V5 `glacier_vector_kernels.hsaco` including `gfx1150` with Wave32/Wave64-safe `__shfl_down` Split-K kernels), universal Vulkan 1.3 (`VulkanEngine` + embedded workgroup-cooperative SPIR-V shaders in `VulkanVectorShaders`), Apple Silicon Metal 4 (`MetalVectorBackend` with runtime-compiled MSL and zero-copy `MTLResourceStorageModeShared` UMA buffers), and concurrent `DualGpu` partitioning, sharing a bounded LRU device cache keyed by `(StorageId, ChunkIndex, GpuDataKind, GpuBackendKind)`.

2. **Storage Backends (`IVectorStorage`, `BinaryVectorStorage`):**
   - `InMemoryVectorStorage` allocates fixed-size vector chunks so growth does not trigger large-object array copies, exposing contiguous chunk spans for batch GPU/SIMD scans and incrementing `Version` on writes.
   - `MmfVectorStorage` maps a persistent binary file into virtual address space (`float*`), grows via `Remap` with rollback on partial failure, maintains a crash-recovery sidecar metadata file, and truncates to exact size on shutdown.
   - `PagedVectorStorage` aligns page size to whole vector boundaries so a vector never straddles two LRU cache pages.

3. **Indexing, Filtered ANN & Zero-Downtime Compaction:**
   - `VectorIndex` coordinates `ReaderWriterLockSlim` synchronization, partitions large exact scans across thread-pool workers before merging thread-local bounded heaps, and supports `SearchFiltered`, `Delete`, and shadow-rebuild `Compact()`.
   - `CsvSvdMipsIndex` builds a randomized subspace-iteration SVD + MGS2 orthonormal basis (`_vr`), INT8-quantized parallel projections (`_wTildeQ8`, `_wTildeScales`), FP16 orthogonal centroids (`_centroidsF16`), and ceiling-rounded FP16 residual bounds (`Float32ToFloat16Ceil`) to certify `100%` exact top-k MIPS recall.
   - `HnswVectorIndex` uses contiguous flat adjacency arrays, generation-tagged `[ThreadStatic]` scratch (`HnswSearchScratch`), and struct heaps (`ValueMinHeap`, `ValueMaxHeap`) for `0 B/query` traversal, plus connectivity-preserving tombstone/filtered routing and shadow-rebuild `Compact()`.
   - `VamanaVectorIndex` implements DiskANN-style single-layer graph search rooted at the dataset medoid, two-pass `RobustPrune` ($\alpha$-RNG diversity), adaptive filtered beam search, and shadow-rebuild `Compact()`.
   - `IvfPqIndex` partitions space into `CentroidCount` Voronoi clusters via K-Means or Meta `e-means` (`TrainEMeans`), compresses residuals into sub-vector PQ codes, and supports soft-delete and adaptive `nprobe` `SearchFiltered`.
   - `Int4QuantizedIndex` stores 8x-compressed 4-bit codes (`ScalarAffine`, `HadamardRotated`, or `BitPlanePopcount`) with optional FP32 re-ranking, filtered search, soft-delete, and `Compact()`.

4. **MCP Server Host (`Glacier.Vector.Host`):**
   - `McpServer` implements JSON-RPC 2.0 over stdio (`serverInfo.version == "2.1.0"`) using `Utf8JsonWriter` and `JsonDocument` with source-generated `VectorMcpJsonContext` and zero reflection.
