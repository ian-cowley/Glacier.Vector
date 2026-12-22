# Glacier.Vector Benchmarks (`v2.1.0`)

All measurements below were captured directly from `Glacier.Vector.Benchmarks` and the Apple Silicon M6 hardware suite in Release mode without external or approximated competitor numbers.

## Test Environments

- **Windows 11 Workstation:** AMD Ryzen AI 9 HX 370 w/ Radeon 890M (12 physical cores / 24 logical threads, Zen 5, AVX-512), NVIDIA GeForce RTX 4060 Laptop GPU (8 GB GDDR6) & AMD Radeon 890M Integrated GPU (RDNA 3.5, `gfx1150`, Wave32), 31 GB RAM, Microsoft Windows NT `10.0.26300.0`, `.NET 10.0.16` (`.NET SDK 11.0.100`).
- **Apple Silicon M6 Mac Mini:** Apple M6 (12 cores: 2 Super + 4 Performance + 6 Efficiency, `AdvSimd.Arm64`), 12-core Apple M6 GPU (`MTLGPUFamilyApple11`, `SupportsMetal4=True`), `32 GiB` Unified Memory (`MTLResourceStorageModeShared`), `macOS 27.3.0` (`Arm64`), `.NET 10.0.16` (Release Arm64).
- **Command:**

```bash
dotnet run --project benchmarks/Glacier.Vector.Benchmarks/Glacier.Vector.Benchmarks.csproj -c Release
```

## 1. SIMD FP32 Distance Kernels (`1,000,000` iterations)

| Dimension | `DotProduct` | `CosineDistance` | `L2Distance` | `L2DistanceSquared` |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 259.2 MOps/s | 260.2 MOps/s | 239.0 MOps/s | 246.4 MOps/s |
| 128 | 170.3 MOps/s | 171.4 MOps/s | 145.8 MOps/s | 135.3 MOps/s |
| 768 | 32.2 MOps/s | 33.0 MOps/s | 32.5 MOps/s | 32.7 MOps/s |
| 1536 | 16.7 MOps/s | 16.6 MOps/s | 16.5 MOps/s | 16.4 MOps/s |

## 2. Quantized Dot Products: FP32 vs. INT8 vs. Packed UINT4 (`1,000,000` iterations)

| Dimension | `DotProduct` (FP32) | `DotInt8` | `DotUInt4Packed` |
| ---: | ---: | ---: | ---: |
| 64 | 4.0 ns (249.4 MOps/s) | 1.7 ns (580.1 MOps/s) | 1.4 ns (694.6 MOps/s) |
| 128 | 6.1 ns (164.7 MOps/s) | 2.0 ns (496.2 MOps/s) | 1.9 ns (537.5 MOps/s) |
| 768 | 26.0 ns (38.5 MOps/s) | 7.8 ns (128.1 MOps/s) | 3.6 ns (277.6 MOps/s) |
| 1536 | 61.4 ns (16.3 MOps/s) | 15.9 ns (62.9 MOps/s) | 4.7 ns (213.2 MOps/s) |

## 3. Hadamard FWHT & RaBitQ 1-Bit Rotation (`50,000` iterations)

| Dimension (Padded) | `ApplyFwhtInPlace` | `RotateAndBinarize` |
| ---: | ---: | ---: |
| 128 (128) | 0.02 us (41,837.5 kVec/s) | 0.06 us (17,299.8 kVec/s) |
| 768 (1024) | 0.16 us (6,192.2 kVec/s) | 0.35 us (2,850.6 kVec/s) |
| 1536 (2048) | 0.37 us (2,686.5 kVec/s) | 0.63 us (1,574.8 kVec/s) |
| 4096 (4096) | 0.75 us (1,328.8 kVec/s) | 1.32 us (755.1 kVec/s) |

## 4. `100,000`-Vector Chunk Scans: Multi-Core CPU SIMD vs. NVIDIA RTX 4060

| Dimension | CPU SIMD FP32 | CPU SIMD INT8 | GPU SplitK-FP32 (Cached VRAM) | GPU `dp4a` INT8 (Cached VRAM) | GPU `dp4a` INT8 (Uncached incl. H2D) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 1.15 ms (86.8 M vec/s) | 0.22 ms (459.5 M vec/s) | 0.37 ms (267.6 M vec/s) | **0.20 ms** (490.4 M vec/s) | 1.47 ms (68.2 M vec/s) |
| 1536 | 8.38 ms (11.9 M vec/s) | 2.38 ms (42.0 M vec/s) | 2.76 ms (36.2 M vec/s) | **0.81 ms** (123.5 M vec/s) | 18.38 ms (5.4 M vec/s) |

When the database stays resident in VRAM via `storageId` and `storageVersion`, `uint4` vectorized `dp4a` beats multi-core CPU SIMD INT8 at both `128D` (`0.20 ms` vs `0.22 ms`) and `1536D` (`0.81 ms` vs `2.38 ms`, `2.94x` faster), while cached `SplitK-FP32` beats CPU FP32 by `3.11x` at `128D` and `3.04x` at `1536D`. Uncached one-shot INT8 scans still spend most of their time crossing PCIe (`12.8 MB` at `128D`, `153.6 MB` at `1536D`), so uncached queries belong on CPU SIMD INT8.

## 5. HNSW Search & Allocations (`10,000` queries, `2,000 x 128D`, `topK=10, efSearch=64`)

| Mode | Throughput | Latency | Allocated per Query |
| :--- | ---: | ---: | ---: |
| `Search(query, 10, efSearch: 64)` | 62,952 QPS | 15.9 us | 184.0 B (`1,840,000 B` total) |
| `Search(query, Span<SearchResult>, efSearch: 64)` | **70,899 QPS** | **14.1 us** | **0.0 B** (`0 B` total) |

## 6. Storage Backends & IVF-PQ Index (`2,000 x 128D`, `topK=10`)

| Engine | Setup / Ingest | Search / Scan Latency | Throughput |
| :--- | ---: | ---: | ---: |
| `InMemoryVectorStorage` + `VectorIndex` | 0.28 ms ingest | 14.8 us/q | 67,543 QPS |
| `MmfVectorStorage` + `VectorIndex` | 1.39 ms ingest | 12.8 us/q | 78,013 QPS |
| `PagedVectorStorage` (`256 KB` LRU) + `VectorIndex` | 6.20 ms ingest | 783.5 us/q | 1,276 QPS |
| `BinaryVectorStorage` (`HammingDistance` scan) | 0.09 ms ingest | 31.9 us/q | 31,334 QPS |
| `IvfPqIndex` (`K=32`, `nprobe=8`) | 25.4 ms train / 13.5 ms add | **10.5 us/q** | **95,258 QPS** |

## 7. Exact CSV-SVD Cauchy-Schwarz Branch-and-Bound MIPS (`CsvSvdMipsIndex`, `100K` – `250K` Vectors)

Measured across `24` structured queries (`topK = 10`) comparing exact `VectorIndex` multi-core CPU AVX-512 brute-force scan against `CsvSvdMipsIndex` (with ceiling-rounded FP16 `rho_i`/`delta_i` residual norms and automatic exact fallback):

| Dataset & Parameters | Build Time | Brute-Force CPU SIMD | `CsvSvdMipsIndex` Exact | Speedup | Pruned (Avg Eval) | Exact Top-10 Recall |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `100,000 x 384D` (`r=48, K=256`) | `0.15 s` | `3.96 ms` | **1.05 ms** | **3.78x** | `99.5%` (`512` rows) | **24/24 (100.0%)** |
| `100,000 x 768D` (`r=64, K=256`) | `0.21 s` | `3.95 ms` | **0.83 ms** | **4.78x** | `99.5%` (`512` rows) | **24/24 (100.0%)** |
| `250,000 x 384D` (`r=48, K=512`) | `0.40 s` | `9.55 ms` | **1.41 ms** | **6.79x** | `99.8%` (`512` rows) | **24/24 (100.0%)** |
| `250,000 x 768D` (`r=64, K=512`) | `1.34 s` | `12.68 ms` | **2.61 ms** | **4.86x** | `99.8%` (`541` rows) | **24/24 (100.0%)** |

## 8. Vamana, INT4, Filtered ANN, Compaction & Heterogeneous GPU (`--v2`)

Measured in `Release` mode (`.NET 10.0.16`, `dotnet run --project benchmarks/Glacier.Vector.Benchmarks/Glacier.Vector.Benchmarks.csproj -c Release -- --v2`):

| Workload | Configuration / Scope | Measured Result | Notes |
| :--- | :--- | ---: | :--- |
| `VamanaVectorIndex` (Build & Zero-Alloc Search) | `2,000 x 128D` (`R=24, L=80, alpha=1.2`, `1,000` queries) | `40.2 us/q` (**24,860 QPS**) | Build `543.2 ms`; `99.5%` Recall@10 |
| `Int4QuantizedIndex` (`ScalarAffine`) | `2,000 x 128D` (`1,000` queries, 8x compression) | `37.1 us/q` (**26,950 QPS**) | Ingest `4.5 ms` |
| `Int4QuantizedIndex` (`HadamardRotated`) | `2,000 x 128D` (`1,000` queries, 8x compression) | `25.2 us/q` (**39,717 QPS**) | Ingest `5.9 ms` |
| `Int4QuantizedIndex` (`BitPlanePopcount`) | `2,000 x 128D` (`1,000` queries, `PopCount`) | `44.1 us/q` (**22,698 QPS**) | Ingest `5.2 ms` |
| `HnswVectorIndex.SearchFiltered` (`2%` selectivity) | `2,000 x 128D` (`VectorBitmaskFilter`) | **5.7 us/q** | Adaptive direct bitmask SIMD scan |
| `HnswVectorIndex.SearchFiltered` (`50%` selectivity) | `2,000 x 128D` (`VectorBitmaskFilter`) | `103.8 us/q` | Inline pre-filtered graph traversal |
| `VamanaVectorIndex.Compact()` | `25%` deleted of `2,000 x 128D` (`Active=1500`) | `302.4 ms` | Shadow-rebuild zero-downtime swap |
| Chunk Scan (`100k x 1536D`, cached VRAM) | NVIDIA CUDA (`GpuTarget.Nvidia`) | **3.06 ms** (`32.7 M vec/s`) | `Glacier.Gpu` `GpuBufferPool<byte>` |
| Chunk Scan (`100k x 1536D`, cached VRAM) | AMD ROCm/HIP (`GpuTarget.Amd`, `gfx1150` COv5) | **7.77 ms** (`12.9 M vec/s`) | Wave32 Split-K `.hsaco` over LPDDR5x UMA |
| Chunk Scan (`100k x 1536D`, cached VRAM) | Universal Vulkan (`GpuTarget.Vulkan`, RTX 4060) | **2.80 ms** (`35.7 M vec/s`) | Workgroup-cooperative SPIR-V 1.3 |

## 9. Apple Silicon M6 Metal 4 Cached UMA Vector Scans (`v2.1.0`, `N=32,768, D=128`)

Measured on Apple M6 Mac Mini (`MTLGPUFamilyApple11`, `32 GiB` Unified Memory, `macOS 27.3.0`, `.NET 10.0.16` Arm64 Release) via `MetalVectorBackend` (`GpuTarget.Metal`) over cached `MTLResourceStorageModeShared` UMA buffers:

| Benchmark | Shape | Warmup / Iters | Median | Mean | p95 | Throughput | Bandwidth | Notes |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `int8_dot_scan` | `N=32,768, D=128` | 5 / 30 | `0.1593 ms` | `0.1515 ms` | `0.1670 ms` | **`205.76 M vec/s`** | `26.34 GB/s` | Cached UMA INT8 |
| `dot_scan_fp32_public` | `N=32,768, D=128` | 5 / 30 | `0.1986 ms` | `0.2018 ms` | `0.2193 ms` | **`165.04 M vec/s`** | **`84.50 GB/s`** | Cached UMA `ScanChunkGpu` (auto split-K) |
| `dot_scan_splitk_fp32` | `N=32,768, D=128` | 5 / 30 | `0.2046 ms` | `0.2030 ms` | `0.2184 ms` | **`160.20 M vec/s`** | `82.02 GB/s` | Cached UMA `splitK=true` |
| `l2_scan_fp32` | `N=32,768, D=128` | 5 / 30 | `0.2162 ms` | `0.2121 ms` | `0.2238 ms` | **`151.53 M vec/s`** | **`77.58 GB/s`** | Cached UMA L2 `splitK=true` |
| `dot_scan_nosplitk_fp32` | `N=32,768, D=128` | 5 / 30 | `0.2362 ms` | `0.2338 ms` | `0.2626 ms` | `138.70 M vec/s` | `71.01 GB/s` | Cached UMA `splitK=false` |
