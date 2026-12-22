![Glacier.Vector Banner](assets/banner.jpg)

# Glacier.Vector

[![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)](LICENSE)
[![.NET 10+](https://img.shields.io/badge/.NET-10%2B-512bd4.svg)](https://dotnet.microsoft.com/)
[![Native AOT](https://img.shields.io/badge/Native%20AOT-Ready-brightgreen.svg)](https://learn.microsoft.com/dotnet/core/deploying/native-aot/)
[![NuGet Version](https://img.shields.io/nuget/v/Glacier.Vector.svg)](https://www.nuget.org/packages/Glacier.Vector/)
[![NuGet Downloads](https://img.shields.io/nuget/dt/Glacier.Vector.svg)](https://www.nuget.org/packages/Glacier.Vector/)
[![Website](https://img.shields.io/badge/Website-glaciersoftware.dev-06b6d4.svg)](https://glaciersoftware.dev/)
[![Glacier Ecosystem](https://img.shields.io/badge/Glacier-Ecosystem-06b6d4.svg)](https://github.com/ian-cowley/Glacier.Ecosystem)

`Glacier.Vector` (`v2.1.0`) is an embedded vector similarity and quantization engine for `.NET 10+`. Instead of standing up an external vector service or marshaling float arrays across HTTP, you get exact scans, HNSW, Vamana/DiskANN, IVF-PQ, 4-bit INT4/RaBitQ quantization, filtered ANN search, memory-mapped storage, and a stdio MCP server directly inside your application process.

Its compute layer dispatches `Vector512`, AVX2 `dp4a`/FMA, ARM64 NEON (`AdvSimd` / `Vector128`), or heterogeneous GPU kernels via `Glacier.Gpu v2.1.0` across NVIDIA CUDA PTX, AMD ROCm/HIP (`gfx1150` COv5 `.hsaco`), Vulkan SPIR-V, and Apple Silicon Metal 4 (`Apple11` zero-copy UMA via `MetalVectorBackend`) over contiguous storage chunks. Zero-allocation `HnswVectorIndex` and `VamanaVectorIndex` queries run with `0 B` heap allocations via `[ThreadStatic]` scratch heaps, while `CsvSvdMipsIndex` certifies `100.0%` exact top-K inner-product recall while pruning `99.5%–99.8%` of rows.

![Glacier.Vector Overview](assets/overview.jpg)

## Quick Start

```bash
dotnet add package Glacier.Vector
```

Add embeddings to RAM and run exact or zero-allocation HNSW similarity search:

```csharp
using Glacier.Vector.Core;
using Glacier.Vector.Index;
using Glacier.Vector.Storage;

using var storage = new InMemoryVectorStorage(dimensions: 128);
using var exact = new VectorIndex(storage, leaveStorageOpen: true);
using var hnsw = new HnswVectorIndex(storage, m: 16, efConstruction: 64);

float[] doc = new float[128];
doc[0] = 1.0f;
exact.Add(doc, metadata: "Greeting message");
hnsw.Add(0, doc);

float[] query = new float[128];
query[0] = 1.0f;
SearchResult[] exactHits = exact.Search(query, topK: 5);

Span<SearchResult> hnswHits = stackalloc SearchResult[5];
int found = hnsw.Search(query, hnswHits, efSearch: 64);
```

## Capabilities & Highlights

- **Exact & Approximate Indexes:** Choose parallel exact search (`VectorIndex`), certified Cauchy-Schwarz branch-and-bound MIPS (`CsvSvdMipsIndex`), zero-alloc HNSW (`HnswVectorIndex`), DiskANN/Vamana (`VamanaVectorIndex` with `RobustPrune` & beam search), 32x-compressed IVF-PQ (`IvfPqIndex` with `TrainEMeans`), or 8x-compressed INT4/bit-plane `PopCount` (`Int4QuantizedIndex`).
- **Filtered ANN & Online Compaction:** Run inline pre-filtered and adaptive bitmask post-filtered queries (`SearchFiltered`), soft-delete vectors (`Delete`), and reclaim space with zero-downtime `Compact()`.
- **Flexible Storage (`IVectorStorage`):** Store vectors in chunked RAM (`InMemoryVectorStorage`), crash-recoverable OS virtual memory (`MmfVectorStorage`), byte-capped LRU disk pages (`PagedVectorStorage`), or packed 1-bit codes (`BinaryVectorStorage`).
- **SIMD & Heterogeneous GPU (`Glacier.Gpu v2.1.0`):** Accelerate FP32, INT8, UINT4, and Hadamard-rotated 1-bit RaBitQ similarities via AVX-512 / AVX2 / ARM64 NEON, or dispatch cached device scans across NVIDIA CUDA (`GpuTarget.Nvidia`), AMD ROCm/HIP (`GpuTarget.Amd`, COv5 `.hsaco`), universal Vulkan (`GpuTarget.Vulkan`), Apple Silicon Metal 4 (`GpuTarget.Metal`, `Apple11` UMA), and `GpuTarget.DualGpu`.
- **Native AOT MCP Host (`Glacier.Vector.Host`):** Expose `add_vector`, `search_vectors`, and `ping` over stdio JSON-RPC 2.0 with `IsAotCompatible`, `EnableTrimAnalyzer`, `EnableAotAnalyzer`, and zero reflection.

## Benchmarks (`v2.1.0`)

Measured in `Release` on Windows 11 (`AMD Ryzen AI 9 HX 370` Zen 5 AVX-512, `NVIDIA RTX 4060 Laptop GPU`, `AMD Radeon 890M`) and macOS 27.3 (`Apple M6` 12C ARM64 NEON, Metal 4 `Apple11`, `32 GiB` UMA):

| Workload | Scope | Measured Result | Notes |
| :--- | :--- | ---: | :--- |
| `DistanceKernels` (`1536D`, FP32 / INT8 / UINT4) | Single pair | `61.4 ns` / `15.9 ns` / `4.7 ns` | `16.3` / `62.9` / `213.2 MOps/s` |
| `HnswVectorIndex.Search` (Zero-Alloc) | 10k queries (`2k x 128D`) | `14.1 us/q` (`70,899 QPS`) | `0 B/query` (`[ThreadStatic]` scratch) |
| `IvfPqIndex.Search` (`K=32`, `nprobe=8`) | `2k x 128D` | `10.5 us/q` (`95,258 QPS`) | 32x compressed residuals |
| `CsvSvdMipsIndex.Search` (Exact `topK=10`) | `100k x 768D` / `250k x 384D` | `0.83 ms` / `1.41 ms` | `100.0%` exact recall (`99.5%–99.8%` pruned) |
| `VamanaVectorIndex.Search` (Zero-Alloc) | 1k queries (`2k x 128D`, `R=24, L=80`) | `40.2 us/q` (`24,860 QPS`) | `99.5%` Recall@10; `Compact()` `302.4 ms` |
| `Int4QuantizedIndex.Search` (8x INT4) | `2k x 128D` (`HadamardRotated`) | `25.2 us/q` (`39,717 QPS`) | `ScalarAffine`: `37.1 us/q`; `BitPlanePopcount`: `44.1 us/q` |
| `HnswVectorIndex.SearchFiltered` | `2k x 128D` (`2%` vs `50%` selectivity) | `5.7 us/q` vs `103.8 us/q` | Bitmask direct scan vs inline pre-filter |
| Chunk Scan (`100k x 1536D`, cached) | CUDA / Vulkan / AMD-HIP (`gfx1150`) | `3.06 ms` / `2.80 ms` / `7.77 ms` | CUDA `dp4a` INT8: `0.81 ms`; CPU INT8: `2.38 ms` |
| Apple M6 Metal 4 Cached UMA (`N=32,768, D=128`) | INT8 Dot / FP32 Dot (auto split-K) / FP32 L2 | **205.76** / **165.04** / **151.53 M vec/s** | `0.159` / `0.199` / `0.216 ms` (`84.50` / `77.58 GB/s` FP32) |

## Go Deeper

- [Getting Started Tutorial](docs/tutorials/01_getting_started.md) — First exact and HNSW vector index in 5 minutes
- [User Manual](docs/manual.md) — Storage backends, HNSW/IVF-PQ/CsvSvd tuning, Hadamard compression, and GPU batch scans
- [Architecture](docs/architecture.md) — Chunk layout, SIMD dispatch, zero-alloc heaps, and CUDA VRAM caching
- [Benchmarks](docs/benchmarks.md) — Complete kernel, scan, HNSW, IVF-PQ, and storage measurements
- [MCP Server Setup](docs/mcp.md) · [Sample Demo](samples/Glacier.Vector.Demo/Program.cs) · [Changelog](CHANGELOG.md)

## Part of the Glacier Ecosystem

`Glacier.Vector` powers semantic recall across the **[Glacier Ecosystem](https://github.com/ian-cowley/Glacier.Ecosystem)**:

- [Glacier.Rag](https://github.com/ian-cowley/Glacier.Rag) — Combines `HnswVectorIndex` with `Glacier.Graph` CSR traversal for GraphRAG
- [Glacier.MemEx](https://github.com/ian-cowley/Glacier.MemEx) — Two-tier Hadamard 1-bit + FP32 episodic trace recall
- [Glacier.Bundle](https://github.com/ian-cowley/Glacier.Bundle) — Compiles vector hits alongside tabular, graph, and Markdown slices
- [Glacier.Graph](https://github.com/ian-cowley/Glacier.Graph) — Companion Forward-Star & CSR graph database

## Credits & Support

Created by **Ian Cowley** — **[Glacier Software](https://glaciersoftware.dev/)** · Developed with Antigravity (Google DeepMind) and Claude · [MIT License](LICENSE)

- **Website & Docs:** [glaciersoftware.dev](https://glaciersoftware.dev/)
- **All Repositories:** [github.com/ian-cowley](https://github.com/ian-cowley)
- **GitHub Sponsors:** [github.com/sponsors/ian-cowley](https://github.com/sponsors/ian-cowley)
- **Buy Me a Coffee:** [buymeacoffee.com/glaciersoftware](https://buymeacoffee.com/glaciersoftware)
