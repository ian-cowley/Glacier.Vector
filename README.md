![Glacier.Vector Banner](assets/banner.jpg)

# Glacier.Vector

[![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)](LICENSE)
[![.NET 10+](https://img.shields.io/badge/.NET-10%2B-512bd4.svg)](https://dotnet.microsoft.com/)
[![Native AOT](https://img.shields.io/badge/Native%20AOT-Ready-brightgreen.svg)](https://learn.microsoft.com/dotnet/core/deploying/native-aot/)
[![NuGet Version](https://img.shields.io/nuget/v/Glacier.Vector.svg)](https://www.nuget.org/packages/Glacier.Vector/)
[![NuGet Downloads](https://img.shields.io/nuget/dt/Glacier.Vector.svg)](https://www.nuget.org/packages/Glacier.Vector/)
[![Website](https://img.shields.io/badge/Website-glaciersoftware.dev-06b6d4.svg)](https://glaciersoftware.dev/)
[![Glacier Ecosystem](https://img.shields.io/badge/Glacier-Ecosystem-06b6d4.svg)](https://github.com/ian-cowley/Glacier.Ecosystem)

`Glacier.Vector` is an embedded vector similarity and quantization engine for `.NET 10+`. Instead of standing up an external vector service or marshaling float arrays across HTTP, you get exact scans, HNSW, IVF-PQ, memory-mapped storage, and a stdio MCP server directly inside your application process.

Its compute layer dispatches `Vector512`, AVX2 `dp4a`/FMA, `Vector128`, or direct NVIDIA CUDA PTX (`nvcuda.dll` / `libcuda.so.1`) kernels over contiguous storage chunks. Zero-allocation `HnswVectorIndex` queries run with `0 B` heap allocations via `[ThreadStatic]` scratch heaps, while `CsvSvdMipsIndex` certifies `100.0%` exact top-K inner-product recall while pruning `99.5%–99.8%` of rows.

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

- **Exact & Approximate Indexes:** Choose parallel exact search (`VectorIndex`), certified Cauchy-Schwarz branch-and-bound MIPS (`CsvSvdMipsIndex`), zero-alloc HNSW (`HnswVectorIndex`), or 32x-compressed IVF-PQ (`IvfPqIndex`).
- **Flexible Storage (`IVectorStorage`):** Store vectors in chunked RAM (`InMemoryVectorStorage`), crash-recoverable OS virtual memory (`MmfVectorStorage`), byte-capped LRU disk pages (`PagedVectorStorage`), or packed 1-bit codes (`BinaryVectorStorage`).
- **SIMD & Quantized Kernels:** Accelerate FP32, INT8, UINT4, and Hadamard-rotated 1-bit RaBitQ similarities via AVX-512 / AVX2, or run VRAM-cached `SplitK-FP32` and `dp4a` batch scans on NVIDIA CUDA (`GpuTarget.Auto`).
- **Native AOT MCP Host (`Glacier.Vector.Host`):** Expose `add_vector`, `search_vectors`, and `ping` over stdio JSON-RPC 2.0 with zero reflection.

## Benchmarks

Measured in `Release` on AMD Ryzen AI 9 HX 370 (Zen 5, AVX-512) + NVIDIA RTX 4060 Laptop GPU (`.NET 10.0.15`):

| Workload | Scope | Measured Result | Notes |
| :--- | :--- | ---: | :--- |
| `DistanceKernels` (`1536D`, FP32 / INT8 / UINT4) | Single pair | `61.4 ns` / `15.9 ns` / `4.7 ns` | `16.3` / `62.9` / `213.2 MOps/s` |
| `HnswVectorIndex.Search` (Zero-Alloc) | 10k queries (`2k x 128D`) | `14.1 us/q` (`70,899 QPS`) | `0 B/query` (`[ThreadStatic]` scratch) |
| `IvfPqIndex.Search` (`K=32`, `nprobe=8`) | `2k x 128D` | `10.5 us/q` (`95,258 QPS`) | 32x compressed residuals |
| `CsvSvdMipsIndex.Search` (Exact `topK=10`) | `100k x 768D` / `250k x 384D` | `0.83 ms` / `1.41 ms` | `100.0%` exact recall (`99.5%–99.8%` pruned) |
| Chunk Scan (`1536D`, 100k vecs, cached) | CPU INT8 vs GPU `dp4a` | `2.38 ms` vs `0.81 ms` | CPU FP32: `8.38 ms` |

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
