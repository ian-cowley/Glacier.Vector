![Glacier.Vector Banner](assets/banner.jpg)

# Glacier.Vector

[![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)](LICENSE)
[![.NET 10+](https://img.shields.io/badge/.NET-10%2B-512bd4.svg)](https://dotnet.microsoft.com/)
[![Native AOT](https://img.shields.io/badge/Native%20AOT-Ready-brightgreen.svg)](https://learn.microsoft.com/dotnet/core/deploying/native-aot/)
[![NuGet Version](https://img.shields.io/nuget/v/Glacier.Vector.svg)](https://www.nuget.org/packages/Glacier.Vector/)
[![NuGet Downloads](https://img.shields.io/nuget/dt/Glacier.Vector.svg)](https://www.nuget.org/packages/Glacier.Vector/)
[![Website](https://img.shields.io/badge/Website-glaciersoftware.dev-06b6d4.svg)](https://glaciersoftware.dev/)

`Glacier.Vector` is an embedded vector search engine and similarity toolkit for C# and .NET 10+.

If you are building retrieval-augmented generation (RAG), semantic search, clustering, or local agent memory inside a .NET application, you often have to run an external Python/C++ vector service or marshal large float arrays across HTTP. `Glacier.Vector` keeps indexing, storage, quantization, and search in-process inside a single Native AOT-compatible .NET library—complete with exact scans, HNSW and IVF-PQ indexes, memory-mapped storage for datasets larger than RAM, and an optional stdio MCP server.

Read the background write-up: [I built a zero-dependency C# vector database that saturates DDR5 RAM bandwidth](https://dev.to/iancowley/i-built-a-zero-dependency-c-vector-database-that-saturates-ddr5-ram-bandwidth-5f9a).

## Install

```bash
dotnet add package Glacier.Vector
```

## Quick Start

### Add and Search Embeddings In Memory

```csharp
using Glacier.Vector.Index;
using Glacier.Vector.Storage;

using var storage = new InMemoryVectorStorage(dimensions: 1536);
using var index = new VectorIndex(storage);

float[] docVector = new float[1536];
docVector[0] = 1.0f;
index.Add(docVector, metadata: "Greeting message");

float[] query = new float[1536];
query[0] = 1.0f;
SearchResult[] hits = index.Search(query, topK: 5);

foreach (SearchResult hit in hits)
{
    Console.WriteLine($"ID={hit.Id}, Score={hit.Score:F4}, Metadata={hit.Metadata}");
}
```

### Zero-Allocation HNSW Search & Batch GPU Scan

```csharp
using Glacier.Vector.Compute;
using Glacier.Vector.Core;
using Glacier.Vector.Index;
using Glacier.Vector.Storage;

using var storage = new InMemoryVectorStorage(dimensions: 128);
using var hnsw = new HnswVectorIndex(storage, m: 16, efConstruction: 64);

Span<SearchResult> topK = stackalloc SearchResult[10];
int found = hnsw.Search(new float[128], topK, efSearch: 64);

// Optional 2D batch scan on NVIDIA CUDA (falls back automatically when unavailable)
float[] db = new float[50_000 * 128];
float[] queries = new float[32 * 128];
float[] scores = new float[50_000 * 32];
GpuVectorAccelerator.BatchScanGpu(db, queries, scores, vectorCount: 50_000, dimensions: 128, batchSize: 32, target: GpuTarget.Auto);
```

## What You Can Do

- **Pick exact or approximate search:** Run parallel exact cosine/dot/L2 search (`VectorIndex`), certified 100%-exact Cauchy-Schwarz branch-and-bound MIPS (`CsvSvdMipsIndex` with randomized SVD + orthogonal FP16 centroids + ceiling-rounded FP16 residual norms), zero-allocation HNSW graph search (`HnswVectorIndex`), or 32x-compressed IVF-PQ search (`IvfPqIndex`).
- **Fit your memory budget:** Store vectors in RAM (`InMemoryVectorStorage`), on disk via OS virtual memory (`MmfVectorStorage`), behind a strict byte-capped LRU cache (`PagedVectorStorage`), or as 1-bit packed binary codes (`BinaryVectorStorage`).
- **Compress embeddings without losing speed:** Compute INT8, packed 4-bit UINT4, and Hadamard-rotated 1-bit RaBitQ similarities using vectorized AVX-512 / AVX2 kernels or portable fallbacks.
- **Connect AI coding agents directly:** Run `Glacier.Vector.Host` over stdio JSON-RPC to expose `add_vector`, `search_vectors`, and `ping` via the Model Context Protocol.

## Platform & Compatibility

- Runs on Windows, Linux, and macOS (.NET 10, Native AOT compatible).
- Optional GPU scanning uses NVIDIA CUDA driver bindings (`nvcuda.dll` / `libcuda.so.1`) and falls back automatically to multi-core CPU SIMD when unavailable.
- Caching database chunks in VRAM via `storageId` / `storageVersion` lets GPU `SplitK-FP32` and `dp4a` INT8 scans outrun multi-core CPU SIMD, whereas one-shot uncached INT8 scans pay host-to-device PCIe transfer cost on every call.

## Benchmarks

Measured in Release on **AMD Ryzen AI 9 HX 370 (12C/24T Zen 5, AVX-512) + NVIDIA GeForce RTX 4060 Laptop GPU (8 GB), 31 GB RAM, Windows 11, .NET 10.0.15 (.NET SDK 11.0.100)**:

| Workload | Scope | Measured Result | Notes |
| :--- | :--- | ---: | :--- |
| `DistanceKernels` (`Dim=1536`, FP32 / INT8 / UINT4) | Single pair | **61.4 ns** / **15.9 ns** / **4.7 ns** | 16.3 / **62.9** / **213.2 MOps/s** |
| `HadamardProjection.RotateAndBinarize` | `Dim=1536` (`pad 2048`) | **0.63 us** | **1,574.8 kVec/s** |
| Chunk Scan (`Dim=128`, 100k vecs) | CPU INT8 / GPU SplitK-FP32 / GPU INT8 `dp4a` (cached) | **0.22 ms** / **0.37 ms** / **0.20 ms** | CPU FP32: **1.15 ms**; GPU INT8 incl. H2D: **1.47 ms** |
| Chunk Scan (`Dim=1536`, 100k vecs) | CPU INT8 / GPU SplitK-FP32 / GPU INT8 `dp4a` (cached) | **2.38 ms** / **2.76 ms** / **0.81 ms** | CPU FP32: **8.38 ms**; GPU INT8 incl. H2D: **18.38 ms** |
| `HnswVectorIndex.Search` (Alloc vs Zero-Alloc) | 10k queries (`2k x 128D`) | **15.9 us** (184 B/q) vs **14.1 us** (**0 B/q**) | **62,952** vs **70,899 QPS** |
| `IvfPqIndex.Search` (`K=32`, `nprobe=8`) | `2k x 128D` | **10.5 us/q** | **95,258 QPS** |
| `CsvSvdMipsIndex.Search` (Exact `topK=10`) | `100k x 768D` / `250k x 384D` | **0.83 ms** (`4.78x`) / **1.41 ms** (`6.79x`) | **100.0% exact recall** (`99.5%`–`99.8%` pruned vs `VectorIndex` SIMD) |

Reproduce locally:

```bash
dotnet run --project benchmarks/Glacier.Vector.Benchmarks/Glacier.Vector.Benchmarks.csproj -c Release
```

## Documentation

- [User Manual](docs/manual.md) — storage choices, exact/HNSW/IVF-PQ tuning, distance kernels, Hadamard 1-bit compression, and GPU scans
- [Architecture](docs/architecture.md) — chunk layout, SIMD intrinsics dispatch, zero-alloc HNSW heaps, and CUDA VRAM cache design
- [Benchmarks](docs/benchmarks.md) — complete kernel, scan, HNSW, IVF-PQ, and storage measurements
- [MCP Server Setup](docs/mcp.md) — building and configuring `Glacier.Vector.Host` for MCP clients
- [Changelog](CHANGELOG.md) — release notes

## License & Credits

Licensed under the [MIT License](LICENSE).

Developed by Ian Cowley, Antigravity (Google DeepMind) and Claude.
