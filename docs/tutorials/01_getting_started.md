# Tutorial 01: Getting Started with Glacier.Vector

Create an embedded `.NET 10` vector index, add embeddings, and run both exact similarity search and zero-allocation HNSW search in-process.

## What You Build

You store sample vectors in `InMemoryVectorStorage`, search them with `VectorIndex`, and query an `HnswVectorIndex` into a stack-allocated `Span<SearchResult>` buffer.

## Step 1: Create the Project

```powershell
dotnet new console -n VectorQuickstart
cd VectorQuickstart
dotnet add package Glacier.Vector
```

## Step 2: Index and Search Vectors

Replace `Program.cs` with the following example:

```csharp
using Glacier.Vector.Core;
using Glacier.Vector.Index;
using Glacier.Vector.Storage;

const int dim = 128;

using var storage = new InMemoryVectorStorage(dimensions: dim);
using var exactIndex = new VectorIndex(storage, leaveStorageOpen: true);
using var hnsw = new HnswVectorIndex(storage, m: 16, efConstruction: 64);

float[] docA = new float[dim];
docA[0] = 1.0f;
exactIndex.Add(docA, metadata: "Payment gateway retry policy");
hnsw.Add(0, docA);

float[] docB = new float[dim];
docB[1] = 1.0f;
exactIndex.Add(docB, metadata: "Kubernetes ingress TLS config");
hnsw.Add(1, docB);

float[] query = new float[dim];
query[0] = 0.98f;
query[1] = 0.19f;

SearchResult[] exactHits = exactIndex.Search(query, topK: 2);
Console.WriteLine($"Exact top hit: id={exactHits[0].Id}, score={exactHits[0].Score:F4}, meta={exactHits[0].Metadata}");

Span<SearchResult> hnswHits = stackalloc SearchResult[2];
int count = hnsw.Search(query, hnswHits, efSearch: 32);
Console.WriteLine($"HNSW top hit: id={hnswHits[0].Id}, score={hnswHits[0].Score:F4} (returned={count})");
```

## Step 3: Run the Program and Sample Benchmark

```powershell
dotnet run -c Release
```

To run the 100,000-vector single-query and batch scan demo (with automatic NVIDIA CUDA acceleration if present):

```powershell
dotnet run --project samples/Glacier.Vector.Demo/Glacier.Vector.Demo.csproj -c Release -- --headless
```

## Next Steps

- Read the [User Manual](../manual.md) for `MmfVectorStorage`, `PagedVectorStorage`, certified exact `CsvSvdMipsIndex`, `IvfPqIndex`, and 1-bit Hadamard/RaBitQ compression.
- Read [MCP Server Setup](../mcp.md) to expose `add_vector` and `search_vectors` to AI assistants via `Glacier.Vector.Host`.
- Review [Architecture](../architecture.md) for SIMD dispatch (`Vector512`, AVX2 `dp4a`, CUDA PTX) and zero-allocation HNSW heaps.
