# Tutorial 02: Glacier.Vector v2.0.0 Deep Dive

`Glacier.Vector` `2.0.0` pairs zero-allocation graph indexes (`HnswVectorIndex`, `VamanaVectorIndex`) with certified exact branch-and-bound MIPS (`CsvSvdMipsIndex`), quantized 8x/32x storage (`Int4QuantizedIndex`, `IvfPqIndex`), and heterogeneous GPU scans via `Glacier.Gpu 2.0.0`. This guide walks through hot-path zero-alloc queries, filtered ANN with online `Compact()`, and quantization choices.

## 1. Zero-Allocation Graph Search (`HnswVectorIndex` & `VamanaVectorIndex`)

Both `HnswVectorIndex` and `VamanaVectorIndex` keep `[ThreadStatic]` visited tags and struct heaps so `Span<SearchResult>` query overloads allocate `0 B` on the managed heap after warmup. Choose `HnswVectorIndex` for multi-layer small-world speed, or `VamanaVectorIndex` when you want single-layer medoid-rooted traversal with $\alpha$-RNG `RobustPrune` angular diversity.

```csharp
using Glacier.Vector.Index;
using Glacier.Vector.Storage;

const int dim = 128;
using var storage = new InMemoryVectorStorage(dimensions: dim);
using var vamana = new VamanaVectorIndex(
    storage,
    maxDegree: 32,
    buildBeamWidth: 100,
    alpha: 1.2f,
    metric: VectorDistanceMetric.Cosine,
    leaveStorageOpen: false);

float[] v = new float[dim];
v[0] = 1.0f;
int id0 = vamana.Add(v, "doc-0");

// Pre-allocate once and reuse across queries for 0 B steady-state search allocations
SearchResult[] hits = new SearchResult[8];
int found = vamana.Search(v, hits.AsSpan(), beamWidth: 48);
```

When RAM is tighter than your embeddings budget, swap `InMemoryVectorStorage` for `MmfVectorStorage` (OS virtual memory mapped) or `PagedVectorStorage` (bounded LRU disk cache aligned so vectors never split across page boundaries).

## 2. Filtered ANN, Soft-Deletes, and Zero-Downtime `Compact()`

Production indexes rarely stay append-only. Mark stale vectors via `Delete(id)` without stalling concurrent readers (`ActiveCount`, `DeletedCount`), filter queries with either `VectorBitmaskFilter` or a predicate delegate, and reclaim tombstone slots off-lock via `Compact()`.

```csharp
using Glacier.Vector.Index;
using Glacier.Vector.Storage;

using var storage = new InMemoryVectorStorage(dimensions: 64);
using var hnsw = new HnswVectorIndex(storage, m: 16, efConstruction: 64, initialCapacity: 1024, leaveStorageOpen: false);

for (int i = 0; i < 100; i++)
{
    var vec = new float[64];
    vec[i % 64] = 1.0f;
    hnsw.Add(vec, i % 2 == 0 ? "tier:pro" : "tier:free");
}

hnsw.Delete(0);
SearchResult[] proHits = hnsw.SearchFiltered(new float[64], topK: 5, (_, meta) => meta == "tier:pro");

// Rebuilds compacted adjacency off-lock and swaps state atomically
hnsw.Compact();
```

Below `5%` filter selectivity, bitmask searches skip graph hops and run direct `TrailingZeroCount` SIMD scans; above `5%`, graph traversal routes through active neighbors and admits matching candidates.

## 3. Quantized Compression (`Int4QuantizedIndex` & `IvfPqIndex`) and Exact MIPS (`CsvSvdMipsIndex`)

Pick the index matching your recall-to-memory trade-off:

| Index | Compression vs FP32 | Recall / Guarantee | Primary Knob |
| :--- | :--- | :--- | :--- |
| `CsvSvdMipsIndex` | Exact (low-rank SVD bounds) | `100.0%` certified exact MIPS | `rank`, `clusterCount`, `initialCandidateCount` |
| `Int4QuantizedIndex` | `8x` (2 nibbles/byte) | Approximate, optional FP32 rerank | `Int4QuantizationMode` (`HadamardRotated`, `BitPlanePopcount`) |
| `IvfPqIndex` | `32x` (`SubVectorDim = 8`) | Coarse Voronoi + ADC lookup tables | `centroidCount`, `nprobe` |

```csharp
using var int4 = new Int4QuantizedIndex(dimensions: 128, mode: Int4QuantizationMode.HadamardRotated);
int4.Add(v, "vec-0");
SearchResult[] approx = int4.Search(v, topK: 5, oversampleFactor: 4);

using var exactMips = new CsvSvdMipsIndex(storage, rank: 16, clusterCount: 8, initialCandidateCount: 32);
SearchResult[] certified = exactMips.Search(v, topK: 5, out CsvSvdSearchStats stats);
// stats.CertifiedExact == true
```

## 4. Heterogeneous GPU Batch Scans (`GpuVectorAccelerator`)

`GpuVectorAccelerator` routes large batch similarity scans across `GpuTarget.Nvidia` (PTX + `dp4a` INT8), `GpuTarget.Amd` (multi-arch COv5 `glacier_vector_kernels.hsaco` or AMD Vulkan), `GpuTarget.Vulkan`, and `GpuTarget.DualGpu`. Call `GpuVectorAccelerator.ReleaseGpuResources()` on controlled shutdowns if you want pooled VRAM caches freed ahead of process exit.

## 5. Debugging Pitfalls

- **Sharing one `IVectorStorage` with `leaveStorageOpen: false`:** Disposing the first index disposes the underlying `IVectorStorage` out from under the second index. Pass `leaveStorageOpen: true` whenever multiple indexes share one store.
- **Calling `IvfPqIndex.Add` before `Train`:** `IvfPqIndex` needs coarse centroids and PQ codebooks trained on representative vectors (`ivf.Train(...)`) before encoding vectors; `Dimensions` must also divide evenly by `SubVectorCount`.
- **Measuring `Search` heap allocations on the array-returning overload:** `Search(query, topK)` allocates a fresh `SearchResult[]` each call—prefer `Search(query, Span<SearchResult> destination, ...)` in `GC.GetAllocatedBytesForCurrentThread()` checks.
- **Running `Release` tests while `Glacier.Vector.Host` is live:** An active MCP server locks the Release host binary on Windows; stop the host or test `-c Debug` locally.

## Next Step

Run the non-GPU `Glacier.Vector` suite in Release mode:

```powershell
dotnet test Glacier.Vector.slnx -c Release -p:NuGetAudit=false --filter "Hardware!=Gpu"
```
