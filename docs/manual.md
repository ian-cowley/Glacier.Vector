# Glacier.Vector User Manual

## Contents

1. [Installation](#1-installation)
2. [Storage Backends (`IVectorStorage` & `BinaryVectorStorage`)](#2-storage-backends-ivectorstorage--binaryvectorstorage)
3. [Exact Search (`VectorIndex` & `CsvSvdMipsIndex`)](#3-exact-search-vectorindex--csvsvdmipsindex)
4. [HNSW & Vamana/DiskANN Graph Search (`HnswVectorIndex` & `VamanaVectorIndex`)](#4-hnsw-graph-search-hnswvectorindex)
5. [IVF-PQ & INT4 Compressed Search (`IvfPqIndex` & `Int4QuantizedIndex`)](#5-ivf-pq-compressed-search-ivfpqindex)
6. [Filtered ANN, Soft-Delete & Zero-Downtime `Compact()`](#6-distance-kernels--quantized-dot-products)
7. [Distance Kernels & Quantized Dot Products](#6-distance-kernels--quantized-dot-products)
8. [Hadamard / RaBitQ 1-Bit Compression](#7-hadamard--rabitq-1-bit-compression)
9. [Heterogeneous GPU Acceleration (CUDA, AMD ROCm/HIP, Vulkan)](#8-nvidia-cuda-gpu-acceleration)
10. [Building, Testing & Demo](#9-building--testing--demo)

---

## 1. Installation

```bash
dotnet add package Glacier.Vector
```

For stdio Model Context Protocol integration (`McpServer` exposing `add_vector`, `search_vectors`, and `ping`), see the [MCP Server Setup](mcp.md).

---

## 2. Storage Backends (`IVectorStorage` & `BinaryVectorStorage`)

| Type | Constructor | Backing | Best Fit |
| :--- | :--- | :--- | :--- |
| `InMemoryVectorStorage` | `(int dimensions, int vectorsPerChunk = 65536)` | Fixed-size managed `float[]` chunks | Lowest latency when dataset fits in RAM |
| `MmfVectorStorage` | `(string filePath, int dimensions)` | OS `MemoryMappedFile` (`float*`) + sidecar metadata | Datasets larger than RAM on OSes with virtual memory |
| `PagedVectorStorage` | `(string filePath, int dimensions, int maxMemoryBytes = 256 * 1024)` | Bounded LRU cache over `RandomAccess` disk I/O | Strict RAM caps (`maxMemoryBytes`) or containers without large mmap headroom |
| `BinaryVectorStorage` | `(int dimensions, int initialCapacity = 1024)` | Packed 1-bit `ulong[]` arrays (`32x` smaller than FP32) | Coarse Hamming candidate filtering |

`PagedVectorStorage` aligns page size to exact multiples of `dimensions` so no vector splits across two pages. `MmfVectorStorage` flushes and truncates the backing file cleanly on `Dispose()`.

```csharp
using Glacier.Vector.Index;
using Glacier.Vector.Storage;

using var storage = new PagedVectorStorage("vectors.db", dimensions: 1536, maxMemoryBytes: 512 * 1024);
using var index = new VectorIndex(storage);

var vec = new float[1536];
vec[0] = 1.0f;
index.Add(vec, "Document A");

SearchResult[] hits = index.Search(vec, topK: 5);
```

---

## 3. Exact Search (`VectorIndex` & `CsvSvdMipsIndex`)

### `VectorIndex`

`VectorIndex(IVectorStorage storage, bool leaveStorageOpen = false)` coordinates concurrent readers/writers (`ReaderWriterLockSlim`), splits large scans across thread-pool workers, and merges thread-local top-K bounded heaps.

- Call `index.Add(ReadOnlySpan<float> vector, string metadata)` safely from concurrent threads.
- Pass `leaveStorageOpen: true` if multiple indexes share one `IVectorStorage` lifetime.
- Dispose `VectorIndex` when done to release locks (and underlying storage when `leaveStorageOpen` is `false`).
- Control thread-pool degree of parallelism via `Glacier.Vector.Core.VectorConcurrency.GetEffectiveParallelism(int requested = 0)` (`0` resolves to `Environment.ProcessorCount`).

### `CsvSvdMipsIndex` (Exact Cauchy-Schwarz Branch-and-Bound MIPS)

`CsvSvdMipsIndex` accelerates exact inner-product search (`100.0%` exact top-k recall) over large in-memory or `IVectorStorage` collections by pruning `99.5%–99.8%` of rows before computing exact dot products:

```csharp
using Glacier.Vector.Core;
using Glacier.Vector.Index;
using Glacier.Vector.Storage;

using var storage = new InMemoryVectorStorage(dimensions: 768);
// Populate storage with vectors...

using var mips = new CsvSvdMipsIndex(
    storage,
    rank: 64,
    clusterCount: 256,
    initialCandidateCount: 1024,
    svdPowerIterations: 2,
    kmeansIterations: 5);

SearchResult[] hits = mips.Search(query, topK: 10, out CsvSvdSearchStats stats);
// stats reports RowsEvaluated, PruningRatio, UsedFullScanFallback, CertifiedExact, MaxUnselectedUpperBound
```

- **Constructor parameters:** `rank` (SVD subspace rank, clamped to `[1, Dimensions]`), `clusterCount` (orthogonal k-means clusters, up to `65,535`), `initialCandidateCount` (top candidates selected via 256-bin histogram before branch-and-bound refinement), `svdPowerIterations`, and `kmeansIterations`.
- **Zero-allocation overload:** `int Search(ReadOnlySpan<float> query, Span<SearchResult> destination, out CsvSvdSearchStats stats)` writes results into a caller-provided span using `[ThreadStatic]` scratch buffers.
- **Exact certification:** Uses `Float32ToFloat16Ceil` for residual norm bounds (`rho_i`, `delta_i`) and falls back automatically to an exact scan whenever surviving candidates exceed the branch-and-bound threshold, guaranteeing `CertifiedExact = true`.

---

## 4. HNSW Graph Search (`HnswVectorIndex`)

`HnswVectorIndex` builds a multi-layer Hierarchical Navigable Small World graph over any `IVectorStorage`:

```csharp
using Glacier.Vector.Index;
using Glacier.Vector.Storage;

using var storage = new InMemoryVectorStorage(dimensions: 128);
using var hnsw = new HnswVectorIndex(storage, m: 16, efConstruction: 64, initialCapacity: 4096);

// Populate vectors via hnsw.Add(vector, metadata)
Span<SearchResult> destination = stackalloc SearchResult[10];
int count = hnsw.Search(new float[128], destination, efSearch: 64);
```

### Parameter Tuning
- `m` (default `16`): Max bi-directional links per node. Raising `m` improves recall at higher memory and build cost.
- `efConstruction` (default `64`): Candidate list size during graph insertion.
- `efSearch` (default `64`): Candidate list size during queries. Prefer `Search(ReadOnlySpan<float> query, Span<SearchResult> destination, int efSearch)` on hot paths: it reuses struct heaps and thread-local scratch buffers so query allocations stay at `0 B` per query.

### `VamanaVectorIndex` (DiskANN Graph Index)

`VamanaVectorIndex` implements a single-layer Vamana graph rooted at the dataset medoid with two-pass `RobustPrune` ($\alpha$-RNG angular diversity) and `[ThreadStatic]` beam search (`0 B/query` on `Span<SearchResult>`):

```csharp
using var storage = new InMemoryVectorStorage(dimensions: 128);
using var vamana = new VamanaVectorIndex(storage, maxDegree: 32, buildBeamWidth: 100, alpha: 1.2f, leaveStorageOpen: false);

int id = vamana.Add(vec, "Doc_0");
SearchResult[] hits = vamana.Search(query, topK: 10, beamWidth: 64);
```

---

## 5. IVF-PQ Compressed Search (`IvfPqIndex`)

`IvfPqIndex` partitions vectors across `centroidCount` coarse Voronoi clusters (routed by `L2DistanceSquared`) and encodes each vector into compact sub-vector codebook IDs (`SubVectorDim = 8` by default, yielding 32x compression vs FP32):

```csharp
using Glacier.Vector.Index;

const int dims = 128;
const int count = 2_000;
float[] vectors = new float[count * dims]; // Populate with dataset vectors

using var ivf = new IvfPqIndex(dimensions: dims, centroidCount: 32, subVectorCount: null);
ivf.Train(vectors, vectorCount: count, iterations: 5);

for (int i = 0; i < count; i++)
{
    ivf.Add(vectors.AsSpan(i * dims, dims), $"doc_{i}");
}

SearchResult[] hits = ivf.Search(new float[dims], topK: 10, nprobe: 8);
```

### Parameter Tuning
- `centroidCount` (default `256`): Number of coarse clusters; must be <= training vector count in typical workloads.
- `subVectorCount`: Defaults to `dimensions / 8` when divisible by `8` (`dimensions / 4` or `dimensions` otherwise). `dimensions % subVectorCount == 0` is required.
- `nprobe` (default `16`): Number of nearest coarse centroids inspected per query using precomputed Asymmetric Distance Computation (ADC) lookup tables.

### `Int4QuantizedIndex` (8x INT4 / Bit-Plane `PopCount`)

`Int4QuantizedIndex` packs 4-bit quantized coordinates (2 nibbles/byte) with optional Hadamard rotation (`Int4QuantizationMode.HadamardRotated`), hardware `PopCount` bit-slicing (`Int4QuantizationMode.BitPlanePopcount`), and optional FP32 re-ranking:

```csharp
using var int4 = new Int4QuantizedIndex(dimensions: 128, mode: Int4QuantizationMode.HadamardRotated);
int4.Add(vec, "Document A");
SearchResult[] hits = int4.Search(query, topK: 5, oversampleFactor: 4);
```

### Filtered ANN, Soft-Delete & Zero-Downtime `Compact()`

- **Filtered Search (`SearchFiltered`):** Pass a `VectorBitmaskFilter` (`ReadOnlySpan<ulong>`) or `VectorFilterPredicate` (`(id, meta) => ...`) to `VectorIndex`, `HnswVectorIndex`, `VamanaVectorIndex`, `IvfPqIndex`, or `Int4QuantizedIndex`. Below `5%` selectivity, bitmask searches automatically switch to direct `TrailingZeroCount` SIMD scans; above `5%`, graph indexes traverse through all active edges while admitting only matching items.
- **Soft-Delete & Compaction:** Call `Delete(id)` / `IsDeleted(id)` (`ActiveCount`, `DeletedCount`) for instant exclusion without blocking readers, and call `Compact()` to rebuild compacted arrays/graphs off-lock before atomically swapping state.

---

## 6. Distance Kernels & Quantized Dot Products

All static helpers in `Glacier.Vector.Compute.DistanceKernels` automatically select AVX-512, AVX2/FMA (`vpmaddubsw` + `vpmaddwd`), `Vector128`, or portable 32-bit SWAR paths:

- **FP32:** `DotProduct`, `CosineDistance`, `CosineDistanceUnnormalized`, `L2Distance`, `L2DistanceSquared`
- **Binary (64-bit / 32-bit packed):** `PackBinaryVector`, `HammingDistance`
- **Signed INT8:** `DotInt8`, `SumInt8`, `DotInt8Quantized` (supports scaled `(scaleA, scaleB)` inputs), `DotFloatInt8`
- **Packed UINT4 & Bit-Plane `PopCount`:** `PackUInt4`, `PackUInt4Affine`, `DotUInt4Packed`, `SumUInt4Packed`, `DotUInt4PackedQuantized`, `DotFloatUInt4Asymmetric`, `PackUInt4BitPlanes`, `DotBitPlanePopcount4`, `SumBitPlane4`

---

## 7. Hadamard / RaBitQ 1-Bit Compression

`HadamardProjection` orthogonalizes coordinate outliers via Fast Walsh-Hadamard Transform before 1-bit binarization:

```csharp
using Glacier.Vector.Compute;

const int dim = 1536;
int padded = HadamardProjection.GetPaddedDimension(dim);       // Next power of 2 (2048)
int words = HadamardProjection.GetPackedWordCount(dim);        // Packed 64-bit word count
float[] signs = new float[padded];
HadamardProjection.GenerateSigns(signs, seed: 42UL);

float[] vec = new float[dim];
float[] query = new float[dim];
ulong[] dbBits = new ulong[words];
ulong[] qBits = new ulong[words];

BinaryRotationMetadata dbMeta = HadamardProjection.RotateAndBinarize(vec, signs, dbBits);
HadamardProjection.RotateAndBinarize(query, signs, qBits);

float estCosine = HadamardProjection.EstimateCosineFromHamming(qBits, dbBits, dim);
```

Additional helpers include `ApplyFwhtInPlace`, `ApplyRandomRotation`, `ApplyRandomRotationInverse`, `EstimateAsymmetricDotProduct`, and `EstimateAsymmetricCosine`.

---

## 8. Heterogeneous GPU Acceleration (CUDA, AMD ROCm/HIP, Vulkan, Apple Metal 4)

`GpuVectorAccelerator` integrates `Glacier.Gpu v2.1.0` (`PinnedHostBuffer<T>`, `GpuBuffer<T>`, `GpuBufferPool<T>`, `DeviceSync`, `HsacoBundle`, `MetalDriver.NativeRuntime`) across four hardware backends:

- **NVIDIA CUDA (`GpuTarget.Nvidia`):** Direct PTX/SASS execution via `nvcuda.dll` / `libcuda.so.1` (`SplitK-FP32` and `dp4a.s32.s32` INT8).
- **AMD ROCm/HIP (`GpuTarget.Amd`):** Multi-arch Code Object V5 `glacier_vector_kernels.hsaco` (`gfx1100`, `gfx1150`, `gfx1200`, `gfx1201`, `gfx90a`, `gfx942`, `gfx950`) via `AmdRdnaEngine`, falling back to AMD Vulkan compute if HIP is unavailable.
- **Universal Vulkan (`GpuTarget.Vulkan`):** Embedded SPIR-V 1.3 workgroup-cooperative shaders via `VulkanEngine`.
- **Apple Silicon Metal 4 (`GpuTarget.Metal`):** Runtime-compiled MSL Split-K FP32, L2, and INT8 scan kernels over zero-copy `MTLResourceStorageModeShared` UMA buffers (`MetalVectorBackend`).
- **Dual-GPU (`GpuTarget.DualGpu`):** Partitions large vector scans concurrently across NVIDIA and AMD GPUs when both are present.
- **`ReleaseGpuResources()`:** Releases pooled buffers, pipelines, streams, and VRAM cache entries cleanly across all backends (also registered on `AppDomain.CurrentDomain.ProcessExit`).

---

## 9. Building, Testing & Demo

```bash
dotnet build -c Release
dotnet test -c Release --no-build
dotnet run --project samples/Glacier.Vector.Demo/Glacier.Vector.Demo.csproj -c Release
```

*(Note: if a live MCP host process locks `src/Glacier.Vector.Host/bin/Release/net10.0/`, run `dotnet test -c Debug`.)*
