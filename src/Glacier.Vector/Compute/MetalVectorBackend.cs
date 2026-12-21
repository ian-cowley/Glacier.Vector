using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Versioning;
using System.Threading;
using Glacier.Gpu.Drivers;

namespace Glacier.Vector.Compute;

/// <summary>
/// Bare-metal Apple Silicon Metal compute backend for Glacier.Vector.
/// Uses <see cref="MetalDriver.NativeRuntime"/> (<see cref="IMetalRuntime"/> from <c>Glacier.Gpu 2.0.0</c>)
/// with runtime-compiled MSL shaders and zero-copy <c>MTLResourceStorageModeShared</c> UMA buffers.
/// Strictly isolated behind <c>OperatingSystem.IsMacOS()</c> and <see cref="MethodImplOptions.NoInlining"/>
/// so Windows and Linux never probe Apple Objective-C or Metal frameworks.
/// </summary>
internal static unsafe class MetalVectorBackend
{
    private const int MaxCacheSlots = 16;
    private const ulong DefaultCacheBudgetBytes = 512UL * 1024 * 1024;
    private const uint MaxGridDimY = 65535;
    private const uint PreferredThreadgroupWidth = 256;

    internal const string MslKernelSource = """
        #include <metal_stdlib>
        #include <metal_simdgroup>
        using namespace metal;

        struct ScanParams
        {
            uint vectorCount;
            uint dims;
        };

        struct Int8ScanParams
        {
            uint vectorCount;
            uint dimsDiv4;
            float combinedScale;
        };

        struct BatchScanParams
        {
            uint vectorCount;
            uint dims;
            uint batchSize;
        };

        kernel void vector_dot_scan_fp32(
            device const float* query [[buffer(0)]],
            device const float* database [[buffer(1)]],
            device float* scores [[buffer(2)]],
            constant ScanParams& params [[buffer(3)]],
            uint idx [[thread_position_in_grid]])
        {
            if (idx >= params.vectorCount)
            {
                return;
            }

            device const float* row = database + (ulong)idx * (ulong)params.dims;
            float acc0 = 0.0f;
            float acc1 = 0.0f;
            float acc2 = 0.0f;
            float acc3 = 0.0f;

            uint i = 0u;
            for (; i + 3u < params.dims; i += 4u)
            {
                acc0 = fma(query[i], row[i], acc0);
                acc1 = fma(query[i + 1u], row[i + 1u], acc1);
                acc2 = fma(query[i + 2u], row[i + 2u], acc2);
                acc3 = fma(query[i + 3u], row[i + 3u], acc3);
            }

            float sum = (acc0 + acc1) + (acc2 + acc3);
            for (; i < params.dims; i++)
            {
                sum = fma(query[i], row[i], sum);
            }

            scores[idx] = sum;
        }

        kernel void vector_dot_scan_splitk_fp32(
            device const float* query [[buffer(0)]],
            device const float* database [[buffer(1)]],
            device float* scores [[buffer(2)]],
            constant ScanParams& params [[buffer(3)]],
            uint tgPos [[threadgroup_position_in_grid]],
            uint simdLane [[thread_index_in_simdgroup]],
            uint simdIdx [[simdgroup_index_in_threadgroup]],
            uint simdsPerTg [[simdgroups_per_threadgroup]],
            uint simdWidth [[threads_per_simdgroup]])
        {
            uint vecIdx = tgPos * simdsPerTg + simdIdx;
            if (vecIdx >= params.vectorCount)
            {
                return;
            }

            device const float* row = database + (ulong)vecIdx * (ulong)params.dims;
            float sum = 0.0f;

            if ((params.dims & 3u) == 0u)
            {
                uint dims4 = params.dims >> 2;
                device const float4* q4 = (device const float4*)query;
                device const float4* r4 = (device const float4*)row;
                float4 acc = float4(0.0f);

                for (uint i = simdLane; i < dims4; i += simdWidth)
                {
                    float4 qv = q4[i];
                    float4 rv = r4[i];
                    acc = fma(qv, rv, acc);
                }

                sum = (acc.x + acc.y) + (acc.z + acc.w);
            }
            else
            {
                for (uint i = simdLane; i < params.dims; i += simdWidth)
                {
                    sum = fma(query[i], row[i], sum);
                }
            }

            sum = simd_sum(sum);
            if (simdLane == 0u)
            {
                scores[vecIdx] = sum;
            }
        }

        kernel void vector_l2_scan_fp32(
            device const float* query [[buffer(0)]],
            device const float* database [[buffer(1)]],
            device float* scores [[buffer(2)]],
            constant ScanParams& params [[buffer(3)]],
            uint idx [[thread_position_in_grid]])
        {
            if (idx >= params.vectorCount)
            {
                return;
            }

            device const float* row = database + (ulong)idx * (ulong)params.dims;
            float acc0 = 0.0f;
            float acc1 = 0.0f;
            float acc2 = 0.0f;
            float acc3 = 0.0f;

            uint i = 0u;
            for (; i + 3u < params.dims; i += 4u)
            {
                float d0 = query[i] - row[i];
                float d1 = query[i + 1u] - row[i + 1u];
                float d2 = query[i + 2u] - row[i + 2u];
                float d3 = query[i + 3u] - row[i + 3u];
                acc0 = fma(d0, d0, acc0);
                acc1 = fma(d1, d1, acc1);
                acc2 = fma(d2, d2, acc2);
                acc3 = fma(d3, d3, acc3);
            }

            float sum = (acc0 + acc1) + (acc2 + acc3);
            for (; i < params.dims; i++)
            {
                float d = query[i] - row[i];
                sum = fma(d, d, sum);
            }

            scores[idx] = sum;
        }

        kernel void vector_l2_scan_splitk_fp32(
            device const float* query [[buffer(0)]],
            device const float* database [[buffer(1)]],
            device float* scores [[buffer(2)]],
            constant ScanParams& params [[buffer(3)]],
            uint tgPos [[threadgroup_position_in_grid]],
            uint simdLane [[thread_index_in_simdgroup]],
            uint simdIdx [[simdgroup_index_in_threadgroup]],
            uint simdsPerTg [[simdgroups_per_threadgroup]],
            uint simdWidth [[threads_per_simdgroup]])
        {
            uint vecIdx = tgPos * simdsPerTg + simdIdx;
            if (vecIdx >= params.vectorCount)
            {
                return;
            }

            device const float* row = database + (ulong)vecIdx * (ulong)params.dims;
            float sum = 0.0f;

            if ((params.dims & 3u) == 0u)
            {
                uint dims4 = params.dims >> 2;
                device const float4* q4 = (device const float4*)query;
                device const float4* r4 = (device const float4*)row;
                float4 acc = float4(0.0f);

                for (uint i = simdLane; i < dims4; i += simdWidth)
                {
                    float4 d = q4[i] - r4[i];
                    acc = fma(d, d, acc);
                }

                sum = (acc.x + acc.y) + (acc.z + acc.w);
            }
            else
            {
                for (uint i = simdLane; i < params.dims; i += simdWidth)
                {
                    float d = query[i] - row[i];
                    sum = fma(d, d, sum);
                }
            }

            sum = simd_sum(sum);
            if (simdLane == 0u)
            {
                scores[vecIdx] = sum;
            }
        }

        kernel void vector_dot_scan_int8(
            device const uint* queryPacked [[buffer(0)]],
            device const uint* dbPacked [[buffer(1)]],
            device float* scores [[buffer(2)]],
            constant Int8ScanParams& params [[buffer(3)]],
            uint tgPos [[threadgroup_position_in_grid]],
            uint simdLane [[thread_index_in_simdgroup]],
            uint simdIdx [[simdgroup_index_in_threadgroup]],
            uint simdsPerTg [[simdgroups_per_threadgroup]],
            uint simdWidth [[threads_per_simdgroup]])
        {
            uint vecIdx = tgPos * simdsPerTg + simdIdx;
            if (vecIdx >= params.vectorCount)
            {
                return;
            }

            device const uint* row = dbPacked + (ulong)vecIdx * (ulong)params.dimsDiv4;
            int acc = 0;

            for (uint i = simdLane; i < params.dimsDiv4; i += simdWidth)
            {
                char4 q = as_type<char4>(queryPacked[i]);
                char4 d = as_type<char4>(row[i]);
                acc += (int)q.x * (int)d.x + (int)q.y * (int)d.y + (int)q.z * (int)d.z + (int)q.w * (int)d.w;
            }

            acc = simd_sum(acc);
            if (simdLane == 0u)
            {
                scores[vecIdx] = (float)acc * params.combinedScale;
            }
        }

        kernel void vector_batch_dot_scan_fp32(
            device const float* queries [[buffer(0)]],
            device const float* database [[buffer(1)]],
            device float* scoreMatrix [[buffer(2)]],
            constant BatchScanParams& params [[buffer(3)]],
            uint3 tgPos [[threadgroup_position_in_grid]],
            uint3 tid [[thread_position_in_threadgroup]],
            uint3 tgSize [[threads_per_threadgroup]])
        {
            uint idx = tgPos.x * tgSize.x + tid.x;
            uint b = tgPos.y;
            if (idx >= params.vectorCount || b >= params.batchSize)
            {
                return;
            }

            device const float* q = queries + (ulong)b * (ulong)params.dims;
            device const float* row = database + (ulong)idx * (ulong)params.dims;

            float acc0 = 0.0f;
            float acc1 = 0.0f;
            float acc2 = 0.0f;
            float acc3 = 0.0f;

            uint i = 0u;
            for (; i + 3u < params.dims; i += 4u)
            {
                acc0 = fma(q[i], row[i], acc0);
                acc1 = fma(q[i + 1u], row[i + 1u], acc1);
                acc2 = fma(q[i + 2u], row[i + 2u], acc2);
                acc3 = fma(q[i + 3u], row[i + 3u], acc3);
            }

            float sum = (acc0 + acc1) + (acc2 + acc3);
            for (; i < params.dims; i++)
            {
                sum = fma(q[i], row[i], sum);
            }

            scoreMatrix[(ulong)idx * (ulong)params.batchSize + (ulong)b] = sum;
        }
        """;

    [StructLayout(LayoutKind.Sequential)]
    private struct ScanParams
    {
        public uint VectorCount;
        public uint Dims;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct Int8ScanParams
    {
        public uint VectorCount;
        public uint DimsDiv4;
        public float CombinedScale;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct BatchScanParams
    {
        public uint VectorCount;
        public uint Dims;
        public uint BatchSize;
    }

    private readonly record struct CacheKey(long StorageId, int ChunkIndex, bool IsInt8);

    private sealed class CacheEntry
    {
        public CacheKey Key;
        public long StorageVersion;
        public ulong ByteSize;
        public IntPtr Buffer;
        public long LastUsedTick;
    }

    private readonly record struct PipelineEntry(IntPtr Handle, uint ThreadExecutionWidth, uint MaxThreadsPerThreadgroup);

    private static readonly Lock s_initLock = new();
    private static readonly Lock s_dispatchLock = new();

    private static bool s_initialized;
    private static bool s_available;
    private static IMetalRuntime? s_runtime;
    private static IntPtr s_device;
    private static IntPtr s_commandQueue;
    private static IntPtr s_library;
    private static PipelineEntry s_pipeDot;
    private static PipelineEntry s_pipeDotSplitK;
    private static PipelineEntry s_pipeL2;
    private static PipelineEntry s_pipeL2SplitK;
    private static PipelineEntry s_pipeDotInt8;
    private static PipelineEntry s_pipeBatchDot;
    private static string s_deviceName = string.Empty;
    private static ulong s_recommendedMaxWorkingSet;
    private static ulong s_cacheBudgetBytes = DefaultCacheBudgetBytes;

    // Reusable zero-copy UMA scratch buffers (guarded by s_dispatchLock)
    private static IntPtr s_queryBuf;
    private static ulong s_queryBufBytes;
    private static IntPtr s_scoresBuf;
    private static ulong s_scoresBufBytes;
    private static IntPtr s_ephemeralDbBuf;
    private static ulong s_ephemeralDbBufBytes;

    // Bounded LRU cache of zero-copy shared MTLBuffers (guarded by s_dispatchLock)
    private static readonly Dictionary<CacheKey, CacheEntry> s_dbCache = new();
    private static ulong s_cachedTotalBytes;
    private static long s_lruTick;

    internal static bool IsAvailable => OperatingSystem.IsMacOS() && EnsureInitializedMacOS();

    internal static string DeviceName => OperatingSystem.IsMacOS() && EnsureInitializedMacOS() ? s_deviceName : string.Empty;

    internal static uint ThreadExecutionWidth => OperatingSystem.IsMacOS() && EnsureInitializedMacOS() ? s_pipeDotSplitK.ThreadExecutionWidth : 0u;

    internal static int CachedEntryCount
    {
        get
        {
            if (!OperatingSystem.IsMacOS()) return 0;
            lock (s_dispatchLock) return s_dbCache.Count;
        }
    }

    internal static bool IsEntryCached(long storageId, int chunkIndex, bool isInt8)
    {
        if (!OperatingSystem.IsMacOS()) return false;
        lock (s_dispatchLock) return s_dbCache.ContainsKey(new CacheKey(storageId, chunkIndex, isInt8));
    }

    internal static void ReleaseResources()
    {
        if (!OperatingSystem.IsMacOS()) return;
        ReleaseResourcesMacOS();
    }

    internal static bool ScanFp32(
        ReadOnlySpan<float> query,
        ReadOnlySpan<float> chunkVectors,
        Span<float> scores,
        int vectorCount,
        int dimensions,
        bool isL2Distance,
        bool useSplitK,
        long storageId = 0,
        int chunkIndex = 0,
        long storageVersion = 0)
    {
        if (!OperatingSystem.IsMacOS()) return false;
        if (vectorCount <= 0 || dimensions <= 0) return false;
        if (query.Length < dimensions || (long)chunkVectors.Length < (long)vectorCount * dimensions || scores.Length < vectorCount)
            return false;

        return ScanFp32MacOS(query, chunkVectors, scores, vectorCount, dimensions, isL2Distance, useSplitK, storageId, chunkIndex, storageVersion);
    }

    internal static bool ScanInt8(
        ReadOnlySpan<sbyte> query,
        float queryScale,
        ReadOnlySpan<sbyte> chunkVectors,
        float dbScale,
        Span<float> scores,
        int vectorCount,
        int dimensions,
        long storageId = 0,
        int chunkIndex = 0,
        long storageVersion = 0)
    {
        if (!OperatingSystem.IsMacOS()) return false;
        if (vectorCount <= 0 || dimensions <= 0 || (dimensions & 3) != 0) return false;
        if (query.Length < dimensions || (long)chunkVectors.Length < (long)vectorCount * dimensions || scores.Length < vectorCount)
            return false;

        return ScanInt8MacOS(query, queryScale, chunkVectors, dbScale, scores, vectorCount, dimensions, storageId, chunkIndex, storageVersion);
    }

    internal static bool BatchScanFp32(
        ReadOnlySpan<float> queries,
        ReadOnlySpan<float> chunkVectors,
        Span<float> scoreMatrix,
        int vectorCount,
        int dimensions,
        int batchSize,
        long storageId = 0,
        long storageVersion = 0)
    {
        if (!OperatingSystem.IsMacOS()) return false;
        if (vectorCount <= 0 || dimensions <= 0 || batchSize <= 0 || (uint)batchSize > MaxGridDimY) return false;
        if ((long)chunkVectors.Length < (long)vectorCount * dimensions ||
            (long)queries.Length < (long)batchSize * dimensions ||
            (long)scoreMatrix.Length < (long)vectorCount * batchSize)
        {
            return false;
        }

        return BatchScanFp32MacOS(queries, chunkVectors, scoreMatrix, vectorCount, dimensions, batchSize, storageId, storageVersion);
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static bool EnsureInitializedMacOS()
    {
        if (Volatile.Read(ref s_initialized)) return Volatile.Read(ref s_available);
        lock (s_initLock)
        {
            if (s_initialized) return s_available;
            try
            {
                if (!MetalDriver.IsAvailable())
                {
                    Volatile.Write(ref s_available, false);
                    return false;
                }

                IMetalRuntime runtime = MetalDriver.NativeRuntime;
                if (!runtime.IsAvailable || runtime.GetDeviceCount() <= 0)
                {
                    Volatile.Write(ref s_available, false);
                    return false;
                }

                IntPtr device = runtime.CreateDevice(0);
                if (device == IntPtr.Zero)
                {
                    Volatile.Write(ref s_available, false);
                    return false;
                }

                s_runtime = runtime;
                s_device = device;

                MetalDeviceProperties props = runtime.GetDeviceProperties(device);
                s_deviceName = props.Name;
                s_recommendedMaxWorkingSet = props.RecommendedMaxWorkingSetSize;
                if (props.RecommendedMaxWorkingSetSize > 0)
                {
                    ulong half = props.RecommendedMaxWorkingSetSize / 2;
                    ulong minBudget = 64UL * 1024 * 1024;
                    ulong maxBudget = 2UL * 1024 * 1024 * 1024;
                    s_cacheBudgetBytes = Math.Max(minBudget, Math.Min(maxBudget, half));
                }

                s_commandQueue = runtime.CreateCommandQueue(device);
                if (s_commandQueue == IntPtr.Zero)
                {
                    RollbackInitMacOS();
                    Volatile.Write(ref s_available, false);
                    return false;
                }

                s_library = runtime.CompileLibrary(device, MslKernelSource, out string? compileError);
                if (s_library == IntPtr.Zero)
                {
                    System.Diagnostics.Trace.TraceWarning($"[MetalVectorBackend] MSL compile failed: {compileError}");
                    RollbackInitMacOS();
                    Volatile.Write(ref s_available, false);
                    return false;
                }

                s_pipeDot = CreatePipeline(runtime, device, s_library, "vector_dot_scan_fp32");
                s_pipeDotSplitK = CreatePipeline(runtime, device, s_library, "vector_dot_scan_splitk_fp32");
                s_pipeL2 = CreatePipeline(runtime, device, s_library, "vector_l2_scan_fp32");
                s_pipeL2SplitK = CreatePipeline(runtime, device, s_library, "vector_l2_scan_splitk_fp32");
                s_pipeDotInt8 = CreatePipeline(runtime, device, s_library, "vector_dot_scan_int8");
                s_pipeBatchDot = CreatePipeline(runtime, device, s_library, "vector_batch_dot_scan_fp32");

                Volatile.Write(ref s_available, true);
            }
            catch (Exception ex)
            {
                System.Diagnostics.Trace.TraceWarning($"[MetalVectorBackend] Metal init failed: {ex.Message}");
                RollbackInitMacOS();
                Volatile.Write(ref s_available, false);
            }
            finally
            {
                Volatile.Write(ref s_initialized, true);
            }

            return Volatile.Read(ref s_available);
        }
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static PipelineEntry CreatePipeline(IMetalRuntime runtime, IntPtr device, IntPtr library, string functionName)
    {
        IntPtr fn = runtime.GetFunction(library, functionName);
        if (fn == IntPtr.Zero)
        {
            throw new InvalidOperationException($"Metal function '{functionName}' not found in compiled MSL library.");
        }

        try
        {
            IntPtr pso = runtime.CreateComputePipelineState(device, fn, out string? err);
            if (pso == IntPtr.Zero)
            {
                throw new InvalidOperationException($"Failed to create pipeline for '{functionName}': {err}");
            }

            uint simdWidth = Math.Max(1u, (uint)runtime.GetThreadExecutionWidth(pso));
            uint maxThreads = Math.Max(simdWidth, (uint)runtime.GetMaxTotalThreadsPerThreadgroup(pso));
            return new PipelineEntry(pso, simdWidth, maxThreads);
        }
        finally
        {
            runtime.ReleaseObject(fn);
        }
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void ReleaseHandle(IMetalRuntime? runtime, ref IntPtr handle)
    {
        if (handle != IntPtr.Zero && runtime is not null)
        {
            try { runtime.ReleaseObject(handle); }
            catch (Exception ex)
            {
                System.Diagnostics.Trace.TraceWarning($"[MetalVectorBackend] ReleaseObject failed: {ex.Message}");
            }
        }
        handle = IntPtr.Zero;
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void RollbackInitMacOS()
    {
        IMetalRuntime? runtime = s_runtime;

        foreach (var entry in s_dbCache.Values)
        {
            IntPtr h = entry.Buffer;
            ReleaseHandle(runtime, ref h);
        }
        s_dbCache.Clear();
        s_cachedTotalBytes = 0;

        ReleaseHandle(runtime, ref s_queryBuf);
        s_queryBufBytes = 0;
        ReleaseHandle(runtime, ref s_scoresBuf);
        s_scoresBufBytes = 0;
        ReleaseHandle(runtime, ref s_ephemeralDbBuf);
        s_ephemeralDbBufBytes = 0;

        ReleasePipeline(runtime, ref s_pipeDot);
        ReleasePipeline(runtime, ref s_pipeDotSplitK);
        ReleasePipeline(runtime, ref s_pipeL2);
        ReleasePipeline(runtime, ref s_pipeL2SplitK);
        ReleasePipeline(runtime, ref s_pipeDotInt8);
        ReleasePipeline(runtime, ref s_pipeBatchDot);

        ReleaseHandle(runtime, ref s_library);
        ReleaseHandle(runtime, ref s_commandQueue);
        ReleaseHandle(runtime, ref s_device);

        s_runtime = null;
        s_deviceName = string.Empty;
        s_recommendedMaxWorkingSet = 0;
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void ReleasePipeline(IMetalRuntime? runtime, ref PipelineEntry entry)
    {
        IntPtr h = entry.Handle;
        ReleaseHandle(runtime, ref h);
        entry = default;
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void ReleaseResourcesMacOS()
    {
        lock (s_initLock)
        lock (s_dispatchLock)
        {
            RollbackInitMacOS();
            Volatile.Write(ref s_available, false);
            Volatile.Write(ref s_initialized, false);
        }
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static bool ScanFp32MacOS(
        ReadOnlySpan<float> query,
        ReadOnlySpan<float> chunkVectors,
        Span<float> scores,
        int vectorCount,
        int dimensions,
        bool isL2Distance,
        bool useSplitK,
        long storageId,
        int chunkIndex,
        long storageVersion)
    {
        if (!EnsureInitializedMacOS()) return false;

        ulong bytesQuery = (ulong)dimensions * sizeof(float);
        ulong bytesDb = (ulong)vectorCount * (ulong)dimensions * sizeof(float);
        ulong bytesScores = (ulong)vectorCount * sizeof(float);

        lock (s_dispatchLock)
        {
            if (!Volatile.Read(ref s_available) || s_runtime is null || s_device == IntPtr.Zero || s_commandQueue == IntPtr.Zero)
                return false;

            if (s_recommendedMaxWorkingSet > 0 && bytesQuery + bytesDb + bytesScores > s_recommendedMaxWorkingSet)
                return false;

            try
            {
                IMetalRuntime runtime = s_runtime;
                EnsureBufferCapacity(runtime, s_device, ref s_queryBuf, ref s_queryBufBytes, bytesQuery);
                EnsureBufferCapacity(runtime, s_device, ref s_scoresBuf, ref s_scoresBufBytes, bytesScores);

                CopyToSharedBuffer(runtime, s_queryBuf, MemoryMarshal.AsBytes(query.Slice(0, dimensions)));

                IntPtr dbBuf;
                fixed (float* pDb = chunkVectors)
                {
                    dbBuf = AcquireOrUploadDbBuffer(runtime, s_device, pDb, bytesDb, storageId, chunkIndex, storageVersion, isInt8: false);
                }

                PipelineEntry pipe = isL2Distance
                    ? (useSplitK ? s_pipeL2SplitK : s_pipeL2)
                    : (useSplitK ? s_pipeDotSplitK : s_pipeDot);

                uint tgWidth = ComputeThreadgroupWidth(pipe);
                uint gridGroups = useSplitK
                    ? (uint)(((ulong)vectorCount + (tgWidth / pipe.ThreadExecutionWidth) - 1UL) / (tgWidth / pipe.ThreadExecutionWidth))
                    : (uint)(((ulong)vectorCount + tgWidth - 1UL) / tgWidth);

                var paramsData = new ScanParams
                {
                    VectorCount = (uint)vectorCount,
                    Dims = (uint)dimensions
                };

                DispatchAndWait(
                    runtime,
                    s_commandQueue,
                    pipe.Handle,
                    s_queryBuf,
                    dbBuf,
                    s_scoresBuf,
                    new ReadOnlySpan<byte>(&paramsData, sizeof(ScanParams)),
                    MTLSize.Create1D(gridGroups),
                    MTLSize.Create1D(tgWidth));

                CopyFromSharedBuffer(runtime, s_scoresBuf, MemoryMarshal.AsBytes(scores.Slice(0, vectorCount)));
                return true;
            }
            catch (Exception ex)
            {
                System.Diagnostics.Trace.TraceWarning($"[MetalVectorBackend] ScanFp32 failed: {ex.Message}");
                return false;
            }
        }
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static bool ScanInt8MacOS(
        ReadOnlySpan<sbyte> query,
        float queryScale,
        ReadOnlySpan<sbyte> chunkVectors,
        float dbScale,
        Span<float> scores,
        int vectorCount,
        int dimensions,
        long storageId,
        int chunkIndex,
        long storageVersion)
    {
        if (!EnsureInitializedMacOS()) return false;

        ulong bytesQuery = (ulong)dimensions;
        ulong bytesDb = (ulong)vectorCount * (ulong)dimensions;
        ulong bytesScores = (ulong)vectorCount * sizeof(float);

        lock (s_dispatchLock)
        {
            if (!Volatile.Read(ref s_available) || s_runtime is null || s_device == IntPtr.Zero || s_commandQueue == IntPtr.Zero)
                return false;

            if (s_recommendedMaxWorkingSet > 0 && bytesQuery + bytesDb + bytesScores > s_recommendedMaxWorkingSet)
                return false;

            try
            {
                IMetalRuntime runtime = s_runtime;
                EnsureBufferCapacity(runtime, s_device, ref s_queryBuf, ref s_queryBufBytes, bytesQuery);
                EnsureBufferCapacity(runtime, s_device, ref s_scoresBuf, ref s_scoresBufBytes, bytesScores);

                CopyToSharedBuffer(runtime, s_queryBuf, MemoryMarshal.AsBytes(query.Slice(0, dimensions)));

                IntPtr dbBuf;
                fixed (sbyte* pDb = chunkVectors)
                {
                    dbBuf = AcquireOrUploadDbBuffer(runtime, s_device, pDb, bytesDb, storageId, chunkIndex, storageVersion, isInt8: true);
                }

                PipelineEntry pipe = s_pipeDotInt8;
                uint tgWidth = ComputeThreadgroupWidth(pipe);
                uint simdsPerTg = tgWidth / pipe.ThreadExecutionWidth;
                uint gridGroups = (uint)(((ulong)vectorCount + simdsPerTg - 1UL) / simdsPerTg);

                var paramsData = new Int8ScanParams
                {
                    VectorCount = (uint)vectorCount,
                    DimsDiv4 = (uint)(dimensions >> 2),
                    CombinedScale = queryScale * dbScale
                };

                DispatchAndWait(
                    runtime,
                    s_commandQueue,
                    pipe.Handle,
                    s_queryBuf,
                    dbBuf,
                    s_scoresBuf,
                    new ReadOnlySpan<byte>(&paramsData, sizeof(Int8ScanParams)),
                    MTLSize.Create1D(gridGroups),
                    MTLSize.Create1D(tgWidth));

                CopyFromSharedBuffer(runtime, s_scoresBuf, MemoryMarshal.AsBytes(scores.Slice(0, vectorCount)));
                return true;
            }
            catch (Exception ex)
            {
                System.Diagnostics.Trace.TraceWarning($"[MetalVectorBackend] ScanInt8 failed: {ex.Message}");
                return false;
            }
        }
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static bool BatchScanFp32MacOS(
        ReadOnlySpan<float> queries,
        ReadOnlySpan<float> chunkVectors,
        Span<float> scoreMatrix,
        int vectorCount,
        int dimensions,
        int batchSize,
        long storageId,
        long storageVersion)
    {
        if (!EnsureInitializedMacOS()) return false;

        int queryFloats = checked(batchSize * dimensions);
        int scoreFloats = checked(vectorCount * batchSize);
        ulong bytesQuery = (ulong)queryFloats * sizeof(float);
        ulong bytesDb = (ulong)vectorCount * (ulong)dimensions * sizeof(float);
        ulong bytesScores = (ulong)scoreFloats * sizeof(float);

        lock (s_dispatchLock)
        {
            if (!Volatile.Read(ref s_available) || s_runtime is null || s_device == IntPtr.Zero || s_commandQueue == IntPtr.Zero)
                return false;

            if (s_recommendedMaxWorkingSet > 0 && bytesQuery + bytesDb + bytesScores > s_recommendedMaxWorkingSet)
                return false;

            try
            {
                IMetalRuntime runtime = s_runtime;
                EnsureBufferCapacity(runtime, s_device, ref s_queryBuf, ref s_queryBufBytes, bytesQuery);
                EnsureBufferCapacity(runtime, s_device, ref s_scoresBuf, ref s_scoresBufBytes, bytesScores);

                CopyToSharedBuffer(runtime, s_queryBuf, MemoryMarshal.AsBytes(queries.Slice(0, queryFloats)));

                IntPtr dbBuf;
                fixed (float* pDb = chunkVectors)
                {
                    dbBuf = AcquireOrUploadDbBuffer(runtime, s_device, pDb, bytesDb, storageId, chunkIndex: 0, storageVersion, isInt8: false);
                }

                PipelineEntry pipe = s_pipeBatchDot;
                uint tgWidth = ComputeThreadgroupWidth(pipe);
                uint gridGroupsX = (uint)(((ulong)vectorCount + tgWidth - 1UL) / tgWidth);

                var paramsData = new BatchScanParams
                {
                    VectorCount = (uint)vectorCount,
                    Dims = (uint)dimensions,
                    BatchSize = (uint)batchSize
                };

                DispatchAndWait(
                    runtime,
                    s_commandQueue,
                    pipe.Handle,
                    s_queryBuf,
                    dbBuf,
                    s_scoresBuf,
                    new ReadOnlySpan<byte>(&paramsData, sizeof(BatchScanParams)),
                    MTLSize.Create2D(gridGroupsX, (nuint)batchSize),
                    MTLSize.Create1D(tgWidth));

                CopyFromSharedBuffer(runtime, s_scoresBuf, MemoryMarshal.AsBytes(scoreMatrix.Slice(0, scoreFloats)));
                return true;
            }
            catch (Exception ex)
            {
                System.Diagnostics.Trace.TraceWarning($"[MetalVectorBackend] BatchScanFp32 failed: {ex.Message}");
                return false;
            }
        }
    }

    private static uint ComputeThreadgroupWidth(PipelineEntry pipe)
    {
        uint simd = Math.Max(1u, pipe.ThreadExecutionWidth);
        uint target = Math.Min(PreferredThreadgroupWidth, pipe.MaxThreadsPerThreadgroup);
        uint aligned = (target / simd) * simd;
        return aligned >= simd ? aligned : simd;
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void EnsureBufferCapacity(IMetalRuntime runtime, IntPtr device, ref IntPtr buffer, ref ulong capacityBytes, ulong requiredBytes)
    {
        ulong allocBytes = Math.Max(16UL, requiredBytes);
        if (buffer != IntPtr.Zero && capacityBytes >= allocBytes)
            return;

        ReleaseHandle(runtime, ref buffer);
        capacityBytes = 0;

        IntPtr newBuf = runtime.CreateSharedBuffer(device, (nuint)allocBytes);
        if (newBuf == IntPtr.Zero)
            throw new OutOfMemoryException($"Metal shared buffer allocation failed for {allocBytes} bytes.");

        buffer = newBuf;
        capacityBytes = allocBytes;
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static IntPtr AcquireOrUploadDbBuffer(
        IMetalRuntime runtime,
        IntPtr device,
        void* pDb,
        ulong bytesDb,
        long storageId,
        int chunkIndex,
        long storageVersion,
        bool isInt8)
    {
        if (storageId <= 0)
        {
            EnsureBufferCapacity(runtime, device, ref s_ephemeralDbBuf, ref s_ephemeralDbBufBytes, bytesDb);
            CopyToSharedBuffer(runtime, s_ephemeralDbBuf, pDb, bytesDb);
            return s_ephemeralDbBuf;
        }

        var key = new CacheKey(storageId, chunkIndex, isInt8);
        if (s_dbCache.TryGetValue(key, out CacheEntry? existing))
        {
            if (existing.StorageVersion == storageVersion && existing.ByteSize == bytesDb && existing.Buffer != IntPtr.Zero)
            {
                existing.LastUsedTick = ++s_lruTick;
                return existing.Buffer;
            }

            s_dbCache.Remove(key);
            s_cachedTotalBytes -= existing.ByteSize;
            IntPtr stale = existing.Buffer;
            ReleaseHandle(runtime, ref stale);
        }

        EvictCacheLocked(runtime, bytesDb);

        ulong allocBytes = Math.Max(16UL, bytesDb);
        IntPtr newBuf = runtime.CreateSharedBuffer(device, (nuint)allocBytes);
        if (newBuf == IntPtr.Zero)
            throw new OutOfMemoryException($"Metal cached buffer allocation failed for {allocBytes} bytes.");

        CopyToSharedBuffer(runtime, newBuf, pDb, bytesDb);

        var entry = new CacheEntry
        {
            Key = key,
            StorageVersion = storageVersion,
            ByteSize = bytesDb,
            Buffer = newBuf,
            LastUsedTick = ++s_lruTick
        };
        s_dbCache[key] = entry;
        s_cachedTotalBytes += bytesDb;
        return newBuf;
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void EvictCacheLocked(IMetalRuntime runtime, ulong incomingBytes)
    {
        while (s_dbCache.Count >= MaxCacheSlots ||
               (s_cachedTotalBytes + incomingBytes > s_cacheBudgetBytes && s_dbCache.Count > 0))
        {
            CacheEntry? victim = null;
            long minTick = long.MaxValue;
            foreach (var candidate in s_dbCache.Values)
            {
                if (candidate.LastUsedTick < minTick)
                {
                    minTick = candidate.LastUsedTick;
                    victim = candidate;
                }
            }

            if (victim is null) break;
            s_dbCache.Remove(victim.Key);
            s_cachedTotalBytes -= victim.ByteSize;
            IntPtr h = victim.Buffer;
            ReleaseHandle(runtime, ref h);
        }
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void CopyToSharedBuffer(IMetalRuntime runtime, IntPtr buffer, ReadOnlySpan<byte> src)
    {
        if (src.IsEmpty) return;
        IntPtr contents = runtime.GetBufferContents(buffer);
        if (contents == IntPtr.Zero)
            throw new InvalidOperationException("Metal shared buffer contents pointer is null.");

        fixed (byte* pSrc = src)
        {
            Buffer.MemoryCopy(pSrc, (void*)contents, src.Length, src.Length);
        }
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void CopyToSharedBuffer(IMetalRuntime runtime, IntPtr buffer, void* pSrc, ulong byteCount)
    {
        if (byteCount == 0) return;
        IntPtr contents = runtime.GetBufferContents(buffer);
        if (contents == IntPtr.Zero)
            throw new InvalidOperationException("Metal shared buffer contents pointer is null.");

        Buffer.MemoryCopy(pSrc, (void*)contents, (long)byteCount, (long)byteCount);
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void CopyFromSharedBuffer(IMetalRuntime runtime, IntPtr buffer, Span<byte> dst)
    {
        if (dst.IsEmpty) return;
        IntPtr contents = runtime.GetBufferContents(buffer);
        if (contents == IntPtr.Zero)
            throw new InvalidOperationException("Metal shared buffer contents pointer is null.");

        fixed (byte* pDst = dst)
        {
            Buffer.MemoryCopy((void*)contents, pDst, dst.Length, dst.Length);
        }
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void DispatchAndWait(
        IMetalRuntime runtime,
        IntPtr commandQueue,
        IntPtr pipelineState,
        IntPtr queryBuf,
        IntPtr dbBuf,
        IntPtr scoresBuf,
        ReadOnlySpan<byte> inlineParams,
        MTLSize threadgroupsPerGrid,
        MTLSize threadsPerThreadgroup)
    {
        IntPtr cmdBuf = IntPtr.Zero;
        IntPtr encoder = IntPtr.Zero;
        try
        {
            cmdBuf = runtime.CreateCommandBuffer(commandQueue);
            encoder = runtime.CreateComputeCommandEncoder(cmdBuf);

            runtime.SetComputePipelineState(encoder, pipelineState);
            runtime.SetBuffer(encoder, queryBuf, 0, 0);
            runtime.SetBuffer(encoder, dbBuf, 0, 1);
            runtime.SetBuffer(encoder, scoresBuf, 0, 2);
            runtime.SetBytes(encoder, inlineParams, 3);
            runtime.DispatchThreadgroups(encoder, threadgroupsPerGrid, threadsPerThreadgroup);
            runtime.EndEncoding(encoder);
            ReleaseHandle(runtime, ref encoder);

            runtime.Commit(cmdBuf);
            runtime.WaitUntilCompleted(cmdBuf);
        }
        finally
        {
            ReleaseHandle(runtime, ref encoder);
            ReleaseHandle(runtime, ref cmdBuf);
        }
    }
}
