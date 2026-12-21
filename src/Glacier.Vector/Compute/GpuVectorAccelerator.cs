using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Runtime.Versioning;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Gpu.Common;
using Glacier.Gpu.Compilation;
using Glacier.Gpu.Drivers;
using Glacier.Gpu.Engines;
using Glacier.Vector.Core;

namespace Glacier.Vector.Compute;

/// <summary>
/// Heterogeneous hardware accelerator engine for Glacier.Vector.
/// Dispatches vector similarity scans and batch matrix operations across NVIDIA CUDA,
/// AMD ROCm/HIP (multi-arch COv5 HSACO including <c>gfx1150</c>), and universal Vulkan compute
/// using <c>Glacier.Gpu v2.0.0</c> (<see cref="PinnedHostBuffer{T}"/>, <see cref="GpuBuffer{T}"/>,
/// <see cref="GpuBufferPool{T}"/>, and <see cref="DeviceSync"/>) with multi-core AVX-512 / AVX2 / Vector128 CPU fallback.
/// </summary>
public static unsafe class GpuVectorAccelerator
{
    private const int MaxExecutionSlots = 4;
    private const int MaxCacheSlots = 16;
    private const nuint StagingChunkBytes = (nuint)(16 * 1024 * 1024);
    private const string EmbeddedHipHsacoSuffix = "glacier_vector_kernels.hsaco";

    private static readonly Lock s_initLock = new();
    private static readonly Lock s_amdInitLock = new();
    private static readonly Lock s_vkInitLock = new();
    private static readonly object s_cudaPoolLock = new();
    private static readonly object s_hipPoolLock = new();
    private static readonly object s_vkDispatchLock = new();
    private static readonly Lock s_cacheLock = new();
    private static readonly ReaderWriterLockSlim s_lifecycleLock = new(LockRecursionPolicy.SupportsRecursion);

    // NVIDIA CUDA state
    private static bool s_nvidiaInitialized;
    private static bool s_nvidiaAvailable;
    private static NvidiaSassEngine? s_nvEngine;
    private static GpuBufferPool<byte>? s_cudaBufferPool;
    private static IntPtr s_cuModule;
    private static IntPtr s_fnDotScan;
    private static IntPtr s_fnDotScanSplitK;
    private static IntPtr s_fnDotScanInt8Dp4a;
    private static IntPtr s_fnBatchDotScan;
    private static IntPtr s_fnL2Scan;
    private static IntPtr s_fnL2ScanSplitK;

    private static readonly List<CudaExecutionSlot> s_cudaSlots = new();
    private static readonly Stack<CudaExecutionSlot> s_freeCudaSlots = new();
    private static int s_inUseCudaSlots;

    // AMD ROCm/HIP state
    private static bool s_hipInitialized;
    private static bool s_hipAvailable;
    private static AmdRdnaEngine? s_amdEngine;
    private static GpuBufferPool<byte>? s_hipBufferPool;
    private static IntPtr s_hipModule;
    private static IntPtr s_hipFnDotScan;
    private static IntPtr s_hipFnDotScanSplitK;
    private static IntPtr s_hipFnDotScanInt8;
    private static IntPtr s_hipFnBatchDotScan;
    private static IntPtr s_hipFnL2Scan;
    private static IntPtr s_hipFnL2ScanSplitK;

    private static readonly List<HipExecutionSlot> s_hipSlots = new();
    private static readonly Stack<HipExecutionSlot> s_freeHipSlots = new();
    private static int s_inUseHipSlots;

    // Vulkan Compute state (primary hardware adapter + optional AMD adapter when primary is discrete NVIDIA)
    private static bool s_vkInitialized;
    private static bool s_vkAvailable;
    private static VulkanBackendState? s_vkPrimary;
    private static VulkanBackendState? s_vkAmd;

    // Unified bounded LRU VRAM cache across CUDA, HIP, and Vulkan
    private static readonly Dictionary<VramCacheKey, VramCacheEntry> s_vramCache = new();
    private static nuint s_cachedTotalBytes;
    private static nuint s_vramCacheBudgetBytes = (nuint)(512 * 1024 * 1024);
    private static long s_lruTick;
    private static long s_cacheHits;
    private static long s_cacheMisses;

    static GpuVectorAccelerator()
    {
        AppDomain.CurrentDomain.ProcessExit += static (_, _) =>
        {
            try { ReleaseGpuResources(); }
            catch (Exception ex) { _ = ex; }
        };
    }

    private static void TryCleanup(Action action, string backend, string operation)
    {
        try { action(); }
        catch (Exception ex)
        {
            System.Diagnostics.Trace.TraceWarning($"[GpuVectorAccelerator] {backend} {operation} cleanup failed: {ex.Message}");
        }
    }

    private enum GpuDataKind : byte
    {
        Fp32 = 0,
        Int8 = 1
    }

    private readonly record struct VramCacheKey(long StorageId, int ChunkIndex, GpuDataKind Kind, GpuBackendKind Backend, byte SubShard = 0);

    private sealed class VramCacheEntry
    {
        public VramCacheKey Key;
        public long StorageVersion;
        public nuint ByteSize;
        public GpuBuffer<byte>? Buffer;
        public long LastUsedTick;
        public int ActiveUsers;
        public bool PendingFree;
    }

    private sealed class CudaExecutionSlot
    {
        public IntPtr Stream;
        public bool HasPendingWork;
        public GpuBuffer<byte>? DQuery;
        public GpuBuffer<byte>? DScores;
        public GpuBuffer<byte>? DEphemeralDb;
        public PinnedHostBuffer<byte>? HQueryPinned;
        public PinnedHostBuffer<byte>? HScoresPinned;
        public PinnedHostBuffer<byte>? HStagingPinned;
    }

    private sealed class HipExecutionSlot
    {
        public IntPtr Stream;
        public bool HasPendingWork;
        public GpuBuffer<byte>? DQuery;
        public GpuBuffer<byte>? DScores;
        public GpuBuffer<byte>? DEphemeralDb;
        public PinnedHostBuffer<byte>? HQueryPinned;
        public PinnedHostBuffer<byte>? HScoresPinned;
        public PinnedHostBuffer<byte>? HStagingPinned;
    }

    private sealed class VulkanBackendState : IDisposable
    {
        public required VulkanEngine Engine;
        public required GpuBufferPool<byte> BufferPool;
        public required VulkanComputePipeline PipeDotFp32;
        public required VulkanComputePipeline PipeL2Fp32;
        public required VulkanComputePipeline PipeDotInt8;
        public required VulkanComputePipeline PipeBatchDotFp32;

        public void Dispose()
        {
            TryCleanup(() => PipeDotFp32.Dispose(), "Vulkan", "Dispose(PipeDotFp32)");
            TryCleanup(() => PipeL2Fp32.Dispose(), "Vulkan", "Dispose(PipeL2Fp32)");
            TryCleanup(() => PipeDotInt8.Dispose(), "Vulkan", "Dispose(PipeDotInt8)");
            TryCleanup(() => PipeBatchDotFp32.Dispose(), "Vulkan", "Dispose(PipeBatchDotFp32)");
            TryCleanup(() => BufferPool.Dispose(), "Vulkan", "Dispose(BufferPool)");
            TryCleanup(() => Engine.Dispose(), "Vulkan", "Dispose(Engine)");
        }
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct VulkanScanPushConstants
    {
        public uint VectorCount;
        public uint Dims;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct VulkanInt8PushConstants
    {
        public uint VectorCount;
        public uint DimsDiv4;
        public float CombinedScale;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct VulkanBatchPushConstants
    {
        public uint VectorCount;
        public uint Dims;
        public uint BatchSize;
    }

    internal static int CachedEntryCount
    {
        get
        {
            lock (s_cacheLock) return s_vramCache.Count;
        }
    }

    internal static long CacheHits => Interlocked.Read(ref s_cacheHits);
    internal static long CacheMisses => Interlocked.Read(ref s_cacheMisses);

    internal static bool IsEntryCached(long storageId, int chunkIndex, bool isInt8 = false)
    {
        GpuDataKind kind = isInt8 ? GpuDataKind.Int8 : GpuDataKind.Fp32;
        lock (s_cacheLock)
        {
            return s_vramCache.ContainsKey(new VramCacheKey(storageId, chunkIndex, kind, GpuBackendKind.Cuda)) ||
                   s_vramCache.ContainsKey(new VramCacheKey(storageId, chunkIndex, kind, GpuBackendKind.Hip)) ||
                   s_vramCache.ContainsKey(new VramCacheKey(storageId, chunkIndex, kind, GpuBackendKind.Vulkan));
        }
    }

    internal static bool IsEntryCached(long storageId, int chunkIndex, bool isInt8, GpuBackendKind backend)
    {
        GpuDataKind kind = isInt8 ? GpuDataKind.Int8 : GpuDataKind.Fp32;
        lock (s_cacheLock)
        {
            return s_vramCache.ContainsKey(new VramCacheKey(storageId, chunkIndex, kind, backend));
        }
    }

    public static bool IsNvidiaAvailable => EnsureNvidiaInitialized();

    /// <summary>
    /// Gets whether an AMD ROCm/HIP compute backend (COv5 HSACO) is initialized and available.
    /// </summary>
    public static bool IsAmdHipAvailable => EnsureHipInitialized();

    /// <summary>
    /// Gets whether a hardware Vulkan compute backend is initialized and available.
    /// </summary>
    public static bool IsVulkanAvailable => EnsureVulkanInitialized();

    /// <summary>
    /// Gets whether an Apple Silicon Metal compute backend is initialized and available (macOS only).
    /// </summary>
    public static bool IsMetalAvailable => OperatingSystem.IsMacOS() && IsMetalAvailableMacOS();

    /// <summary>
    /// Gets whether an AMD GPU compute backend (ROCm/HIP COv5 HSACO or AMD Vulkan compute) is available.
    /// </summary>
    public static bool IsAmdAvailable => EnsureHipInitialized() || (EnsureVulkanInitialized() && s_vkAmd is not null);

    public static bool IsGpuAvailable => OperatingSystem.IsMacOS()
        ? (IsMetalAvailable || IsVulkanAvailable)
        : (IsNvidiaAvailable || IsAmdAvailable || IsVulkanAvailable);

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static bool IsMetalAvailableMacOS() => MetalVectorBackend.IsAvailable;

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void ReleaseMetalResourcesMacOS() => MetalVectorBackend.ReleaseResources();

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static bool ExecuteMetalScanMacOS(
        ReadOnlySpan<float> query,
        ReadOnlySpan<float> chunkVectors,
        Span<float> scores,
        int vectorCount,
        int dimensions,
        bool isL2Distance,
        long storageId,
        int chunkIndex,
        long storageVersion)
        => MetalVectorBackend.ScanFp32(
            query,
            chunkVectors,
            scores,
            vectorCount,
            dimensions,
            isL2Distance,
            useSplitK: dimensions >= 64,
            storageId,
            chunkIndex,
            storageVersion);

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static bool ExecuteMetalInt8ScanMacOS(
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
        => MetalVectorBackend.ScanInt8(
            query,
            queryScale,
            chunkVectors,
            dbScale,
            scores,
            vectorCount,
            dimensions,
            storageId,
            chunkIndex,
            storageVersion);

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static bool ExecuteMetalBatchScanMacOS(
        ReadOnlySpan<float> queries,
        ReadOnlySpan<float> chunkVectors,
        Span<float> scoreMatrix,
        int vectorCount,
        int dimensions,
        int batchSize,
        long storageId,
        long storageVersion)
        => MetalVectorBackend.BatchScanFp32(
            queries,
            chunkVectors,
            scoreMatrix,
            vectorCount,
            dimensions,
            batchSize,
            storageId,
            storageVersion);

    #region Driver Initialization & Cleanup

    private static bool EnsureNvidiaInitialized()
    {
        if (OperatingSystem.IsMacOS()) return false;
        if (Volatile.Read(ref s_nvidiaInitialized)) return Volatile.Read(ref s_nvidiaAvailable);
        lock (s_initLock)
        {
            if (s_nvidiaInitialized) return s_nvidiaAvailable;
            try
            {
                if (!CuDriver.IsAvailable())
                {
                    Volatile.Write(ref s_nvidiaAvailable, false);
                    return false;
                }

                var nvEngine = new NvidiaSassEngine();
                nvEngine.Initialize();
                s_nvEngine = nvEngine;
                s_cudaBufferPool = new GpuBufferPool<byte>(nvEngine);

                CuDriver.Check(CuDriver.CtxSetCurrent(nvEngine.ContextHandle), "cuCtxSetCurrent");
                string targetArch = nvEngine.DeviceInfo.Architecture;

                string ptx = KernelCompiler.NormalizePtxDirectives(GpuVectorKernels.PtxSource, targetArch);
                byte[] ptxBytes = Encoding.UTF8.GetBytes(ptx + "\0");
                if (CuDriver.ModuleLoadData(out s_cuModule, ptxBytes) != 0)
                {
                    s_cuModule = IntPtr.Zero;
                    RollbackNvidiaInit();
                    Volatile.Write(ref s_nvidiaAvailable, false);
                    return false;
                }

                if (CuDriver.ModuleGetFunction(out s_fnDotScan, s_cuModule, "vector_dot_scan_fp32") != 0 ||
                    CuDriver.ModuleGetFunction(out s_fnDotScanSplitK, s_cuModule, "vector_dot_scan_splitk_fp32") != 0 ||
                    CuDriver.ModuleGetFunction(out s_fnDotScanInt8Dp4a, s_cuModule, "vector_dot_scan_int8_dp4a") != 0 ||
                    CuDriver.ModuleGetFunction(out s_fnBatchDotScan, s_cuModule, "vector_batch_dot_scan_fp32") != 0 ||
                    CuDriver.ModuleGetFunction(out s_fnL2Scan, s_cuModule, "vector_l2_scan_fp32") != 0 ||
                    CuDriver.ModuleGetFunction(out s_fnL2ScanSplitK, s_cuModule, "vector_l2_scan_splitk_fp32") != 0)
                {
                    RollbackNvidiaInit();
                    Volatile.Write(ref s_nvidiaAvailable, false);
                    return false;
                }

                if (CuDriver.MemGetInfo(out _, out nuint totalVram) == 0 && totalVram > 0)
                {
                    nuint half = totalVram / 2;
                    nuint twoGb = (nuint)(2L * 1024 * 1024 * 1024);
                    nuint minBudget = (nuint)(64 * 1024 * 1024);
                    s_vramCacheBudgetBytes = Math.Max(minBudget, Math.Min(twoGb, half));
                }

                Volatile.Write(ref s_nvidiaAvailable, true);
            }
            catch (Exception ex)
            {
                System.Diagnostics.Trace.TraceWarning($"[GpuVectorAccelerator] CUDA init failed: {ex.Message}");
                RollbackNvidiaInit();
                Volatile.Write(ref s_nvidiaAvailable, false);
            }
            finally
            {
                Volatile.Write(ref s_nvidiaInitialized, true);
            }

            return Volatile.Read(ref s_nvidiaAvailable);
        }
    }

    private static void RollbackNvidiaInit()
    {
        s_fnDotScan = IntPtr.Zero;
        s_fnDotScanSplitK = IntPtr.Zero;
        s_fnDotScanInt8Dp4a = IntPtr.Zero;
        s_fnBatchDotScan = IntPtr.Zero;
        s_fnL2Scan = IntPtr.Zero;
        s_fnL2ScanSplitK = IntPtr.Zero;

        if (s_cuModule != IntPtr.Zero)
        {
            TryCleanup(() => CuDriver.ModuleUnload(s_cuModule), "CUDA", "ModuleUnload");
            s_cuModule = IntPtr.Zero;
        }
        if (s_cudaBufferPool is not null)
        {
            TryCleanup(() => s_cudaBufferPool.Dispose(), "CUDA", "BufferPool.Dispose");
            s_cudaBufferPool = null;
        }
        if (s_nvEngine is not null)
        {
            TryCleanup(() => s_nvEngine.Dispose(), "CUDA", "Engine.Dispose");
            s_nvEngine = null;
        }
    }

    private static byte[]? LoadEmbeddedHipHsaco()
    {
        var asm = typeof(GpuVectorAccelerator).Assembly;
        foreach (string resName in asm.GetManifestResourceNames())
        {
            if (resName.EndsWith(EmbeddedHipHsacoSuffix, StringComparison.OrdinalIgnoreCase))
            {
                using Stream? stream = asm.GetManifestResourceStream(resName);
                if (stream is null) return null;
                byte[] bytes = new byte[stream.Length];
                stream.ReadExactly(bytes);
                return bytes;
            }
        }

        string diskPath = Path.Combine(AppContext.BaseDirectory, "Kernels", EmbeddedHipHsacoSuffix);
        return File.Exists(diskPath) ? File.ReadAllBytes(diskPath) : null;
    }

    private static bool EnsureHipInitialized()
    {
        if (OperatingSystem.IsMacOS()) return false;
        if (Volatile.Read(ref s_hipInitialized)) return Volatile.Read(ref s_hipAvailable);
        lock (s_amdInitLock)
        {
            if (s_hipInitialized) return s_hipAvailable;
            try
            {
                if (!HipDriver.IsAvailable())
                {
                    Volatile.Write(ref s_hipAvailable, false);
                    return false;
                }

                byte[]? hsaco = LoadEmbeddedHipHsaco();
                if (hsaco is null || hsaco.Length == 0)
                {
                    Volatile.Write(ref s_hipAvailable, false);
                    return false;
                }

                var amdEngine = new AmdRdnaEngine();
                amdEngine.Initialize();
                s_amdEngine = amdEngine;
                s_hipBufferPool = new GpuBufferPool<byte>(amdEngine);

                HsacoValidationResult validation = HsacoBundle.ValidateCov5(hsaco, amdEngine.GcnArchName);
                if (!validation.IsValid)
                {
                    System.Diagnostics.Trace.TraceWarning($"[GpuVectorAccelerator] HSACO validation warning: {validation.DiagnosticMessage}");
                    RollbackHipInit();
                    Volatile.Write(ref s_hipAvailable, false);
                    return false;
                }

                s_hipModule = amdEngine.LoadModuleForCurrentArch(hsaco);
                s_hipFnDotScan = amdEngine.GetFunction(s_hipModule, "vector_dot_scan_fp32");
                s_hipFnDotScanSplitK = amdEngine.GetFunction(s_hipModule, "vector_dot_scan_splitk_fp32");
                s_hipFnDotScanInt8 = amdEngine.GetFunction(s_hipModule, "vector_dot_scan_int8");
                s_hipFnBatchDotScan = amdEngine.GetFunction(s_hipModule, "vector_batch_dot_scan_fp32");
                s_hipFnL2Scan = amdEngine.GetFunction(s_hipModule, "vector_l2_scan_fp32");
                s_hipFnL2ScanSplitK = amdEngine.GetFunction(s_hipModule, "vector_l2_scan_splitk_fp32");

                Volatile.Write(ref s_hipAvailable, true);
            }
            catch (Exception ex)
            {
                System.Diagnostics.Trace.TraceWarning($"[GpuVectorAccelerator] AMD HIP init failed: {ex.Message}");
                RollbackHipInit();
                Volatile.Write(ref s_hipAvailable, false);
            }
            finally
            {
                Volatile.Write(ref s_hipInitialized, true);
            }

            return Volatile.Read(ref s_hipAvailable);
        }
    }

    private static void RollbackHipInit()
    {
        s_hipFnDotScan = IntPtr.Zero;
        s_hipFnDotScanSplitK = IntPtr.Zero;
        s_hipFnDotScanInt8 = IntPtr.Zero;
        s_hipFnBatchDotScan = IntPtr.Zero;
        s_hipFnL2Scan = IntPtr.Zero;
        s_hipFnL2ScanSplitK = IntPtr.Zero;

        if (s_hipModule != IntPtr.Zero && s_amdEngine is { IsInitialized: true })
        {
            TryCleanup(() => s_amdEngine.UnloadModule(s_hipModule), "HIP", "UnloadModule");
            s_hipModule = IntPtr.Zero;
        }
        if (s_hipBufferPool is not null)
        {
            TryCleanup(() => s_hipBufferPool.Dispose(), "HIP", "BufferPool.Dispose");
            s_hipBufferPool = null;
        }
        if (s_amdEngine is not null)
        {
            TryCleanup(() => s_amdEngine.Dispose(), "HIP", "Engine.Dispose");
            s_amdEngine = null;
        }
    }

    private static bool EnsureVulkanInitialized()
    {
        if (Volatile.Read(ref s_vkInitialized)) return Volatile.Read(ref s_vkAvailable);
        lock (s_vkInitLock)
        {
            if (s_vkInitialized) return s_vkAvailable;
            try
            {
                if (!VulkanDriver.IsAvailable() || !VulkanContext.IsSupported)
                {
                    Volatile.Write(ref s_vkAvailable, false);
                    return false;
                }

                var devices = VulkanContext.EnumerateDevices();
                if (devices.Count == 0)
                {
                    Volatile.Write(ref s_vkAvailable, false);
                    return false;
                }

                int primaryOrdinal = -1;
                int amdOrdinal = -1;
                int discreteFallbackOrdinal = -1;

                foreach (var dev in devices)
                {
                    if (dev.DeviceType == VulkanDriver.VK_PHYSICAL_DEVICE_TYPE_CPU) continue;

                    if (primaryOrdinal < 0) primaryOrdinal = dev.Ordinal;
                    if (dev.DeviceType == VulkanDriver.VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU && discreteFallbackOrdinal < 0)
                    {
                        discreteFallbackOrdinal = dev.Ordinal;
                    }

                    string lower = dev.Name.ToLowerInvariant();
                    if (amdOrdinal < 0 && (dev.VendorId == 0x1002 || lower.Contains("amd") || lower.Contains("radeon")))
                    {
                        amdOrdinal = dev.Ordinal;
                    }
                }

                if (discreteFallbackOrdinal >= 0) primaryOrdinal = discreteFallbackOrdinal;
                if (primaryOrdinal < 0)
                {
                    Volatile.Write(ref s_vkAvailable, false);
                    return false;
                }

                s_vkPrimary = CreateVulkanBackendState(primaryOrdinal);
                if (amdOrdinal >= 0)
                {
                    s_vkAmd = amdOrdinal == primaryOrdinal
                        ? s_vkPrimary
                        : CreateVulkanBackendState(amdOrdinal);
                }

                Volatile.Write(ref s_vkAvailable, s_vkPrimary is not null);
            }
            catch (Exception ex)
            {
                System.Diagnostics.Trace.TraceWarning($"[GpuVectorAccelerator] Vulkan init failed: {ex.Message}");
                RollbackVulkanInit();
                Volatile.Write(ref s_vkAvailable, false);
            }
            finally
            {
                Volatile.Write(ref s_vkInitialized, true);
            }

            return Volatile.Read(ref s_vkAvailable);
        }
    }

    private static VulkanBackendState CreateVulkanBackendState(int deviceOrdinal)
    {
        var engine = new VulkanEngine(deviceOrdinal);
        try
        {
            engine.Initialize();
            var pool = new GpuBufferPool<byte>(engine);
            var pDot = engine.CreateComputePipeline(VulkanVectorShaders.VectorDotScanFp32Spirv, 3, (uint)sizeof(VulkanScanPushConstants));
            var pL2 = engine.CreateComputePipeline(VulkanVectorShaders.VectorL2ScanFp32Spirv, 3, (uint)sizeof(VulkanScanPushConstants));
            var pInt8 = engine.CreateComputePipeline(VulkanVectorShaders.VectorDotScanInt8Spirv, 3, (uint)sizeof(VulkanInt8PushConstants));
            var pBatch = engine.CreateComputePipeline(VulkanVectorShaders.VectorBatchDotScanFp32Spirv, 3, (uint)sizeof(VulkanBatchPushConstants));

            return new VulkanBackendState
            {
                Engine = engine,
                BufferPool = pool,
                PipeDotFp32 = pDot,
                PipeL2Fp32 = pL2,
                PipeDotInt8 = pInt8,
                PipeBatchDotFp32 = pBatch
            };
        }
        catch
        {
            engine.Dispose();
            throw;
        }
    }

    private static void RollbackVulkanInit()
    {
        if (s_vkAmd is not null && !ReferenceEquals(s_vkAmd, s_vkPrimary))
        {
            s_vkAmd.Dispose();
        }
        s_vkAmd = null;
        if (s_vkPrimary is not null)
        {
            s_vkPrimary.Dispose();
            s_vkPrimary = null;
        }
    }

    /// <summary>
    /// Releases all pooled CUDA, AMD HIP, and Vulkan buffers, streams, pipelines, pinned host buffers,
    /// cached VRAM allocations, loaded modules, and active device contexts. Safe to call multiple times;
    /// subsequent GPU calls will re-initialize cleanly.
    /// </summary>
    public static void ReleaseGpuResources()
    {
        s_lifecycleLock.EnterWriteLock();
        try
        {
            lock (s_initLock)
            lock (s_amdInitLock)
            lock (s_vkInitLock)
            {
                lock (s_cudaPoolLock)
                {
                    while (s_inUseCudaSlots > 0)
                    {
                        Monitor.Wait(s_cudaPoolLock, 50);
                    }

                    if (s_nvEngine is { IsInitialized: true })
                    {
                        TryCleanup(() => CuDriver.CtxSetCurrent(s_nvEngine.ContextHandle), "CUDA", "CtxSetCurrent");
                    }

                    foreach (var slot in s_cudaSlots)
                    {
                        DestroyCudaSlot(slot);
                    }
                    s_cudaSlots.Clear();
                    s_freeCudaSlots.Clear();
                }

                lock (s_hipPoolLock)
                {
                    while (s_inUseHipSlots > 0)
                    {
                        Monitor.Wait(s_hipPoolLock, 50);
                    }

                    foreach (var slot in s_hipSlots)
                    {
                        DestroyHipSlot(slot);
                    }
                    s_hipSlots.Clear();
                    s_freeHipSlots.Clear();
                }

                lock (s_cacheLock)
                {
                    foreach (var entry in s_vramCache.Values)
                    {
                        if (entry.Buffer is not null)
                        {
                            var buf = entry.Buffer;
                            TryCleanup(() => buf.Dispose(), buf.BackendKind.ToString(), "Buffer.Dispose(vramCache)");
                            entry.Buffer = null;
                        }
                    }
                    s_vramCache.Clear();
                    s_cachedTotalBytes = 0;
                }

                RollbackNvidiaInit();
                Volatile.Write(ref s_nvidiaAvailable, false);
                Volatile.Write(ref s_nvidiaInitialized, false);

                RollbackHipInit();
                Volatile.Write(ref s_hipAvailable, false);
                Volatile.Write(ref s_hipInitialized, false);

                lock (s_vkDispatchLock)
                {
                    RollbackVulkanInit();
                    Volatile.Write(ref s_vkAvailable, false);
                    Volatile.Write(ref s_vkInitialized, false);
                }

                if (OperatingSystem.IsMacOS())
                {
                    ReleaseMetalResourcesMacOS();
                }
            }
        }
        finally
        {
            s_lifecycleLock.ExitWriteLock();
        }
    }

    private static void DestroyCudaSlot(CudaExecutionSlot slot)
    {
        if (slot.Stream != IntPtr.Zero)
        {
            TryCleanup(() => DeviceSync.SynchronizeCuda(slot.Stream), "CUDA", "SynchronizeCuda");
            TryCleanup(() => CuDriver.StreamDestroy(slot.Stream), "CUDA", "StreamDestroy");
            slot.Stream = IntPtr.Zero;
        }
        slot.DQuery?.Dispose(); slot.DQuery = null;
        slot.DScores?.Dispose(); slot.DScores = null;
        slot.DEphemeralDb?.Dispose(); slot.DEphemeralDb = null;
        slot.HQueryPinned?.Dispose(); slot.HQueryPinned = null;
        slot.HScoresPinned?.Dispose(); slot.HScoresPinned = null;
        slot.HStagingPinned?.Dispose(); slot.HStagingPinned = null;
    }

    private static void DestroyHipSlot(HipExecutionSlot slot)
    {
        if (slot.Stream != IntPtr.Zero)
        {
            TryCleanup(() =>
            {
                if (s_amdEngine is { IsInitialized: true })
                    DeviceSync.SynchronizeHip(slot.Stream, s_amdEngine.DeviceOrdinal);
            }, "HIP", "SynchronizeHip");
            TryCleanup(() => HipDriver.StreamDestroy(slot.Stream), "HIP", "StreamDestroy");
            slot.Stream = IntPtr.Zero;
        }
        slot.DQuery?.Dispose(); slot.DQuery = null;
        slot.DScores?.Dispose(); slot.DScores = null;
        slot.DEphemeralDb?.Dispose(); slot.DEphemeralDb = null;
        slot.HQueryPinned?.Dispose(); slot.HQueryPinned = null;
        slot.HScoresPinned?.Dispose(); slot.HScoresPinned = null;
        slot.HStagingPinned?.Dispose(); slot.HStagingPinned = null;
    }

    private static CudaExecutionSlot? AcquireCudaSlot()
    {
        CudaExecutionSlot slot;
        lock (s_cudaPoolLock)
        {
            while (s_freeCudaSlots.Count == 0 && s_cudaSlots.Count >= MaxExecutionSlots)
            {
                Monitor.Wait(s_cudaPoolLock);
            }

            if (s_freeCudaSlots.Count > 0)
            {
                slot = s_freeCudaSlots.Pop();
            }
            else
            {
                slot = new CudaExecutionSlot();
                s_cudaSlots.Add(slot);
            }

            s_inUseCudaSlots++;
        }

        if (slot.Stream == IntPtr.Zero)
        {
            if (CuDriver.StreamCreate(out IntPtr stream, CuDriver.CU_STREAM_NON_BLOCKING) != 0)
            {
                ReleaseCudaSlot(slot);
                return null;
            }
            slot.Stream = stream;
        }

        return slot;
    }

    private static void ReleaseCudaSlot(CudaExecutionSlot slot)
    {
        if (slot.HasPendingWork && slot.Stream != IntPtr.Zero)
        {
            try { DeviceSync.SynchronizeCuda(slot.Stream); } catch { }
            slot.HasPendingWork = false;
        }
        lock (s_cudaPoolLock)
        {
            s_freeCudaSlots.Push(slot);
            s_inUseCudaSlots--;
            Monitor.PulseAll(s_cudaPoolLock);
        }
    }

    private static HipExecutionSlot? AcquireHipSlot()
    {
        HipExecutionSlot slot;
        lock (s_hipPoolLock)
        {
            while (s_freeHipSlots.Count == 0 && s_hipSlots.Count >= MaxExecutionSlots)
            {
                Monitor.Wait(s_hipPoolLock);
            }

            if (s_freeHipSlots.Count > 0)
            {
                slot = s_freeHipSlots.Pop();
            }
            else
            {
                slot = new HipExecutionSlot();
                s_hipSlots.Add(slot);
            }

            s_inUseHipSlots++;
        }

        if (slot.Stream == IntPtr.Zero)
        {
            if (HipDriver.StreamCreateWithFlags(out IntPtr stream, HipDriver.HIP_STREAM_NON_BLOCKING) != 0)
            {
                ReleaseHipSlot(slot);
                return null;
            }
            slot.Stream = stream;
        }

        return slot;
    }

    private static void ReleaseHipSlot(HipExecutionSlot slot)
    {
        if (slot.HasPendingWork && slot.Stream != IntPtr.Zero && s_amdEngine is not null)
        {
            try { DeviceSync.SynchronizeHip(slot.Stream, s_amdEngine.DeviceOrdinal); } catch { }
            slot.HasPendingWork = false;
        }
        lock (s_hipPoolLock)
        {
            s_freeHipSlots.Push(slot);
            s_inUseHipSlots--;
            Monitor.PulseAll(s_hipPoolLock);
        }
    }

    private static bool EnsureCudaSlotBuffers(CudaExecutionSlot slot, nuint bytesQuery, nuint bytesScores)
    {
        int qCount = checked((int)Math.Max(1UL, (ulong)bytesQuery));
        int sCount = checked((int)Math.Max(1UL, (ulong)bytesScores));

        if (slot.DQuery is null || slot.DQuery.ElementCount < qCount)
        {
            slot.DQuery?.Dispose();
            slot.DQuery = GpuBuffer<byte>.AllocateCuda(qCount);
        }
        if (slot.HQueryPinned is null || slot.HQueryPinned.ElementCount < qCount)
        {
            slot.HQueryPinned?.Dispose();
            slot.HQueryPinned = PinnedHostBuffer<byte>.AllocateCuda(qCount, deviceMapped: false);
        }
        if (slot.DScores is null || slot.DScores.ElementCount < sCount)
        {
            slot.DScores?.Dispose();
            slot.DScores = GpuBuffer<byte>.AllocateCuda(sCount);
        }
        if (slot.HScoresPinned is null || slot.HScoresPinned.ElementCount < sCount)
        {
            slot.HScoresPinned?.Dispose();
            slot.HScoresPinned = PinnedHostBuffer<byte>.AllocateCuda(sCount, deviceMapped: false);
        }
        return true;
    }

    private static bool EnsureHipSlotBuffers(AmdRdnaEngine engine, HipExecutionSlot slot, nuint bytesQuery, nuint bytesScores)
    {
        int qCount = checked((int)Math.Max(1UL, (ulong)bytesQuery));
        int sCount = checked((int)Math.Max(1UL, (ulong)bytesScores));

        if (slot.DQuery is null || slot.DQuery.ElementCount < qCount)
        {
            slot.DQuery?.Dispose();
            slot.DQuery = GpuBuffer<byte>.AllocateHip(engine, qCount);
        }
        if (slot.HQueryPinned is null || slot.HQueryPinned.ElementCount < qCount)
        {
            slot.HQueryPinned?.Dispose();
            slot.HQueryPinned = PinnedHostBuffer<byte>.AllocateOptimal(engine, qCount);
        }
        if (slot.DScores is null || slot.DScores.ElementCount < sCount)
        {
            slot.DScores?.Dispose();
            slot.DScores = GpuBuffer<byte>.AllocateHip(engine, sCount);
        }
        if (slot.HScoresPinned is null || slot.HScoresPinned.ElementCount < sCount)
        {
            slot.HScoresPinned?.Dispose();
            slot.HScoresPinned = PinnedHostBuffer<byte>.AllocateOptimal(engine, sCount);
        }
        return true;
    }

    private static bool UploadDbViaPinnedStaging(
        GpuBuffer<byte> deviceDest,
        ref PinnedHostBuffer<byte>? staging,
        bool useCuda,
        AmdRdnaEngine? amdEngine,
        void* hSrc,
        nuint totalBytes,
        IntPtr stream)
    {
        if (totalBytes == 0) return true;
        int desiredStaging = checked((int)Math.Min(totalBytes, StagingChunkBytes));
        if (staging is null || staging.ElementCount < desiredStaging)
        {
            staging?.Dispose();
            staging = useCuda
                ? PinnedHostBuffer<byte>.AllocateCuda(desiredStaging, deviceMapped: false)
                : PinnedHostBuffer<byte>.AllocateOptimal(amdEngine!, desiredStaging);
        }

        nuint offset = 0;
        while (offset < totalBytes)
        {
            int chunk = checked((int)Math.Min(totalBytes - offset, (nuint)staging.ElementCount));
            if (offset > 0)
            {
                if (useCuda)
                {
                    DeviceSync.SynchronizeCuda(stream);
                }
                else
                {
                    DeviceSync.SynchronizeHip(stream, amdEngine!.DeviceOrdinal);
                }
            }

            new ReadOnlySpan<byte>((byte*)hSrc + offset, chunk).CopyTo(staging.Span.Slice(0, chunk));
            deviceDest.CopyFromHost(staging.ReadOnlySpan.Slice(0, chunk), dstElementOffset: checked((int)offset), stream: stream);
            offset += (nuint)chunk;
        }

        return true;
    }

    private static bool AcquireOrUploadDbBuffer(
        GpuBackendKind backend,
        GpuBufferPool<byte> pool,
        ref GpuBuffer<byte>? ephemeralSlotBuffer,
        ref PinnedHostBuffer<byte>? stagingBuffer,
        AmdRdnaEngine? amdEngine,
        IntPtr stream,
        void* hDbPtr,
        nuint bytesDb,
        long storageId,
        int chunkIndex,
        long storageVersion,
        GpuDataKind kind,
        out GpuBuffer<byte>? dbBuffer,
        out VramCacheEntry? cacheEntry,
        byte subShard = 0)
    {
        dbBuffer = null;
        cacheEntry = null;
        int byteLen = checked((int)bytesDb);

        if (storageId <= 0)
        {
            if (ephemeralSlotBuffer is null || ephemeralSlotBuffer.ElementCount < byteLen)
            {
                ephemeralSlotBuffer?.Dispose();
                ephemeralSlotBuffer = GpuBuffer<byte>.Allocate(pool.Engine, byteLen);
            }

            if (backend == GpuBackendKind.Vulkan)
            {
                ephemeralSlotBuffer.CopyFromHost(new ReadOnlySpan<byte>(hDbPtr, byteLen), dstElementOffset: 0);
            }
            else
            {
                if (!UploadDbViaPinnedStaging(ephemeralSlotBuffer, ref stagingBuffer, backend == GpuBackendKind.Cuda, amdEngine, hDbPtr, bytesDb, stream))
                    return false;
            }

            dbBuffer = ephemeralSlotBuffer;
            return true;
        }

        var key = new VramCacheKey(storageId, chunkIndex, kind, backend, subShard);
        List<GpuBuffer<byte>>? toFree = null;

        lock (s_cacheLock)
        {
            if (s_vramCache.TryGetValue(key, out var existing))
            {
                if (existing.StorageVersion == storageVersion && existing.ByteSize == bytesDb && !existing.PendingFree && existing.Buffer is { IsDisposed: false })
                {
                    existing.ActiveUsers++;
                    existing.LastUsedTick = ++s_lruTick;
                    Interlocked.Increment(ref s_cacheHits);
                    dbBuffer = existing.Buffer;
                    cacheEntry = existing;
                    return true;
                }

                s_vramCache.Remove(key);
                s_cachedTotalBytes -= existing.ByteSize;
                if (existing.ActiveUsers == 0 && existing.Buffer is not null)
                {
                    toFree ??= new List<GpuBuffer<byte>>();
                    toFree.Add(existing.Buffer);
                    existing.Buffer = null;
                }
                else
                {
                    existing.PendingFree = true;
                }
            }

            Interlocked.Increment(ref s_cacheMisses);
            EvictLruLocked(bytesDb, ref toFree);
        }

        ReturnOrDisposeBuffers(pool, toFree);

        GpuBuffer<byte> newBuf;
        try
        {
            newBuf = pool.Rent(byteLen);
        }
        catch (OutOfMemoryException)
        {
            List<GpuBuffer<byte>>? allIdle = null;
            lock (s_cacheLock)
            {
                EvictAllIdleLocked(ref allIdle);
            }
            ReturnOrDisposeBuffers(pool, allIdle);
            newBuf = pool.Rent(byteLen);
        }

        bool uploadOk = false;
        try
        {
            if (backend == GpuBackendKind.Vulkan)
            {
                newBuf.CopyFromHost(new ReadOnlySpan<byte>(hDbPtr, byteLen), dstElementOffset: 0);
                DeviceSync.WaitForBuffer(newBuf);
                uploadOk = true;
            }
            else
            {
                uploadOk = UploadDbViaPinnedStaging(newBuf, ref stagingBuffer, backend == GpuBackendKind.Cuda, amdEngine, hDbPtr, bytesDb, stream);
                if (uploadOk)
                {
                    if (backend == GpuBackendKind.Cuda)
                        DeviceSync.SynchronizeCuda(stream);
                    else
                        DeviceSync.SynchronizeHip(stream, amdEngine!.DeviceOrdinal);
                }
            }
        }
        catch
        {
            uploadOk = false;
        }

        if (!uploadOk)
        {
            pool.Return(newBuf);
            return false;
        }

        GpuBuffer<byte>? duplicateToFree = null;
        List<GpuBuffer<byte>>? replacedToFree = null;

        lock (s_cacheLock)
        {
            if (s_vramCache.TryGetValue(key, out var raceWinner) &&
                raceWinner.StorageVersion == storageVersion &&
                raceWinner.ByteSize == bytesDb &&
                !raceWinner.PendingFree &&
                raceWinner.Buffer is { IsDisposed: false })
            {
                raceWinner.ActiveUsers++;
                raceWinner.LastUsedTick = ++s_lruTick;
                duplicateToFree = newBuf;
                dbBuffer = raceWinner.Buffer;
                cacheEntry = raceWinner;
            }
            else
            {
                if (s_vramCache.TryGetValue(key, out var stale))
                {
                    s_vramCache.Remove(key);
                    s_cachedTotalBytes -= stale.ByteSize;
                    if (stale.ActiveUsers == 0 && stale.Buffer is not null)
                    {
                        replacedToFree ??= new List<GpuBuffer<byte>>();
                        replacedToFree.Add(stale.Buffer);
                        stale.Buffer = null;
                    }
                    else
                    {
                        stale.PendingFree = true;
                    }
                }

                EvictLruLocked(bytesDb, ref replacedToFree);

                var newEntry = new VramCacheEntry
                {
                    Key = key,
                    StorageVersion = storageVersion,
                    ByteSize = bytesDb,
                    Buffer = newBuf,
                    LastUsedTick = ++s_lruTick,
                    ActiveUsers = 1,
                    PendingFree = false
                };

                s_vramCache[key] = newEntry;
                s_cachedTotalBytes += bytesDb;
                dbBuffer = newBuf;
                cacheEntry = newEntry;
            }
        }

        if (duplicateToFree is not null)
        {
            pool.Return(duplicateToFree);
        }
        ReturnOrDisposeBuffers(pool, replacedToFree);

        return true;
    }

    private static void EvictLruLocked(nuint incomingBytes, ref List<GpuBuffer<byte>>? toFree)
    {
        while (s_vramCache.Count >= MaxCacheSlots ||
               (s_cachedTotalBytes + incomingBytes > s_vramCacheBudgetBytes && s_vramCache.Count > 0))
        {
            VramCacheEntry? lruVictim = null;
            long minTick = long.MaxValue;

            foreach (var candidate in s_vramCache.Values)
            {
                if (candidate.ActiveUsers == 0 && candidate.LastUsedTick < minTick)
                {
                    minTick = candidate.LastUsedTick;
                    lruVictim = candidate;
                }
            }

            if (lruVictim is null) break;

            s_vramCache.Remove(lruVictim.Key);
            s_cachedTotalBytes -= lruVictim.ByteSize;
            if (lruVictim.Buffer is not null)
            {
                toFree ??= new List<GpuBuffer<byte>>();
                toFree.Add(lruVictim.Buffer);
                lruVictim.Buffer = null;
            }
        }
    }

    private static void EvictAllIdleLocked(ref List<GpuBuffer<byte>>? toFree)
    {
        List<VramCacheKey>? keysToRemove = null;
        foreach (var kvp in s_vramCache)
        {
            if (kvp.Value.ActiveUsers == 0)
            {
                keysToRemove ??= new List<VramCacheKey>();
                keysToRemove.Add(kvp.Key);
            }
        }

        if (keysToRemove is null) return;
        foreach (var k in keysToRemove)
        {
            var entry = s_vramCache[k];
            s_vramCache.Remove(k);
            s_cachedTotalBytes -= entry.ByteSize;
            if (entry.Buffer is not null)
            {
                toFree ??= new List<GpuBuffer<byte>>();
                toFree.Add(entry.Buffer);
                entry.Buffer = null;
            }
        }
    }

    private static void ReturnOrDisposeBuffers(GpuBufferPool<byte> pool, List<GpuBuffer<byte>>? buffers)
    {
        if (buffers is null) return;
        GpuBackendKind poolBackend = pool.Engine switch
        {
            NvidiaSassEngine => GpuBackendKind.Cuda,
            AmdRdnaEngine => GpuBackendKind.Hip,
            VulkanEngine => GpuBackendKind.Vulkan,
            _ => GpuBackendKind.Unknown
        };
        foreach (var buf in buffers)
        {
            if (!buf.IsDisposed)
            {
                if (buf.BackendKind == poolBackend)
                {
                    pool.Return(buf);
                }
                else
                {
                    TryCleanup(() => buf.Dispose(), buf.BackendKind.ToString(), "Buffer.Dispose(evicted)");
                }
            }
        }
    }

    private static void ReleaseDbBuffer(VramCacheEntry? entry)
    {
        if (entry is null) return;
        GpuBuffer<byte>? bufToFree = null;

        lock (s_cacheLock)
        {
            entry.ActiveUsers--;
            if (entry.ActiveUsers == 0 && entry.PendingFree && entry.Buffer is not null)
            {
                bufToFree = entry.Buffer;
                entry.Buffer = null;
            }
        }

        if (bufToFree is not null)
        {
            TryCleanup(() => bufToFree.Dispose(), bufToFree.BackendKind.ToString(), "Buffer.Dispose(pendingFree)");
        }
    }

    #endregion

    #region Vector Similarity Scan Offload

    /// <summary>
    /// Executes a brute-force similarity scan on GPU for a single query against a block of vectors.
    /// Returns true if executed on GPU, false if caller should use CPU fallback.
    /// </summary>
    public static bool ScanChunkGpu(
        ReadOnlySpan<float> query,
        ReadOnlySpan<float> chunkVectors,
        Span<float> scores,
        int vectorCount,
        int dimensions,
        bool isL2Distance = false,
        GpuTarget target = GpuTarget.Auto)
        => ScanChunkGpu(query, chunkVectors, scores, vectorCount, dimensions, isL2Distance, target, storageId: 0, chunkIndex: 0, storageVersion: 0);

    /// <summary>
    /// Executes a brute-force similarity scan on GPU with explicit storage identity and mutation version for safe VRAM caching.
    /// </summary>
    public static bool ScanChunkGpu(
        ReadOnlySpan<float> query,
        ReadOnlySpan<float> chunkVectors,
        Span<float> scores,
        int vectorCount,
        int dimensions,
        bool isL2Distance,
        GpuTarget target,
        long storageId,
        int chunkIndex,
        long storageVersion)
    {
        if (vectorCount <= 0 || dimensions <= 0) return false;
        if (query.Length < dimensions || (long)chunkVectors.Length < (long)vectorCount * dimensions || scores.Length < vectorCount)
            return false;

        switch (target)
        {
            case GpuTarget.Cpu:
                return false;

            case GpuTarget.Nvidia:
                return ExecuteNvidiaScan(query, chunkVectors, scores, vectorCount, dimensions, isL2Distance, storageId, chunkIndex, storageVersion);

            case GpuTarget.Amd:
                return ExecuteAmdScan(query, chunkVectors, scores, vectorCount, dimensions, isL2Distance, storageId, chunkIndex, storageVersion);

            case GpuTarget.Vulkan:
                return ExecuteVulkanScan(amdOnly: false, query, chunkVectors, scores, vectorCount, dimensions, isL2Distance, storageId, chunkIndex, storageVersion);

            case GpuTarget.Metal:
                return OperatingSystem.IsMacOS() && ExecuteMetalScanMacOS(query, chunkVectors, scores, vectorCount, dimensions, isL2Distance, storageId, chunkIndex, storageVersion);

            case GpuTarget.DualGpu:
                return ExecuteDualGpuScan(query, chunkVectors, scores, vectorCount, dimensions, isL2Distance, storageId, chunkIndex, storageVersion);

            case GpuTarget.Auto:
            default:
                if (vectorCount < 5_000) return false;
                if (OperatingSystem.IsMacOS() && IsMetalAvailable &&
                    ExecuteMetalScanMacOS(query, chunkVectors, scores, vectorCount, dimensions, isL2Distance, storageId, chunkIndex, storageVersion))
                {
                    return true;
                }
                if (EnsureNvidiaInitialized() &&
                    ExecuteNvidiaScan(query, chunkVectors, scores, vectorCount, dimensions, isL2Distance, storageId, chunkIndex, storageVersion))
                {
                    return true;
                }
                if (IsAmdAvailable &&
                    ExecuteAmdScan(query, chunkVectors, scores, vectorCount, dimensions, isL2Distance, storageId, chunkIndex, storageVersion))
                {
                    return true;
                }
                if (EnsureVulkanInitialized() &&
                    ExecuteVulkanScan(amdOnly: false, query, chunkVectors, scores, vectorCount, dimensions, isL2Distance, storageId, chunkIndex, storageVersion))
                {
                    return true;
                }
                return false;
        }
    }

    private static bool TryEnterNvidiaExecutionReadLock()
    {
        for (int attempt = 0; attempt < 2; attempt++)
        {
            if (!EnsureNvidiaInitialized()) return false;
            s_lifecycleLock.EnterReadLock();
            if (Volatile.Read(ref s_nvidiaAvailable) && s_nvEngine is { IsInitialized: true })
            {
                return true;
            }
            s_lifecycleLock.ExitReadLock();
        }
        return false;
    }

    private static bool TryEnterHipExecutionReadLock()
    {
        for (int attempt = 0; attempt < 2; attempt++)
        {
            if (!EnsureHipInitialized()) return false;
            s_lifecycleLock.EnterReadLock();
            if (Volatile.Read(ref s_hipAvailable) && s_amdEngine is { IsInitialized: true })
            {
                return true;
            }
            s_lifecycleLock.ExitReadLock();
        }
        return false;
    }

    private static bool TryEnterVulkanExecutionReadLock(bool amdOnly, out VulkanBackendState? state)
    {
        state = null;
        for (int attempt = 0; attempt < 2; attempt++)
        {
            if (!EnsureVulkanInitialized()) return false;
            s_lifecycleLock.EnterReadLock();
            VulkanBackendState? candidate = amdOnly ? s_vkAmd : s_vkPrimary;
            if (Volatile.Read(ref s_vkAvailable) && candidate is { Engine.IsInitialized: true })
            {
                state = candidate;
                return true;
            }
            s_lifecycleLock.ExitReadLock();
        }
        return false;
    }

    private static bool ExecuteNvidiaScan(
        ReadOnlySpan<float> query,
        ReadOnlySpan<float> chunkVectors,
        Span<float> scores,
        int vectorCount,
        int dimensions,
        bool isL2Distance,
        long storageId,
        int chunkIndex,
        long storageVersion,
        byte subShard = 0)
    {
        if (!TryEnterNvidiaExecutionReadLock()) return false;
        try
        {
            if (s_nvEngine is null || s_cudaBufferPool is null) return false;
            if (CuDriver.CtxSetCurrent(s_nvEngine.ContextHandle) != 0) return false;

            nuint bytesQuery = (nuint)((long)dimensions * sizeof(float));
            nuint bytesDb = (nuint)((long)vectorCount * dimensions * sizeof(float));
            nuint bytesScores = (nuint)((long)vectorCount * sizeof(float));

            CudaExecutionSlot? slot = AcquireCudaSlot();
            if (slot is null) return false;

            VramCacheEntry? cacheEntry = null;
            try
            {
                if (!EnsureCudaSlotBuffers(slot, bytesQuery, bytesScores))
                    return false;

                fixed (float* pDb = chunkVectors)
                {
                    query.Slice(0, dimensions).CopyTo(MemoryMarshal.Cast<byte, float>(slot.HQueryPinned!.Span).Slice(0, dimensions));
                    slot.HasPendingWork = true;
                    slot.DQuery!.CopyFromHost(slot.HQueryPinned.ReadOnlySpan.Slice(0, (int)bytesQuery), dstElementOffset: 0, stream: slot.Stream);

                    if (!AcquireOrUploadDbBuffer(
                        GpuBackendKind.Cuda,
                        s_cudaBufferPool,
                        ref slot.DEphemeralDb,
                        ref slot.HStagingPinned,
                        amdEngine: null,
                        slot.Stream,
                        pDb,
                        bytesDb,
                        storageId,
                        chunkIndex,
                        storageVersion,
                        GpuDataKind.Fp32,
                        out GpuBuffer<byte>? dbBuffer,
                        out cacheEntry,
                        subShard) || dbBuffer is null)
                    {
                        return false;
                    }

                    IntPtr dQuery = slot.DQuery.DevicePointer;
                    IntPtr dDatabase = dbBuffer.DevicePointer;
                    IntPtr dScores = slot.DScores!.DevicePointer;
                    int vecCount = vectorCount;
                    int dims = dimensions;

                    void** kernelParams = stackalloc void*[5];
                    kernelParams[0] = &dQuery;
                    kernelParams[1] = &dDatabase;
                    kernelParams[2] = &dScores;
                    kernelParams[3] = &vecCount;
                    kernelParams[4] = &dims;

                    bool useSplitK = dimensions >= 128 &&
                        (isL2Distance ? s_fnL2ScanSplitK != IntPtr.Zero : s_fnDotScanSplitK != IntPtr.Zero);
                    IntPtr fn = isL2Distance
                        ? (useSplitK ? s_fnL2ScanSplitK : s_fnL2Scan)
                        : (useSplitK ? s_fnDotScanSplitK : s_fnDotScan);
                    uint blockSize = 256;
                    uint gridSize = useSplitK
                        ? (uint)((vectorCount + 7) / 8)
                        : (uint)((vectorCount + 255) / 256);

                    int launchRes = CuDriver.LaunchKernel(
                        fn,
                        gridSize, 1, 1,
                        blockSize, 1, 1,
                        0, slot.Stream,
                        (IntPtr)kernelParams,
                        IntPtr.Zero);

                    if (launchRes != 0) return false;

                    slot.DScores.CopyToHost(slot.HScoresPinned!.Span.Slice(0, (int)bytesScores), srcElementOffset: 0, stream: slot.Stream);
                    DeviceSync.SynchronizeCuda(slot.Stream);
                    slot.HasPendingWork = false;

                    MemoryMarshal.Cast<byte, float>(slot.HScoresPinned.ReadOnlySpan.Slice(0, (int)bytesScores)).CopyTo(scores);
                    return true;
                }
            }
            catch
            {
                return false;
            }
            finally
            {
                ReleaseDbBuffer(cacheEntry);
                ReleaseCudaSlot(slot);
            }
        }
        finally
        {
            s_lifecycleLock.ExitReadLock();
        }
    }

    private static bool ExecuteAmdScan(
        ReadOnlySpan<float> query,
        ReadOnlySpan<float> chunkVectors,
        Span<float> scores,
        int vectorCount,
        int dimensions,
        bool isL2Distance,
        long storageId,
        int chunkIndex,
        long storageVersion,
        byte subShard = 0)
    {
        if (EnsureHipInitialized() &&
            ExecuteHipScan(query, chunkVectors, scores, vectorCount, dimensions, isL2Distance, storageId, chunkIndex, storageVersion, subShard))
        {
            return true;
        }

        return ExecuteVulkanScan(amdOnly: true, query, chunkVectors, scores, vectorCount, dimensions, isL2Distance, storageId, chunkIndex, storageVersion);
    }

    private static bool ExecuteHipScan(
        ReadOnlySpan<float> query,
        ReadOnlySpan<float> chunkVectors,
        Span<float> scores,
        int vectorCount,
        int dimensions,
        bool isL2Distance,
        long storageId,
        int chunkIndex,
        long storageVersion,
        byte subShard = 0)
    {
        if (!TryEnterHipExecutionReadLock()) return false;
        try
        {
            if (s_amdEngine is null || s_hipBufferPool is null) return false;

            nuint bytesQuery = (nuint)((long)dimensions * sizeof(float));
            nuint bytesDb = (nuint)((long)vectorCount * dimensions * sizeof(float));
            nuint bytesScores = (nuint)((long)vectorCount * sizeof(float));

            HipExecutionSlot? slot = AcquireHipSlot();
            if (slot is null) return false;

            VramCacheEntry? cacheEntry = null;
            try
            {
                if (!EnsureHipSlotBuffers(s_amdEngine, slot, bytesQuery, bytesScores))
                    return false;

                fixed (float* pDb = chunkVectors)
                {
                    query.Slice(0, dimensions).CopyTo(MemoryMarshal.Cast<byte, float>(slot.HQueryPinned!.Span).Slice(0, dimensions));
                    slot.HasPendingWork = true;
                    slot.DQuery!.CopyFromHost(slot.HQueryPinned.ReadOnlySpan.Slice(0, (int)bytesQuery), dstElementOffset: 0, stream: slot.Stream);

                    if (!AcquireOrUploadDbBuffer(
                        GpuBackendKind.Hip,
                        s_hipBufferPool,
                        ref slot.DEphemeralDb,
                        ref slot.HStagingPinned,
                        s_amdEngine,
                        slot.Stream,
                        pDb,
                        bytesDb,
                        storageId,
                        chunkIndex,
                        storageVersion,
                        GpuDataKind.Fp32,
                        out GpuBuffer<byte>? dbBuffer,
                        out cacheEntry,
                        subShard) || dbBuffer is null)
                    {
                        return false;
                    }

                    IntPtr dQuery = slot.DQuery.DevicePointer;
                    IntPtr dDatabase = dbBuffer.DevicePointer;
                    IntPtr dScores = slot.DScores!.DevicePointer;
                    uint vecCount = (uint)vectorCount;
                    uint dims = (uint)dimensions;

                    IntPtr* kernelParams = stackalloc IntPtr[5];
                    kernelParams[0] = (IntPtr)(&dQuery);
                    kernelParams[1] = (IntPtr)(&dDatabase);
                    kernelParams[2] = (IntPtr)(&dScores);
                    kernelParams[3] = (IntPtr)(&vecCount);
                    kernelParams[4] = (IntPtr)(&dims);

                    int warpSize = s_amdEngine.DeviceInfo.WarpSize > 0 ? s_amdEngine.DeviceInfo.WarpSize : 32;
                    bool useSplitK = dimensions >= 64 &&
                        (isL2Distance ? s_hipFnL2ScanSplitK != IntPtr.Zero : s_hipFnDotScanSplitK != IntPtr.Zero);
                    IntPtr fn = isL2Distance
                        ? (useSplitK ? s_hipFnL2ScanSplitK : s_hipFnL2Scan)
                        : (useSplitK ? s_hipFnDotScanSplitK : s_hipFnDotScan);

                    const uint blockSize = 256;
                    int wavesPerBlock = Math.Max(1, (int)(blockSize / warpSize));
                    uint gridSize = useSplitK
                        ? (uint)((vectorCount + wavesPerBlock - 1) / wavesPerBlock)
                        : (uint)((vectorCount + 255) / 256);

                    s_amdEngine.LaunchKernel(
                        fn,
                        gridSize, 1, 1,
                        blockSize, 1, 1,
                        sharedMemBytes: 0,
                        stream: slot.Stream,
                        new ReadOnlySpan<IntPtr>(kernelParams, 5));

                    slot.DScores.CopyToHost(slot.HScoresPinned!.Span.Slice(0, (int)bytesScores), srcElementOffset: 0, stream: slot.Stream);
                    DeviceSync.SynchronizeHip(slot.Stream, s_amdEngine.DeviceOrdinal);
                    slot.HasPendingWork = false;

                    MemoryMarshal.Cast<byte, float>(slot.HScoresPinned.ReadOnlySpan.Slice(0, (int)bytesScores)).CopyTo(scores);
                    return true;
                }
            }
            catch
            {
                return false;
            }
            finally
            {
                ReleaseDbBuffer(cacheEntry);
                ReleaseHipSlot(slot);
            }
        }
        finally
        {
            s_lifecycleLock.ExitReadLock();
        }
    }

    private static bool ExecuteVulkanScan(
        bool amdOnly,
        ReadOnlySpan<float> query,
        ReadOnlySpan<float> chunkVectors,
        Span<float> scores,
        int vectorCount,
        int dimensions,
        bool isL2Distance,
        long storageId,
        int chunkIndex,
        long storageVersion)
    {
        if (!TryEnterVulkanExecutionReadLock(amdOnly, out VulkanBackendState? vk) || vk is null) return false;
        try
        {
            ulong bytesQuery = (ulong)dimensions * sizeof(float);
            ulong bytesDb = (ulong)vectorCount * (ulong)dimensions * sizeof(float);
            ulong bytesScores = (ulong)vectorCount * sizeof(float);

            uint maxRange = vk.Engine.MaxStorageBufferRange;
            if (maxRange > 0 && (bytesDb > maxRange || bytesQuery > maxRange || bytesScores > maxRange))
            {
                return false;
            }

            VramCacheEntry? cacheEntry = null;
            GpuBuffer<byte>? ephemeralDb = null;
            GpuBuffer<byte>? qBuf = null;
            GpuBuffer<byte>? sBuf = null;
            PinnedHostBuffer<byte>? unusedStaging = null;

            try
            {
                lock (s_vkDispatchLock)
                {
                    qBuf = vk.BufferPool.Rent(checked((int)bytesQuery));
                    sBuf = vk.BufferPool.Rent(checked((int)bytesScores));

                    qBuf.CopyFromHost(MemoryMarshal.AsBytes(query.Slice(0, dimensions)), dstElementOffset: 0);

                    fixed (float* pDb = chunkVectors)
                    {
                        if (!AcquireOrUploadDbBuffer(
                            GpuBackendKind.Vulkan,
                            vk.BufferPool,
                            ref ephemeralDb,
                            ref unusedStaging,
                            amdEngine: null,
                            IntPtr.Zero,
                            pDb,
                            (nuint)bytesDb,
                            storageId,
                            chunkIndex,
                            storageVersion,
                            GpuDataKind.Fp32,
                            out GpuBuffer<byte>? dbBuffer,
                            out cacheEntry) || dbBuffer is null)
                        {
                            return false;
                        }

                        var vkQ = (VulkanDeviceBuffer)qBuf.UnderlyingResource!;
                        var vkDb = (VulkanDeviceBuffer)dbBuffer.UnderlyingResource!;
                        var vkS = (VulkanDeviceBuffer)sBuf.UnderlyingResource!;

                        var pc = new VulkanScanPushConstants
                        {
                            VectorCount = (uint)vectorCount,
                            Dims = (uint)dimensions
                        };

                        ReadOnlySpan<byte> pcBytes = new ReadOnlySpan<byte>(&pc, sizeof(VulkanScanPushConstants));
                        ReadOnlySpan<VulkanDeviceBuffer> bufs = [vkQ, vkDb, vkS];
                        uint groupCountX = (uint)Math.Min(vectorCount, 65535);
                        VulkanComputePipeline pipe = isL2Distance ? vk.PipeL2Fp32 : vk.PipeDotFp32;

                        vk.Engine.DispatchCompute(pipe, bufs, groupCountX: groupCountX, groupCountY: 1, groupCountZ: 1, pushConstants: pcBytes);
                        DeviceSync.SynchronizeVulkan(vk.Engine);

                        sBuf.CopyToHost(MemoryMarshal.AsBytes(scores.Slice(0, vectorCount)), srcElementOffset: 0);
                        return true;
                    }
                }
            }
            catch
            {
                return false;
            }
            finally
            {
                ReleaseDbBuffer(cacheEntry);
                if (qBuf is not null) vk.BufferPool.Return(qBuf);
                if (sBuf is not null) vk.BufferPool.Return(sBuf);
                ephemeralDb?.Dispose();
                unusedStaging?.Dispose();
            }
        }
        finally
        {
            s_lifecycleLock.ExitReadLock();
        }
    }

    private static bool ExecuteDualGpuScan(
        ReadOnlySpan<float> query,
        ReadOnlySpan<float> chunkVectors,
        Span<float> scores,
        int vectorCount,
        int dimensions,
        bool isL2Distance,
        long storageId,
        int chunkIndex,
        long storageVersion)
    {
        bool hasNv = EnsureNvidiaInitialized();
        bool hasAmd = IsAmdAvailable;

        if (!hasNv && !hasAmd) return false;
        if (hasNv && !hasAmd)
            return ExecuteNvidiaScan(query, chunkVectors, scores, vectorCount, dimensions, isL2Distance, storageId, chunkIndex, storageVersion);
        if (!hasNv && hasAmd)
            return ExecuteAmdScan(query, chunkVectors, scores, vectorCount, dimensions, isL2Distance, storageId, chunkIndex, storageVersion);
        if (vectorCount < 256)
            return ExecuteNvidiaScan(query, chunkVectors, scores, vectorCount, dimensions, isL2Distance, storageId, chunkIndex, storageVersion);

        int nvCount = Math.Clamp((int)(vectorCount * 0.70), 1, vectorCount - 1);
        int amdCount = vectorCount - nvCount;
        int nvFloats = checked((int)((long)nvCount * dimensions));
        int amdFloats = checked((int)((long)amdCount * dimensions));

        fixed (float* pQ = query)
        fixed (float* pDb = chunkVectors)
        fixed (float* pScores = scores)
        {
            float* qPtr = pQ;
            float* dbPtr = pDb;
            float* scoresPtr = pScores;

            bool nvOk = false;
            bool amdOk = false;

            Task tNv = Task.Run(() =>
            {
                nvOk = ExecuteNvidiaScan(
                    new ReadOnlySpan<float>(qPtr, dimensions),
                    new ReadOnlySpan<float>(dbPtr, nvFloats),
                    new Span<float>(scoresPtr, nvCount),
                    nvCount,
                    dimensions,
                    isL2Distance,
                    storageId,
                    chunkIndex,
                    storageVersion,
                    subShard: 1);
            });

            Task tAmd = Task.Run(() =>
            {
                amdOk = ExecuteAmdScan(
                    new ReadOnlySpan<float>(qPtr, dimensions),
                    new ReadOnlySpan<float>(dbPtr + nvFloats, amdFloats),
                    new Span<float>(scoresPtr + nvCount, amdCount),
                    amdCount,
                    dimensions,
                    isL2Distance,
                    storageId,
                    chunkIndex,
                    storageVersion,
                    subShard: 2);
            });

            Task.WaitAll(tNv, tAmd);
            if (nvOk && amdOk) return true;

            if (nvOk && !amdOk)
            {
                return ExecuteNvidiaScan(
                    query,
                    chunkVectors.Slice(nvFloats, amdFloats),
                    scores.Slice(nvCount, amdCount),
                    amdCount,
                    dimensions,
                    isL2Distance,
                    storageId: 0,
                    chunkIndex: 0,
                    storageVersion: 0);
            }
            if (!nvOk && amdOk)
            {
                return ExecuteAmdScan(
                    query,
                    chunkVectors.Slice(0, nvFloats),
                    scores.Slice(0, nvCount),
                    nvCount,
                    dimensions,
                    isL2Distance,
                    storageId: 0,
                    chunkIndex: 0,
                    storageVersion: 0);
            }
            return false;
        }
    }

    /// <summary>
    /// Executes a zero-I2F contiguous warp Split-K INT8 quantized similarity scan (<c>dp4a.s32.s32</c>) on NVIDIA GPU,
    /// Wave32/Wave64 INT8 scan on AMD HIP, Vulkan INT8 compute scan, or multi-threaded AVX-512BW / AVX2 / SWAR CPU fallback.
    /// </summary>
    public static bool ScanChunkInt8Gpu(
        ReadOnlySpan<sbyte> query,
        float queryScale,
        ReadOnlySpan<sbyte> chunkVectors,
        float dbScale,
        Span<float> scores,
        int vectorCount,
        int dimensions,
        GpuTarget target = GpuTarget.Auto)
        => ScanChunkInt8Gpu(query, queryScale, chunkVectors, dbScale, scores, vectorCount, dimensions, target, storageId: 0, chunkIndex: 0, storageVersion: 0);

    /// <summary>
    /// Executes a contiguous Split-K INT8 quantized similarity scan with explicit storage identity and mutation version for safe VRAM caching.
    /// </summary>
    public static bool ScanChunkInt8Gpu(
        ReadOnlySpan<sbyte> query,
        float queryScale,
        ReadOnlySpan<sbyte> chunkVectors,
        float dbScale,
        Span<float> scores,
        int vectorCount,
        int dimensions,
        GpuTarget target,
        long storageId,
        int chunkIndex,
        long storageVersion)
    {
        if (vectorCount <= 0 || dimensions <= 0) return false;
        if (query.Length < dimensions ||
            (long)chunkVectors.Length < (long)vectorCount * dimensions ||
            scores.Length < vectorCount)
        {
            return false;
        }

        bool canUsePacked4 = (dimensions & 3) == 0;
        switch (target)
        {
            case GpuTarget.Nvidia:
                return canUsePacked4 && ExecuteNvidiaInt8Scan(query, queryScale, chunkVectors, dbScale, scores, vectorCount, dimensions, storageId, chunkIndex, storageVersion);

            case GpuTarget.Amd:
                return canUsePacked4 && ExecuteAmdInt8Scan(query, queryScale, chunkVectors, dbScale, scores, vectorCount, dimensions, storageId, chunkIndex, storageVersion);

            case GpuTarget.Vulkan:
                return canUsePacked4 && ExecuteVulkanInt8Scan(amdOnly: false, query, queryScale, chunkVectors, dbScale, scores, vectorCount, dimensions, storageId, chunkIndex, storageVersion);

            case GpuTarget.Metal:
                return canUsePacked4 && OperatingSystem.IsMacOS() && ExecuteMetalInt8ScanMacOS(query, queryScale, chunkVectors, dbScale, scores, vectorCount, dimensions, storageId, chunkIndex, storageVersion);

            case GpuTarget.DualGpu:
                return canUsePacked4 && ExecuteDualGpuInt8Scan(query, queryScale, chunkVectors, dbScale, scores, vectorCount, dimensions, storageId, chunkIndex, storageVersion);

            case GpuTarget.Auto:
                if (canUsePacked4 && vectorCount >= 2_000)
                {
                    if (OperatingSystem.IsMacOS() && IsMetalAvailable &&
                        ExecuteMetalInt8ScanMacOS(query, queryScale, chunkVectors, dbScale, scores, vectorCount, dimensions, storageId, chunkIndex, storageVersion))
                    {
                        return true;
                    }
                    if (IsNvidiaAvailable &&
                        ExecuteNvidiaInt8Scan(query, queryScale, chunkVectors, dbScale, scores, vectorCount, dimensions, storageId, chunkIndex, storageVersion))
                    {
                        return true;
                    }
                    if (IsAmdAvailable &&
                        ExecuteAmdInt8Scan(query, queryScale, chunkVectors, dbScale, scores, vectorCount, dimensions, storageId, chunkIndex, storageVersion))
                    {
                        return true;
                    }
                    if (IsVulkanAvailable &&
                        ExecuteVulkanInt8Scan(amdOnly: false, query, queryScale, chunkVectors, dbScale, scores, vectorCount, dimensions, storageId, chunkIndex, storageVersion))
                    {
                        return true;
                    }
                }
                break;

            case GpuTarget.Cpu:
                break;
        }

        ExecuteCpuInt8Scan(query, queryScale, chunkVectors, dbScale, scores, vectorCount, dimensions);
        return target == GpuTarget.Cpu;
    }

    private static bool ExecuteNvidiaInt8Scan(
        ReadOnlySpan<sbyte> query,
        float queryScale,
        ReadOnlySpan<sbyte> chunkVectors,
        float dbScale,
        Span<float> scores,
        int vectorCount,
        int dimensions,
        long storageId,
        int chunkIndex,
        long storageVersion,
        byte subShard = 0)
    {
        if (!TryEnterNvidiaExecutionReadLock()) return false;
        try
        {
            if (s_fnDotScanInt8Dp4a == IntPtr.Zero || s_nvEngine is null || s_cudaBufferPool is null) return false;
            if (CuDriver.CtxSetCurrent(s_nvEngine.ContextHandle) != 0) return false;

            nuint bytesQuery = (nuint)dimensions;
            nuint bytesDb = (nuint)((long)vectorCount * dimensions);
            nuint bytesScores = (nuint)((long)vectorCount * sizeof(float));

            CudaExecutionSlot? slot = AcquireCudaSlot();
            if (slot is null) return false;

            VramCacheEntry? cacheEntry = null;
            try
            {
                if (!EnsureCudaSlotBuffers(slot, bytesQuery, bytesScores))
                    return false;

                fixed (sbyte* pDb = chunkVectors)
                {
                    MemoryMarshal.AsBytes(query.Slice(0, dimensions)).CopyTo(slot.HQueryPinned!.Span.Slice(0, (int)bytesQuery));
                    slot.HasPendingWork = true;
                    slot.DQuery!.CopyFromHost(slot.HQueryPinned.ReadOnlySpan.Slice(0, (int)bytesQuery), dstElementOffset: 0, stream: slot.Stream);

                    if (!AcquireOrUploadDbBuffer(
                        GpuBackendKind.Cuda,
                        s_cudaBufferPool,
                        ref slot.DEphemeralDb,
                        ref slot.HStagingPinned,
                        amdEngine: null,
                        slot.Stream,
                        pDb,
                        bytesDb,
                        storageId,
                        chunkIndex,
                        storageVersion,
                        GpuDataKind.Int8,
                        out GpuBuffer<byte>? dbBuffer,
                        out cacheEntry,
                        subShard) || dbBuffer is null)
                    {
                        return false;
                    }

                    IntPtr dQuery = slot.DQuery.DevicePointer;
                    IntPtr dDatabase = dbBuffer.DevicePointer;
                    IntPtr dScores = slot.DScores!.DevicePointer;
                    int vecCount = vectorCount;
                    int dimsDiv4 = dimensions >> 2;
                    float combinedScale = queryScale * dbScale;

                    void** kernelParams = stackalloc void*[6];
                    kernelParams[0] = &dQuery;
                    kernelParams[1] = &dDatabase;
                    kernelParams[2] = &dScores;
                    kernelParams[3] = &vecCount;
                    kernelParams[4] = &dimsDiv4;
                    kernelParams[5] = &combinedScale;

                    uint blockSize = 256; // 8 warps per CTA
                    uint gridSize = (uint)((vectorCount + 7) / 8);

                    int launchRes = CuDriver.LaunchKernel(
                        s_fnDotScanInt8Dp4a,
                        gridSize, 1, 1,
                        blockSize, 1, 1,
                        0, slot.Stream,
                        (IntPtr)kernelParams,
                        IntPtr.Zero);

                    if (launchRes != 0) return false;

                    slot.DScores.CopyToHost(slot.HScoresPinned!.Span.Slice(0, (int)bytesScores), srcElementOffset: 0, stream: slot.Stream);
                    DeviceSync.SynchronizeCuda(slot.Stream);
                    slot.HasPendingWork = false;

                    MemoryMarshal.Cast<byte, float>(slot.HScoresPinned.ReadOnlySpan.Slice(0, (int)bytesScores)).CopyTo(scores);
                    return true;
                }
            }
            catch
            {
                return false;
            }
            finally
            {
                ReleaseDbBuffer(cacheEntry);
                ReleaseCudaSlot(slot);
            }
        }
        finally
        {
            s_lifecycleLock.ExitReadLock();
        }
    }

    private static bool ExecuteAmdInt8Scan(
        ReadOnlySpan<sbyte> query,
        float queryScale,
        ReadOnlySpan<sbyte> chunkVectors,
        float dbScale,
        Span<float> scores,
        int vectorCount,
        int dimensions,
        long storageId,
        int chunkIndex,
        long storageVersion,
        byte subShard = 0)
    {
        if (EnsureHipInitialized() &&
            ExecuteHipInt8Scan(query, queryScale, chunkVectors, dbScale, scores, vectorCount, dimensions, storageId, chunkIndex, storageVersion, subShard))
        {
            return true;
        }

        return ExecuteVulkanInt8Scan(amdOnly: true, query, queryScale, chunkVectors, dbScale, scores, vectorCount, dimensions, storageId, chunkIndex, storageVersion);
    }

    private static bool ExecuteHipInt8Scan(
        ReadOnlySpan<sbyte> query,
        float queryScale,
        ReadOnlySpan<sbyte> chunkVectors,
        float dbScale,
        Span<float> scores,
        int vectorCount,
        int dimensions,
        long storageId,
        int chunkIndex,
        long storageVersion,
        byte subShard = 0)
    {
        if (!TryEnterHipExecutionReadLock()) return false;
        try
        {
            if (s_hipFnDotScanInt8 == IntPtr.Zero || s_amdEngine is null || s_hipBufferPool is null) return false;

            nuint bytesQuery = (nuint)dimensions;
            nuint bytesDb = (nuint)((long)vectorCount * dimensions);
            nuint bytesScores = (nuint)((long)vectorCount * sizeof(float));

            HipExecutionSlot? slot = AcquireHipSlot();
            if (slot is null) return false;

            VramCacheEntry? cacheEntry = null;
            try
            {
                if (!EnsureHipSlotBuffers(s_amdEngine, slot, bytesQuery, bytesScores))
                    return false;

                fixed (sbyte* pDb = chunkVectors)
                {
                    MemoryMarshal.AsBytes(query.Slice(0, dimensions)).CopyTo(slot.HQueryPinned!.Span.Slice(0, (int)bytesQuery));
                    slot.HasPendingWork = true;
                    slot.DQuery!.CopyFromHost(slot.HQueryPinned.ReadOnlySpan.Slice(0, (int)bytesQuery), dstElementOffset: 0, stream: slot.Stream);

                    if (!AcquireOrUploadDbBuffer(
                        GpuBackendKind.Hip,
                        s_hipBufferPool,
                        ref slot.DEphemeralDb,
                        ref slot.HStagingPinned,
                        s_amdEngine,
                        slot.Stream,
                        pDb,
                        bytesDb,
                        storageId,
                        chunkIndex,
                        storageVersion,
                        GpuDataKind.Int8,
                        out GpuBuffer<byte>? dbBuffer,
                        out cacheEntry,
                        subShard) || dbBuffer is null)
                    {
                        return false;
                    }

                    IntPtr dQuery = slot.DQuery.DevicePointer;
                    IntPtr dDatabase = dbBuffer.DevicePointer;
                    IntPtr dScores = slot.DScores!.DevicePointer;
                    uint vecCount = (uint)vectorCount;
                    uint dimsDiv4 = (uint)(dimensions >> 2);
                    float combinedScale = queryScale * dbScale;

                    IntPtr* kernelParams = stackalloc IntPtr[6];
                    kernelParams[0] = (IntPtr)(&dQuery);
                    kernelParams[1] = (IntPtr)(&dDatabase);
                    kernelParams[2] = (IntPtr)(&dScores);
                    kernelParams[3] = (IntPtr)(&vecCount);
                    kernelParams[4] = (IntPtr)(&dimsDiv4);
                    kernelParams[5] = (IntPtr)(&combinedScale);

                    int warpSize = s_amdEngine.DeviceInfo.WarpSize > 0 ? s_amdEngine.DeviceInfo.WarpSize : 32;
                    const uint blockSize = 256;
                    int wavesPerBlock = Math.Max(1, (int)(blockSize / warpSize));
                    uint gridSize = (uint)((vectorCount + wavesPerBlock - 1) / wavesPerBlock);

                    s_amdEngine.LaunchKernel(
                        s_hipFnDotScanInt8,
                        gridSize, 1, 1,
                        blockSize, 1, 1,
                        sharedMemBytes: 0,
                        stream: slot.Stream,
                        new ReadOnlySpan<IntPtr>(kernelParams, 6));

                    slot.DScores.CopyToHost(slot.HScoresPinned!.Span.Slice(0, (int)bytesScores), srcElementOffset: 0, stream: slot.Stream);
                    DeviceSync.SynchronizeHip(slot.Stream, s_amdEngine.DeviceOrdinal);
                    slot.HasPendingWork = false;

                    MemoryMarshal.Cast<byte, float>(slot.HScoresPinned.ReadOnlySpan.Slice(0, (int)bytesScores)).CopyTo(scores);
                    return true;
                }
            }
            catch
            {
                return false;
            }
            finally
            {
                ReleaseDbBuffer(cacheEntry);
                ReleaseHipSlot(slot);
            }
        }
        finally
        {
            s_lifecycleLock.ExitReadLock();
        }
    }

    private static bool ExecuteVulkanInt8Scan(
        bool amdOnly,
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
        if (!TryEnterVulkanExecutionReadLock(amdOnly, out VulkanBackendState? vk) || vk is null) return false;
        try
        {
            ulong bytesQuery = (ulong)dimensions;
            ulong bytesDb = (ulong)vectorCount * (ulong)dimensions;
            ulong bytesScores = (ulong)vectorCount * sizeof(float);

            uint maxRange = vk.Engine.MaxStorageBufferRange;
            if (maxRange > 0 && (bytesDb > maxRange || bytesQuery > maxRange || bytesScores > maxRange))
            {
                return false;
            }

            VramCacheEntry? cacheEntry = null;
            GpuBuffer<byte>? ephemeralDb = null;
            GpuBuffer<byte>? qBuf = null;
            GpuBuffer<byte>? sBuf = null;
            PinnedHostBuffer<byte>? unusedStaging = null;

            try
            {
                lock (s_vkDispatchLock)
                {
                    qBuf = vk.BufferPool.Rent(checked((int)bytesQuery));
                    sBuf = vk.BufferPool.Rent(checked((int)bytesScores));

                    qBuf.CopyFromHost(MemoryMarshal.AsBytes(query.Slice(0, dimensions)), dstElementOffset: 0);

                    fixed (sbyte* pDb = chunkVectors)
                    {
                        if (!AcquireOrUploadDbBuffer(
                            GpuBackendKind.Vulkan,
                            vk.BufferPool,
                            ref ephemeralDb,
                            ref unusedStaging,
                            amdEngine: null,
                            IntPtr.Zero,
                            pDb,
                            (nuint)bytesDb,
                            storageId,
                            chunkIndex,
                            storageVersion,
                            GpuDataKind.Int8,
                            out GpuBuffer<byte>? dbBuffer,
                            out cacheEntry) || dbBuffer is null)
                        {
                            return false;
                        }

                        var vkQ = (VulkanDeviceBuffer)qBuf.UnderlyingResource!;
                        var vkDb = (VulkanDeviceBuffer)dbBuffer.UnderlyingResource!;
                        var vkS = (VulkanDeviceBuffer)sBuf.UnderlyingResource!;

                        var pc = new VulkanInt8PushConstants
                        {
                            VectorCount = (uint)vectorCount,
                            DimsDiv4 = (uint)(dimensions >> 2),
                            CombinedScale = queryScale * dbScale
                        };

                        ReadOnlySpan<byte> pcBytes = new ReadOnlySpan<byte>(&pc, sizeof(VulkanInt8PushConstants));
                        ReadOnlySpan<VulkanDeviceBuffer> bufs = [vkQ, vkDb, vkS];
                        uint groupCountX = (uint)Math.Min(vectorCount, 65535);

                        vk.Engine.DispatchCompute(vk.PipeDotInt8, bufs, groupCountX: groupCountX, groupCountY: 1, groupCountZ: 1, pushConstants: pcBytes);
                        DeviceSync.SynchronizeVulkan(vk.Engine);

                        sBuf.CopyToHost(MemoryMarshal.AsBytes(scores.Slice(0, vectorCount)), srcElementOffset: 0);
                        return true;
                    }
                }
            }
            catch
            {
                return false;
            }
            finally
            {
                ReleaseDbBuffer(cacheEntry);
                if (qBuf is not null) vk.BufferPool.Return(qBuf);
                if (sBuf is not null) vk.BufferPool.Return(sBuf);
                ephemeralDb?.Dispose();
                unusedStaging?.Dispose();
            }
        }
        finally
        {
            s_lifecycleLock.ExitReadLock();
        }
    }

    private static bool ExecuteDualGpuInt8Scan(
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
        bool hasNv = IsNvidiaAvailable;
        bool hasAmd = IsAmdAvailable;

        if (!hasNv && !hasAmd) return false;
        if (hasNv && !hasAmd)
            return ExecuteNvidiaInt8Scan(query, queryScale, chunkVectors, dbScale, scores, vectorCount, dimensions, storageId, chunkIndex, storageVersion);
        if (!hasNv && hasAmd)
            return ExecuteAmdInt8Scan(query, queryScale, chunkVectors, dbScale, scores, vectorCount, dimensions, storageId, chunkIndex, storageVersion);
        if (vectorCount < 256)
            return ExecuteNvidiaInt8Scan(query, queryScale, chunkVectors, dbScale, scores, vectorCount, dimensions, storageId, chunkIndex, storageVersion);

        int nvCount = Math.Clamp((int)(vectorCount * 0.70), 1, vectorCount - 1);
        int amdCount = vectorCount - nvCount;
        int nvBytes = checked((int)((long)nvCount * dimensions));
        int amdBytes = checked((int)((long)amdCount * dimensions));

        fixed (sbyte* pQ = query)
        fixed (sbyte* pDb = chunkVectors)
        fixed (float* pScores = scores)
        {
            sbyte* qPtr = pQ;
            sbyte* dbPtr = pDb;
            float* scoresPtr = pScores;

            bool nvOk = false;
            bool amdOk = false;

            Task tNv = Task.Run(() =>
            {
                nvOk = ExecuteNvidiaInt8Scan(
                    new ReadOnlySpan<sbyte>(qPtr, dimensions),
                    queryScale,
                    new ReadOnlySpan<sbyte>(dbPtr, nvBytes),
                    dbScale,
                    new Span<float>(scoresPtr, nvCount),
                    nvCount,
                    dimensions,
                    storageId,
                    chunkIndex,
                    storageVersion,
                    subShard: 1);
            });

            Task tAmd = Task.Run(() =>
            {
                amdOk = ExecuteAmdInt8Scan(
                    new ReadOnlySpan<sbyte>(qPtr, dimensions),
                    queryScale,
                    new ReadOnlySpan<sbyte>(dbPtr + nvBytes, amdBytes),
                    dbScale,
                    new Span<float>(scoresPtr + nvCount, amdCount),
                    amdCount,
                    dimensions,
                    storageId,
                    chunkIndex,
                    storageVersion,
                    subShard: 2);
            });

            Task.WaitAll(tNv, tAmd);
            if (nvOk && amdOk) return true;
            if (nvOk && !amdOk)
                return ExecuteNvidiaInt8Scan(query, queryScale, chunkVectors.Slice(nvBytes, amdBytes), dbScale, scores.Slice(nvCount, amdCount), amdCount, dimensions, 0, 0, 0);
            if (!nvOk && amdOk)
                return ExecuteAmdInt8Scan(query, queryScale, chunkVectors.Slice(0, nvBytes), dbScale, scores.Slice(0, nvCount), nvCount, dimensions, 0, 0, 0);
            return false;
        }
    }

    private static void ExecuteCpuInt8Scan(
        ReadOnlySpan<sbyte> query,
        float queryScale,
        ReadOnlySpan<sbyte> chunkVectors,
        float dbScale,
        Span<float> scores,
        int vectorCount,
        int dimensions)
    {
        fixed (sbyte* pQ = query)
        fixed (sbyte* pDb = chunkVectors)
        fixed (float* pScores = scores)
        {
            sbyte* qPtr = pQ;
            sbyte* dbPtr = pDb;
            float* sPtr = pScores;
            float combined = queryScale * dbScale;

            int parallelism = VectorConcurrency.GetEffectiveParallelism();
            int numChunks = Math.Min(parallelism, Math.Max(1, (vectorCount + 255) / 256));
            int chunkSize = (vectorCount + numChunks - 1) / numChunks;

            if (numChunks <= 1)
            {
                var qSpan = new ReadOnlySpan<sbyte>(qPtr, dimensions);
                for (int i = 0; i < vectorCount; i++)
                {
                    var vSpan = new ReadOnlySpan<sbyte>(dbPtr + (long)i * dimensions, dimensions);
                    sPtr[i] = DistanceKernels.DotInt8(qSpan, vSpan) * combined;
                }
                return;
            }

            Parallel.For(0, numChunks, new ParallelOptions { MaxDegreeOfParallelism = parallelism }, c =>
            {
                int start = c * chunkSize;
                int end = Math.Min(start + chunkSize, vectorCount);
                var qSpan = new ReadOnlySpan<sbyte>(qPtr, dimensions);
                for (int i = start; i < end; i++)
                {
                    var vSpan = new ReadOnlySpan<sbyte>(dbPtr + (long)i * dimensions, dimensions);
                    sPtr[i] = DistanceKernels.DotInt8(qSpan, vSpan) * combined;
                }
            });
        }
    }

    #endregion

    #region Batch Search Acceleration (Kernel-based)

    private static bool ExecuteNvidiaBatchScan(
        ReadOnlySpan<float> queries,
        ReadOnlySpan<float> chunkVectors,
        Span<float> scoreMatrix,
        int vectorCount,
        int dimensions,
        int batchSize,
        long storageId,
        long storageVersion)
    {
        if (!TryEnterNvidiaExecutionReadLock()) return false;
        try
        {
            if (s_fnBatchDotScan == IntPtr.Zero || s_nvEngine is null || s_cudaBufferPool is null) return false;
            if (CuDriver.CtxSetCurrent(s_nvEngine.ContextHandle) != 0) return false;

            nuint bytesQuery = (nuint)((long)batchSize * dimensions * sizeof(float));
            nuint bytesDb = (nuint)((long)vectorCount * dimensions * sizeof(float));
            nuint bytesScores = (nuint)((long)vectorCount * batchSize * sizeof(float));

            CudaExecutionSlot? slot = AcquireCudaSlot();
            if (slot is null) return false;

            VramCacheEntry? cacheEntry = null;
            try
            {
                if (!EnsureCudaSlotBuffers(slot, bytesQuery, bytesScores))
                    return false;

                fixed (float* pDb = chunkVectors)
                {
                    queries.Slice(0, checked(batchSize * dimensions)).CopyTo(MemoryMarshal.Cast<byte, float>(slot.HQueryPinned!.Span).Slice(0, checked(batchSize * dimensions)));
                    slot.HasPendingWork = true;
                    slot.DQuery!.CopyFromHost(slot.HQueryPinned.ReadOnlySpan.Slice(0, (int)bytesQuery), dstElementOffset: 0, stream: slot.Stream);

                    if (!AcquireOrUploadDbBuffer(
                        GpuBackendKind.Cuda,
                        s_cudaBufferPool,
                        ref slot.DEphemeralDb,
                        ref slot.HStagingPinned,
                        amdEngine: null,
                        slot.Stream,
                        pDb,
                        bytesDb,
                        storageId,
                        chunkIndex: 0,
                        storageVersion,
                        GpuDataKind.Fp32,
                        out GpuBuffer<byte>? dbBuffer,
                        out cacheEntry,
                        subShard: 0) || dbBuffer is null)
                    {
                        return false;
                    }

                    IntPtr dQuery = slot.DQuery.DevicePointer;
                    IntPtr dDatabase = dbBuffer.DevicePointer;
                    IntPtr dScores = slot.DScores!.DevicePointer;
                    int vecCount = vectorCount;
                    int dims = dimensions;
                    int bSize = batchSize;

                    void** kernelParams = stackalloc void*[6];
                    kernelParams[0] = &dQuery;
                    kernelParams[1] = &dDatabase;
                    kernelParams[2] = &dScores;
                    kernelParams[3] = &vecCount;
                    kernelParams[4] = &dims;
                    kernelParams[5] = &bSize;

                    uint blockSizeX = 256;
                    uint gridDimX = (uint)((vectorCount + 255) / 256);
                    uint gridDimY = (uint)batchSize;

                    int launchRes = CuDriver.LaunchKernel(
                        s_fnBatchDotScan,
                        gridDimX, gridDimY, 1,
                        blockSizeX, 1, 1,
                        0, slot.Stream,
                        (IntPtr)kernelParams,
                        IntPtr.Zero);

                    if (launchRes != 0) return false;

                    slot.DScores.CopyToHost(slot.HScoresPinned!.Span.Slice(0, (int)bytesScores), srcElementOffset: 0, stream: slot.Stream);
                    DeviceSync.SynchronizeCuda(slot.Stream);
                    slot.HasPendingWork = false;

                    MemoryMarshal.Cast<byte, float>(slot.HScoresPinned.ReadOnlySpan.Slice(0, (int)bytesScores)).CopyTo(scoreMatrix);
                    return true;
                }
            }
            catch
            {
                return false;
            }
            finally
            {
                ReleaseDbBuffer(cacheEntry);
                ReleaseCudaSlot(slot);
            }
        }
        finally
        {
            s_lifecycleLock.ExitReadLock();
        }
    }

    private static bool ExecuteAmdBatchScan(
        ReadOnlySpan<float> queries,
        ReadOnlySpan<float> chunkVectors,
        Span<float> scoreMatrix,
        int vectorCount,
        int dimensions,
        int batchSize,
        long storageId,
        long storageVersion)
    {
        if (EnsureHipInitialized() &&
            ExecuteHipBatchScan(queries, chunkVectors, scoreMatrix, vectorCount, dimensions, batchSize, storageId, storageVersion))
        {
            return true;
        }

        return ExecuteVulkanBatchScan(amdOnly: true, queries, chunkVectors, scoreMatrix, vectorCount, dimensions, batchSize, storageId, storageVersion);
    }

    private static bool ExecuteHipBatchScan(
        ReadOnlySpan<float> queries,
        ReadOnlySpan<float> chunkVectors,
        Span<float> scoreMatrix,
        int vectorCount,
        int dimensions,
        int batchSize,
        long storageId,
        long storageVersion)
    {
        if (!TryEnterHipExecutionReadLock()) return false;
        try
        {
            if (s_hipFnBatchDotScan == IntPtr.Zero || s_amdEngine is null || s_hipBufferPool is null) return false;

            nuint bytesQuery = (nuint)((long)batchSize * dimensions * sizeof(float));
            nuint bytesDb = (nuint)((long)vectorCount * dimensions * sizeof(float));
            nuint bytesScores = (nuint)((long)vectorCount * batchSize * sizeof(float));

            HipExecutionSlot? slot = AcquireHipSlot();
            if (slot is null) return false;

            VramCacheEntry? cacheEntry = null;
            try
            {
                if (!EnsureHipSlotBuffers(s_amdEngine, slot, bytesQuery, bytesScores))
                    return false;

                fixed (float* pDb = chunkVectors)
                {
                    queries.Slice(0, checked(batchSize * dimensions)).CopyTo(MemoryMarshal.Cast<byte, float>(slot.HQueryPinned!.Span).Slice(0, checked(batchSize * dimensions)));
                    slot.HasPendingWork = true;
                    slot.DQuery!.CopyFromHost(slot.HQueryPinned.ReadOnlySpan.Slice(0, (int)bytesQuery), dstElementOffset: 0, stream: slot.Stream);

                    if (!AcquireOrUploadDbBuffer(
                        GpuBackendKind.Hip,
                        s_hipBufferPool,
                        ref slot.DEphemeralDb,
                        ref slot.HStagingPinned,
                        s_amdEngine,
                        slot.Stream,
                        pDb,
                        bytesDb,
                        storageId,
                        chunkIndex: 0,
                        storageVersion,
                        GpuDataKind.Fp32,
                        out GpuBuffer<byte>? dbBuffer,
                        out cacheEntry,
                        subShard: 0) || dbBuffer is null)
                    {
                        return false;
                    }

                    IntPtr dQuery = slot.DQuery.DevicePointer;
                    IntPtr dDatabase = dbBuffer.DevicePointer;
                    IntPtr dScores = slot.DScores!.DevicePointer;
                    uint vecCount = (uint)vectorCount;
                    uint dims = (uint)dimensions;
                    uint bSize = (uint)batchSize;

                    IntPtr* kernelParams = stackalloc IntPtr[6];
                    kernelParams[0] = (IntPtr)(&dQuery);
                    kernelParams[1] = (IntPtr)(&dDatabase);
                    kernelParams[2] = (IntPtr)(&dScores);
                    kernelParams[3] = (IntPtr)(&vecCount);
                    kernelParams[4] = (IntPtr)(&dims);
                    kernelParams[5] = (IntPtr)(&bSize);

                    uint blockSizeX = 256;
                    uint gridDimX = (uint)((vectorCount + 255) / 256);
                    uint gridDimY = (uint)batchSize;

                    s_amdEngine.LaunchKernel(
                        s_hipFnBatchDotScan,
                        gridDimX, gridDimY, 1,
                        blockSizeX, 1, 1,
                        sharedMemBytes: 0,
                        stream: slot.Stream,
                        new ReadOnlySpan<IntPtr>(kernelParams, 6));

                    slot.DScores.CopyToHost(slot.HScoresPinned!.Span.Slice(0, (int)bytesScores), srcElementOffset: 0, stream: slot.Stream);
                    DeviceSync.SynchronizeHip(slot.Stream, s_amdEngine.DeviceOrdinal);
                    slot.HasPendingWork = false;

                    MemoryMarshal.Cast<byte, float>(slot.HScoresPinned.ReadOnlySpan.Slice(0, (int)bytesScores)).CopyTo(scoreMatrix);
                    return true;
                }
            }
            catch
            {
                return false;
            }
            finally
            {
                ReleaseDbBuffer(cacheEntry);
                ReleaseHipSlot(slot);
            }
        }
        finally
        {
            s_lifecycleLock.ExitReadLock();
        }
    }

    private static bool ExecuteVulkanBatchScan(
        bool amdOnly,
        ReadOnlySpan<float> queries,
        ReadOnlySpan<float> chunkVectors,
        Span<float> scoreMatrix,
        int vectorCount,
        int dimensions,
        int batchSize,
        long storageId,
        long storageVersion)
    {
        if (!TryEnterVulkanExecutionReadLock(amdOnly, out VulkanBackendState? vk) || vk is null) return false;
        try
        {
            ulong bytesQuery = (ulong)batchSize * (ulong)dimensions * sizeof(float);
            ulong bytesDb = (ulong)vectorCount * (ulong)dimensions * sizeof(float);
            ulong bytesScores = (ulong)vectorCount * (ulong)batchSize * sizeof(float);

            uint maxRange = vk.Engine.MaxStorageBufferRange;
            if (maxRange > 0 && (bytesDb > maxRange || bytesQuery > maxRange || bytesScores > maxRange))
            {
                return false;
            }

            VramCacheEntry? cacheEntry = null;
            GpuBuffer<byte>? ephemeralDb = null;
            GpuBuffer<byte>? qBuf = null;
            GpuBuffer<byte>? sBuf = null;
            PinnedHostBuffer<byte>? unusedStaging = null;

            try
            {
                lock (s_vkDispatchLock)
                {
                    qBuf = vk.BufferPool.Rent(checked((int)bytesQuery));
                    sBuf = vk.BufferPool.Rent(checked((int)bytesScores));

                    qBuf.CopyFromHost(MemoryMarshal.AsBytes(queries.Slice(0, checked(batchSize * dimensions))), dstElementOffset: 0);

                    fixed (float* pDb = chunkVectors)
                    {
                        if (!AcquireOrUploadDbBuffer(
                            GpuBackendKind.Vulkan,
                            vk.BufferPool,
                            ref ephemeralDb,
                            ref unusedStaging,
                            amdEngine: null,
                            IntPtr.Zero,
                            pDb,
                            (nuint)bytesDb,
                            storageId,
                            chunkIndex: 0,
                            storageVersion,
                            GpuDataKind.Fp32,
                            out GpuBuffer<byte>? dbBuffer,
                            out cacheEntry) || dbBuffer is null)
                        {
                            return false;
                        }

                        var vkQ = (VulkanDeviceBuffer)qBuf.UnderlyingResource!;
                        var vkDb = (VulkanDeviceBuffer)dbBuffer.UnderlyingResource!;
                        var vkS = (VulkanDeviceBuffer)sBuf.UnderlyingResource!;

                        var pc = new VulkanBatchPushConstants
                        {
                            VectorCount = (uint)vectorCount,
                            Dims = (uint)dimensions,
                            BatchSize = (uint)batchSize
                        };

                        ReadOnlySpan<byte> pcBytes = new ReadOnlySpan<byte>(&pc, sizeof(VulkanBatchPushConstants));
                        ReadOnlySpan<VulkanDeviceBuffer> bufs = [vkQ, vkDb, vkS];
                        uint gridDimX = (uint)((vectorCount + 63) / 64);
                        uint gridDimY = (uint)batchSize;

                        vk.Engine.DispatchCompute(vk.PipeBatchDotFp32, bufs, groupCountX: gridDimX, groupCountY: gridDimY, groupCountZ: 1, pushConstants: pcBytes);
                        DeviceSync.SynchronizeVulkan(vk.Engine);

                        sBuf.CopyToHost(MemoryMarshal.AsBytes(scoreMatrix.Slice(0, checked(vectorCount * batchSize))), srcElementOffset: 0);
                        return true;
                    }
                }
            }
            catch
            {
                return false;
            }
            finally
            {
                ReleaseDbBuffer(cacheEntry);
                if (qBuf is not null) vk.BufferPool.Return(qBuf);
                if (sBuf is not null) vk.BufferPool.Return(sBuf);
                ephemeralDb?.Dispose();
                unusedStaging?.Dispose();
            }
        }
        finally
        {
            s_lifecycleLock.ExitReadLock();
        }
    }

    private static bool ExecuteDualGpuBatchScan(
        ReadOnlySpan<float> queries,
        ReadOnlySpan<float> chunkVectors,
        Span<float> scoreMatrix,
        int vectorCount,
        int dimensions,
        int batchSize,
        long storageId,
        long storageVersion)
    {
        bool hasNv = IsNvidiaAvailable;
        bool hasAmd = IsAmdAvailable;

        if (!hasNv && !hasAmd) return false;
        if (hasNv && !hasAmd)
            return ExecuteNvidiaBatchScan(queries, chunkVectors, scoreMatrix, vectorCount, dimensions, batchSize, storageId, storageVersion);
        if (!hasNv && hasAmd)
            return ExecuteAmdBatchScan(queries, chunkVectors, scoreMatrix, vectorCount, dimensions, batchSize, storageId, storageVersion);
        if (vectorCount < 256)
            return ExecuteNvidiaBatchScan(queries, chunkVectors, scoreMatrix, vectorCount, dimensions, batchSize, storageId, storageVersion);

        int nvCount = Math.Clamp((int)(vectorCount * 0.70), 1, vectorCount - 1);
        int amdCount = vectorCount - nvCount;

        fixed (float* pQ = queries)
        fixed (float* pDb = chunkVectors)
        fixed (float* pScores = scoreMatrix)
        {
            float* qPtr = pQ;
            float* dbPtr = pDb;
            float* scoresPtr = pScores;

            bool nvOk = false;
            bool amdOk = false;

            Task tNv = Task.Run(() =>
            {
                nvOk = ExecuteNvidiaBatchScan(
                    new ReadOnlySpan<float>(qPtr, batchSize * dimensions),
                    new ReadOnlySpan<float>(dbPtr, nvCount * dimensions),
                    new Span<float>(scoresPtr, nvCount * batchSize),
                    nvCount,
                    dimensions,
                    batchSize,
                    storageId: 0,
                    storageVersion: 0);
            });

            Task tAmd = Task.Run(() =>
            {
                amdOk = ExecuteAmdBatchScan(
                    new ReadOnlySpan<float>(qPtr, batchSize * dimensions),
                    new ReadOnlySpan<float>(dbPtr + (long)nvCount * dimensions, amdCount * dimensions),
                    new Span<float>(scoresPtr + (long)nvCount * batchSize, amdCount * batchSize),
                    amdCount,
                    dimensions,
                    batchSize,
                    storageId: 0,
                    storageVersion: 0);
            });

            Task.WaitAll(tNv, tAmd);
            if (nvOk && amdOk) return true;
            if (nvOk && !amdOk)
                return ExecuteNvidiaBatchScan(queries, chunkVectors.Slice(nvCount * dimensions, amdCount * dimensions), scoreMatrix.Slice(nvCount * batchSize, amdCount * batchSize), amdCount, dimensions, batchSize, 0, 0);
            if (!nvOk && amdOk)
                return ExecuteAmdBatchScan(queries, chunkVectors.Slice(0, nvCount * dimensions), scoreMatrix.Slice(0, nvCount * batchSize), nvCount, dimensions, batchSize, 0, 0);
            return false;
        }
    }

    /// <summary>
    /// Executes high-throughput batch vector search: computes S = Database * Queries^T.
    /// Output scoreMatrix is shape [vectorCount, batchSize].
    /// Returns true if executed on GPU; when target is Cpu or Auto without GPU, computes via multi-threaded SIMD CPU kernels if target == Cpu, or returns false when an explicit GPU target is unavailable.
    /// </summary>
    public static bool BatchScanGpu(
        ReadOnlySpan<float> chunkVectors,
        ReadOnlySpan<float> queries,
        Span<float> scoreMatrix,
        int vectorCount,
        int dimensions,
        int batchSize,
        GpuTarget target = GpuTarget.Auto)
        => BatchScanGpu(chunkVectors, queries, scoreMatrix, vectorCount, dimensions, batchSize, target, storageId: 0, storageVersion: 0);

    /// <summary>
    /// Executes high-throughput batch vector search with explicit storage identity and mutation version for safe VRAM caching.
    /// </summary>
    public static bool BatchScanGpu(
        ReadOnlySpan<float> chunkVectors,
        ReadOnlySpan<float> queries,
        Span<float> scoreMatrix,
        int vectorCount,
        int dimensions,
        int batchSize,
        GpuTarget target,
        long storageId,
        long storageVersion)
    {
        if (vectorCount <= 0 || dimensions <= 0 || batchSize <= 0) return false;
        if ((long)chunkVectors.Length < (long)vectorCount * dimensions ||
            (long)queries.Length < (long)batchSize * dimensions ||
            (long)scoreMatrix.Length < (long)vectorCount * batchSize)
        {
            return false;
        }

        switch (target)
        {
            case GpuTarget.Nvidia:
                return ExecuteNvidiaBatchScan(queries, chunkVectors, scoreMatrix, vectorCount, dimensions, batchSize, storageId, storageVersion);

            case GpuTarget.Amd:
                return ExecuteAmdBatchScan(queries, chunkVectors, scoreMatrix, vectorCount, dimensions, batchSize, storageId, storageVersion);

            case GpuTarget.Vulkan:
                return ExecuteVulkanBatchScan(amdOnly: false, queries, chunkVectors, scoreMatrix, vectorCount, dimensions, batchSize, storageId, storageVersion);

            case GpuTarget.Metal:
                return OperatingSystem.IsMacOS() && ExecuteMetalBatchScanMacOS(queries, chunkVectors, scoreMatrix, vectorCount, dimensions, batchSize, storageId, storageVersion);

            case GpuTarget.DualGpu:
                return ExecuteDualGpuBatchScan(queries, chunkVectors, scoreMatrix, vectorCount, dimensions, batchSize, storageId, storageVersion);

            case GpuTarget.Auto:
                if (OperatingSystem.IsMacOS() && IsMetalAvailable &&
                    ExecuteMetalBatchScanMacOS(queries, chunkVectors, scoreMatrix, vectorCount, dimensions, batchSize, storageId, storageVersion))
                {
                    return true;
                }
                if (IsNvidiaAvailable && ExecuteNvidiaBatchScan(queries, chunkVectors, scoreMatrix, vectorCount, dimensions, batchSize, storageId, storageVersion))
                {
                    return true;
                }
                if (IsAmdAvailable && ExecuteAmdBatchScan(queries, chunkVectors, scoreMatrix, vectorCount, dimensions, batchSize, storageId, storageVersion))
                {
                    return true;
                }
                if (IsVulkanAvailable && ExecuteVulkanBatchScan(amdOnly: false, queries, chunkVectors, scoreMatrix, vectorCount, dimensions, batchSize, storageId, storageVersion))
                {
                    return true;
                }
                break;

            case GpuTarget.Cpu:
                break;
        }

        // Multi-threaded SIMD CPU execution for GpuTarget.Cpu and GpuTarget.Auto fallback
        ExecuteCpuBatchScan(chunkVectors, queries, scoreMatrix, vectorCount, dimensions, batchSize);
        return target == GpuTarget.Cpu;
    }

    private static void ExecuteCpuBatchScan(
        ReadOnlySpan<float> chunkVectors,
        ReadOnlySpan<float> queries,
        Span<float> scoreMatrix,
        int vectorCount,
        int dimensions,
        int batchSize)
    {
        fixed (float* pScores = scoreMatrix)
        fixed (float* pDb = chunkVectors)
        fixed (float* pQ = queries)
        {
            float* pS = pScores;
            float* pD = pDb;
            float* pQueries = pQ;

            int parallelism = VectorConcurrency.GetEffectiveParallelism();
            int numChunks = Math.Min(parallelism, Math.Max(1, (vectorCount + 255) / 256));
            int chunkSize = (vectorCount + numChunks - 1) / numChunks;

            if (numChunks <= 1)
            {
                ComputeBatchChunk(pD, pQueries, pS, 0, vectorCount, dimensions, batchSize);
                return;
            }

            Parallel.For(0, numChunks, new ParallelOptions { MaxDegreeOfParallelism = parallelism }, c =>
            {
                int start = c * chunkSize;
                int end = Math.Min(start + chunkSize, vectorCount);
                if (start < end)
                {
                    ComputeBatchChunk(pD, pQueries, pS, start, end, dimensions, batchSize);
                }
            });
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ComputeBatchChunk(float* pD, float* pQueries, float* pS, int start, int end, int dimensions, int batchSize)
    {
        for (int i = start; i < end; i++)
        {
            float* vRow = pD + (long)i * dimensions;
            long sOffset = (long)i * batchSize;
            int b = 0;

            for (; b <= batchSize - 4; b += 4)
            {
                DotProduct4(
                    vRow,
                    pQueries + (long)b * dimensions,
                    pQueries + (long)(b + 1) * dimensions,
                    pQueries + (long)(b + 2) * dimensions,
                    pQueries + (long)(b + 3) * dimensions,
                    dimensions,
                    out pS[sOffset + b],
                    out pS[sOffset + b + 1],
                    out pS[sOffset + b + 2],
                    out pS[sOffset + b + 3]);
            }

            for (; b < batchSize; b++)
            {
                float* qRow = pQueries + (long)b * dimensions;
                pS[sOffset + b] = DistanceKernels.DotProduct(new ReadOnlySpan<float>(vRow, dimensions), new ReadOnlySpan<float>(qRow, dimensions));
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void DotProduct4(
        float* v,
        float* q0,
        float* q1,
        float* q2,
        float* q3,
        int length,
        out float r0,
        out float r1,
        out float r2,
        out float r3)
    {
        float s0 = 0f, s1 = 0f, s2 = 0f, s3 = 0f;
        int i = 0;

        if (Avx512F.IsSupported && length >= 16)
        {
            var a0 = Vector512<float>.Zero;
            var a1 = Vector512<float>.Zero;
            var a2 = Vector512<float>.Zero;
            var a3 = Vector512<float>.Zero;
            for (; i <= length - 16; i += 16)
            {
                var vv = Vector512.Load(v + i);
                a0 = Avx512F.FusedMultiplyAdd(vv, Vector512.Load(q0 + i), a0);
                a1 = Avx512F.FusedMultiplyAdd(vv, Vector512.Load(q1 + i), a1);
                a2 = Avx512F.FusedMultiplyAdd(vv, Vector512.Load(q2 + i), a2);
                a3 = Avx512F.FusedMultiplyAdd(vv, Vector512.Load(q3 + i), a3);
            }
            s0 += Vector512.Sum(a0);
            s1 += Vector512.Sum(a1);
            s2 += Vector512.Sum(a2);
            s3 += Vector512.Sum(a3);
        }
        else if (Avx2.IsSupported && length >= 8)
        {
            var a0 = Vector256<float>.Zero;
            var a1 = Vector256<float>.Zero;
            var a2 = Vector256<float>.Zero;
            var a3 = Vector256<float>.Zero;
            for (; i <= length - 8; i += 8)
            {
                var vv = Vector256.Load(v + i);
                if (Fma.IsSupported)
                {
                    a0 = Fma.MultiplyAdd(vv, Vector256.Load(q0 + i), a0);
                    a1 = Fma.MultiplyAdd(vv, Vector256.Load(q1 + i), a1);
                    a2 = Fma.MultiplyAdd(vv, Vector256.Load(q2 + i), a2);
                    a3 = Fma.MultiplyAdd(vv, Vector256.Load(q3 + i), a3);
                }
                else
                {
                    a0 = Avx.Add(a0, Avx.Multiply(vv, Vector256.Load(q0 + i)));
                    a1 = Avx.Add(a1, Avx.Multiply(vv, Vector256.Load(q1 + i)));
                    a2 = Avx.Add(a2, Avx.Multiply(vv, Vector256.Load(q2 + i)));
                    a3 = Avx.Add(a3, Avx.Multiply(vv, Vector256.Load(q3 + i)));
                }
            }
            s0 += Vector256.Sum(a0);
            s1 += Vector256.Sum(a1);
            s2 += Vector256.Sum(a2);
            s3 += Vector256.Sum(a3);
        }

        for (; i < length; i++)
        {
            float vv = v[i];
            s0 += vv * q0[i];
            s1 += vv * q1[i];
            s2 += vv * q2[i];
            s3 += vv * q3[i];
        }

        r0 = s0;
        r1 = s1;
        r2 = s2;
        r3 = s3;
    }

    #endregion
}
