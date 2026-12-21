namespace Glacier.Vector.Core;

/// <summary>
/// Specifies the hardware execution target for Glacier.Vector accelerated search operations.
/// </summary>
public enum GpuTarget
{
    /// <summary>
    /// Automatically selects the best available hardware (Apple Metal on macOS, NVIDIA RTX dGPU, AMD Radeon APU, Vulkan, or SIMD CPU).
    /// </summary>
    Auto = 0,

    /// <summary>
    /// Targets bare-metal NVIDIA CUDA acceleration (RTX 4060 / Ada Lovelace).
    /// </summary>
    Nvidia = 1,

    /// <summary>
    /// Targets bare-metal AMD ROCm/HIP acceleration (Radeon 890M / RDNA 3.5).
    /// </summary>
    Amd = 2,

    /// <summary>
    /// Distributes workload dynamically across both GPUs if available.
    /// </summary>
    DualGpu = 3,

    /// <summary>
    /// Forces CPU-only execution with AVX-512 / AVX2 SIMD vectorization.
    /// </summary>
    Cpu = 4,

    /// <summary>
    /// Targets universal Vulkan compute acceleration across AMD, NVIDIA, and Intel GPUs.
    /// </summary>
    Vulkan = 5,

    /// <summary>
    /// Targets bare-metal Apple Silicon Metal compute acceleration (macOS UMA).
    /// </summary>
    Metal = 6
}
