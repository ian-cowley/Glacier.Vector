// <copyright file="glacier_vector_kernels.hip" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

#include <hip/hip_runtime.h>
#include <stdint.h>

extern "C" __global__ void vector_dot_scan_fp32(
    const float* __restrict__ query,
    const float* __restrict__ database,
    float* __restrict__ scores,
    uint32_t vectorCount,
    uint32_t dims)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= vectorCount)
    {
        return;
    }

    const float* row = database + (size_t)idx * dims;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    uint32_t i = 0;
    for (; i + 3 < dims; i += 4)
    {
        acc0 = fmaf(query[i], row[i], acc0);
        acc1 = fmaf(query[i + 1], row[i + 1], acc1);
        acc2 = fmaf(query[i + 2], row[i + 2], acc2);
        acc3 = fmaf(query[i + 3], row[i + 3], acc3);
    }

    float sum = (acc0 + acc1) + (acc2 + acc3);
    for (; i < dims; i++)
    {
        sum = fmaf(query[i], row[i], sum);
    }

    scores[idx] = sum;
}

// Wave32/Wave64-safe Split-K FP32 dot-product scan (1 wavefront per DB vector).
// Coalesced float4 loads across lanes and intra-wave __shfl_down reduction.
extern "C" __global__ void vector_dot_scan_splitk_fp32(
    const float* __restrict__ query,
    const float* __restrict__ database,
    float* __restrict__ scores,
    uint32_t vectorCount,
    uint32_t dims)
{
    uint32_t wSize = (uint32_t)warpSize;
    if (blockDim.x < wSize || (blockDim.x & (wSize - 1u)) != 0u)
    {
        return;
    }
    uint32_t lane = threadIdx.x & (wSize - 1u);
    uint32_t waveInBlock = threadIdx.x / wSize;
    uint32_t wavesPerBlock = blockDim.x / wSize;
    uint32_t vecIdx = blockIdx.x * wavesPerBlock + waveInBlock;

    if (vecIdx >= vectorCount)
    {
        return;
    }

    const float* row = database + (size_t)vecIdx * dims;
    float sum = 0.0f;

    if ((dims & 3u) == 0u && (((uintptr_t)query | (uintptr_t)row) & 15u) == 0u)
    {
        uint32_t dims4 = dims >> 2;
        const float4* q4 = reinterpret_cast<const float4*>(query);
        const float4* r4 = reinterpret_cast<const float4*>(row);
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        for (uint32_t i = lane; i < dims4; i += wSize)
        {
            float4 qv = q4[i];
            float4 rv = r4[i];
            acc.x = fmaf(qv.x, rv.x, acc.x);
            acc.y = fmaf(qv.y, rv.y, acc.y);
            acc.z = fmaf(qv.z, rv.z, acc.z);
            acc.w = fmaf(qv.w, rv.w, acc.w);
        }
        sum = (acc.x + acc.y) + (acc.z + acc.w);
    }
    else
    {
        for (uint32_t i = lane; i < dims; i += wSize)
        {
            sum = fmaf(query[i], row[i], sum);
        }
    }

    for (uint32_t offset = wSize >> 1; offset > 0; offset >>= 1)
    {
        sum += __shfl_down(sum, offset);
    }

    if (lane == 0)
    {
        scores[vecIdx] = sum;
    }
}

extern "C" __global__ void vector_l2_scan_fp32(
    const float* __restrict__ query,
    const float* __restrict__ database,
    float* __restrict__ scores,
    uint32_t vectorCount,
    uint32_t dims)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= vectorCount)
    {
        return;
    }

    const float* row = database + (size_t)idx * dims;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    uint32_t i = 0;
    for (; i + 3 < dims; i += 4)
    {
        float d0 = query[i] - row[i];
        float d1 = query[i + 1] - row[i + 1];
        float d2 = query[i + 2] - row[i + 2];
        float d3 = query[i + 3] - row[i + 3];
        acc0 = fmaf(d0, d0, acc0);
        acc1 = fmaf(d1, d1, acc1);
        acc2 = fmaf(d2, d2, acc2);
        acc3 = fmaf(d3, d3, acc3);
    }

    float sum = (acc0 + acc1) + (acc2 + acc3);
    for (; i < dims; i++)
    {
        float d = query[i] - row[i];
        sum = fmaf(d, d, sum);
    }

    scores[idx] = sum;
}

extern "C" __global__ void vector_l2_scan_splitk_fp32(
    const float* __restrict__ query,
    const float* __restrict__ database,
    float* __restrict__ scores,
    uint32_t vectorCount,
    uint32_t dims)
{
    uint32_t wSize = (uint32_t)warpSize;
    if (blockDim.x < wSize || (blockDim.x & (wSize - 1u)) != 0u)
    {
        return;
    }
    uint32_t lane = threadIdx.x & (wSize - 1u);
    uint32_t waveInBlock = threadIdx.x / wSize;
    uint32_t wavesPerBlock = blockDim.x / wSize;
    uint32_t vecIdx = blockIdx.x * wavesPerBlock + waveInBlock;

    if (vecIdx >= vectorCount)
    {
        return;
    }

    const float* row = database + (size_t)vecIdx * dims;
    float sum = 0.0f;

    if ((dims & 3u) == 0u && (((uintptr_t)query | (uintptr_t)row) & 15u) == 0u)
    {
        uint32_t dims4 = dims >> 2;
        const float4* q4 = reinterpret_cast<const float4*>(query);
        const float4* r4 = reinterpret_cast<const float4*>(row);
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        for (uint32_t i = lane; i < dims4; i += wSize)
        {
            float4 qv = q4[i];
            float4 rv = r4[i];
            float d0 = qv.x - rv.x;
            float d1 = qv.y - rv.y;
            float d2 = qv.z - rv.z;
            float d3 = qv.w - rv.w;
            acc.x = fmaf(d0, d0, acc.x);
            acc.y = fmaf(d1, d1, acc.y);
            acc.z = fmaf(d2, d2, acc.z);
            acc.w = fmaf(d3, d3, acc.w);
        }
        sum = (acc.x + acc.y) + (acc.z + acc.w);
    }
    else
    {
        for (uint32_t i = lane; i < dims; i += wSize)
        {
            float d = query[i] - row[i];
            sum = fmaf(d, d, sum);
        }
    }

    for (uint32_t offset = wSize >> 1; offset > 0; offset >>= 1)
    {
        sum += __shfl_down(sum, offset);
    }

    if (lane == 0)
    {
        scores[vecIdx] = sum;
    }
}

extern "C" __global__ void vector_dot_scan_int8(
    const uint32_t* __restrict__ queryPacked,
    const uint32_t* __restrict__ dbPacked,
    float* __restrict__ scores,
    uint32_t vectorCount,
    uint32_t dimsDiv4,
    float combinedScale)
{
    uint32_t wSize = (uint32_t)warpSize;
    if (blockDim.x < wSize || (blockDim.x & (wSize - 1u)) != 0u)
    {
        return;
    }
    uint32_t lane = threadIdx.x & (wSize - 1u);
    uint32_t waveInBlock = threadIdx.x / wSize;
    uint32_t wavesPerBlock = blockDim.x / wSize;
    uint32_t vecIdx = blockIdx.x * wavesPerBlock + waveInBlock;

    if (vecIdx >= vectorCount)
    {
        return;
    }

    const uint32_t* row = dbPacked + (size_t)vecIdx * dimsDiv4;
    int32_t acc = 0;

    for (uint32_t i = lane; i < dimsDiv4; i += wSize)
    {
        uint32_t q = queryPacked[i];
        uint32_t d = row[i];

        int32_t q0 = (int8_t)(q & 0xFFu);
        int32_t q1 = (int8_t)((q >> 8) & 0xFFu);
        int32_t q2 = (int8_t)((q >> 16) & 0xFFu);
        int32_t q3 = (int8_t)((q >> 24) & 0xFFu);

        int32_t d0 = (int8_t)(d & 0xFFu);
        int32_t d1 = (int8_t)((d >> 8) & 0xFFu);
        int32_t d2 = (int8_t)((d >> 16) & 0xFFu);
        int32_t d3 = (int8_t)((d >> 24) & 0xFFu);

        acc += q0 * d0 + q1 * d1 + q2 * d2 + q3 * d3;
    }

    for (uint32_t offset = wSize >> 1; offset > 0; offset >>= 1)
    {
        acc += __shfl_down(acc, offset);
    }

    if (lane == 0)
    {
        scores[vecIdx] = (float)acc * combinedScale;
    }
}

extern "C" __global__ void vector_batch_dot_scan_fp32(
    const float* __restrict__ queries,
    const float* __restrict__ database,
    float* __restrict__ scoreMatrix,
    uint32_t vectorCount,
    uint32_t dims,
    uint32_t batchSize)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t b = blockIdx.y;
    if (idx >= vectorCount || b >= batchSize)
    {
        return;
    }

    const float* q = queries + (size_t)b * dims;
    const float* row = database + (size_t)idx * dims;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    uint32_t i = 0;
    for (; i + 3 < dims; i += 4)
    {
        acc0 = fmaf(q[i], row[i], acc0);
        acc1 = fmaf(q[i + 1], row[i + 1], acc1);
        acc2 = fmaf(q[i + 2], row[i + 2], acc2);
        acc3 = fmaf(q[i + 3], row[i + 3], acc3);
    }

    float sum = (acc0 + acc1) + (acc2 + acc3);
    for (; i < dims; i++)
    {
        sum = fmaf(q[i], row[i], sum);
    }

    scoreMatrix[(size_t)idx * batchSize + b] = sum;
}
