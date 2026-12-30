/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

// Adapted from forward.cu of the 3DGS rasterizer: adds up the contributions T * alpha instead of the colors.

constexpr int TILE = 16;
constexpr int BATCH = TILE * TILE;
constexpr int MAX_K = 32;

// Tile t holds tile_gaussians[tile_start[t] : tile_start[t + 1]], sorted front to back.
__global__ void __launch_bounds__(BATCH) count_tile(
    const int* tile_start, const int* tile_gaussians, const float2* center, const float4* conic_opacity,
    int width, int height, int tiles_x, int k, float* contribution)
{
    const int tile = blockIdx.y * tiles_x + blockIdx.x;
    const int x = blockIdx.x * TILE + threadIdx.x;
    const int y = blockIdx.y * TILE + threadIdx.y;

    __shared__ int batch_id[BATCH];
    __shared__ float2 batch_center[BATCH];
    __shared__ float4 batch_conic_opacity[BATCH];

    float T = 1.0f;

    // k largest contributions of this pixel, unsorted
    float top_value[MAX_K];
    int top_id[MAX_K];
    int top_count = 0, top_smallest = 0;

    bool done = x >= width || y >= height;
    for (int first = tile_start[tile]; first < tile_start[tile + 1]; first += BATCH)
    {
        if (__syncthreads_count(done) == BATCH)
            break;

        const int count = min(BATCH, tile_start[tile + 1] - first);
        const int thread = threadIdx.y * TILE + threadIdx.x;
        if (thread < count)
        {
            const int id = tile_gaussians[first + thread];
            batch_id[thread] = id;
            batch_center[thread] = center[id];
            batch_conic_opacity[thread] = conic_opacity[id];
        }
        __syncthreads();

        for (int j = 0; j < count && !done; j++)
        {
            const float dx = batch_center[j].x - x;
            const float dy = batch_center[j].y - y;
            const float4 q = batch_conic_opacity[j];
            const float power = -0.5f * (q.x * dx * dx + q.z * dy * dy) - q.y * dx * dy;
            if (power > 0.0f)
                continue;
            const float alpha = min(0.99f, q.w * exp(power));
            if (alpha < 1.0f / 255.0f)
                continue;
            if (T * (1.0f - alpha) < 0.0001f)
            {
                done = true;
                continue;
            }

            const int id = batch_id[j];
            const float value = T * alpha;
            T *= 1.0f - alpha;

            if (k == 0)
                atomicAdd(&contribution[id], value);
            else if (top_count < k)
            {
                top_value[top_count] = value;
                top_id[top_count] = id;
                if (value < top_value[top_smallest])
                    top_smallest = top_count;
                top_count++;
            }
            else if (value > top_value[top_smallest])
            {
                top_value[top_smallest] = value;
                top_id[top_smallest] = id;
                for (int i = 0; i < k; i++)
                    if (top_value[i] < top_value[top_smallest])
                        top_smallest = i;
            }
        }
    }

    for (int i = 0; i < top_count; i++)
        atomicAdd(&contribution[top_id[i]], top_value[i]);
}
