// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// BEV Pool v2 GPU Kernel — ported from BEVDet CUDA reference
// Reference: https://github.com/HuangJunJie2017/BEVDet/blob/dev3.0/mmdet3d/ops/bev_pool_v2/
//
// One work-item per (interval_index, channel) pair.
// Each WI loops over interval_length points, accumulating:
//   depth[ranks_depth[start+i]] * feat[ranks_feat[start+i] * C + cur_c]
// and writes result to out[ranks_bev[start] * C + cur_c].
//
// No geometry math, no atomics, no bounds checking at runtime.

#include "include/fetch_utils.cl"

KERNEL(bev_pool_v2_gpu_ref)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global INPUT0_TYPE* depth,              // [B, N, D, H, W] f32
    const __global INPUT1_TYPE* feat,               // [B, N, H, W, C] f32
    const __global INPUT2_TYPE* ranks_depth,        // [n_valid] i32
    const __global INPUT3_TYPE* ranks_feat,         // [n_valid] i32
    const __global INPUT4_TYPE* ranks_bev,          // [n_valid] i32
    const __global INPUT5_TYPE* interval_starts,    // [n_intervals] i32
    const __global INPUT6_TYPE* interval_lengths,   // [n_intervals] i32
    __global OUTPUT_TYPE* output                    // [B, Dz, Hbev, Wbev, C] f32
)
{
    const int C = BEV_CHANNELS;
    const int n_intervals = BEV_N_INTERVALS;

    // Work-item mapping: one WG per interval, one WI per channel within WG
    const int interval_idx = get_group_id(0);
    const int cur_c = get_local_id(0);

    if (interval_idx >= n_intervals || cur_c >= C)
        return;

    const int start = interval_starts[interval_idx];
    const int len = interval_lengths[interval_idx];

    if (len <= 0)
        return;

    // Accumulate depth-weighted features for this BEV cell and channel.
    // Context features are stored in NCHW (bfyx) layout: [N, C, fH, fW].
    // ranks_feat encodes the spatial index: cam * fH * fW + h * fW + w.
    // To access feat[cam, cur_c, h, w] in NCHW flat layout:
    //   idx = cam * (C * SPATIAL) + cur_c * SPATIAL + hw
    // where cam = rf / SPATIAL, hw = rf % SPATIAL.
    float sum = 0.0f;
    for (int i = 0; i < len; ++i) {
        const int rd = ranks_depth[start + i];
        const int rf = ranks_feat[start + i];
        const int cam = rf / FEAT_SPATIAL;
        const int hw = rf % FEAT_SPATIAL;
        const int feat_idx = cam * (C * FEAT_SPATIAL) + cur_c * FEAT_SPATIAL + hw;
        sum += (float)depth[rd] * (float)feat[feat_idx];
    }

    // Write to output BEV tensor
    const int bev_idx = ranks_bev[start];
    output[bev_idx * C + cur_c] = (OUTPUT_TYPE)sum;
}
