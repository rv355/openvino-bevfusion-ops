// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// BEV Pool v1 GPU Kernel — ported from proven OpenVINO extension.
//
// Two-stage dispatch:
//   Stage 0 (ITER==0): Zero the output buffer
//   Stage 1 (ITER==1): Fused softmax + scatter per frustum point
//
// Context features are in NCHW (bfyx) layout: [N_cams, C, fH, fW].
// Output is [1, C*NZ, NX, NY] in bfyx layout.
// Uses single-precision float CAS atomic add.

#include "include/fetch_utils.cl"

// Grid bounds — constant for BEVFusion
#define X_MIN  -54.0f
#define Y_MIN  -54.0f
#define Z_MIN  -10.0f
#define X_STEP   0.3f
#define Y_STEP   0.3f
#define Z_STEP  20.0f

#if ITER == 1
// Float atomic add via compare-and-swap (only needed for scatter stage)
inline void atomic_add_f(__global float* addr, float val) {
    union { unsigned int u; float f; } next, expected, current;
    current.f = *addr;
    do {
        expected.f = current.f;
        next.f     = expected.f + val;
        current.u  = atomic_cmpxchg(
            (__global unsigned int*)addr, expected.u, next.u);
    } while (current.u != expected.u);
}
#endif

KERNEL(bev_pool_fused_gpu_ref)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global INPUT0_TYPE* depth_logits,   // [N, D, H, W] f32 (pre-softmax)
    const __global INPUT1_TYPE* context_feats,  // [N, C, H, W] f32 (NCHW)
    const __global INPUT2_TYPE* geom,           // [N*D*H*W, 3] f32
    __global OUTPUT_TYPE* output                // [1, C*NZ, NX, NY] f32
)
{
#if ITER == 0
    // ═════════ Stage 0: Zero output buffer ═════════
    const int idx = get_global_id(0);
    const int total = BEV_CHANNELS * BEV_NZ * BEV_NX * BEV_NY;
    if (idx < total) {
        output[idx] = 0.0f;
    }
#else
    // ═════════ Stage 1: Fused softmax + scatter ═════════
    const int D     = BEV_DEPTH_BINS;
    const int H     = BEV_FEAT_H;
    const int W     = BEV_FEAT_W;
    const int C     = BEV_CHANNELS;
    const int nx    = BEV_NX;
    const int ny    = BEV_NY;
    const int nz    = BEV_NZ;
    const int HW    = H * W;

    const int point_idx    = get_global_id(0);
    const int total_points = BEV_NUM_CAMS * D * H * W;
    if (point_idx >= total_points) return;

    // Geometry → grid index (early exit if out of bounds)
    const float gx = geom[point_idx * 3 + 0];
    const float gy = geom[point_idx * 3 + 1];
    const float gz = geom[point_idx * 3 + 2];

    const int ix = (int)((gx - X_MIN) / X_STEP);
    const int iy = (int)((gy - Y_MIN) / Y_STEP);
    const int iz = (int)((gz - Z_MIN) / Z_STEP);

    if (ix < 0 || ix >= nx || iy < 0 || iy >= ny || iz < 0 || iz >= nz) return;

    // Decode point → (cam, d, hw)
    const int D_HW = D * HW;
    const int cam  = point_idx / D_HW;
    const int rem  = point_idx % D_HW;
    const int d    = rem / HW;
    const int hw   = rem % HW;

    // Depth softmax for this pixel
    const int depth_base   = cam * D * HW + hw;
    const int depth_stride = HW;

    float max_val = -1e30f;
    for (int dd = 0; dd < D; ++dd) {
        float v = depth_logits[depth_base + dd * depth_stride];
        max_val = fmax(max_val, v);
    }

    float sum_exp = 0.0f;
    float my_exp  = 0.0f;
    for (int dd = 0; dd < D; ++dd) {
        float e = exp(depth_logits[depth_base + dd * depth_stride] - max_val);
        sum_exp += e;
        if (dd == d) my_exp = e;
    }

    float depth_w = my_exp / sum_exp;
    if (depth_w < 0.005f) return;  // Match extension's DEPTH_THRESHOLD

    // Scatter weighted features to BEV grid
    // Context feats: [N, C, H, W] (NCHW/bfyx) — feat[cam, c, h, w] = feat[cam*C*HW + c*HW + hw]
    const int ctx_base   = cam * C * HW + hw;
    const int ctx_stride = HW;
    const int nx_ny      = nx * ny;

    for (int c = 0; c < C; ++c) {
        float ctx_val = context_feats[ctx_base + c * ctx_stride];
        float val     = depth_w * ctx_val;
        int   oidx    = (c * nz + iz) * nx_ny + ix * ny + iy;
        atomic_add_f(&output[oidx], val);
    }
#endif
}
