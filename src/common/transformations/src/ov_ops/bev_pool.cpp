// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "ov_ops/bev_pool.hpp"

#include <cmath>
#include <algorithm>

namespace ov {
namespace op {
namespace internal {

BEVPool::BEVPool(const Output<Node>& depth_logits,
                 const Output<Node>& context_feats,
                 const Output<Node>& geometry,
                 int64_t channels,
                 int64_t num_cams,
                 int64_t depth_bins,
                 int64_t feat_h,
                 int64_t feat_w,
                 int64_t nx,
                 int64_t ny,
                 int64_t nz)
    : Op({depth_logits, context_feats, geometry}),
      m_channels(channels),
      m_num_cams(num_cams),
      m_depth_bins(depth_bins),
      m_feat_h(feat_h),
      m_feat_w(feat_w),
      m_nx(nx),
      m_ny(ny),
      m_nz(nz) {
    constructor_validate_and_infer_types();
}

bool BEVPool::visit_attributes(ov::AttributeVisitor& visitor) {
    visitor.on_attribute("channels", m_channels);
    visitor.on_attribute("num_cams", m_num_cams);
    visitor.on_attribute("depth_bins", m_depth_bins);
    visitor.on_attribute("feat_h", m_feat_h);
    visitor.on_attribute("feat_w", m_feat_w);
    visitor.on_attribute("nx", m_nx);
    visitor.on_attribute("ny", m_ny);
    visitor.on_attribute("nz", m_nz);
    return true;
}

void BEVPool::validate_and_infer_types() {
    // Output: [1, C*NZ, NX, NY] — BFYX layout matching extension output.
    // BEV pooling always produces a single BEV grid (batch=1).
    set_output_type(0, ov::element::f32,
                    ov::PartialShape{1, m_channels * m_nz, m_nx, m_ny});
}

std::shared_ptr<Node> BEVPool::clone_with_new_inputs(const ov::OutputVector& new_args) const {
    OPENVINO_ASSERT(new_args.size() == 3, "BEVPool requires 3 inputs");
    return std::make_shared<BEVPool>(
        new_args[0], new_args[1], new_args[2],
        m_channels, m_num_cams, m_depth_bins, m_feat_h, m_feat_w,
        m_nx, m_ny, m_nz);
}

bool BEVPool::evaluate(ov::TensorVector& outputs, const ov::TensorVector& inputs) const {
    // CPU reference implementation of BEV Pool v1 (fused softmax + scatter)
    const float* depth_logits = inputs[0].data<float>();
    const float* context_feats = inputs[1].data<float>();
    const float* geom = inputs[2].data<float>();

    const int64_t C = m_channels;
    const int64_t N = m_num_cams;
    const int64_t D = m_depth_bins;
    const int64_t H = m_feat_h;
    const int64_t W = m_feat_w;
    const int64_t HW = H * W;
    const int64_t total_points = N * D * H * W;
    const int64_t nx = m_nx, ny = m_ny, nz = m_nz;

    // Grid bounds (BEVFusion constants)
    const float x_min = -54.0f, y_min = -54.0f, z_min = -10.0f;
    const float x_step = 0.3f, y_step = 0.3f, z_step = 20.0f;

    size_t out_size = static_cast<size_t>(C * nz * nx * ny);
    ov::Shape out_shape{1, static_cast<size_t>(C * nz),
                        static_cast<size_t>(nx), static_cast<size_t>(ny)};
    outputs[0].set_shape(out_shape);
    float* out = outputs[0].data<float>();
    std::fill(out, out + out_size, 0.0f);

    for (int64_t pt = 0; pt < total_points; ++pt) {
        float gx = geom[pt * 3 + 0];
        float gy = geom[pt * 3 + 1];
        float gz = geom[pt * 3 + 2];

        int ix = static_cast<int>((gx - x_min) / x_step);
        int iy = static_cast<int>((gy - y_min) / y_step);
        int iz = static_cast<int>((gz - z_min) / z_step);

        if (ix < 0 || ix >= nx || iy < 0 || iy >= ny || iz < 0 || iz >= nz)
            continue;

        // Decode point
        int64_t D_HW = D * HW;
        int64_t cam = pt / D_HW;
        int64_t rem = pt % D_HW;
        int64_t d = rem / HW;
        int64_t hw = rem % HW;

        // Depth softmax for this pixel
        int64_t depth_base = cam * D * HW + hw;
        int64_t depth_stride = HW;

        float max_val = -1e30f;
        for (int64_t dd = 0; dd < D; ++dd) {
            float v = depth_logits[depth_base + dd * depth_stride];
            max_val = std::max(max_val, v);
        }

        float sum_exp = 0.0f, my_exp = 0.0f;
        for (int64_t dd = 0; dd < D; ++dd) {
            float e = std::exp(depth_logits[depth_base + dd * depth_stride] - max_val);
            sum_exp += e;
            if (dd == d) my_exp = e;
        }

        float depth_w = my_exp / sum_exp;
        if (depth_w < 0.005f) continue;  // Match extension's DEPTH_THRESHOLD

        // Scatter weighted features to BEV grid (NCHW output)
        int64_t ctx_base = cam * C * HW + hw;
        int64_t ctx_stride = HW;
        int64_t nx_ny = nx * ny;

        for (int64_t c = 0; c < C; ++c) {
            float ctx_val = context_feats[ctx_base + c * ctx_stride];
            float val = depth_w * ctx_val;
            int64_t oidx = (c * nz + iz) * nx_ny + ix * ny + iy;
            out[oidx] += val;
        }
    }

    return true;
}

bool BEVPool::has_evaluate() const { return true; }

}  // namespace internal
}  // namespace op
}  // namespace ov
