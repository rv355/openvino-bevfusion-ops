// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "ov_ops/bev_pool_v2.hpp"

#include <cmath>
#include <algorithm>

namespace ov {
namespace op {
namespace internal {

BEVPoolV2::BEVPoolV2(const Output<Node>& depth,
                     const Output<Node>& feat,
                     const Output<Node>& ranks_depth,
                     const Output<Node>& ranks_feat,
                     const Output<Node>& ranks_bev,
                     const Output<Node>& interval_starts,
                     const Output<Node>& interval_lengths,
                     int64_t channels,
                     int64_t n_intervals,
                     int64_t bev_h,
                     int64_t bev_w,
                     int64_t bev_z)
    : Op({depth, feat, ranks_depth, ranks_feat, ranks_bev, interval_starts, interval_lengths}),
      m_channels(channels),
      m_n_intervals(n_intervals),
      m_bev_h(bev_h),
      m_bev_w(bev_w),
      m_bev_z(bev_z) {
    constructor_validate_and_infer_types();
}

bool BEVPoolV2::visit_attributes(ov::AttributeVisitor& visitor) {
    visitor.on_attribute("channels", m_channels);
    visitor.on_attribute("n_intervals", m_n_intervals);
    visitor.on_attribute("bev_h", m_bev_h);
    visitor.on_attribute("bev_w", m_bev_w);
    visitor.on_attribute("bev_z", m_bev_z);
    return true;
}

void BEVPoolV2::validate_and_infer_types() {
    // Output: [1, Dz, Hbev, Wbev, C]
    // BEV pooling always produces a single BEV grid (batch=1).
    // The depth input may have shape [B*N, D, H, W] where N is num_cams,
    // but the output BEV grid aggregates all cameras.
    set_output_type(0, ov::element::f32,
                    ov::PartialShape{1, m_bev_z, m_bev_h, m_bev_w, m_channels});
}

std::shared_ptr<Node> BEVPoolV2::clone_with_new_inputs(const ov::OutputVector& new_args) const {
    OPENVINO_ASSERT(new_args.size() == 7, "BEVPoolV2 requires 7 inputs");
    return std::make_shared<BEVPoolV2>(
        new_args[0], new_args[1], new_args[2], new_args[3],
        new_args[4], new_args[5], new_args[6],
        m_channels, m_n_intervals, m_bev_h, m_bev_w, m_bev_z);
}

bool BEVPoolV2::evaluate(ov::TensorVector& outputs, const ov::TensorVector& inputs) const {
    // CPU reference implementation of BEV Pool v2
    const float* depth = inputs[0].data<float>();
    const float* feat = inputs[1].data<float>();
    const int32_t* ranks_depth_ptr = inputs[2].data<int32_t>();
    const int32_t* ranks_feat_ptr = inputs[3].data<int32_t>();
    const int32_t* ranks_bev_ptr = inputs[4].data<int32_t>();
    const int32_t* interval_starts_ptr = inputs[5].data<int32_t>();
    const int32_t* interval_lengths_ptr = inputs[6].data<int32_t>();

    auto depth_shape = inputs[0].get_shape();
    int64_t batch = static_cast<int64_t>(depth_shape[0]);
    int64_t C = m_channels;
    int64_t n_intervals = static_cast<int64_t>(inputs[5].get_shape()[0]);

    size_t out_size = batch * m_bev_z * m_bev_h * m_bev_w * C;
    ov::Shape out_shape{static_cast<size_t>(batch),
                        static_cast<size_t>(m_bev_z),
                        static_cast<size_t>(m_bev_h),
                        static_cast<size_t>(m_bev_w),
                        static_cast<size_t>(C)};
    outputs[0].set_shape(out_shape);
    float* out = outputs[0].data<float>();
    std::fill(out, out + out_size, 0.0f);

    // BEV Pool v2 kernel logic:
    // For each interval (BEV cell) and each channel:
    //   accumulate depth[ranks_depth[i]] * feat[ranks_feat[i] * C + c]
    //   write to out[ranks_bev[start] * C + c]
    for (int64_t idx = 0; idx < n_intervals; ++idx) {
        int32_t start = interval_starts_ptr[idx];
        int32_t len = interval_lengths_ptr[idx];
        if (len <= 0) continue;

        int32_t bev_idx = ranks_bev_ptr[start];

        for (int64_t c = 0; c < C; ++c) {
            float sum = 0.0f;
            for (int32_t i = 0; i < len; ++i) {
                int32_t rd = ranks_depth_ptr[start + i];
                int32_t rf = ranks_feat_ptr[start + i];
                sum += depth[rd] * feat[rf * C + c];
            }
            out[bev_idx * C + c] = sum;
        }
    }

    return true;
}

bool BEVPoolV2::has_evaluate() const { return true; }

}  // namespace internal
}  // namespace op
}  // namespace ov
