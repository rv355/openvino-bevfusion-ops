// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "ov_ops/bev_pool_v2_precompute.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

namespace ov {
namespace op {
namespace internal {

BEVPoolV2Precompute::BEVPoolV2Precompute(const Output<Node>& geom_points,
                                         int64_t bev_h, int64_t bev_w, int64_t bev_z,
                                         double x_min, double y_min, double z_min,
                                         double x_step, double y_step, double z_step,
                                         int64_t depth_bins, int64_t feat_h, int64_t feat_w)
    : Op({geom_points}),
      m_bev_h(bev_h), m_bev_w(bev_w), m_bev_z(bev_z),
      m_x_min(x_min), m_y_min(y_min), m_z_min(z_min),
      m_x_step(x_step), m_y_step(y_step), m_z_step(z_step),
      m_depth_bins(depth_bins), m_feat_h(feat_h), m_feat_w(feat_w) {
    constructor_validate_and_infer_types();
}

bool BEVPoolV2Precompute::visit_attributes(ov::AttributeVisitor& visitor) {
    visitor.on_attribute("bev_h", m_bev_h);
    visitor.on_attribute("bev_w", m_bev_w);
    visitor.on_attribute("bev_z", m_bev_z);
    visitor.on_attribute("x_min", m_x_min);
    visitor.on_attribute("y_min", m_y_min);
    visitor.on_attribute("z_min", m_z_min);
    visitor.on_attribute("x_step", m_x_step);
    visitor.on_attribute("y_step", m_y_step);
    visitor.on_attribute("z_step", m_z_step);
    visitor.on_attribute("depth_bins", m_depth_bins);
    visitor.on_attribute("feat_h", m_feat_h);
    visitor.on_attribute("feat_w", m_feat_w);
    return true;
}

void BEVPoolV2Precompute::validate_and_infer_types() {
    // Output shapes are dynamic since n_valid depends on data.
    // We use a dynamic dimension for rank-1 outputs.
    auto dyn = ov::Dimension::dynamic();
    set_output_type(0, ov::element::i32, ov::PartialShape{dyn});  // ranks_depth
    set_output_type(1, ov::element::i32, ov::PartialShape{dyn});  // ranks_feat
    set_output_type(2, ov::element::i32, ov::PartialShape{dyn});  // ranks_bev
    set_output_type(3, ov::element::i32, ov::PartialShape{dyn});  // interval_starts
    set_output_type(4, ov::element::i32, ov::PartialShape{dyn});  // interval_lengths
}

std::shared_ptr<Node> BEVPoolV2Precompute::clone_with_new_inputs(const ov::OutputVector& new_args) const {
    OPENVINO_ASSERT(new_args.size() == 1, "BEVPoolV2Precompute requires 1 input");
    return std::make_shared<BEVPoolV2Precompute>(
        new_args[0],
        m_bev_h, m_bev_w, m_bev_z,
        m_x_min, m_y_min, m_z_min,
        m_x_step, m_y_step, m_z_step,
        m_depth_bins, m_feat_h, m_feat_w);
}

bool BEVPoolV2Precompute::evaluate(ov::TensorVector& outputs, const ov::TensorVector& inputs) const {
    // Input: geom_points [N_cams, D, fH, fW, 3] f32
    const float* geom = inputs[0].data<float>();
    auto geom_shape = inputs[0].get_shape();

    // Expected shape: [N_cams, D, fH, fW, 3]
    OPENVINO_ASSERT(geom_shape.size() == 5 && geom_shape[4] == 3,
                    "BEVPoolV2Precompute: geom_points must be [N_cams, D, fH, fW, 3]");

    const int64_t N_cams = static_cast<int64_t>(geom_shape[0]);
    const int64_t D = static_cast<int64_t>(geom_shape[1]);
    const int64_t fH = static_cast<int64_t>(geom_shape[2]);
    const int64_t fW = static_cast<int64_t>(geom_shape[3]);
    const int64_t total_pts = N_cams * D * fH * fW;

    const float x_min = static_cast<float>(m_x_min);
    const float y_min = static_cast<float>(m_y_min);
    const float z_min = static_cast<float>(m_z_min);
    const float x_step = static_cast<float>(m_x_step);
    const float y_step = static_cast<float>(m_y_step);
    const float z_step = static_cast<float>(m_z_step);
    const float x_max = x_min + static_cast<float>(m_bev_h) * x_step;
    const float y_max = y_min + static_cast<float>(m_bev_w) * y_step;
    const float z_max = z_min + static_cast<float>(m_bev_z) * z_step;

    // Step 1: For each point, compute BEV grid index and filter out-of-bounds.
    // Also compute depth_rank (index into flattened depth tensor) and
    // feat_rank (index into flattened feat tensor, without channel dimension).
    struct PointInfo {
        int32_t bev_idx;    // flattened BEV index: batch*Dz*Hbev*Wbev + iz*Hbev*Wbev + ix*Wbev + iy
        int32_t depth_rank; // index into flattened depth [B,N,D,H,W]
        int32_t feat_rank;  // index into flattened feat [B,N,H,W,C] without channel
    };

    std::vector<PointInfo> valid_points;
    valid_points.reserve(total_pts / 2);  // heuristic: ~50% of points are valid

    for (int64_t cam = 0; cam < N_cams; ++cam) {
        for (int64_t d = 0; d < D; ++d) {
            for (int64_t h = 0; h < fH; ++h) {
                for (int64_t w = 0; w < fW; ++w) {
                    int64_t pt_idx = ((cam * D + d) * fH + h) * fW + w;
                    float px = geom[pt_idx * 3 + 0];
                    float py = geom[pt_idx * 3 + 1];
                    float pz = geom[pt_idx * 3 + 2];

                    // Check bounds
                    if (px < x_min || px >= x_max ||
                        py < y_min || py >= y_max ||
                        pz < z_min || pz >= z_max) {
                        continue;
                    }

                    // Compute grid indices
                    int32_t ix = static_cast<int32_t>((px - x_min) / x_step);
                    int32_t iy = static_cast<int32_t>((py - y_min) / y_step);
                    int32_t iz = static_cast<int32_t>((pz - z_min) / z_step);

                    // Clamp (shouldn't be needed due to bounds check, but safe)
                    ix = std::min(ix, static_cast<int32_t>(m_bev_h - 1));
                    iy = std::min(iy, static_cast<int32_t>(m_bev_w - 1));
                    iz = std::min(iz, static_cast<int32_t>(m_bev_z - 1));

                    // BEV index: flattened [B=0, iz, ix, iy] = iz * Hbev * Wbev + ix * Wbev + iy
                    int32_t bev_idx = static_cast<int32_t>(
                        iz * m_bev_h * m_bev_w + ix * m_bev_w + iy);

                    // Depth rank: index into flattened [B, N_cams, D, fH, fW]
                    // For batch=0: cam * D * fH * fW + d * fH * fW + h * fW + w
                    int32_t depth_rank = static_cast<int32_t>(
                        cam * D * fH * fW + d * fH * fW + h * fW + w);

                    // Feature rank: index into flattened [B, N_cams, fH, fW, C] without channel
                    // For batch=0: cam * fH * fW + h * fW + w
                    int32_t feat_rank = static_cast<int32_t>(
                        cam * fH * fW + h * fW + w);

                    valid_points.push_back({bev_idx, depth_rank, feat_rank});
                }
            }
        }
    }

    // Step 2: Sort by BEV index (stable sort to preserve point order within cell)
    std::stable_sort(valid_points.begin(), valid_points.end(),
                     [](const PointInfo& a, const PointInfo& b) {
                         return a.bev_idx < b.bev_idx;
                     });

    const int64_t n_valid = static_cast<int64_t>(valid_points.size());

    // Step 3: Build interval tables
    // Walk sorted points, group consecutive same-bev_idx entries
    std::vector<int32_t> interval_starts_vec;
    std::vector<int32_t> interval_lengths_vec;

    if (n_valid > 0) {
        int32_t cur_bev = valid_points[0].bev_idx;
        int32_t cur_start = 0;
        int32_t cur_len = 1;

        for (int64_t i = 1; i < n_valid; ++i) {
            if (valid_points[i].bev_idx == cur_bev) {
                ++cur_len;
            } else {
                interval_starts_vec.push_back(cur_start);
                interval_lengths_vec.push_back(cur_len);
                cur_bev = valid_points[i].bev_idx;
                cur_start = static_cast<int32_t>(i);
                cur_len = 1;
            }
        }
        // Last interval
        interval_starts_vec.push_back(cur_start);
        interval_lengths_vec.push_back(cur_len);
    }

    const int64_t n_intervals = static_cast<int64_t>(interval_starts_vec.size());

    // Step 4: Fill outputs
    // Output 0: ranks_depth [n_valid]
    outputs[0].set_shape(ov::Shape{static_cast<size_t>(n_valid)});
    int32_t* ranks_depth_out = outputs[0].data<int32_t>();

    // Output 1: ranks_feat [n_valid]
    outputs[1].set_shape(ov::Shape{static_cast<size_t>(n_valid)});
    int32_t* ranks_feat_out = outputs[1].data<int32_t>();

    // Output 2: ranks_bev [n_valid]
    outputs[2].set_shape(ov::Shape{static_cast<size_t>(n_valid)});
    int32_t* ranks_bev_out = outputs[2].data<int32_t>();

    // Output 3: interval_starts [n_intervals]
    outputs[3].set_shape(ov::Shape{static_cast<size_t>(n_intervals)});
    int32_t* interval_starts_out = outputs[3].data<int32_t>();

    // Output 4: interval_lengths [n_intervals]
    outputs[4].set_shape(ov::Shape{static_cast<size_t>(n_intervals)});
    int32_t* interval_lengths_out = outputs[4].data<int32_t>();

    for (int64_t i = 0; i < n_valid; ++i) {
        ranks_depth_out[i] = valid_points[i].depth_rank;
        ranks_feat_out[i] = valid_points[i].feat_rank;
        ranks_bev_out[i] = valid_points[i].bev_idx;
    }

    for (int64_t i = 0; i < n_intervals; ++i) {
        interval_starts_out[i] = interval_starts_vec[i];
        interval_lengths_out[i] = interval_lengths_vec[i];
    }

    return true;
}

bool BEVPoolV2Precompute::has_evaluate() const { return true; }

}  // namespace internal
}  // namespace op
}  // namespace ov
