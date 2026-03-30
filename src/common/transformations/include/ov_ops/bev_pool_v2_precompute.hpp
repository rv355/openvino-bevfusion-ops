// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/op/op.hpp"
#include "transformations_visibility.hpp"

namespace ov {
namespace op {
namespace internal {

/// \brief BEV Pool v2 Precompute — builds sorted index tables for BEVPoolV2.
///
/// Takes 3D geometry points (frustum→world mapping) and BEV grid parameters,
/// filters out-of-bounds points, sorts by BEV cell index, and produces the
/// index tables needed by the BEVPoolV2 runtime kernel.
///
/// This op runs once when camera extrinsics change (not per frame).
/// Implemented as CPU evaluate()-only (no GPU kernel needed).
///
/// Inputs:
///   0: geom_points   [N_cams, D, fH, fW, 3]  f32 — 3D world coordinates
///
/// Outputs:
///   0: ranks_depth      [n_valid]       i32 — index into flattened depth tensor
///   1: ranks_feat       [n_valid]       i32 — index into flattened feat tensor
///   2: ranks_bev        [n_valid]       i32 — index into flattened output BEV tensor
///   3: interval_starts  [n_intervals]   i32 — start offset for each BEV cell
///   4: interval_lengths [n_intervals]   i32 — number of points per BEV cell
///
/// Attributes:
///   bev_h, bev_w, bev_z — BEV grid dimensions
///   x_min, y_min, z_min — grid lower bounds
///   x_step, y_step, z_step — grid cell sizes
///   D — number of depth bins
///   fH, fW — feature map spatial size
///
class TRANSFORMATIONS_API BEVPoolV2Precompute : public ov::op::Op {
public:
    OPENVINO_OP("BEVPoolV2Precompute", "ie_internal_opset");

    BEVPoolV2Precompute() = default;

    BEVPoolV2Precompute(const Output<Node>& geom_points,
                        int64_t bev_h, int64_t bev_w, int64_t bev_z,
                        double x_min, double y_min, double z_min,
                        double x_step, double y_step, double z_step,
                        int64_t depth_bins, int64_t feat_h, int64_t feat_w);

    bool visit_attributes(ov::AttributeVisitor& visitor) override;
    void validate_and_infer_types() override;
    std::shared_ptr<Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override;

    bool evaluate(ov::TensorVector& outputs, const ov::TensorVector& inputs) const override;
    bool has_evaluate() const override;

    int64_t get_bev_h() const { return m_bev_h; }
    int64_t get_bev_w() const { return m_bev_w; }
    int64_t get_bev_z() const { return m_bev_z; }

private:
    int64_t m_bev_h{360};
    int64_t m_bev_w{360};
    int64_t m_bev_z{1};
    double m_x_min{-54.0};
    double m_y_min{-54.0};
    double m_z_min{-10.0};
    double m_x_step{0.3};
    double m_y_step{0.3};
    double m_z_step{20.0};
    int64_t m_depth_bins{118};
    int64_t m_feat_h{32};
    int64_t m_feat_w{88};
};

}  // namespace internal
}  // namespace op
}  // namespace ov
