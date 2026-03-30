// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/op/op.hpp"
#include "transformations_visibility.hpp"

namespace ov {
namespace op {
namespace internal {

/// \brief BEV Pool v2 operator for BEVFusion 3D object detection.
///
/// Performs gather-scatter BEV pooling using precomputed index tables.
/// Each output BEV cell accumulates depth-weighted features from mapped frustum points.
///
/// Reference: Huang et al., "BEVPoolv2: A Cutting-edge Implementation of BEVDet Toward
/// Deployment", arXiv:2211.17111
///
/// Inputs:
///   0: depth          [B, N, D, H, W]    f32 - depth probabilities (after softmax)
///   1: feat           [B, N, H, W, C]    f32 - context features
///   2: ranks_depth    [n_valid]           i32 - index into flattened depth tensor
///   3: ranks_feat     [n_valid]           i32 - index into flattened feat tensor
///   4: ranks_bev      [n_valid]           i32 - index into flattened output BEV tensor
///   5: interval_starts  [n_intervals]     i32 - start offset for each BEV cell
///   6: interval_lengths [n_intervals]     i32 - number of points per BEV cell
///
/// Output:
///   0: bev_feat       [B, Dz, Hbev, Wbev, C]  f32
///
class TRANSFORMATIONS_API BEVPoolV2 : public ov::op::Op {
public:
    OPENVINO_OP("BEVPoolV2", "ie_internal_opset");

    BEVPoolV2() = default;

    /// \brief Constructs a BEVPoolV2 operation.
    BEVPoolV2(const Output<Node>& depth,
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
              int64_t bev_z = 1);

    bool visit_attributes(ov::AttributeVisitor& visitor) override;
    void validate_and_infer_types() override;
    std::shared_ptr<Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override;

    bool evaluate(ov::TensorVector& outputs, const ov::TensorVector& inputs) const override;
    bool has_evaluate() const override;

    int64_t get_channels() const { return m_channels; }
    int64_t get_n_intervals() const { return m_n_intervals; }
    int64_t get_bev_h() const { return m_bev_h; }
    int64_t get_bev_w() const { return m_bev_w; }
    int64_t get_bev_z() const { return m_bev_z; }

private:
    int64_t m_channels{80};
    int64_t m_n_intervals{0};
    int64_t m_bev_h{180};
    int64_t m_bev_w{180};
    int64_t m_bev_z{1};
};

}  // namespace internal
}  // namespace op
}  // namespace ov
