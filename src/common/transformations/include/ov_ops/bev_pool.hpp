// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/op/op.hpp"
#include "transformations_visibility.hpp"

namespace ov {
namespace op {
namespace internal {

/// \brief BEV Pool operator for BEVFusion 3D object detection.
///
/// Fused softmax + scatter BEV pooling using geometry-based grid lookup.
/// Per-point parallelism: each frustum point does geometry bounds check,
/// computes depth softmax, and scatter-adds weighted features to the BEV grid.
///
/// This is the v1 approach used by the proven OpenCL extension.
///
/// Inputs:
///   0: depth_logits   [N_cams, D, fH, fW]       f32 - pre-softmax depth logits
///   1: context_feats  [N_cams, C, fH, fW]        f32 - context features (NCHW)
///   2: geometry       [N_cams*D*fH*fW, 3]        f32 - 3D world coordinates
///
/// Output:
///   0: bev_feat       [1, C, NX, NY]             f32 - BEV feature map
///
class TRANSFORMATIONS_API BEVPool : public ov::op::Op {
public:
    OPENVINO_OP("BEVPool", "ie_internal_opset");

    BEVPool() = default;

    /// \brief Constructs a BEVPool operation.
    BEVPool(const Output<Node>& depth_logits,
            const Output<Node>& context_feats,
            const Output<Node>& geometry,
            int64_t channels,
            int64_t num_cams,
            int64_t depth_bins,
            int64_t feat_h,
            int64_t feat_w,
            int64_t nx,
            int64_t ny,
            int64_t nz);

    bool visit_attributes(ov::AttributeVisitor& visitor) override;
    void validate_and_infer_types() override;
    std::shared_ptr<Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override;

    bool evaluate(ov::TensorVector& outputs, const ov::TensorVector& inputs) const override;
    bool has_evaluate() const override;

    int64_t get_channels() const { return m_channels; }
    int64_t get_num_cams() const { return m_num_cams; }
    int64_t get_depth_bins() const { return m_depth_bins; }
    int64_t get_feat_h() const { return m_feat_h; }
    int64_t get_feat_w() const { return m_feat_w; }
    int64_t get_nx() const { return m_nx; }
    int64_t get_ny() const { return m_ny; }
    int64_t get_nz() const { return m_nz; }

private:
    int64_t m_channels{80};
    int64_t m_num_cams{6};
    int64_t m_depth_bins{118};
    int64_t m_feat_h{32};
    int64_t m_feat_w{88};
    int64_t m_nx{360};
    int64_t m_ny{360};
    int64_t m_nz{1};
};

}  // namespace internal
}  // namespace op
}  // namespace ov
