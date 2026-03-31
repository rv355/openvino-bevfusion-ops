// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/op/op.hpp"
#include "transformations_visibility.hpp"

namespace ov {
namespace op {
namespace internal {

/// \brief SparseEncoder operator for BEVFusion 3D object detection.
///
/// Runs the full sparse 3D convolution encoder pipeline:
///   conv_input(5→16) → 4 encoder stages (residual blocks + downsamples)
///   → conv_out(128→128) → sparse-to-dense BEV scatter
///
/// Each stage has 2 residual blocks (each: SubM Conv + BN + ReLU + SubM Conv + BN + ResAdd + ReLU)
/// and a strided conv for downsampling (except the last stage which uses conv_out).
///
/// Inputs:
///   0: features     [max_voxels, 5]      f32 - voxel mean features (padded)
///   1: coordinates   [max_voxels, 4]      i32 - (batch, x, y, z) voxel coordinates
///   2: num_voxels    [1]                  i32 - actual number of valid voxels
///   3: params        [param_count]        f32 - packed weights + BN scales + BN biases
///
/// Output:
///   0: bev_features  [1, 256, 180, 180]   f32 - dense BEV feature map
///
class TRANSFORMATIONS_API SparseEncoder : public ov::op::Op {
public:
    OPENVINO_OP("SparseEncoder", "ie_internal_opset");

    SparseEncoder() = default;

    SparseEncoder(const Output<Node>& features,
                  const Output<Node>& coordinates,
                  const Output<Node>& num_voxels,
                  const Output<Node>& params,
                  int64_t max_voxels,
                  int64_t param_count);

    bool visit_attributes(ov::AttributeVisitor& visitor) override;
    void validate_and_infer_types() override;
    std::shared_ptr<Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override;

    bool evaluate(ov::TensorVector& outputs, const ov::TensorVector& inputs) const override;
    bool has_evaluate() const override;

    int64_t get_max_voxels() const { return m_max_voxels; }
    int64_t get_param_count() const { return m_param_count; }

private:
    int64_t m_max_voxels{60000};
    int64_t m_param_count{2694352};
};

}  // namespace internal
}  // namespace op
}  // namespace ov
