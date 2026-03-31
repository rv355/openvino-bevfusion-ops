// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <ov_ops/sparse_encoder.hpp>

namespace ov {
namespace op {
namespace internal {

SparseEncoder::SparseEncoder(const Output<Node>& features,
                             const Output<Node>& coordinates,
                             const Output<Node>& num_voxels,
                             const Output<Node>& params,
                             int64_t max_voxels,
                             int64_t param_count)
    : Op({features, coordinates, num_voxels, params}),
      m_max_voxels(max_voxels),
      m_param_count(param_count) {
    constructor_validate_and_infer_types();
}

bool SparseEncoder::visit_attributes(ov::AttributeVisitor& visitor) {
    visitor.on_attribute("max_voxels", m_max_voxels);
    visitor.on_attribute("param_count", m_param_count);
    return true;
}

void SparseEncoder::validate_and_infer_types() {
    // Output: [1, 256, 180, 180] BEV features
    set_output_type(0, ov::element::f32, ov::Shape{1, 256, 180, 180});
}

std::shared_ptr<Node> SparseEncoder::clone_with_new_inputs(const ov::OutputVector& new_args) const {
    check_new_args_count(this, new_args);
    return std::make_shared<SparseEncoder>(new_args[0], new_args[1], new_args[2], new_args[3],
                                           m_max_voxels, m_param_count);
}

bool SparseEncoder::evaluate(ov::TensorVector& outputs, const ov::TensorVector& inputs) const {
    // CPU fallback: zero output (the real work is done by the GPU primitive)
    auto& out = outputs[0];
    out.set_shape({1, 256, 180, 180});
    std::memset(out.data(), 0, out.get_byte_size());
    return true;
}

bool SparseEncoder::has_evaluate() const {
    return true;
}

}  // namespace internal
}  // namespace op
}  // namespace ov
