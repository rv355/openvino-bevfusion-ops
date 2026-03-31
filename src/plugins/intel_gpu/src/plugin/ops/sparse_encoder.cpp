// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/plugin/program_builder.hpp"
#include "intel_gpu/plugin/common_utils.hpp"
#include "intel_gpu/primitives/sparse_encoder.hpp"
#include <ov_ops/sparse_encoder.hpp>

using SparseEncoderOp = ov::op::internal::SparseEncoder;

namespace ov::intel_gpu {

static void CreateSparseEncoderOp(ProgramBuilder& p, const std::shared_ptr<SparseEncoderOp>& op) {
    validate_inputs_count(op, {4});
    auto inputs = p.GetInputInfo(op);
    std::string primitive_name = layer_type_name_ID(op);

    auto prim = cldnn::sparse_encoder(primitive_name,
                                      inputs[0],  // features
                                      inputs[1],  // coordinates
                                      inputs[2],  // num_voxels
                                      inputs[3],  // params
                                      op->get_max_voxels(),
                                      op->get_param_count());

    prim.output_data_types = get_output_data_types(op);
    p.add_primitive(*op, prim);
}

REGISTER_FACTORY_IMPL(internal, SparseEncoder);

}  // namespace ov::intel_gpu
