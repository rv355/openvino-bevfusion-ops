// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/plugin/program_builder.hpp"
#include "intel_gpu/plugin/common_utils.hpp"
#include "intel_gpu/primitives/voxelize_mean.hpp"
#include <ov_ops/voxelize.hpp>

using VoxelizeMeanOp = ov::op::internal::VoxelizeMean;

namespace ov::intel_gpu {

static void CreateVoxelizeMeanOp(ProgramBuilder& p, const std::shared_ptr<VoxelizeMeanOp>& op) {
    validate_inputs_count(op, {1});
    auto inputs = p.GetInputInfo(op);
    std::string primitive_name = layer_type_name_ID(op);

    auto prim = cldnn::voxelize_mean(primitive_name, inputs[0]);

    p.add_primitive(*op, prim);
}

REGISTER_FACTORY_IMPL(internal, VoxelizeMean);

}  // namespace ov::intel_gpu
