// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/plugin/program_builder.hpp"
#include "intel_gpu/plugin/common_utils.hpp"
#include "intel_gpu/primitives/voxelize_scatter.hpp"
#include <ov_ops/voxelize.hpp>

using VoxelizeScatterOp = ov::op::internal::VoxelizeScatter;

namespace ov::intel_gpu {

static void CreateVoxelizeScatterOp(ProgramBuilder& p, const std::shared_ptr<VoxelizeScatterOp>& op) {
    validate_inputs_count(op, {2});
    auto inputs = p.GetInputInfo(op);
    std::string primitive_name = layer_type_name_ID(op);

    auto prim = cldnn::voxelize_scatter(primitive_name,
                                         inputs[0],  // points
                                         inputs[1]); // num_points

    p.add_primitive(*op, prim);
}

REGISTER_FACTORY_IMPL(internal, VoxelizeScatter);

}  // namespace ov::intel_gpu
