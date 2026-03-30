// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/plugin/program_builder.hpp"
#include "intel_gpu/plugin/common_utils.hpp"
#include "intel_gpu/primitives/bev_pool_v2.hpp"
#include <ov_ops/bev_pool_v2.hpp>

using BEVPoolV2Op = ov::op::internal::BEVPoolV2;

namespace ov::intel_gpu {

static void CreateBEVPoolV2Op(ProgramBuilder& p, const std::shared_ptr<BEVPoolV2Op>& op) {
    validate_inputs_count(op, {7});
    auto inputs = p.GetInputInfo(op);
    std::string primitive_name = layer_type_name_ID(op);

    auto prim = cldnn::bev_pool_v2(primitive_name,
                                    inputs[0],  // depth
                                    inputs[1],  // feat
                                    inputs[2],  // ranks_depth
                                    inputs[3],  // ranks_feat
                                    inputs[4],  // ranks_bev
                                    inputs[5],  // interval_starts
                                    inputs[6],  // interval_lengths
                                    op->get_channels(),
                                    op->get_n_intervals(),
                                    op->get_bev_h(),
                                    op->get_bev_w(),
                                    op->get_bev_z());

    prim.output_data_types = get_output_data_types(op);
    p.add_primitive(*op, prim);
}

REGISTER_FACTORY_IMPL(internal, BEVPoolV2);

}  // namespace ov::intel_gpu
