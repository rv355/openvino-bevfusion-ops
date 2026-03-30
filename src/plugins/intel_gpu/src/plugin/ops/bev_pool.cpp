// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/plugin/program_builder.hpp"
#include "intel_gpu/plugin/common_utils.hpp"
#include "intel_gpu/primitives/bev_pool.hpp"
#include <ov_ops/bev_pool.hpp>

using BEVPoolOp = ov::op::internal::BEVPool;

namespace ov::intel_gpu {

static void CreateBEVPoolOp(ProgramBuilder& p, const std::shared_ptr<BEVPoolOp>& op) {
    validate_inputs_count(op, {3});
    auto inputs = p.GetInputInfo(op);
    std::string primitive_name = layer_type_name_ID(op);

    auto prim = cldnn::bev_pool(primitive_name,
                                inputs[0],  // depth_logits
                                inputs[1],  // context_feats
                                inputs[2],  // geometry
                                op->get_channels(),
                                op->get_num_cams(),
                                op->get_depth_bins(),
                                op->get_feat_h(),
                                op->get_feat_w(),
                                op->get_nx(),
                                op->get_ny(),
                                op->get_nz());

    prim.output_data_types = get_output_data_types(op);
    p.add_primitive(*op, prim);
}

REGISTER_FACTORY_IMPL(internal, BEVPool);

}  // namespace ov::intel_gpu
