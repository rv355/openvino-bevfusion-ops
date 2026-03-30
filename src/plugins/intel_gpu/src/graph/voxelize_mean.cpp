// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "voxelize_mean_inst.h"

#include "primitive_type_base.h"
#include "json_object.h"
#include <string>

namespace cldnn {
GPU_DEFINE_PRIMITIVE_TYPE_ID(voxelize_mean);

layout voxelize_mean_inst::calc_output_layout(voxelize_mean_node const& node, kernel_impl_params const& impl_param) {
    // result: [60001, 9] f32  — (MAX_VOXELS + 1) rows of 9 features
    return layout(data_types::f32, format::bfyx, tensor(batch(60001), feature(1), spatial(9, 1)));
}

std::string voxelize_mean_inst::to_string(voxelize_mean_node const& node) {
    auto desc = node.get_primitive();
    auto node_info = node.desc_to_json();

    std::stringstream primitive_description;

    json_composite info;
    info.add("input_id", node.input(0).id());

    node_info->add("voxelize_mean_info", info);
    node_info->dump(primitive_description);

    return primitive_description.str();
}

voxelize_mean_inst::typed_primitive_inst(network& network, voxelize_mean_node const& node) : parent(network, node) {}

}  // namespace cldnn
