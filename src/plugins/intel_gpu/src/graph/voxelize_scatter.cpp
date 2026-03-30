// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "voxelize_scatter_inst.h"

#include "primitive_type_base.h"
#include "json_object.h"
#include <string>

namespace cldnn {
GPU_DEFINE_PRIMITIVE_TYPE_ID(voxelize_scatter);

layout voxelize_scatter_inst::calc_output_layout(voxelize_scatter_node const& node, kernel_impl_params const& impl_param) {
    // workspace: flat [1441793] i32
    return layout(data_types::i32, format::bfyx, tensor(batch(1), feature(1), spatial(1441793, 1)));
}

std::string voxelize_scatter_inst::to_string(voxelize_scatter_node const& node) {
    auto desc = node.get_primitive();
    auto node_info = node.desc_to_json();

    std::stringstream primitive_description;

    json_composite info;
    info.add("input_id", node.input(0).id());

    node_info->add("voxelize_scatter_info", info);
    node_info->dump(primitive_description);

    return primitive_description.str();
}

voxelize_scatter_inst::typed_primitive_inst(network& network, voxelize_scatter_node const& node) : parent(network, node) {}

}  // namespace cldnn
