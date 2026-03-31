// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "sparse_encoder_inst.h"

#include "primitive_type_base.h"
#include "json_object.h"
#include <string>

namespace cldnn {
GPU_DEFINE_PRIMITIVE_TYPE_ID(sparse_encoder);

layout sparse_encoder_inst::calc_output_layout(sparse_encoder_node const& node, kernel_impl_params const& impl_param) {
    // Output: [1, 256, 180, 180] — dense BEV features in BFYX layout
    return layout(data_types::f32, format::bfyx,
                  tensor(batch(1), feature(256), spatial(180, 180)));
}

std::string sparse_encoder_inst::to_string(sparse_encoder_node const& node) {
    auto desc = node.get_primitive();
    auto node_info = node.desc_to_json();

    std::stringstream primitive_description;

    json_composite info;
    info.add("input_id", node.input(0).id());
    info.add("max_voxels", desc->max_voxels);
    info.add("param_count", desc->param_count);

    node_info->add("sparse_encoder_info", info);
    node_info->dump(primitive_description);

    return primitive_description.str();
}

sparse_encoder_inst::typed_primitive_inst(network& network, sparse_encoder_node const& node) : parent(network, node) {}

}  // namespace cldnn
