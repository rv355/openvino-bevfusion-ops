// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "bev_pool_v2_inst.h"

#include "primitive_type_base.h"
#include "json_object.h"
#include <string>

namespace cldnn {
GPU_DEFINE_PRIMITIVE_TYPE_ID(bev_pool_v2);

layout bev_pool_v2_inst::calc_output_layout(bev_pool_v2_node const& node, kernel_impl_params const& impl_param) {
    auto desc = impl_param.typed_desc<bev_pool_v2>();
    // BEV pooling always produces a single BEV grid (batch=1)
    // regardless of the number of cameras in the input.
    return layout(data_types::f32, format::bfzyx,
                  tensor(batch(1),
                         feature(desc->bev_z),
                         spatial(desc->channels, desc->bev_w, desc->bev_h)));
}

std::string bev_pool_v2_inst::to_string(bev_pool_v2_node const& node) {
    auto desc = node.get_primitive();
    auto node_info = node.desc_to_json();

    std::stringstream primitive_description;

    json_composite bev_info;
    bev_info.add("input_id", node.input(0).id());
    bev_info.add("channels", desc->channels);
    bev_info.add("n_intervals", desc->n_intervals);
    bev_info.add("bev_h", desc->bev_h);
    bev_info.add("bev_w", desc->bev_w);
    bev_info.add("bev_z", desc->bev_z);

    node_info->add("bev_pool_v2_info", bev_info);
    node_info->dump(primitive_description);

    return primitive_description.str();
}

bev_pool_v2_inst::typed_primitive_inst(network& network, bev_pool_v2_node const& node) : parent(network, node) {}

}  // namespace cldnn
