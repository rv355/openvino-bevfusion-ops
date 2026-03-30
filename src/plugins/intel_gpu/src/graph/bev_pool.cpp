// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "bev_pool_inst.h"

#include "primitive_type_base.h"
#include "json_object.h"
#include <string>

namespace cldnn {
GPU_DEFINE_PRIMITIVE_TYPE_ID(bev_pool);

layout bev_pool_inst::calc_output_layout(bev_pool_node const& node, kernel_impl_params const& impl_param) {
    auto desc = impl_param.typed_desc<bev_pool>();
    // Output: [1, C*NZ, NX, NY] — BFYX layout
    // BEV pooling produces a single BEV grid (batch=1) regardless of num_cams.
    return layout(data_types::f32, format::bfyx,
                  tensor(batch(1),
                         feature(desc->channels * desc->nz),
                         spatial(desc->ny, desc->nx)));
}

std::string bev_pool_inst::to_string(bev_pool_node const& node) {
    auto desc = node.get_primitive();
    auto node_info = node.desc_to_json();

    std::stringstream primitive_description;

    json_composite bev_info;
    bev_info.add("input_id", node.input(0).id());
    bev_info.add("channels", desc->channels);
    bev_info.add("num_cams", desc->num_cams);
    bev_info.add("depth_bins", desc->depth_bins);
    bev_info.add("feat_h", desc->feat_h);
    bev_info.add("feat_w", desc->feat_w);
    bev_info.add("nx", desc->nx);
    bev_info.add("ny", desc->ny);
    bev_info.add("nz", desc->nz);

    node_info->add("bev_pool_info", bev_info);
    node_info->dump(primitive_description);

    return primitive_description.str();
}

bev_pool_inst::typed_primitive_inst(network& network, bev_pool_node const& node) : parent(network, node) {}

}  // namespace cldnn
