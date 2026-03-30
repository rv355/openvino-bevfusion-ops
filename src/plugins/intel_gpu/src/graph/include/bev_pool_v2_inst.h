// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once
#include "intel_gpu/primitives/bev_pool_v2.hpp"
#include "primitive_inst.h"

#include <string>

namespace cldnn {

template <>
struct typed_program_node<bev_pool_v2> : public typed_program_node_base<bev_pool_v2> {
    using parent = typed_program_node_base<bev_pool_v2>;

public:
    using parent::parent;

    program_node& input(size_t index = 0) const { return get_dependency(index); }
    std::vector<size_t> get_shape_infer_dependencies() const override { return {}; }
};

using bev_pool_v2_node = typed_program_node<bev_pool_v2>;

template <>
class typed_primitive_inst<bev_pool_v2> : public typed_primitive_inst_base<bev_pool_v2> {
    using parent = typed_primitive_inst_base<bev_pool_v2>;
    using parent::parent;

public:
    template<typename ShapeType>
    static std::vector<layout> calc_output_layouts(bev_pool_v2_node const& node, const kernel_impl_params& impl_params) {
        auto desc = impl_params.typed_desc<bev_pool_v2>();
        // BEV pooling always produces a single BEV grid (batch=1)
        // regardless of the number of cameras in the input.
        return {layout{ov::PartialShape{1, desc->bev_z, desc->bev_h, desc->bev_w, desc->channels},
                       data_types::f32,
                       format::bfzyx}};
    }
    static layout calc_output_layout(bev_pool_v2_node const& node, kernel_impl_params const& impl_params);
    static std::string to_string(bev_pool_v2_node const& node);

    typed_primitive_inst(network& network, bev_pool_v2_node const& node);
};

using bev_pool_v2_inst = typed_primitive_inst<bev_pool_v2>;

}  // namespace cldnn
