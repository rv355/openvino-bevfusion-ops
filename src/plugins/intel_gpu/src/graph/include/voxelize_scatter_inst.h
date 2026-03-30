// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once
#include "intel_gpu/primitives/voxelize_scatter.hpp"
#include "primitive_inst.h"

#include <string>

namespace cldnn {

template <>
struct typed_program_node<voxelize_scatter> : public typed_program_node_base<voxelize_scatter> {
    using parent = typed_program_node_base<voxelize_scatter>;

public:
    using parent::parent;

    program_node& input(size_t index = 0) const { return get_dependency(index); }
    std::vector<size_t> get_shape_infer_dependencies() const override { return {}; }
};

using voxelize_scatter_node = typed_program_node<voxelize_scatter>;

template <>
class typed_primitive_inst<voxelize_scatter> : public typed_primitive_inst_base<voxelize_scatter> {
    using parent = typed_primitive_inst_base<voxelize_scatter>;
    using parent::parent;

public:
    template<typename ShapeType>
    static std::vector<layout> calc_output_layouts(voxelize_scatter_node const& /*node*/, const kernel_impl_params& impl_params) {
        // workspace: [1441793] i32
        return {layout{ov::PartialShape{1441793}, data_types::i32, format::bfyx}};
    }
    static layout calc_output_layout(voxelize_scatter_node const& node, kernel_impl_params const& impl_params);
    static std::string to_string(voxelize_scatter_node const& node);

    typed_primitive_inst(network& network, voxelize_scatter_node const& node);
};

using voxelize_scatter_inst = typed_primitive_inst<voxelize_scatter>;

}  // namespace cldnn
