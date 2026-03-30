// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once
#include "intel_gpu/primitives/bev_pool.hpp"
#include "primitive_inst.h"

#include <string>

namespace cldnn {

template <>
struct typed_program_node<bev_pool> : public typed_program_node_base<bev_pool> {
    using parent = typed_program_node_base<bev_pool>;

public:
    using parent::parent;

    program_node& input(size_t index = 0) const { return get_dependency(index); }
    std::vector<size_t> get_shape_infer_dependencies() const override { return {}; }
};

using bev_pool_node = typed_program_node<bev_pool>;

template <>
class typed_primitive_inst<bev_pool> : public typed_primitive_inst_base<bev_pool> {
    using parent = typed_primitive_inst_base<bev_pool>;
    using parent::parent;

public:
    static layout calc_output_layout(bev_pool_node const& node, kernel_impl_params const& impl_param);
    static std::string to_string(bev_pool_node const& node);

    typed_primitive_inst(network& network, bev_pool_node const& node);
};

using bev_pool_inst = typed_primitive_inst<bev_pool>;

}  // namespace cldnn
