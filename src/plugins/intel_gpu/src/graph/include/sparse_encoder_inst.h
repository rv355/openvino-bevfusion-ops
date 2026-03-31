// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once
#include "intel_gpu/primitives/sparse_encoder.hpp"
#include "primitive_inst.h"

#include <string>

namespace cldnn {

template <>
struct typed_program_node<sparse_encoder> : public typed_program_node_base<sparse_encoder> {
    using parent = typed_program_node_base<sparse_encoder>;

public:
    using parent::parent;

    program_node& input(size_t index = 0) const { return get_dependency(index); }
    std::vector<size_t> get_shape_infer_dependencies() const override { return {}; }
};

using sparse_encoder_node = typed_program_node<sparse_encoder>;

template <>
class typed_primitive_inst<sparse_encoder> : public typed_primitive_inst_base<sparse_encoder> {
    using parent = typed_primitive_inst_base<sparse_encoder>;
    using parent::parent;

public:
    static layout calc_output_layout(sparse_encoder_node const& node, kernel_impl_params const& impl_param);
    static std::string to_string(sparse_encoder_node const& node);

    typed_primitive_inst(network& network, sparse_encoder_node const& node);
};

using sparse_encoder_inst = typed_primitive_inst<sparse_encoder>;

}  // namespace cldnn
