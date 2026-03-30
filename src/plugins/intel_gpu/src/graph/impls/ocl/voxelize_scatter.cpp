// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "primitive_base.hpp"

#include "voxelize_scatter_inst.h"
#include "voxelize_scatter/voxelize_scatter_kernel_selector.h"
#include "voxelize_scatter/voxelize_scatter_kernel_ref.h"

namespace cldnn {
namespace ocl {

struct voxelize_scatter_impl : typed_primitive_impl_ocl<voxelize_scatter> {
    using parent = typed_primitive_impl_ocl<voxelize_scatter>;
    using parent::parent;
    using kernel_selector_t = kernel_selector::voxelize_scatter_kernel_selector;
    using kernel_params_t = kernel_selector::voxelize_scatter_params;

    DECLARE_OBJECT_TYPE_SERIALIZATION(cldnn::ocl::voxelize_scatter_impl);

    std::unique_ptr<primitive_impl> clone() const override {
        return make_deep_copy<voxelize_scatter_impl, kernel_params_t>(*this);
    }

    void load(BinaryInputBuffer& ib) override {
        parent::load(ib);
        if (is_dynamic() && _kernel_data.kernelName.length() != 0) {
            auto& kernel_selector = kernel_selector_t::Instance();
            auto kernel_impl = kernel_selector.GetImplementation(_kernel_data.kernelName);
            kernel_impl->GetUpdateDispatchDataFunc(_kernel_data);
        }
    }

    static kernel_params_t get_kernel_params(const kernel_impl_params& impl_param, bool is_shape_agnostic = false) {
        auto params = get_default_params<kernel_selector::voxelize_scatter_params>(impl_param, is_shape_agnostic);

        // Add num_points input
        params.inputs.push_back(convert_data_tensor(impl_param.get_input_layout(1)));
        return params;
    }

    void update_dispatch_data(const kernel_impl_params& impl_param) override {
        if (_kernel_data.params == nullptr) {
            _kernel_data.params = std::make_shared<kernel_params_t>(get_kernel_params(impl_param, true));
        }
        update_shapes(*_kernel_data.params, impl_param);
        (_kernel_data.update_dispatch_data_func)(*_kernel_data.params, _kernel_data);
    }

    static kernel_impl_params static_canonicalize_shapes(const kernel_impl_params& impl_params) {
        return impl_params;
    }

    kernel_impl_params canonicalize_shapes(const kernel_impl_params& impl_params) const override {
        return static_canonicalize_shapes(impl_params);
    }
};

namespace detail {

attach_voxelize_scatter_impl::attach_voxelize_scatter_impl() {
    auto types = {
        data_types::f32,
        data_types::f16,
        data_types::i32
    };

    auto formats = {
        format::bfyx
    };

    implementation_map<voxelize_scatter>::add(impl_types::ocl,
                                              shape_types::any,
                                              typed_primitive_impl_ocl<voxelize_scatter>::create<voxelize_scatter_impl>,
                                              types,
                                              formats);
}

}  // namespace detail
}  // namespace ocl
}  // namespace cldnn

BIND_BINARY_BUFFER_WITH_TYPE(cldnn::ocl::voxelize_scatter_impl)
BIND_BINARY_BUFFER_WITH_TYPE(cldnn::voxelize_scatter)
