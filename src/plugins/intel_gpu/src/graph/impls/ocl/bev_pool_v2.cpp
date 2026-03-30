// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "primitive_base.hpp"

#include "bev_pool_v2_inst.h"
#include "bev_pool_v2/bev_pool_v2_kernel_selector.h"
#include "bev_pool_v2/bev_pool_v2_kernel_ref.h"

namespace cldnn {
namespace ocl {

struct bev_pool_v2_impl : typed_primitive_impl_ocl<bev_pool_v2> {
    using parent = typed_primitive_impl_ocl<bev_pool_v2>;
    using parent::parent;
    using kernel_selector_t = kernel_selector::bev_pool_v2_kernel_selector;
    using kernel_params_t = kernel_selector::bev_pool_v2_params;

    DECLARE_OBJECT_TYPE_SERIALIZATION(cldnn::ocl::bev_pool_v2_impl);

    std::unique_ptr<primitive_impl> clone() const override {
        return make_deep_copy<bev_pool_v2_impl, kernel_params_t>(*this);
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
        const auto& primitive = impl_param.typed_desc<bev_pool_v2>();
        auto params = get_default_params<kernel_selector::bev_pool_v2_params>(impl_param, is_shape_agnostic);

        // Add the 6 additional inputs (input 0 is already added by get_default_params)
        for (size_t i = 1; i < impl_param.input_layouts.size(); ++i) {
            params.inputs.push_back(convert_data_tensor(impl_param.get_input_layout(i)));
        }

        params.channels = primitive->channels;
        params.n_intervals = primitive->n_intervals;
        params.bev_h = primitive->bev_h;
        params.bev_w = primitive->bev_w;
        params.bev_z = primitive->bev_z;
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

attach_bev_pool_v2_impl::attach_bev_pool_v2_impl() {
    auto types = {
        data_types::f32,
        data_types::f16
    };

    auto formats = {
        format::bfyx,
        format::bfzyx
    };

    implementation_map<bev_pool_v2>::add(impl_types::ocl,
                                          shape_types::any,
                                          typed_primitive_impl_ocl<bev_pool_v2>::create<bev_pool_v2_impl>,
                                          types,
                                          formats);
}

}  // namespace detail
}  // namespace ocl
}  // namespace cldnn

BIND_BINARY_BUFFER_WITH_TYPE(cldnn::ocl::bev_pool_v2_impl)
BIND_BINARY_BUFFER_WITH_TYPE(cldnn::bev_pool_v2)
