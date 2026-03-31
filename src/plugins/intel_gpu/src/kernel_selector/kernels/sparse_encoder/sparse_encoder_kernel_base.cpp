// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "sparse_encoder_kernel_base.h"
#include "kernel_selector_utils.h"

namespace kernel_selector {

bool SparseEncoderKernelBase::Validate(const Params& p) const {
    if (!KernelBaseOpenCL::Validate(p))
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    return true;
}

JitConstants SparseEncoderKernelBase::GetJitConstants(const sparse_encoder_params& params) const {
    JitConstants jit = MakeBaseParamsJitConstants(params);
    jit.AddConstant(MakeJitConstant("SE_MAX_VOXELS", params.max_voxels));
    jit.AddConstant(MakeJitConstant("SE_PARAM_COUNT", params.param_count));
    return jit;
}

SparseEncoderKernelBase::DispatchData SparseEncoderKernelBase::SetDefault(const sparse_encoder_params& params) const {
    DispatchData dispatchData;
    // Stub kernel: single work-item (real work done in execute_impl override)
    dispatchData.gws = {1, 1, 1};
    dispatchData.lws = {1, 1, 1};
    return dispatchData;
}

void SparseEncoderKernelBase::GetUpdateDispatchDataFunc(KernelData& kd) const {
    kd.update_dispatch_data_func = [this](const Params& params, KernelData& kd) {
        const auto& prim_params = static_cast<const sparse_encoder_params&>(params);
        auto data = SetDefault(prim_params);
        kd.kernels[0].params.workGroups.global = data.gws;
        kd.kernels[0].params.workGroups.local = data.lws;
        kd.kernels[0].skip_execution = true;  // Real work done in execute_impl
    };
}

KernelsData SparseEncoderKernelBase::GetCommonKernelsData(const Params& params) const {
    assert(params.GetType() == KernelType::SPARSE_ENCODER);

    if (!Validate(params))
        return {};

    const sparse_encoder_params& orgParams = static_cast<const sparse_encoder_params&>(params);

    KernelData kd = KernelData::Default<sparse_encoder_params>(params, 1);
    GetUpdateDispatchDataFunc(kd);

    auto dispatchData = SetDefault(orgParams);
    auto entry_point = GetEntryPoint(kernelName, orgParams.layerID, params, 0);
    auto jit = CreateJit(kernelName, GetJitConstants(orgParams), entry_point);

    FillCLKernelData(kd.kernels[0],
                     dispatchData,
                     params.engineInfo,
                     kernelName,
                     jit,
                     entry_point,
                     EXE_MODE_DEFAULT,
                     false,   // weights
                     false,   // bias
                     4,       // number_of_inputs
                     0,       // fused prims
                     1);      // number_of_outputs

    // Mark as skip - the real execution happens in sparse_encoder_impl::execute_impl
    kd.kernels[0].skip_execution = true;

    return {kd};
}

}  // namespace kernel_selector
