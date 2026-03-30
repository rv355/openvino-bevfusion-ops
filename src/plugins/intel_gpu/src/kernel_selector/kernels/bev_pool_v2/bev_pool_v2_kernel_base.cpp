// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "bev_pool_v2_kernel_base.h"
#include "kernel_selector_utils.h"

namespace kernel_selector {

bool BEVPoolV2KernelBase::Validate(const Params& p) const {
    if (!KernelBaseOpenCL::Validate(p))
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    return true;
}

JitConstants BEVPoolV2KernelBase::GetJitConstants(const bev_pool_v2_params& params) const {
    JitConstants jit = MakeBaseParamsJitConstants(params);

    jit.AddConstant(MakeJitConstant("BEV_CHANNELS", params.channels));
    jit.AddConstant(MakeJitConstant("BEV_N_INTERVALS", params.n_intervals));
    jit.AddConstant(MakeJitConstant("BEV_H", params.bev_h));
    jit.AddConstant(MakeJitConstant("BEV_W", params.bev_w));
    jit.AddConstant(MakeJitConstant("BEV_Z", params.bev_z));

    // Context features input [N, C, fH, fW] in bfyx (NCHW) layout.
    // Provide spatial size (fH * fW) so the kernel can index correctly.
    if (params.inputs.size() > 1) {
        const auto& feat_shape = params.inputs[1];
        auto feat_h = feat_shape.Y().v;
        auto feat_w = feat_shape.X().v;
        jit.AddConstant(MakeJitConstant("FEAT_SPATIAL", feat_h * feat_w));
    }

    return jit;
}

BEVPoolV2KernelBase::DispatchData BEVPoolV2KernelBase::SetDefault(const bev_pool_v2_params& params) const {
    DispatchData dispatchData;

    // One work-item per (interval_index, channel) pair
    // global = [n_intervals * channels], local = [channels] (capped at 256)
    size_t channels = static_cast<size_t>(params.channels);
    size_t n_intervals = static_cast<size_t>(params.n_intervals);

    size_t local_size = std::min(channels, static_cast<size_t>(256));
    size_t global_size = n_intervals * local_size;

    dispatchData.gws = {global_size, 1, 1};
    dispatchData.lws = {local_size, 1, 1};

    return dispatchData;
}

void BEVPoolV2KernelBase::GetUpdateDispatchDataFunc(KernelData& kd) const {
    kd.update_dispatch_data_func = [this](const Params& params, KernelData& kd) {
        const auto& prim_params = static_cast<const bev_pool_v2_params&>(params);
        auto dispatchData = SetDefault(prim_params);
        OPENVINO_ASSERT(kd.kernels.size() == 1, "[GPU] Invalid kernels size for update dispatch data func");
        kd.kernels[0].params.workGroups.global = dispatchData.gws;
        kd.kernels[0].params.workGroups.local = dispatchData.lws;
        kd.kernels[0].skip_execution = KernelData::SkipKernelExecution(prim_params);
    };
}

KernelsData BEVPoolV2KernelBase::GetCommonKernelsData(const Params& params) const {
    assert(params.GetType() == KernelType::BEV_POOL_V2);

    if (!Validate(params))
        return {};

    const bev_pool_v2_params& orgParams = static_cast<const bev_pool_v2_params&>(params);
    auto dispatchData = SetDefault(orgParams);

    KernelData kd = KernelData::Default<bev_pool_v2_params>(params);

    auto cldnn_jit = GetJitConstants(orgParams);
    auto entry_point = GetEntryPoint(kernelName, orgParams.layerID, params);
    auto jit = CreateJit(kernelName, cldnn_jit, entry_point);

    GetUpdateDispatchDataFunc(kd);

    auto& kernel = kd.kernels[0];
    // 7 inputs: depth, feat, ranks_depth, ranks_feat, ranks_bev, interval_starts, interval_lengths
    FillCLKernelData(kernel,
                     dispatchData,
                     params.engineInfo,
                     kernelName,
                     jit,
                     entry_point,
                     EXE_MODE_DEFAULT,
                     false,  // weights
                     false,  // bias
                     7,      // number_of_inputs
                     0,      // fused prims
                     1);     // number_of_outputs

    return {kd};
}

}  // namespace kernel_selector
