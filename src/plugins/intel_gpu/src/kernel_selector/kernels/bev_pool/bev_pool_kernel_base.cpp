// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "bev_pool_kernel_base.h"
#include "kernel_selector_utils.h"

namespace kernel_selector {

bool BEVPoolKernelBase::Validate(const Params& p) const {
    if (!KernelBaseOpenCL::Validate(p))
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    return true;
}

JitConstants BEVPoolKernelBase::GetJitConstants(const bev_pool_params& params) const {
    JitConstants jit = MakeBaseParamsJitConstants(params);

    jit.AddConstant(MakeJitConstant("BEV_CHANNELS", params.channels));
    jit.AddConstant(MakeJitConstant("BEV_NUM_CAMS", params.num_cams));
    jit.AddConstant(MakeJitConstant("BEV_DEPTH_BINS", params.depth_bins));
    jit.AddConstant(MakeJitConstant("BEV_FEAT_H", params.feat_h));
    jit.AddConstant(MakeJitConstant("BEV_FEAT_W", params.feat_w));
    jit.AddConstant(MakeJitConstant("BEV_NX", params.nx));
    jit.AddConstant(MakeJitConstant("BEV_NY", params.ny));
    jit.AddConstant(MakeJitConstant("BEV_NZ", params.nz));

    return jit;
}

BEVPoolKernelBase::DispatchData BEVPoolKernelBase::SetDefault(const bev_pool_params& params) const {
    DispatchData dispatchData;

    // One work-item per frustum point: N_cams * D * fH * fW
    size_t total_points = static_cast<size_t>(params.num_cams) *
                          static_cast<size_t>(params.depth_bins) *
                          static_cast<size_t>(params.feat_h) *
                          static_cast<size_t>(params.feat_w);

    // Round up to workgroup size 256
    size_t local_size = 256;
    size_t global_size = ((total_points + local_size - 1) / local_size) * local_size;

    dispatchData.gws = {global_size, 1, 1};
    dispatchData.lws = {local_size, 1, 1};

    return dispatchData;
}

BEVPoolKernelBase::DispatchData BEVPoolKernelBase::SetDefaultClear(const bev_pool_params& params) const {
    DispatchData dispatchData;

    // One work-item per output element: C * NZ * NX * NY
    size_t total_output = static_cast<size_t>(params.channels) *
                          static_cast<size_t>(params.nz) *
                          static_cast<size_t>(params.nx) *
                          static_cast<size_t>(params.ny);

    size_t local_size = 256;
    size_t global_size = ((total_output + local_size - 1) / local_size) * local_size;

    dispatchData.gws = {global_size, 1, 1};
    dispatchData.lws = {local_size, 1, 1};

    return dispatchData;
}

void BEVPoolKernelBase::GetUpdateDispatchDataFunc(KernelData& kd) const {
    kd.update_dispatch_data_func = [this](const Params& params, KernelData& kd) {
        const auto& prim_params = static_cast<const bev_pool_params&>(params);
        OPENVINO_ASSERT(kd.kernels.size() == 2, "[GPU] Invalid kernels size for update dispatch data func");

        // Kernel 0: clear output
        auto clearData = SetDefaultClear(prim_params);
        kd.kernels[0].params.workGroups.global = clearData.gws;
        kd.kernels[0].params.workGroups.local = clearData.lws;
        kd.kernels[0].skip_execution = KernelData::SkipKernelExecution(prim_params);

        // Kernel 1: scatter
        auto scatterData = SetDefault(prim_params);
        kd.kernels[1].params.workGroups.global = scatterData.gws;
        kd.kernels[1].params.workGroups.local = scatterData.lws;
        kd.kernels[1].skip_execution = KernelData::SkipKernelExecution(prim_params);
    };
}

KernelsData BEVPoolKernelBase::GetCommonKernelsData(const Params& params) const {
    assert(params.GetType() == KernelType::BEV_POOL);

    if (!Validate(params))
        return {};

    const bev_pool_params& orgParams = static_cast<const bev_pool_params&>(params);

    // Two kernels: stage 0 = clear output, stage 1 = scatter
    constexpr size_t kKernelCount = 2;
    KernelData kd = KernelData::Default<bev_pool_params>(params, kKernelCount);
    kd.needs_sub_kernels_sync = true;  // Clear must finish before scatter

    GetUpdateDispatchDataFunc(kd);

    // Kernel 0: clear output buffer (ITER=0)
    {
        auto clearDispatch = SetDefaultClear(orgParams);
        auto entry_point = GetEntryPoint(kernelName, orgParams.layerID, params, 0);
        auto clear_jit = GetJitConstants(orgParams);
        clear_jit.AddConstant(MakeJitConstant("ITER", 0));
        auto jit = CreateJit(kernelName, clear_jit, entry_point);

        FillCLKernelData(kd.kernels[0],
                         clearDispatch,
                         params.engineInfo,
                         kernelName,
                         jit,
                         entry_point,
                         EXE_MODE_DEFAULT,
                         false,  // weights
                         false,  // bias
                         3,      // number_of_inputs
                         0,      // fused prims
                         1);     // number_of_outputs
    }

    // Kernel 1: fused softmax + scatter (ITER=1)
    {
        auto scatterDispatch = SetDefault(orgParams);
        auto entry_point = GetEntryPoint(kernelName, orgParams.layerID, params, 1);
        auto scatter_jit = GetJitConstants(orgParams);
        scatter_jit.AddConstant(MakeJitConstant("ITER", 1));
        auto jit = CreateJit(kernelName, scatter_jit, entry_point);

        FillCLKernelData(kd.kernels[1],
                         scatterDispatch,
                         params.engineInfo,
                         kernelName,
                         jit,
                         entry_point,
                         EXE_MODE_DEFAULT,
                         false,  // weights
                         false,  // bias
                         3,      // number_of_inputs
                         0,      // fused prims
                         1);     // number_of_outputs
    }

    return {kd};
}

}  // namespace kernel_selector
