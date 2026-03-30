// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "voxelize_scatter_kernel_base.h"
#include "kernel_selector_utils.h"

namespace kernel_selector {

bool VoxelizeScatterKernelBase::Validate(const Params& p) const {
    if (!KernelBaseOpenCL::Validate(p))
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    return true;
}

JitConstants VoxelizeScatterKernelBase::GetJitConstants(const voxelize_scatter_params& params) const {
    JitConstants jit = MakeBaseParamsJitConstants(params);
    return jit;
}

VoxelizeScatterKernelBase::DispatchData VoxelizeScatterKernelBase::SetDefault(const voxelize_scatter_params& params) const {
    DispatchData dispatchData;

    // Single work-group: GWS = LWS = 1024 (critical for barrier-based zeroing)
    dispatchData.gws = {1024, 1, 1};
    dispatchData.lws = {1024, 1, 1};

    return dispatchData;
}

void VoxelizeScatterKernelBase::GetUpdateDispatchDataFunc(KernelData& kd) const {
    kd.update_dispatch_data_func = [this](const Params& params, KernelData& kd) {
        const auto& prim_params = static_cast<const voxelize_scatter_params&>(params);
        auto dispatchData = SetDefault(prim_params);
        OPENVINO_ASSERT(kd.kernels.size() == 1, "[GPU] Invalid kernels size for update dispatch data func");
        kd.kernels[0].params.workGroups.global = dispatchData.gws;
        kd.kernels[0].params.workGroups.local = dispatchData.lws;
        kd.kernels[0].skip_execution = KernelData::SkipKernelExecution(prim_params);
    };
}

KernelsData VoxelizeScatterKernelBase::GetCommonKernelsData(const Params& params) const {
    assert(params.GetType() == KernelType::VOXELIZE_SCATTER);

    if (!Validate(params))
        return {};

    const voxelize_scatter_params& orgParams = static_cast<const voxelize_scatter_params&>(params);
    auto dispatchData = SetDefault(orgParams);

    KernelData kd = KernelData::Default<voxelize_scatter_params>(params);

    auto cldnn_jit = GetJitConstants(orgParams);
    auto entry_point = GetEntryPoint(kernelName, orgParams.layerID, params);
    auto jit = CreateJit(kernelName, cldnn_jit, entry_point);

    GetUpdateDispatchDataFunc(kd);

    auto& kernel = kd.kernels[0];
    // 2 inputs: points, num_points
    FillCLKernelData(kernel,
                     dispatchData,
                     params.engineInfo,
                     kernelName,
                     jit,
                     entry_point,
                     EXE_MODE_DEFAULT,
                     false,  // weights
                     false,  // bias
                     2,      // number_of_inputs
                     0,      // fused prims
                     1);     // number_of_outputs

    return {kd};
}

}  // namespace kernel_selector
