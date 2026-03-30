// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "kernel_base_opencl.h"

namespace kernel_selector {

/// @brief Parameters for VoxelizeMean kernel
struct voxelize_mean_params : public base_params {
    voxelize_mean_params() : base_params(KernelType::VOXELIZE_MEAN) {}
};

/// @brief Base class for VoxelizeMean OpenCL kernels
class VoxelizeMeanKernelBase : public KernelBaseOpenCL {
public:
    using KernelBaseOpenCL::KernelBaseOpenCL;
    virtual ~VoxelizeMeanKernelBase() {}

    struct DispatchData : public CommonDispatchData {};

protected:
    bool Validate(const Params&) const override;
    virtual JitConstants GetJitConstants(const voxelize_mean_params& params) const;
    virtual DispatchData SetDefault(const voxelize_mean_params& params) const;
    KernelsData GetCommonKernelsData(const Params& params) const;
    void GetUpdateDispatchDataFunc(KernelData& kd) const override;
};

}  // namespace kernel_selector
