// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "kernel_base_opencl.h"

namespace kernel_selector {

/// @brief Parameters for VoxelizeScatter kernel
struct voxelize_scatter_params : public base_params {
    voxelize_scatter_params() : base_params(KernelType::VOXELIZE_SCATTER) {}
};

/// @brief Base class for VoxelizeScatter OpenCL kernels
class VoxelizeScatterKernelBase : public KernelBaseOpenCL {
public:
    using KernelBaseOpenCL::KernelBaseOpenCL;
    virtual ~VoxelizeScatterKernelBase() {}

    struct DispatchData : public CommonDispatchData {};

protected:
    bool Validate(const Params&) const override;
    virtual JitConstants GetJitConstants(const voxelize_scatter_params& params) const;
    virtual DispatchData SetDefault(const voxelize_scatter_params& params) const;
    KernelsData GetCommonKernelsData(const Params& params) const;
    void GetUpdateDispatchDataFunc(KernelData& kd) const override;
};

}  // namespace kernel_selector
