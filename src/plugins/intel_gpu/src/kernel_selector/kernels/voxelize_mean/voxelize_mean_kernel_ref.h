// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "voxelize_mean_kernel_base.h"

namespace kernel_selector {

class VoxelizeMeanKernelRef : public VoxelizeMeanKernelBase {
public:
    using Parent = VoxelizeMeanKernelBase;
    VoxelizeMeanKernelRef() : VoxelizeMeanKernelBase("voxelize_mean_gpu_ref") {}
    virtual ~VoxelizeMeanKernelRef() {}

    KernelsData GetKernelsData(const Params& params) const override;
    KernelsPriority GetKernelsPriority(const Params& params) const override;
    ParamsKey GetSupportedKey() const override;
};

}  // namespace kernel_selector
