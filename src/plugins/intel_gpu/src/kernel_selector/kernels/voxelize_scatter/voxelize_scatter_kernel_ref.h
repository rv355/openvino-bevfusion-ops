// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "voxelize_scatter_kernel_base.h"

namespace kernel_selector {

class VoxelizeScatterKernelRef : public VoxelizeScatterKernelBase {
public:
    using Parent = VoxelizeScatterKernelBase;
    VoxelizeScatterKernelRef() : VoxelizeScatterKernelBase("voxelize_scatter_gpu_ref") {}
    virtual ~VoxelizeScatterKernelRef() {}

    KernelsData GetKernelsData(const Params& params) const override;
    KernelsPriority GetKernelsPriority(const Params& params) const override;
    ParamsKey GetSupportedKey() const override;
};

}  // namespace kernel_selector
