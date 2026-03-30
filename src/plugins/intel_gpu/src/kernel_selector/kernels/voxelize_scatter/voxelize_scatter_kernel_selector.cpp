// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "voxelize_scatter_kernel_selector.h"
#include "voxelize_scatter_kernel_ref.h"

namespace kernel_selector {

voxelize_scatter_kernel_selector::voxelize_scatter_kernel_selector() {
    Attach<VoxelizeScatterKernelRef>();
}

KernelsData voxelize_scatter_kernel_selector::GetBestKernels(const Params& params) const {
    return GetNaiveBestKernel(params, KernelType::VOXELIZE_SCATTER);
}

}  // namespace kernel_selector
