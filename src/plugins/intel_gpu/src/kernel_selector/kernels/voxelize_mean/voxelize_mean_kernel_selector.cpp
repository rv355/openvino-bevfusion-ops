// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "voxelize_mean_kernel_selector.h"
#include "voxelize_mean_kernel_ref.h"

namespace kernel_selector {

voxelize_mean_kernel_selector::voxelize_mean_kernel_selector() {
    Attach<VoxelizeMeanKernelRef>();
}

KernelsData voxelize_mean_kernel_selector::GetBestKernels(const Params& params) const {
    return GetNaiveBestKernel(params, KernelType::VOXELIZE_MEAN);
}

}  // namespace kernel_selector
