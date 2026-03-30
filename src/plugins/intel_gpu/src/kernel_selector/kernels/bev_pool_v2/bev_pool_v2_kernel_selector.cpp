// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "bev_pool_v2_kernel_selector.h"
#include "bev_pool_v2_kernel_ref.h"

namespace kernel_selector {

bev_pool_v2_kernel_selector::bev_pool_v2_kernel_selector() {
    Attach<BEVPoolV2KernelRef>();
}

KernelsData bev_pool_v2_kernel_selector::GetBestKernels(const Params& params) const {
    return GetNaiveBestKernel(params, KernelType::BEV_POOL_V2);
}

}  // namespace kernel_selector
