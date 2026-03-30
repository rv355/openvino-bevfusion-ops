// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "bev_pool_v2_kernel_base.h"

namespace kernel_selector {

class BEVPoolV2KernelRef : public BEVPoolV2KernelBase {
public:
    using Parent = BEVPoolV2KernelBase;
    BEVPoolV2KernelRef() : BEVPoolV2KernelBase("bev_pool_v2_gpu_ref") {}
    virtual ~BEVPoolV2KernelRef() {}

    KernelsData GetKernelsData(const Params& params) const override;
    KernelsPriority GetKernelsPriority(const Params& params) const override;
    ParamsKey GetSupportedKey() const override;
};

}  // namespace kernel_selector
