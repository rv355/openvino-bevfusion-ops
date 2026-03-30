// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "bev_pool_kernel_base.h"

namespace kernel_selector {

class BEVPoolKernelRef : public BEVPoolKernelBase {
public:
    using Parent = BEVPoolKernelBase;
    BEVPoolKernelRef() : BEVPoolKernelBase("bev_pool_fused_gpu_ref") {}
    virtual ~BEVPoolKernelRef() {}

    KernelsData GetKernelsData(const Params& params) const override;
    KernelsPriority GetKernelsPriority(const Params& params) const override;
    ParamsKey GetSupportedKey() const override;
};

}  // namespace kernel_selector
