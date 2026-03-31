// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "sparse_encoder_kernel_base.h"

namespace kernel_selector {

class SparseEncoderKernelRef : public SparseEncoderKernelBase {
public:
    using Parent = SparseEncoderKernelBase;
    SparseEncoderKernelRef() : SparseEncoderKernelBase("sparse_encoder_gpu_ref") {}
    virtual ~SparseEncoderKernelRef() {}

    KernelsData GetKernelsData(const Params& params) const override;
    KernelsPriority GetKernelsPriority(const Params& params) const override;
    ParamsKey GetSupportedKey() const override;
};

}  // namespace kernel_selector
