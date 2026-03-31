// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "kernel_selector.h"

namespace kernel_selector {

class sparse_encoder_kernel_selector : public kernel_selector_base {
public:
    static sparse_encoder_kernel_selector& Instance() {
        static sparse_encoder_kernel_selector instance_;
        return instance_;
    }

    sparse_encoder_kernel_selector();
    virtual ~sparse_encoder_kernel_selector() {}

    KernelsData GetBestKernels(const Params& params) const override;
};

}  // namespace kernel_selector
