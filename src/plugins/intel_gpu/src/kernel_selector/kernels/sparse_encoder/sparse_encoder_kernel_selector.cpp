// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "sparse_encoder_kernel_selector.h"
#include "sparse_encoder_kernel_ref.h"

namespace kernel_selector {

sparse_encoder_kernel_selector::sparse_encoder_kernel_selector() {
    Attach<SparseEncoderKernelRef>();
}

KernelsData sparse_encoder_kernel_selector::GetBestKernels(const Params& params) const {
    return GetNaiveBestKernel(params, KernelType::SPARSE_ENCODER);
}

}  // namespace kernel_selector
