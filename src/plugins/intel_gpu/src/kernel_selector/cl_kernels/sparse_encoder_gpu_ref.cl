// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Stub kernel for SparseEncoder primitive.
// The real execution happens in sparse_encoder_impl::execute_impl()
// which manages the full 21-layer sparse convolution pipeline internally.
// This stub satisfies the kernel selector compilation requirement.

#include "include/batch_headers/common.cl"

KERNEL(sparse_encoder_gpu_ref)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global INPUT0_TYPE* features,
    const __global INPUT1_TYPE* coordinates,
    const __global INPUT2_TYPE* num_voxels,
    const __global INPUT3_TYPE* params,
    __global OUTPUT_TYPE* output
) {
    // Stub: real execution is in C++ execute_impl override
}
