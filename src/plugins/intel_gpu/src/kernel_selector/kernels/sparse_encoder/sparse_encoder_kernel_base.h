// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "kernel_base_opencl.h"

namespace kernel_selector {

/// @brief Parameters for the SparseEncoder kernel
struct sparse_encoder_params : public base_params {
    sparse_encoder_params() : base_params(KernelType::SPARSE_ENCODER) {}

    int64_t max_voxels{60000};
    int64_t param_count{2694352};
};

/// @brief Base class for SparseEncoder OpenCL kernels
class SparseEncoderKernelBase : public KernelBaseOpenCL {
public:
    using KernelBaseOpenCL::KernelBaseOpenCL;
    virtual ~SparseEncoderKernelBase() {}

    struct DispatchData : public CommonDispatchData {};

protected:
    bool Validate(const Params&) const override;
    virtual JitConstants GetJitConstants(const sparse_encoder_params& params) const;
    virtual DispatchData SetDefault(const sparse_encoder_params& params) const;
    KernelsData GetCommonKernelsData(const Params& params) const;
    void GetUpdateDispatchDataFunc(KernelData& kd) const override;
};

}  // namespace kernel_selector
