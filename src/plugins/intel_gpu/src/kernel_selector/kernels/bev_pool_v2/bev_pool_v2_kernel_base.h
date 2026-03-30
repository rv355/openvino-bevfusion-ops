// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "kernel_base_opencl.h"

namespace kernel_selector {

/// @brief Parameters for the BEV Pool v2 kernel
struct bev_pool_v2_params : public base_params {
    bev_pool_v2_params() : base_params(KernelType::BEV_POOL_V2) {}

    int64_t channels{80};
    int64_t n_intervals{0};
    int64_t bev_h{180};
    int64_t bev_w{180};
    int64_t bev_z{1};
};

/// @brief Base class for BEV Pool v2 OpenCL kernels
class BEVPoolV2KernelBase : public KernelBaseOpenCL {
public:
    using KernelBaseOpenCL::KernelBaseOpenCL;
    virtual ~BEVPoolV2KernelBase() {}

    struct DispatchData : public CommonDispatchData {};

protected:
    bool Validate(const Params&) const override;
    virtual JitConstants GetJitConstants(const bev_pool_v2_params& params) const;
    virtual DispatchData SetDefault(const bev_pool_v2_params& params) const;
    KernelsData GetCommonKernelsData(const Params& params) const;
    void GetUpdateDispatchDataFunc(KernelData& kd) const override;
};

}  // namespace kernel_selector
