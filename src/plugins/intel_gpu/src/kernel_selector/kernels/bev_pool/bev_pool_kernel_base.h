// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "kernel_base_opencl.h"

namespace kernel_selector {

/// @brief Parameters for the BEV Pool (v1 fused) kernel
struct bev_pool_params : public base_params {
    bev_pool_params() : base_params(KernelType::BEV_POOL) {}

    int64_t channels{80};
    int64_t num_cams{6};
    int64_t depth_bins{118};
    int64_t feat_h{32};
    int64_t feat_w{88};
    int64_t nx{360};
    int64_t ny{360};
    int64_t nz{1};
};

/// @brief Base class for BEV Pool OpenCL kernels
class BEVPoolKernelBase : public KernelBaseOpenCL {
public:
    using KernelBaseOpenCL::KernelBaseOpenCL;
    virtual ~BEVPoolKernelBase() {}

    struct DispatchData : public CommonDispatchData {};

protected:
    bool Validate(const Params&) const override;
    virtual JitConstants GetJitConstants(const bev_pool_params& params) const;
    virtual DispatchData SetDefault(const bev_pool_params& params) const;
    virtual DispatchData SetDefaultClear(const bev_pool_params& params) const;
    KernelsData GetCommonKernelsData(const Params& params) const;
    void GetUpdateDispatchDataFunc(KernelData& kd) const override;
};

}  // namespace kernel_selector
