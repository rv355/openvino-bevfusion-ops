// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once
#include "primitive.hpp"

namespace cldnn {

/// @brief BEV Pool (v1) primitive for BEVFusion 3D object detection.
/// @details Fused softmax + scatter BEV pooling using geometry-based grid lookup.
/// Per-point parallelism with float CAS atomics. Proven approach from the
/// OpenCL extension implementation.
struct bev_pool : public primitive_base<bev_pool> {
    CLDNN_DECLARE_PRIMITIVE(bev_pool)

    bev_pool() : primitive_base("", {}) {}

    /// @brief Constructs bev_pool primitive.
    /// @param id Primitive id
    /// @param depth_logits Depth logits [N_cams, D, fH, fW] (pre-softmax)
    /// @param context_feats Context features [N_cams, C, fH, fW] (NCHW)
    /// @param geometry 3D world coordinates [N_cams*D*fH*fW, 3]
    bev_pool(const primitive_id& id,
             const input_info& depth_logits,
             const input_info& context_feats,
             const input_info& geometry,
             int64_t channels,
             int64_t num_cams,
             int64_t depth_bins,
             int64_t feat_h,
             int64_t feat_w,
             int64_t nx,
             int64_t ny,
             int64_t nz = 1)
        : primitive_base(id, {depth_logits, context_feats, geometry}),
          channels(channels),
          num_cams(num_cams),
          depth_bins(depth_bins),
          feat_h(feat_h),
          feat_w(feat_w),
          nx(nx),
          ny(ny),
          nz(nz) {}

    int64_t channels{80};
    int64_t num_cams{6};
    int64_t depth_bins{118};
    int64_t feat_h{32};
    int64_t feat_w{88};
    int64_t nx{360};
    int64_t ny{360};
    int64_t nz{1};

    size_t hash() const override {
        size_t seed = primitive::hash();
        seed = hash_combine(seed, channels);
        seed = hash_combine(seed, num_cams);
        seed = hash_combine(seed, depth_bins);
        seed = hash_combine(seed, feat_h);
        seed = hash_combine(seed, feat_w);
        seed = hash_combine(seed, nx);
        seed = hash_combine(seed, ny);
        seed = hash_combine(seed, nz);
        return seed;
    }

    bool operator==(const primitive& rhs) const override {
        if (!compare_common_params(rhs))
            return false;
        auto rhs_casted = downcast<const bev_pool>(rhs);
        return channels == rhs_casted.channels &&
               num_cams == rhs_casted.num_cams &&
               depth_bins == rhs_casted.depth_bins &&
               feat_h == rhs_casted.feat_h &&
               feat_w == rhs_casted.feat_w &&
               nx == rhs_casted.nx &&
               ny == rhs_casted.ny &&
               nz == rhs_casted.nz;
    }

    void save(BinaryOutputBuffer& ob) const override {
        primitive_base<bev_pool>::save(ob);
        ob << channels;
        ob << num_cams;
        ob << depth_bins;
        ob << feat_h;
        ob << feat_w;
        ob << nx;
        ob << ny;
        ob << nz;
    }

    void load(BinaryInputBuffer& ib) override {
        primitive_base<bev_pool>::load(ib);
        ib >> channels;
        ib >> num_cams;
        ib >> depth_bins;
        ib >> feat_h;
        ib >> feat_w;
        ib >> nx;
        ib >> ny;
        ib >> nz;
    }
};

}  // namespace cldnn
