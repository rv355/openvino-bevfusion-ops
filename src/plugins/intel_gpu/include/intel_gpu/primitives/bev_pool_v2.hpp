// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once
#include "primitive.hpp"

namespace cldnn {

/// @brief BEV Pool v2 primitive for BEVFusion 3D object detection.
/// @details Performs gather-scatter BEV pooling using precomputed index tables.
/// Reference: Huang et al., "BEVPoolv2", arXiv:2211.17111
struct bev_pool_v2 : public primitive_base<bev_pool_v2> {
    CLDNN_DECLARE_PRIMITIVE(bev_pool_v2)

    bev_pool_v2() : primitive_base("", {}) {}

    /// @brief Constructs bev_pool_v2 primitive.
    /// @param id Primitive id
    /// @param depth Depth probabilities [B, N, D, H, W]
    /// @param feat Context features [B, N, H, W, C]
    /// @param ranks_depth Index into flattened depth [n_valid]
    /// @param ranks_feat Index into flattened feat [n_valid]
    /// @param ranks_bev Index into flattened output [n_valid]
    /// @param interval_starts Start offset per BEV cell [n_intervals]
    /// @param interval_lengths Points per BEV cell [n_intervals]
    /// @param channels Number of feature channels (C)
    /// @param n_intervals Number of BEV cell intervals
    /// @param bev_h BEV grid height
    /// @param bev_w BEV grid width
    /// @param bev_z BEV grid depth (Z slices)
    bev_pool_v2(const primitive_id& id,
                const input_info& depth,
                const input_info& feat,
                const input_info& ranks_depth,
                const input_info& ranks_feat,
                const input_info& ranks_bev,
                const input_info& interval_starts,
                const input_info& interval_lengths,
                int64_t channels,
                int64_t n_intervals,
                int64_t bev_h,
                int64_t bev_w,
                int64_t bev_z = 1)
        : primitive_base(id, {depth, feat, ranks_depth, ranks_feat, ranks_bev, interval_starts, interval_lengths}),
          channels(channels),
          n_intervals(n_intervals),
          bev_h(bev_h),
          bev_w(bev_w),
          bev_z(bev_z) {}

    int64_t channels{80};
    int64_t n_intervals{0};
    int64_t bev_h{180};
    int64_t bev_w{180};
    int64_t bev_z{1};

    size_t hash() const override {
        size_t seed = primitive::hash();
        seed = hash_combine(seed, channels);
        seed = hash_combine(seed, n_intervals);
        seed = hash_combine(seed, bev_h);
        seed = hash_combine(seed, bev_w);
        seed = hash_combine(seed, bev_z);
        return seed;
    }

    bool operator==(const primitive& rhs) const override {
        if (!compare_common_params(rhs))
            return false;
        auto rhs_casted = downcast<const bev_pool_v2>(rhs);
        return channels == rhs_casted.channels &&
               n_intervals == rhs_casted.n_intervals &&
               bev_h == rhs_casted.bev_h &&
               bev_w == rhs_casted.bev_w &&
               bev_z == rhs_casted.bev_z;
    }

    void save(BinaryOutputBuffer& ob) const override {
        primitive_base<bev_pool_v2>::save(ob);
        ob << channels;
        ob << n_intervals;
        ob << bev_h;
        ob << bev_w;
        ob << bev_z;
    }

    void load(BinaryInputBuffer& ib) override {
        primitive_base<bev_pool_v2>::load(ib);
        ib >> channels;
        ib >> n_intervals;
        ib >> bev_h;
        ib >> bev_w;
        ib >> bev_z;
    }
};

}  // namespace cldnn
