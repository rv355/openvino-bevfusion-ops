// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once
#include "primitive.hpp"

namespace cldnn {

/// @brief VoxelizeScatter primitive — GPU hash-table insert + int32 atomic feature accumulation
/// @details Takes padded LiDAR points and voxelizes them into a hash table workspace.
/// Uses single work-group with barrier for workspace zeroing + atomic scatter.
struct voxelize_scatter : public primitive_base<voxelize_scatter> {
    CLDNN_DECLARE_PRIMITIVE(voxelize_scatter)

    voxelize_scatter() : primitive_base("", {}) {}

    /// @brief Constructs voxelize_scatter primitive.
    /// @param id Primitive id
    /// @param points Points input [MAX_POINTS, 5] f32
    /// @param num_points Actual point count [1] i32
    voxelize_scatter(const primitive_id& id,
                     const input_info& points,
                     const input_info& num_points)
        : primitive_base(id, {points, num_points}) {}

    size_t hash() const override {
        return primitive::hash();
    }

    bool operator==(const primitive& rhs) const override {
        return compare_common_params(rhs);
    }

    void save(BinaryOutputBuffer& ob) const override {
        primitive_base<voxelize_scatter>::save(ob);
    }

    void load(BinaryInputBuffer& ib) override {
        primitive_base<voxelize_scatter>::load(ib);
    }
};

}  // namespace cldnn
