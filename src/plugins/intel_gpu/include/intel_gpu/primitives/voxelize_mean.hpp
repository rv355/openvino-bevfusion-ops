// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once
#include "primitive.hpp"

namespace cldnn {

/// @brief VoxelizeMean primitive — converts int32 fixed-point hash table to float32 mean features
/// @details Scans hash table from VoxelizeScatter, compacts valid entries into output rows
/// with mean features and voxel coordinates. Single work-group with barrier.
struct voxelize_mean : public primitive_base<voxelize_mean> {
    CLDNN_DECLARE_PRIMITIVE(voxelize_mean)

    voxelize_mean() : primitive_base("", {}) {}

    /// @brief Constructs voxelize_mean primitive.
    /// @param id Primitive id
    /// @param workspace Hash table workspace from VoxelizeScatter [WORKSPACE_SIZE] i32
    voxelize_mean(const primitive_id& id,
                  const input_info& workspace)
        : primitive_base(id, {workspace}) {}

    size_t hash() const override {
        return primitive::hash();
    }

    bool operator==(const primitive& rhs) const override {
        return compare_common_params(rhs);
    }

    void save(BinaryOutputBuffer& ob) const override {
        primitive_base<voxelize_mean>::save(ob);
    }

    void load(BinaryInputBuffer& ib) override {
        primitive_base<voxelize_mean>::load(ib);
    }
};

}  // namespace cldnn
