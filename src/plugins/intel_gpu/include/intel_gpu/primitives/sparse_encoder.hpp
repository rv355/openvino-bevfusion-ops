// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once
#include "primitive.hpp"

namespace cldnn {

/// @brief SparseEncoder primitive for BEVFusion 3D object detection.
/// @details Runs the full sparse 3D convolution encoder:
///   conv_input(5→16) → 4 encoder stages → conv_out → sparse-to-BEV scatter.
///   21 conv layers total, with hash tables and neighbor maps for sparse convolution.
///   Produces dense BEV features [1, 256, 180, 180] from sparse voxels.
struct sparse_encoder : public primitive_base<sparse_encoder> {
    CLDNN_DECLARE_PRIMITIVE(sparse_encoder)

    sparse_encoder() : primitive_base("", {}) {}

    /// @brief Constructs sparse_encoder primitive.
    /// @param id Primitive id
    /// @param features Voxel features [max_voxels, 5]
    /// @param coordinates Voxel coordinates [max_voxels, 4]
    /// @param num_voxels Actual voxel count [1]
    /// @param params Packed weights + BN params [param_count]
    sparse_encoder(const primitive_id& id,
                   const input_info& features,
                   const input_info& coordinates,
                   const input_info& num_voxels,
                   const input_info& params,
                   int64_t max_voxels,
                   int64_t param_count)
        : primitive_base(id, {features, coordinates, num_voxels, params}),
          max_voxels(max_voxels),
          param_count(param_count) {}

    int64_t max_voxels{60000};
    int64_t param_count{2694352};

    size_t hash() const override {
        size_t seed = primitive::hash();
        seed = hash_combine(seed, max_voxels);
        seed = hash_combine(seed, param_count);
        return seed;
    }

    bool operator==(const primitive& rhs) const override {
        if (!compare_common_params(rhs))
            return false;
        auto rhs_casted = downcast<const sparse_encoder>(rhs);
        return max_voxels == rhs_casted.max_voxels &&
               param_count == rhs_casted.param_count;
    }

    void save(BinaryOutputBuffer& ob) const override {
        primitive_base<sparse_encoder>::save(ob);
        ob << max_voxels;
        ob << param_count;
    }

    void load(BinaryInputBuffer& ib) override {
        primitive_base<sparse_encoder>::load(ib);
        ib >> max_voxels;
        ib >> param_count;
    }
};

}  // namespace cldnn
