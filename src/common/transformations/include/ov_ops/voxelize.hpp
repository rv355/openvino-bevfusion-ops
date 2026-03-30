// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/op/op.hpp"
#include "transformations_visibility.hpp"

namespace ov {
namespace op {
namespace internal {

// ── Constants (BEVFusion defaults) ───────────────────────────────────────────
static constexpr int64_t VOXEL_MAX_POINTS   = 70000;
static constexpr int64_t VOXEL_MAX_VOXELS   = 60000;
static constexpr int64_t VOXEL_MAX_PTS_PER  = 10;
static constexpr int64_t VOXEL_NUM_FEATURES = 5;
static constexpr int64_t VOXEL_HASH_SIZE    = 131072;   // 2^17
static constexpr int64_t VOXEL_FP_SCALE     = 4096;
static constexpr int64_t VOXEL_ENTRY_STRIDE = 11;       // key, feat*5, count, batch, x, y, z
static constexpr int64_t VOXEL_HT_OFFSET    = 1;
static constexpr int64_t VOXEL_WORKSPACE_SIZE = 1 + VOXEL_HASH_SIZE * VOXEL_ENTRY_STRIDE;  // 1441793


/// \brief VoxelizeScatter — GPU hash-table insert + int32 atomic feature accumulation.
///
/// Takes raw LiDAR points, voxelizes them into a hash table with fixed-point
/// feature accumulation and coordinate storage.
///
/// Inputs:
///   0: points      [MAX_POINTS, 5]  f32 — padded LiDAR points
///   1: num_points  [1]              i32 — actual point count
///
/// Output:
///   0: workspace   [WORKSPACE_SIZE]  i32 — packed hash table + voxel data
///
class TRANSFORMATIONS_API VoxelizeScatter : public ov::op::Op {
public:
    OPENVINO_OP("VoxelizeScatter", "ie_internal_opset");

    VoxelizeScatter() = default;
    VoxelizeScatter(const Output<Node>& points, const Output<Node>& num_points);

    bool visit_attributes(ov::AttributeVisitor& visitor) override;
    void validate_and_infer_types() override;
    std::shared_ptr<Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override;

    bool evaluate(ov::TensorVector& outputs, const ov::TensorVector& inputs) const override;
    bool has_evaluate() const override;
};


/// \brief VoxelizeMean — Converts int32 fixed-point hash table to float32 mean features.
///
/// Scans the hash table produced by VoxelizeScatter and compacts valid entries
/// into output rows with mean features and voxel coordinates.
///
/// Inputs:
///   0: workspace   [WORKSPACE_SIZE]  i32
///
/// Output:
///   0: result      [MAX_VOXELS + 1, 9]  f32
///      Row 0:   [num_voxels, 0, ..., 0]
///      Row 1+:  [feat0..feat4, batch, coord_x, coord_y, coord_z]
///
class TRANSFORMATIONS_API VoxelizeMean : public ov::op::Op {
public:
    OPENVINO_OP("VoxelizeMean", "ie_internal_opset");

    VoxelizeMean() = default;
    VoxelizeMean(const Output<Node>& workspace);

    bool visit_attributes(ov::AttributeVisitor& visitor) override;
    void validate_and_infer_types() override;
    std::shared_ptr<Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override;

    bool evaluate(ov::TensorVector& outputs, const ov::TensorVector& inputs) const override;
    bool has_evaluate() const override;
};

}  // namespace internal
}  // namespace op
}  // namespace ov
