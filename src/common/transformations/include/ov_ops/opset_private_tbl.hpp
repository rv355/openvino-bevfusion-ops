// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#ifndef _OPENVINO_OP_REG
#    warning "_OPENVINO_OP_REG not defined"
#    define _OPENVINO_OP_REG(x, y)
#endif

_OPENVINO_OP_REG(AUGRUCell, ov::op::internal)
_OPENVINO_OP_REG(AUGRUSequence, ov::op::internal)
_OPENVINO_OP_REG(RMS, ov::op::internal)
_OPENVINO_OP_REG(BEVPoolV2, ov::op::internal)
_OPENVINO_OP_REG(BEVPoolV2Precompute, ov::op::internal)
_OPENVINO_OP_REG(BEVPool, ov::op::internal)
_OPENVINO_OP_REG(VoxelizeScatter, ov::op::internal)
_OPENVINO_OP_REG(VoxelizeMean, ov::op::internal)
_OPENVINO_OP_REG(SparseEncoder, ov::op::internal)
