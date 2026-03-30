# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

ov_add_frontend(NAME ir
                FILEDESCRIPTION "FrontEnd to load OpenVINO IR file format"
                LINK_LIBRARIES openvino::pugixml
                               openvino::core::dev
                               openvino::xml_util)

# Allow IR frontend to deserialize ie_internal_opset ops natively.
# The op symbols live in libopenvino (via openvino_transformations_obj),
# so we only need the header include path here — no extra link dep.
target_include_directories(openvino_ir_frontend PRIVATE
    "${OpenVINO_SOURCE_DIR}/src/common/transformations/include")

ov_build_target_faster(openvino_ir_frontend PCH)
