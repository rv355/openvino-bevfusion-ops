// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// SparseEncoder GPU primitive: 21-layer sparse 3D convolution encoder.
// Manages its own OpenCL kernels internally (loaded from sparse_conv.cl),
// using the OV GPU plugin's shared OpenCL context and command queue.

#include "primitive_base.hpp"
#include "sparse_encoder_inst.h"
#include "sparse_encoder/sparse_encoder_kernel_selector.h"
#include "sparse_encoder/sparse_encoder_kernel_ref.h"
#include "intel_gpu/runtime/memory.hpp"
#include "runtime/ocl/ocl_stream.hpp"
#include "runtime/ocl/ocl_memory.hpp"

#include <CL/cl.h>
#include <fstream>
#include <sstream>
#include <cstring>
#include <cmath>
#include <vector>
#include <iostream>
#include <chrono>
#include <mutex>

// ════════════════════════════════════════════════════════════════
// SparseConvEngine: self-contained sparse encoder execution engine
// Ported from openvino_extensions/sparse_encoder/sparse_encoder_op.cpp
// ════════════════════════════════════════════════════════════════

namespace {

#define SE_CL_CHECK(e) do { if ((e) != CL_SUCCESS) { \
    std::cerr << "[sparse_encoder] CL error " << (e) << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
    throw std::runtime_error("OpenCL error in sparse encoder"); } } while(0)

struct LayerDesc {
    int type;  // 0=subm, 1=residual_block_conv, 2=downsample, 3=conv_out
    int C_in, C_out, num_k;
    int kx, ky, kz, sx, sy, sz, px, py, pz;
};

static const LayerDesc LAYERS[] = {
    {0, 5,  16, 27, 3,3,3, 1,1,1, 0,0,0},   // conv_input
    {1, 16, 16, 27, 3,3,3, 1,1,1, 0,0,0},   // res0_0_c1
    {1, 16, 16, 27, 3,3,3, 1,1,1, 0,0,0},   // res0_0_c2
    {1, 16, 16, 27, 3,3,3, 1,1,1, 0,0,0},   // res0_1_c1
    {1, 16, 16, 27, 3,3,3, 1,1,1, 0,0,0},   // res0_1_c2
    {2, 16, 32, 27, 3,3,3, 2,2,2, 1,1,1},   // ds0
    {1, 32, 32, 27, 3,3,3, 1,1,1, 0,0,0},
    {1, 32, 32, 27, 3,3,3, 1,1,1, 0,0,0},
    {1, 32, 32, 27, 3,3,3, 1,1,1, 0,0,0},
    {1, 32, 32, 27, 3,3,3, 1,1,1, 0,0,0},
    {2, 32, 64, 27, 3,3,3, 2,2,2, 1,1,1},   // ds1
    {1, 64, 64, 27, 3,3,3, 1,1,1, 0,0,0},
    {1, 64, 64, 27, 3,3,3, 1,1,1, 0,0,0},
    {1, 64, 64, 27, 3,3,3, 1,1,1, 0,0,0},
    {1, 64, 64, 27, 3,3,3, 1,1,1, 0,0,0},
    {2, 64,128, 27, 3,3,3, 2,2,2, 1,1,1},   // ds2
    {1,128,128, 27, 3,3,3, 1,1,1, 0,0,0},
    {1,128,128, 27, 3,3,3, 1,1,1, 0,0,0},
    {1,128,128, 27, 3,3,3, 1,1,1, 0,0,0},
    {1,128,128, 27, 3,3,3, 1,1,1, 0,0,0},
    {3,128,128,  3, 1,1,3, 1,1,2, 0,0,0},   // conv_out
};
constexpr int NUM_LAYERS = 21;
constexpr int MAX_LEVELS = 4;

static uint16_t f32_to_f16(float f) {
    uint32_t x; std::memcpy(&x, &f, 4);
    uint16_t s = (x >> 16) & 0x8000;
    int32_t e = ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t m = x & 0x7FFFFF;
    if (e <= 0) return s;
    if (e >= 31) return s | 0x7C00;
    return s | (uint16_t)(e << 10) | (uint16_t)(m >> 13);
}

static std::vector<uint16_t> to_fp16(const float* d, int n) {
    std::vector<uint16_t> out(n);
    for (int i = 0; i < n; i++) out[i] = f32_to_f16(d[i]);
    return out;
}

// ─── Sparse Conv Engine (singleton, shared across instances) ───
struct LevelInfo { std::vector<int> coords; int N, X, Y, Z; };
struct StridedInfo { std::vector<int> out_coords; int N_out, X_out, Y_out, Z_out; };

class SparseConvEngine {
public:
    static SparseConvEngine& instance() {
        static SparseConvEngine eng;
        return eng;
    }

    void init(cl_context ctx, cl_device_id dev, cl_command_queue queue) {
        std::lock_guard<std::mutex> lock(mtx_);
        if (initialized_) return;
        ctx_ = ctx; dev_ = dev; queue_ = queue;

        // Find and compile sparse_conv.cl
        std::string src = load_cl_source();
        if (src.empty()) throw std::runtime_error("[sparse_encoder] Cannot find sparse_conv.cl");

        cl_int err;
        const char* sp = src.c_str();
        size_t sl = src.size();
        program_ = clCreateProgramWithSource(ctx_, 1, &sp, &sl, &err);
        SE_CL_CHECK(err);
        err = clBuildProgram(program_, 1, &dev_, "-cl-std=CL2.0 -cl-mad-enable -cl-fast-relaxed-math", nullptr, nullptr);
        if (err != CL_SUCCESS) {
            char log[16384]; size_t ll;
            clGetProgramBuildInfo(program_, dev_, CL_PROGRAM_BUILD_LOG, sizeof(log), log, &ll);
            throw std::runtime_error(std::string("[sparse_encoder] Build failed:\n") + log);
        }

        // Create essential kernels
        auto mk = [&](const char* name) -> cl_kernel {
            cl_kernel k = clCreateKernel(program_, name, &err);
            if (err != CL_SUCCESS) { std::cout << "[sparse_encoder] kernel " << name << " not found" << std::endl; return nullptr; }
            return k;
        };
        k_float_to_half_ = mk("float_to_half_kernel");
        k_subm_w4_ = mk("subm_conv_fp16_w4");
        k_subm_lite_resadd_ = mk("subm_conv_fp16_lite_resadd");
        k_residual_add_relu_ = mk("residual_add_relu_fp16");
        k_build_hash_ = mk("build_hash_table_compact");
        k_build_nmap_ = mk("build_neighbor_map_compact");
        k_build_strided_nmap_ = mk("build_strided_nmap");
        k_strided_conv_nmap_ = mk("strided_conv_nmap_fp16");
        k_sparse_to_bev_ = mk("sparse_to_bev_fp16");
        // Extras for auto-tuning
        k_subm_w8_ = mk("subm_conv_fp16");
        k_subm_lite_ = mk("subm_conv_fp16_lite");
        k_subm_lite8_ = mk("subm_conv_fp16_lite8");
        k_subm_fast_ = mk("subm_conv_fp16_fast");
        k_subm_lite8_resadd_ = mk("subm_conv_fp16_lite8_resadd");
        k_strided_gather_ = mk("strided_conv_gather_fp16");

        char name[256];
        clGetDeviceInfo(dev_, CL_DEVICE_NAME, sizeof(name), name, nullptr);
        std::cout << "[sparse_encoder] Native GPU primitive initialized: " << name << std::endl;
        initialized_ = true;
    }

    // ─── Execute full sparse encoder pipeline ───
    void execute(cl_mem feat_in, cl_mem coord_in, cl_mem num_vox_in,
                 cl_mem params_in, cl_mem bev_out, int max_voxels) {
        // Read N from GPU
        int N = 0;
        SE_CL_CHECK(clEnqueueReadBuffer(queue_, num_vox_in, CL_TRUE, 0, sizeof(int), &N, 0, nullptr, nullptr));
        if (N <= 0) {
            // Zero the output BEV
            float zero = 0.0f;
            size_t bev_bytes = 1 * 256 * 180 * 180 * sizeof(float);
            SE_CL_CHECK(clEnqueueFillBuffer(queue_, bev_out, &zero, sizeof(float), 0, bev_bytes, 0, nullptr, nullptr));
            SE_CL_CHECK(clFinish(queue_));
            return;
        }

        auto t_start = std::chrono::high_resolution_clock::now();

        // Upload weights once
        upload_weights(params_in);

        // Allocate/resize work buffers
        int cur_N = N, cur_C = 5;
        size_t max_fp16 = (size_t)N * 128 * sizeof(uint16_t);
        ensure_buf(feat_a_, feat_a_sz_, max_fp16);
        ensure_buf(feat_b_, feat_b_sz_, max_fp16);
        ensure_buf(temp_f32_, temp_f32_sz_, (size_t)N * cur_C * sizeof(float));

        // Copy features from OV input → temp, then f32→f16
        SE_CL_CHECK(clEnqueueCopyBuffer(queue_, feat_in, temp_f32_, 0, 0,
                                        (size_t)N * cur_C * sizeof(float), 0, nullptr, nullptr));
        gpu_f32_to_f16(temp_f32_, feat_a_, N * cur_C);

        // Upload level-0 coords and build neighbor map
        size_t cb = (size_t)N * 4 * sizeof(int);
        ensure_buf(level_coords_[0], level_coords_sz_[0], cb);
        SE_CL_CHECK(clEnqueueCopyBuffer(queue_, coord_in, level_coords_[0], 0, 0, cb, 0, nullptr, nullptr));
        size_t nb = (size_t)N * 27 * sizeof(int);
        ensure_buf(level_nmap_[0], level_nmap_sz_[0], nb);
        gpu_build_nmap(level_coords_[0], level_nmap_[0], N, 1440, 1440, 41);

        nmap_buf_ = level_nmap_[0];
        cl_mem cur_feat = feat_a_, alt_feat = feat_b_;

        // Layer 0: conv_input 5→16
        run_subm_conv(cur_feat, alt_feat, cur_N, cur_C, 16, 1, 0);
        std::swap(cur_feat, alt_feat);
        cur_C = 16;
        SE_CL_CHECK(clFlush(queue_));

        // Precompute strided conv output coords on CPU
        // Read level-0 coords from GPU for CPU precomputation
        std::vector<int> host_coords(N * 4);
        SE_CL_CHECK(clEnqueueReadBuffer(queue_, level_coords_[0], CL_TRUE, 0,
                                        N * 4 * sizeof(int), host_coords.data(), 0, nullptr, nullptr));

        LevelInfo levels[4];
        levels[0] = {host_coords, N, 1440, 1440, 41};

        StridedInfo strided[4];
        // Precompute all strided conv output coords
        precompute_strided_coords(levels, strided);

        // Process layers 1..20
        int li = 1, cur_level = 0, strided_idx = 0;
        while (li < NUM_LAYERS) {
            const auto& L = LAYERS[li];
            if (L.type == 1) {
                // Residual block (2 convs)
                int Cin = L.C_in, Cout = LAYERS[li+1].C_out;
                size_t id_bytes = (size_t)cur_N * Cin * sizeof(uint16_t);
                ensure_buf(identity_, identity_sz_, id_bytes);

                // Conv1: cur→alt (with ReLU)
                run_subm_conv(cur_feat, alt_feat, cur_N, Cin, L.C_out, 1, li);

                // Conv2+resadd: alt→cur (identity=cur)
                if (k_subm_lite_resadd_ && Cout >= 32) {
                    dispatch_resadd(k_subm_lite_resadd_, alt_feat, cur_feat, cur_feat,
                                    cur_N, LAYERS[li+1].C_in, Cout, li+1, 4);
                } else {
                    run_subm_conv(alt_feat, identity_, cur_N, LAYERS[li+1].C_in, Cout, 0, li+1);
                    int total = cur_N * Cout;
                    SE_CL_CHECK(clSetKernelArg(k_residual_add_relu_, 0, sizeof(cl_mem), &identity_));
                    SE_CL_CHECK(clSetKernelArg(k_residual_add_relu_, 1, sizeof(cl_mem), &cur_feat));
                    SE_CL_CHECK(clSetKernelArg(k_residual_add_relu_, 2, sizeof(cl_mem), &cur_feat));
                    SE_CL_CHECK(clSetKernelArg(k_residual_add_relu_, 3, sizeof(int), &total));
                    size_t gws = (size_t)total;
                    SE_CL_CHECK(clEnqueueNDRangeKernel(queue_, k_residual_add_relu_, 1, nullptr, &gws, nullptr, 0, nullptr, nullptr));
                }
                cur_C = Cout;
                li += 2;
            }
            else if (L.type == 2 || L.type == 3) {
                // Strided conv
                auto& sp = strided[strided_idx];
                int Cin = L.C_in, Cout = L.C_out;
                int input_table_mask = last_table_mask_;
                int X_in = levels[cur_level].X, Y_in = levels[cur_level].Y, Z_in = levels[cur_level].Z;

                // Upload output coords
                size_t out_cb = (size_t)sp.N_out * 4 * sizeof(int);
                cl_mem out_coords_buf;
                if (L.type != 3 && cur_level + 1 < MAX_LEVELS) {
                    ensure_buf(level_coords_[cur_level+1], level_coords_sz_[cur_level+1], out_cb);
                    SE_CL_CHECK(clEnqueueWriteBuffer(queue_, level_coords_[cur_level+1], CL_FALSE, 0,
                                                     out_cb, sp.out_coords.data(), 0, nullptr, nullptr));
                    out_coords_buf = level_coords_[cur_level+1];
                } else {
                    ensure_buf(strided_hash_, strided_hash_sz_, out_cb);
                    SE_CL_CHECK(clEnqueueWriteBuffer(queue_, strided_hash_, CL_FALSE, 0,
                                                     out_cb, sp.out_coords.data(), 0, nullptr, nullptr));
                    out_coords_buf = strided_hash_;
                }

                // Output feature buffer
                size_t out_fp16b = (size_t)sp.N_out * Cout * sizeof(uint16_t);
                ensure_buf(feat_a_, feat_a_sz_, out_fp16b);
                ensure_buf(feat_b_, feat_b_sz_, out_fp16b);
                cl_mem gather_out = (cur_feat == feat_a_) ? feat_b_ : feat_a_;

                int kx=L.kx, ky=L.ky, kz=L.kz, sx=L.sx, sy=L.sy, sz=L.sz;
                int px=L.px, py=L.py, pz=L.pz;
                int num_k = kx * ky * kz;

                if (k_build_strided_nmap_ && k_strided_conv_nmap_) {
                    // Build strided nmap on GPU
                    size_t snb = (size_t)sp.N_out * num_k * sizeof(int);
                    ensure_buf(strided_nmap_[strided_idx], strided_nmap_sz_[strided_idx], snb);

                    SE_CL_CHECK(clSetKernelArg(k_build_strided_nmap_, 0, sizeof(cl_mem), &out_coords_buf));
                    SE_CL_CHECK(clSetKernelArg(k_build_strided_nmap_, 1, sizeof(cl_mem), &hash_keys_));
                    SE_CL_CHECK(clSetKernelArg(k_build_strided_nmap_, 2, sizeof(cl_mem), &hash_vals_));
                    SE_CL_CHECK(clSetKernelArg(k_build_strided_nmap_, 3, sizeof(cl_mem), &strided_nmap_[strided_idx]));
                    SE_CL_CHECK(clSetKernelArg(k_build_strided_nmap_, 4, sizeof(int), &sp.N_out));
                    SE_CL_CHECK(clSetKernelArg(k_build_strided_nmap_, 5, sizeof(int), &kx));
                    SE_CL_CHECK(clSetKernelArg(k_build_strided_nmap_, 6, sizeof(int), &ky));
                    SE_CL_CHECK(clSetKernelArg(k_build_strided_nmap_, 7, sizeof(int), &kz));
                    SE_CL_CHECK(clSetKernelArg(k_build_strided_nmap_, 8, sizeof(int), &sx));
                    SE_CL_CHECK(clSetKernelArg(k_build_strided_nmap_, 9, sizeof(int), &sy));
                    SE_CL_CHECK(clSetKernelArg(k_build_strided_nmap_, 10, sizeof(int), &sz));
                    SE_CL_CHECK(clSetKernelArg(k_build_strided_nmap_, 11, sizeof(int), &px));
                    SE_CL_CHECK(clSetKernelArg(k_build_strided_nmap_, 12, sizeof(int), &py));
                    SE_CL_CHECK(clSetKernelArg(k_build_strided_nmap_, 13, sizeof(int), &pz));
                    SE_CL_CHECK(clSetKernelArg(k_build_strided_nmap_, 14, sizeof(int), &X_in));
                    SE_CL_CHECK(clSetKernelArg(k_build_strided_nmap_, 15, sizeof(int), &Y_in));
                    SE_CL_CHECK(clSetKernelArg(k_build_strided_nmap_, 16, sizeof(int), &Z_in));
                    SE_CL_CHECK(clSetKernelArg(k_build_strided_nmap_, 17, sizeof(int), &input_table_mask));
                    size_t gws_n = (size_t)sp.N_out;
                    SE_CL_CHECK(clEnqueueNDRangeKernel(queue_, k_build_strided_nmap_, 1, nullptr, &gws_n, nullptr, 0, nullptr, nullptr));

                    // Vectorized strided conv
                    int apply_relu = 1;
                    SE_CL_CHECK(clSetKernelArg(k_strided_conv_nmap_, 0, sizeof(cl_mem), &cur_feat));
                    SE_CL_CHECK(clSetKernelArg(k_strided_conv_nmap_, 1, sizeof(cl_mem), &strided_nmap_[strided_idx]));
                    SE_CL_CHECK(clSetKernelArg(k_strided_conv_nmap_, 2, sizeof(cl_mem), &layer_w_[li]));
                    SE_CL_CHECK(clSetKernelArg(k_strided_conv_nmap_, 3, sizeof(cl_mem), &layer_s_[li]));
                    SE_CL_CHECK(clSetKernelArg(k_strided_conv_nmap_, 4, sizeof(cl_mem), &layer_b_[li]));
                    SE_CL_CHECK(clSetKernelArg(k_strided_conv_nmap_, 5, sizeof(cl_mem), &gather_out));
                    SE_CL_CHECK(clSetKernelArg(k_strided_conv_nmap_, 6, sizeof(int), &sp.N_out));
                    SE_CL_CHECK(clSetKernelArg(k_strided_conv_nmap_, 7, sizeof(int), &Cin));
                    SE_CL_CHECK(clSetKernelArg(k_strided_conv_nmap_, 8, sizeof(int), &Cout));
                    SE_CL_CHECK(clSetKernelArg(k_strided_conv_nmap_, 9, sizeof(int), &num_k));
                    SE_CL_CHECK(clSetKernelArg(k_strided_conv_nmap_, 10, sizeof(int), &apply_relu));
                    int co4 = (Cout + 3) / 4;
                    size_t gws2[2] = {(size_t)co4, (size_t)sp.N_out};
                    SE_CL_CHECK(clEnqueueNDRangeKernel(queue_, k_strided_conv_nmap_, 2, nullptr, gws2, nullptr, 0, nullptr, nullptr));
                } else {
                    // Fallback: gather with hash lookups
                    SE_CL_CHECK(clSetKernelArg(k_strided_gather_, 0, sizeof(cl_mem), &cur_feat));
                    SE_CL_CHECK(clSetKernelArg(k_strided_gather_, 1, sizeof(cl_mem), &out_coords_buf));
                    SE_CL_CHECK(clSetKernelArg(k_strided_gather_, 2, sizeof(cl_mem), &layer_w_[li]));
                    SE_CL_CHECK(clSetKernelArg(k_strided_gather_, 3, sizeof(cl_mem), &layer_s_[li]));
                    SE_CL_CHECK(clSetKernelArg(k_strided_gather_, 4, sizeof(cl_mem), &layer_b_[li]));
                    SE_CL_CHECK(clSetKernelArg(k_strided_gather_, 5, sizeof(cl_mem), &gather_out));
                    SE_CL_CHECK(clSetKernelArg(k_strided_gather_, 6, sizeof(cl_mem), &hash_keys_));
                    SE_CL_CHECK(clSetKernelArg(k_strided_gather_, 7, sizeof(cl_mem), &hash_vals_));
                    SE_CL_CHECK(clSetKernelArg(k_strided_gather_, 8, sizeof(int), &sp.N_out));
                    SE_CL_CHECK(clSetKernelArg(k_strided_gather_, 9, sizeof(int), &Cin));
                    SE_CL_CHECK(clSetKernelArg(k_strided_gather_, 10, sizeof(int), &Cout));
                    SE_CL_CHECK(clSetKernelArg(k_strided_gather_, 11, sizeof(int), &kx));
                    SE_CL_CHECK(clSetKernelArg(k_strided_gather_, 12, sizeof(int), &ky));
                    SE_CL_CHECK(clSetKernelArg(k_strided_gather_, 13, sizeof(int), &kz));
                    SE_CL_CHECK(clSetKernelArg(k_strided_gather_, 14, sizeof(int), &sx));
                    SE_CL_CHECK(clSetKernelArg(k_strided_gather_, 15, sizeof(int), &sy));
                    SE_CL_CHECK(clSetKernelArg(k_strided_gather_, 16, sizeof(int), &sz));
                    SE_CL_CHECK(clSetKernelArg(k_strided_gather_, 17, sizeof(int), &px));
                    SE_CL_CHECK(clSetKernelArg(k_strided_gather_, 18, sizeof(int), &py));
                    SE_CL_CHECK(clSetKernelArg(k_strided_gather_, 19, sizeof(int), &pz));
                    SE_CL_CHECK(clSetKernelArg(k_strided_gather_, 20, sizeof(int), &X_in));
                    SE_CL_CHECK(clSetKernelArg(k_strided_gather_, 21, sizeof(int), &Y_in));
                    SE_CL_CHECK(clSetKernelArg(k_strided_gather_, 22, sizeof(int), &Z_in));
                    SE_CL_CHECK(clSetKernelArg(k_strided_gather_, 23, sizeof(int), &input_table_mask));
                    size_t gws2f[2] = {(size_t)sp.N_out, (size_t)Cout};
                    SE_CL_CHECK(clEnqueueNDRangeKernel(queue_, k_strided_gather_, 2, nullptr, gws2f, nullptr, 0, nullptr, nullptr));
                }

                cur_feat = gather_out;
                alt_feat = (gather_out == feat_a_) ? feat_b_ : feat_a_;
                cur_N = sp.N_out; cur_C = Cout;

                cur_level++;
                if (L.type != 3 && cur_level < MAX_LEVELS) {
                    int out_tm = gpu_build_hash_table(out_coords_buf, levels[cur_level].N,
                                                      levels[cur_level].Y, levels[cur_level].Z);
                    size_t nb2 = (size_t)levels[cur_level].N * 27 * sizeof(int);
                    ensure_buf(level_nmap_[cur_level], level_nmap_sz_[cur_level], nb2);
                    gpu_build_nmap_from_hash(level_coords_[cur_level], level_nmap_[cur_level],
                                            levels[cur_level].N, levels[cur_level].X,
                                            levels[cur_level].Y, levels[cur_level].Z, out_tm);
                    nmap_buf_ = level_nmap_[cur_level];
                }
                strided_idx++;
                li++;
            } else {
                li++;
            }
        }

        // ── Sparse to BEV: GPU scatter ──
        int fin_X = strided[3].X_out, fin_Y = strided[3].Y_out, fin_Z = strided[3].Z_out;
        if (k_sparse_to_bev_) {
            // GPU kernel writes directly to output BEV buffer
            // First zero the output
            float zero = 0.0f;
            size_t bev_bytes = (size_t)1 * cur_C * fin_Z * fin_X * fin_Y * sizeof(float);
            SE_CL_CHECK(clEnqueueFillBuffer(queue_, bev_out, &zero, sizeof(float), 0, bev_bytes, 0, nullptr, nullptr));
            // Need output coords on GPU for scatter
            cl_mem final_coords = (LAYERS[20].type == 3) ? strided_hash_ : level_coords_[cur_level];
            SE_CL_CHECK(clSetKernelArg(k_sparse_to_bev_, 0, sizeof(cl_mem), &cur_feat));
            SE_CL_CHECK(clSetKernelArg(k_sparse_to_bev_, 1, sizeof(cl_mem), &final_coords));
            SE_CL_CHECK(clSetKernelArg(k_sparse_to_bev_, 2, sizeof(cl_mem), &bev_out));
            SE_CL_CHECK(clSetKernelArg(k_sparse_to_bev_, 3, sizeof(int), &cur_N));
            SE_CL_CHECK(clSetKernelArg(k_sparse_to_bev_, 4, sizeof(int), &cur_C));
            SE_CL_CHECK(clSetKernelArg(k_sparse_to_bev_, 5, sizeof(int), &fin_X));
            SE_CL_CHECK(clSetKernelArg(k_sparse_to_bev_, 6, sizeof(int), &fin_Y));
            SE_CL_CHECK(clSetKernelArg(k_sparse_to_bev_, 7, sizeof(int), &fin_Z));
            size_t gws_bev[2] = {(size_t)cur_N, (size_t)cur_C};
            SE_CL_CHECK(clEnqueueNDRangeKernel(queue_, k_sparse_to_bev_, 2, nullptr, gws_bev, nullptr, 0, nullptr, nullptr));
        } else {
            // CPU fallback: read features, scatter to output
            size_t feat_bytes = (size_t)cur_N * cur_C * sizeof(uint16_t);
            std::vector<uint16_t> host_feat(cur_N * cur_C);
            SE_CL_CHECK(clEnqueueReadBuffer(queue_, cur_feat, CL_TRUE, 0, feat_bytes, host_feat.data(), 0, nullptr, nullptr));

            size_t bev_elems = (size_t)1 * cur_C * fin_Z * fin_X * fin_Y;
            std::vector<float> host_bev(bev_elems, 0.0f);
            const int* final_c = strided[3].out_coords.data();
            int XY = fin_X * fin_Y;
            for (int idx = 0; idx < cur_N; idx++) {
                int x = final_c[idx*4+1], y = final_c[idx*4+2], z = final_c[idx*4+3];
                if (x < 0 || x >= fin_X || y < 0 || y >= fin_Y || z < 0 || z >= fin_Z) continue;
                int base = z * XY + x * fin_Y + y;
                for (int c = 0; c < cur_C; c++) {
                    uint16_t h = host_feat[idx * cur_C + c];
                    if (h == 0) continue;
                    uint32_t eb = (h >> 10) & 0x1F;
                    if (eb == 0) continue;
                    uint32_t s = ((uint32_t)h & 0x8000) << 16;
                    uint32_t m = h & 0x3FF;
                    uint32_t f = s | ((eb + 112) << 23) | (m << 13);
                    float val; std::memcpy(&val, &f, 4);
                    host_bev[(c * fin_Z) * XY + base] = val;
                }
            }
            SE_CL_CHECK(clEnqueueWriteBuffer(queue_, bev_out, CL_FALSE, 0,
                                             bev_elems * sizeof(float), host_bev.data(), 0, nullptr, nullptr));
        }
        SE_CL_CHECK(clFinish(queue_));

        call_count_++;
        if (call_count_ <= 3) {
            double ms = std::chrono::duration<double, std::milli>(
                std::chrono::high_resolution_clock::now() - t_start).count();
            std::cout << "[sparse_encoder] native GPU: " << ms << " ms, N=" << N << " -> N_out=" << cur_N << std::endl;
        }
    }

private:
    SparseConvEngine() = default;
    std::mutex mtx_;
    bool initialized_ = false;
    int call_count_ = 0;
    cl_context ctx_ = nullptr;
    cl_device_id dev_ = nullptr;
    cl_command_queue queue_ = nullptr;
    cl_program program_ = nullptr;

    // Kernels
    cl_kernel k_float_to_half_ = nullptr, k_subm_w4_ = nullptr;
    cl_kernel k_subm_w8_ = nullptr, k_subm_lite_ = nullptr, k_subm_lite8_ = nullptr;
    cl_kernel k_subm_fast_ = nullptr;
    cl_kernel k_subm_lite_resadd_ = nullptr, k_subm_lite8_resadd_ = nullptr;
    cl_kernel k_residual_add_relu_ = nullptr;
    cl_kernel k_build_hash_ = nullptr, k_build_nmap_ = nullptr;
    cl_kernel k_build_strided_nmap_ = nullptr;
    cl_kernel k_strided_conv_nmap_ = nullptr, k_strided_gather_ = nullptr;
    cl_kernel k_sparse_to_bev_ = nullptr;

    // Buffers
    cl_mem feat_a_ = nullptr, feat_b_ = nullptr, identity_ = nullptr;
    cl_mem temp_f32_ = nullptr, hash_keys_ = nullptr, hash_vals_ = nullptr;
    cl_mem nmap_buf_ = nullptr, strided_hash_ = nullptr;
    cl_mem level_nmap_[MAX_LEVELS] = {}, level_coords_[MAX_LEVELS] = {};
    cl_mem strided_nmap_[4] = {};
    size_t feat_a_sz_ = 0, feat_b_sz_ = 0, identity_sz_ = 0, temp_f32_sz_ = 0;
    size_t hash_keys_sz_ = 0, hash_vals_sz_ = 0, strided_hash_sz_ = 0;
    size_t level_nmap_sz_[MAX_LEVELS] = {}, level_coords_sz_[MAX_LEVELS] = {};
    size_t strided_nmap_sz_[4] = {};
    int last_table_mask_ = 0;

    // Per-layer weights (FP16)
    cl_mem layer_w_[NUM_LAYERS] = {}, layer_s_[NUM_LAYERS] = {}, layer_b_[NUM_LAYERS] = {};
    bool weights_uploaded_ = false;

    // Auto-tuning state
    int best_kernel_[4] = {-1, -1, -1, -1};
    int best_type_[4] = {}, best_idx_[4] = {};

    void ensure_buf(cl_mem& buf, size_t& cur, size_t need) {
        if (need > cur) {
            if (buf) clReleaseMemObject(buf);
            cl_int e;
            buf = clCreateBuffer(ctx_, CL_MEM_READ_WRITE, need, nullptr, &e);
            SE_CL_CHECK(e);
            cur = need;
        }
    }

    void gpu_f32_to_f16(cl_mem f32, cl_mem f16, int total) {
        SE_CL_CHECK(clSetKernelArg(k_float_to_half_, 0, sizeof(cl_mem), &f32));
        SE_CL_CHECK(clSetKernelArg(k_float_to_half_, 1, sizeof(cl_mem), &f16));
        SE_CL_CHECK(clSetKernelArg(k_float_to_half_, 2, sizeof(int), &total));
        size_t gws = (size_t)total;
        SE_CL_CHECK(clEnqueueNDRangeKernel(queue_, k_float_to_half_, 1, nullptr, &gws, nullptr, 0, nullptr, nullptr));
    }

    int gpu_build_hash_table(cl_mem coords_buf, int N, int Y, int Z) {
        int table_size = 1;
        while (table_size < N * 2) table_size <<= 1;
        int table_mask = table_size - 1;
        size_t tb = (size_t)table_size * sizeof(int);
        ensure_buf(hash_keys_, hash_keys_sz_, tb);
        ensure_buf(hash_vals_, hash_vals_sz_, tb);
        int fill_val = -1;
        SE_CL_CHECK(clEnqueueFillBuffer(queue_, hash_keys_, &fill_val, sizeof(int), 0, tb, 0, nullptr, nullptr));
        SE_CL_CHECK(clSetKernelArg(k_build_hash_, 0, sizeof(cl_mem), &coords_buf));
        SE_CL_CHECK(clSetKernelArg(k_build_hash_, 1, sizeof(cl_mem), &hash_keys_));
        SE_CL_CHECK(clSetKernelArg(k_build_hash_, 2, sizeof(cl_mem), &hash_vals_));
        SE_CL_CHECK(clSetKernelArg(k_build_hash_, 3, sizeof(int), &N));
        SE_CL_CHECK(clSetKernelArg(k_build_hash_, 4, sizeof(int), &Y));
        SE_CL_CHECK(clSetKernelArg(k_build_hash_, 5, sizeof(int), &Z));
        SE_CL_CHECK(clSetKernelArg(k_build_hash_, 6, sizeof(int), &table_mask));
        size_t gws = (size_t)N;
        SE_CL_CHECK(clEnqueueNDRangeKernel(queue_, k_build_hash_, 1, nullptr, &gws, nullptr, 0, nullptr, nullptr));
        last_table_mask_ = table_mask;
        return table_mask;
    }

    void gpu_build_nmap_from_hash(cl_mem coords_buf, cl_mem nmap_buf,
                                  int N, int X, int Y, int Z, int table_mask) {
        SE_CL_CHECK(clSetKernelArg(k_build_nmap_, 0, sizeof(cl_mem), &coords_buf));
        SE_CL_CHECK(clSetKernelArg(k_build_nmap_, 1, sizeof(cl_mem), &hash_keys_));
        SE_CL_CHECK(clSetKernelArg(k_build_nmap_, 2, sizeof(cl_mem), &hash_vals_));
        SE_CL_CHECK(clSetKernelArg(k_build_nmap_, 3, sizeof(cl_mem), &nmap_buf));
        SE_CL_CHECK(clSetKernelArg(k_build_nmap_, 4, sizeof(int), &N));
        SE_CL_CHECK(clSetKernelArg(k_build_nmap_, 5, sizeof(int), &X));
        SE_CL_CHECK(clSetKernelArg(k_build_nmap_, 6, sizeof(int), &Y));
        SE_CL_CHECK(clSetKernelArg(k_build_nmap_, 7, sizeof(int), &Z));
        SE_CL_CHECK(clSetKernelArg(k_build_nmap_, 8, sizeof(int), &table_mask));
        size_t gws = (size_t)N;
        SE_CL_CHECK(clEnqueueNDRangeKernel(queue_, k_build_nmap_, 1, nullptr, &gws, nullptr, 0, nullptr, nullptr));
    }

    void gpu_build_nmap(cl_mem coords_buf, cl_mem nmap_buf, int N, int X, int Y, int Z) {
        int tm = gpu_build_hash_table(coords_buf, N, Y, Z);
        gpu_build_nmap_from_hash(coords_buf, nmap_buf, N, X, Y, Z, tm);
    }

    void dispatch_subm(cl_kernel kern, cl_mem fin, cl_mem fout,
                       int N, int Cin, int Cout, int relu, int li, int div) {
        int d0 = (Cout + div - 1) / div;
        SE_CL_CHECK(clSetKernelArg(kern, 0, sizeof(cl_mem), &fin));
        SE_CL_CHECK(clSetKernelArg(kern, 1, sizeof(cl_mem), &nmap_buf_));
        SE_CL_CHECK(clSetKernelArg(kern, 2, sizeof(cl_mem), &layer_w_[li]));
        SE_CL_CHECK(clSetKernelArg(kern, 3, sizeof(cl_mem), &layer_s_[li]));
        SE_CL_CHECK(clSetKernelArg(kern, 4, sizeof(cl_mem), &layer_b_[li]));
        SE_CL_CHECK(clSetKernelArg(kern, 5, sizeof(cl_mem), &fout));
        SE_CL_CHECK(clSetKernelArg(kern, 6, sizeof(int), &N));
        SE_CL_CHECK(clSetKernelArg(kern, 7, sizeof(int), &Cin));
        SE_CL_CHECK(clSetKernelArg(kern, 8, sizeof(int), &Cout));
        SE_CL_CHECK(clSetKernelArg(kern, 9, sizeof(int), &relu));
        size_t gws[2] = {(size_t)d0, (size_t)N};
        SE_CL_CHECK(clEnqueueNDRangeKernel(queue_, kern, 2, nullptr, gws, nullptr, 0, nullptr, nullptr));
    }

    void dispatch_resadd(cl_kernel kern, cl_mem fin, cl_mem fout, cl_mem identity,
                         int N, int Cin, int Cout, int li, int div) {
        int d0 = (Cout + div - 1) / div;
        SE_CL_CHECK(clSetKernelArg(kern, 0, sizeof(cl_mem), &fin));
        SE_CL_CHECK(clSetKernelArg(kern, 1, sizeof(cl_mem), &nmap_buf_));
        SE_CL_CHECK(clSetKernelArg(kern, 2, sizeof(cl_mem), &layer_w_[li]));
        SE_CL_CHECK(clSetKernelArg(kern, 3, sizeof(cl_mem), &layer_s_[li]));
        SE_CL_CHECK(clSetKernelArg(kern, 4, sizeof(cl_mem), &layer_b_[li]));
        SE_CL_CHECK(clSetKernelArg(kern, 5, sizeof(cl_mem), &fout));
        SE_CL_CHECK(clSetKernelArg(kern, 6, sizeof(cl_mem), &identity));
        SE_CL_CHECK(clSetKernelArg(kern, 7, sizeof(int), &N));
        SE_CL_CHECK(clSetKernelArg(kern, 8, sizeof(int), &Cin));
        SE_CL_CHECK(clSetKernelArg(kern, 9, sizeof(int), &Cout));
        size_t gws[2] = {(size_t)d0, (size_t)N};
        SE_CL_CHECK(clEnqueueNDRangeKernel(queue_, kern, 2, nullptr, gws, nullptr, 0, nullptr, nullptr));
    }

    void run_subm_conv(cl_mem fin, cl_mem fout, int N, int Cin, int Cout, int relu, int li) {
        // Auto-tune on first call per channel config
        int cw = -1;
        if (Cin==16 && Cout==16) cw=0;
        else if (Cin==32 && Cout==32) cw=1;
        else if (Cin==64 && Cout==64) cw=2;
        else if (Cin==128 && Cout==128) cw=3;

        if (cw >= 0 && best_kernel_[cw] < 0) {
            double best_ms = 1e30;
            int bt = 0, bi = 0;
            auto bench = [&](const char* name, cl_kernel k, int div) {
                if (!k) return;
                for (int r = 0; r < 2; r++) dispatch_subm(k, fin, fout, N, Cin, Cout, relu, li, div);
                SE_CL_CHECK(clFinish(queue_));
                auto t0 = std::chrono::high_resolution_clock::now();
                for (int r = 0; r < 4; r++) dispatch_subm(k, fin, fout, N, Cin, Cout, relu, li, div);
                SE_CL_CHECK(clFinish(queue_));
                double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::high_resolution_clock::now() - t0).count() / 4;
                std::cout << "[subm_bench] " << Cin << "x" << Cout << " " << name << ": " << ms << " ms\n";
                if (ms < best_ms) { best_ms = ms; bt = 0; bi = div; }
            };
            bench("w8", k_subm_w8_, 8);
            bench("w4", k_subm_w4_, 4);
            bench("lite", k_subm_lite_, 4);
            bench("lite8", k_subm_lite8_, 8);
            if (k_subm_fast_) {
                for (int r = 0; r < 2; r++) dispatch_subm(k_subm_fast_, fin, fout, N, Cin, Cout, relu, li, 4);
                SE_CL_CHECK(clFinish(queue_));
                auto t0 = std::chrono::high_resolution_clock::now();
                for (int r = 0; r < 4; r++) dispatch_subm(k_subm_fast_, fin, fout, N, Cin, Cout, relu, li, 4);
                SE_CL_CHECK(clFinish(queue_));
                double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::high_resolution_clock::now() - t0).count() / 4;
                std::cout << "[subm_bench] " << Cin << "x" << Cout << " fast: " << ms << " ms\n";
                if (ms < best_ms) { best_ms = ms; bt = 1; bi = 0; }
            }
            best_kernel_[cw] = 1;
            best_type_[cw] = bt;
            best_idx_[cw] = bi;
            std::cout << "[subm_bench] BEST " << Cin << "x" << Cout << ": " << best_ms << " ms\n";
        }

        if (cw >= 0 && best_kernel_[cw] > 0) {
            if (best_type_[cw] == 1 && k_subm_fast_)
                dispatch_subm(k_subm_fast_, fin, fout, N, Cin, Cout, relu, li, 4);
            else {
                // Select kernel by div
                int div = best_idx_[cw];
                cl_kernel k = k_subm_w4_;
                if (div == 8 && k_subm_w8_) k = k_subm_w8_;
                else if (div == 8 && k_subm_lite8_) k = k_subm_lite8_;
                dispatch_subm(k, fin, fout, N, Cin, Cout, relu, li, div);
            }
        } else {
            dispatch_subm(k_subm_w4_, fin, fout, N, Cin, Cout, relu, li, 4);
        }
    }

    void upload_weights(cl_mem params_buf) {
        if (weights_uploaded_) return;

        // Read params from GPU to host
        int total_w = 0, total_s = 0;
        for (int i = 0; i < NUM_LAYERS; i++) {
            total_w += LAYERS[i].num_k * LAYERS[i].C_in * LAYERS[i].C_out;
            total_s += LAYERS[i].C_out;
        }
        int param_count = total_w + total_s * 2;
        std::vector<float> params(param_count);
        SE_CL_CHECK(clEnqueueReadBuffer(queue_, params_buf, CL_TRUE, 0,
                                        param_count * sizeof(float), params.data(), 0, nullptr, nullptr));

        int woff = 0, soff = 0;
        for (int i = 0; i < NUM_LAYERS; i++) {
            int wcount = LAYERS[i].num_k * LAYERS[i].C_in * LAYERS[i].C_out;
            auto fp16w = to_fp16(params.data() + woff, wcount);
            size_t wb = fp16w.size() * sizeof(uint16_t);
            cl_int e;
            layer_w_[i] = clCreateBuffer(ctx_, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, wb, fp16w.data(), &e);
            SE_CL_CHECK(e);

            int Cout = LAYERS[i].C_out;
            size_t sb = (size_t)Cout * sizeof(float);
            int s_off = total_w + soff;
            int b_off = total_w + total_s + soff;
            layer_s_[i] = clCreateBuffer(ctx_, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sb,
                                         (void*)(params.data() + s_off), &e); SE_CL_CHECK(e);
            layer_b_[i] = clCreateBuffer(ctx_, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sb,
                                         (void*)(params.data() + b_off), &e); SE_CL_CHECK(e);
            woff += wcount;
            soff += Cout;
        }
        weights_uploaded_ = true;
        std::cout << "[sparse_encoder] Uploaded weights for " << NUM_LAYERS << " layers\n";
    }

    void precompute_strided_coords(LevelInfo* levels, StridedInfo* strided)
    {
        const int strided_layers[] = {5, 10, 15, 20};
        for (int si = 0; si < 4; si++) {
            int sli = strided_layers[si];
            const auto& SL = LAYERS[sli];
            int cX = levels[si].X, cY = levels[si].Y, cZ = levels[si].Z;
            int oX = (cX + 2*SL.px - SL.kx) / SL.sx + 1;
            int oY = (cY + 2*SL.py - SL.ky) / SL.sy + 1;
            int oZ = (cZ + 2*SL.pz - SL.kz) / SL.sz + 1;
            int sN = levels[si].N;
            const int* sc = levels[si].coords.data();

            size_t oh = (size_t)oX * oY * oZ;
            std::vector<int> h_out(oh, -1);
            std::vector<int> oc; oc.reserve(sN * 4);
            int next = 0;
            for (int i = 0; i < sN; i++) {
                int b = sc[i*4], ix = sc[i*4+1], iy = sc[i*4+2], iz = sc[i*4+3];
                for (int ki = 0; ki < SL.kx; ki++)
                for (int kj = 0; kj < SL.ky; kj++)
                for (int kk = 0; kk < SL.kz; kk++) {
                    int ox = ix+SL.px-ki, oy = iy+SL.py-kj, oz = iz+SL.pz-kk;
                    if (ox >= 0 && ox%SL.sx==0 && oy >= 0 && oy%SL.sy==0 && oz >= 0 && oz%SL.sz==0) {
                        int out_x = ox/SL.sx, out_y = oy/SL.sy, out_z = oz/SL.sz;
                        if (out_x >= 0 && out_x < oX && out_y >= 0 && out_y < oY && out_z >= 0 && out_z < oZ) {
                            int64_t key = ((int64_t)out_x * oY + out_y) * oZ + out_z;
                            if (h_out[key] == -1) {
                                h_out[key] = next++;
                                oc.push_back(b); oc.push_back(out_x); oc.push_back(out_y); oc.push_back(out_z);
                            }
                        }
                    }
                }
            }
            int N_out = (int)oc.size() / 4;
            strided[si] = {oc, N_out, oX, oY, oZ};
            if (si < 3) {
                levels[si+1] = {strided[si].out_coords, N_out, oX, oY, oZ};
            }
        }
    }

    std::string load_cl_source() {
        // Try multiple paths
        std::vector<std::string> paths;
        const char* env = std::getenv("SPARSE_CONV_CL_PATH");
        if (env) paths.push_back(env);
        paths.push_back("/home/rohit/bevfusion_ops/openvino-bevfusion/openvino_extensions/sparse_encoder/sparse_conv.cl");
        paths.push_back("openvino_extensions/sparse_encoder/sparse_conv.cl");
        for (auto& p : paths) {
            std::ifstream f(p);
            if (f.is_open()) {
                std::ostringstream ss; ss << f.rdbuf();
                std::cout << "[sparse_encoder] Loaded CL source: " << p << std::endl;
                return ss.str();
            }
        }
        return "";
    }
};

}  // anonymous namespace


// ════════════════════════════════════════════════════════════════
// OV GPU Primitive Implementation
// ════════════════════════════════════════════════════════════════

namespace cldnn {
namespace ocl {

struct sparse_encoder_impl : typed_primitive_impl_ocl<sparse_encoder> {
    using parent = typed_primitive_impl_ocl<sparse_encoder>;
    using parent::parent;
    using kernel_selector_t = kernel_selector::sparse_encoder_kernel_selector;
    using kernel_params_t = kernel_selector::sparse_encoder_params;

    DECLARE_OBJECT_TYPE_SERIALIZATION(cldnn::ocl::sparse_encoder_impl);

    std::unique_ptr<primitive_impl> clone() const override {
        return make_deep_copy<sparse_encoder_impl, kernel_params_t>(*this);
    }

    void load(BinaryInputBuffer& ib) override {
        parent::load(ib);
        if (is_dynamic() && _kernel_data.kernelName.length() != 0) {
            auto& ks = kernel_selector_t::Instance();
            auto ki = ks.GetImplementation(_kernel_data.kernelName);
            ki->GetUpdateDispatchDataFunc(_kernel_data);
        }
    }

    static kernel_params_t get_kernel_params(const kernel_impl_params& impl_param, bool is_shape_agnostic = false) {
        const auto& primitive = impl_param.typed_desc<sparse_encoder>();
        auto params = get_default_params<kernel_params_t>(impl_param, is_shape_agnostic);
        for (size_t i = 1; i < impl_param.input_layouts.size(); ++i)
            params.inputs.push_back(convert_data_tensor(impl_param.get_input_layout(i)));
        params.max_voxels = primitive->max_voxels;
        params.param_count = primitive->param_count;
        return params;
    }

    void update_dispatch_data(const kernel_impl_params& impl_param) override {
        if (_kernel_data.params == nullptr)
            _kernel_data.params = std::make_shared<kernel_params_t>(get_kernel_params(impl_param, true));
        update_shapes(*_kernel_data.params, impl_param);
        (_kernel_data.update_dispatch_data_func)(*_kernel_data.params, _kernel_data);
    }

    static kernel_impl_params static_canonicalize_shapes(const kernel_impl_params& impl_params) {
        return impl_params;
    }
    kernel_impl_params canonicalize_shapes(const kernel_impl_params& impl_params) const override {
        return static_canonicalize_shapes(impl_params);
    }

    // ── Override execute_impl to run the full sparse encoder pipeline ──
    event::ptr execute_impl(const std::vector<event::ptr>& events,
                            typed_primitive_inst<sparse_encoder>& instance) override {
        auto& stream = instance.get_network().get_stream();

        // Wait for dependencies
        for (auto& ev : events) {
            if (ev) ev->wait();
        }

        // Get OpenCL context/queue from OV's OCL stream
        auto& ocl_s = dynamic_cast<cldnn::ocl::ocl_stream&>(stream);
        cl_command_queue cl_queue = ocl_s.get_cl_queue()();
        cl_context cl_ctx;
        clGetCommandQueueInfo(cl_queue, CL_QUEUE_CONTEXT, sizeof(cl_ctx), &cl_ctx, nullptr);
        cl_device_id cl_dev;
        clGetCommandQueueInfo(cl_queue, CL_QUEUE_DEVICE, sizeof(cl_dev), &cl_dev, nullptr);

        // Initialize engine (once)
        auto& engine = SparseConvEngine::instance();
        engine.init(cl_ctx, cl_dev, cl_queue);

        // Track temporary CL buffers for cleanup (created for USM memory)
        std::vector<cl_mem> temp_bufs;
        auto cleanup_temps = [&temp_bufs]() {
            for (auto b : temp_bufs) if (b) clReleaseMemObject(b);
            temp_bufs.clear();
        };

        // Helper: get cl_mem from OV memory.  If the memory is a gpu_buffer
        // we return its native cl_mem directly.  Otherwise (gpu_usm / device-USM)
        // we create a temporary CL buffer and optionally stage the data through
        // host memory using the OV copy_to helper (which handles USM correctly).
        auto to_clbuf = [&](memory::ptr mem, bool copy_data_in) -> cl_mem {
            auto buf = std::dynamic_pointer_cast<const cldnn::ocl::gpu_buffer>(mem);
            if (buf) return buf->get_buffer()();

            // USM or other non-buffer allocation — create a temp CL buffer
            size_t bytes = mem->size();
            cl_int err;
            cl_mem clbuf = clCreateBuffer(cl_ctx, CL_MEM_READ_WRITE, bytes, nullptr, &err);
            SE_CL_CHECK(err);
            temp_bufs.push_back(clbuf);

            if (copy_data_in) {
                // Stage through host: USM → host → CL buffer
                std::vector<char> host(bytes);
                mem->copy_to(stream, host.data(), 0, 0, bytes, true);
                SE_CL_CHECK(clEnqueueWriteBuffer(cl_queue, clbuf, CL_TRUE, 0, bytes,
                                                 host.data(), 0, nullptr, nullptr));
            }
            return clbuf;
        };

        // --- Extract input / output memories ---
        memory::ptr feat_mem   = instance.dep_memory_ptr(0);
        memory::ptr coord_mem  = instance.dep_memory_ptr(1);
        memory::ptr nvox_mem   = instance.dep_memory_ptr(2);
        memory::ptr params_mem = instance.dep_memory_ptr(3);
        memory::ptr out_mem    = instance.output_memory_ptr(0);

        cl_mem feat_buf   = to_clbuf(feat_mem,   true);
        cl_mem coord_buf  = to_clbuf(coord_mem,  true);
        cl_mem nvox_buf   = to_clbuf(nvox_mem,   true);
        cl_mem params_buf = to_clbuf(params_mem, true);

        bool out_is_direct = (std::dynamic_pointer_cast<const cldnn::ocl::gpu_buffer>(out_mem) != nullptr);
        cl_mem out_buf = to_clbuf(out_mem, false);

        int max_voxels = instance.get_typed_desc<sparse_encoder>()->max_voxels;

        engine.execute(feat_buf, coord_buf, nvox_buf, params_buf, out_buf, max_voxels);

        // If output was a temp CL buffer (USM case), copy result back
        if (!out_is_direct) {
            size_t out_bytes = out_mem->size();
            std::vector<char> host(out_bytes);
            SE_CL_CHECK(clEnqueueReadBuffer(cl_queue, out_buf, CL_TRUE, 0, out_bytes,
                                            host.data(), 0, nullptr, nullptr));
            out_mem->copy_from(stream, host.data(), 0, 0, out_bytes, true);
        }

        cleanup_temps();
        return stream.create_user_event(true);
    }

private:
};

namespace detail {
attach_sparse_encoder_impl::attach_sparse_encoder_impl() {
    auto types = { data_types::f32, data_types::f16, data_types::i32 };
    auto formats = { format::bfyx };
    implementation_map<sparse_encoder>::add(impl_types::ocl, shape_types::any,
        typed_primitive_impl_ocl<sparse_encoder>::create<sparse_encoder_impl>,
        types, formats);
}
}  // namespace detail
}  // namespace ocl
}  // namespace cldnn

BIND_BINARY_BUFFER_WITH_TYPE(cldnn::ocl::sparse_encoder_impl)
BIND_BINARY_BUFFER_WITH_TYPE(cldnn::sparse_encoder)
