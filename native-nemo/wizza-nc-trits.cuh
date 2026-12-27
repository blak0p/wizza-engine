// Direct coalesced multi-column ternary projections for GGML layouts (TQ1_0, PTQ1_0, TQ2_0).
// - Block-level coalesced decode: loads scale half d ONCE per block and each packed byte ONCE.
// - Sequential base-3 state machine (q *= 3; trit = (q >> 8) - 1; q &= 0xff) with zero branches.
// - 2D grid eliminates 64-bit div/mod on row/col; multi-column COLS in {1,2,4,5,8} reuses
//   decoded ternary weights across all speculative verify columns.
// - Supports all NVIDIA SM75..SM121 (RTX 20/30/40/50 + DGX A100/H100/B200/Spark).
static bool nc_ternary(const ggml_tensor * op) {
    if (op->op != GGML_OP_MUL_MAT && op->op != GGML_OP_MUL_MAT_ID && op->op != GGML_OP_GET_ROWS) return false;
    const auto * a = op->src[0];
    const auto * b = op->src[1];
    if (!a || !b || !(a->type == GGML_TYPE_TQ1_0 || a->type == GGML_TYPE_TQ2_0 ||
                      a->type == GGML_TYPE_PTQ1_0) || a->ne[3] != 1 || op->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(op) || a->nb[0] != ggml_type_size(a->type) || b->nb[0] != ggml_type_size(b->type)) return false;
    if (op->op == GGML_OP_GET_ROWS)
        return a->ne[2] == 1 && b->type == GGML_TYPE_I32 && ggml_is_contiguous(b) && b->ne[1] == 1 && b->ne[2] == 1;
    if (b->type != GGML_TYPE_F32 || b->ne[3] != 1 || op->src[3] || op->src[4]) return false;
    if (op->op == GGML_OP_MUL_MAT)
        return !op->src[2] && a->ne[2] == 1 && b->ne[2] == 1;
    return op->src[2] && op->src[2]->type == GGML_TYPE_I32 && ggml_is_contiguous(op->src[2]);
}

template<int type> struct nc_trit_traits;
template<> struct nc_trit_traits<GGML_TYPE_TQ2_0>  { static constexpr int qk = 256, bs = 66; };
template<> struct nc_trit_traits<GGML_TYPE_TQ1_0>  { static constexpr int qk = 256, bs = 54; };
template<> struct nc_trit_traits<GGML_TYPE_PTQ1_0> { static constexpr int qk = 128, bs = 28; };

template<int type, int COLS>
static __device__ __forceinline__ void nc_block_dot(
        const unsigned char * __restrict__ p,
        const float * const (&xs)[COLS],
        int k0, int lane, float (&acc)[COLS]) {
    constexpr int bs = nc_trit_traits<type>::bs;
    const float d = __half2float(*reinterpret_cast<const half *>(p + bs - 2));
    float bs_acc[COLS];
    #pragma unroll
    for (int c = 0; c < COLS; ++c) bs_acc[c] = 0.0f;

    if constexpr (type == GGML_TYPE_TQ2_0) {
        const uint8_t b0 = p[lane];
        const uint8_t b1 = p[32 + lane];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float w0 = float(int((b0 >> (2 * g)) & 3u) - 1);
            const float w1 = float(int((b1 >> (2 * g)) & 3u) - 1);
            const int i0 = k0 + g * 32 + lane;
            const int i1 = k0 + 128 + g * 32 + lane;
            #pragma unroll
            for (int c = 0; c < COLS; ++c) {
                bs_acc[c] = fmaf(xs[c][i0], w0, fmaf(xs[c][i1], w1, bs_acc[c]));
            }
        }
    } else if constexpr (type == GGML_TYPE_TQ1_0) {
        // Part 0: 32 bytes x 5 trits = 160 weights (all 32 lanes)
        uint32_t q = p[lane];
        #pragma unroll
        for (int s = 0; s < 5; ++s) {
            q *= 3u;
            const float w = float(int(q >> 8) - 1);
            q &= 0xffu;
            const int idx = k0 + s * 32 + lane;
            #pragma unroll
            for (int c = 0; c < COLS; ++c) {
                bs_acc[c] = fmaf(xs[c][idx], w, bs_acc[c]);
            }
        }
        // Part 1 (lanes 0..15: 16 bytes x 5 = 80) + Part 2 (lanes 16..19: 4 bytes x 4 = 16)
        if (lane < 16) {
            uint32_t q1 = p[32 + lane];
            #pragma unroll
            for (int s = 0; s < 5; ++s) {
                q1 *= 3u;
                const float w = float(int(q1 >> 8) - 1);
                q1 &= 0xffu;
                const int idx = k0 + 160 + s * 16 + lane;
                #pragma unroll
                for (int c = 0; c < COLS; ++c) {
                    bs_acc[c] = fmaf(xs[c][idx], w, bs_acc[c]);
                }
            }
        } else if (lane < 20) {
            const int u = lane - 16;
            uint32_t q2 = p[48 + u];
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                q2 *= 3u;
                const float w = float(int(q2 >> 8) - 1);
                q2 &= 0xffu;
                const int idx = k0 + 240 + s * 4 + u;
                #pragma unroll
                for (int c = 0; c < COLS; ++c) {
                    bs_acc[c] = fmaf(xs[c][idx], w, bs_acc[c]);
                }
            }
        }
    } else { // GGML_TYPE_PTQ1_0: entire 128-weight block decoded in one pass across lanes 0..25
        if (lane < 16) {
            uint32_t q = p[lane];
            #pragma unroll
            for (int s = 0; s < 5; ++s) {
                q *= 3u;
                const float w = float(int(q >> 8) - 1);
                q &= 0xffu;
                const int idx = k0 + s * 16 + lane;
                #pragma unroll
                for (int c = 0; c < COLS; ++c) {
                    bs_acc[c] = fmaf(xs[c][idx], w, bs_acc[c]);
                }
            }
        } else if (lane < 24) {
            const int u = lane - 16;
            uint32_t q = p[16 + u];
            #pragma unroll
            for (int s = 0; s < 5; ++s) {
                q *= 3u;
                const float w = float(int(q >> 8) - 1);
                q &= 0xffu;
                const int idx = k0 + 80 + s * 8 + u;
                #pragma unroll
                for (int c = 0; c < COLS; ++c) {
                    bs_acc[c] = fmaf(xs[c][idx], w, bs_acc[c]);
                }
            }
        } else if (lane < 26) {
            const int u = lane - 24;
            uint32_t q = p[24 + u];
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                q *= 3u;
                const float w = float(int(q >> 8) - 1);
                q &= 0xffu;
                const int idx = k0 + 120 + s * 2 + u;
                #pragma unroll
                for (int c = 0; c < COLS; ++c) {
                    bs_acc[c] = fmaf(xs[c][idx], w, bs_acc[c]);
                }
            }
        }
    }

    #pragma unroll
    for (int c = 0; c < COLS; ++c) {
        acc[c] = fmaf(d, bs_acc[c], acc[c]);
    }
}

struct nc_matrix {
    const unsigned char * w;
    const char * x;
    const int * ids;
    float * out;
    int k, m, banks, routes, groups, ncols;
    size_t row, bank, column, token;
};

template<int type, int COLS>
static __global__ void nc_project_mm(nc_matrix a) {
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();
    const int lane = threadIdx.x & 31;
    const int row  = int(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (row >= a.m) return;

    constexpr int qk = nc_trit_traits<type>::qk;
    constexpr int bs = nc_trit_traits<type>::bs;
    const int n_blocks = a.k / qk;
    const unsigned char * rowptr = a.w + size_t(row) * a.row;

    for (int col0 = int(blockIdx.y) * COLS; col0 < a.ncols; col0 += int(gridDim.y) * COLS) {
        const float * xs[COLS];
        #pragma unroll
        for (int c = 0; c < COLS; ++c) {
            const int cc = (col0 + c < a.ncols) ? (col0 + c) : (a.ncols - 1);
            xs[c] = reinterpret_cast<const float *>(a.x + size_t(cc) * a.column);
        }
        float acc[COLS];
        #pragma unroll
        for (int c = 0; c < COLS; ++c) acc[c] = 0.0f;

        for (int b = 0; b < n_blocks; ++b) {
            nc_block_dot<type, COLS>(rowptr + size_t(b) * bs, xs, b * qk, lane, acc);
        }
        #pragma unroll
        for (int c = 0; c < COLS; ++c) {
            #pragma unroll
            for (int s = 16; s; s >>= 1) acc[c] += __shfl_down_sync(0xffffffffu, acc[c], s);
            if (!lane && col0 + c < a.ncols) {
                a.out[int64_t(col0 + c) * a.m + row] = acc[c];
            }
        }
    }
}

template<int type>
static __global__ void nc_project_id(nc_matrix a) {
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();
    const int lane = threadIdx.x & 31;
    const int row  = int(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (row >= a.m) return;

    constexpr int qk = nc_trit_traits<type>::qk;
    constexpr int bs = nc_trit_traits<type>::bs;
    const int n_blocks = a.k / qk;

    for (int col = int(blockIdx.y); col < a.ncols; col += int(gridDim.y)) {
        const int e = a.ids[col];
        if (e < 0 || e >= a.banks) {
            if (!lane) a.out[int64_t(col) * a.m + row] = 0.0f;
            continue;
        }
        const unsigned char * rowptr = a.w + size_t(e) * a.bank + size_t(row) * a.row;
        const float * xs[1] = {
            reinterpret_cast<const float *>(a.x + size_t((col % a.routes) % a.groups) * a.column + size_t(col / a.routes) * a.token)
        };
        float acc[1] = { 0.0f };
        for (int b = 0; b < n_blocks; ++b) {
            nc_block_dot<type, 1>(rowptr + size_t(b) * bs, xs, b * qk, lane, acc);
        }
        #pragma unroll
        for (int s = 16; s; s >>= 1) acc[0] += __shfl_down_sync(0xffffffffu, acc[0], s);
        if (!lane) a.out[int64_t(col) * a.m + row] = acc[0];
    }
}

template<int type>
static __global__ void nc_rows(nc_matrix a) {
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();
    constexpr int qk = nc_trit_traits<type>::qk;
    constexpr int bs = nc_trit_traits<type>::bs;
    const int lane = threadIdx.x;
    const int blk  = int(blockIdx.x);

    for (int r = int(blockIdx.y); r < a.ncols; r += int(gridDim.y)) {
        const int src_row = a.ids[r];
        float * dst_blk = a.out + int64_t(r) * a.k + blk * qk;
        if (src_row < 0 || src_row >= a.m) {
            for (int i = lane; i < qk; i += 32) dst_blk[i] = 0.0f;
            continue;
        }
        const unsigned char * p = a.w + size_t(src_row) * a.row + size_t(blk) * bs;
        const float d = __half2float(*reinterpret_cast<const half *>(p + bs - 2));
        if constexpr (type == GGML_TYPE_TQ2_0) {
            const uint8_t b0 = p[lane];
            const uint8_t b1 = p[32 + lane];
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                dst_blk[g * 32 + lane]       = d * float(int((b0 >> (2 * g)) & 3u) - 1);
                dst_blk[128 + g * 32 + lane] = d * float(int((b1 >> (2 * g)) & 3u) - 1);
            }
        } else if constexpr (type == GGML_TYPE_TQ1_0) {
            uint32_t q = p[lane];
            #pragma unroll
            for (int s = 0; s < 5; ++s) {
                q *= 3u;
                dst_blk[s * 32 + lane] = d * float(int(q >> 8) - 1);
                q &= 0xffu;
            }
            if (lane < 16) {
                uint32_t q1 = p[32 + lane];
                #pragma unroll
                for (int s = 0; s < 5; ++s) {
                    q1 *= 3u;
                    dst_blk[160 + s * 16 + lane] = d * float(int(q1 >> 8) - 1);
                    q1 &= 0xffu;
                }
            } else if (lane < 20) {
                const int u = lane - 16;
                uint32_t q2 = p[48 + u];
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    q2 *= 3u;
                    dst_blk[240 + s * 4 + u] = d * float(int(q2 >> 8) - 1);
                    q2 &= 0xffu;
                }
            }
        } else { // GGML_TYPE_PTQ1_0
            if (lane < 16) {
                uint32_t q = p[lane];
                #pragma unroll
                for (int s = 0; s < 5; ++s) {
                    q *= 3u;
                    dst_blk[s * 16 + lane] = d * float(int(q >> 8) - 1);
                    q &= 0xffu;
                }
            } else if (lane < 24) {
                const int u = lane - 16;
                uint32_t q = p[16 + u];
                #pragma unroll
                for (int s = 0; s < 5; ++s) {
                    q *= 3u;
                    dst_blk[80 + s * 8 + u] = d * float(int(q >> 8) - 1);
                    q &= 0xffu;
                }
            } else if (lane < 26) {
                const int u = lane - 24;
                uint32_t q = p[24 + u];
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    q *= 3u;
                    dst_blk[120 + s * 2 + u] = d * float(int(q >> 8) - 1);
                    q &= 0xffu;
                }
            }
        }
    }
}

template<int type>
static void nc_run(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const auto & a = *dst->src[0];
    const auto & b = *dst->src[1];
    const auto * id = dst->op == GGML_OP_GET_ROWS ? &b : dst->src[2];
    const int ncols = dst->op == GGML_OP_GET_ROWS ? int(dst->ne[1]) : int(dst->ne[1] * dst->ne[2]);
    nc_matrix mat{
        (const unsigned char *) a.data, (const char *) b.data,
        id ? (const int *) id->data : nullptr, (float *) dst->data,
        int(a.ne[0]), int(a.ne[1]), int(a.ne[2]), int(dst->ne[1]), int(b.ne[1]), ncols,
        a.nb[1], a.nb[2], b.nb[1], b.nb[2]
    };
    if (dst->op == GGML_OP_GET_ROWS) {
        constexpr int qk = nc_trit_traits<type>::qk;
        const dim3 grid(mat.k / qk, std::min(std::max(1, ncols), 65535));
        const ggml_cuda_kernel_launch_params lp(grid, dim3(32), 0, ctx.stream());
        ggml_cuda_kernel_launch(nc_rows<type>, lp, mat);
        return;
    }
    const int gx = (mat.m + 7) / 8;
    if (dst->op == GGML_OP_MUL_MAT) {
        auto launch_mm = [&](auto cols_tag) {
            constexpr int C = decltype(cols_tag)::value;
            const int gy = std::min(std::max(1, (ncols + C - 1) / C), 65535);
            const ggml_cuda_kernel_launch_params lp(dim3(gx, gy), dim3(256), 0, ctx.stream());
            ggml_cuda_kernel_launch(nc_project_mm<type, C>, lp, mat);
        };
        if      (ncols <= 1) launch_mm(std::integral_constant<int, 1>{});
        else if (ncols <= 2) launch_mm(std::integral_constant<int, 2>{});
        else if (ncols <= 4) launch_mm(std::integral_constant<int, 4>{});
        else if (ncols == 5) launch_mm(std::integral_constant<int, 5>{});
        else                 launch_mm(std::integral_constant<int, 8>{});
    } else {
        const int gy = std::min(std::max(1, ncols), 65535);
        const ggml_cuda_kernel_launch_params lp(dim3(gx, gy), dim3(256), 0, ctx.stream());
        ggml_cuda_kernel_launch(nc_project_id<type>, lp, mat);
    }
}
