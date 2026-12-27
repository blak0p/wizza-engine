// Fused 3-lane Hyper-Connection CUDA ops for NemoChonk (all RTX SM75..SM121 + DGX).
// Replaces ~270 tiny cuBLAS SGEMM calls and 80 intermediate VRAM roundtrips per forward pass
// while preserving downstream RMS_NORM -> MUL -> Q8_1 convert_scratch fusion intact.

static __global__ void wizza_nc_hc_read_vec4(
        const float * __restrict__ state,
        const float * __restrict__ w,
        float       * __restrict__ dst,
        int64_t n4) {
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float w0 = w[0], w1 = w[1], w2 = w[2];
    const float4 * s4 = reinterpret_cast<const float4 *>(state);
    const float4 a = s4[3 * i + 0]; // (s00, s10, s20, s01)
    const float4 b = s4[3 * i + 1]; // (s11, s21, s02, s12)
    const float4 d = s4[3 * i + 2]; // (s22, s03, s13, s23)
    float4 out;
    out.x = fmaf(w0, a.x, fmaf(w1, a.y, w2 * a.z));
    out.y = fmaf(w0, a.w, fmaf(w1, b.x, w2 * b.y));
    out.z = fmaf(w0, b.z, fmaf(w1, b.w, w2 * d.x));
    out.w = fmaf(w0, d.y, fmaf(w1, d.z, w2 * d.w));
    reinterpret_cast<float4 *>(dst)[i] = out;
}

static __global__ void wizza_nc_hc_read_scalar(
        const float * __restrict__ state,
        const float * __restrict__ w,
        float       * __restrict__ dst,
        int64_t cols) {
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();
    const int64_t c = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    const float w0 = w[0], w1 = w[1], w2 = w[2];
    const float * s = state + 3 * c;
    dst[c] = fmaf(w0, s[0], fmaf(w1, s[1], w2 * s[2]));
}

static __global__ void wizza_nc_hc_merge_vec4(
        const float * __restrict__ state,
        const float * __restrict__ skip,
        const float * __restrict__ gain,
        const float * __restrict__ y,
        float       * __restrict__ dst,
        int64_t n4) {
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float m00 = skip[0], m01 = skip[1], m02 = skip[2];
    const float m10 = skip[3], m11 = skip[4], m12 = skip[5];
    const float m20 = skip[6], m21 = skip[7], m22 = skip[8];
    const float g0  = gain[0], g1  = gain[1], g2  = gain[2];

    const float4 * s4 = reinterpret_cast<const float4 *>(state);
    const float4 a  = s4[3 * i + 0];
    const float4 b  = s4[3 * i + 1];
    const float4 d  = s4[3 * i + 2];
    const float4 yv = reinterpret_cast<const float4 *>(y)[i];

    const float o00 = fmaf(m00, a.x, fmaf(m01, a.y, fmaf(m02, a.z, g0 * yv.x)));
    const float o01 = fmaf(m10, a.x, fmaf(m11, a.y, fmaf(m12, a.z, g1 * yv.x)));
    const float o02 = fmaf(m20, a.x, fmaf(m21, a.y, fmaf(m22, a.z, g2 * yv.x)));

    const float o10 = fmaf(m00, a.w, fmaf(m01, b.x, fmaf(m02, b.y, g0 * yv.y)));
    const float o11 = fmaf(m10, a.w, fmaf(m11, b.x, fmaf(m12, b.y, g1 * yv.y)));
    const float o12 = fmaf(m20, a.w, fmaf(m21, b.x, fmaf(m22, b.y, g2 * yv.y)));

    const float o20 = fmaf(m00, b.z, fmaf(m01, b.w, fmaf(m02, d.x, g0 * yv.z)));
    const float o21 = fmaf(m10, b.z, fmaf(m11, b.w, fmaf(m12, d.x, g1 * yv.z)));
    const float o22 = fmaf(m20, b.z, fmaf(m21, b.w, fmaf(m22, d.x, g2 * yv.z)));

    const float o30 = fmaf(m00, d.y, fmaf(m01, d.z, fmaf(m02, d.w, g0 * yv.w)));
    const float o31 = fmaf(m10, d.y, fmaf(m11, d.z, fmaf(m12, d.w, g1 * yv.w)));
    const float o32 = fmaf(m20, d.y, fmaf(m21, d.z, fmaf(m22, d.w, g2 * yv.w)));

    float4 * out4 = reinterpret_cast<float4 *>(dst);
    out4[3 * i + 0] = make_float4(o00, o01, o02, o10);
    out4[3 * i + 1] = make_float4(o11, o12, o20, o21);
    out4[3 * i + 2] = make_float4(o22, o30, o31, o32);
}

static __global__ void wizza_nc_hc_merge_scalar(
        const float * __restrict__ state,
        const float * __restrict__ skip,
        const float * __restrict__ gain,
        const float * __restrict__ y,
        float       * __restrict__ dst,
        int64_t cols) {
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();
    const int64_t c = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    const float * s = state + 3 * c;
    const float s0 = s[0], s1 = s[1], s2 = s[2], yc = y[c];
    float * o = dst + 3 * c;
    o[0] = fmaf(skip[0], s0, fmaf(skip[1], s1, fmaf(skip[2], s2, gain[0] * yc)));
    o[1] = fmaf(skip[3], s0, fmaf(skip[4], s1, fmaf(skip[5], s2, gain[1] * yc)));
    o[2] = fmaf(skip[6], s0, fmaf(skip[7], s1, fmaf(skip[8], s2, gain[2] * yc)));
}

static bool ggml_cuda_internal_wizza_hc_read_supported(const ggml_tensor * op) {
    const ggml_tensor * state = op->src[0];
    const ggml_tensor * w     = op->src[1];
    return state != nullptr && w != nullptr &&
        state->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(state) && ggml_is_contiguous(w) && ggml_is_contiguous(op) &&
        state->ne[0] == 3 && ggml_nelements(w) == 3 &&
        state->ne[1] == ggml_nelements(op) && state->ne[2] == 1 && state->ne[3] == 1;
}

static void ggml_cuda_internal_wizza_hc_read(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * state = dst->src[0];
    const ggml_tensor * w     = dst->src[1];
    const int64_t cols = ggml_nelements(dst);
    const bool vec4 = (cols % 4 == 0) && (((uintptr_t(state->data) | uintptr_t(dst->data)) & 15) == 0);
    if (vec4) {
        const int64_t n4 = cols / 4;
        const int blocks = int((n4 + 255) / 256);
        const ggml_cuda_kernel_launch_params lp(dim3(blocks), dim3(256), 0, ctx.stream());
        ggml_cuda_kernel_launch(wizza_nc_hc_read_vec4, lp,
            (const float *) state->data, (const float *) w->data, (float *) dst->data, n4);
    } else {
        const int blocks = int((cols + 255) / 256);
        const ggml_cuda_kernel_launch_params lp(dim3(blocks), dim3(256), 0, ctx.stream());
        ggml_cuda_kernel_launch(wizza_nc_hc_read_scalar, lp,
            (const float *) state->data, (const float *) w->data, (float *) dst->data, cols);
    }
}

static bool ggml_cuda_internal_wizza_hc_merge_supported(const ggml_tensor * op) {
    const ggml_tensor * state = op->src[0];
    const ggml_tensor * skip  = op->src[1];
    const ggml_tensor * gain  = op->src[2];
    const ggml_tensor * y     = op->src[3];
    return state != nullptr && skip != nullptr && gain != nullptr && y != nullptr &&
        state->type == GGML_TYPE_F32 && skip->type == GGML_TYPE_F32 &&
        gain->type == GGML_TYPE_F32 && y->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(state) && ggml_is_contiguous(skip) &&
        ggml_is_contiguous(gain) && ggml_is_contiguous(y) && ggml_is_contiguous(op) &&
        state->ne[0] == 3 && ggml_are_same_shape(state, op) &&
        ggml_nelements(skip) == 9 && ggml_nelements(gain) == 3 &&
        state->ne[1] == ggml_nelements(y) && state->ne[2] == 1 && state->ne[3] == 1;
}

static void ggml_cuda_internal_wizza_hc_merge(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * state = dst->src[0];
    const ggml_tensor * skip  = dst->src[1];
    const ggml_tensor * gain  = dst->src[2];
    const ggml_tensor * y     = dst->src[3];
    const int64_t cols = ggml_nelements(y);
    const bool vec4 = (cols % 4 == 0) &&
        (((uintptr_t(state->data) | uintptr_t(y->data) | uintptr_t(dst->data)) & 15) == 0);
    if (vec4) {
        const int64_t n4 = cols / 4;
        const int blocks = int((n4 + 255) / 256);
        const ggml_cuda_kernel_launch_params lp(dim3(blocks), dim3(256), 0, ctx.stream());
        ggml_cuda_kernel_launch(wizza_nc_hc_merge_vec4, lp,
            (const float *) state->data, (const float *) skip->data,
            (const float *) gain->data, (const float *) y->data, (float *) dst->data, n4);
    } else {
        const int blocks = int((cols + 255) / 256);
        const ggml_cuda_kernel_launch_params lp(dim3(blocks), dim3(256), 0, ctx.stream());
        ggml_cuda_kernel_launch(wizza_nc_hc_merge_scalar, lp,
            (const float *) state->data, (const float *) skip->data,
            (const float *) gain->data, (const float *) y->data, (float *) dst->data, cols);
    }
}
