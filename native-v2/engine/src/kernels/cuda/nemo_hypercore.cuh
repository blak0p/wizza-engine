// Shared HyperCore MoE reducer, specialized for NemoChonk's latent space.
// Included in the GGML CUDA registry TU so it uses the worker's current stream.
#include <mutex>
#define WIZZA_NEMO_LATENT_MOE
#include "wizza-native-moe.cuh"
#undef WIZZA_NEMO_LATENT_MOE

static bool wizza_nemo_f32(const ggml_tensor * t) {
    return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t);
}

static bool wizza_nemo_reduce_ok(const ggml_tensor * t) {
    const auto * x = t->src[0];
    const auto * w = t->src[1];
    return wizza_nemo_f32(t) && wizza_nemo_f32(x) && wizza_nemo_f32(w) &&
        t->ne[0] == 768 && t->ne[1] >= 1 && t->ne[1] <= 8 &&
        ggml_nelements(t) == 768*t->ne[1] && x->ne[0] == 768 && x->ne[1] == 10 &&
        ggml_nelements(x) == 10*ggml_nelements(t) && w->ne[0] == 1 &&
        ggml_nelements(w) == 10*t->ne[1];
}

static void wizza_nemo_reduce(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    wizza::kernels::native_moe_combine_multi(
        (const float *) dst->src[0]->data, (const float *) dst->src[1]->data,
        nullptr, (float *) dst->data, 768, 10, int(dst->ne[1]), ctx.stream());
    static std::once_flag reported;
    std::call_once(reported, [] { fprintf(stderr, "[wizza-hc2] Nemo native_moe_combine_multi 768 x 10\n"); });
}

static __global__ void wizza_nemo_write3(const float * mix, const float * gain,
                                         const float * y, float * out, int64_t cols) {
    const int64_t i = int64_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i >= cols) return;
    const float v = y[i];
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        // Keep the two separate roundings of GEMM(k=1) and add.
        out[3*i+j] = __fadd_rn(mix[3*i+j], __fmul_rn(gain[j], v));
    }
}

static bool wizza_nemo_delta_ok(const ggml_tensor * t) {
    return wizza_nemo_f32(t) && wizza_nemo_f32(t->src[0]) &&
        wizza_nemo_f32(t->src[1]) && wizza_nemo_f32(t->src[2]) &&
        ggml_are_same_shape(t, t->src[0]) && t->ne[0] == 3 &&
        ggml_nelements(t->src[1]) == 3 && ggml_nelements(t->src[2]) == t->ne[1] &&
        t->ne[2] == 1 && t->ne[3] == 1;
}

static void wizza_nemo_delta(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int64_t cols = dst->ne[1];
    wizza_nemo_write3<<<unsigned((cols+255)/256), 256, 0, ctx.stream()>>>(
        (const float *) dst->src[0]->data, (const float *) dst->src[1]->data,
        (const float *) dst->src[2]->data, (float *) dst->data, cols);
    CUDA_CHECK(cudaGetLastError());
    static std::once_flag reported;
    std::call_once(reported, [] { fprintf(stderr, "[wizza-hc2] Nemo HC3 fused write\n"); });
}
