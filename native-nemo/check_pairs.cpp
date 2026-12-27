// NemoChonk target expert lookup followed by an independent draft projection.
// Also verifies:
//   - Fused 3-lane Hyper-Connection CUDA ops (wizza_nc_hc_read & wizza_nc_hc_merge) vs FP64
//   - Multi-column MMVQ IQ2_XXS / IQ2_S / IQ2_XS (cols 5 & 8) parity vs single-column (cols 1)
//   - Coalesced multi-column ternary TQ1_0 / PTQ1_0 / TQ2_0 (cols 1,2,4,5,8) & GET_ROWS vs FP64
//   - All 30x30 ordered storage pairs requiring CUDA on both sides.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml-cpu.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <random>

static void check(bool ok, const char * msg = "projection check failed") {
    if (!ok) { std::fprintf(stderr, "%s\n", msg); std::exit(2); }
}

static void check_hc_fused(ggml_backend_t gpu) {
    std::mt19937 rng(2026);
    auto rf = [&]() { return (int(rng() % 4001) - 2000) / 1024.0f; };
    for (int64_t cols : { int64_t(3072), int64_t(3072 * 5), int64_t(3072 * 8), int64_t(3075) }) {
        auto ctx = ggml_init({ 4 << 20, nullptr, true });
        auto state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, cols);
        auto w     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3);
        auto skip  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, 3);
        auto gain  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3);
        auto y     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, cols);

        ggml_tensor * args_r[2] = { state, w };
        auto out_r = ggml_custom_4d(ctx, GGML_TYPE_F32, cols, 1, 1, 1, args_r, 2, nullptr, 1, (void *) "wizza_nc_hc_read");
        ggml_tensor * args_m[4] = { state, skip, gain, y };
        auto out_m = ggml_custom_4d(ctx, GGML_TYPE_F32, 3, cols, 1, 1, args_m, 4, nullptr, 1, (void *) "wizza_nc_hc_merge");

        check(ggml_backend_supports_op(gpu, out_r), "hc_read not supported on CUDA");
        check(ggml_backend_supports_op(gpu, out_m), "hc_merge not supported on CUDA");

        auto graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out_r);
        ggml_build_forward_expand(graph, out_m);
        auto buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        check(buf != nullptr, "hc alloc failed");

        std::vector<float> h_state(3 * cols), h_w(3), h_skip(9), h_gain(3), h_y(cols);
        for (auto & v : h_state) v = rf();
        for (auto & v : h_w)     v = rf();
        for (auto & v : h_skip)  v = rf();
        for (auto & v : h_gain)  v = rf();
        for (auto & v : h_y)     v = rf();

        ggml_backend_tensor_set(state, h_state.data(), 0, ggml_nbytes(state));
        ggml_backend_tensor_set(w,     h_w.data(),     0, ggml_nbytes(w));
        ggml_backend_tensor_set(skip,  h_skip.data(),  0, ggml_nbytes(skip));
        ggml_backend_tensor_set(gain,  h_gain.data(),  0, ggml_nbytes(gain));
        ggml_backend_tensor_set(y,     h_y.data(),     0, ggml_nbytes(y));

        check(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS, "hc compute failed");

        std::vector<float> res_r(cols), res_m(3 * cols);
        ggml_backend_tensor_get(out_r, res_r.data(), 0, ggml_nbytes(out_r));
        ggml_backend_tensor_get(out_m, res_m.data(), 0, ggml_nbytes(out_m));

        for (int64_t c = 0; c < cols; ++c) {
            const double s0 = h_state[3 * c + 0], s1 = h_state[3 * c + 1], s2 = h_state[3 * c + 2];
            const double ref_r = double(h_w[0]) * s0 + double(h_w[1]) * s1 + double(h_w[2]) * s2;
            check(std::abs(ref_r - res_r[c]) <= 1e-5, "hc_read parity mismatch");
            for (int l = 0; l < 3; ++l) {
                const double ref_m = double(h_skip[3 * l + 0]) * s0 + double(h_skip[3 * l + 1]) * s1 +
                                     double(h_skip[3 * l + 2]) * s2 + double(h_gain[l]) * double(h_y[c]);
                check(std::abs(ref_m - res_m[3 * c + l]) <= 1e-5, "hc_merge parity mismatch");
            }
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
}

static void check_iq2_multicol(ggml_backend_t gpu) {
    constexpr int k = 3072, m = 256, max_cols = 8;
    std::mt19937 rng(4242);
    std::vector<float> input(k * max_cols);
    for (auto & v : input) v = (int(rng() % 4001) - 2000) / 2048.0f;

    for (ggml_type type : { GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ2_XS }) {
        // Generate valid quantized weight bytes
        auto w_ctx = ggml_init({ 4 << 20, nullptr, true });
        auto w_probe = ggml_new_tensor_2d(w_ctx, type, k, m);
        std::vector<unsigned char> wbytes(ggml_nbytes(w_probe));
        for (auto & b : wbytes) b = (rng() % 32) + 0x20;
        ggml_free(w_ctx);

        auto run_mm = [&](int cols, const float * x_ptr) {
            auto ctx = ggml_init({ 4 << 20, nullptr, true });
            auto w = ggml_new_tensor_2d(ctx, type, k, m);
            auto x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, cols);
            auto y = ggml_mul_mat(ctx, w, x);
            check(ggml_backend_supports_op(gpu, y), "iq2 mul_mat not supported");
            auto g = ggml_new_graph(ctx);
            ggml_build_forward_expand(g, y);
            auto buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
            check(buf != nullptr, "iq2 alloc failed");
            ggml_backend_tensor_set(w, wbytes.data(), 0, wbytes.size());
            ggml_backend_tensor_set(x, x_ptr, 0, ggml_nbytes(x));
            check(ggml_backend_graph_compute(gpu, g) == GGML_STATUS_SUCCESS, "iq2 compute failed");
            std::vector<float> out(m * cols);
            ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return out;
        };

        std::vector<std::vector<float>> singles;
        for (int c = 0; c < max_cols; ++c) {
            singles.push_back(run_mm(1, input.data() + c * k));
        }
        for (int cols : { 2, 5, 8 }) {
            auto batched = run_mm(cols, input.data());
            double max_abs = 0.0, max_rel = 0.0;
            for (int c = 0; c < cols; ++c) {
                for (int r = 0; r < m; ++r) {
                    const double a = batched[c * m + r], b = singles[c][r];
                    const double diff = std::abs(a - b);
                    const double rel = diff / (std::max(std::abs(a), std::abs(b)) + 1e-6);
                    if (diff > max_abs) max_abs = diff;
                    if (rel > max_rel) max_rel = rel;
                    if (!std::isfinite(a) || diff > 5e-4 + 1e-5 * std::abs(b)) {
                        std::fprintf(stderr, "iq2 mismatch type=%s cols=%d c=%d r=%d batched=%.6g single=%.6g diff=%.6g rel=%.6g\n",
                                     ggml_type_name(type), cols, c, r, a, b, diff, rel);
                        std::exit(2);
                    }
                }
            }
            std::fprintf(stderr, "iq2 ok type=%s cols=%d max_abs=%.3e max_rel=%.3e\n",
                         ggml_type_name(type), cols, max_abs, max_rel);
        }
    }
}

static void project(ggml_backend_t gpu, ggml_type type, int cols,
                    const std::vector<float> & input, FILE *out, int side, bool down = false) {
    const int k = down ? 4096 : (side ? 3072 : 768), m = 256;
    auto ctx = ggml_init({ 4 << 20, nullptr, true });
    auto w = ggml_new_tensor_3d(ctx, type, k, m, side ? 1 : 4);
    ggml_set_name(w, side ? "blk.1.attn_q.weight" : (down ? "blk.4.ffn_down_exps.weight" : "blk.4.ffn_up_exps.weight"));
    auto x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, side ? cols : 1, side ? 1 : cols);
    auto ids = side ? nullptr : ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, cols);
    auto scale = ggml_needs_scale(type) ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1) : nullptr;
    auto y = side ? ggml_mul_mat_ext(ctx, w, x, scale, nullptr) : ggml_mul_mat_id_ext(ctx, w, x, ids, scale, nullptr);
    auto backend = gpu;
    check(ggml_backend_supports_op(backend, y));
    auto graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    check(buf != nullptr);
    std::vector<unsigned char> bytes(ggml_nbytes(w)), copy(bytes.size());
    std::mt19937 rng(822 + type + side);
    for (auto & b : bytes) b = (rng() % 32) + 0x20;
    if (type == GGML_TYPE_MXFP4) for (size_t i = 0; i < bytes.size(); i += ggml_type_size(type)) bytes[i] = 125;
    if (type == GGML_TYPE_IQ1_M) for (size_t i = 0; i < bytes.size(); i += ggml_type_size(type))
        for (size_t j = ggml_type_size(type) - 7; j < ggml_type_size(type); j += 2) bytes[i + j] = 0x33;
    float one = 1.f;
    if (scale) ggml_backend_tensor_set(scale, &one, 0, 4);
    ggml_backend_tensor_set(w, bytes.data(), 0, bytes.size());
    ggml_backend_tensor_get(w, copy.data(), 0, copy.size());
    check(bytes == copy);
    ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
    if (ids) {
        std::vector<int> routes(cols * 2);
        for (int i = 0; i < cols * 2; ++i) routes[i] = (i + 1) % 4;
        ggml_backend_tensor_set(ids, routes.data(), 0, ggml_nbytes(ids));
    }
    check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    std::vector<float> result(ggml_nelements(y));
    ggml_backend_tensor_get(y, result.data(), 0, result.size() * 4);
    bool nonzero = false;
    for (float v : result) { check(std::isfinite(v)); nonzero |= v != 0; }
    check(nonzero);
    if (type == GGML_TYPE_TQ1_0 || type == GGML_TYPE_TQ2_0 || type == GGML_TYPE_PTQ1_0) {
        const auto * traits = ggml_get_type_traits(type);
        std::vector<float> ref(k);
        for (int i = 0; i < cols * (side ? 1 : 2); i++) {
            int bank = side ? 0 : (i + 1) % 4;
            auto xcol = input.data() + k * (side ? i : i / 2);
            for (int j = 0; j < m; j++) {
                traits->to_float(bytes.data() + bank * w->nb[2] + j * w->nb[1], ref.data(), k);
                double sum = 0, abs_sum = 0;
                for (int t = 0; t < k; t++) {
                    double term = double(ref[t]) * xcol[t];
                    sum += term;
                    abs_sum += std::abs(term);
                }
                check(std::abs(sum - result[i * m + j]) <= 1.e-6 + 3.e-6 * abs_sum, "ternary FP64 mismatch");
            }
        }
    }
    if (out) {
        check(std::fwrite(result.data(), 4, result.size(), out) == result.size());
        std::printf(" %s:%s:%d", ggml_type_name(type), backend == gpu ? "cuda" : "cpu", int(w->extra != nullptr && backend == gpu));
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

int main(int argc, char **argv) {
    const bool experts = argc == 3 && !std::strcmp(argv[2], "--experts");
    check(argc == 2 || experts, "usage: wizza-nc-pairs <out.bin> [--experts]");
    auto gpu = ggml_backend_cuda_init(0);
    check(gpu != nullptr, "cuda init failed");

    // 1. Verify fused 3-lane Hyper-Connection CUDA ops (vec4 + scalar)
    check_hc_fused(gpu);
    // 2. Verify multi-column IQ2_XXS / IQ2_S / IQ2_XS parity (cols 2, 5, 8 vs cols 1)
    check_iq2_multicol(gpu);
    // 3. Verify GET_ROWS and all multi-column COLS in {1,2,4,5,8} for TQ1_0 / PTQ1_0 / TQ2_0
    {
        std::mt19937 rng_t(777);
        std::vector<float> inp8(3072 * 8);
        for (auto & v : inp8) v = (int(rng_t() % 4001) - 2000) / 2048.0f;
        for (auto type : { GGML_TYPE_TQ1_0, GGML_TYPE_PTQ1_0, GGML_TYPE_TQ2_0 }) {
            for (int cols : { 2, 4, 8 }) {
                project(gpu, type, cols, inp8, nullptr, 1);
            }
        }
    }
    for (auto type : { GGML_TYPE_TQ1_0, GGML_TYPE_PTQ1_0, GGML_TYPE_TQ2_0 }) {
        constexpr int k = 768;
        auto ctx = ggml_init({ 4 << 20, nullptr, true });
        auto w = ggml_new_tensor_2d(ctx, type, k, 4);
        auto ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 3);
        auto y = ggml_get_rows(ctx, w, ids);
        check(ggml_backend_supports_op(gpu, y));
        auto graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, y);
        auto buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        check(buf != nullptr);
        int selected[] = { 3, 0, 2 };
        std::vector<unsigned char> bytes(ggml_nbytes(w));
        for (size_t i = 0; i < bytes.size(); i++) bytes[i] = (i * 31 + i / 7) % 256;
        for (size_t i = 0; i < bytes.size(); i += ggml_type_size(type)) bytes[i + ggml_type_size(type) - 1] = 0x39;
        ggml_backend_tensor_set(w, bytes.data(), 0, bytes.size());
        ggml_backend_tensor_set(ids, selected, 0, sizeof(selected));
        check(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS);
        std::vector<float> result(k * 3), ref(k * 3);
        ggml_backend_tensor_get(y, result.data(), 0, result.size() * 4);
        for (int row = 0; row < 3; row++)
            ggml_get_type_traits(type)->to_float(bytes.data() + selected[row] * w->nb[1], ref.data() + row * k, k);
        check(result == ref, "ternary GET_ROWS mismatch");
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    auto out = std::fopen(argv[1], "wb");
    check(out != nullptr, "cannot open output file");
    const int types[] = { 0,1,2,3,6,7,8,10,11,12,13,14,16,17,18,19,20,21,22,23,29,30,34,35,39,40,41,42,43,143 };
    std::mt19937 rng(511);
    for (int a : types) for (int b : types) for (int cols : { 1, 5 }) {
        std::vector<float> input((experts ? 4096 : 3072) * cols);
        for (auto & v : input) v = (int(rng() % 4001) - 2000) / 2048.f;
        std::fprintf(stderr, "pair %d %d %d\n", a, b, cols);
        std::printf("%d %d %d", a, b, cols);
        project(gpu, ggml_type(a), cols, input, out, 0);
        // Exercise the down bank at its real input width with independent routing.
        project(gpu, ggml_type(b), cols, input, out, experts ? 0 : 1, experts);
        std::puts("");
        std::fflush(stdout);
    }
    std::fclose(out);
    ggml_backend_free(gpu);
}
