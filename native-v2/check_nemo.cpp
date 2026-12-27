// Link against ggml-base and ggml-cuda. Run alongside the HyperCore Nemo worker DLLs.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static void check(bool ok, const char * what) {
    if (!ok) { std::fprintf(stderr, "Nemo parity failed at %s\n", what); std::exit(2); }
}
int main() {
    auto gpu = ggml_backend_cuda_init(0);
    check(gpu, "cuda");
    std::mt19937 rng(42);
    for (int t = 1; t <= 8; ++t) {
        auto ctx = ggml_init({4 << 20, nullptr, true});
        const int cols = 3072*t;
        auto x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 768, 10, t);
        auto w = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 10, t);
        auto mix = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, cols);
        auto gain = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3);
        auto y = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, cols);
        ggml_tensor * a[] = {x,w}, * b[] = {mix,gain,y};
        auto r = ggml_custom_4d(ctx, GGML_TYPE_F32, 768, t, 1, 1, a, 2, nullptr, 1, (void *) "wizza_nemo_reduce");
        auto h = ggml_custom_4d(ctx, GGML_TYPE_F32, 3, cols, 1, 1, b, 3, nullptr, 1, (void *) "wizza_nemo_delta");
        auto graph = ggml_new_graph(ctx);
        for (auto op : {r,h}) {
            check(ggml_backend_supports_op(gpu, op), "op available");
            ggml_build_forward_expand(graph, op);
        }
        auto buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        check(buf, "allocation");
        auto input = [&](ggml_tensor * z) {
            std::vector<float> v(ggml_nelements(z));
            for (float & e : v) e = (int(rng()%400001) - 200000)/100003.0f;
            ggml_backend_tensor_set(z, v.data(), 0, ggml_nbytes(z));
            return v;
        };
        auto vx=input(x), vw=input(w), vm=input(mix), vg=input(gain), vy=input(y);
        check(ggml_backend_graph_compute(gpu, graph)==GGML_STATUS_SUCCESS, "execute");
        std::vector<float> vr(768*t), vh(3*cols);
        ggml_backend_tensor_get(r,vr.data(),0,ggml_nbytes(r));
        ggml_backend_tensor_get(h,vh.data(),0,ggml_nbytes(h));
        for (int i=0; i<768*t; ++i) {
            float ref = 0.0f;
            for (int j=0; j<10; ++j) {
                int row = (i/768)*10+j;
                ref = std::fma(vx[row*768+i%768],vw[row],ref);
            }
            check(vr[i]==ref, "ordered FMA");
        }
        for (int i=0; i<3*cols; ++i) {
            volatile float delta = vg[i%3]*vy[i/3];
            check(vh[i]==vm[i]+delta, "HC3 separate rounding");
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    ggml_backend_free(gpu);
    std::puts("Nemo CUDA parity passed (T=1..8, 27648 latent and 331776 HC3 values)");
}
