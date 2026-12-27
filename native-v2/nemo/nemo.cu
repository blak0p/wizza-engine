// Single-sequence NemoChonk Nano target, independent of the GGML runtime.
#include <cuda_runtime.h>
#include <cstring>
#include <cuda_fp16.h>
#include <cub/block/block_radix_sort.cuh>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <string>
#include <vector>
#include <unordered_map>
#include <stdexcept>
#include <algorithm>
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "wizza/quant/wizza-quant-common.h"
#include "wizza/kernels/native_moe.hpp"
namespace nemo {
using namespace std;
using byte_t = unsigned char;
constexpr int P = 65536, STATE = 24 * 64 * 128, HIST = 3 * 16896;
constexpr int E = 3072, K = 10, F = 4096, D = 768, V = 262144, C = 16896;
#define CU(call)                                                                                             \
    do {                                                                                                     \
        cudaError_t e_ = (call);                                                                             \
        if (e_ != cudaSuccess)                                                                               \
            throw runtime_error(string(#call) + ": " + cudaGetErrorString(e_));                              \
    } while (0)
__device__ float sum(float a) {
#pragma unroll
    for (int i = 16; i; i /= 2)
        a += __shfl_xor_sync(0xffffffff, a, i);
    return a;
}
__device__ float mx(float a) {
#pragma unroll
    for (int i = 16; i; i /= 2)
        a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, i));
    return a;
}
__device__ float sig(float a) { return 1.f / (1.f + expf(-a)); }
__device__ float silu(float a) { return a * sig(a); }
struct W {
    const byte_t *p;
    int type, n, m, bytes;
    const int *map=nullptr;
    bool tiled=false;
    __device__ int row(int r) const { return map && r>=32768 ? map[r-32768] : r; }
};
#include "formats.cuh"
__device__ int width(int type) {
    switch (type) {
    case 0:
    case 1:
    case 30:
    case 43:
        return 1;
    case 2:
    case 3:
    case 6:
    case 7:
    case 8:
    case 20:
    case 39:
        return 32;
    case 40:
    case 42:
        return 64;
    case 41:
    case 143:
        return 128;
    default:
        return 256;
    }
}
__global__ void generic(W w, const float *x, float *y, int stride, const byte_t **slots) {
    x += blockIdx.z * P; y += blockIdx.z * (w.m == V ? V : P);
    if (slots) slots += blockIdx.z * 2 * K;
    int r = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32, e = blockIdx.y;
    if (r >= w.m)
        return;
    int n = width(w.type), blocks = w.n / n, bytes = w.bytes / blocks;
    const byte_t *row = (slots ? slots[e] : w.p) + size_t(w.row(r)) * w.bytes;
    float partial = 0, vec[256];
    for (int j = lane; j < blocks; j += 32) {
        decode_block(w.type, row + j * bytes, vec, n);
        for (int i = 0; i < n; i++)
            partial += x[e * stride + n * j + i] * vec[i];
    }
    partial = sum(partial);
    if (!lane)
        y[e * w.m + r] = partial;
}
__global__ void embed_any(W w, const int *id, float *out, int lanes) {
    id += blockIdx.z + blockIdx.y; out += blockIdx.z * 3 * E + blockIdx.y * w.n;
    int n = width(w.type), t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= w.n / n)
        return;
    float v[256];
    decode_block(w.type, w.p + size_t(*id) * w.bytes + t * (w.bytes / (w.n / n)), v, n);
    for (int j = 0; j < n; j++)
        for (int l = 0; l < lanes; l++)
            out[(t * n + j) * lanes + l] = v[j];
}

struct alignas(4) Act {
    float scale;
    int q[8];
};
__global__ void quant(const float *x, Act *out, int n) {
    x += blockIdx.z * P; out += blockIdx.z * 2048;
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n)
        return;
    float v = x[i], d = mx(fabsf(v)) / 127.f;
    if ((i & 31) == 0)
        out[i >> 5].scale = float(__float2half(d));
    ((signed char *)out[i >> 5].q)[i & 31] = d ? __float2int_rn(v / d) : 0;
}
__device__ int pack4(const byte_t *p) { return p[0] | (p[1] << 8) | (p[2] << 16) | (unsigned(p[3]) << 24); }
template <int Q> __device__ float dot32(const byte_t *row, int j, const Act &a) {
    [[maybe_unused]] int v = 0;
    if constexpr (Q == 8) {
        const auto &b = ((const block_q8_0 *)row)[j];
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const uint16_t *q = (const uint16_t *)(b.qs + 4 * i);
            v = __dp4a(int(q[0] | (unsigned(q[1]) << 16)), a.q[i], v);
        }
        return float(b.d) * a.scale * v;
    } else if constexpr (Q == 16 || Q == 22 || Q == 17) {
        int u = j % 8;
        float s = 0;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            unsigned signs;
            const uint8_t *g;
            float d;
            if constexpr (Q == 16) {
                const auto &b = ((const block_iq2_xxs *)row)[j / 8];
                const uint16_t *q=b.qs+4*u;
                unsigned bits=q[2]|(unsigned(q[3])<<16);
                signs=(bits>>(7*i))&127;
                unsigned idx=(q[i/2]>>(8*(i%2)))&255;
                g=reinterpret_cast<const byte_t*>(iq2xxs_grid+idx);
                d = float(b.d) * (0.5f + (bits >> 28)) * 0.25f;
            } else if constexpr (Q == 22) {
                const auto &b = ((const block_iq2_s *)row)[j / 8];
                int idx = b.qs[4 * u + i] | (((b.qh[u] >> (2 * i)) & 3) << 8);
                signs = b.qs[32 + 4 * u + i];
                g = (const byte_t *)(iq2s_grid + idx);
                d = float(b.d) * (.5f + ((b.scales[u] >> (4 * (i / 2))) & 15)) * .25f;
            } else {
                const auto &b = ((const block_iq2_xs *)row)[j / 8];
                int idx = b.qs[4 * u + i];
                signs = idx >> 9;
                g = (const byte_t *)(iq2xs_grid + (idx & 511));
                d = float(b.d) * (.5f + ((b.scales[u] >> (4 * (i / 2))) & 15)) * .25f;
            }
            int z = 0;
#pragma unroll
            for (int l = 0; l < 2; l++) {
                unsigned mask;
                if constexpr (Q==22)
                    mask=~__vcmpeq4(0, ((signs >> (4 * l)) * 0x01010101u) & 0x08040201u);
                else mask=unsigned(ksigns64[signs]>>(32*l));
                unsigned word=reinterpret_cast<const unsigned*>(g)[l]^mask;
                // Every IQ2_XXS grid byte is nonzero. Negating a byte via
                // complement plus one therefore cannot carry into its neighbor.
                unsigned t=Q==16 ? word+(mask&0x01010101u) : __vsub4(word,mask);
                z = __dp4a(int(t), a.q[2 * i + l], z);
            }
            s += z * d;
        }
        return s * a.scale;
    } else if constexpr (Q == 10) {
        const byte_t *b = row + (j / 8) * 84;
        float d = float(*(const half *)(b + 80)), m = float(*(const half *)(b + 82));
        const byte_t *q = b + 16 + 32 * ((j >> 2) & 1);
        float s = 0;
#pragma unroll
        for (int k = 0; k < 2; k++) {
            int sc = b[(j % 8) * 2 + k], z = 0, ys = 0;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                int l = k * 4 + i;
                int val = (unsigned(pack4(q + 4 * l)) >> (2 * (j % 4))) & 0x03030303u;
                z = __dp4a(val, a.q[l], z);
                ys = __dp4a(0x01010101, a.q[l], ys);
            }
            s += d * (sc & 15) * z - m * (sc >> 4) * ys;
        }
        return s * a.scale;
    } else if constexpr (Q == 2) {
        const auto &b = ((const block_q4_0 *)row)[j];
#pragma unroll
        for (int i = 0; i < 8; i++) {
            int q = (unsigned(pack4(b.qs + (i % 4) * 4)) >> (4 * (i / 4))) & 0x0f0f0f0f;
            v = __dp4a(int(__vsub4(q, 0x08080808)), a.q[i], v);
        }
        return float(b.d) * a.scale * v;
    } else
        return 0;
}
// Reuse each dense Q8 weight across token rows without changing the
// accumulation order or quantizing a second time.
template<int N>
__global__ void q8_tile(W w, const Act *a, float *y) {
    int r=(blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x%32;
    if (r>=w.m) return;
    auto row=w.p + size_t(w.row(r))*w.bytes;
    float acc[N]={};
    for (int j=lane; j<w.n/32; j+=32) {
#pragma unroll
        for (int t=0; t<N; ++t) acc[t]+=dot32<8>(row,j,a[t*2048+j]);
    }
#pragma unroll
    for (int t=0; t<N; ++t) {
        float v=sum(acc[t]);
        if (!lane) y[t*(w.m==V?V:P)+r]=v;
    }
}
// Keep each group of 32 original Q8_0 blocks in exactly 1088 bytes.
// Store scales and DP4A words in separate warp-contiguous stripes.
__global__ void stripe_q8(byte_t *data) {
    __shared__ unsigned short raw[32*17];
    auto group=data+size_t(blockIdx.x)*1088;
    int t=threadIdx.x;
    for(int i=t;i<544;i+=256) raw[i]=reinterpret_cast<unsigned short*>(group)[i];
    __syncthreads();
    if(t<32) reinterpret_cast<unsigned short*>(group)[t]=raw[t*17];
    int j=(t%32)*17+1+(t/32)*2;
    reinterpret_cast<unsigned*>(group+64)[t]=raw[j]|(unsigned(raw[j+1])<<16);
}

template<int N>
__global__ void striped_q8(W w,const Act *a,float *y) {
    int r=blockIdx.x*8+threadIdx.x/32, lane=threadIdx.x%32;
    if(r>=w.m) return;
    const auto row=w.p+size_t(w.row(r))*w.bytes;
    float acc[N]={};
    for(int j=lane;j<w.n/32;j+=32) {
        auto group=row+size_t(j/32)*1088;
        float d=float(reinterpret_cast<const half*>(group)[lane]);
        int v[N]={};
#pragma unroll
        for(int i=0;i<8;i++) {
            int z=reinterpret_cast<const int*>(group+64)[i*32+lane];
#pragma unroll
            for(int t=0;t<N;t++)
                v[t]=__dp4a(z,a[t*2048+j].q[i],v[t]);
        }
#pragma unroll
        for(int t=0;t<N;t++) acc[t]+=d*a[t*2048+j].scale*v[t];
    }
#pragma unroll
    for(int t=0;t<N;t++) {
        float z=sum(acc[t]);
        if(!lane)y[t*(w.m==V?V:P)+r]=z;
    }
}

template <int Q,int Groups=0>
__global__ void linear(W w, const float *x, const Act *a, float *y, int stride, const byte_t **slots) {
    x += blockIdx.z * P; a += blockIdx.z * 2048; y += blockIdx.z * (w.m == V ? V : P);
    if (slots) slots += blockIdx.z * 2 * K;
    int r = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32, e = blockIdx.y;
    if (r >= w.m)
        return;
    const byte_t *row = (slots ? slots[e] : w.p) + size_t(w.row(r)) * w.bytes;
    float s = 0;
    if constexpr (Q == 0 || Q == 1 || Q == 30) {
        for (int i = lane; i < w.n; i += 32) {
            float v = Q == 0   ? ((const float *)row)[i]
                      : Q == 1 ? float(((const half *)row)[i])
                               : __uint_as_float(unsigned(((const uint16_t *)row)[i]) << 16);
            s += v * x[e * stride + i];
        }
    } else {
        for (int j = lane; j < (Groups ? Groups : w.n / 32); j += 32)
            s += dot32<Q>(row, j, a[e * (stride / 32) + j]);
    }
    s = sum(s);
    if (lane == 0)
        y[e * w.m + r] = s;
}
__global__ void embed(W w, int *in, float *state) {
    in += blockIdx.z; state += blockIdx.z * 3 * E;
    int i = blockIdx.x * 256 + threadIdx.x;
    auto &b = ((const block_q8_0 *)(w.p + size_t(*in) * w.bytes))[i / 32];
    float v = float(b.d) * b.qs[i & 31];
    state[3 * i] = state[3 * i + 1] = state[3 * i + 2] = v;
}
__device__ float blocksum(float a) {
    __shared__ float tmp[32];
    int i = threadIdx.x;
    a = sum(a);
    if (i % 32 == 0)
        tmp[i / 32] = a;
    __syncthreads();
    float v = sum(i % 32 < blockDim.x / 32 ? tmp[i % 32] : 0.f);
    __syncthreads();
    return v;
}
__global__ void norm(const float *x, const float *read, const float *weight, float *out, int n, float eps,
                     const float *bias = nullptr, int pitch = P) {
    x += blockIdx.z * (read ? 3 * E : P); out += blockIdx.z * pitch;
    int j = threadIdx.x;
    float v = 0;
    float m = 0;
    if (bias) {
        for (int i = j; i < n; i += blockDim.x)
            m += x[i];
        m = blocksum(m) / n;
    }
    for (int i = j; i < n; i += blockDim.x) {
        float t =
            read ? fmaf(read[0], x[3 * i], fmaf(read[1], x[3 * i + 1], read[2] * x[3 * i + 2])) : x[i] - m;
        out[i] = t;
        v += t * t;
    }
    float f = rsqrtf(blocksum(v) / n + eps);
    for (int i = j; i < n; i += blockDim.x)
        out[i] = out[i] * f * weight[i] + (bias ? bias[i] : 0.f);
}
__global__ void merge(float *s, const half *mix, const float *w, const float *x, const float *z) {
    s += blockIdx.z * 3 * E; x += blockIdx.z * P; if(z) z += blockIdx.z * P;
    int i = blockIdx.x * 256 + threadIdx.x;
    float u = x[i] + (z ? z[i] : 0.f), a = float(__float2half(s[i * 3])),
          b = float(__float2half(s[i * 3 + 1])), c = float(__float2half(s[i * 3 + 2]));
#pragma unroll
    for (int l = 0; l < 3; l++) {
        float h = a * float(mix[3 * l]) + b * float(mix[3 * l + 1]) + c * float(mix[3 * l + 2]);
        s[3 * i + l] = __fadd_rn(float(__float2half(h)), __fmul_rn(w[l], u));
    }
}
__global__ void act(float *x) {
    x += blockIdx.z * P;
    int i = blockIdx.x * 256 + threadIdx.x;
    float y = fmaxf(0.f, 16.f * tanhf(x[i] / 16.f));
    x[i] = y * y;
}
__global__ void conv(float *x, float *hist, const float *w, float *next) {
    int i = blockIdx.x * 256 + threadIdx.x;
    hist += 3 * i;
    w += 4 * i;
    float y = w[0] * hist[0] + w[1] * hist[1] + w[2] * hist[2] + w[3] * x[i];
    next += 3 * i;
    next[0] = hist[1];
    next[1] = hist[2];
    next[2] = x[i];
    x[i] = silu(y);
}
__global__ void l2(float *x) {
    x += blockIdx.z * P;
    int i = blockIdx.x * 128 + threadIdx.x;
    float a = x[i];
    x[i] = a * rsqrtf(blocksum(a * a) + 1e-6f);
}
__global__ void gdp(float *state, const float *x, const float *alpha, const float *beta, const float *A,
                    const float *dt, float *out, float *next) {
    int h = blockIdx.y, i = blockIdx.x * 8 + threadIdx.x / 32, l = threadIdx.x % 32;
    float b = alpha[h] + dt[h], g = expf(A[h] * (b > 20.f ? b : log1pf(expf(b))));
    state += (64 * h + i) * 128;
    next += (64 * h + i) * 128;
    float s[4];
#pragma unroll
    for (int r = 0; r < 4; r++)
        s[r] = state[l + 32 * r] * g;
#pragma unroll
    for (int t = 0; t < 3; t++) {
        const float *k = x + 3072 + (24 * t + h) * 128;
        float dot = 0;
#pragma unroll
        for (int r = 0; r < 4; r++)
            dot += k[l + 32 * r] * s[r];
        float dv = (x[12288 + (24 * t + h) * 64 + i] - sum(dot)) * sig(beta[t * 24 + h]);
#pragma unroll
        for (int r = 0; r < 4; r++)
            s[r] += dv * k[l + 32 * r];
    }
    float v = 0;
#pragma unroll
    for (int r = 0; r < 4; r++) {
        v += x[h * 128 + l + 32 * r] * s[r];
        next[l + 32 * r] = s[r];
    }
    v = sum(v);
    if (!l)
        out[h * 64 + i] = v * 0.08838834764831845f;
}
__global__ void gated(float *x, const float *gate, const float *w) {
    x += blockIdx.z * P; gate += blockIdx.z * P;
    int i = blockIdx.x * 64 + threadIdx.x;
    float t = x[i] * silu(gate[i]);
    float f = rsqrtf(blocksum(t * t) / 64 + 1e-5f);
    x[i] = t * f * w[i];
}

__device__ int maxloc(float v, int id) {
    float m = mx(v);
    int t = v == m ? id : INT_MAX;
    for (int i = 16; i; i /= 2)
        t = min(t, __shfl_xor_sync(0xffffffff, t, i));
    return t;
}
__global__ void top(const float *x, int *ids, float *vals, int n) {
    x += blockIdx.z * (vals ? V : P); ids += blockIdx.z * 1025; if(vals) vals += blockIdx.z * P;
    __shared__ float a[32];
    __shared__ int b[32];
    int j = threadIdx.x, t = blockIdx.x * blockDim.x + j;
    float v = t < n ? x[t] : -INFINITY;
    int p = maxloc(v, t);
    v = mx(v);
    if (j % 32 == 0) {
        a[j >> 5] = v;
        b[j >> 5] = p;
    }
    __syncthreads();
    if (j < 32) {
        float u = j < blockDim.x / 32 ? a[j] : -INFINITY;
        int z = maxloc(u, j < blockDim.x / 32 ? b[j] : INT_MAX);
        float m = mx(u);
        if (!j) {
            ids[blockIdx.x] = z;
            if (vals)
                vals[blockIdx.x] = m;
        }
    }
}
__global__ void route(float *logit, const float *bias, int *ids, float *weights) {
    logit += blockIdx.z * P; ids += blockIdx.z * K; weights += blockIdx.z * K;
    int l = threadIdx.x;
    float v[16], s[16], den = 0;
#pragma unroll
    for (int i = 0; i < 16; i++) {
        v[i] = sig(logit[32 * i + l]);
        s[i] = v[i] + bias[32 * i + l];
    }
    for (int k = 0; k < 10; k++) {
        int j = 0;
#pragma unroll
        for (int i = 1; i < 16; i++)
            if (s[i] > s[j])
                j = i;
        int id = maxloc(s[j], 32 * j + l);
        float w = __shfl_sync(0xffffffff, v[j], id % 32);
        den += w;
        if (l == id % 32)
            s[j] = -INFINITY;
        if (!l) {
            ids[k] = id;
            weights[k] = w;
        }
    }
    __syncwarp();
    if (l < 10)
        weights[l] = weights[l] / fmaxf(den, 6.103515625e-5f) * 3.16f;
}
// Routing is exact. Cache scores affect eviction only, never expert selection.
// A temporary slot belongs to one device KV allocation. "until" is
// the first token whose KV bytes would overlap the slot.
struct Spare { byte_t *ptr; int until; };
struct Bank {
    int *keys, *age;
    byte_t *pool;
    int count;
    const Spare *spare=nullptr;
    int fixed=0;
};
__global__ void select_slots(Bank b, int *ids, int *dest, int *miss, int *step, int *stats) {
    __shared__ int age[512], hit[10];
    int t = threadIdx.x;
    if (t < 10)
        hit[t] = -1;
    __syncthreads();
    for (int j = t; j < b.count; j += 128) {
        int key = b.keys[j], a = b.age[j];
#pragma unroll
        for (int k = 0; k < K; k++)
            if (ids[k] == key) {
                hit[k] = j;
                a = *step + 1;
            }
        age[j] = a;
    }
    __syncthreads();
    // One writer per ordered launch on the transfer stream. Include cache reuse
    // within a batch and speculative work even when its suffix is rejected.
    if (!t) {
        int hits = 0;
        for (int k = 0; k < K; k++) hits += hit[k] >= 0;
        stats[0] += hits;
        stats[1] += K;
    }
    if (t < 32) {
        for (int k = 0; k < K; k++) {
            int slot = hit[k];
            if (slot < 0) {
                int val = INT_MAX;
                for (int j = t; j < b.count; j += 32)
                    val = min(val, age[j] * 512 + j);
                for (int x = 16; x; x >>= 1)
                    val = min(val, __shfl_xor_sync(0xffffffff, val, x));
                slot = val % 512;
                if (!t) {
                    age[slot] = *step + 1;
                    b.keys[slot] = ids[k];
                }
                __syncwarp();
            }
            if (!t) {
                dest[k] = slot;
                miss[k] = (hit[k] < 0);
                b.age[slot] = *step + 1;
            }
        }
    }
}
// Protect the whole batch before assigning misses. Repeated IDs in the
// batch share one transfer. Rank victims concurrently for small banks.
template<int N>
__global__ void select_batch(Bank b,const int *ids,int *dest,int *miss,
                             const int *epoch,int *stats,int n,const int *step=nullptr) {
    static_assert(N==128 && K==10, "cache rank and ballot layout");
    __shared__ int first[512], slot[512], pending[8*K], wanted;
    __shared__ unsigned scores[N];
    int t=threadIdx.x;
    int now=*epoch;
    for(int j=t;j<512;j+=N) {first[j]=INT_MAX;slot[j]=-1;}
    __shared__ int counts[3];
    __syncthreads();
    int id=t<n ? ids[t] : 0;
    if(t<n) atomicMin(first+id,t);
    __syncthreads();
    unsigned score=~0u;
    if(t<b.count && b.spare && t>=b.fixed && *step+n/K>b.spare[t-b.fixed].until) {
        // Invalidate even if this speculative suffix is later discarded.
        // The next batch may be shorter and expose the same storage again.
        b.keys[t]=-1;
        b.age[t]=0;
    } else if(t<b.count) {
        int key=b.keys[t];
        int last=b.age[t];
        if(key>=0 && first[key]!=INT_MAX) {
            slot[key]=t;
            // Reward a recent hit for roughly half a bank turnover,
            // capped at two turnovers so that stale experts still age out.
            b.age[t]=min(now+b.count/5,max(last,now)+max(1,b.count/18));
        } else {
            score=(unsigned(last)<<9)|t;
        }
    }
    scores[t]=score;
    __syncthreads();
    bool fetch=t<n && first[id]==t && slot[id]<0;
    unsigned mask=__ballot_sync(0xffffffff,fetch);
    int warp=t/32, lane=t%32;
    if(!lane && warp<3) counts[warp]=__popc(mask);
    __syncthreads();
    if(t<n) miss[t]=fetch;
    if(fetch) {
        int prior=__popc(mask & ((1u<<lane)-1u));
        if(warp>=1) prior+=counts[0];
        if(warp>=2) prior+=counts[1];
        pending[prior]=id;
    }
    if(!t) {
        wanted=counts[0]+counts[1]+counts[2];
        stats[0]+=n-wanted;
        stats[1]+=n;
    }
    __syncthreads();
    if(score!=~0u && wanted) {
        int rank=0;
#pragma unroll 8
        for(int j=0;j<N;j++) rank+=scores[j]<score;
        if(rank<wanted) {
            int key=pending[rank];
            slot[key]=t;
            b.age[t]=now;
            b.keys[t]=key;
        }
    }
    __syncthreads();
    if(t<n) dest[t]=slot[id];
}
__global__ void fetch(Bank b, const byte_t *up, const byte_t *dn, int a, int c, const int *ids,
                      const int *dest, const int *miss, const byte_t **slots) {
    ids += blockIdx.z * K; dest += blockIdx.z * K; miss += blockIdx.z * K; slots += blockIdx.z * 2 * K;
    int k = blockIdx.y;
    int slot=dest[k];
    auto p=(b.spare && slot>=b.fixed) ? b.spare[slot-b.fixed].ptr : b.pool+size_t(slot)*(a+c);
    if (!blockIdx.x && !threadIdx.x) {
        slots[k] = p;
        slots[k + K] = p + a;
    }
    if (!miss[k])
        return;
    int id = ids[k];
    auto x = (const int4 *)(up + size_t(id) * a);
    auto y = (const int4 *)(dn + size_t(id) * c);
    for (int j = blockIdx.x * 256 + threadIdx.x; j < (a + c) / 16; j += gridDim.x * 256)
        ((int4 *)p)[j] = j < a / 16 ? x[j] : y[j - a / 16];
}
__global__ void append(half *kv, const float *k, const float *v, const float *idx, int *step) {
    k += blockIdx.z * P; v += blockIdx.z * P; idx += blockIdx.z * P; step += blockIdx.z;
    int i = threadIdx.x;
    auto p = kv + size_t(*step) * 640;
    p[i] = __float2half(k[i]);
    p[i + 256] = __float2half(v[i]);
    if (i < 128)
        p[i + 512] = __float2half(idx[i]);
}
__global__ void score(const half *kv, const float *q, const float *w, float *s, int *step, int ctx) {
    q += blockIdx.z * P; w += blockIdx.z * P; s += size_t(blockIdx.z) * ctx; step += blockIdx.z;
    int lane = threadIdx.x % 32;
    for (int t = blockIdx.x * 8 + threadIdx.x / 32; t <= *step; t += gridDim.x * 8) {
        float r = 0;
        for (int j = 0; j < 4; j++) {
            float x = 0;
            for (int i = lane; i < 128; i += 32)
                x += q[128 * j + i] * float(kv[640 * t + 512 + i]);
            r += fmaxf(0.f, sum(x)) * w[j];
        }
        if (!lane)
            s[t] = r;
    }
}
__device__ unsigned ordered(float f) {
    auto u = __float_as_uint(f);
    return u & 0x80000000u ? ~u : u ^ 0x80000000u;
}
__global__ void shortlist(const float *s, int *ids, int *step, int ctx) {
    s += size_t(blockIdx.z) * ctx; ids += blockIdx.z * 2048; step += blockIdx.z;
    __shared__ int count;
    int n = *step + 1, j = threadIdx.x;
    // Read a tile once for every radix pass. Keep the fallback for positions
    // beyond 8K. One thread owns each original 1024-strided column.
    constexpr int CACHED=8;
    unsigned values[CACHED];
#pragma unroll
    for(int i=0;i<CACHED;++i) {
        int a=j+i*1024;
        values[i]=a<n ? ordered(s[a]) : 0u;
    }
    unsigned key=0;
    for(int i=31;i>=0;--i) {
        unsigned v=key|(1u<<i);
        int c=0;
#pragma unroll
        for(int k=0;k<CACHED;++k) c+=values[k]>=v;
        for(int a=j+CACHED*1024;a<n;a+=1024) c+=ordered(s[a])>=v;
        if(blocksum(float(c))>=2048) key=v;
    }
    // Stable rank instead of atomic arrival order: reduction order must be
    // identical when the verifier and the scalar path schedule different CTAs.
    __shared__ int warp_base[32];
    const int lane=j%32, warp=j/32;
    int total=0;
    for (int a=j; a<n; a+=blockDim.x) total += ordered(s[a])>key;
    int prefix=total;
    for (int offset=1; offset<32; offset*=2) {
        int prev=__shfl_up_sync(0xffffffff, prefix, offset);
        if (lane>=offset) prefix+=prev;
    }
    if (lane==31) warp_base[warp]=prefix;
    __syncthreads();
    if (!warp) {
        int before=warp_base[lane];
        int v=before;
        for (int offset=1; offset<32; offset*=2) {
            int prev=__shfl_up_sync(0xffffffff,v,offset);
            if (lane>=offset) v+=prev;
        }
        warp_base[lane]=v-before;
        if (lane==31) count=v;
    }
    __syncthreads();
    int at=warp_base[warp]+prefix-total;
    for (int a=j; a<n; a+=blockDim.x)
        if (ordered(s[a])>key) ids[at++]=a;
    // Resolve ties in ascending position order, including all-equal
    // scores. Every lane participates in the same barriers.
    __syncthreads();
    int filled=count;
    for(int tile=0;tile<n && filled<2048;tile+=1024) {
        int a=tile+j;
        unsigned mask=__ballot_sync(0xffffffff, a<n && ordered(s[a])==key);
        if(lane==31) warp_base[warp]=__popc(mask);
        __syncthreads();
        if(!warp) {
            int v=warp_base[lane];
#pragma unroll
            for(int d=1;d<32;d*=2) {
                int prev=__shfl_up_sync(0xffffffff,v,d);
                if(lane>=d) v+=prev;
            }
            warp_base[lane]=v;
        }
        __syncthreads();
        int dst=filled+(warp ? warp_base[warp-1]:0)+__popc(mask & ((1u<<lane)-1u));
        if((mask>>lane & 1) && dst<2048) ids[dst]=a;
        filled+=warp_base[31];
        __syncthreads();
    }
}
__global__ void attend(const half *kv, const float *q, float *out, const int *ids, int *step) {
    q += blockIdx.z * P; out += blockIdx.z * P; if(ids) ids += blockIdx.z * 2048; step += blockIdx.z;
    __shared__ float s[2048], m[8];
    int j = threadIdx.x, h = blockIdx.x, n = min(2048, *step + 1);
    float a = -INFINITY;
    for (int t = j / 32; t < n; t += 8) {
        int k = ids ? ids[t] : t;
        float v = 0;
        for (int i = j % 32; i < 256; i += 32)
            v += q[h * 256 + i] * float(kv[k * 640 + i]);
        v = sum(v) * .0625f;
        if (j % 32 == 0)
            s[t] = v;
        a = fmaxf(a, v);
    }
    if (j % 32 == 0)
        m[j / 32] = a;
    __syncthreads();
    a = mx(m[j % 8]);
    float den = 0;
    for (int i = j; i < n; i += 256) {
        float r = expf(s[i] - a);
        s[i] = r;
        den += r;
    }
    den = blocksum(den);
    // Stage independent memory reads while preserving the old FMA order.
    float v=0;
    int t=0;
    for(;t+16<=n;t+=16) {
        float vals[16];
#pragma unroll
        for(int r=0;r<16;r++)
            vals[r]=float(kv[(ids?ids[t+r]:t+r)*640+256+j]);
#pragma unroll
        for(int r=0;r<16;r++) v+=s[t+r]*vals[r];
    }
    for(;t<n;t++) v+=s[t]*float(kv[(ids?ids[t]:t)*640+256+j]);
    out[h * 256 + j] = v / den;
}
#include "draft_kernels.cuh"
struct Layer {
    float *hist = nullptr, *state = nullptr;
    half *kv = nullptr;
    Bank cache{};
    float *branch = nullptr;
};
struct Engine {
    cudaStream_t stream{}, transfer{};
    int *host_ids=nullptr;
    float *host_scores=nullptr;
    struct Proposals { int ids[B-1]; float prob[B-1]; } *host_draft=nullptr;
    template<class T> void pin(T *&p,size_t count) {
        CU(cudaMallocHost(reinterpret_cast<void**>(&p),sizeof(T)*count));
        host.push_back(p);
    }
    cudaEvent_t route_ready{}, experts_ready{}, completed{};
    // Use a private blocking event for longer GPU work. No global changes
    // to CUDA scheduling. Keep short commits on the low-latency path.
    bool sleep_target=true;
    void wait_target() {
        if(!sleep_target) {
            CU(cudaStreamSynchronize(stream));
            return;
        }
        CU(cudaEventRecord(completed,stream));
        CU(cudaEventSynchronize(completed));
    }
    unordered_map<string, W> model;
    vector<void *> gpu, host;
    cudaGraphExec_t graphs[2][2]{};
    int ctx = 0, pos = 0, lanes = 1, width_max = 1, pending = 0;
    int *stats, *epoch, clock = 0, slot_count = 0, routed = 0;
    cudaGraphExec_t batches[2][4]{}; // short/long x (prefill or proposal count)
    dim3 grid(int x, int y=1) const { return dim3(x, y, lanes); }
    int *step, *in, *ids, *dest, *miss, *idx, *answer;
    float *tmp, *st, *scorebuf, *weights;
    Act *quantbuf;
    const byte_t **slots;
    Layer l[40]{};
    string prefix;
    W wt(string name) { return model.at(prefix + name); }
    const float *f(string k) {
        auto w = wt(k);
        if (w.type != 0)
            throw runtime_error(k);
        return (const float *)w.p;
    }
    template <class T> T *alloc(size_t n, int init = 0) {
        T *p;
        CU(cudaMalloc((void **)&p, n * sizeof(T)));
        gpu.push_back((void *)p);
        CU(cudaMemset(p, init, n * sizeof(T)));
        return p;
    }
    ~Engine() {
        if (stream) {
            cudaStreamCaptureStatus status{};
            if (cudaStreamIsCapturing(stream, &status) == cudaSuccess &&
                status != cudaStreamCaptureStatusNone) {
                cudaGraph_t graph{};
                cudaStreamEndCapture(stream, &graph);
                if (graph)
                    cudaGraphDestroy(graph);
            }
            cudaStreamSynchronize(stream);
        }
        if (transfer)
            cudaStreamSynchronize(transfer);
        for (auto &aa : graphs)
            for (auto a : aa)
                if (a)
                    cudaGraphExecDestroy(a);
        for (auto &pair : batches)
            for (auto g : pair) if (g) cudaGraphExecDestroy(g);
        for (auto g : drafter) if(g) cudaGraphExecDestroy(g);
        for (auto g : commits) if(g) cudaGraphExecDestroy(g);
        for (auto p : gpu)
            cudaFree(p);
        for (auto p : host)
            cudaFreeHost(p);
        if (stream)
            cudaStreamDestroy(stream);
        if (transfer)
            cudaStreamDestroy(transfer);
        if (completed) cudaEventDestroy(completed);
        if (route_ready)
            cudaEventDestroy(route_ready);
        if (experts_ready)
            cudaEventDestroy(experts_ready);
    }
    size_t space = 0, cache_bytes = 0;
    void plan(int context, size_t minimum, bool use_draft) {
        if (context < 1 || context > 1048576)
            throw runtime_error("invalid context");
        draft = use_draft;
        size_t free, total;
        CU(cudaMemGetInfo(&free, &total));
        size_t need = minimum + (1024ull << 20);
        if (free <= need)
            throw runtime_error("not enough VRAM for the requested expert pair");
        space = free - need;
    }
    template <class T> T *kv_buffer(size_t n) {
        if (space >= n * sizeof(T)) {
            space -= n * sizeof(T);
            return alloc<T>(n);
        }
        void *h;
        T *p;
        CU(cudaHostAlloc(&h, n * sizeof(T), cudaHostAllocMapped));
        host.push_back(h);
        CU(cudaHostGetDevicePointer(&p, h, 0));
        return p;
    }
    void add(string key, int ty, int n, int m, const void *data, size_t size, bool expert) {
        if (!size || n < 1 || m < 1 || size % (size_t(m) * (expert ? 512 : 1)))
            throw runtime_error("bad shape " + key);
        byte_t *p;
        if (expert || key == "token_embd.weight" || (size > space && size >= (1 << 20))) {
            void *h;
            CU(cudaHostAlloc(&h, size, cudaHostAllocMapped));
            host.push_back(h);
            memcpy(h, data, size);
            CU(cudaHostGetDevicePointer(&p, h, 0));
        } else {
            space -= min(size, space);
            p = alloc<byte_t>(size);
            CU(cudaMemcpy(p, data, size, cudaMemcpyHostToDevice));
        }
        W w{p,ty,n,m,int(size/m/(expert?512:1))};
        if(!expert && ty==8 && n%1024==0 && w.bytes==n/32*34 &&
           key!="token_embd.weight" && key.rfind("d.",0)!=0) {
            cudaPointerAttributes attrib{};
            CU(cudaPointerGetAttributes(&attrib,p));
            if(attrib.type==cudaMemoryTypeDevice) {
                stripe_q8<<<unsigned(size/1088),256>>>(p);
                CU(cudaGetLastError());
                w.tiled=true;
            }
        }
        model[key]=w;
    }
    // Available for the next scalar step. Verification retires slots for
    // its entire proposed prefix before any expert writes are launched.
    vector<std::pair<int,size_t>> spare_sizes;
    void lend_kv() {
        // No new weight buffers. Borrow inactive tails from device-only,
        // non-wrapping KV storage. A permanent bank can serve the entire
        // batch by itself, including the final position of the full context.
        if(ctx<=4096 || slot_count>=128) return;
        struct Tail {byte_t *p; size_t row, end;};
        vector<Tail> tails;
        auto add_tail=[&](half *ptr,size_t row) {
            if(!ptr || find(gpu.begin(),gpu.end(),static_cast<void*>(ptr))==gpu.end()) return;
            tails.push_back({reinterpret_cast<byte_t*>(ptr),row,row*ctx});
        };
        for(auto &z:l) add_tail(z.kv,640*sizeof(half));
        if(draft) add_tail(dkv[4],2048*sizeof(half));
        if(tails.empty()) return;
        vector<Spare> extra[40];
        bool more=true;
        size_t bytes=0,slots=0;
        while(more) {
            more=false;
            for(int i=0;i<40;i++) {
                auto &b=l[i].cache;
                if(!b.count || b.count+extra[i].size()>=128) continue;
                prefix="blk."+to_string(i)+".";
                size_t n=wt("ffn_up_exps.weight").bytes*F+wt("ffn_down_exps.weight").bytes*D;
                if(!n || n%16) continue;
                Tail *best=nullptr;
                for(auto &t:tails) {
                    if(t.end<4096*t.row+n) continue;
                    if(!best || (t.end-n)/t.row>(best->end-n)/best->row) best=&t;
                }
                if(!best) continue;
                best->end-=n;
                extra[i].push_back({best->p+best->end,int(best->end/best->row)});
                spare_sizes.emplace_back(int(best->end/best->row),n);
                bytes+=n;slots++;more=true;
            }
        }
        for(int i=0;i<40;i++) if(!extra[i].empty()) {
            auto &b=l[i].cache;
            auto p=alloc<Spare>(extra[i].size());
            CU(cudaMemcpy(p,extra[i].data(),extra[i].size()*sizeof(Spare),cudaMemcpyHostToDevice));
            b.spare=p;b.fixed=b.count;b.count+=int(extra[i].size());
        }
        fprintf(stderr,"[nemo-native] temporary expert slots %zu, up to %zu MiB from idle KV tails\n",slots,bytes>>20);
    }
    void init(int maxctx) {
        ctx = maxctx;
        pin(host_ids,B*1025);
        if (draft) {
            pin(host_draft,1);
            pin(host_scores,B*V);
        }
        CU(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CU(cudaStreamCreateWithFlags(&transfer, cudaStreamNonBlocking));
        CU(cudaEventCreateWithFlags(&completed,cudaEventDisableTiming|cudaEventBlockingSync));
        CU(cudaEventCreateWithFlags(&route_ready, cudaEventDisableTiming));
        CU(cudaEventCreateWithFlags(&experts_ready, cudaEventDisableTiming));
        size_t available, total_vram;
        CU(cudaMemGetInfo(&available, &total_vram));
        // Keep room for recurrent checkpoints and expert working sets.
        width_max = available >= (3072ull << 20) ? (draft ? B : 8) : 1;
        int m = width_max;
        tmp = alloc<float>(max(draft ? 36 : 24, 12*m) * P);
        stats = alloc<int>(2);
        epoch = alloc<int>(1);
        st = alloc<float>(m * 3 * E);
        step = alloc<int>(m * 1);
        in = alloc<int>(m * 1);
        ids = alloc<int>(m * 10);
        dest = alloc<int>(m * 10);
        miss = alloc<int>(m * 10);
        idx = alloc<int>(m * 2048);
        answer = alloc<int>(m * 1025);
        scorebuf = alloc<float>(m * ctx);
        weights = alloc<float>(m * 10);
        slots = alloc<const byte_t *>(m * 20);
        quantbuf = alloc<Act>(max(m, draft ? B : 1) * 2048);
        if (draft) {
            taps = alloc<float>(m * 5 * E);
            candidates = alloc<int>(B + 3 + 64*(B-1));
            draft_map=alloc<int>(B*EXTRA);
            for (int i = 0; i < 5; i++)
                dkv[i] = kv_buffer<half>(size_t(capacity(i)) * 2048);

        }
        size_t per = 0;
        for (int i = 0; i < 40; i++) {
            prefix = "blk." + to_string(i) + ".";
            if (model.count(prefix + "ssm_a.weight")) {
                l[i].hist = alloc<float>(3 * C);
                l[i].state = alloc<float>(STATE);
                if (draft && m > 1) l[i].branch = alloc<float>(B * (STATE + HIST));
            } else
                l[i].kv = kv_buffer<half>(size_t(ctx) * 640);
            if (model.count(prefix + "hc_moe_read.weight"))
                per += wt("ffn_up_exps.weight").bytes * F + wt("ffn_down_exps.weight").bytes * D;
        }
        size_t free, total;
        CU(cudaMemGetInfo(&free, &total));
        size_t reserve = 768ull << 20;
        if (!per || free < reserve + per * 10)
            throw runtime_error("insufficient free VRAM for exact expert cache");
        int count = int(min<size_t>(512, (free - reserve) / per));
        if (count < K * width_max) width_max = 1;
        slot_count = count;
        fprintf(stderr, "[nemo-native] prefill %d, verify %d\n", width_max, draft ? width_max : 0);
        cache_bytes = count * per;
        fprintf(stderr, "[nemo-native] slots per MoE layer %d, cache %zu MiB, ctx %d\n", count,
                (count * per) >> 20, ctx);
        for (int i = 0; i < 40; i++) {
            prefix = "blk." + to_string(i) + ".";
            if (model.count(prefix + "hc_moe_read.weight")) {
                size_t n = wt("ffn_up_exps.weight").bytes * F + wt("ffn_down_exps.weight").bytes * D;
                routed++;
                int capacity=max(count,128);
                l[i].cache = {alloc<int>(capacity, 255), alloc<int>(capacity), alloc<byte_t>(count * n), count};
            }
        }
        lend_kv();
        CU(cudaDeviceSynchronize());
    }
    const float *last = nullptr;
    void mm(string name, float *x, float *y, int experts = 0, int rows = 0) {
        W w = wt(name + ".weight");
        if (rows) w.map=draft_map;
        int stride = experts == 1 ? 0 : w.n;
        int a = experts ? K : 1, n = experts == 2 ? w.n * K : w.n;
        if (w.type == 2 || w.type == 8 || w.type == 10 || w.type == 16 || w.type == 17 || w.type == 22) {
            if (x != last)
                quant<<<grid((n + 255) / 256), 256, 0, stream>>>(x, quantbuf, n);
            last = x;
        } else
            last = nullptr;
        const byte_t **p = experts ? slots + (experts - 1) * K : nullptr;
        if(!experts && w.type==22 && lanes==4 && prefix.rfind("d.blk.",0)==0) {
            draft_iq2s4<<<(w.m+7)/8,256,0,stream>>>(w,quantbuf,y);
            return;
        }
        if (w.tiled) {
            int blocks=((rows ? rows : w.m)+7)/8;
            if (lanes==1) striped_q8<1><<<blocks,256,0,stream>>>(w,quantbuf,y);
            else if (lanes==2) striped_q8<2><<<blocks,256,0,stream>>>(w,quantbuf,y);
            else if (lanes==3) striped_q8<3><<<blocks,256,0,stream>>>(w,quantbuf,y);
            else if (lanes==4) striped_q8<4><<<blocks,256,0,stream>>>(w,quantbuf,y);
            else striped_q8<8><<<blocks,256,0,stream>>>(w,quantbuf,y);
            return;
        }
        if (!experts && w.type==8 && lanes>1) {
            int blocks=((rows ? rows : w.m)+7)/8;
            if (lanes==2) q8_tile<2><<<blocks,256,0,stream>>>(w,quantbuf,y);
            else if (lanes==3) q8_tile<3><<<blocks,256,0,stream>>>(w,quantbuf,y);
            else if (lanes==4) q8_tile<4><<<blocks,256,0,stream>>>(w,quantbuf,y);
            else q8_tile<8><<<blocks,256,0,stream>>>(w,quantbuf,y);
            return;
        }
        dim3 grid(((rows ? rows : w.m) + 7) / 8, a, lanes);
        if (experts && w.type==16 && (w.n==768 || w.n==4096)) {
            if (w.n==768) linear<16,24><<<grid,256,0,stream>>>(w,x,quantbuf,y,stride,p);
            else linear<16,128><<<grid,256,0,stream>>>(w,x,quantbuf,y,stride,p);
            return;
        }
#define RUN(Q)                                                                                               \
    case Q:                                                                                                  \
        linear<Q><<<grid, 256, 0, stream>>>(w, x, quantbuf, y, stride, p);                                   \
        break
        switch (w.type) {
            RUN(0);
            RUN(1);
            RUN(30);
            RUN(8);
            RUN(16);
            RUN(17);
            RUN(10);
            RUN(2);
            RUN(22);
        default:
            generic<<<grid, 256, 0, stream>>>(w, x, y, stride, p);
            break;
        }
#undef RUN
    }
    void read(string what, string key, float *out, int pitch=P) {
        norm<<<grid(1), 256, 0, stream>>>(st, f(what + ".weight"), f(key + ".weight"), out, E, 1.e-5f, nullptr, pitch);
    }
    void write(string key, float *x, float *z = nullptr) {
        merge<<<grid(12), 256, 0, stream>>>(st, (const half *)wt(key + "_mix.weight").p, f(key + "_write.weight"),
                                      x, z);
    }
#include "draft_engine.cuh"
    void forward(bool longctx, bool head, bool verify=false) {
        last = nullptr;
        auto T = [&](int i) { return tmp + i * P * lanes; };
        prefix = "";
        auto tok = wt("token_embd.weight");
        if (tok.type == 8)
            embed<<<grid(12), 256, 0, stream>>>(tok, in, st);
        else
            embed_any<<<grid(12), 256, 0, stream>>>(tok, in, st, 3);
        for (int i = 0; i < 40; ++i) {
            prefix = "blk." + to_string(i) + ".";
            Layer &z = l[i];
            bool moe = z.cache.count;
            if (moe) {
                read("hc_moe_read", "ffn_pre_exp_norm", T(0));
                mm("ffn_gate_inp", T(0), T(1));
                route<<<grid(1), 32, 0, stream>>>(T(1), f("exp_probs_b.bias"), ids, weights);
                CU(cudaEventRecord(route_ready, stream));
                CU(cudaStreamWaitEvent(transfer, route_ready, 0));
                // One epoch protects the union of this batch from eviction. count >= K * lanes.
                if(z.cache.count<=128)
                    select_batch<128><<<1,128,0,transfer>>>(z.cache,ids,dest,miss,epoch,stats,lanes*K,step);
                else for (int t=0; t<lanes; ++t)
                    select_slots<<<1, 128, 0, transfer>>>(z.cache, ids+t*K, dest+t*K, miss+t*K, epoch, stats);
                W up = wt("ffn_up_exps.weight"), dn = wt("ffn_down_exps.weight");
                fetch<<<grid(8, K), 256, 0, transfer>>>(z.cache, up.p, dn.p, up.bytes * F, dn.bytes * D, ids,
                                                        dest, miss, slots);
                CU(cudaEventRecord(experts_ready, transfer));
                mm("ffn_latent_down", T(0), T(2));
            }
            last = nullptr;
            read("hc_attn_read", "attn_norm", T(3));
            mm("attn_q", T(3), T(4));
            if (z.state) {
                mm("attn_k", T(3), T(4) + 3072);
                mm("attn_v", T(3), T(4) + 12288);
                mm("attn_gate", T(3), T(5));
                mm("ssm_alpha", T(3), T(6));
                mm("ssm_beta", T(3), T(7));
                // Only the temporal dependencies are ordered. Keep one exact
                // post-token checkpoint per candidate until the sampler commits.
                const int span = HIST + STATE;
                float *hist = z.hist, *state = z.state;
                for (int t=0; t<lanes; ++t) {
                    float *next = verify ? z.branch + t*span : z.hist;
                    conv<<<66, 256, 0, stream>>>(T(4)+t*P, hist, f("ssm_conv1d.weight"), next);
                    hist = next;
                }
                l2<<<grid(96), 128, 0, stream>>>(T(4));
                for (int t=0; t<lanes; ++t) {
                    float *next = verify ? z.branch + t*span + HIST : z.state;
                    gdp<<<dim3(8, 24), 256, 0, stream>>>(state, T(4)+t*P, T(6)+t*P, T(7)+t*P,
                         f("ssm_a.weight"), f("ssm_dt.bias"), T(8)+t*P, next);
                    state = next;
                }
                gated<<<grid(24), 64, 0, stream>>>(T(8), T(5), f("ssm_norm.weight"));
            } else {
                mm("attn_k", T(3), T(5));
                mm("attn_v", T(3), T(6));
                mm("indexer.attn_k", T(3), T(7));
                norm<<<grid(1), 128, 0, stream>>>(T(7), nullptr, f("indexer.k_norm.weight"), T(9), 128, 1e-6f,
                                            f("indexer.k_norm.bias"));
                append<<<grid(1), 256, 0, stream>>>(z.kv, T(5), T(6), T(9), step);
                if (longctx) {
                    norm<<<grid(1), 256, 0, stream>>>(T(3), nullptr, f("indexer.q_norm.weight"), T(9), E, 1e-6f,
                                                f("indexer.q_norm.bias"));
                    mm("indexer.attn_q_b", T(9), T(10));
                    mm("indexer.proj", T(3), T(11));
                    score<<<grid(256), 256, 0, stream>>>(z.kv, T(10), T(11), scorebuf, step, ctx);
                    shortlist<<<grid(1), 1024, 0, stream>>>(scorebuf, idx, step, ctx);
                }
                attend<<<grid(16), 256, 0, stream>>>(z.kv, T(4), T(8), longctx ? idx : nullptr, step);
            }
            mm("attn_output", T(8), T(9));
            write("hc_attn", T(9));
            if (model.count(prefix + "ffn_norm.weight")) {
                read("hc_ffn_read", "ffn_norm", T(3));
                string tag = moe ? "_shexp" : "";
                mm("ffn_up" + tag, T(3), T(4));
                act<<<grid(wt("ffn_up" + tag + ".weight").m / 256), 256, 0, stream>>>(T(4));
                mm("ffn_down" + tag, T(4), T(5));
                if (moe) {
                    CU(cudaStreamWaitEvent(stream, experts_ready, 0));
                    mm("ffn_up_exps", T(2), T(6), 1);
                    act<<<grid(160), 256, 0, stream>>>(T(6));
                    mm("ffn_down_exps", T(6), T(7), 2);
                    for(int t=0; t<lanes; ++t)
                        wizza::kernels::native_moe_combine_multi(T(7)+t*P, weights+t*K, nullptr, T(8)+t*P, D, K, 1, stream);
                    norm<<<grid(1), 256, 0, stream>>>(T(8), nullptr, f("ffn_routed_norm.weight"), T(9), D, 1e-5f);
                    mm("ffn_latent_up", T(9), T(10));
                }
                write("hc_ffn", T(5), moe ? T(10) : nullptr);
            }
            if (draft && (i == 0 || i == 10 || i == 19 || i == 29 || i == 39)) {
                prefix = "";
                read("hc_head_read", "output_norm", taps + E * ((i + 1) / 10), 5*E);
            }
        }
        if (draft && !verify) inject_prefix(lanes);
        last = nullptr;
        if (head) {
            prefix = "";
            read("hc_head_read", "output_norm", T(0));
            mm("output", T(0), T(1));
            if(draft) shortlist_draft<<<grid(EXTRA/32),256,0,stream>>>(T(1),draft_map);
            top<<<grid(1024), 256, 0, stream>>>(T(1), answer, T(6), V);
            top<<<grid(1), 1024, 0, stream>>>(T(6), answer + 1024, nullptr, 1024);
        }
    }
#include "batch.cuh"
    int run(int id, int head) {
        if (pending) throw runtime_error("verification awaiting commit");
        if (pos >= ctx || id < 0 || id >= V)
            throw runtime_error("context exhausted or invalid token");
        bool lg = pos >= 2048;
        auto &g = graphs[lg][head != 0];
        if (!g) {
            CU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            forward(lg, head);
            cudaGraph_t graph;
            CU(cudaStreamEndCapture(stream, &graph));
            auto result = cudaGraphInstantiate(&g, graph, 0);
            CU(cudaGraphDestroy(graph));
            CU(result);
        }
        ++clock;
        CU(cudaMemcpyAsync(epoch, &clock, sizeof(int), cudaMemcpyHostToDevice, stream));
        CU(cudaMemcpyAsync(in, &id, sizeof(int), cudaMemcpyHostToDevice, stream));
        CU(cudaMemcpyAsync(step, &pos, sizeof(int), cudaMemcpyHostToDevice, stream));
        CU(cudaGraphLaunch(g, stream));
        int *ret=host_ids;
        if (head)
            CU(cudaMemcpyAsync(ret, answer, 1025*sizeof(int), cudaMemcpyDeviceToHost, stream));
        wait_target();
        pos++;
        if (head && (ret[1024] < 0 || ret[1024] >= 1024 || ret[ret[1024]] < 0 || ret[ret[1024]] >= V))
            throw runtime_error("invalid LM head result");
        return head ? ret[ret[1024]] : 0;
    }
    void reset() {
        pos = pending = clock = 0;
        CU(cudaMemset(stats, 0, 2*sizeof(int)));
        for (auto &z : l) {
            if (z.state) {
                CU(cudaMemset(z.state, 0, 24 * 64 * 128 * sizeof(float)));
                CU(cudaMemset(z.hist, 0, 3 * C * sizeof(float)));
            }
            if (z.cache.count)
                CU(cudaMemset(z.cache.age, 0, z.cache.count * sizeof(int)));
        }
        CU(cudaDeviceSynchronize());
    }
};
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
static thread_local string error;
#define TRY(...)                                                                                             \
    try {                                                                                                    \
        __VA_ARGS__;                                                                                         \
    } catch (const exception &e) {                                                                           \
        error = e.what();                                                                                    \
        return -1;                                                                                           \
    }
API const char *nc_error() { return error.c_str(); }
API Engine *nc_open() { return new Engine; }
API void nc_close(Engine *p) { delete p; }
API int nc_add(Engine *p, const char *k, int ty, int n, int m, const void *data, size_t size, int expert) {
    TRY(p->add(k, ty, n, m, data, size, expert); return 0)
}
API size_t nc_cache(Engine *p) { return p->cache_bytes; }
API int nc_logits(Engine *p, float *out) {
    TRY(CU(cudaMemcpy(out, p->tmp + 65536, V * sizeof(float), cudaMemcpyDeviceToHost)); return 0)
}
API int nc_width(Engine *p) { return p->width_max; }
API int nc_spare(Engine *p,size_t *bytes) {
    int count=0;
    *bytes=0;
    for(const auto &slot:p->spare_sizes) if(p->pos<slot.first) {
        count++;
        *bytes+=slot.second;
    }
    return count;
}
API int nc_slots(Engine *p) { return p->routed * p->slot_count; }
API int nc_stats(Engine *p, int *out) {
    TRY(CU(cudaMemcpy(out, p->stats, 2*sizeof(int), cudaMemcpyDeviceToHost)); return 0)
}
API int nc_batch(Engine *p, int *input, int n, int verify, int *best, float *logits) {
    TRY(p->batch(input, n, verify, best, logits); return 0)
}
API int nc_commit(Engine *p, int n) { TRY(p->commit(n); return 0) }
API int nc_plan(Engine *p, int ctx, size_t size, int df) { TRY(p->plan(ctx, size, df); return 0) }
API int nc_predict(Engine *p,int anchor,int *out,int n) { TRY(return p->propose(anchor,out,n,true)) }
API int nc_propose(Engine *p, int anchor, int *out, int n) { TRY(p->propose(anchor, out, n); return n) }
API int nc_draft(Engine *p, int anchor, int *out) { TRY(p->propose(anchor, out); return B - 1) }
API int nc_init(Engine *p, int n) { TRY(p->init(n); return 0) }
API int nc_run(Engine *p, int id, int head){TRY(return p -> run(id, head))}
#ifdef WIZZA_NEMO_TEST
// Run the real cache selector on a sequence of batches, keeping the bank
// alive. Return keys after every update so the CPU oracle can check eviction.
API int nc_cache_probe(int count,int n,int rounds,const int *input,int *out) {
    if(n<1 || n>80 || count<n || count>128 || rounds<1 || rounds>256) return -1;
    for(int i=0;i<n*rounds;i++) if(input[i]<0 || input[i]>=512) return -1;
    TRY(Engine e;
        Bank b;
        b.keys=e.alloc<int>(count,255);
        b.age=e.alloc<int>(count);
        b.count=count;
        b.pool=nullptr;
        auto stats=e.alloc<int>(2);
        auto ids=e.alloc<int>(n*rounds);
        auto epoch=e.alloc<int>(1);
        int stride=2*n+count;
        auto result=e.alloc<int>(rounds*stride);
        CU(cudaMemcpy(ids,input,n*rounds*sizeof(int),cudaMemcpyHostToDevice));
        for(int t=0;t<rounds;t++) {
            int now=t+1;
            int *p=result+t*stride;
            CU(cudaMemcpy(epoch,&now,sizeof(int),cudaMemcpyHostToDevice));
            select_batch<128><<<1,128>>>(b,ids+t*n,p,p+n,epoch,stats,n);
            CU(cudaMemcpy(p+2*n,b.keys,count*sizeof(int),cudaMemcpyDeviceToDevice));
        }
        CU(cudaMemcpy(out,result,rounds*stride*sizeof(int),cudaMemcpyDeviceToHost));
        return 0)
}

// Exhaust all grid/sign pairs used by the IQ2_XXS dot product.
__global__ void check_signs(int *fail) {
    int i=blockIdx.x;
    unsigned long long mask=ksigns64[threadIdx.x];
    unsigned long long grid=iq2xxs_grid[i];
    for(int j=0;j<2;j++) {
        unsigned m=unsigned(mask>>(32*j)),w=unsigned(grid>>(32*j))^m;
        if((w+(m&0x01010101u))!=__vsub4(w,m)) atomicExch(fail,1);
    }
}

// Force the fixed bank to fill, borrow all extra slots, then shrink and
// re-expose them as in an uncommitted speculative suffix and a reset.
// A guard checks that no fetch writes over an occupied KV row.
API int nc_spare_probe(int width) {
    if(width!=1 && width!=2 && width!=3 && width!=4 && width!=8) return -1;
    TRY(Engine e;
        auto fail=e.alloc<int>(1);
        check_signs<<<256,128>>>(fail);
        int bad=0;
        CU(cudaMemcpy(&bad,fail,sizeof(int),cudaMemcpyDeviceToHost));
        if(bad) return -7;
        int n=width*K;
        int extra=min(n,128-n);
        int count=n+extra;
        Bank b;
        b.keys=e.alloc<int>(count,255);
        b.age=e.alloc<int>(count);
        b.count=count;
        b.fixed=n;
        b.pool=e.alloc<byte_t>(n*32);
        auto tail=e.alloc<byte_t>(extra*32);
        auto meta=e.alloc<Spare>(extra);
        b.spare=meta;
        vector<Spare> host(extra);
        for(int i=0;i<extra;i++) host[i]={tail+i*32,100+i};
        CU(cudaMemcpy(meta,host.data(),sizeof(Spare)*extra,cudaMemcpyHostToDevice));
        auto ids=e.alloc<int>(n);
        auto dest=e.alloc<int>(n);
        auto miss=e.alloc<int>(n);
        auto stats=e.alloc<int>(2);
        auto epoch=e.alloc<int>(1);
        auto step=e.alloc<int>(1);
        auto slots=e.alloc<const byte_t*>(n*2);
        auto up=e.alloc<byte_t>(512*16);
        auto dn=e.alloc<byte_t>(512*16);
        vector<byte_t> source(512*16);
        for(int i=0;i<512*16;i++) source[i]=byte_t(i/16);
        CU(cudaMemcpy(up,source.data(),source.size(),cudaMemcpyHostToDevice));
        for(auto &v:source) v^=255;
        CU(cudaMemcpy(dn,source.data(),source.size(),cudaMemcpyHostToDevice));
        int ends[]={95,100,101,100,100+extra/2,100+extra,100+extra+1,100,98};
        int changes[]={0,1,1,0,1,0,1,0,1};
        int used=0;
        for(int t=0;t<9;t++) {
            int now=t+1;
            int pos=ends[t]-width;
            int blocked=max(0,min(extra,ends[t]-100));
            CU(cudaMemset(tail,0xcd,blocked*32));
            vector<int> h(n);
            for(int i=0;i<n;i++) h[i]=i+n*changes[t];
            CU(cudaMemcpy(ids,h.data(),n*sizeof(int),cudaMemcpyHostToDevice));
            CU(cudaMemcpy(epoch,&now,sizeof(int),cudaMemcpyHostToDevice));
            CU(cudaMemcpy(step,&pos,sizeof(int),cudaMemcpyHostToDevice));
            select_batch<128><<<1,128>>>(b,ids,dest,miss,epoch,stats,n,step);
            fetch<<<dim3(8,K,width),256>>>(b,up,dn,16,16,ids,dest,miss,slots);
            vector<int> which(n);
            vector<byte_t> data(count*32);
            vector<const byte_t*> got(2*n);
            CU(cudaMemcpy(got.data(),slots,2*n*sizeof(byte_t*),cudaMemcpyDeviceToHost));
            CU(cudaMemcpy(which.data(),dest,n*sizeof(int),cudaMemcpyDeviceToHost));
            CU(cudaMemcpy(data.data(),b.pool,n*32,cudaMemcpyDeviceToHost));
            CU(cudaMemcpy(data.data()+n*32,tail,extra*32,cudaMemcpyDeviceToHost));
            for(int i=0;i<blocked*32;i++) if(data[n*32+i]!=0xcd) return -2;
            for(int i=0;i<n;i++) {
                int j=which[i];
                if(j<0 || j>=count || (j>=n && j<n+blocked)) return -3;
                auto p=j>=n ? tail+(j-n)*32 : b.pool+j*32;
                int ix=(i/K)*2*K+i%K;
                if(got[ix]!=p || got[ix+K]!=p+16) return -4;
                if(t==1 && j>=n) used++;
                for(int k=0;k<32;k++) if(data[j*32+k]!=(h[i]^(k<16?0:255))) return -5;
            }
        }
        return used==extra ? 0 : -6)
}

// Compare all output bits for scalar and multi-row Q8_0 against the
// original block layout, including the vocabulary output stride.
API int nc_q8_probe(int n,int rows,int vocab) {
    if((rows!=1 && rows!=2 && rows!=3 && rows!=4 && rows!=8) ||
       n<1024 || n>16384 || n%1024) return -1;
    TRY(Engine e;
        int m=vocab ? V : 64;
        int pitch=vocab ? V : P;
        int bytes=n/32*34;
        vector<byte_t> raw(bytes*64);
        for(size_t i=0;i<raw.size();i++) raw[i]=i%34==1 ? 56+(i%5) : byte_t(i*37+i/2048);
        vector<Act> data(rows*2048);
        for(size_t i=0;i<data.size();i++) {
            data[i].scale=(i%27+1)*0.0009765625f;
            for(int j=0;j<8;j++) data[i].q[j]=int(i*197731u+j*336731);
        }
        auto a=e.alloc<Act>(data.size());
        CU(cudaMemcpy(a,data.data(),data.size()*sizeof(Act),cudaMemcpyHostToDevice));
        auto w=e.alloc<byte_t>(raw.size());
        CU(cudaMemcpy(w,raw.data(),raw.size(),cudaMemcpyHostToDevice));
        W matrix{}; matrix.p=w; matrix.type=8; matrix.n=n; matrix.m=m; matrix.bytes=bytes;
        auto ref=e.alloc<float>(rows*pitch);
        auto got=e.alloc<float>(rows*pitch);
        // Use linear's original dot32 order for each row.
        auto x=e.alloc<float>(rows*P);
        linear<8><<<dim3(8,1,rows),256>>>(matrix,x,a,ref,n,nullptr);
        stripe_q8<<<unsigned(raw.size()/1088),256>>>(w);
        if(rows==1) striped_q8<1><<<8,256>>>(matrix,a,got);
        if(rows==2) striped_q8<2><<<8,256>>>(matrix,a,got);
        if(rows==3) striped_q8<3><<<8,256>>>(matrix,a,got);
        if(rows==4) striped_q8<4><<<8,256>>>(matrix,a,got);
        if(rows==8) striped_q8<8><<<8,256>>>(matrix,a,got);
        vector<float> left(rows*pitch);
        vector<float> right(rows*pitch);
        CU(cudaMemcpy(left.data(),ref,left.size()*sizeof(float),cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(right.data(),got,right.size()*sizeof(float),cudaMemcpyDeviceToHost));
        return memcmp(left.data(),right.data(),left.size()*sizeof(float))==0 ? 0 : -2)
}
API int nc_shortlist(const float *scores,int *ids,int len) {
    if(len<2048 || len>1048576) return -1;
    TRY(Engine e;
        auto s=e.alloc<float>(len);
        auto dst=e.alloc<int>(2048);
        auto step=e.alloc<int>(1);
        int pos=len-1;
        CU(cudaMemcpy(s,scores,len*sizeof(float),cudaMemcpyHostToDevice));
        CU(cudaMemcpy(step,&pos,sizeof(int),cudaMemcpyHostToDevice));
        shortlist<<<1,1024>>>(s,dst,step,len);
        CU(cudaMemcpy(ids,dst,2048*sizeof(int),cudaMemcpyDeviceToHost));
        return 0)
}
API int nc_probe(int ty, int n, int m, void *w, int bytes, float *x, float *y) {
    TRY(Engine e; e.space = SIZE_MAX; CU(cudaStreamCreate(&e.stream)); e.quantbuf = e.alloc<Act>(2048);
        e.add("p.weight", ty, n, m, w, bytes, false); float *a = e.alloc<float>(n), *b = e.alloc<float>(m);
        CU(cudaMemcpy(a, x, n * 4, cudaMemcpyHostToDevice)); e.mm("p", a, b);
        CU(cudaMemcpyAsync(y, b, m * 4, cudaMemcpyDeviceToHost, e.stream));
        CU(cudaStreamSynchronize(e.stream)); return 0)
}
#endif
API int nc_wait_policy(Engine *p,int sleep) {
    p->sleep_target=sleep!=0;
    return 0;
}
API int nc_reset(Engine *p) { TRY(p->reset(); return 0) }
} // namespace nemo
