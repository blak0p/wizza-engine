// Expert pages are opaque bytes. Index on the device with zero host synchronization.
// Every CTA walks a compact queue of distinct misses with:
//   - PTX L1::no_allocate + L2::evict_first streaming loads over PCIe / UMA (SM80+, __ldg on SM75)
//   - PTX L2::evict_last VRAM writes (SM80+) so freshly copied experts stay hot in L2 for mul_mat_id
//   - 2-stage register double-buffering to keep 2x PCIe/UMA transactions in flight per warp
//   - Division-free incremental (queue, tile) stepping inside the hot loop
static __device__ __forceinline__ uint64_t nc_policy_evict_first() {
    uint64_t p = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
#endif
    return p;
}

static __device__ __forceinline__ uint64_t nc_policy_evict_last() {
    uint64_t p = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
#endif
    return p;
}

static __device__ __forceinline__ uint4 nc_ld_stream(const uint4 * ptr, uint64_t policy) {
    uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(policy));
#else
    (void) policy;
    v = __ldg(ptr);
#endif
    return v;
}

static __device__ __forceinline__ void nc_st_l2hot(uint4 * ptr, uint4 v, uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "st.global.wb.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, %5;"
        :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(policy)
        : "memory");
#else
    (void) policy;
    *ptr = v;
#endif
}

static __global__ void wizza_nc_pages(const int * ids, const char * src, char * dst, int n, int64_t bytes) {
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();
    __shared__ int2 queue[128];
    __shared__ int count;
    const int lane = threadIdx.x;
    if (lane < 32) {
        int used = 0;
        for (int i = 0; i < n; i += 32) {
            const int k = i + lane;
            const int row = k < n ? ids[n + k] : -1;
            const unsigned mask = __ballot_sync(0xffffffffu, row >= 0);
            if (row >= 0) {
                const int slot = used + __popc(mask & ((1u << lane) - 1));
                queue[slot] = make_int2(row, ids[k]);
            }
            used += __popc(mask);
        }
        if (!lane) count = used;
    }
    __syncthreads();
    if (count == 0) return;

    const int vectors = int(bytes >> 4);
    const int step = blockDim.x;
    const int tile = 4 * step;
    const int per = (vectors + tile - 1) / tile;
    const int total = count * per;
    int idx = blockIdx.x;
    if (idx >= total) return;

    const uint64_t pol_read  = nc_policy_evict_first();
    const uint64_t pol_write = nc_policy_evict_last();

    int q = idx / per;
    int t = idx - q * per;

    auto load_tile = [&](int qi, int ti, uint4 (&buf)[4]) {
        const int2 p = queue[qi];
        const int off = ti * tile + lane;
        const uint4 * in = reinterpret_cast<const uint4 *>(src + int64_t(p.x) * bytes);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int pos = off + j * step;
            if (pos < vectors) buf[j] = nc_ld_stream(in + pos, pol_read);
        }
    };
    auto store_tile = [&](int qi, int ti, const uint4 (&buf)[4]) {
        const int2 p = queue[qi];
        const int off = ti * tile + lane;
        uint4 * out = reinterpret_cast<uint4 *>(dst + int64_t(p.y) * bytes);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int pos = off + j * step;
            if (pos < vectors) nc_st_l2hot(out + pos, buf[j], pol_write);
        }
    };

    uint4 cur[4], nxt[4];
    load_tile(q, t, cur);
    while (true) {
        const int nidx = idx + gridDim.x;
        if (nidx >= total) {
            store_tile(q, t, cur);
            break;
        }
        int nq, nt;
        if (per == 1) {
            nq = nidx;
            nt = 0;
        } else {
            nq = q;
            nt = t + gridDim.x;
            while (nt >= per) { nt -= per; ++nq; }
        }
        load_tile(nq, nt, nxt);
        store_tile(q, t, cur);
        #pragma unroll
        for (int j = 0; j < 4; ++j) cur[j] = nxt[j];
        idx = nidx;
        q = nq;
        t = nt;
    }
}

static bool wizza_nc_copy(const ggml_tensor * dst, const ggml_tensor * rows, int dim, const char * host, cudaStream_t side) {
    static const int blocks = [] {
        const char * mode = getenv("WIZZA_NC_ENGINE");
        if (!mode || mode[0] != '1') return 0;
        const char * value = getenv("WIZZA_NC_COPY_BLOCKS");
        if (value) return std::min(32, std::max(0, atoi(value)));
        const int dev = ggml_cuda_get_device();
        const auto & info = ggml_cuda_info().devices[dev];
        if (info.integrated) return 8;
        if (info.cc >= 900 || info.nsm >= 96) return 8;
        return 6;
    }();
    const size_t bytes = rows->nb[dim];
    if (!blocks || dst->ne[0] > 128 || !bytes || bytes > (1u << 28) ||
        ((uintptr_t(host) | uintptr_t(rows->data) | bytes) & 15)) return false;
    const ggml_cuda_kernel_launch_params p(dim3(blocks), dim3(256), 0, side);
    ggml_cuda_kernel_launch(wizza_nc_pages, p, (const int32_t *) dst->data, host,
                            (char *) rows->data, (int) dst->ne[0], (int64_t) bytes);
    return true;
}
