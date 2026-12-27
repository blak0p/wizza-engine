// Decode & speculative verify microbatches (up to 128 routed selections = 12 tokens x top-10):
// One warp handles the complete top-k list in up to 4x32 chunks without falling back to the
// multi-warp general cache_assign kernel. Deduplicates identical experts across tokens via a
// 512-bit shared bitmask, pins all hits before eviction, pops misses in strictly ascending
// expert-ID order in O(1) via __ffs(), and publishes the exact four planes and log layout.
static __global__ void wizza_nc_lookup(const int * ids, int * out, cache_state state,
                                       int layer, int n, int tokens) {
    ggml_cuda_pdl_lc();

    __shared__ int4     pinned_vec[128]; // 512 ints, 16-byte aligned for vectorized clear
    __shared__ uint32_t seen_bits[16];   // 512-bit deduplication mask across 32-lane chunks
    __shared__ uint32_t miss_bits[16];   // 512-bit mask of unique misses (for O(1) ascending pop)
    __shared__ int16_t  miss_pos[512];   // first index in ids[0..n-1] for each missed expert

    int * pinned = reinterpret_cast<int *>(pinned_vec);
    const unsigned full = 0xffffffffu;
    const int lane = threadIdx.x;
    const int offset = layer * 512;

    // Prefetch LRU metadata into L1 while clearing shared state before waiting on the router.
    const int lru_words = 4 * state.n_slots + 2 * state.n_class;
    for (int i = 32 * lane; i < lru_words; i += 32 * 32) {
        asm volatile("prefetch.global.L1 [%0];" :: "l"(state.key_of + i));
    }

    const int4 neg2 = make_int4(-2, -2, -2, -2);
    #pragma unroll
    for (int i = lane; i < 128; i += 32) {
        pinned_vec[i] = neg2;
    }
    if (lane < 16) {
        seen_bits[lane] = 0u;
        miss_bits[lane] = 0u;
    }
    __syncwarp();

    ggml_cuda_pdl_sync();

    int ids_r[4];
    int slot_r[4];
    int nh = 0;
    int nm = 0;
    const int n_chunks = (n + 31) >> 5;

    for (int c = 0; c < n_chunks; ++c) {
        const int k = (c << 5) + lane;
        const int expert = k < n ? ids[k] : 512;
        const int slot = k < n ? state.map[offset + expert] : -1;
        ids_r[c] = expert;
        slot_r[c] = slot;
        if (k < n) {
            out[n + k] = -1;
        }
        const bool prev_seen = (c > 0 && k < n) && ((seen_bits[expert >> 5] >> (expert & 31)) & 1u);
        const int first = __ffs(__match_any_sync(full, expert)) - 1;
        const bool lead = (k < n) && !prev_seen && (first == lane);
        const unsigned hits = __ballot_sync(full, lead && slot >= 0);
        const unsigned misses = __ballot_sync(full, lead && slot < 0);
        if (lead) {
            pinned[expert] = slot;
            if (c + 1 < n_chunks) {
                atomicOr(&seen_bits[expert >> 5], 1u << (expert & 31));
            }
            if (slot >= 0) {
                const int pos = 3 + 2 * (nh + __popc(hits & ((1u << lane) - 1)));
                state.log[pos] = expert;
                state.log[pos + 1] = slot;
            } else {
                atomicOr(&miss_bits[expert >> 5], 1u << (expert & 31));
                miss_pos[expert] = int16_t(k);
                cache_use(state, layer, offset + expert);
            }
        }
        nh += __popc(hits);
        nm += __popc(misses);
        __syncwarp();
    }

    // Pop unique misses in strictly ascending expert-ID order (matching cache_assign sort).
    uint32_t mw = lane < 16 ? miss_bits[lane] : 0u;
    for (int j = 0; j < nm; ++j) {
        const uint32_t active = __ballot_sync(full, mw != 0u);
        const int w = __ffs(active) - 1;
        const uint32_t word = __shfl_sync(full, mw, w);
        const int bit = __ffs(word) - 1;
        const int row = (w << 5) | bit;
        if (lane == w) {
            mw &= mw - 1u;
        }
        const int src = int(miss_pos[row]);
        const int victim = cache_victim(state, layer, pinned, lane);
        if (lane == 0) {
            const int prev = state.key_of[victim];
            if (prev >= 0) state.map[prev] = -1;
            else ++*state.n_filled;
            const int key = offset + row;
            state.key_of[victim] = key;
            state.map[key] = victim;
            pinned[row] = victim;
            cache_move(state, victim, cache_class_of(state, key));
            out[n + src] = row;
            state.log[3 + 2 * (nh + j)] = row;
            state.log[4 + 2 * (nh + j)] = victim;
        }
        __syncwarp();
    }

    for (int c = 0; c < n_chunks; ++c) {
        const int k = (c << 5) + lane;
        if (k < n) {
            const int value = pinned[ids_r[c]];
            const int orig = slot_r[c];
            out[k] = value;
            out[2 * n + k] = orig < 0 ? -1 : value;
            out[3 * n + k] = orig < 0 ? value : -1;
        }
    }
    if (!lane) {
        state.log[0] = nh;
        state.log[1] = nm;
        state.log[2] = tokens;
    }
}
