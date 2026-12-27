// Universal SM75..SM121 multi-column MMVQ weight & LUT reuse for IQ2_XXS, IQ2_S, and IQ2_XS.
// Decodes the codebook grid + signs ONCE per 32-value stripe and applies dp4a across all
// verification columns (ncols_dst in 2..8). Preserves exact upstream arithmetic & reduction order.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750

template<int cols, int rows>
static __device__ __forceinline__ void wizza_iq2xxs_mc(
        const void * __restrict__ vbq, const block_q8_1 * __restrict__ y,
        int kbx, int iqs, int row, int stride_col, float (&acc)[cols][rows]) {
    const block_iq2_xxs * bq2 = static_cast<const block_iq2_xxs *>(vbq) + kbx;
    const int slot = iqs / 2;
    const int q2 = get_int_b2(bq2->qs, iqs);
    const uint8_t * aux8 = reinterpret_cast<const uint8_t *>(&q2);
    const uint32_t aux32 = get_int_b2(bq2->qs, iqs + 1);

    int sumi[cols] = {};
    #pragma unroll
    for (int k0 = 0; k0 < 8; k0 += 2) {
        const uint2 grid_pos = reinterpret_cast<const uint2 *>(iq2xxs_grid)[aux8[k0 / 2]];
        const uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));

        const int signs0 = __vcmpne4(signs & 0x08040201u, 0);
        const int grid0  = __vsub4(grid_pos.x ^ signs0, signs0);
        const int signs1 = __vcmpne4(signs & 0x80402010u, 0);
        const int grid1  = __vsub4(grid_pos.y ^ signs1, signs1);

        #pragma unroll
        for (int j = 0; j < cols; ++j) {
            const block_q8_1 & a = y[j * stride_col + slot];
            sumi[j] = ggml_cuda_dp4a(grid0, get_int_b4(a.qs, k0 + 0), sumi[j]);
            sumi[j] = ggml_cuda_dp4a(grid1, get_int_b4(a.qs, k0 + 1), sumi[j]);
        }
    }

    const int ls = (aux32 >> 27) | 1;
    const float dw = __half2float(bq2->d);
    #pragma unroll
    for (int j = 0; j < cols; ++j) {
        const int s = (sumi[j] * ls) / 8;
        const float d = dw * __low2float(y[j * stride_col + slot].ds);
        acc[j][row] += d * s;
    }
}

template<int cols, int rows>
static __device__ __forceinline__ void wizza_iq2s_mc(
        const void * __restrict__ vbq, const block_q8_1 * __restrict__ y,
        int kbx, int iqs, int row, int stride_col, float (&acc)[cols][rows]) {
    const block_iq2_s * bq2 = static_cast<const block_iq2_s *>(vbq) + kbx;
    const int slot = iqs / 2;
    const int qs_packed = get_int_b2(bq2->qs, slot);
    const uint8_t * qs = reinterpret_cast<const uint8_t *>(&qs_packed);
    const int qh = bq2->qh[slot];
    const int signs_packed_32 = get_int_b2(bq2->qs, QK_K / 32 + slot);
    const uint8_t * signs_packed_8 = reinterpret_cast<const uint8_t *>(&signs_packed_32);
    const int ls0 = bq2->scales[slot] & 0x0F;
    const int ls1 = bq2->scales[slot] >> 4;

    int sum0[cols] = {};
    int sum1[cols] = {};
    #pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int * grid_pos = reinterpret_cast<const int *>(iq2s_grid + (qs[l0 / 2] | ((qh << (8 - l0)) & 0x300)));
        const int signs0 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x03) << 7) | ((signs_packed_8[l0 / 2] & 0x0C) << 21), 0x00000000);
        const int signs1 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x30) << 3) | ((signs_packed_8[l0 / 2] & 0xC0) << 17), 0x00000000);
        const int grid_l = __vsub4(grid_pos[0] ^ signs0, signs0);
        const int grid_h = __vsub4(grid_pos[1] ^ signs1, signs1);

        #pragma unroll
        for (int j = 0; j < cols; ++j) {
            const block_q8_1 & a = y[j * stride_col + slot];
            const int u0 = get_int_b4(a.qs, l0 + 0);
            const int u1 = get_int_b4(a.qs, l0 + 1);
            if (l0 < 4) {
                sum0[j] = ggml_cuda_dp4a(grid_l, u0, sum0[j]);
                sum0[j] = ggml_cuda_dp4a(grid_h, u1, sum0[j]);
            } else {
                sum1[j] = ggml_cuda_dp4a(grid_l, u0, sum1[j]);
                sum1[j] = ggml_cuda_dp4a(grid_h, u1, sum1[j]);
            }
        }
    }

    const float dw = __half2float(bq2->d);
    #pragma unroll
    for (int j = 0; j < cols; ++j) {
        const int sumi = (sum0[j] * ls0 + sum1[j] * ls1 + (sum0[j] + sum1[j]) / 2) / 4;
        const float d = dw * __low2float(y[j * stride_col + slot].ds);
        acc[j][row] += d * sumi;
    }
}

template<int cols, int rows>
static __device__ __forceinline__ void wizza_iq2xs_mc(
        const void * __restrict__ vbq, const block_q8_1 * __restrict__ y,
        int kbx, int iqs, int row, int stride_col, float (&acc)[cols][rows]) {
    const block_iq2_xs * bq2 = static_cast<const block_iq2_xs *>(vbq) + kbx;
    const int slot = iqs / 2;
    const int scales = bq2->scales[slot];
    const int ls0 = scales & 0x0F;
    const int ls1 = scales >> 4;
    const int2 q2_packed = make_int2(get_int_b2(bq2->qs, iqs + 0), get_int_b2(bq2->qs, iqs + 1));
    const uint16_t * q2 = reinterpret_cast<const uint16_t *>(&q2_packed);

    int sum0[cols] = {};
    int sum1[cols] = {};
    #pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint2 grid_pos = reinterpret_cast<const uint2 *>(iq2xs_grid)[q2[l0 / 2] & 0x1FF];
        const uint32_t signs = unpack_ksigns(q2[l0 / 2] >> 9);
        const int signs0 = __vcmpne4(signs & 0x08040201u, 0);
        const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
        const int signs1 = __vcmpne4(signs & 0x80402010u, 0);
        const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);

        #pragma unroll
        for (int j = 0; j < cols; ++j) {
            const block_q8_1 & a = y[j * stride_col + slot];
            const int u0 = get_int_b4(a.qs, l0 + 0);
            const int u1 = get_int_b4(a.qs, l0 + 1);
            if (l0 < 4) {
                sum0[j] = ggml_cuda_dp4a(grid_l, u0, sum0[j]);
                sum0[j] = ggml_cuda_dp4a(grid_h, u1, sum0[j]);
            } else {
                sum1[j] = ggml_cuda_dp4a(grid_l, u0, sum1[j]);
                sum1[j] = ggml_cuda_dp4a(grid_h, u1, sum1[j]);
            }
        }
    }

    const float dw = __half2float(bq2->d);
    #pragma unroll
    for (int j = 0; j < cols; ++j) {
        const int sumi = (sum0[j] * ls0 + sum1[j] * ls1 + (sum0[j] + sum1[j]) / 2) / 4;
        const float d = dw * __low2float(y[j * stride_col + slot].ds);
        acc[j][row] += d * sumi;
    }
}

#endif
