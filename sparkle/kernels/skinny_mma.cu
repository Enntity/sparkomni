// SPDX-License-Identifier: Apache-2.0
//
// Row-invariant tensor-core skinny GEMMs for decode and
// verify (ATLAS_SKINNY_MMA=1, `crates/spark-model/src/layers/ops/skinny_mma.rs`):
// C[M, N] = A[M, K] · W[N, K]ᵀ for M = 1..16 BF16 rows, one kernel for serial
// decode (M = 1) and every verify width, so a row's bits never depend on M.
//
//   skinny_w4a16_t{1,2}   NVFP4 weight (E2M1 + E4M3 group scale per 16 + FP32
//                         scale2), up to two weights of one input a launch
//                         (gate | up, k | v)
//   skinny_qg_t{1,2}      the interleaved NVFP4 Q+gate weight, output
//                         deinterleaved [Q | G] (as `w4a16_gemv_qg`)
//   skinny_w8a16_t{1,2}   block-scaled FP8 E4M3 weight (FP32 scale per 128 x
//                         128 block), up to two weights a launch
//
// `t1` serves M <= 8, `t2` M <= 16: one or two 8-row token tiles. `w4`,
// `w8`, `w16` serve M <= 32, 64, 128 in one launch (the batched
// multi-sequence steps, `model/exact_verify.rs`'s batch lever): the same
// per-(output, row) arithmetic, the weight still streamed once (WIDE below).
//
// MMA MAPPING. `mma.sync.m16n8k16` (BF16 in, FP32 accumulate) takes 16 weight
// rows (outputs) as A and 8 token rows as B, so a CTA owns 16 outputs and a
// token tile is one MMA a k16 step; the second tile (M > 8) is a second MMA
// on the same A fragment. The weight streams once from DRAM whatever M is.
// Lane (g = lane / 4, c = lane % 4) of warp w owns outputs g and g + 8 and,
// in K chunk ch (ch = w, w + 8, ...), a run of RUN consecutive values
// kb = 4 RUN ch + RUN c ..+RUN of those two weight rows and of token rows g
// (and 8 + g): RUN = 64 for NVFP4, 32 for FP8, 32 weight bytes a row either
// way. MMA step j gives k-slots {2c, 2c+1} the run's values 4j + {0, 1} and
// {2c+8, 2c+9} its values 4j + {2, 3}, in A and in B alike, so every product
// pairs the weight and activation of one k. One packed byte
// (two E2M1 codes, low nibble the even k) is one A register; one BF16x2
// activation word is one B register. Nothing is staged in shared memory but
// the final cross-warp combine.
//
// EXACT OPERANDS. Activations are the BF16 rows as they are (no conversion).
// An E2M1 value times its E4M3 group scale has at most 6 significant bits and
// lies in [2^-10, 2688], so the BF16 A operand is exactly that product (times
// 2^-8, `bm_dequant4` / `bm_scales` in common/bf16mma_dequant.cuh); an E4M3
// value is exact in BF16 too (`bm_fp8_pair`, times 2^-8). Accumulation is
// FP32: each MMA starts from zero and its result is added into the running
// FP32 sum with an IEEE add, so the tensor core's internal rounding stays
// within one k16 step. The 2^8, the NVFP4 scale2 and the FP8 block scale are
// applied in FP32 (scale2 once an output, a block scale once a 128-wide FP8
// chunk: the chunk's 8 MMAs summed, then fmaf into the accumulator).
//
// ROW INVARIANCE. An MMA output column depends only on its own B column and
// its A rows, and every other step of an output's sum is fixed by (N, K)
// alone: the chunk -> warp assignment, the MMA order inside a chunk, and the
// warp-order combine (warps 0..7, one fixed `__fadd_rn` chain) — never by M,
// by the row's tile or slot, or by the rows beside it. No atomics, no
// split-K across CTAs. Rows past M load zeros (B columns that touch no other
// column) and are never written. `examples/skinny_mma_microtest.rs` gates
// M-row launches against M one-row launches byte for byte.
//
// Limits (host-checked, `skinny_mma.rs`): K a multiple of the chunk (NVFP4
// 256, FP8 128; it also aligns every load), M in 1..=16 (t1, t2) or up to
// 8 x NT (wN), rows A[t] at A + t*K.

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include "atlas_pdl.cuh"
#include "bf16mma_dequant.cuh"

#define SK_WARPS 8u
#define SK_ROWS 16u  // outputs a CTA: the MMA's M

// Per family: a lane's run of consecutive K values a chunk (both weight rows
// get 32 bytes: NVFP4 64 values, FP8 32), the chunk (four lanes' runs), and
// the run's activation vectors a token row. Activations of an NVFP4 chunk are
// read when its MMAs start (from L1/L2: every CTA reads the same rows); the
// FP8 chunk's ride with its weights.
template <bool FP8>
struct SkFam {
    static constexpr unsigned RUN = FP8 ? 32u : 64u;
    static constexpr unsigned KC = 4u * RUN;
    static constexpr int XV = RUN / 8u;                   // uint4 of BF16 a token row
    static constexpr int WV = (FP8 ? RUN : RUN / 2u) / 16u;  // uint4 of a weight row
    static constexpr bool PREFETCH_A = FP8;
};

// L1-allocating streaming loads (.ca.L2::256B): on GB10 (sm_121a),
// L1::no_allocate caps streaming bandwidth at ~185-192 GB/s whereas
// .ca.L2::256B reaches ~238 GB/s. Volatile keeps each load ahead of the
// previous chunk's MMAs.
__device__ __forceinline__ uint4 sk_ldw(const void* p) {
    uint4 v;
    asm volatile("ld.global.ca.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ unsigned sk_ldw32(const void* p) {
    unsigned v;
    asm volatile("ld.global.ca.L2::256B.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ float sk_ldf(const float* p) {
    float v;
    asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ uint4 sk_lda(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

// B registers of MMA step j: activation words 2j, 2j+1 of the lane's run.
template <int XV>
__device__ __forceinline__ unsigned sk_b0(const uint4 (&x)[XV], int j) { return (j & 1) ? x[j >> 1].z : x[j >> 1].x; }
template <int XV>
__device__ __forceinline__ unsigned sk_b1(const uint4 (&x)[XV], int j) { return (j & 1) ? x[j >> 1].w : x[j >> 1].y; }

// One chunk's weights of a lane: 32 bytes of rows g and g + 8, and their scales.
struct SkW {
    uint4 w0[2], w1[2];
    unsigned s0, s1;  // NVFP4: the run's four E4M3 group scales of row g / g + 8
    float bs;         // FP8: the chunk's block scale x 2^8
};

// Where a CTA's 16 weight rows live.
struct SkTile {
    const unsigned char* w0p;  // weight row g (NVFP4: packed, K/2 bytes a row; FP8: K bytes)
    const unsigned char* w1p;  // row g + 8
    const unsigned char* s0p;  // NVFP4 group scales of row g (K/16 a row)
    const unsigned char* s1p;
    const float* bsp;          // FP8: the tile's row of block scales (K/128 a row)
    bool v0, v1;               // rows g, g + 8 exist
};

template <bool FP8>
__device__ __forceinline__ void sk_load_w(SkW& t, const SkTile& w, unsigned ch, unsigned c) {
    using F = SkFam<FP8>;
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    const unsigned kb = ch * F::KC + F::RUN * c;  // first K value of the lane's run
    const unsigned off = FP8 ? kb : kb / 2u;      // its byte in a weight row
    t.w0[0] = t.w0[1] = t.w1[0] = t.w1[1] = z;
    t.s0 = t.s1 = 0u;
    t.bs = 0.0f;
    if (w.v0) {
#pragma unroll
        for (int i = 0; i < F::WV; i++) t.w0[i] = sk_ldw(w.w0p + off + 16u * i);
        if (!FP8) t.s0 = sk_ldw32(w.s0p + kb / 16u);  // the run's four group scales
    }
    if (w.v1) {
#pragma unroll
        for (int i = 0; i < F::WV; i++) t.w1[i] = sk_ldw(w.w1p + off + 16u * i);
        if (!FP8) t.s1 = sk_ldw32(w.s1p + kb / 16u);
    }
    if (FP8) t.bs = __fmul_rn(sk_ldf(w.bsp + ch), 256.0f);
}

// The lane's activation runs of chunk ch for token rows 8t + g (zeros past M).
template <bool FP8, int NT>
__device__ __forceinline__ void sk_load_a(uint4 (&x)[NT][SkFam<FP8>::XV], const __nv_bfloat16* __restrict__ A,
                                          unsigned K, unsigned M, unsigned g, unsigned ch, unsigned c) {
    using F = SkFam<FP8>;
    const unsigned kb = ch * F::KC + F::RUN * c;
#pragma unroll
    for (int tt = 0; tt < NT; tt++) {
        const unsigned row = 8u * tt + g;
#pragma unroll
        for (int i = 0; i < F::XV; i++) x[tt][i] = make_uint4(0u, 0u, 0u, 0u);
        if (row < M) {
            const __nv_bfloat16* p = A + (unsigned long long)row * K + kb;
#pragma unroll
            for (int i = 0; i < F::XV; i++) x[tt][i] = sk_lda(p + 8 * i);
        }
    }
}

// One MMA from a zero accumulator, its four results then added into acc in
// FP32 (round to nearest): the tensor core's own accumulation rounding stays
// inside one k16 step and never compounds along K.
__device__ __forceinline__ void sk_mma_add(float (&acc)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                           unsigned b0, unsigned b1) {
    float p[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bm_mma(p, a0, a1, a2, a3, b0, b1);
#pragma unroll
    for (int i = 0; i < 4; i++) acc[i] = __fadd_rn(acc[i], p[i]);
}

// NVFP4: the chunk's 16 MMAs a token tile, each added into acc.
template <int NT>
__device__ __forceinline__ void sk_mma_w4(float (&acc)[NT][4], const SkW& t, const uint4 (&x)[NT][8]) {
    unsigned sc0[4], sc1[4];  // bf16x2 of scale x 2^118, the run's groups 0..3, rows g / g + 8
    bm_scales(t.s0, sc0);
    bm_scales(t.s1, sc1);
    const unsigned w0[8] = {t.w0[0].x, t.w0[0].y, t.w0[0].z, t.w0[0].w, t.w0[1].x, t.w0[1].y, t.w0[1].z, t.w0[1].w};
    const unsigned w1[8] = {t.w1[0].x, t.w1[0].y, t.w1[0].z, t.w1[0].w, t.w1[1].x, t.w1[1].y, t.w1[1].z, t.w1[1].w};
#pragma unroll
    for (int q = 0; q < 8; q++) {  // word q: bytes 4q..4q+3 (values 8q..8q+7), group q / 2
        const unsigned s0[4] = {sc0[q >> 1], sc0[q >> 1], sc0[q >> 1], sc0[q >> 1]};
        const unsigned s1[4] = {sc1[q >> 1], sc1[q >> 1], sc1[q >> 1], sc1[q >> 1]};
        unsigned d0[4], d1[4];
        bm_dequant4(w0[q], s0, d0);
        bm_dequant4(w1[q], s1, d1);
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int j = 2 * q + h;  // bytes 2j (values 4j, 4j+1) and 2j+1 (4j+2, 4j+3)
#pragma unroll
            for (int tt = 0; tt < NT; tt++)
                sk_mma_add(acc[tt], d0[2 * h], d1[2 * h], d0[2 * h + 1], d1[2 * h + 1], sk_b0<8>(x[tt], j),
                           sk_b1<8>(x[tt], j));
        }
    }
}

// FP8: the chunk's 8 MMAs added into a zeroed partial, then acc = fmaf(scale, partial, acc).
template <int NT>
__device__ __forceinline__ void sk_mma_w8(float (&acc)[NT][4], const SkW& t, const uint4 (&x)[NT][4]) {
    const unsigned w0[8] = {t.w0[0].x, t.w0[0].y, t.w0[0].z, t.w0[0].w, t.w0[1].x, t.w0[1].y, t.w0[1].z, t.w0[1].w};
    const unsigned w1[8] = {t.w1[0].x, t.w1[0].y, t.w1[0].z, t.w1[0].w, t.w1[1].x, t.w1[1].y, t.w1[1].z, t.w1[1].w};
    float part[NT][4];
#pragma unroll
    for (int tt = 0; tt < NT; tt++) part[tt][0] = part[tt][1] = part[tt][2] = part[tt][3] = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; j++) {  // word j: values 4j..4j+3 of each row
        const unsigned a0 = bm_fp8_pair<false>(w0[j]), a2 = bm_fp8_pair<true>(w0[j]);
        const unsigned a1 = bm_fp8_pair<false>(w1[j]), a3 = bm_fp8_pair<true>(w1[j]);
#pragma unroll
        for (int tt = 0; tt < NT; tt++)
            sk_mma_add(part[tt], a0, a1, a2, a3, sk_b0<4>(x[tt], j), sk_b1<4>(x[tt], j));
    }
#pragma unroll
    for (int tt = 0; tt < NT; tt++)
#pragma unroll
        for (int i = 0; i < 4; i++) acc[tt][i] = fmaf(t.bs, part[tt][i], acc[tt][i]);
}

// Output column of weight row n: identity, or the Q+gate deinterleave
// (interleaved [Q_h(hd) | G_h(hd)] rows -> [Q | G]).
struct SkCol {
    unsigned heads, head_dim;  // 0: identity
    __device__ __forceinline__ unsigned operator()(unsigned n) const {
        if (head_dim == 0u) return n;
        const unsigned group_dim = 2u * head_dim, h = n / group_dim, idx = n % group_dim;
        return idx < head_dim ? h * head_dim + idx : heads * head_dim + h * head_dim + (idx - head_dim);
    }
};

// One weight of a launch, and its output.
struct SkPart {
    const unsigned char* W;  // NVFP4 packed [N, K/2] or FP8 [N, K]
    const unsigned char* S;  // NVFP4 group scales [N, K/16]
    const float* BS;         // FP8 block scales [ceil(N/128), K/128]
    float fscale;            // FP32 factor an output (NVFP4: scale2 x 2^8; FP8: 1)
    __nv_bfloat16* C;        // output row t at C + t * c_stride
    unsigned N;
    SkCol col;
};

// The weight rows of global tile `tile` (part 0's tiles first).
template <bool FP8>
__device__ __forceinline__ SkTile sk_tile_at(const SkPart& p0, const SkPart& p1, unsigned tiles0, unsigned K,
                                             unsigned tile, unsigned g, unsigned& part, unsigned& r0) {
    part = tile < tiles0 ? 0u : 1u;
    const SkPart& p = part ? p1 : p0;
    r0 = (tile - (part ? tiles0 : 0u)) * SK_ROWS + g;
    const unsigned r1 = r0 + 8u;
    SkTile w;
    w.v0 = r0 < p.N;
    w.v1 = r1 < p.N;
    const unsigned long long row_bytes = FP8 ? K : K / 2u;
    w.w0p = p.W + (unsigned long long)(w.v0 ? r0 : 0u) * row_bytes;
    w.w1p = p.W + (unsigned long long)(w.v1 ? r1 : 0u) * row_bytes;
    w.s0p = FP8 ? nullptr : p.S + (unsigned long long)(w.v0 ? r0 : 0u) * (K / 16u);
    w.s1p = FP8 ? nullptr : p.S + (unsigned long long)(w.v1 ? r1 : 0u) * (K / 16u);
    // A tile's 16 rows sit in one 128-row block (16 divides 128).
    w.bsp = FP8 ? p.BS + (unsigned long long)((r0 - g) / 128u) * (K / 128u) : nullptr;
    return w;
}

// CTA blockIdx.x: its tile's 16 outputs over all K for all M rows. Warp w
// takes chunks w, w + 8, ... with its next chunk in flight; the 8 warps'
// sums combine in warp order through shared memory.
template <bool FP8, int NT>
__device__ __forceinline__ void sk_run(const __nv_bfloat16* __restrict__ A, unsigned M, unsigned K,
                                       unsigned c_stride, const SkPart& p0, const SkPart& p1) {
    using F = SkFam<FP8>;
    __shared__ float s_red[SK_WARPS][4 * NT][32];
    const unsigned warp = threadIdx.x / 32u, lane = threadIdx.x % 32u;
    const unsigned g = lane >> 2, c = lane & 3u;
    const unsigned chunks = K / F::KC;
    unsigned part, r0;
    const SkTile w = sk_tile_at<FP8>(p0, p1, (p0.N + SK_ROWS - 1u) / SK_ROWS, K, blockIdx.x, g, part, r0);
    float acc[NT][4];
#pragma unroll
    for (int tt = 0; tt < NT; tt++) acc[tt][0] = acc[tt][1] = acc[tt][2] = acc[tt][3] = 0.0f;
    SkW cur, nxt;
    uint4 xc[NT][F::XV], xn[NT][F::XV];
    if (warp < chunks) {
        sk_load_w<FP8>(cur, w, warp, c);
        if (F::PREFETCH_A) sk_load_a<FP8, NT>(xc, A, K, M, g, warp, c);
    }
    nxt = cur;
    for (unsigned ch = warp; ch < chunks; ch += SK_WARPS) {
        const bool more = ch + SK_WARPS < chunks;
        if (more) {
            sk_load_w<FP8>(nxt, w, ch + SK_WARPS, c);
            if (F::PREFETCH_A) sk_load_a<FP8, NT>(xn, A, K, M, g, ch + SK_WARPS, c);
        }
        if (!F::PREFETCH_A) sk_load_a<FP8, NT>(xc, A, K, M, g, ch, c);
        if constexpr (FP8) sk_mma_w8<NT>(acc, cur, xc);
        else sk_mma_w4<NT>(acc, cur, xc);
        cur = nxt;
        if (F::PREFETCH_A && more) {
#pragma unroll
            for (int tt = 0; tt < NT; tt++)
#pragma unroll
                for (int i = 0; i < F::XV; i++) xc[tt][i] = xn[tt][i];
        }
    }
    // Fixed-order combine of the 8 warps' K slices + coalesced row-wise epilogue.
#pragma unroll
    for (int tt = 0; tt < NT; tt++)
#pragma unroll
        for (int i = 0; i < 4; i++) s_red[warp][4 * tt + i][lane] = acc[tt][i];
    __syncthreads();
    if (warp != 0u) return;
    const SkPart& p = part ? p1 : p0;
    if (p.col.head_dim == 0u) {
        const unsigned r0_base = r0 - g;
        __shared__ __align__(16) __nv_bfloat16 s_out[8][16];
#pragma unroll
        for (int tt = 0; tt < NT; tt++) {
            __nv_bfloat16 bv[4];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                float v = 0.0f;
#pragma unroll
                for (unsigned ww = 0; ww < SK_WARPS; ww++) v = __fadd_rn(v, s_red[ww][4 * tt + i][lane]);
                bv[i] = __float2bfloat16_rn(__fmul_rn(v, p.fscale));
            }
            __syncwarp();
            s_out[2u * c][g] = bv[0];
            s_out[2u * c + 1u][g] = bv[1];
            s_out[2u * c][g + 8u] = bv[2];
            s_out[2u * c + 1u][g + 8u] = bv[3];
            __syncwarp();
            const unsigned col = lane & 15u, row_hi = lane >> 4;
            if (r0_base + col < p.N) {
#pragma unroll
                for (unsigned rm = 0; rm < 8u; rm += 2u) {
                    const unsigned m = 8u * tt + rm + row_hi;
                    if (m < M) p.C[(unsigned long long)m * c_stride + r0_base + col] = s_out[rm + row_hi][col];
                }
            }
        }
        return;
    }
#pragma unroll
    for (int tt = 0; tt < NT; tt++)
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const unsigned n = i < 2 ? r0 : r0 + 8u;
            const unsigned m = 8u * tt + 2u * c + (i & 1u);
            float v = 0.0f;
#pragma unroll
            for (unsigned ww = 0; ww < SK_WARPS; ww++) v = __fadd_rn(v, s_red[ww][4 * tt + i][lane]);
            if (n < p.N && m < M)
                p.C[(unsigned long long)m * c_stride + p.col(n)] = __float2bfloat16_rn(__fmul_rn(v, p.fscale));
        }
}

// Balanced-warp row-invariant NVFP4 skinny GEMM for M <= 8 on K = 2304 (9 warps x 1 chunk)
// and K = 3072 (6 warps x 2 chunks): eliminates the 8-warp K-tail imbalance (43.8% idle on
// K=2304, 25% idle on K=3072), doubles occupancy (2-3 CTAs/SM), and writes coalesced 32-byte
// sectors per row (bit-exact across M = 1..8).
template <unsigned WARPS, unsigned CHUNKS>
__device__ __forceinline__ void sk_run_w4_balanced(const __nv_bfloat16* __restrict__ A, unsigned M, unsigned K,
                                                   unsigned c_stride, const SkPart& p0, const SkPart& p1) {
    __shared__ float s_red[WARPS][4][32];
    __shared__ __align__(16) __nv_bfloat16 s_out[8][16];
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned g = lane >> 2, c = lane & 3u;
    unsigned part, r0;
    const SkTile w = sk_tile_at<false>(p0, p1, (p0.N + SK_ROWS - 1u) / SK_ROWS, K, blockIdx.x, g, part, r0);
    float acc[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
    if constexpr (CHUNKS == WARPS) {
        SkW cur;
        uint4 xc[1][8];
        sk_load_w<false>(cur, w, warp, c);
        sk_load_a<false, 1>(xc, A, K, M, g, warp, c);
        sk_mma_w4<1>(acc, cur, xc);
    } else {
        SkW cur, nxt;
        uint4 xc[1][8];
        sk_load_w<false>(cur, w, warp, c);
        nxt = cur;
#pragma unroll
        for (unsigned ch = warp; ch < CHUNKS; ch += WARPS) {
            if (ch + WARPS < CHUNKS) sk_load_w<false>(nxt, w, ch + WARPS, c);
            sk_load_a<false, 1>(xc, A, K, M, g, ch, c);
            sk_mma_w4<1>(acc, cur, xc);
            cur = nxt;
        }
    }
#pragma unroll
    for (int i = 0; i < 4; i++) s_red[warp][i][lane] = acc[0][i];
    __syncthreads();
    if (warp != 0u) return;
    const SkPart& p = part ? p1 : p0;
    const unsigned r0_base = r0 - g;
    __nv_bfloat16 bv[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        float v = 0.0f;
#pragma unroll
        for (unsigned ww = 0; ww < WARPS; ww++) v = __fadd_rn(v, s_red[ww][i][lane]);
        bv[i] = __float2bfloat16_rn(__fmul_rn(v, p.fscale));
    }
    __syncwarp();
    s_out[2u * c][g] = bv[0];
    s_out[2u * c + 1u][g] = bv[1];
    s_out[2u * c][g + 8u] = bv[2];
    s_out[2u * c + 1u][g + 8u] = bv[3];
    __syncwarp();
    const unsigned col = lane & 15u, row_hi = lane >> 4;
    if (r0_base + col < p.N) {
#pragma unroll
        for (unsigned rm = 0; rm < 8u; rm += 2u) {
            const unsigned m = rm + row_hi;
            if (m < M) p.C[(unsigned long long)m * c_stride + r0_base + col] = s_out[m][col];
        }
    }
}

// ── Wide: up to 8 x NT rows in one launch ──────────────────────────────────
// WIDE. Every (output, row) value is computed exactly as `sk_run` computes it:
// the chunk -> warp assignment, a chunk's MMA order (k16 step j = 0..15 for
// NVFP4, j = 0..7 then the block-scale fmaf for FP8), the FP32 add of each MMA
// into the row tile's accumulator, and the warps 0..7 combine are the same;
// only how many token tiles share the chunk's registers changes, and an MMA
// output column depends on its own B column alone. The chunk's weights
// (NVFP4: dequantized once into A fragments) stay in registers while the
// token tiles go through two at a time, so the weight streams once for all
// M rows; the combine runs two tiles a round through shared memory.

// NVFP4: the chunk's A fragments, dequantized once for every tile pair.
__device__ __forceinline__ void sk_dequant_w4(const SkW& t, unsigned (&d0)[8][4], unsigned (&d1)[8][4]) {
    unsigned sc0[4], sc1[4];
    bm_scales(t.s0, sc0);
    bm_scales(t.s1, sc1);
    const unsigned w0[8] = {t.w0[0].x, t.w0[0].y, t.w0[0].z, t.w0[0].w, t.w0[1].x, t.w0[1].y, t.w0[1].z, t.w0[1].w};
    const unsigned w1[8] = {t.w1[0].x, t.w1[0].y, t.w1[0].z, t.w1[0].w, t.w1[1].x, t.w1[1].y, t.w1[1].z, t.w1[1].w};
#pragma unroll
    for (int q = 0; q < 8; q++) {
        const unsigned s0[4] = {sc0[q >> 1], sc0[q >> 1], sc0[q >> 1], sc0[q >> 1]};
        const unsigned s1[4] = {sc1[q >> 1], sc1[q >> 1], sc1[q >> 1], sc1[q >> 1]};
        bm_dequant4(w0[q], s0, d0[q]);
        bm_dequant4(w1[q], s1, d1[q]);
    }
}

// FP8: the chunk's A fragments (word j: rows g / g + 8, values 4j..4j+3).
__device__ __forceinline__ void sk_frag_w8(const SkW& t, unsigned (&a)[8][4]) {
    const unsigned w0[8] = {t.w0[0].x, t.w0[0].y, t.w0[0].z, t.w0[0].w, t.w0[1].x, t.w0[1].y, t.w0[1].z, t.w0[1].w};
    const unsigned w1[8] = {t.w1[0].x, t.w1[0].y, t.w1[0].z, t.w1[0].w, t.w1[1].x, t.w1[1].y, t.w1[1].z, t.w1[1].w};
#pragma unroll
    for (int j = 0; j < 8; j++) {
        a[j][0] = bm_fp8_pair<false>(w0[j]);
        a[j][1] = bm_fp8_pair<false>(w1[j]);
        a[j][2] = bm_fp8_pair<true>(w0[j]);
        a[j][3] = bm_fp8_pair<true>(w1[j]);
    }
}

template <bool FP8, int NT>
__device__ __forceinline__ void sk_run_wide(const __nv_bfloat16* __restrict__ A, unsigned M, unsigned K,
                                            unsigned c_stride, const SkPart& p0, const SkPart& p1) {
    static_assert(NT % 2 == 0, "token tiles go two at a time");
    using F = SkFam<FP8>;
    __shared__ float s_red[SK_WARPS][8][32];
    const unsigned warp = threadIdx.x / 32u, lane = threadIdx.x % 32u;
    const unsigned g = lane >> 2, c = lane & 3u;
    const unsigned chunks = K / F::KC;
    unsigned part, r0;
    const SkTile w = sk_tile_at<FP8>(p0, p1, (p0.N + SK_ROWS - 1u) / SK_ROWS, K, blockIdx.x, g, part, r0);
    float acc[NT][4];
#pragma unroll
    for (int tt = 0; tt < NT; tt++) acc[tt][0] = acc[tt][1] = acc[tt][2] = acc[tt][3] = 0.0f;
    SkW cur, nxt;
    if (warp < chunks) sk_load_w<FP8>(cur, w, warp, c);
    nxt = cur;
    for (unsigned ch = warp; ch < chunks; ch += SK_WARPS) {
        if (ch + SK_WARPS < chunks) sk_load_w<FP8>(nxt, w, ch + SK_WARPS, c);
        if constexpr (FP8) {
            unsigned a[8][4];
            sk_frag_w8(cur, a);
#pragma unroll
            for (int tp = 0; tp < NT; tp += 2) {
                if (8u * tp >= M) break;
                uint4 x[2][F::XV];
                sk_load_a<FP8, 2>(x, A + (unsigned long long)(8u * tp) * K, K, M - 8u * tp, g, ch, c);
                float part2[2][4];
#pragma unroll
                for (int tt = 0; tt < 2; tt++) part2[tt][0] = part2[tt][1] = part2[tt][2] = part2[tt][3] = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; j++)
#pragma unroll
                    for (int tt = 0; tt < 2; tt++)
                        sk_mma_add(part2[tt], a[j][0], a[j][1], a[j][2], a[j][3], sk_b0<4>(x[tt], j), sk_b1<4>(x[tt], j));
#pragma unroll
                for (int tt = 0; tt < 2; tt++)
#pragma unroll
                    for (int i = 0; i < 4; i++) acc[tp + tt][i] = fmaf(cur.bs, part2[tt][i], acc[tp + tt][i]);
            }
        } else {
            unsigned d0[8][4], d1[8][4];
            sk_dequant_w4(cur, d0, d1);
#pragma unroll
            for (int tp = 0; tp < NT; tp += 2) {
                if (8u * tp >= M) break;
                uint4 x[2][F::XV];
                sk_load_a<FP8, 2>(x, A + (unsigned long long)(8u * tp) * K, K, M - 8u * tp, g, ch, c);
#pragma unroll
                for (int q = 0; q < 8; q++)
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        const int j = 2 * q + h;
#pragma unroll
                        for (int tt = 0; tt < 2; tt++)
                            sk_mma_add(acc[tp + tt], d0[q][2 * h], d1[q][2 * h], d0[q][2 * h + 1], d1[q][2 * h + 1],
                                       sk_b0<8>(x[tt], j), sk_b1<8>(x[tt], j));
                    }
            }
        }
        cur = nxt;
    }
    // Fixed-order combine of the 8 warps' K slices, two tiles a round.
    const SkPart& p = part ? p1 : p0;
#pragma unroll
    for (int tp = 0; tp < NT; tp += 2) {
        if (8u * tp >= M) break;  // uniform across the CTA
#pragma unroll
        for (int tt = 0; tt < 2; tt++)
#pragma unroll
            for (int i = 0; i < 4; i++) s_red[warp][4 * tt + i][lane] = acc[tp + tt][i];
        __syncthreads();
        if (warp == 0u) {
#pragma unroll
            for (int tt = 0; tt < 2; tt++)
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const unsigned n = i < 2 ? r0 : r0 + 8u;
                    const unsigned m = 8u * (tp + tt) + 2u * c + (i & 1u);
                    float v = 0.0f;
#pragma unroll
                    for (unsigned ww = 0; ww < SK_WARPS; ww++) v = __fadd_rn(v, s_red[ww][4 * tt + i][lane]);
                    if (n < p.N && m < M)
                        p.C[(unsigned long long)m * c_stride + p.col(n)] = __float2bfloat16_rn(__fmul_rn(v, p.fscale));
                }
        }
        __syncthreads();
    }
}

// NVFP4, two output tiles a CTA (32 outputs): the activation rows a chunk
// streams from L2 feed both tiles' MMAs, halving a wide call's activation
// traffic (what bounds the NVFP4 wide kernels past ~16 rows). Every
// (output, row) value is still `sk_run`'s: each tile's A fragments of a word
// are dequantized as `sk_mma_w4` dequantizes them (once per token-tile pair
// here), and each row tile's MMAs run in the same k16 order into its own
// accumulator. CTA b owns global tiles 2b and 2b + 1 (either may be part 1's).
template <int NT>
__device__ __forceinline__ void sk_run_wide_o2(const __nv_bfloat16* __restrict__ A, unsigned M, unsigned K,
                                               unsigned c_stride, const SkPart& p0, const SkPart& p1) {
    static_assert(NT % 2 == 0, "token tiles go two at a time");
    using F = SkFam<false>;
    __shared__ float s_red[SK_WARPS][8][32];
    const unsigned warp = threadIdx.x / 32u, lane = threadIdx.x % 32u;
    const unsigned g = lane >> 2, c = lane & 3u;
    const unsigned chunks = K / F::KC;
    const unsigned tiles0 = (p0.N + SK_ROWS - 1u) / SK_ROWS;
    unsigned part[2], r0[2];
    SkTile w[2];
#pragma unroll
    for (int o = 0; o < 2; o++) w[o] = sk_tile_at<false>(p0, p1, tiles0, K, 2u * blockIdx.x + o, g, part[o], r0[o]);
    float acc[2][NT][4];
#pragma unroll
    for (int o = 0; o < 2; o++)
#pragma unroll
        for (int tt = 0; tt < NT; tt++) acc[o][tt][0] = acc[o][tt][1] = acc[o][tt][2] = acc[o][tt][3] = 0.0f;
    SkW cur[2], nxt[2];
    if (warp < chunks) {
        sk_load_w<false>(cur[0], w[0], warp, c);
        sk_load_w<false>(cur[1], w[1], warp, c);
    }
    nxt[0] = cur[0];
    nxt[1] = cur[1];
    for (unsigned ch = warp; ch < chunks; ch += SK_WARPS) {
        if (ch + SK_WARPS < chunks) {
            sk_load_w<false>(nxt[0], w[0], ch + SK_WARPS, c);
            sk_load_w<false>(nxt[1], w[1], ch + SK_WARPS, c);
        }
        unsigned sc[2][2][4];  // [tile][row g / g + 8][group]
#pragma unroll
        for (int o = 0; o < 2; o++) {
            bm_scales(cur[o].s0, sc[o][0]);
            bm_scales(cur[o].s1, sc[o][1]);
        }
#pragma unroll
        for (int tp = 0; tp < NT; tp += 2) {
            if (8u * tp >= M) break;
            uint4 x[2][F::XV];
            sk_load_a<false, 2>(x, A + (unsigned long long)(8u * tp) * K, K, M - 8u * tp, g, ch, c);
#pragma unroll
            for (int q = 0; q < 8; q++) {
#pragma unroll
                for (int o = 0; o < 2; o++) {
                    const unsigned wq0 = (q < 4) ? ((const unsigned*)&cur[o].w0[0])[q] : ((const unsigned*)&cur[o].w0[1])[q - 4];
                    const unsigned wq1 = (q < 4) ? ((const unsigned*)&cur[o].w1[0])[q] : ((const unsigned*)&cur[o].w1[1])[q - 4];
                    const unsigned s0[4] = {sc[o][0][q >> 1], sc[o][0][q >> 1], sc[o][0][q >> 1], sc[o][0][q >> 1]};
                    const unsigned s1[4] = {sc[o][1][q >> 1], sc[o][1][q >> 1], sc[o][1][q >> 1], sc[o][1][q >> 1]};
                    unsigned d0[4], d1[4];
                    bm_dequant4(wq0, s0, d0);
                    bm_dequant4(wq1, s1, d1);
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        const int j = 2 * q + h;
#pragma unroll
                        for (int tt = 0; tt < 2; tt++)
                            sk_mma_add(acc[o][tp + tt], d0[2 * h], d1[2 * h], d0[2 * h + 1], d1[2 * h + 1],
                                       sk_b0<8>(x[tt], j), sk_b1<8>(x[tt], j));
                    }
                }
            }
        }
        cur[0] = nxt[0];
        cur[1] = nxt[1];
    }
    // Fixed-order combine, one output tile and two row tiles a round.
#pragma unroll
    for (int o = 0; o < 2; o++) {
        const SkPart& p = part[o] ? p1 : p0;
#pragma unroll
        for (int tp = 0; tp < NT; tp += 2) {
            if (8u * tp >= M) break;  // uniform across the CTA
#pragma unroll
            for (int tt = 0; tt < 2; tt++)
#pragma unroll
                for (int i = 0; i < 4; i++) s_red[warp][4 * tt + i][lane] = acc[o][tp + tt][i];
            __syncthreads();
            if (warp == 0u) {
#pragma unroll
                for (int tt = 0; tt < 2; tt++)
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        const unsigned n = i < 2 ? r0[o] : r0[o] + 8u;
                        const unsigned m = 8u * (tp + tt) + 2u * c + (i & 1u);
                        float v = 0.0f;
#pragma unroll
                        for (unsigned ww = 0; ww < SK_WARPS; ww++) v = __fadd_rn(v, s_red[ww][4 * tt + i][lane]);
                        if (n < p.N && m < M)
                            p.C[(unsigned long long)m * c_stride + p.col(n)] =
                                __float2bfloat16_rn(__fmul_rn(v, p.fscale));
                    }
            }
            __syncthreads();
        }
    }
}

// ── Entry points ────────────────────────────────────────────────────────────
// Grid: (ceil(N0/16) + ceil(N1/16), 1, 1), block 256; part 1 (N1 = 0: none)
// owns the CTAs past part 0's, and each output is the word a launch of its
// own weight alone writes. Output row t of part p at C_p + t * c_stride.
// One CTA an SM: the kernels are latency-bound streams, and the register
// budget of `__launch_bounds__(256, 1)` lets the compiler keep more of each
// warp's loads in flight than two smaller CTAs would (measured on GB10).

template <int NT>
__device__ __forceinline__ void sk_w4a16(const __nv_bfloat16* __restrict__ A, unsigned M, unsigned K,
                                         unsigned c_stride, const unsigned char* __restrict__ P0,
                                         const unsigned char* __restrict__ S0, float s0,
                                         __nv_bfloat16* __restrict__ C0, unsigned N0,
                                         const unsigned char* __restrict__ P1,
                                         const unsigned char* __restrict__ S1, float s1,
                                         __nv_bfloat16* __restrict__ C1, unsigned N1) {
    atlas_pdl_enter();
    const SkPart p0{P0, S0, nullptr, __fmul_rn(s0, 256.0f), C0, N0, SkCol{0u, 0u}};
    const SkPart p1{P1, S1, nullptr, __fmul_rn(s1, 256.0f), C1, N1, SkCol{0u, 0u}};
    sk_run<false, NT>(A, M, K, c_stride, p0, p1);
}

#define SK_W4_PARAMS                                                                                 \
    const __nv_bfloat16 *__restrict__ A, unsigned M, unsigned K, unsigned c_stride,                  \
        const unsigned char *__restrict__ P0, const unsigned char *__restrict__ S0, float s0,        \
        __nv_bfloat16 *__restrict__ C0, unsigned N0, const unsigned char *__restrict__ P1,           \
        const unsigned char *__restrict__ S1, float s1, __nv_bfloat16 *__restrict__ C1, unsigned N1
#define SK_W4_ARGS A, M, K, c_stride, P0, S0, s0, C0, N0, P1, S1, s1, C1, N1

extern "C" __global__ void __launch_bounds__(SK_WARPS * 32, 1) skinny_w4a16_t1(SK_W4_PARAMS) {
    sk_w4a16<1>(SK_W4_ARGS);
}
extern "C" __global__ void __launch_bounds__(9 * 32, 2) skinny_w4a16_t1_k2304(SK_W4_PARAMS) {
    atlas_pdl_enter();
    const SkPart p0{P0, S0, nullptr, __fmul_rn(s0, 256.0f), C0, N0, SkCol{0u, 0u}};
    const SkPart p1{P1, S1, nullptr, __fmul_rn(s1, 256.0f), C1, N1, SkCol{0u, 0u}};
    sk_run_w4_balanced<9u, 9u>(A, M, K, c_stride, p0, p1);
}
extern "C" __global__ void __launch_bounds__(6 * 32, 3) skinny_w4a16_t1_k3072(SK_W4_PARAMS) {
    atlas_pdl_enter();
    const SkPart p0{P0, S0, nullptr, __fmul_rn(s0, 256.0f), C0, N0, SkCol{0u, 0u}};
    const SkPart p1{P1, S1, nullptr, __fmul_rn(s1, 256.0f), C1, N1, SkCol{0u, 0u}};
    sk_run_w4_balanced<6u, 12u>(A, M, K, c_stride, p0, p1);
}
extern "C" __global__ void __launch_bounds__(SK_WARPS * 32, 1) skinny_w4a16_t2(SK_W4_PARAMS) {
    sk_w4a16<2>(SK_W4_ARGS);
}

template <int NT>
__device__ __forceinline__ void sk_w4a16_wide(SK_W4_PARAMS) {
    atlas_pdl_enter();
    const SkPart p0{P0, S0, nullptr, __fmul_rn(s0, 256.0f), C0, N0, SkCol{0u, 0u}};
    const SkPart p1{P1, S1, nullptr, __fmul_rn(s1, 256.0f), C1, N1, SkCol{0u, 0u}};
    sk_run_wide<false, NT>(A, M, K, c_stride, p0, p1);
}
extern "C" __global__ void __launch_bounds__(SK_WARPS * 32, 1) skinny_w4a16_w4(SK_W4_PARAMS) {
    sk_w4a16_wide<4>(SK_W4_ARGS);
}
extern "C" __global__ void __launch_bounds__(SK_WARPS * 32, 1) skinny_w4a16_w8(SK_W4_PARAMS) {
    sk_w4a16_wide<8>(SK_W4_ARGS);
}
extern "C" __global__ void __launch_bounds__(SK_WARPS * 32, 1) skinny_w4a16_w16(SK_W4_PARAMS) {
    sk_w4a16_wide<16>(SK_W4_ARGS);
}
// Two output tiles a CTA (grid: ceil(tiles / 2)), up to 64 rows.
extern "C" __global__ void __launch_bounds__(SK_WARPS * 32, 1) skinny_w4a16_x8(SK_W4_PARAMS) {
    atlas_pdl_enter();
    const SkPart p0{P0, S0, nullptr, __fmul_rn(s0, 256.0f), C0, N0, SkCol{0u, 0u}};
    const SkPart p1{P1, S1, nullptr, __fmul_rn(s1, 256.0f), C1, N1, SkCol{0u, 0u}};
    sk_run_wide_o2<8>(A, M, K, c_stride, p0, p1);
}

// Q+gate: N = heads x head_dim x 2 interleaved rows, C row t at C + t * N, [Q | G].
#define SK_QG_PARAMS                                                                                 \
    const __nv_bfloat16 *__restrict__ A, unsigned M, unsigned K, const unsigned char *__restrict__ P, \
        const unsigned char *__restrict__ S, float s2, __nv_bfloat16 *__restrict__ C, unsigned N,     \
        unsigned heads, unsigned head_dim

template <int NT>
__device__ __forceinline__ void sk_qg(SK_QG_PARAMS) {
    atlas_pdl_enter();
    const SkPart p{P, S, nullptr, __fmul_rn(s2, 256.0f), C, N, SkCol{heads, head_dim}};
    sk_run<false, NT>(A, M, K, N, p, p);
}

extern "C" __global__ void __launch_bounds__(SK_WARPS * 32, 1) skinny_qg_t1(SK_QG_PARAMS) {
    sk_qg<1>(A, M, K, P, S, s2, C, N, heads, head_dim);
}
extern "C" __global__ void __launch_bounds__(SK_WARPS * 32, 1) skinny_qg_t2(SK_QG_PARAMS) {
    sk_qg<2>(A, M, K, P, S, s2, C, N, heads, head_dim);
}

template <int NT>
__device__ __forceinline__ void sk_qg_wide(SK_QG_PARAMS) {
    atlas_pdl_enter();
    const SkPart p{P, S, nullptr, __fmul_rn(s2, 256.0f), C, N, SkCol{heads, head_dim}};
    sk_run_wide<false, NT>(A, M, K, N, p, p);
}
extern "C" __global__ void __launch_bounds__(SK_WARPS * 32, 1) skinny_qg_w4(SK_QG_PARAMS) {
    sk_qg_wide<4>(A, M, K, P, S, s2, C, N, heads, head_dim);
}
extern "C" __global__ void __launch_bounds__(SK_WARPS * 32, 1) skinny_qg_w8(SK_QG_PARAMS) {
    sk_qg_wide<8>(A, M, K, P, S, s2, C, N, heads, head_dim);
}
extern "C" __global__ void __launch_bounds__(SK_WARPS * 32, 1) skinny_qg_w16(SK_QG_PARAMS) {
    sk_qg_wide<16>(A, M, K, P, S, s2, C, N, heads, head_dim);
}
extern "C" __global__ void __launch_bounds__(SK_WARPS * 32, 1) skinny_qg_x8(SK_QG_PARAMS) {
    atlas_pdl_enter();
    const SkPart p{P, S, nullptr, __fmul_rn(s2, 256.0f), C, N, SkCol{heads, head_dim}};
    sk_run_wide_o2<8>(A, M, K, N, p, p);
}

// FP8: block_scale [ceil(N/128), K/128] FP32 a weight.
#define SK_W8_PARAMS                                                                                 \
    const __nv_bfloat16 *__restrict__ A, unsigned M, unsigned K, unsigned c_stride,                  \
        const unsigned char *__restrict__ B0, const float *__restrict__ BS0,                         \
        __nv_bfloat16 *__restrict__ C0, unsigned N0, const unsigned char *__restrict__ B1,           \
        const float *__restrict__ BS1, __nv_bfloat16 *__restrict__ C1, unsigned N1

template <int NT>
__device__ __forceinline__ void sk_w8a16(SK_W8_PARAMS) {
    atlas_pdl_enter();
    const SkPart p0{B0, nullptr, BS0, 1.0f, C0, N0, SkCol{0u, 0u}};
    const SkPart p1{B1, nullptr, BS1, 1.0f, C1, N1, SkCol{0u, 0u}};
    sk_run<true, NT>(A, M, K, c_stride, p0, p1);
}

extern "C" __global__ void __launch_bounds__(SK_WARPS * 32, 1) skinny_w8a16_t1(SK_W8_PARAMS) {
    sk_w8a16<1>(A, M, K, c_stride, B0, BS0, C0, N0, B1, BS1, C1, N1);
}
extern "C" __global__ void __launch_bounds__(SK_WARPS * 32, 1) skinny_w8a16_t2(SK_W8_PARAMS) {
    sk_w8a16<2>(A, M, K, c_stride, B0, BS0, C0, N0, B1, BS1, C1, N1);
}

template <int NT>
__device__ __forceinline__ void sk_w8a16_wide(SK_W8_PARAMS) {
    atlas_pdl_enter();
    const SkPart p0{B0, nullptr, BS0, 1.0f, C0, N0, SkCol{0u, 0u}};
    const SkPart p1{B1, nullptr, BS1, 1.0f, C1, N1, SkCol{0u, 0u}};
    sk_run_wide<true, NT>(A, M, K, c_stride, p0, p1);
}
extern "C" __global__ void __launch_bounds__(SK_WARPS * 32, 1) skinny_w8a16_w4(SK_W8_PARAMS) {
    sk_w8a16_wide<4>(A, M, K, c_stride, B0, BS0, C0, N0, B1, BS1, C1, N1);
}
extern "C" __global__ void __launch_bounds__(SK_WARPS * 32, 1) skinny_w8a16_w8(SK_W8_PARAMS) {
    sk_w8a16_wide<8>(A, M, K, c_stride, B0, BS0, C0, N0, B1, BS1, C1, N1);
}
extern "C" __global__ void __launch_bounds__(SK_WARPS * 32, 1) skinny_w8a16_w16(SK_W8_PARAMS) {
    sk_w8a16_wide<16>(A, M, K, c_stride, B0, BS0, C0, N0, B1, BS1, C1, N1);
}

// ── Fast NVFP4 direct decode/verify kernels ─────────────────────────────────
// Higher occupancy (4 warps for K >= 1024, 1 warp for K <= 512), streaming
// on-the-fly activation loads (drops register pressure from ~140 to ~72 regs),
// direct tensor-core FP32 accumulation (still 100% row-invariant), and a fused
// SwiGLU variant that computes 8 gate rows (top MMA half) and 8 matching up
// rows (bottom MMA half) in the same m16n8k16 instruction, applying SiLU(g)*u
// directly in registers with zero scratch buffer and zero extra kernel launch.

struct SkW4 {
    uint4 w0[2], w1[2];
    unsigned s0, s1;
};

__device__ __forceinline__ void sk_load_w4(SkW4& t, const SkTile& w, unsigned ch, unsigned c) {
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    const unsigned kb = ch * 256u + 64u * c;
    const unsigned off = kb >> 1;
    t.w0[0] = t.w0[1] = t.w1[0] = t.w1[1] = z;
    t.s0 = t.s1 = 0u;
    if (w.v0) {
        t.w0[0] = sk_ldw(w.w0p + off);
        t.w0[1] = sk_ldw(w.w0p + off + 16u);
        t.s0 = sk_ldw32(w.s0p + (kb >> 4));
    }
    if (w.v1) {
        t.w1[0] = sk_ldw(w.w1p + off);
        t.w1[1] = sk_ldw(w.w1p + off + 16u);
        t.s1 = sk_ldw32(w.s1p + (kb >> 4));
    }
}

template <int NT, unsigned NW, bool SWIGLU>
__device__ __forceinline__ void sk_run_fast(const __nv_bfloat16* __restrict__ A, unsigned M, unsigned K,
                                            unsigned c_stride, const SkPart& p0, const SkPart& p1) {
    __shared__ float s_red[NW > 1 ? NW : 1][NT <= 2 ? 4 * NT : 8][32];
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned g = lane >> 2, c = lane & 3u;
    const unsigned chunks = K >> 8;
    unsigned part = 0u, r0 = 0u;
    SkTile w;
    if constexpr (SWIGLU) {
        r0 = blockIdx.x * 8u + g;
        w.v0 = w.v1 = (r0 < p0.N);
        const unsigned long long row_bytes = K >> 1;
        const unsigned long long s_bytes = K >> 4;
        w.w0p = p0.W + (unsigned long long)(w.v0 ? r0 : 0u) * row_bytes;
        w.w1p = p1.W + (unsigned long long)(w.v1 ? r0 : 0u) * row_bytes;
        w.s0p = p0.S + (unsigned long long)(w.v0 ? r0 : 0u) * s_bytes;
        w.s1p = p1.S + (unsigned long long)(w.v1 ? r0 : 0u) * s_bytes;
        w.bsp = nullptr;
    } else {
        w = sk_tile_at<false>(p0, p1, (p0.N + SK_ROWS - 1u) / SK_ROWS, K, blockIdx.x, g, part, r0);
    }
    float acc[NT][4];
#pragma unroll
    for (int tt = 0; tt < NT; tt++) acc[tt][0] = acc[tt][1] = acc[tt][2] = acc[tt][3] = 0.0f;
    SkW4 cur, nxt;
    if (warp < chunks) sk_load_w4(cur, w, warp, c);
    for (unsigned ch = warp; ch < chunks; ch += NW) {
        if (ch + NW < chunks) sk_load_w4(nxt, w, ch + NW, c);
        unsigned sc0[4], sc1[4];
        bm_scales(cur.s0, sc0);
        bm_scales(cur.s1, sc1);
        const unsigned w0[8] = {cur.w0[0].x, cur.w0[0].y, cur.w0[0].z, cur.w0[0].w,
                                cur.w0[1].x, cur.w0[1].y, cur.w0[1].z, cur.w0[1].w};
        const unsigned w1[8] = {cur.w1[0].x, cur.w1[0].y, cur.w1[0].z, cur.w1[0].w,
                                cur.w1[1].x, cur.w1[1].y, cur.w1[1].z, cur.w1[1].w};
        const unsigned kb = ch * 256u + 64u * c;
        if constexpr (NT <= 4) {
            const __nv_bfloat16* a_ptr[NT];
            bool a_ok[NT];
#pragma unroll
            for (int tt = 0; tt < NT; tt++) {
                const unsigned row = 8u * tt + g;
                a_ok[tt] = row < M;
                a_ptr[tt] = A + (unsigned long long)(a_ok[tt] ? row : 0u) * K + kb;
            }
            uint4 x_cur[NT];
#pragma unroll
            for (int tt = 0; tt < NT; tt++) x_cur[tt] = a_ok[tt] ? sk_lda(a_ptr[tt]) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
            for (int q = 0; q < 8; q++) {
                uint4 x_nxt[NT];
                if (q + 1 < 8) {
#pragma unroll
                    for (int tt = 0; tt < NT; tt++)
                        x_nxt[tt] = a_ok[tt] ? sk_lda(a_ptr[tt] + 8 * (q + 1)) : make_uint4(0u, 0u, 0u, 0u);
                }
                const unsigned s0[4] = {sc0[q >> 1], sc0[q >> 1], sc0[q >> 1], sc0[q >> 1]};
                const unsigned s1[4] = {sc1[q >> 1], sc1[q >> 1], sc1[q >> 1], sc1[q >> 1]};
                unsigned d0[4], d1[4];
                bm_dequant4(w0[q], s0, d0);
                bm_dequant4(w1[q], s1, d1);
#pragma unroll
                for (int tt = 0; tt < NT; tt++) {
                    bm_mma(acc[tt], d0[0], d1[0], d0[1], d1[1], x_cur[tt].x, x_cur[tt].y);
                    bm_mma(acc[tt], d0[2], d1[2], d0[3], d1[3], x_cur[tt].z, x_cur[tt].w);
                }
                if (q + 1 < 8) {
#pragma unroll
                    for (int tt = 0; tt < NT; tt++) x_cur[tt] = x_nxt[tt];
                }
            }
        } else {
#pragma unroll
            for (int q = 0; q < 8; q++) {
                const unsigned s0[4] = {sc0[q >> 1], sc0[q >> 1], sc0[q >> 1], sc0[q >> 1]};
                const unsigned s1[4] = {sc1[q >> 1], sc1[q >> 1], sc1[q >> 1], sc1[q >> 1]};
                unsigned d0[4], d1[4];
                bm_dequant4(w0[q], s0, d0);
                bm_dequant4(w1[q], s1, d1);
#pragma unroll
                for (int tt = 0; tt < NT; tt++) {
                    if (8u * tt >= M) break;
                    const unsigned row = 8u * tt + g;
                    const uint4 xq = (row < M) ? sk_lda(A + (unsigned long long)row * K + kb + 8 * q)
                                               : make_uint4(0u, 0u, 0u, 0u);
                    bm_mma(acc[tt], d0[0], d1[0], d0[1], d1[1], xq.x, xq.y);
                    bm_mma(acc[tt], d0[2], d1[2], d0[3], d1[3], xq.z, xq.w);
                }
            }
        }
        cur = nxt;
    }

    constexpr int STEP = (NT <= 2) ? NT : 2;
    const SkPart& p = (!SWIGLU && part) ? p1 : p0;
#pragma unroll
    for (int tp = 0; tp < NT; tp += STEP) {
        if (8u * tp >= M) break;
        if constexpr (NW > 1) {
#pragma unroll
            for (int tt = 0; tt < STEP; tt++) {
                if (tp + tt < NT) {
#pragma unroll
                    for (int i = 0; i < 4; i++) s_red[warp][4 * tt + i][lane] = acc[tp + tt][i];
                }
            }
            __syncthreads();
        }
        if (warp == 0u) {
            if constexpr (SWIGLU) {
#pragma unroll
                for (int tt = 0; tt < STEP; tt++) {
                    if (tp + tt >= NT) break;
#pragma unroll
                    for (int k2 = 0; k2 < 2; k2++) {
                        float vg = 0.0f, vu = 0.0f;
                        if constexpr (NW == 1) {
                            vg = acc[tp + tt][k2];
                            vu = acc[tp + tt][2 + k2];
                        } else {
#pragma unroll
                            for (unsigned ww = 0; ww < NW; ww++) {
                                vg = __fadd_rn(vg, s_red[ww][4 * tt + k2][lane]);
                                vu = __fadd_rn(vu, s_red[ww][4 * tt + 2 + k2][lane]);
                            }
                        }
                        const unsigned m = 8u * (tp + tt) + 2u * c + k2;
                        if (r0 < p0.N && m < M) {
                            const float g_val = __fmul_rn(vg, p0.fscale);
                            const float u_val = __fmul_rn(vu, p1.fscale);
                            const float silu = g_val / (1.0f + expf(-g_val));
                            p0.C[(unsigned long long)m * c_stride + r0] = __float2bfloat16_rn(silu * u_val);
                        }
                    }
                }
            } else {
#pragma unroll
                for (int tt = 0; tt < STEP; tt++) {
                    if (tp + tt >= NT) break;
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        const unsigned n = i < 2 ? r0 : r0 + 8u;
                        const unsigned m = 8u * (tp + tt) + 2u * c + (i & 1u);
                        float v = 0.0f;
                        if constexpr (NW == 1) {
                            v = acc[tp + tt][i];
                        } else {
#pragma unroll
                            for (unsigned ww = 0; ww < NW; ww++) v = __fadd_rn(v, s_red[ww][4 * tt + i][lane]);
                        }
                        if (n < p.N && m < M)
                            p.C[(unsigned long long)m * c_stride + p.col(n)] =
                                __float2bfloat16_rn(__fmul_rn(v, p.fscale));
                    }
                }
            }
        }
        if constexpr (NW > 1 && NT > 2) __syncthreads();
    }
}

template <int NT, unsigned NW, bool SWIGLU>
__device__ __forceinline__ void sk_w4a16_fast_entry(SK_W4_PARAMS) {
    atlas_pdl_enter();
    const SkPart p0{P0, S0, nullptr, __fmul_rn(s0, 256.0f), C0, N0, SkCol{0u, 0u}};
    const SkPart p1{P1, S1, nullptr, __fmul_rn(s1, 256.0f), C1, N1, SkCol{0u, 0u}};
    sk_run_fast<NT, NW, SWIGLU>(A, M, K, c_stride, p0, p1);
}

// 4-warp fast kernels for K >= 1024 (128 threads, >=4 CTAs/SM -> 16-24 warps/SM)
extern "C" __global__ void __launch_bounds__(128, 4) skinny_w4a16_fast_t1(SK_W4_PARAMS) {
    sk_w4a16_fast_entry<1, 4, false>(SK_W4_ARGS);
}
extern "C" __global__ void __launch_bounds__(128, 4) skinny_w4a16_fast_t2(SK_W4_PARAMS) {
    sk_w4a16_fast_entry<2, 4, false>(SK_W4_ARGS);
}
extern "C" __global__ void __launch_bounds__(128, 3) skinny_w4a16_fast_t3(SK_W4_PARAMS) {
    sk_w4a16_fast_entry<3, 4, false>(SK_W4_ARGS);
}
extern "C" __global__ void __launch_bounds__(128, 2) skinny_w4a16_fast_w4(SK_W4_PARAMS) {
    sk_w4a16_fast_entry<4, 4, false>(SK_W4_ARGS);
}
extern "C" __global__ void __launch_bounds__(128, 2) skinny_w4a16_fast_w8(SK_W4_PARAMS) {
    sk_w4a16_fast_entry<8, 4, false>(SK_W4_ARGS);
}

// 1-warp fast kernels for small K (K = 256, 512, 768): zero idle warps, zero SMEM/sync
extern "C" __global__ void __launch_bounds__(32, 8) skinny_w4a16_fast_k1_t1(SK_W4_PARAMS) {
    sk_w4a16_fast_entry<1, 1, false>(SK_W4_ARGS);
}
extern "C" __global__ void __launch_bounds__(32, 8) skinny_w4a16_fast_k1_t2(SK_W4_PARAMS) {
    sk_w4a16_fast_entry<2, 1, false>(SK_W4_ARGS);
}
extern "C" __global__ void __launch_bounds__(32, 6) skinny_w4a16_fast_k1_t3(SK_W4_PARAMS) {
    sk_w4a16_fast_entry<3, 1, false>(SK_W4_ARGS);
}
extern "C" __global__ void __launch_bounds__(32, 4) skinny_w4a16_fast_k1_w4(SK_W4_PARAMS) {
    sk_w4a16_fast_entry<4, 1, false>(SK_W4_ARGS);
}
extern "C" __global__ void __launch_bounds__(32, 4) skinny_w4a16_fast_k1_w8(SK_W4_PARAMS) {
    sk_w4a16_fast_entry<8, 1, false>(SK_W4_ARGS);
}

// Fused SwiGLU kernels (C0 = SiLU(A @ P0^T) * (A @ P1^T), grid = ceil(N0 / 8))
extern "C" __global__ void __launch_bounds__(128, 4) skinny_w4a16_swiglu_fast_t1(SK_W4_PARAMS) {
    sk_w4a16_fast_entry<1, 4, true>(SK_W4_ARGS);
}
extern "C" __global__ void __launch_bounds__(128, 4) skinny_w4a16_swiglu_fast_t2(SK_W4_PARAMS) {
    sk_w4a16_fast_entry<2, 4, true>(SK_W4_ARGS);
}
extern "C" __global__ void __launch_bounds__(128, 3) skinny_w4a16_swiglu_fast_t3(SK_W4_PARAMS) {
    sk_w4a16_fast_entry<3, 4, true>(SK_W4_ARGS);
}
extern "C" __global__ void __launch_bounds__(128, 2) skinny_w4a16_swiglu_fast_w4(SK_W4_PARAMS) {
    sk_w4a16_fast_entry<4, 4, true>(SK_W4_ARGS);
}
extern "C" __global__ void __launch_bounds__(128, 2) skinny_w4a16_swiglu_fast_w8(SK_W4_PARAMS) {
    sk_w4a16_fast_entry<8, 4, true>(SK_W4_ARGS);
}

// ── Wave D1: Split-K=4 Fused `gdn_o`/`attn_o` (N=2048, K=4096) + Residual Add + Offset RMSNorm ──
// Grid: (512, 1, 1) = 128 output tiles x 4 K-splits (10.67 CTAs/SM -> 97% SM balance on 48 SMs!).
// Each warp processes exactly 1 K=256 chunk (zero loop overhead, low reg count); the last CTA
// reduces the 4 partials in FP32, updates `hidden` in-place, and writes `normed_out` (kills 40
// separate `launch_residual_add_rms_norm_offset` launches + eliminates `d_sub_out_` roundtrip!).
template <int NT>
__device__ __forceinline__ void sk_w4a16_o_splitk4_resid_norm_impl(
    const __nv_bfloat16* __restrict__ A, unsigned M,
    const unsigned char* __restrict__ W, const unsigned char* __restrict__ S, float s2,
    float* __restrict__ partials_f32, __nv_bfloat16* __restrict__ hidden_inout,
    const __nv_bfloat16* __restrict__ norm_w, __nv_bfloat16* __restrict__ normed_out,
    unsigned int* __restrict__ done_cnt, float eps) {
    atlas_pdl_enter();
    constexpr unsigned N = 2048u;
    constexpr unsigned K = 4096u;
    __shared__ float s_red[4][4 * NT][32];
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5, lane = tid & 31u;
    const unsigned g = lane >> 2, c = lane & 3u;

    const unsigned tile = blockIdx.x >> 2;  // 0..127
    const unsigned sp = blockIdx.x & 3u;    // 0..3
    const unsigned ch = sp * 4u + warp;     // 0..15 (exact 1 chunk/warp!)
    const unsigned r0 = tile * 16u + g;
    const unsigned r1 = r0 + 8u;

    const unsigned kb = ch * 256u + 64u * c;
    const unsigned off = kb >> 1;
    const unsigned soff = kb >> 4;
    const unsigned char* w0p = W + (unsigned long long)r0 * (K >> 1);
    const unsigned char* w1p = W + (unsigned long long)r1 * (K >> 1);
    const unsigned char* s0p = S + (unsigned long long)r0 * (K >> 4);
    const unsigned char* s1p = S + (unsigned long long)r1 * (K >> 4);

    const uint4 w0_0 = sk_ldw(w0p + off);
    const uint4 w0_1 = sk_ldw(w0p + off + 16u);
    const unsigned sc0_raw = sk_ldw32(s0p + soff);
    const uint4 w1_0 = sk_ldw(w1p + off);
    const uint4 w1_1 = sk_ldw(w1p + off + 16u);
    const unsigned sc1_raw = sk_ldw32(s1p + soff);

    unsigned sc0[4], sc1[4];
    bm_scales(sc0_raw, sc0);
    bm_scales(sc1_raw, sc1);
    const unsigned w0[8] = {w0_0.x, w0_0.y, w0_0.z, w0_0.w, w0_1.x, w0_1.y, w0_1.z, w0_1.w};
    const unsigned w1[8] = {w1_0.x, w1_0.y, w1_0.z, w1_0.w, w1_1.x, w1_1.y, w1_1.z, w1_1.w};

    float acc[NT][4];
#pragma unroll
    for (int tt = 0; tt < NT; ++tt) acc[tt][0] = acc[tt][1] = acc[tt][2] = acc[tt][3] = 0.0f;

    const __nv_bfloat16* a_ptr[NT];
    bool a_ok[NT];
#pragma unroll
    for (int tt = 0; tt < NT; ++tt) {
        const unsigned row = 8u * tt + g;
        a_ok[tt] = row < M;
        a_ptr[tt] = A + (unsigned long long)(a_ok[tt] ? row : 0u) * K + kb;
    }
    uint4 x_cur[NT];
#pragma unroll
    for (int tt = 0; tt < NT; ++tt) {
        x_cur[tt] = a_ok[tt] ? sk_lda(a_ptr[tt]) : make_uint4(0u, 0u, 0u, 0u);
    }
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        uint4 x_nxt[NT];
        if (q + 1 < 8) {
#pragma unroll
            for (int tt = 0; tt < NT; ++tt) {
                x_nxt[tt] = a_ok[tt] ? sk_lda(a_ptr[tt] + 8 * (q + 1)) : make_uint4(0u, 0u, 0u, 0u);
            }
        }
        const unsigned s0v[4] = {sc0[q >> 1], sc0[q >> 1], sc0[q >> 1], sc0[q >> 1]};
        const unsigned s1v[4] = {sc1[q >> 1], sc1[q >> 1], sc1[q >> 1], sc1[q >> 1]};
        unsigned d0[4], d1[4];
        bm_dequant4(w0[q], s0v, d0);
        bm_dequant4(w1[q], s1v, d1);
#pragma unroll
        for (int tt = 0; tt < NT; ++tt) {
            bm_mma(acc[tt], d0[0], d1[0], d0[1], d1[1], x_cur[tt].x, x_cur[tt].y);
            bm_mma(acc[tt], d0[2], d1[2], d0[3], d1[3], x_cur[tt].z, x_cur[tt].w);
        }
        if (q + 1 < 8) {
#pragma unroll
            for (int tt = 0; tt < NT; ++tt) x_cur[tt] = x_nxt[tt];
        }
    }

#pragma unroll
    for (int tt = 0; tt < NT; ++tt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) s_red[warp][4 * tt + i][lane] = acc[tt][i];
    }
    __syncthreads();
    if (warp == 0u) {
#pragma unroll
        for (int tt = 0; tt < NT; ++tt) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const unsigned n = (i < 2) ? r0 : r1;
                const unsigned m = 8u * tt + 2u * c + (i & 1u);
                if (m < M) {
                    const float v = (s_red[0][4 * tt + i][lane] + s_red[1][4 * tt + i][lane]) +
                                    (s_red[2][4 * tt + i][lane] + s_red[3][4 * tt + i][lane]);
                    asm volatile("st.global.cg.f32 [%0], %1;"
                                 :: "l"(partials_f32 + ((size_t)(sp * M + m) * N) + n), "f"(v)
                                 : "memory");
                }
            }
        }
    }
    __syncthreads();
    __threadfence();
    __shared__ int s_is_last;
    if (tid == 0u) {
        unsigned int prev;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                     : "=r"(prev) : "l"(done_cnt) : "memory");
        const int last = (prev == gridDim.x - 1u) ? 1 : 0;
        if (last) {
            asm volatile("st.global.cg.u32 [%0], 0;" :: "l"(done_cnt) : "memory");
        }
        s_is_last = last;
    }
    __syncthreads();
    if (!s_is_last) return;

    // Last CTA: deterministic FP32 split-K combine + residual add + offset RMSNorm for all M rows!
    const float fscale = __fmul_rn(s2, 256.0f);
    const uint4* w4 = reinterpret_cast<const uint4*>(norm_w);
    const uint4 wv0 = __ldg(&w4[tid]);
    const uint4 wv1 = __ldg(&w4[tid + 128u]);
    const __nv_bfloat162* wb0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
    const __nv_bfloat162* wb1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
    float wf[16];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f0 = __bfloat1622float2(wb0[i]);
        const float2 f1 = __bfloat1622float2(wb1[i]);
        wf[2 * i] = 1.0f + f0.x;
        wf[2 * i + 1] = 1.0f + f0.y;
        wf[8 + 2 * i] = 1.0f + f1.x;
        wf[8 + 2 * i + 1] = 1.0f + f1.y;
    }

    __shared__ float s_wsq[4];
    for (unsigned m = 0u; m < M; ++m) {
        const size_t row_off8 = (size_t)m * 256u;
        uint4* h4 = reinterpret_cast<uint4*>(hidden_inout) + row_off8;
        uint4* n4 = reinterpret_cast<uint4*>(normed_out) + row_off8;
        const float* p0 = partials_f32 + ((size_t)(0u * M + m) * N);
        const float* p1 = partials_f32 + ((size_t)(1u * M + m) * N);
        const float* p2 = partials_f32 + ((size_t)(2u * M + m) * N);
        const float* p3 = partials_f32 + ((size_t)(3u * M + m) * N);

        float xv[16];
        float sq = 0.0f;
#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
            const unsigned u_idx = tid + (unsigned)blk * 128u;
            const unsigned c0 = u_idx * 8u;
            const uint4 hv = __ldcg(&h4[u_idx]);
            const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hv);
            uint4 nh;
            __nv_bfloat162* nhb = reinterpret_cast<__nv_bfloat162*>(&nh);
            const float4 q00 = __ldcg(reinterpret_cast<const float4*>(p0 + c0));
            const float4 q01 = __ldcg(reinterpret_cast<const float4*>(p0 + c0 + 4u));
            const float4 q10 = __ldcg(reinterpret_cast<const float4*>(p1 + c0));
            const float4 q11 = __ldcg(reinterpret_cast<const float4*>(p1 + c0 + 4u));
            const float4 q20 = __ldcg(reinterpret_cast<const float4*>(p2 + c0));
            const float4 q21 = __ldcg(reinterpret_cast<const float4*>(p2 + c0 + 4u));
            const float4 q30 = __ldcg(reinterpret_cast<const float4*>(p3 + c0));
            const float4 q31 = __ldcg(reinterpret_cast<const float4*>(p3 + c0 + 4u));
            const float s[8] = {
                ((q00.x + q10.x) + (q20.x + q30.x)) * fscale,
                ((q00.y + q10.y) + (q20.y + q30.y)) * fscale,
                ((q00.z + q10.z) + (q20.z + q30.z)) * fscale,
                ((q00.w + q10.w) + (q20.w + q30.w)) * fscale,
                ((q01.x + q11.x) + (q21.x + q31.x)) * fscale,
                ((q01.y + q11.y) + (q21.y + q31.y)) * fscale,
                ((q01.z + q11.z) + (q21.z + q31.z)) * fscale,
                ((q01.w + q11.w) + (q21.w + q31.w)) * fscale,
            };
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 hf = __bfloat1622float2(hb[i]);
                const __nv_bfloat162 sb = __floats2bfloat162_rn(s[2 * i], s[2 * i + 1]);
                const float2 sf = __bfloat1622float2(sb);
                const __nv_bfloat162 sum2 = __floats2bfloat162_rn(hf.x + sf.x, hf.y + sf.y);
                nhb[i] = sum2;
                const float2 sm = __bfloat1622float2(sum2);
                xv[blk * 8 + 2 * i] = sm.x;
                xv[blk * 8 + 2 * i + 1] = sm.y;
                sq = fmaf(sm.x, sm.x, fmaf(sm.y, sm.y, sq));
            }
            h4[u_idx] = nh;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
        if (lane == 0u) s_wsq[warp] = sq;
        __syncthreads();
        const float tot = (s_wsq[0] + s_wsq[1]) + (s_wsq[2] + s_wsq[3]);
        const float inv_rms = rsqrtf(tot * (1.0f / 2048.0f) + eps);
#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
            uint4 ov;
            __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                ob[i] = __floats2bfloat162_rn(xv[blk * 8 + 2 * i] * inv_rms * wf[blk * 8 + 2 * i],
                                              xv[blk * 8 + 2 * i + 1] * inv_rms * wf[blk * 8 + 2 * i + 1]);
            }
            n4[tid + (unsigned)blk * 128u] = ov;
        }
        __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(128, 4) skinny_w4a16_o_splitk4_resid_norm_t1(
    const __nv_bfloat16* __restrict__ A, unsigned M,
    const unsigned char* __restrict__ W, const unsigned char* __restrict__ S, float s2,
    float* __restrict__ partials_f32, __nv_bfloat16* __restrict__ hidden_inout,
    const __nv_bfloat16* __restrict__ norm_w, __nv_bfloat16* __restrict__ normed_out,
    unsigned int* __restrict__ done_cnt, float eps) {
    sk_w4a16_o_splitk4_resid_norm_impl<1>(A, M, W, S, s2, partials_f32, hidden_inout, norm_w,
                                          normed_out, done_cnt, eps);
}

extern "C" __global__ void __launch_bounds__(128, 4) skinny_w4a16_o_splitk4_resid_norm_t2(
    const __nv_bfloat16* __restrict__ A, unsigned M,
    const unsigned char* __restrict__ W, const unsigned char* __restrict__ S, float s2,
    float* __restrict__ partials_f32, __nv_bfloat16* __restrict__ hidden_inout,
    const __nv_bfloat16* __restrict__ norm_w, __nv_bfloat16* __restrict__ normed_out,
    unsigned int* __restrict__ done_cnt, float eps) {
    sk_w4a16_o_splitk4_resid_norm_impl<2>(A, M, W, S, s2, partials_f32, hidden_inout, norm_w,
                                          normed_out, done_cnt, eps);
}

// ── Wave D5-B2: ZERO-Atomic Wave-Balanced Split-K (`L2-hot partials`) + Parallel `M`-CTA Norm! ──
// Eliminates 512/768-CTA `done_cnt` atomic contention AND 1-SM sequential epilogue across M rows!
// Part 1: Pure Split-K MMA writing FP32 partials directly into L2 (`st.global.wb`, zero fences!).
template <int NT, unsigned K_DIM, unsigned SPLIT_K>
__device__ __forceinline__ void sk_w4a16_splitk_only_impl(
    const __nv_bfloat16* __restrict__ A, unsigned M,
    const unsigned char* __restrict__ W, const unsigned char* __restrict__ S,
    float* __restrict__ partials_f32) {
    atlas_pdl_enter();
    constexpr unsigned N = 2048u;
    constexpr unsigned CHUNKS_PER_WARP = (K_DIM / 256u) / (SPLIT_K * 4u);
    static_assert(CHUNKS_PER_WARP * SPLIT_K * 4u * 256u == K_DIM, "K_DIM must divide SPLIT_K * 1024");

    __shared__ float s_red[4][4 * NT][32];
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5, lane = tid & 31u;
    const unsigned g = lane >> 2, c = lane & 3u;

    const unsigned tile = blockIdx.x / SPLIT_K;  // 0..127
    const unsigned sp = blockIdx.x % SPLIT_K;    // 0..SPLIT_K-1
    const unsigned r0 = tile * 16u + g;
    const unsigned r1 = r0 + 8u;
    const unsigned char* w0p = W + (unsigned long long)r0 * (K_DIM >> 1);
    const unsigned char* w1p = W + (unsigned long long)r1 * (K_DIM >> 1);
    const unsigned char* s0p = S + (unsigned long long)r0 * (K_DIM >> 4);
    const unsigned char* s1p = S + (unsigned long long)r1 * (K_DIM >> 4);

    float acc[NT][4];
#pragma unroll
    for (int tt = 0; tt < NT; ++tt) acc[tt][0] = acc[tt][1] = acc[tt][2] = acc[tt][3] = 0.0f;

    auto load_chunk = [&](unsigned ch, uint4& w0_0, uint4& w0_1, unsigned& sc0_raw,
                          uint4& w1_0, uint4& w1_1, unsigned& sc1_raw) {
        const unsigned kb = ch * 256u + 64u * c;
        const unsigned off = kb >> 1;
        const unsigned soff = kb >> 4;
        w0_0 = sk_ldw(w0p + off);
        w0_1 = sk_ldw(w0p + off + 16u);
        sc0_raw = sk_ldw32(s0p + soff);
        w1_0 = sk_ldw(w1p + off);
        w1_1 = sk_ldw(w1p + off + 16u);
        sc1_raw = sk_ldw32(s1p + soff);
    };

    uint4 cur_w0_0, cur_w0_1, cur_w1_0, cur_w1_1;
    unsigned cur_sc0, cur_sc1;
    load_chunk((sp * 4u + warp) * CHUNKS_PER_WARP, cur_w0_0, cur_w0_1, cur_sc0,
               cur_w1_0, cur_w1_1, cur_sc1);

#pragma unroll
    for (unsigned ci = 0u; ci < CHUNKS_PER_WARP; ++ci) {
        const unsigned ch = (sp * 4u + warp) * CHUNKS_PER_WARP + ci;
        uint4 nxt_w0_0{}, nxt_w0_1{}, nxt_w1_0{}, nxt_w1_1{};
        unsigned nxt_sc0 = 0u, nxt_sc1 = 0u;
        if (ci + 1u < CHUNKS_PER_WARP) {
            load_chunk(ch + 1u, nxt_w0_0, nxt_w0_1, nxt_sc0, nxt_w1_0, nxt_w1_1, nxt_sc1);
        }
        const unsigned kb = ch * 256u + 64u * c;
        unsigned sc0[4], sc1[4];
        bm_scales(cur_sc0, sc0);
        bm_scales(cur_sc1, sc1);
        const unsigned w0[8] = {cur_w0_0.x, cur_w0_0.y, cur_w0_0.z, cur_w0_0.w,
                                cur_w0_1.x, cur_w0_1.y, cur_w0_1.z, cur_w0_1.w};
        const unsigned w1[8] = {cur_w1_0.x, cur_w1_0.y, cur_w1_0.z, cur_w1_0.w,
                                cur_w1_1.x, cur_w1_1.y, cur_w1_1.z, cur_w1_1.w};

        const __nv_bfloat16* a_ptr[NT];
        bool a_ok[NT];
#pragma unroll
        for (int tt = 0; tt < NT; ++tt) {
            const unsigned row = 8u * tt + g;
            a_ok[tt] = row < M;
            a_ptr[tt] = A + (unsigned long long)(a_ok[tt] ? row : 0u) * K_DIM + kb;
        }
        uint4 x_cur[NT];
#pragma unroll
        for (int tt = 0; tt < NT; ++tt) {
            x_cur[tt] = a_ok[tt] ? sk_lda(a_ptr[tt]) : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            uint4 x_nxt[NT];
            if (q + 1 < 8) {
#pragma unroll
                for (int tt = 0; tt < NT; ++tt) {
                    x_nxt[tt] = a_ok[tt] ? sk_lda(a_ptr[tt] + 8 * (q + 1)) : make_uint4(0u, 0u, 0u, 0u);
                }
            }
            const unsigned s0v[4] = {sc0[q >> 1], sc0[q >> 1], sc0[q >> 1], sc0[q >> 1]};
            const unsigned s1v[4] = {sc1[q >> 1], sc1[q >> 1], sc1[q >> 1], sc1[q >> 1]};
            unsigned d0[4], d1[4];
            bm_dequant4(w0[q], s0v, d0);
            bm_dequant4(w1[q], s1v, d1);
#pragma unroll
            for (int tt = 0; tt < NT; ++tt) {
                bm_mma(acc[tt], d0[0], d1[0], d0[1], d1[1], x_cur[tt].x, x_cur[tt].y);
                bm_mma(acc[tt], d0[2], d1[2], d0[3], d1[3], x_cur[tt].z, x_cur[tt].w);
            }
            if (q + 1 < 8) {
#pragma unroll
                for (int tt = 0; tt < NT; ++tt) x_cur[tt] = x_nxt[tt];
            }
        }
        cur_w0_0 = nxt_w0_0; cur_w0_1 = nxt_w0_1; cur_sc0 = nxt_sc0;
        cur_w1_0 = nxt_w1_0; cur_w1_1 = nxt_w1_1; cur_sc1 = nxt_sc1;
    }

    __shared__ float s_out[8 * NT][17];
#pragma unroll
    for (int tt = 0; tt < NT; ++tt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) s_red[warp][4 * tt + i][lane] = acc[tt][i];
    }
    __syncthreads();
    if (warp == 0u) {
#pragma unroll
        for (int tt = 0; tt < NT; ++tt) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const unsigned nl = (i < 2) ? g : (g + 8u);
                const unsigned m = 8u * tt + 2u * c + (i & 1u);
                if (m < M) {
                    s_out[m][nl] = (s_red[0][4 * tt + i][lane] + s_red[1][4 * tt + i][lane]) +
                                   (s_red[2][4 * tt + i][lane] + s_red[3][4 * tt + i][lane]);
                }
            }
        }
    }
    __syncthreads();
    // 100% coalesced 64-byte contiguous row stores across all 128 threads (zero scatter!)
    const unsigned nl = tid & 15u;
    const unsigned n_col = tile * 16u + nl;
#pragma unroll
    for (int tt = 0; tt < NT; ++tt) {
        const unsigned m = static_cast<unsigned>(tt) * 8u + (tid >> 4);
        if (m < M) {
            partials_f32[((size_t)(sp * M + m) * N) + n_col] = s_out[m][nl];
        }
    }
}

// Part 2: Parallel `M`-CTA (`Grid(M), Block(256)`) L2-hot Split-K combine + optional resid + RMSNorm!
template <unsigned SPLIT_K, bool ADD_RESID, bool OFFSET_NORM>
__global__ void __launch_bounds__(256) sk_w4a16_splitk_combine_norm_2048_kernel(
    const float* __restrict__ partials_f32, float fscale,
    __nv_bfloat16* __restrict__ hidden_inout, const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ normed_out, unsigned M, float eps) {
    atlas_pdl_enter();
    const unsigned m = blockIdx.x;
    if (m >= M) return;
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned c0 = tid * 8u;
    const size_t row_off8 = static_cast<size_t>(m) * 256u + tid;

    float s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (unsigned ksp = 0u; ksp < SPLIT_K; ++ksp) {
        const float* pp = partials_f32 + ((size_t)(ksp * M + m) * 2048u) + c0;
        const float4 q0 = *reinterpret_cast<const float4*>(pp);
        const float4 q1 = *reinterpret_cast<const float4*>(pp + 4u);
        s[0] += q0.x; s[1] += q0.y; s[2] += q0.z; s[3] += q0.w;
        s[4] += q1.x; s[5] += q1.y; s[6] += q1.z; s[7] += q1.w;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) s[j] *= fscale;

    const uint4 wv = __ldg(&reinterpret_cast<const uint4*>(norm_w)[tid]);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
    float xv[8], wf[8];
    float sq = 0.0f;
    if constexpr (ADD_RESID) {
        uint4* h4 = reinterpret_cast<uint4*>(hidden_inout);
        const uint4 hv = h4[row_off8];
        const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hv);
        uint4 nh;
        __nv_bfloat162* nhb = reinterpret_cast<__nv_bfloat162*>(&nh);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 hf = __bfloat1622float2(hb[i]);
            const float2 w2 = __bfloat1622float2(wb[i]);
            const __nv_bfloat162 sb = __floats2bfloat162_rn(s[2 * i], s[2 * i + 1]);
            const float2 sf = __bfloat1622float2(sb);
            const __nv_bfloat162 sum2 = __floats2bfloat162_rn(hf.x + sf.x, hf.y + sf.y);
            nhb[i] = sum2;
            const float2 sm = __bfloat1622float2(sum2);
            xv[2 * i] = sm.x;
            xv[2 * i + 1] = sm.y;
            wf[2 * i] = OFFSET_NORM ? (1.0f + w2.x) : w2.x;
            wf[2 * i + 1] = OFFSET_NORM ? (1.0f + w2.y) : w2.y;
            sq = fmaf(sm.x, sm.x, fmaf(sm.y, sm.y, sq));
        }
        h4[row_off8] = nh;
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 w2 = __bfloat1622float2(wb[i]);
            const __nv_bfloat162 sb = __floats2bfloat162_rn(s[2 * i], s[2 * i + 1]);
            const float2 sm = __bfloat1622float2(sb);
            xv[2 * i] = sm.x;
            xv[2 * i + 1] = sm.y;
            wf[2 * i] = OFFSET_NORM ? (1.0f + w2.x) : w2.x;
            wf[2 * i + 1] = OFFSET_NORM ? (1.0f + w2.y) : w2.y;
            sq = fmaf(sm.x, sm.x, fmaf(sm.y, sm.y, sq));
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_wsq[8];
    if (lane == 0u) s_wsq[warp] = sq;
    __syncthreads();
    if (tid < 8u) {
        float t = s_wsq[tid];
        t += __shfl_xor_sync(0xFFu, t, 4);
        t += __shfl_xor_sync(0xFFu, t, 2);
        t += __shfl_xor_sync(0xFFu, t, 1);
        if (tid == 0u) s_wsq[0] = rsqrtf(t * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    const float inv_rms = s_wsq[0];

    uint4 ov;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        ob[i] = __floats2bfloat162_rn(xv[2 * i] * inv_rms * wf[2 * i],
                                      xv[2 * i + 1] * inv_rms * wf[2 * i + 1]);
    }
    reinterpret_cast<uint4*>(normed_out)[row_off8] = ov;
}

// Target GDN/Attn O projection (`N=2048, K=4096, SPLIT_K=4, Grid(512)` -> ZERO atomics!)
extern "C" __global__ void __launch_bounds__(128, 4) skinny_w4a16_o_sk4_only_t1(
    const __nv_bfloat16* __restrict__ A, unsigned M,
    const unsigned char* __restrict__ W, const unsigned char* __restrict__ S,
    float* __restrict__ partials_f32) {
    sk_w4a16_splitk_only_impl<1, 4096u, 4u>(A, M, W, S, partials_f32);
}

extern "C" __global__ void __launch_bounds__(128, 4) skinny_w4a16_o_sk4_only_t2(
    const __nv_bfloat16* __restrict__ A, unsigned M,
    const unsigned char* __restrict__ W, const unsigned char* __restrict__ S,
    float* __restrict__ partials_f32) {
    sk_w4a16_splitk_only_impl<2, 4096u, 4u>(A, M, W, S, partials_f32);
}

// DSpark `o` (`K=2048, SPLIT_K=2, Grid(256)`), `down` (`K=6144, SPLIT_K=3, Grid(384)=8/SM!`), `fc` (`K=10240, SPLIT_K=5`)
extern "C" __global__ void __launch_bounds__(128, 4) skinny_w4a16_dspark_o_sk2_only_t2(
    const __nv_bfloat16* __restrict__ A, unsigned M,
    const unsigned char* __restrict__ W, const unsigned char* __restrict__ S,
    float* __restrict__ partials_f32) {
    sk_w4a16_splitk_only_impl<2, 2048u, 2u>(A, M, W, S, partials_f32);
}

extern "C" __global__ void __launch_bounds__(128, 4) skinny_w4a16_dspark_down_sk3_only_t2(
    const __nv_bfloat16* __restrict__ A, unsigned M,
    const unsigned char* __restrict__ W, const unsigned char* __restrict__ S,
    float* __restrict__ partials_f32) {
    sk_w4a16_splitk_only_impl<2, 6144u, 3u>(A, M, W, S, partials_f32);
}

extern "C" __global__ void __launch_bounds__(128, 4) skinny_w4a16_dspark_fc_sk5_only_t1(
    const __nv_bfloat16* __restrict__ A, unsigned M,
    const unsigned char* __restrict__ W, const unsigned char* __restrict__ S,
    float* __restrict__ partials_f32) {
    sk_w4a16_splitk_only_impl<1, 10240u, 5u>(A, M, W, S, partials_f32);
}

extern "C" __global__ void __launch_bounds__(128, 4) skinny_w4a16_dspark_fc_sk5_only_t2(
    const __nv_bfloat16* __restrict__ A, unsigned M,
    const unsigned char* __restrict__ W, const unsigned char* __restrict__ S,
    float* __restrict__ partials_f32) {
    sk_w4a16_splitk_only_impl<2, 10240u, 5u>(A, M, W, S, partials_f32);
}

// ── Wave D10-1: Direct Split-K=1 Double-Buffered `o_proj` + Residual Add (ZERO FP32 partials!) ──
// Grid(128), Block(128): 1-wave fit on 48 SMs (2.67 CTAs/SM), 4 chunks/warp with 1-ahead prefetch,
// eliminates 512-CTA Split-K=4 wave stalls & 262 KB FP32 partials round-trip (~53.5 -> ~24 us)!
template <int NT>
__device__ __forceinline__ void sk_w4a16_o_direct_resid_impl(
    const __nv_bfloat16* __restrict__ A, unsigned M,
    const unsigned char* __restrict__ W, const unsigned char* __restrict__ S, float fscale,
    __nv_bfloat16* __restrict__ hidden_inout) {
    atlas_pdl_enter();
    constexpr unsigned K_DIM = 4096u;
    constexpr unsigned N = 2048u;
    constexpr unsigned CHUNKS = K_DIM / 256u;  // 16 chunks -> 4 per warp!

    __shared__ float s_red[4][4 * NT][32];
    __shared__ float s_out[8 * NT][17];
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5, lane = tid & 31u;
    const unsigned g = lane >> 2, c = lane & 3u;

    const unsigned tile = blockIdx.x;  // 0..127
    const unsigned r0 = tile * 16u + g;
    const unsigned r1 = r0 + 8u;
    const unsigned char* w0p = W + (unsigned long long)r0 * (K_DIM >> 1);
    const unsigned char* w1p = W + (unsigned long long)r1 * (K_DIM >> 1);
    const unsigned char* s0p = S + (unsigned long long)r0 * (K_DIM >> 4);
    const unsigned char* s1p = S + (unsigned long long)r1 * (K_DIM >> 4);

    float acc[NT][4];
#pragma unroll
    for (int tt = 0; tt < NT; ++tt) acc[tt][0] = acc[tt][1] = acc[tt][2] = acc[tt][3] = 0.0f;

    auto load_chunk = [&](unsigned ch, uint4& w0_0, uint4& w0_1, unsigned& sc0_raw,
                          uint4& w1_0, uint4& w1_1, unsigned& sc1_raw) {
        const unsigned kb = ch * 256u + 64u * c;
        const unsigned off = kb >> 1;
        const unsigned soff = kb >> 4;
        w0_0 = sk_ldw(w0p + off);
        w0_1 = sk_ldw(w0p + off + 16u);
        sc0_raw = sk_ldw32(s0p + soff);
        w1_0 = sk_ldw(w1p + off);
        w1_1 = sk_ldw(w1p + off + 16u);
        sc1_raw = sk_ldw32(s1p + soff);
    };

    uint4 cur_w0_0, cur_w0_1, cur_w1_0, cur_w1_1;
    unsigned cur_sc0, cur_sc1;
    load_chunk(warp, cur_w0_0, cur_w0_1, cur_sc0, cur_w1_0, cur_w1_1, cur_sc1);

#pragma unroll
    for (unsigned ch = warp; ch < CHUNKS; ch += 4u) {
        uint4 nxt_w0_0{}, nxt_w0_1{}, nxt_w1_0{}, nxt_w1_1{};
        unsigned nxt_sc0 = 0u, nxt_sc1 = 0u;
        if (ch + 4u < CHUNKS) {
            load_chunk(ch + 4u, nxt_w0_0, nxt_w0_1, nxt_sc0, nxt_w1_0, nxt_w1_1, nxt_sc1);
        }
        const unsigned kb = ch * 256u + 64u * c;
        unsigned sc0[4], sc1[4];
        bm_scales(cur_sc0, sc0);
        bm_scales(cur_sc1, sc1);
        const unsigned w0[8] = {cur_w0_0.x, cur_w0_0.y, cur_w0_0.z, cur_w0_0.w,
                                cur_w0_1.x, cur_w0_1.y, cur_w0_1.z, cur_w0_1.w};
        const unsigned w1[8] = {cur_w1_0.x, cur_w1_0.y, cur_w1_0.z, cur_w1_0.w,
                                cur_w1_1.x, cur_w1_1.y, cur_w1_1.z, cur_w1_1.w};

        const __nv_bfloat16* a_ptr[NT];
        bool a_ok[NT];
#pragma unroll
        for (int tt = 0; tt < NT; ++tt) {
            const unsigned row = 8u * tt + g;
            a_ok[tt] = row < M;
            a_ptr[tt] = A + (unsigned long long)(a_ok[tt] ? row : 0u) * K_DIM + kb;
        }
        uint4 x_cur[NT];
#pragma unroll
        for (int tt = 0; tt < NT; ++tt) {
            x_cur[tt] = a_ok[tt] ? sk_lda(a_ptr[tt]) : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            uint4 x_nxt[NT];
            if (q + 1 < 8) {
#pragma unroll
                for (int tt = 0; tt < NT; ++tt) {
                    x_nxt[tt] = a_ok[tt] ? sk_lda(a_ptr[tt] + 8 * (q + 1)) : make_uint4(0u, 0u, 0u, 0u);
                }
            }
            const unsigned s0v[4] = {sc0[q >> 1], sc0[q >> 1], sc0[q >> 1], sc0[q >> 1]};
            const unsigned s1v[4] = {sc1[q >> 1], sc1[q >> 1], sc1[q >> 1], sc1[q >> 1]};
            unsigned d0[4], d1[4];
            bm_dequant4(w0[q], s0v, d0);
            bm_dequant4(w1[q], s1v, d1);
#pragma unroll
            for (int tt = 0; tt < NT; ++tt) {
                bm_mma(acc[tt], d0[0], d1[0], d0[1], d1[1], x_cur[tt].x, x_cur[tt].y);
                bm_mma(acc[tt], d0[2], d1[2], d0[3], d1[3], x_cur[tt].z, x_cur[tt].w);
            }
            if (q + 1 < 8) {
#pragma unroll
                for (int tt = 0; tt < NT; ++tt) x_cur[tt] = x_nxt[tt];
            }
        }
        cur_w0_0 = nxt_w0_0; cur_w0_1 = nxt_w0_1; cur_sc0 = nxt_sc0;
        cur_w1_0 = nxt_w1_0; cur_w1_1 = nxt_w1_1; cur_sc1 = nxt_sc1;
    }

#pragma unroll
    for (int tt = 0; tt < NT; ++tt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) s_red[warp][4 * tt + i][lane] = acc[tt][i];
    }
    __syncthreads();
    if (warp == 0u) {
#pragma unroll
        for (int tt = 0; tt < NT; ++tt) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const unsigned nl = (i < 2) ? g : (g + 8u);
                const unsigned m = 8u * tt + 2u * c + (i & 1u);
                if (m < M) {
                    s_out[m][nl] = (s_red[0][4 * tt + i][lane] + s_red[1][4 * tt + i][lane]) +
                                   (s_red[2][4 * tt + i][lane] + s_red[3][4 * tt + i][lane]);
                }
            }
        }
    }
    __syncthreads();
    const unsigned nl = tid & 15u;
    const unsigned n_col = tile * 16u + nl;
#pragma unroll
    for (int tt = 0; tt < NT; ++tt) {
        const unsigned m = static_cast<unsigned>(tt) * 8u + (tid >> 4);
        if (m < M) {
            const __nv_bfloat16 sb = __float2bfloat16_rn(s_out[m][nl] * fscale);
            __nv_bfloat16* hp = hidden_inout + static_cast<size_t>(m) * N + n_col;
            *hp = __float2bfloat16_rn(__bfloat162float(*hp) + __bfloat162float(sb));
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 4) skinny_w4a16_o_direct_resid_t1(
    const __nv_bfloat16* __restrict__ A, unsigned M,
    const unsigned char* __restrict__ W, const unsigned char* __restrict__ S, float fscale,
    __nv_bfloat16* __restrict__ hidden_inout) {
    sk_w4a16_o_direct_resid_impl<1>(A, M, W, S, fscale, hidden_inout);
}

extern "C" __global__ void __launch_bounds__(128, 4) skinny_w4a16_o_direct_resid_t2(
    const __nv_bfloat16* __restrict__ A, unsigned M,
    const unsigned char* __restrict__ W, const unsigned char* __restrict__ S, float fscale,
    __nv_bfloat16* __restrict__ hidden_inout) {
    sk_w4a16_o_direct_resid_impl<2>(A, M, W, S, fscale, hidden_inout);
}

// L2-hot parallel `M`-CTA offset RMSNorm (reads only 4 KB/row of L2-hot hidden_inout -> ~3 us!)
extern "C" __global__ void __launch_bounds__(256) sk_rms_norm_2048_offset_kernel(
    const __nv_bfloat16* __restrict__ hidden_in, const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ normed_out, unsigned M, float eps) {
    atlas_pdl_enter();
    const unsigned m = blockIdx.x;
    if (m >= M) return;
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const size_t row_off8 = static_cast<size_t>(m) * 256u + tid;

    const uint4 hv = reinterpret_cast<const uint4*>(hidden_in)[row_off8];
    const uint4 wv = __ldg(&reinterpret_cast<const uint4*>(norm_w)[tid]);
    const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hv);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
    float xv[8], wf[8];
    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 hf = __bfloat1622float2(hb[i]);
        const float2 w2 = __bfloat1622float2(wb[i]);
        xv[2 * i] = hf.x;
        xv[2 * i + 1] = hf.y;
        wf[2 * i] = 1.0f + w2.x;
        wf[2 * i + 1] = 1.0f + w2.y;
        sq = fmaf(hf.x, hf.x, fmaf(hf.y, hf.y, sq));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_wsq[8];
    if (lane == 0u) s_wsq[warp] = sq;
    __syncthreads();
    if (tid < 8u) {
        float t = s_wsq[tid];
        t += __shfl_xor_sync(0xFFu, t, 4);
        t += __shfl_xor_sync(0xFFu, t, 2);
        t += __shfl_xor_sync(0xFFu, t, 1);
        if (tid == 0u) s_wsq[0] = rsqrtf(t * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    const float inv_rms = s_wsq[0];
    uint4 ov;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        ob[i] = __floats2bfloat162_rn(xv[2 * i] * inv_rms * wf[2 * i],
                                      xv[2 * i + 1] * inv_rms * wf[2 * i + 1]);
    }
    reinterpret_cast<uint4*>(normed_out)[row_off8] = ov;
}
