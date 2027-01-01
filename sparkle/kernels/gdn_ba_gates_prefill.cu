// SPDX-License-Identifier: Apache-2.0
//
// GDN in_proj_ba + gates for prefill on BF16 tensor cores: the math of
// `dense_gemm_ba_gates_prefill` (common/ssm_preprocess.cu) — FP32 dot
// products of the BF16 activations and BF16 weights, then
//   beta = sigmoid(b),  gate = exp(-exp(A_log) * softplus(a + dt_bias))
// into the interleaved FP32 [gate(nv) | beta(nv)] rows. That kernel runs one
// CTA per token and four outputs, so every token re-reads its weight rows
// from L2 (1.3 GB at 1k rows for a 1 GFLOP projection: 0.65 ms per layer on
// GB10). Here a CTA computes TOK tokens x OUT outputs with m16n8k16 BF16
// MMA from staged tiles, BA_ST stages deep. Products are exact in FP32 and
// only the summation order differs: equal to rounding. Each output's MMA
// sequence is the same for both tile shapes, so the results are too:
//   gdn_ba_gates_prefill        32 tokens x 48 outputs
//   gdn_ba_gates_prefill_small  16 tokens x 32 outputs (a few hundred rows:
//                               more CTAs for a latency-bound loop)
//
// Grid: (N / OUT, ceil(M / TOK)), block 128. N % OUT == 0, K % 64 == 0.

#include "glitter_pdl.cuh"
#include "bf16mma_dequant.cuh"

#define BA_KS 64
#define BA_LD 72   // bf16 per staged row: 144 B, conflict-free fragment loads
#define BA_ST 4

template <int BA_TOK, int BA_OUT>
struct __align__(16) BaStage {
    __nv_bfloat16 a[BA_TOK][BA_LD];
    __nv_bfloat16 w[BA_OUT][BA_LD];
};

template <int BA_TOK, int BA_OUT, int ST = BA_ST, bool OUTPUT_GLOG = false>
__device__ __forceinline__ void ba_body(const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ B,
                                        const float* __restrict__ A_log, const float* __restrict__ dt_bias,
                                        float* __restrict__ gate_out, unsigned int M, unsigned int N,
                                        unsigned int K, unsigned int K_stride, unsigned int gate_stride,
                                        unsigned int nv, unsigned int vheads_per_group)
{
    // Warp (wt, wn): tokens 16 wt.., outputs NT * 8 wn.. (NT n8 tiles).
    constexpr int WT = BA_TOK / 16, WN = 4 / WT, NT = BA_OUT / (8 * WN);
    glitter_pdl_enter();   // no-op unless launched with PDL
    static_assert(WT * WN == 4 && NT * 8 * WN == BA_OUT, "four warps tile the CTA");
    __shared__ BaStage<BA_TOK, BA_OUT> st[ST];
    const unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const unsigned int g = lane >> 2, t = lane & 3;
    const unsigned int t0 = blockIdx.y * BA_TOK, n0 = blockIdx.x * BA_OUT;
    const unsigned int wt = warp % WT, wn = warp / WT;
    const int ksteps = K / BA_KS;

    auto issue = [&](int buf, int s) {
        const unsigned int kb = s * BA_KS;
        for (unsigned int c = tid; c < (BA_TOK + BA_OUT) * 8; c += 128) {
            const unsigned int r = c >> 3, cc = (c & 7) * 8;
            if (r < BA_TOK) {
                const bool ok = t0 + r < M;
                bm_cp16(&st[buf].a[r][cc], A + (unsigned long long)(ok ? t0 + r : 0) * K_stride + kb + cc, ok);
            } else {
                const unsigned int o = r - BA_TOK;
                bm_cp16(&st[buf].w[o][cc], B + (unsigned long long)(n0 + o) * K + kb + cc, true);
            }
        }
    };

    float acc[NT][4] = {};
    #pragma unroll
    for (int s = 0; s < ST - 1; s++) {
        if (s < ksteps) issue(s, s);
        bm_commit();
    }
    for (int s = 0; s < ksteps; s++) {
        bm_wait<ST - 2>();
        __syncthreads();
        if (s + ST - 1 < ksteps) issue((s + ST - 1) % ST, s + ST - 1);
        bm_commit();
        const BaStage<BA_TOK, BA_OUT>& sb = st[s % ST];
        #pragma unroll
        for (int kk = 0; kk < BA_KS; kk += 16) {
            const __nv_bfloat16* ar = &sb.a[16 * wt + g][kk + 2 * t];
            const unsigned int a0 = *(const unsigned int*)ar;
            const unsigned int a1 = *(const unsigned int*)(ar + 8 * BA_LD);
            const unsigned int a2 = *(const unsigned int*)(ar + 8);
            const unsigned int a3 = *(const unsigned int*)(ar + 8 * BA_LD + 8);
            #pragma unroll
            for (int j = 0; j < NT; j++) {
                const __nv_bfloat16* br = &sb.w[NT * 8 * wn + 8 * j + g][kk + 2 * t];
                bm_mma(acc[j], a0, a1, a2, a3, *(const unsigned int*)br, *(const unsigned int*)(br + 8));
            }
        }
    }

    const unsigned int group_dim_ba = 2 * vheads_per_group;
    #pragma unroll
    for (int j = 0; j < NT; j++) {
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            // acc[j][i]: token 16 wt + g + 8 (i >> 1), output NT 8 wn + 8 j + 2 t + (i & 1).
            const unsigned int tok = t0 + 16 * wt + g + 8 * (i >> 1);
            const unsigned int n = n0 + NT * 8 * wn + 8 * j + 2 * t + (i & 1);
            if (tok >= M) continue;
            const float result = acc[j][i];
            const unsigned int within_group = n % group_dim_ba, group = n / group_dim_ba;
            float* gate_tok = gate_out + (unsigned long long)tok * gate_stride;
            if (within_group < vheads_per_group) {
                const unsigned int vh = group * vheads_per_group + within_group;
                gate_tok[nv + vh] = 1.0f / (1.0f + __expf(-result));
            } else {
                const unsigned int vh = group * vheads_per_group + (within_group - vheads_per_group);
                const float A_val = __expf(fminf(A_log[vh], 20.0f));
                const float dt = __logf(1.0f + __expf(fminf(result + dt_bias[vh], 20.0f)));
                const float g_log = fmaxf(-A_val * dt, -69.0775528f);
                gate_tok[vh] = OUTPUT_GLOG ? g_log : __expf(g_log);
            }
        }
    }
}

#define BA_ARGS const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ B, \
    const float* __restrict__ A_log, const float* __restrict__ dt_bias, float* __restrict__ gate_out, \
    unsigned int M, unsigned int N, unsigned int K, unsigned int K_stride, unsigned int gate_stride, \
    unsigned int nv, unsigned int vheads_per_group
// A [M, K_stride], B [N, K], A_log / dt_bias [nv], gate_out [M, gate_stride].
extern "C" __global__ void __launch_bounds__(128) gdn_ba_gates_prefill(BA_ARGS) {
    ba_body<32, 48>(A, B, A_log, dt_bias, gate_out, M, N, K, K_stride, gate_stride, nv, vheads_per_group);
}
extern "C" __global__ void __launch_bounds__(128) gdn_ba_gates_prefill_small(BA_ARGS) {
    ba_body<16, 32, 4>(A, B, A_log, dt_bias, gate_out, M, N, K, K_stride, gate_stride, nv, vheads_per_group);
}
// 32 tokens x 64 outputs in ONE CTA (exact match for N_ba = 2*32 = 64 -> 2x fewer A & W reads!).
// SMEM: 3 stages * (32 + 64) * 72 * 2 = 41,472 B (< 48 KB static limit).
extern "C" __global__ void __launch_bounds__(128) gdn_ba_gates_prefill_32x64(BA_ARGS) {
    ba_body<32, 64, 3>(A, B, A_log, dt_bias, gate_out, M, N, K, K_stride, gate_stride, nv, vheads_per_group);
}
// 64 tokens x 64 outputs in ONE CTA (4x fewer W reads, 2x fewer A reads for large prefill!).
// SMEM: 2 stages * (64 + 64) * 72 * 2 = 36,864 B (< 48 KB static limit).
extern "C" __global__ void __launch_bounds__(128) gdn_ba_gates_prefill_64x64(BA_ARGS) {
    ba_body<64, 64, 2, false>(A, B, A_log, dt_bias, gate_out, M, N, K, K_stride, gate_stride, nv, vheads_per_group);
}
extern "C" __global__ void __launch_bounds__(128) gdn_ba_gates_prefill_small_glog(BA_ARGS) {
    ba_body<16, 32, 4, true>(A, B, A_log, dt_bias, gate_out, M, N, K, K_stride, gate_stride, nv, vheads_per_group);
}
extern "C" __global__ void __launch_bounds__(128) gdn_ba_gates_prefill_32x64_glog(BA_ARGS) {
    ba_body<32, 64, 3, true>(A, B, A_log, dt_bias, gate_out, M, N, K, K_stride, gate_stride, nv, vheads_per_group);
}
extern "C" __global__ void __launch_bounds__(128) gdn_ba_gates_prefill_64x64_glog(BA_ARGS) {
    ba_body<64, 64, 2, true>(A, B, A_log, dt_bias, gate_out, M, N, K, K_stride, gate_stride, nv, vheads_per_group);
}

// ── Wave P6-2B NVFP4-input BA gates prefill (reads 18 MB A_fp4+A_sf_swz instead of 64 MB BF16!) ──
// Dequantizes NVFP4 activations in registers via exact `bm_scales` + `bm_dequant4` against exact
// BF16 `B` (`ba_w`), eliminating both 64 MB/layer reads here AND 64 MB/layer writes in prev MoE!
// SMEM: 3 stages * (64*32 + 64*4 + 64*72*2) = 3 * 11,520 = 34,560 B (< 48 KB static limit).
struct __align__(16) BaStageNvfp4 {
    unsigned char aq[64][32];
    unsigned int asf[64];
    __nv_bfloat16 w[64][BA_LD];
};

__device__ __forceinline__ size_t ba_sf_swz_off(unsigned int r, unsigned int kb, unsigned int k_pad) {
    return (static_cast<size_t>(r >> 7) * (k_pad >> 2) + (kb >> 2)) * 512u + (r & 31u) * 16u +
           ((r >> 5) & 3u) * 4u + (kb & 3u);
}

__device__ __forceinline__ void ba_cp4(void* dst, const void* src, bool pred) {
    const unsigned int d = static_cast<unsigned int>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
                 :: "r"(d), "l"(src), "r"(pred ? 4 : 0));
}

template <int ST = 3, bool OUTPUT_GLOG = true>
__device__ __forceinline__ void ba_body_nvfp4(
    const unsigned char* __restrict__ A_fp4,
    const unsigned char* __restrict__ A_sf_swz,
    const __nv_bfloat16* __restrict__ B,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ gate_out,
    unsigned int M, unsigned int N, unsigned int K, unsigned int gate_stride,
    unsigned int nv, unsigned int vheads_per_group, float a_g_scale) {
    constexpr int NT = 8;
    glitter_pdl_enter();
    __shared__ BaStageNvfp4 st[ST];
    const unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned int g = lane >> 2, t = lane & 3u;
    const unsigned int t0 = blockIdx.y * 64u, n0 = blockIdx.x * 64u;
    const unsigned int wt = warp;
    const unsigned int kh = K >> 1;
    const unsigned int k_pad = ((K >> 4) + 3u) & ~3u;
    const int ksteps = static_cast<int>(K / BA_KS);

    auto issue = [&](int buf, int s) {
        const unsigned int kb = static_cast<unsigned int>(s) * BA_KS;
        {
            const unsigned int r = tid >> 1, j = tid & 1u;
            const bool ok = (t0 + r < M);
            bm_cp16(&st[buf].aq[r][j * 16u],
                    A_fp4 + static_cast<size_t>(ok ? (t0 + r) : 0u) * kh + (kb >> 1) + j * 16u, ok);
        }
        if (tid < 64u) {
            const bool ok = (t0 + tid < M);
            const unsigned int r_abs = ok ? (t0 + tid) : 0u;
            ba_cp4(&st[buf].asf[tid], A_sf_swz + ba_sf_swz_off(r_abs, static_cast<unsigned int>(s) * 4u, k_pad), ok);
        }
        #pragma unroll
        for (unsigned int p = 0u; p < 4u; ++p) {
            const unsigned int c = p * 128u + tid;
            const unsigned int o = c >> 3, cc = (c & 7u) * 8u;
            bm_cp16(&st[buf].w[o][cc], B + static_cast<size_t>(n0 + o) * K + kb + cc, true);
        }
    };

    float acc[NT][4] = {};
    #pragma unroll
    for (int s = 0; s < ST - 1; ++s) {
        if (s < ksteps) issue(s, s);
        bm_commit();
    }
    for (int s = 0; s < ksteps; ++s) {
        bm_wait<ST - 2>();
        __syncthreads();
        if (s + ST - 1 < ksteps) issue((s + ST - 1) % ST, s + ST - 1);
        bm_commit();
        const BaStageNvfp4& sb = st[s % ST];
        const unsigned int r_lo = 16u * wt + g;
        const unsigned int r_hi = r_lo + 8u;
        unsigned int slo[4], shi[4];
        bm_scales(sb.asf[r_lo], slo);
        bm_scales(sb.asf[r_hi], shi);
        #pragma unroll
        for (unsigned int kk = 0u; kk < 4u; ++kk) {
            const unsigned int b0 = sb.aq[r_lo][kk * 8u + t];
            const unsigned int b1 = sb.aq[r_hi][kk * 8u + t];
            const unsigned int b2 = sb.aq[r_lo][kk * 8u + 4u + t];
            const unsigned int b3 = sb.aq[r_hi][kk * 8u + 4u + t];
            const unsigned int w4 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            const unsigned int sc[4] = {slo[kk], shi[kk], slo[kk], shi[kk]};
            unsigned int a[4];
            bm_dequant4(w4, sc, a);
            #pragma unroll
            for (int j = 0; j < NT; ++j) {
                const __nv_bfloat16* br = &sb.w[8 * j + g][kk * 16u + 2u * t];
                bm_mma(acc[j], a[0], a[1], a[2], a[3],
                       *reinterpret_cast<const unsigned int*>(br),
                       *reinterpret_cast<const unsigned int*>(br + 8));
            }
        }
    }

    const float acc_scale = 256.0f * a_g_scale;
    const unsigned int group_dim_ba = 2u * vheads_per_group;
    #pragma unroll
    for (int j = 0; j < NT; ++j) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned int tok = t0 + 16u * wt + g + 8u * (i >> 1);
            const unsigned int n = n0 + 8u * j + 2u * t + (i & 1u);
            if (tok >= M) continue;
            const float result = acc[j][i] * acc_scale;
            const unsigned int within_group = n % group_dim_ba, group = n / group_dim_ba;
            float* gate_tok = gate_out + static_cast<size_t>(tok) * gate_stride;
            if (within_group < vheads_per_group) {
                const unsigned int vh = group * vheads_per_group + within_group;
                gate_tok[nv + vh] = 1.0f / (1.0f + __expf(-result));
            } else {
                const unsigned int vh = group * vheads_per_group + (within_group - vheads_per_group);
                const float A_val = __expf(fminf(A_log[vh], 20.0f));
                const float dt = __logf(1.0f + __expf(fminf(result + dt_bias[vh], 20.0f)));
                const float g_log = fmaxf(-A_val * dt, -69.0775528f);
                gate_tok[vh] = OUTPUT_GLOG ? g_log : __expf(g_log);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) gdn_ba_gates_prefill_nvfp4_64x64_glog(
    const unsigned char* __restrict__ A_fp4,
    const unsigned char* __restrict__ A_sf_swz,
    const __nv_bfloat16* __restrict__ B,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ gate_out,
    unsigned int M, unsigned int N, unsigned int K, unsigned int gate_stride,
    unsigned int nv, unsigned int vheads_per_group, float a_g_scale) {
    ba_body_nvfp4<3, true>(A_fp4, A_sf_swz, B, A_log, dt_bias, gate_out, M, N, K, gate_stride, nv,
                           vheads_per_group, a_g_scale);
}


struct __align__(16) BaStageMx8 {
    unsigned char aq[64][64];
    __nv_bfloat16 w[64][64];
    unsigned int asf[64];
};

__device__ __forceinline__ unsigned int ba_e4m3x2_to_bf16x2(unsigned int u16, float sc) {
    unsigned int f16x2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f16x2) : "h"(static_cast<unsigned short>(u16)));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&f16x2));
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x * sc, f2.y * sc);
    return *reinterpret_cast<const unsigned int*>(&b2);
}

template <int ST = 2, bool OUTPUT_GLOG = true>
__device__ __forceinline__ void ba_body_mxfp8(
    const unsigned char* __restrict__ A_mx8,
    const unsigned char* __restrict__ A_sf_swz,
    const __nv_bfloat16* __restrict__ B,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ gate_out,
    unsigned int M, unsigned int N, unsigned int K, unsigned int gate_stride,
    unsigned int nv, unsigned int vheads_per_group) {
    constexpr int NT = 8;
    glitter_pdl_enter();
    __shared__ BaStageMx8 st[ST];
    const unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned int g = lane >> 2, t = lane & 3u;
    const unsigned int t0 = blockIdx.y * 64u, n0 = blockIdx.x * 64u;
    const unsigned int wt = warp;
    const unsigned int k_pad = ((K >> 5) + 3u) & ~3u;
    const int ksteps = static_cast<int>(K / 64u);

    auto issue = [&](int buf, int s) {
        const unsigned int kb = static_cast<unsigned int>(s) * 64u;
        #pragma unroll
        for (unsigned int p = 0u; p < 2u; ++p) {
            const unsigned int c = p * 128u + tid;
            const unsigned int r = c >> 2, j = c & 3u;
            const bool ok = (t0 + r < M);
            bm_cp16(&st[buf].aq[r][j * 16u],
                    A_mx8 + static_cast<size_t>(ok ? (t0 + r) : 0u) * K + kb + j * 16u, ok);
        }
        if ((s & 1) == 0 && tid < 64u) {
            const bool ok = (t0 + tid < M);
            const unsigned int r_abs = ok ? (t0 + tid) : 0u;
            ba_cp4(&st[buf].asf[tid], A_sf_swz + ba_sf_swz_off(r_abs, static_cast<unsigned int>(s >> 1) * 4u, k_pad), ok);
        }
        #pragma unroll
        for (unsigned int p = 0u; p < 4u; ++p) {
            const unsigned int c = p * 128u + tid;
            const unsigned int o = c >> 3, cc = (c & 7u) * 8u;
            bm_cp16(&st[buf].w[o][cc], B + static_cast<size_t>(n0 + o) * K + kb + cc, true);
        }
    };

    float acc[NT][4] = {};
    #pragma unroll
    for (int s = 0; s < ST - 1; ++s) {
        if (s < ksteps) issue(s, s);
        bm_commit();
    }
    unsigned int asf_lo = 0u, asf_hi = 0u;
    for (int s = 0; s < ksteps; ++s) {
        bm_wait<ST - 2>();
        __syncthreads();
        if (s + ST - 1 < ksteps) issue((s + ST - 1) % ST, s + ST - 1);
        bm_commit();
        const BaStageMx8& sb = st[s % ST];
        const unsigned int r_lo = 16u * wt + g;
        const unsigned int r_hi = r_lo + 8u;
        if ((s & 1) == 0) {
            asf_lo = sb.asf[r_lo];
            asf_hi = sb.asf[r_hi];
        }
        const unsigned int s_shift = static_cast<unsigned int>(s & 1) * 16u;
        const float slo0 = __uint_as_float(((asf_lo >> s_shift) & 0xFFu) << 23);
        const float slo1 = __uint_as_float(((asf_lo >> (s_shift + 8u)) & 0xFFu) << 23);
        const float shi0 = __uint_as_float(((asf_hi >> s_shift) & 0xFFu) << 23);
        const float shi1 = __uint_as_float(((asf_hi >> (s_shift + 8u)) & 0xFFu) << 23);
        #pragma unroll
        for (unsigned int kk = 0u; kk < 4u; ++kk) {
            const float scl = (kk < 2u) ? slo0 : slo1;
            const float sch = (kk < 2u) ? shi0 : shi1;
            const unsigned int u0 = *reinterpret_cast<const unsigned short*>(&sb.aq[r_lo][kk * 16u + 2u * t]);
            const unsigned int u1 = *reinterpret_cast<const unsigned short*>(&sb.aq[r_hi][kk * 16u + 2u * t]);
            const unsigned int u2 = *reinterpret_cast<const unsigned short*>(&sb.aq[r_lo][kk * 16u + 8u + 2u * t]);
            const unsigned int u3 = *reinterpret_cast<const unsigned short*>(&sb.aq[r_hi][kk * 16u + 8u + 2u * t]);
            const unsigned int a0 = ba_e4m3x2_to_bf16x2(u0, scl);
            const unsigned int a1 = ba_e4m3x2_to_bf16x2(u1, sch);
            const unsigned int a2 = ba_e4m3x2_to_bf16x2(u2, scl);
            const unsigned int a3 = ba_e4m3x2_to_bf16x2(u3, sch);
            #pragma unroll
            for (int j = 0; j < NT; ++j) {
                const __nv_bfloat16* br = &sb.w[8 * j + g][kk * 16u + 2u * t];
                bm_mma(acc[j], a0, a1, a2, a3,
                       *reinterpret_cast<const unsigned int*>(br),
                       *reinterpret_cast<const unsigned int*>(br + 8));
            }
        }
    }

    const unsigned int group_dim_ba = 2u * vheads_per_group;
    #pragma unroll
    for (int j = 0; j < NT; ++j) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned int tok = t0 + 16u * wt + g + 8u * (i >> 1);
            const unsigned int n = n0 + 8u * j + 2u * t + (i & 1u);
            if (tok >= M) continue;
            const float result = acc[j][i];
            const unsigned int within_group = n % group_dim_ba, group = n / group_dim_ba;
            float* gate_tok = gate_out + static_cast<size_t>(tok) * gate_stride;
            if (within_group < vheads_per_group) {
                const unsigned int vh = group * vheads_per_group + within_group;
                gate_tok[nv + vh] = 1.0f / (1.0f + __expf(-result));
            } else {
                const unsigned int vh = group * vheads_per_group + (within_group - vheads_per_group);
                const float A_val = __expf(fminf(A_log[vh], 20.0f));
                const float dt = __logf(1.0f + __expf(fminf(result + dt_bias[vh], 20.0f)));
                const float g_log = fmaxf(-A_val * dt, -69.0775528f);
                gate_tok[vh] = OUTPUT_GLOG ? g_log : __expf(g_log);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) gdn_ba_gates_prefill_mxfp8_64x64_glog(
    const unsigned char* __restrict__ A_mx8,
    const unsigned char* __restrict__ A_sf_swz,
    const __nv_bfloat16* __restrict__ B,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ gate_out,
    unsigned int M, unsigned int N, unsigned int K, unsigned int gate_stride,
    unsigned int nv, unsigned int vheads_per_group) {
    ba_body_mxfp8<2, true>(A_mx8, A_sf_swz, B, A_log, dt_bias, gate_out, M, N, K, gate_stride, nv,
                           vheads_per_group);
}
