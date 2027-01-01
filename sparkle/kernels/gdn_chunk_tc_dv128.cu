// SPDX-License-Identifier: Apache-2.0
// Mega-Fused SM121 DV=128 GDN Prefill Kernel (Wave P5 v3: 32 CTAs = 1 wave on GB10, 512 thr, STACK:0!)
//   - Zero-padding XOR-swizzled SMEM (99,328 B <= 101,376 B SM121 dynamic SMEM, 0 bank conflicts!)
//   - Bank-conflict-free 32-bit `bf16x2` 8-row depthwise conv1d+SiLU with preloaded `conv_w`
//   - 6-cycle 2-warp Hillis-Steele prefix sum on direct `g_log` (zero expf in ba_gates, zero logf here!)
//   - `ex2.approx` with `LOG2E` folded once on load, `elast = sm.egc[ce - 1]` (zero extra expf)
//   - Unified Q+K+V staging, fused K*S + Q*S in one loop, full HI_LO on recurrent `uc` & `S_upd`
//     (plus optional `SUPD_HILO=false` variant for quality-gated ablation)
//   - Direct BF16/FP32 H-state load/store + overlapped Z prefetch + fused Gated RMSNorm + NVFP4!
//
// Grid: (1, num_v_heads=32, 1), Block: (512, 1, 1), Dynamic SMEM: sizeof(gdn_dv128::Smem).

#pragma once
#include <cstddef>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>

namespace gdn_dv128 {
constexpr int KD = 128;
constexpr int VD = 128;
constexpr int CH = 64;
constexpr int CP_F32 = 68;
constexpr float GATE_FLOOR = 1e-30f;
constexpr float L2_EPS = 1e-6f;
constexpr float kLog2E = 1.4426950408889634f;

typedef __nv_bfloat16 bf16;

// Exact 99,328 B <= 101,376 B (99 KB SM121 dynamic SMEM limit)!
// Wave P6-3: `p4.O` moved to offset 16,384 so `p4.Qs_live` at 32,768 has ZERO overlap with
// `Zs`/`O`/`Rl` -> overlaps next chunk's Qs DRAM prefetch inside `S_upd`!
struct __align__(16) Smem {
  bf16 Ks[CH][KD];                 // 16,384 B (XOR-swizzled: col ^ ((r & 7) << 3))
  union {
    bf16 Vs[CH][VD];               // 16,384 B (XOR-swizzled)
    bf16 Rh[VD][CH];               // 16,384 B (R^T hi, then uc^T hi, XOR-swizzled!)
  } vr;                            // 16,384 B
  union {
    struct {
      bf16 Sbuf[VD][KD];           // 32,768 B (offset 0..32,767: S^T hi, XOR-swizzled)
      bf16 Qs[CH][KD];             // 16,384 B (offset 32,768..49,151: ZERO overlap with p4.O!)
      bf16 Rl[VD][CH];             // 16,384 B (offset 49,152..65,535: R^T lo, then uc^T lo!)
    } st;                          // 65,536 B
    struct {
      float Tf[CH][CP_F32];        // 17,408 B (Phase 3 ONLY, dead before Phase 4!)
      bf16 pad_tf[31744 / 2];      // 31,744 B -> places Rl at EXACT byte offset 49,152!
      bf16 Rl[VD][CH];             // 16,384 B
    } p3;                          // 65,536 B
    struct {
      union {
        struct {
          bf16 Th[CH][CH];         //  8,192 B (offset 0..8,191: T*beta hi, then P hi)
          bf16 Tl[CH][CH];         //  8,192 B (offset 8,192..16,383: T*beta lo)
        } t;                       // 16,384 B
        bf16 Zs[CH][VD];           // 16,384 B (offset 0..16,383: overlapped Z prefetch!)
      } tri;                       // 16,384 B
      bf16 O[CH][VD];              // 16,384 B (offset 16,384..32,767: DOES NOT TOUCH Qs!)
      bf16 Qs_live[CH][KD];        // 16,384 B (offset 32,768..49,151: EXACT SAME OFFSET as st.Qs!)
      bf16 Rl[VD][CH];             // 16,384 B (offset 49,152..65,535: EXACT SAME OFFSET as st.Rl!)
    } p4;                          // 65,536 B
  } u;                             // 65,536 B
  float gc[CH];                    //    256 B
  float egc[CH];                   //    256 B
  float dec[CH];                   //    256 B
  float bet[CH];                   //    256 B
};
static_assert(sizeof(Smem) <= 101376u, "gdn_dv128::Smem must fit 99 KB SM121 dynamic SMEM");
static_assert(offsetof(Smem, u.st.Qs) == offsetof(Smem, u.p4.Qs_live),
              "Qs_live must stay at the exact same offset as st.Qs!");
static_assert(offsetof(Smem, u.st.Rl) == offsetof(Smem, u.p4.Rl),
              "Rl must stay at the exact same offset across Phase 2 and Phase 4!");
static_assert(offsetof(Smem, u.st.Rl) == offsetof(Smem, u.p3.Rl),
              "Rl must stay at the exact same offset across Phase 2 and Phase 3!");

__device__ __forceinline__ int swz(int r, int col) { return col ^ ((r & 7) << 3); }

__device__ __forceinline__ float ex2_fast(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float silu_fast(float x) {
  float e, r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(__fmul_rn(-x, kLog2E)));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(__fadd_rn(1.0f, e)));
  return x * r;
}

__device__ __forceinline__ float rcp_fast(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ unsigned int f32_to_e4m3_fast(float v, float& decoded_out) {
  unsigned short h8;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(h8) : "f"(0.0f), "f"(v));
  unsigned int f16x2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f16x2) : "h"(h8));
  decoded_out = __half2float(__ushort_as_half(static_cast<unsigned short>(f16x2 & 0xFFFFu)));
  return static_cast<unsigned int>(h8 & 0xFFu);
}

__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack2(bf16 lo, bf16 hi) {
  return static_cast<uint32_t>(__bfloat16_as_ushort(lo)) |
         (static_cast<uint32_t>(__bfloat16_as_ushort(hi)) << 16);
}

__device__ __forceinline__ void split(float x, bf16& h, bf16& l) {
  h = __float2bfloat16_rn(x);
  l = __float2bfloat16_rn(x - __bfloat162float(h));
}

__device__ __forceinline__ void cp16(void* dst, const void* src, bool valid) {
  const unsigned int d = static_cast<unsigned int>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(d), "l"(src), "r"(valid ? 16 : 0));
}

template <int W>
__device__ __forceinline__ void lda_swz(uint32_t (&a)[4], const bf16* A, int m0, int k0, int lane) {
  const int r = m0 + (lane & 7) + 8 * ((lane >> 3) & 1);
  const int c = k0 + 8 * (lane >> 4);
  const unsigned int addr = static_cast<unsigned int>(__cvta_generic_to_shared(A + r * W + swz(r, c)));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
               : "r"(addr));
}

template <int W>
__device__ __forceinline__ void ldb_swz(uint32_t& b0, uint32_t& b1, const bf16* B, int n0, int k0,
                                        int lane) {
  const int r = n0 + (lane & 7);
  const int c = k0 + 8 * ((lane >> 3) & 1);
  const unsigned int addr = static_cast<unsigned int>(__cvta_generic_to_shared(B + r * W + swz(r, c)));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
               : "=r"(b0), "=r"(b1)
               : "r"(addr));
}

template <int W>
__device__ __forceinline__ void ldb_swz_x4(uint32_t& b0, uint32_t& b1, uint32_t& b2, uint32_t& b3,
                                           const bf16* B, int n0, int k0, int lane) {
  const int r = n0 + (lane & 7) + 8 * (lane >> 4);
  const int c = k0 + 8 * ((lane >> 3) & 1);
  const unsigned int addr = static_cast<unsigned int>(__cvta_generic_to_shared(B + r * W + swz(r, c)));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
               : "r"(addr));
}

__device__ __forceinline__ void ldk_trans_x4(uint32_t (&a)[4], const bf16* Ks, int k0, int ks_t0,
                                             int lane) {
  const int t = ks_t0 + (lane & 7) + 8 * (lane >> 4);
  const int k = k0 + 8 * ((lane >> 3) & 1);
  const unsigned int addr =
      static_cast<unsigned int>(__cvta_generic_to_shared(Ks + t * KD + swz(t, k)));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
               : "r"(addr));
}

__device__ __forceinline__ int erow(int e, int grp) { return grp + (e >> 1) * 8; }
__device__ __forceinline__ int ecol(int e, int q) { return 2 * q + (e & 1); }

__device__ __forceinline__ size_t sf_swz_off(unsigned int r, unsigned int kb, unsigned int k_pad) {
  return (static_cast<size_t>(r >> 7) * (k_pad >> 2) + (kb >> 2)) * 512u + (r & 31u) * 16u +
         ((r >> 5) & 3u) * 4u + (kb & 3u);
}

__device__ __forceinline__ void stage_64x128_swz(bf16* dst, const bf16* src, size_t stride,
                                                 unsigned int cs, int ce, int tid) {
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int idx = p * 512 + tid;
    const int r = idx >> 4;
    const int c8 = (idx & 15) * 8;
    const bool ok = (r < ce);
    cp16(dst + r * 128 + swz(r, c8), src + static_cast<size_t>(cs + (ok ? r : 0)) * stride + c8, ok);
  }
}

__device__ __forceinline__ void stage_64x128_linear(bf16* dst, const bf16* src, size_t stride,
                                                    unsigned int cs, int ce, int tid) {
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int idx = p * 512 + tid;
    const int r = idx >> 4;
    const int c8 = (idx & 15) * 8;
    const bool ok = (r < ce);
    cp16(dst + r * 128 + c8, src + static_cast<size_t>(cs + (ok ? r : 0)) * stride + c8, ok);
  }
}

// Low-register in-place L2-norm of [64, 128] swizzled tile (4 regs/thread, 256 threads/matrix!).
__device__ __forceinline__ void l2_norm_64x128_swz_lowreg(bf16* mat, int local_tid) {
  const int row_i = local_tid >> 2;
  const int qq = local_tid & 3;
  const int row_swz_xor = (row_i & 7) << 2;
  uint32_t* row = reinterpret_cast<uint32_t*>(mat + row_i * 128);
  float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint32_t a = row[(k * 8 + qq) ^ row_swz_xor];
    const uint32_t b = row[(k * 8 + qq + 4) ^ row_swz_xor];
    const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a));
    const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b));
    s0 += fa.x * fa.x + fa.y * fa.y + fb.x * fb.x + fb.y * fb.y;
  }
#pragma unroll
  for (int k = 4; k < 8; ++k) {
    const uint32_t a = row[(k * 8 + qq) ^ row_swz_xor];
    const uint32_t b = row[(k * 8 + qq + 4) ^ row_swz_xor];
    const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a));
    const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b));
    s1 += fa.x * fa.x + fa.y * fa.y + fb.x * fb.x + fb.y * fb.y;
  }
  float tot = s0 + s1;
  tot += __shfl_xor_sync(0xffffffffu, tot, 2);
  tot += __shfl_xor_sync(0xffffffffu, tot, 1);
  const float inv = rsqrtf(tot + L2_EPS);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int p0 = (k * 8 + qq) ^ row_swz_xor;
    const int p1 = (k * 8 + qq + 4) ^ row_swz_xor;
    const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&row[p0]));
    const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&row[p1]));
    const __nv_bfloat162 oa = __floats2bfloat162_rn(fa.x * inv, fa.y * inv);
    const __nv_bfloat162 ob = __floats2bfloat162_rn(fb.x * inv, fb.y * inv);
    row[p0] = *reinterpret_cast<const uint32_t*>(&oa);
    row[p1] = *reinterpret_cast<const uint32_t*>(&ob);
  }
}

// Bank-conflict-free 32-bit `bf16x2` 8-row depthwise conv1d+SiLU:
// 512 threads = 8 segs (8 rows each) x 64 col-pairs (2 cols each = 128 cols)!
__device__ __forceinline__ void conv1d_load_taps_x2(
    bf16* mat, const bf16* raw_g, size_t stride, const float* st_in,
    unsigned int cs, int c2, int seg8, float2& w1, float2& w2, float2& w3) {
  auto rd2 = [&](int idx) -> float2 {
    if (idx >= 0) {
      const uint32_t u = *reinterpret_cast<const uint32_t*>(raw_g + static_cast<size_t>(idx) * stride + c2);
      return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
    }
    return make_float2(st_in[(c2 + 0) * 4 + 4 + idx], st_in[(c2 + 1) * 4 + 4 + idx]);
  };
  if (seg8 == 0) {
    w1 = rd2(static_cast<int>(cs) - 3);
    w2 = rd2(static_cast<int>(cs) - 2);
    w3 = rd2(static_cast<int>(cs) - 1);
  } else {
    const int t0 = seg8 * 8;
    auto sm2 = [&](int t) -> float2 {
      const uint32_t u = *reinterpret_cast<const uint32_t*>(&mat[t * 128 + swz(t, c2)]);
      return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
    };
    w1 = sm2(t0 - 3);
    w2 = sm2(t0 - 2);
    w3 = sm2(t0 - 1);
  }
}

__device__ __forceinline__ void conv1d_run_8_x2_kvq(
    bf16* matK, bf16* matV, bf16* matQ,
    uint2 kw0, uint2 kw1, uint2 vw0, uint2 vw1, uint2 qw0, uint2 qw1,
    int c2, int t0, int ce,
    float2 k1, float2 k2, float2 k3, float2 v1, float2 v2, float2 v3, float2 q1, float2 q2, float2 q3) {
  const float2 ka01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kw0.x));
  const float2 ka23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kw0.y));
  const float2 kb01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kw1.x));
  const float2 kb23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kw1.y));
  const float2 va01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vw0.x));
  const float2 va23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vw0.y));
  const float2 vb01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vw1.x));
  const float2 vb23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vw1.y));
  const float2 qa01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qw0.x));
  const float2 qa23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qw0.y));
  const float2 qb01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qw1.x));
  const float2 qb23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qw1.y));
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int t = t0 + i;
    const int off = t * 128 + swz(t, c2);
    uint32_t* pk = reinterpret_cast<uint32_t*>(matK + off);
    uint32_t* pv = reinterpret_cast<uint32_t*>(matV + off);
    uint32_t* pq = reinterpret_cast<uint32_t*>(matQ + off);
    if (t < ce) {
      const uint32_t ck = *pk;
      const uint32_t cv = *pv;
      const uint32_t cq = *pq;
      const float2 k0 = k1; k1 = k2; k2 = k3;
      k3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ck));
      const float2 v0 = v1; v1 = v2; v2 = v3;
      v3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cv));
      const float2 q0 = q1; q1 = q2; q2 = q3;
      q3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cq));

      const float ak0 = fmaf(k3.x, ka23.y, fmaf(k2.x, ka23.x, fmaf(k1.x, ka01.y, k0.x * ka01.x)));
      const float ak1 = fmaf(k3.y, kb23.y, fmaf(k2.y, kb23.x, fmaf(k1.y, kb01.y, k0.y * kb01.x)));
      const float av0 = fmaf(v3.x, va23.y, fmaf(v2.x, va23.x, fmaf(v1.x, va01.y, v0.x * va01.x)));
      const float av1 = fmaf(v3.y, vb23.y, fmaf(v2.y, vb23.x, fmaf(v1.y, vb01.y, v0.y * vb01.x)));
      const float aq0 = fmaf(q3.x, qa23.y, fmaf(q2.x, qa23.x, fmaf(q1.x, qa01.y, q0.x * qa01.x)));
      const float aq1 = fmaf(q3.y, qb23.y, fmaf(q2.y, qb23.x, fmaf(q1.y, qb01.y, q0.y * qb01.x)));

      float ek0, ek1, ev0, ev1, eq0, eq1;
      asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(ek0) : "f"(__fmul_rn(-ak0, kLog2E)));
      asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(ek1) : "f"(__fmul_rn(-ak1, kLog2E)));
      asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(ev0) : "f"(__fmul_rn(-av0, kLog2E)));
      asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(ev1) : "f"(__fmul_rn(-av1, kLog2E)));
      asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(eq0) : "f"(__fmul_rn(-aq0, kLog2E)));
      asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(eq1) : "f"(__fmul_rn(-aq1, kLog2E)));
      float rk0, rk1, rv0, rv1, rq0, rq1;
      asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rk0) : "f"(__fadd_rn(1.0f, ek0)));
      asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rk1) : "f"(__fadd_rn(1.0f, ek1)));
      asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rv0) : "f"(__fadd_rn(1.0f, ev0)));
      asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rv1) : "f"(__fadd_rn(1.0f, ev1)));
      asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rq0) : "f"(__fadd_rn(1.0f, eq0)));
      asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rq1) : "f"(__fadd_rn(1.0f, eq1)));

      const __nv_bfloat162 ok = __floats2bfloat162_rn(ak0 * rk0, ak1 * rk1);
      const __nv_bfloat162 ov = __floats2bfloat162_rn(av0 * rv0, av1 * rv1);
      const __nv_bfloat162 oq = __floats2bfloat162_rn(aq0 * rq0, aq1 * rq1);
      *pk = *reinterpret_cast<const uint32_t*>(&ok);
      *pv = *reinterpret_cast<const uint32_t*>(&ov);
      *pq = *reinterpret_cast<const uint32_t*>(&oq);
    } else {
      *pk = 0u;
      *pv = 0u;
      *pq = 0u;
    }
  }
}

__device__ __forceinline__ void conv1d_run_8_full_kvq(
    bf16* matK, bf16* matV, bf16* matQ,
    uint2 kw0, uint2 kw1, uint2 vw0, uint2 vw1, uint2 qw0, uint2 qw1,
    int c2, int t0,
    float2 k1, float2 k2, float2 k3, float2 v1, float2 v2, float2 v3, float2 q1, float2 q2, float2 q3) {
  const float2 ka01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kw0.x));
  const float2 ka23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kw0.y));
  const float2 kb01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kw1.x));
  const float2 kb23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kw1.y));
  const float2 va01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vw0.x));
  const float2 va23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vw0.y));
  const float2 vb01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vw1.x));
  const float2 vb23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vw1.y));
  const float2 qa01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qw0.x));
  const float2 qa23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qw0.y));
  const float2 qb01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qw1.x));
  const float2 qb23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qw1.y));
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int t = t0 + i;
    const int off = t * 128 + swz(t, c2);
    uint32_t* pk = reinterpret_cast<uint32_t*>(matK + off);
    uint32_t* pv = reinterpret_cast<uint32_t*>(matV + off);
    uint32_t* pq = reinterpret_cast<uint32_t*>(matQ + off);
    const uint32_t ck = *pk, cv = *pv, cq = *pq;
    const float2 k0 = k1; k1 = k2; k2 = k3;
    k3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ck));
    const float2 v0 = v1; v1 = v2; v2 = v3;
    v3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cv));
    const float2 q0 = q1; q1 = q2; q2 = q3;
    q3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cq));
    const float ak0 = fmaf(k3.x, ka23.y, fmaf(k2.x, ka23.x, fmaf(k1.x, ka01.y, k0.x * ka01.x)));
    const float ak1 = fmaf(k3.y, kb23.y, fmaf(k2.y, kb23.x, fmaf(k1.y, kb01.y, k0.y * kb01.x)));
    const float av0 = fmaf(v3.x, va23.y, fmaf(v2.x, va23.x, fmaf(v1.x, va01.y, v0.x * va01.x)));
    const float av1 = fmaf(v3.y, vb23.y, fmaf(v2.y, vb23.x, fmaf(v1.y, vb01.y, v0.y * vb01.x)));
    const float aq0 = fmaf(q3.x, qa23.y, fmaf(q2.x, qa23.x, fmaf(q1.x, qa01.y, q0.x * qa01.x)));
    const float aq1 = fmaf(q3.y, qb23.y, fmaf(q2.y, qb23.x, fmaf(q1.y, qb01.y, q0.y * qb01.x)));
    float ek0, ek1, ev0, ev1, eq0, eq1, rk0, rk1, rv0, rv1, rq0, rq1;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(ek0) : "f"(__fmul_rn(-ak0, kLog2E)));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(ek1) : "f"(__fmul_rn(-ak1, kLog2E)));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(ev0) : "f"(__fmul_rn(-av0, kLog2E)));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(ev1) : "f"(__fmul_rn(-av1, kLog2E)));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(eq0) : "f"(__fmul_rn(-aq0, kLog2E)));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(eq1) : "f"(__fmul_rn(-aq1, kLog2E)));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rk0) : "f"(__fadd_rn(1.0f, ek0)));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rk1) : "f"(__fadd_rn(1.0f, ek1)));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rv0) : "f"(__fadd_rn(1.0f, ev0)));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rv1) : "f"(__fadd_rn(1.0f, ev1)));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rq0) : "f"(__fadd_rn(1.0f, eq0)));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rq1) : "f"(__fadd_rn(1.0f, eq1)));
    const __nv_bfloat162 ok = __floats2bfloat162_rn(ak0 * rk0, ak1 * rk1);
    const __nv_bfloat162 ov = __floats2bfloat162_rn(av0 * rv0, av1 * rv1);
    const __nv_bfloat162 oq = __floats2bfloat162_rn(aq0 * rq0, aq1 * rq1);
    *pk = *reinterpret_cast<const uint32_t*>(&ok);
    *pv = *reinterpret_cast<const uint32_t*>(&ov);
    *pq = *reinterpret_cast<const uint32_t*>(&oq);
  }
}

__device__ __forceinline__ void mma_tri_bf16(float (&acc)[4], const float* T, int ra, int ka,
                                             int kb, int cb, int grp, int q) {
  uint32_t ah[4];
#pragma unroll
  for (int f = 0; f < 4; ++f) {
    const float2 x = *reinterpret_cast<const float2*>(
        T + (ra + grp + (f & 1) * 8) * CP_F32 + ka + 2 * q + (f >> 1) * 8);
    const __nv_bfloat162 p = __floats2bfloat162_rn(x.x, x.y);
    ah[f] = *reinterpret_cast<const uint32_t*>(&p);
  }
  uint32_t bh[2];
#pragma unroll
  for (int f = 0; f < 2; ++f) {
    const int k = kb + 2 * q + f * 8;
    const __nv_bfloat162 p =
        __floats2bfloat162_rn(T[k * CP_F32 + cb + grp], T[(k + 1) * CP_F32 + cb + grp]);
    bh[f] = *reinterpret_cast<const uint32_t*>(&p);
  }
  mma(acc, ah, bh[0], bh[1]);
}

__device__ __forceinline__ void tri_inverse_64_w16(float* T, int tid) {
  const int warp = tid >> 5, lane = tid & 31, grp = lane >> 2, q = lane & 3;
  // Step 1: 8 warps invert all eight 8x8 diagonal blocks in parallel, then 8 warps (2/block)
  //         merge the four 16x16 lower-left 8x8 quadrants (1 element/lane -> 2x faster!).
  if (warp < 8) {
    const int base = 8 * warp;
    const int b16 = 16 * (warp >> 1);
    const int sub = warp & 1;
    if (lane < 8) {
      const int j8 = lane;
      const float* Bblk = T + base * CP_F32 + base;
      float x[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float s = 0.0f;
#pragma unroll
        for (int l = 0; l < i; ++l) s += Bblk[i * CP_F32 + l] * x[l];
        x[i] = (i == j8) ? 1.0f : (i > j8 ? -s : 0.0f);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        T[(base + i) * CP_F32 + base + j8] = x[i];
        if (sub == 0) T[(b16 + i) * CP_F32 + b16 + 8 + j8] = 0.0f;
      }
    }
    asm volatile("bar.sync 1, 256;" ::: "memory");

    const int r = sub * 4 + (lane >> 3), c8 = lane & 7;
    float m0 = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      m0 = fmaf(T[(b16 + 8 + r) * CP_F32 + b16 + k], T[(b16 + k) * CP_F32 + b16 + c8], m0);
    }
    asm volatile("bar.sync 1, 256;" ::: "memory");
    T[(b16 + 8 + r) * CP_F32 + b16 + c8] = m0;
    asm volatile("bar.sync 1, 256;" ::: "memory");
    float x0 = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      x0 = fmaf(T[(b16 + 8 + r) * CP_F32 + b16 + 8 + k], T[(b16 + 8 + k) * CP_F32 + b16 + c8], x0);
    }
    asm volatile("bar.sync 1, 256;" ::: "memory");
    T[(b16 + 8 + r) * CP_F32 + b16 + c8] = -x0;
  }
  __syncthreads();

  if (warp < 4) {
    const int c0 = 32 * (warp >> 1), r0 = c0 + 16, cb = c0 + 8 * (warp & 1);
    float acc[4] = {};
    mma_tri_bf16(acc, T, r0, c0, c0, cb, grp, q);
    asm volatile("bar.sync 2, 128;" ::: "memory");
#pragma unroll
    for (int e = 0; e < 4; ++e) T[(r0 + erow(e, grp)) * CP_F32 + cb + ecol(e, q)] = acc[e];
    asm volatile("bar.sync 2, 128;" ::: "memory");
    acc[0] = acc[1] = acc[2] = acc[3] = 0.0f;
    mma_tri_bf16(acc, T, r0, r0, r0, cb, grp, q);
    asm volatile("bar.sync 2, 128;" ::: "memory");
#pragma unroll
    for (int e = 0; e < 4; ++e) T[(r0 + erow(e, grp)) * CP_F32 + cb + ecol(e, q)] = -acc[e];
  } else if (warp < 8) {
    const int w4 = warp - 4;
    const int ra = 32 + 16 * (w4 >> 1), cb = 8 * (w4 & 1);
    float acc[4] = {};
    mma_tri_bf16(acc, T, ra, 0, 0, cb, grp, q);
    asm volatile("bar.sync 3, 128;" ::: "memory");
#pragma unroll
    for (int e = 0; e < 4; ++e) T[(ra + erow(e, grp)) * CP_F32 + cb + ecol(e, q)] = acc[e];
  }
  __syncthreads();

  if (warp < 8) {
    const int ra = 32 + 16 * (warp >> 2);
    const int cb = 8 * (warp & 3);
    float acc[4] = {};
    if (cb < 16) {
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[e] = T[(ra + erow(e, grp)) * CP_F32 + cb + ecol(e, q)];
    }
    mma_tri_bf16(acc, T, ra, 16, 16, cb, grp, q);
    asm volatile("bar.sync 4, 256;" ::: "memory");
#pragma unroll
    for (int e = 0; e < 4; ++e) T[(ra + erow(e, grp)) * CP_F32 + cb + ecol(e, q)] = acc[e];
    asm volatile("bar.sync 4, 256;" ::: "memory");
    acc[0] = acc[1] = acc[2] = acc[3] = 0.0f;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      mma_tri_bf16(acc, T, ra, 32 + ks * 16, 32 + ks * 16, cb, grp, q);
    }
    asm volatile("bar.sync 4, 256;" ::: "memory");
#pragma unroll
    for (int e = 0; e < 4; ++e) T[(ra + erow(e, grp)) * CP_F32 + cb + ecol(e, q)] = -acc[e];
  }
  __syncthreads();
}

__device__ __forceinline__ void stage_state_hi_x2(const float (&S)[8][4], bf16* Sh,
                                                  int wk, int wv, int grp, int q) {
  // Pair adjacent k (grp even/odd -> lane ^ 4) so every thread writes 32-bit bf16x2 (16 STS, 0 bank conflict)!
  const int k_even = 16 * wk + (grp & ~1);
  const int is_odd = grp & 1;
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const int v0 = 64 * wv + nt * 8 + 2 * q;
    const int v1 = v0 + 1;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int k_base = k_even + h * 8;
      const float my_v0 = S[nt][2 * h + 0];
      const float my_v1 = S[nt][2 * h + 1];
      const float peer_v0 = __shfl_xor_sync(0xFFFFFFFFu, my_v0, 4);
      const float peer_v1 = __shfl_xor_sync(0xFFFFFFFFu, my_v1, 4);
      const float lo = is_odd ? peer_v1 : my_v0;
      const float hi = is_odd ? my_v1 : peer_v0;
      const int v = is_odd ? v1 : v0;
      const __nv_bfloat162 p = __floats2bfloat162_rn(lo, hi);
      *reinterpret_cast<uint32_t*>(&Sh[v * KD + swz(v, k_base)]) =
          *reinterpret_cast<const uint32_t*>(&p);
    }
  }
}

// SUPD_MODE: 0 = full 3-MMA HILO (exact), 1 = 2-MMA UC_ONLY (Rh+Rl, BF16 K*dec), 2 = 1-MMA BF16
template <bool H_BF16, bool INPUT_IS_GLOG, int SUPD_MODE, bool HEAD_MAJOR = false, bool OUT_MX8 = false>
__device__ __forceinline__ void gdn_dv128_megafused_impl(
    void* __restrict__ h_state_void,
    const float* __restrict__ conv_state,
    const bf16* __restrict__ qkvz_in,
    const bf16* __restrict__ conv_w,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    const bf16* __restrict__ norm_w,
    bf16* __restrict__ out_bf16_opt,
    uint8_t* __restrict__ out_fp4_opt,
    uint8_t* __restrict__ out_sf_swz_opt,
    unsigned int seq_len, unsigned int m_pad, unsigned int num_k_heads, unsigned int num_v_heads,
    unsigned int qkvz_stride, unsigned int gb_stride, float norm_eps, float inv_g_a,
    void* __restrict__ ckpt_h_opt = nullptr, unsigned int ckpt_len = 0u) {
  const int vh = blockIdx.y;
  if (vh >= static_cast<int>(num_v_heads) || seq_len == 0u) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int grp = lane >> 2;
  const int q = lane & 3;
  const int wk = warp & 7;
  const int wv = warp >> 3;
  const int mg = warp & 3;
  const int nv4 = warp >> 2;
  const bool fuse_fp4 = (out_fp4_opt != nullptr && out_sf_swz_opt != nullptr);

  const unsigned int key_dim = num_k_heads * KD;
  const unsigned int conv_dim = 2u * key_dim + num_v_heads * VD;
  const int kh = vh / static_cast<int>(num_v_heads / num_k_heads);
  const unsigned int q_col0 = static_cast<unsigned int>(kh * KD);
  const unsigned int k_col0 = key_dim + q_col0;
  const unsigned int v_col0 = 2u * key_dim + static_cast<unsigned int>(vh * VD);
  const unsigned int z_col0 = conv_dim + static_cast<unsigned int>(vh * VD);

  const size_t h_stride = static_cast<size_t>(seq_len) * 128u;
  const bf16* qg_raw =
      HEAD_MAJOR ? (qkvz_in + static_cast<size_t>(kh) * h_stride) : (qkvz_in + q_col0);
  const bf16* kg_raw =
      HEAD_MAJOR ? (qkvz_in + static_cast<size_t>(num_k_heads + kh) * h_stride) : (qkvz_in + k_col0);
  const bf16* vg_raw =
      HEAD_MAJOR ? (qkvz_in + static_cast<size_t>(2u * num_k_heads + vh) * h_stride) : (qkvz_in + v_col0);
  const bf16* zg_raw =
      HEAD_MAJOR ? (qkvz_in + static_cast<size_t>(2u * num_k_heads + num_v_heads + vh) * h_stride)
                 : (qkvz_in + z_col0);
  const float* gg = gate + vh;
  const float* bg = beta + vh;
  bf16* og_bf16 = out_bf16_opt ? (out_bf16_opt + vh * VD) : nullptr;
  const size_t ostride = static_cast<size_t>(num_v_heads) * VD;
  const float inv_sqrt_d = rsqrtf(static_cast<float>(KD));

  // 64 col-pairs x 8 segs (8 rows each) = 512 threads!
  const int c2 = (tid & 63) * 2;
  const int seg8 = tid >> 6;

  extern __shared__ __align__(16) unsigned char raw_smem_dv128[];
  auto& sm = *reinterpret_cast<Smem*>(raw_smem_dv128);

  float S[8][4];
  if constexpr (H_BF16) {
    const bf16* H = static_cast<const bf16*>(h_state_void) + static_cast<size_t>(vh) * KD * VD;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        S[nt][e] = __bfloat162float(H[(16 * wk + erow(e, grp)) * VD + 64 * wv + nt * 8 + ecol(e, q)]);
      }
    }
  } else {
    const float* H = static_cast<const float*>(h_state_void) + static_cast<size_t>(vh) * KD * VD;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        S[nt][e] = H[(16 * wk + erow(e, grp)) * VD + 64 * wv + nt * 8 + ecol(e, q)];
      }
    }
  }
  stage_state_hi_x2(S, &sm.u.st.Sbuf[0][0], wk, wv, grp, q);

  // Prefetch chunk 0 raw K, V, Q simultaneously in ONE batch!
  {
    const int ce0 = (seq_len < static_cast<unsigned int>(CH)) ? static_cast<int>(seq_len) : CH;
    stage_64x128_swz(&sm.Ks[0][0], kg_raw, qkvz_stride, 0u, ce0, tid);
    stage_64x128_swz(&sm.vr.Vs[0][0], vg_raw, qkvz_stride, 0u, ce0, tid);
    stage_64x128_swz(&sm.u.st.Qs[0][0], qg_raw, qkvz_stride, 0u, ce0, tid);
    asm volatile("cp.async.commit_group;\n" ::);
  }

  for (unsigned int cs = 0u; cs < seq_len; cs += static_cast<unsigned int>(CH)) {
    const int ce =
        ((seq_len - cs) < static_cast<unsigned int>(CH)) ? static_cast<int>(seq_len - cs) : CH;
    const unsigned int cn = cs + static_cast<unsigned int>(CH);
    const int cen = (cn < seq_len)
                        ? (((seq_len - cn) < static_cast<unsigned int>(CH))
                               ? static_cast<int>(seq_len - cn)
                               : CH)
                        : 0;
    const int live = (ce + 15) >> 4;

    if (tid < CH) {
      float g = 0.0f, bt = 0.0f;
      if (tid < ce) {
        const float gv = gg[static_cast<size_t>(cs + tid) * gb_stride];
        g = INPUT_IS_GLOG ? (gv * kLog2E) : (logf(fmaxf(gv, GATE_FLOOR)) * kLog2E);
        bt = bg[static_cast<size_t>(cs + tid) * gb_stride];
      }
      sm.gc[tid] = g;
      sm.bet[tid] = bt;
    }
    asm volatile("cp.async.wait_all;\n" ::);
    __syncthreads();

    // ── Step 1: Fused 32-bit bf16x2 8-row conv1d+SiLU on K, V, Q + 6-cycle 2-warp prefix sum! ──
    {
      float2 k1, k2, k3, v1, v2, v3, q1, q2, q3;
      conv1d_load_taps_x2(&sm.Ks[0][0], kg_raw, qkvz_stride, conv_state + static_cast<size_t>(k_col0) * 4u,
                          cs, c2, seg8, k1, k2, k3);
      conv1d_load_taps_x2(&sm.vr.Vs[0][0], vg_raw, qkvz_stride, conv_state + static_cast<size_t>(v_col0) * 4u,
                          cs, c2, seg8, v1, v2, v3);
      conv1d_load_taps_x2(&sm.u.st.Qs[0][0], qg_raw, qkvz_stride, conv_state + static_cast<size_t>(q_col0) * 4u,
                          cs, c2, seg8, q1, q2, q3);

      // 2-warp Hillis-Steele prefix sum of sm.gc (base-2) overlapped before __syncthreads()!
      if (tid < 64) {
        float v = (tid < ce) ? sm.gc[tid] : 0.0f;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
          const float n = __shfl_up_sync(0xFFFFFFFFu, v, off);
          if (lane >= off) v += n;
        }
        sm.gc[tid] = (tid < ce) ? v : 0.0f;
      }
      __syncthreads();
      if (tid >= 32 && tid < 64) {
        const float tot0 = sm.gc[31];
        sm.gc[tid] = (tid < ce) ? (sm.gc[tid] + tot0) : 0.0f;
      }

      {
        const uint2 kw0 = __ldg(reinterpret_cast<const uint2*>(conv_w + static_cast<size_t>(k_col0 + c2 + 0) * 4u));
        const uint2 kw1 = __ldg(reinterpret_cast<const uint2*>(conv_w + static_cast<size_t>(k_col0 + c2 + 1) * 4u));
        const uint2 vw0 = __ldg(reinterpret_cast<const uint2*>(conv_w + static_cast<size_t>(v_col0 + c2 + 0) * 4u));
        const uint2 vw1 = __ldg(reinterpret_cast<const uint2*>(conv_w + static_cast<size_t>(v_col0 + c2 + 1) * 4u));
        const uint2 qw0 = __ldg(reinterpret_cast<const uint2*>(conv_w + static_cast<size_t>(q_col0 + c2 + 0) * 4u));
        const uint2 qw1 = __ldg(reinterpret_cast<const uint2*>(conv_w + static_cast<size_t>(q_col0 + c2 + 1) * 4u));
        if (ce == CH) {
          conv1d_run_8_full_kvq(&sm.Ks[0][0], &sm.vr.Vs[0][0], &sm.u.st.Qs[0][0], kw0, kw1, vw0,
                                vw1, qw0, qw1, c2, seg8 * 8, k1, k2, k3, v1, v2, v3, q1, q2, q3);
        } else {
          conv1d_run_8_x2_kvq(&sm.Ks[0][0], &sm.vr.Vs[0][0], &sm.u.st.Qs[0][0], kw0, kw1, vw0, vw1,
                              qw0, qw1, c2, seg8 * 8, ce, k1, k2, k3, v1, v2, v3, q1, q2, q3);
        }
      }
    }
    __syncthreads();

    // Parallel L2-norm of K (0..255) & Q (256..511) + ex2_fast(gc) in ONE barrier!
    if (tid < CH) {
      const float gl = sm.gc[ce - 1];
      sm.egc[tid] = ex2_fast(sm.gc[tid]);
      sm.dec[tid] = (tid < ce) ? ex2_fast(gl - sm.gc[tid]) : 0.0f;
    }
    if (tid < 256) {
      l2_norm_64x128_swz_lowreg(&sm.Ks[0][0], tid);
    } else {
      l2_norm_64x128_swz_lowreg(&sm.u.st.Qs[0][0], tid - 256);
    }
    __syncthreads();

    // ── Phase 1+2: Pipelined Fused K*S + Q*S -> Rh/Rl, then Q*K^T + K*K^T ──
    const int r0 = 16 * mg, c0_v = 32 * nv4, c0_k = 16 * nv4;
    float o1[4][4] = {};
    float pk[2][4] = {};
    {
      float kS[4][4] = {};
      if (r0 < ce) {
        uint32_t ka[4], qa[4], h0, h1, h2, h3;
        lda_swz<KD>(ka, &sm.Ks[0][0], r0, 0, lane);
        lda_swz<KD>(qa, &sm.u.st.Qs[0][0], r0, 0, lane);
        ldb_swz_x4<KD>(h0, h1, h2, h3, &sm.u.st.Sbuf[0][0], c0_v, 0, lane);
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          uint32_t h4, h5, h6, h7;
          ldb_swz_x4<KD>(h4, h5, h6, h7, &sm.u.st.Sbuf[0][0], c0_v + 16, ks * 16, lane);
          mma(kS[0], ka, h0, h1);
          mma(o1[0], qa, h0, h1);
          mma(kS[1], ka, h2, h3);
          mma(o1[1], qa, h2, h3);
          uint32_t nka[4], nqa[4];
          if (ks + 1 < 8) {
            lda_swz<KD>(nka, &sm.Ks[0][0], r0, (ks + 1) * 16, lane);
            lda_swz<KD>(nqa, &sm.u.st.Qs[0][0], r0, (ks + 1) * 16, lane);
            ldb_swz_x4<KD>(h0, h1, h2, h3, &sm.u.st.Sbuf[0][0], c0_v, (ks + 1) * 16, lane);
          }
          mma(kS[2], ka, h4, h5);
          mma(o1[2], qa, h4, h5);
          mma(kS[3], ka, h6, h7);
          mma(o1[3], qa, h6, h7);
          if (ks + 1 < 8) {
            ka[0] = nka[0]; ka[1] = nka[1]; ka[2] = nka[2]; ka[3] = nka[3];
            qa[0] = nqa[0]; qa[1] = nqa[1]; qa[2] = nqa[2]; qa[3] = nqa[3];
          }
        }
      }
      uint32_t vr_p[4][2];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int rr = r0 + grp + 8 * h;
          const int cc = c0_v + nt * 8 + 2 * q;
          vr_p[nt][h] = *reinterpret_cast<const uint32_t*>(&sm.vr.Vs[rr][swz(rr, cc)]);
        }
      }
      __syncthreads();
      const float er[2] = {sm.egc[r0 + grp], sm.egc[r0 + grp + 8]};
      const int is_odd = grp & 1;
      const int i_even_base = r0 + (grp & ~1);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int c_mine = c0_v + nt * 8 + 2 * q + is_odd;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float2 vf =
              __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr_p[nt][h]));
          const float r_0 = vf.x - er[h] * kS[nt][2 * h];
          const float r_1 = vf.y - er[h] * kS[nt][2 * h + 1];
          const float p_0 = __shfl_xor_sync(0xFFFFFFFFu, r_0, 4);
          const float p_1 = __shfl_xor_sync(0xFFFFFFFFu, r_1, 4);
          const float lo = is_odd ? p_1 : r_0;
          const float hi = is_odd ? r_1 : p_0;
          bf16 h_lo, l_lo, h_hi, l_hi;
          split(lo, h_lo, l_lo);
          split(hi, h_hi, l_hi);
          const int off = swz(c_mine, i_even_base + 8 * h);
          *reinterpret_cast<uint32_t*>(&sm.vr.Rh[c_mine][off]) = pack2(h_lo, h_hi);
          *reinterpret_cast<uint32_t*>(&sm.u.st.Rl[c_mine][off]) = pack2(l_lo, l_hi);
        }
      }
    }

    {
      float kk[2][4] = {};
      if (r0 < ce) {
        uint32_t qa[4], ka[4], b0, b1, b2, b3;
        lda_swz<KD>(qa, &sm.u.st.Qs[0][0], r0, 0, lane);
        lda_swz<KD>(ka, &sm.Ks[0][0], r0, 0, lane);
        ldb_swz_x4<KD>(b0, b1, b2, b3, &sm.Ks[0][0], c0_k, 0, lane);
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          uint32_t nqa[4], nka[4], nb0, nb1, nb2, nb3;
          if (ks + 1 < 8) {
            lda_swz<KD>(nqa, &sm.u.st.Qs[0][0], r0, (ks + 1) * 16, lane);
            lda_swz<KD>(nka, &sm.Ks[0][0], r0, (ks + 1) * 16, lane);
            ldb_swz_x4<KD>(nb0, nb1, nb2, nb3, &sm.Ks[0][0], c0_k, (ks + 1) * 16, lane);
          }
          mma(pk[0], qa, b0, b1);
          mma(kk[0], ka, b0, b1);
          mma(pk[1], qa, b2, b3);
          mma(kk[1], ka, b2, b3);
          if (ks + 1 < 8) {
            qa[0] = nqa[0]; qa[1] = nqa[1]; qa[2] = nqa[2]; qa[3] = nqa[3];
            ka[0] = nka[0]; ka[1] = nka[1]; ka[2] = nka[2]; ka[3] = nka[3];
            b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
          }
        }
      }
      __syncthreads();  // Done reading Qs -> safe to write u.p3.Tf!

      const float er[2] = {sm.egc[r0 + grp], sm.egc[r0 + grp + 8]};
      const float gr[2] = {sm.gc[r0 + grp], sm.gc[r0 + grp + 8]};
      const float br[2] = {sm.bet[r0 + grp], sm.bet[r0 + grp + 8]};
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) o1[nt][e] *= er[e >> 1];
      }
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int c_even = c0_k + nt * 8 + 2 * q;
        const float gc0 = sm.gc[c_even];
        const float gc1 = sm.gc[c_even + 1];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int i = r0 + grp + 8 * h;
          const float ex0 = ex2_fast(fminf(gr[h] - gc0, 0.0f));
          const float ex1 = ex2_fast(fminf(gr[h] - gc1, 0.0f));
          pk[nt][2 * h + 0] = (c_even <= i) ? (ex0 * pk[nt][2 * h + 0]) : 0.0f;
          pk[nt][2 * h + 1] = (c_even + 1 <= i) ? (ex1 * pk[nt][2 * h + 1]) : 0.0f;
          const float tf0 = (c_even < i && i < ce) ? (br[h] * ex0 * kk[nt][2 * h + 0]) : 0.0f;
          const float tf1 = (c_even + 1 < i && i < ce) ? (br[h] * ex1 * kk[nt][2 * h + 1]) : 0.0f;
          *reinterpret_cast<float2*>(&sm.u.p3.Tf[i][c_even]) = make_float2(tf0, tf1);
        }
      }
      __syncthreads();
    }

    // ── Phase 3: T = (I + L)^-1 -> T diag(beta) in Th + Tl (HI_LO for exact recurrent uc!) ──
    tri_inverse_64_w16(&sm.u.p3.Tf[0][0], tid);
    {
      const int ti = tid >> 3, tl0 = (tid & 7) * 8;
      float tv[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) tv[j] = sm.u.p3.Tf[ti][tl0 + j] * sm.bet[tl0 + j];
      __syncthreads();
#pragma unroll
      for (int j = 0; j < 8; j += 2) {
        bf16 h0, l0, h1, l1;
        split(tv[j], h0, l0);
        split(tv[j + 1], h1, l1);
        const int idx = swz(ti, tl0 + j);
        *reinterpret_cast<uint32_t*>(&sm.u.p4.tri.t.Th[ti][idx]) = pack2(h0, h1);
        *reinterpret_cast<uint32_t*>(&sm.u.p4.tri.t.Tl[ti][idx]) = pack2(l0, l1);
      }
    }
    __syncthreads();

    // ── Phase 4: Pipelined HI_LO uc -> O (+ overlapped Z & next Qs prefetch!) -> S update -> RMSNorm+FP4 ──
    {
      float uc[4][4] = {};
      if (r0 < ce) {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          if (ks >= live) break;
          uint32_t th[4], tl[4], h0, h1, h2, h3, l0, l1, l2, l3, h4, h5, h6, h7, l4, l5, l6, l7;
          lda_swz<CH>(th, &sm.u.p4.tri.t.Th[0][0], r0, ks * 16, lane);
          lda_swz<CH>(tl, &sm.u.p4.tri.t.Tl[0][0], r0, ks * 16, lane);
          ldb_swz_x4<CH>(h0, h1, h2, h3, &sm.vr.Rh[0][0], c0_v, ks * 16, lane);
          ldb_swz_x4<CH>(l0, l1, l2, l3, &sm.u.p4.Rl[0][0], c0_v, ks * 16, lane);
          ldb_swz_x4<CH>(h4, h5, h6, h7, &sm.vr.Rh[0][0], c0_v + 16, ks * 16, lane);
          ldb_swz_x4<CH>(l4, l5, l6, l7, &sm.u.p4.Rl[0][0], c0_v + 16, ks * 16, lane);
          mma(uc[0], th, h0, h1);
          mma(uc[1], th, h2, h3);
          mma(uc[0], th, l0, l1);
          mma(uc[1], th, l2, l3);
          mma(uc[0], tl, h0, h1);
          mma(uc[1], tl, h2, h3);
          mma(uc[2], th, h4, h5);
          mma(uc[3], th, h6, h7);
          mma(uc[2], th, l4, l5);
          mma(uc[3], th, l6, l7);
          mma(uc[2], tl, h4, h5);
          mma(uc[3], tl, h6, h7);
        }
      }
      __syncthreads();

      const int is_odd = grp & 1;
      const int i_even_base = r0 + (grp & ~1);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int c_mine = c0_v + nt * 8 + 2 * q + is_odd;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float u0 = uc[nt][2 * h + 0];
          const float u1 = uc[nt][2 * h + 1];
          const float p0 = __shfl_xor_sync(0xFFFFFFFFu, u0, 4);
          const float p1 = __shfl_xor_sync(0xFFFFFFFFu, u1, 4);
          const float lo = is_odd ? p1 : u0;
          const float hi = is_odd ? u1 : p0;
          const int off = swz(c_mine, i_even_base + 8 * h);
          if constexpr (SUPD_MODE <= 1) {
            bf16 h_lo, l_lo, h_hi, l_hi;
            split(lo, h_lo, l_lo);
            split(hi, h_hi, l_hi);
            *reinterpret_cast<uint32_t*>(&sm.vr.Rh[c_mine][off]) = pack2(h_lo, h_hi);
            *reinterpret_cast<uint32_t*>(&sm.u.p4.Rl[c_mine][off]) = pack2(l_lo, l_hi);
          } else {
            const __nv_bfloat162 p = __floats2bfloat162_rn(lo, hi);
            *reinterpret_cast<uint32_t*>(&sm.vr.Rh[c_mine][off]) =
                *reinterpret_cast<const uint32_t*>(&p);
          }
        }
      }
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int c_even = c0_k + nt * 8 + 2 * q;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int i = r0 + grp + 8 * h;
          const __nv_bfloat162 p = __floats2bfloat162_rn(pk[nt][2 * h + 0], pk[nt][2 * h + 1]);
          *reinterpret_cast<uint32_t*>(&sm.u.p4.tri.t.Th[i][swz(i, c_even)]) =
              *reinterpret_cast<const uint32_t*>(&p);
        }
      }
      __syncthreads();

      // O = o1 + P uc -> stage into sm.u.p4.O (or write BF16 directly if !fuse_fp4)
      if (r0 < ce) {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          if (ks >= live) break;
          uint32_t ph[4], h0, h1, h2, h3, h4, h5, h6, h7;
          lda_swz<CH>(ph, &sm.u.p4.tri.t.Th[0][0], r0, ks * 16, lane);
          ldb_swz_x4<CH>(h0, h1, h2, h3, &sm.vr.Rh[0][0], c0_v, ks * 16, lane);
          ldb_swz_x4<CH>(h4, h5, h6, h7, &sm.vr.Rh[0][0], c0_v + 16, ks * 16, lane);
          mma(o1[0], ph, h0, h1);
          mma(o1[1], ph, h2, h3);
          mma(o1[2], ph, h4, h5);
          mma(o1[3], ph, h6, h7);
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int i = r0 + grp + 8 * h;
            const int c = c0_v + nt * 8 + 2 * q;
            if (i < ce) {
              const __nv_bfloat162 val = __floats2bfloat162_rn(o1[nt][2 * h] * inv_sqrt_d,
                                                               o1[nt][2 * h + 1] * inv_sqrt_d);
              if (fuse_fp4) {
                *reinterpret_cast<__nv_bfloat162*>(&sm.u.p4.O[i][swz(i, c)]) = val;
              } else {
                *reinterpret_cast<__nv_bfloat162*>(og_bf16 + static_cast<size_t>(cs + i) * ostride + c) =
                    val;
              }
            }
          }
        }
      }

      // Async prefetch Z[cs..cs+ce-1] (XOR-swizzled -> 0 bank conflicts!) AND next chunk Qs
      if (fuse_fp4 || cen > 0) {
        __syncthreads();
        if (fuse_fp4) stage_64x128_swz(&sm.u.p4.tri.Zs[0][0], zg_raw, qkvz_stride, cs, ce, tid);
        if (cen > 0) stage_64x128_swz(&sm.u.p4.Qs_live[0][0], qg_raw, qkvz_stride, cn, cen, tid);
        asm volatile("cp.async.commit_group;\n" ::);
      }

      // S = e^gc_last S + (K diag(decay))^T uc (1-instruction ldmatrix.x4.trans for Ks!)
      const float elast = sm.egc[ce - 1];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) S[nt][e] *= elast;
      }
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        if (ks >= live) break;
        uint32_t ah[4], al[4], raw_k[4];
        ldk_trans_x4(raw_k, &sm.Ks[0][0], 16 * wk, ks * 16, lane);
        const float d00 = sm.dec[ks * 16 + 2 * q];
        const float d01 = sm.dec[ks * 16 + 2 * q + 1];
        const float d10 = sm.dec[ks * 16 + 8 + 2 * q];
        const float d11 = sm.dec[ks * 16 + 8 + 2 * q + 1];
#pragma unroll
        for (int f = 0; f < 4; ++f) {
          const float2 kv =
              __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_k[f]));
          const float v0 = kv.x * ((f & 2) ? d10 : d00);
          const float v1 = kv.y * ((f & 2) ? d11 : d01);
          if constexpr (SUPD_MODE == 0) {
            bf16 h0, l0, h1, l1;
            split(v0, h0, l0);
            split(v1, h1, l1);
            ah[f] = pack2(h0, h1);
            al[f] = pack2(l0, l1);
          } else {
            const __nv_bfloat162 p = __floats2bfloat162_rn(v0, v1);
            ah[f] = *reinterpret_cast<const uint32_t*>(&p);
          }
        }
        uint32_t h0, h1, h2, h3, l0 = 0u, l1 = 0u, l2 = 0u, l3 = 0u;
        ldb_swz_x4<CH>(h0, h1, h2, h3, &sm.vr.Rh[0][0], 64 * wv, ks * 16, lane);
        if constexpr (SUPD_MODE <= 1) {
          ldb_swz_x4<CH>(l0, l1, l2, l3, &sm.u.p4.Rl[0][0], 64 * wv, ks * 16, lane);
        }
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          uint32_t nh0, nh1, nh2, nh3, nl0 = 0u, nl1 = 0u, nl2 = 0u, nl3 = 0u;
          if (np + 1 < 4) {
            ldb_swz_x4<CH>(nh0, nh1, nh2, nh3, &sm.vr.Rh[0][0], 64 * wv + (np + 1) * 16, ks * 16,
                           lane);
            if constexpr (SUPD_MODE <= 1) {
              ldb_swz_x4<CH>(nl0, nl1, nl2, nl3, &sm.u.p4.Rl[0][0], 64 * wv + (np + 1) * 16,
                             ks * 16, lane);
            }
          }
          mma(S[2 * np], ah, h0, h1);
          mma(S[2 * np + 1], ah, h2, h3);
          if constexpr (SUPD_MODE <= 1) {
            mma(S[2 * np], ah, l0, l1);
            mma(S[2 * np + 1], ah, l2, l3);
            if constexpr (SUPD_MODE == 0) {
              mma(S[2 * np], al, h0, h1);
              mma(S[2 * np + 1], al, h2, h3);
            }
          }
          h0 = nh0; h1 = nh1; h2 = nh2; h3 = nh3;
          l0 = nl0; l1 = nl1; l2 = nl2; l3 = nl3;
        }
      }

      // Fused Gated RMSNorm + 4x SFU-interleaved SiLU(Z) + bank-free swizzled O/Z + st.global.cs!
      if (fuse_fp4) {
        const float inv_g6 = inv_g_a * (1.0f / 6.0f);
        const float g_a = rcp_fast(inv_g_a);
        asm volatile("cp.async.wait_all;\n" ::);
        __syncthreads();
        if (cen > 0) {
          stage_64x128_swz(&sm.Ks[0][0], kg_raw, qkvz_stride, cn, cen, tid);
          stage_64x128_swz(&sm.vr.Vs[0][0], vg_raw, qkvz_stride, cn, cen, tid);
          asm volatile("cp.async.commit_group;\n" ::);
        }
        const uint2 nw2 = __ldg(reinterpret_cast<const uint2*>(norm_w + lane * 4));
        const float2 nw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nw2.x));
        const float2 nw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nw2.y));
        const float nw[4] = {nw0.x, nw0.y, nw1.x, nw1.y};
        constexpr unsigned int kPad = 256u;
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
          const int t = warp * 4 + ti;
          if (t >= ce) break;
          const unsigned int r_abs = cs + static_cast<unsigned int>(t);
          const int col = swz(t, lane * 4);
          const uint2 xv = *reinterpret_cast<const uint2*>(&sm.u.p4.O[t][col]);
          const uint2 zv = *reinterpret_cast<const uint2*>(&sm.u.p4.tri.Zs[t][col]);
          const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
          const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
          const float2 z0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&zv.x));
          const float2 z1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&zv.y));
          float sq = x0.x * x0.x + x0.y * x0.y + x1.x * x1.x + x1.y * x1.y;
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
          const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + norm_eps);
          float e0, e1, e2, e3, rs0, rs1, rs2, rs3;
          asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e0) : "f"(__fmul_rn(-z0.x, kLog2E)));
          asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e1) : "f"(__fmul_rn(-z0.y, kLog2E)));
          asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e2) : "f"(__fmul_rn(-z1.x, kLog2E)));
          asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e3) : "f"(__fmul_rn(-z1.y, kLog2E)));
          asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rs0) : "f"(__fadd_rn(1.0f, e0)));
          asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rs1) : "f"(__fadd_rn(1.0f, e1)));
          asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rs2) : "f"(__fadd_rn(1.0f, e2)));
          asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rs3) : "f"(__fadd_rn(1.0f, e3)));
          float y0 = x0.x * inv_rms * nw[0] * (z0.x * rs0);
          float y1 = x0.y * inv_rms * nw[1] * (z0.y * rs1);
          float y2 = x1.x * inv_rms * nw[2] * (z1.x * rs2);
          float y3 = x1.y * inv_rms * nw[3] * (z1.y * rs3);
          if constexpr (OUT_MX8) {
            float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
            unsigned int eb = 127u;
            float inv_s = 0.0f;
            if (amax > 0.0f) {
              const unsigned int u = __float_as_uint(amax * (1.0f / 448.0f));
              eb = ((u + 0x007FFFFFu) >> 23) & 0xFFu;
              if (eb < 1u) eb = 1u;
              if (eb > 253u) eb = 253u;
              inv_s = __uint_as_float((254u - eb) << 23);
            }
            unsigned short h0, h1;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(h0) : "f"(__fmul_rn(y1, inv_s)), "f"(__fmul_rn(y0, inv_s)));
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(h1) : "f"(__fmul_rn(y3, inv_s)), "f"(__fmul_rn(y2, inv_s)));
            const uint32_t q4 = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
            const uint32_t q4_1 = __shfl_down_sync(0xFFFFFFFFu, q4, 1);
            const uint32_t q4_2 = __shfl_down_sync(0xFFFFFFFFu, q4, 2);
            const uint32_t q4_3 = __shfl_down_sync(0xFFFFFFFFu, q4, 3);
            if ((lane & 3u) == 0u) {
              void* dst = out_fp4_opt + static_cast<size_t>(r_abs) * 4096u + vh * 128u + lane * 4u;
              asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                           :: "l"(dst), "r"(q4), "r"(q4_1), "r"(q4_2), "r"(q4_3));
            }
            const unsigned int e1 = __shfl_down_sync(0xFFFFFFFFu, eb, 8);
            const unsigned int e2 = __shfl_down_sync(0xFFFFFFFFu, eb, 16);
            const unsigned int e3 = __shfl_down_sync(0xFFFFFFFFu, eb, 24);
            if (lane == 0u) {
              const uint32_t ew = eb | (e1 << 8) | (e2 << 16) | (e3 << 24);
              void* sdst = out_sf_swz_opt + sf_swz_off(r_abs, static_cast<unsigned int>(vh) * 4u, 128u);
              asm volatile("st.global.wb.u32 [%0], %1;" :: "l"(sdst), "r"(ew));
            }
          } else {
            float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            float f8_val;
            const unsigned int s0 = f32_to_e4m3_fast(amax * inv_g6, f8_val);
            const float dec = __fmul_rn(f8_val, g_a);
            const float inv = (dec > 0.0f) ? rcp_fast(dec) : 0.0f;
            unsigned int b0, b1;
            asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
                : "=r"(b0)
                : "f"(__fmul_rn(y0, inv)), "f"(__fmul_rn(y1, inv)));
            asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
                : "=r"(b1)
                : "f"(__fmul_rn(y2, inv)), "f"(__fmul_rn(y3, inv)));
            const uint32_t p16 = b0 | (b1 << 8);
            const uint32_t peer = __shfl_xor_sync(0xFFFFFFFFu, p16, 1);
            const uint32_t p32 = p16 | (peer << 16);
            const uint32_t p32_hi = __shfl_xor_sync(0xFFFFFFFFu, p32, 2);
            if ((lane & 3u) == 0u) {
              void* dst = reinterpret_cast<uint2*>(
                              out_fp4_opt + static_cast<size_t>(r_abs) * 2048u + vh * 64u) +
                          (lane >> 2);
              asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};"
                           :: "l"(dst), "r"(p32), "r"(p32_hi));
            }
            const unsigned int s1 = __shfl_down_sync(0xFFFFFFFFu, s0, 4);
            const unsigned int s2 = __shfl_down_sync(0xFFFFFFFFu, s0, 8);
            const unsigned int s3 = __shfl_down_sync(0xFFFFFFFFu, s0, 12);
            if ((lane & 15u) == 0u) {
              const unsigned int kb = static_cast<unsigned int>(vh) * 8u + (lane >> 2);
              const uint32_t sw = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
              void* sdst = out_sf_swz_opt + sf_swz_off(r_abs, kb, kPad);
              asm volatile("st.global.wb.u32 [%0], %1;" :: "l"(sdst), "r"(sw));
            }
          }
        }
      }
    }

    __syncthreads();
    if (cen > 0 && !fuse_fp4) {
      stage_64x128_swz(&sm.Ks[0][0], kg_raw, qkvz_stride, cn, cen, tid);
      stage_64x128_swz(&sm.vr.Vs[0][0], vg_raw, qkvz_stride, cn, cen, tid);
      asm volatile("cp.async.commit_group;\n" ::);
    }
    if (ckpt_h_opt != nullptr && cs + static_cast<unsigned int>(CH) == ckpt_len) {
      if constexpr (H_BF16) {
        bf16* Hc = static_cast<bf16*>(ckpt_h_opt) + static_cast<size_t>(vh) * KD * VD;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            Hc[(16 * wk + erow(e, grp)) * VD + 64 * wv + nt * 8 + ecol(e, q)] =
                __float2bfloat16_rn(S[nt][e]);
          }
        }
      } else {
        float* Hc = static_cast<float*>(ckpt_h_opt) + static_cast<size_t>(vh) * KD * VD;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            Hc[(16 * wk + erow(e, grp)) * VD + 64 * wv + nt * 8 + ecol(e, q)] = S[nt][e];
          }
        }
      }
    }
    stage_state_hi_x2(S, &sm.u.st.Sbuf[0][0], wk, wv, grp, q);
  }

  if (fuse_fp4 && m_pad > seq_len) {
    const unsigned int pad_rows = m_pad - seq_len;
    if constexpr (OUT_MX8) {
      for (unsigned int i = tid; i < pad_rows; i += 512u) {
        const unsigned int r_abs = seq_len + i;
        *reinterpret_cast<uint32_t*>(
            out_sf_swz_opt + sf_swz_off(r_abs, static_cast<unsigned int>(vh) * 4u, 128u)) = 0u;
      }
    } else {
      constexpr unsigned int kPad = 256u;
      for (unsigned int i = tid; i < pad_rows * 2u; i += 512u) {
        const unsigned int r_abs = seq_len + (i >> 1);
        const unsigned int kb = static_cast<unsigned int>(vh) * 8u + (i & 1u) * 4u;
        *reinterpret_cast<uint32_t*>(out_sf_swz_opt + sf_swz_off(r_abs, kb, kPad)) = 0u;
      }
    }
  }

  if constexpr (H_BF16) {
    bf16* H = static_cast<bf16*>(h_state_void) + static_cast<size_t>(vh) * KD * VD;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        H[(16 * wk + erow(e, grp)) * VD + 64 * wv + nt * 8 + ecol(e, q)] =
            __float2bfloat16_rn(S[nt][e]);
      }
    }
  } else {
    float* H = static_cast<float*>(h_state_void) + static_cast<size_t>(vh) * KD * VD;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        H[(16 * wk + erow(e, grp)) * VD + 64 * wv + nt * 8 + ecol(e, q)] = S[nt][e];
      }
    }
  }
}

// ── Wave P6-6: Head-Major INT8-g16 Input Reader (`[96, seq_len, 128]` int8 + `[96, seq_len, 8]` fp16) ──
__device__ __forceinline__ void stage_64x128_hm_i8(
    void* dst_16kb, const signed char* src_q, const __half* src_sc,
    unsigned int cs, int ce, int tid) {
  unsigned char* dst = static_cast<unsigned char*>(dst_16kb);
  const int r = tid >> 3;
  const int c16 = (tid & 7) * 16;
  const bool ok = (r < ce);
  cp16(dst + r * 128 + c16, src_q + static_cast<size_t>(cs + (ok ? r : 0)) * 128u + c16, ok);
  if (tid < 64) {
    const bool ok_s = (tid < ce);
    cp16(dst + 8192 + tid * 16, src_sc + static_cast<size_t>(cs + (ok_s ? tid : 0)) * 8u, ok_s);
  }
}

__device__ __forceinline__ void conv1d_load_taps_hm_i8(
    const void* sm_slot, const signed char* raw_q, const __half* raw_sc, const float* st_in,
    unsigned int cs, int c2, int seg8, float2& w1, float2& w2, float2& w3) {
  const int g16 = c2 >> 4;
  auto rd2 = [&](int idx) -> float2 {
    if (idx >= 0) {
      const float s = __half2float(__ldg(raw_sc + static_cast<size_t>(idx) * 8u + g16));
      const signed char* p = raw_q + static_cast<size_t>(idx) * 128u + c2;
      return make_float2(static_cast<float>(p[0]) * s, static_cast<float>(p[1]) * s);
    }
    return make_float2(st_in[(c2 + 0) * 4 + 4 + idx], st_in[(c2 + 1) * 4 + 4 + idx]);
  };
  if (seg8 == 0) {
    w1 = rd2(static_cast<int>(cs) - 3);
    w2 = rd2(static_cast<int>(cs) - 2);
    w3 = rd2(static_cast<int>(cs) - 1);
  } else {
    const int t0 = seg8 * 8;
    const signed char* sq = static_cast<const signed char*>(sm_slot);
    const __half* ss = reinterpret_cast<const __half*>(static_cast<const unsigned char*>(sm_slot) + 8192);
    auto sm2 = [&](int t) -> float2 {
      const float s = __half2float(ss[t * 8 + g16]);
      return make_float2(static_cast<float>(sq[t * 128 + c2]) * s,
                         static_cast<float>(sq[t * 128 + c2 + 1]) * s);
    };
    w1 = sm2(t0 - 3);
    w2 = sm2(t0 - 2);
    w3 = sm2(t0 - 1);
  }
}

template <bool FULL_CHUNK>
__device__ __forceinline__ void conv1d_run_8_hm_i8_kvq(
    bf16* matK, bf16* matV, bf16* matQ,
    uint2 kw0, uint2 kw1, uint2 vw0, uint2 vw1, uint2 qw0, uint2 qw1,
    int c2, int t0, int ce,
    float2 k1, float2 k2, float2 k3, float2 v1, float2 v2, float2 v3, float2 q1, float2 q2, float2 q3) {
  const int g16 = c2 >> 4;
  const signed char* skq = reinterpret_cast<const signed char*>(matK);
  const __half* sks = reinterpret_cast<const __half*>(reinterpret_cast<const unsigned char*>(matK) + 8192);
  const signed char* svq = reinterpret_cast<const signed char*>(matV);
  const __half* svs = reinterpret_cast<const __half*>(reinterpret_cast<const unsigned char*>(matV) + 8192);
  const signed char* sqq = reinterpret_cast<const signed char*>(matQ);
  const __half* sqs = reinterpret_cast<const __half*>(reinterpret_cast<const unsigned char*>(matQ) + 8192);

  const float2 ka01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kw0.x));
  const float2 ka23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kw0.y));
  const float2 kb01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kw1.x));
  const float2 kb23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kw1.y));
  const float2 va01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vw0.x));
  const float2 va23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vw0.y));
  const float2 vb01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vw1.x));
  const float2 vb23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vw1.y));
  const float2 qa01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qw0.x));
  const float2 qa23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qw0.y));
  const float2 qb01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qw1.x));
  const float2 qb23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qw1.y));

  uint32_t out_k[8], out_v[8], out_q[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int t = t0 + i;
    if (FULL_CHUNK || t < ce) {
      const float ks = __half2float(sks[t * 8 + g16]);
      const float vs = __half2float(svs[t * 8 + g16]);
      const float qs = __half2float(sqs[t * 8 + g16]);
      const float2 k0 = k1; k1 = k2; k2 = k3;
      k3 = make_float2(static_cast<float>(skq[t * 128 + c2]) * ks,
                       static_cast<float>(skq[t * 128 + c2 + 1]) * ks);
      const float2 v0 = v1; v1 = v2; v2 = v3;
      v3 = make_float2(static_cast<float>(svq[t * 128 + c2]) * vs,
                       static_cast<float>(svq[t * 128 + c2 + 1]) * vs);
      const float2 q0 = q1; q1 = q2; q2 = q3;
      q3 = make_float2(static_cast<float>(sqq[t * 128 + c2]) * qs,
                       static_cast<float>(sqq[t * 128 + c2 + 1]) * qs);
      const float ak0 = fmaf(k3.x, ka23.y, fmaf(k2.x, ka23.x, fmaf(k1.x, ka01.y, k0.x * ka01.x)));
      const float ak1 = fmaf(k3.y, kb23.y, fmaf(k2.y, kb23.x, fmaf(k1.y, kb01.y, k0.y * kb01.x)));
      const float av0 = fmaf(v3.x, va23.y, fmaf(v2.x, va23.x, fmaf(v1.x, va01.y, v0.x * va01.x)));
      const float av1 = fmaf(v3.y, vb23.y, fmaf(v2.y, vb23.x, fmaf(v1.y, vb01.y, v0.y * vb01.x)));
      const float aq0 = fmaf(q3.x, qa23.y, fmaf(q2.x, qa23.x, fmaf(q1.x, qa01.y, q0.x * qa01.x)));
      const float aq1 = fmaf(q3.y, qb23.y, fmaf(q2.y, qb23.x, fmaf(q1.y, qb01.y, q0.y * qb01.x)));
      float ek0, ek1, ev0, ev1, eq0, eq1, rk0, rk1, rv0, rv1, rq0, rq1;
      asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(ek0) : "f"(__fmul_rn(-ak0, kLog2E)));
      asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(ek1) : "f"(__fmul_rn(-ak1, kLog2E)));
      asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(ev0) : "f"(__fmul_rn(-av0, kLog2E)));
      asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(ev1) : "f"(__fmul_rn(-av1, kLog2E)));
      asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(eq0) : "f"(__fmul_rn(-aq0, kLog2E)));
      asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(eq1) : "f"(__fmul_rn(-aq1, kLog2E)));
      asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rk0) : "f"(__fadd_rn(1.0f, ek0)));
      asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rk1) : "f"(__fadd_rn(1.0f, ek1)));
      asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rv0) : "f"(__fadd_rn(1.0f, ev0)));
      asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rv1) : "f"(__fadd_rn(1.0f, ev1)));
      asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rq0) : "f"(__fadd_rn(1.0f, eq0)));
      asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rq1) : "f"(__fadd_rn(1.0f, eq1)));
      const __nv_bfloat162 ok = __floats2bfloat162_rn(ak0 * rk0, ak1 * rk1);
      const __nv_bfloat162 ov = __floats2bfloat162_rn(av0 * rv0, av1 * rv1);
      const __nv_bfloat162 oq = __floats2bfloat162_rn(aq0 * rq0, aq1 * rq1);
      out_k[i] = *reinterpret_cast<const uint32_t*>(&ok);
      out_v[i] = *reinterpret_cast<const uint32_t*>(&ov);
      out_q[i] = *reinterpret_cast<const uint32_t*>(&oq);
    } else {
      out_k[i] = 0u; out_v[i] = 0u; out_q[i] = 0u;
    }
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int t = t0 + i;
    const int off = t * 128 + swz(t, c2);
    *reinterpret_cast<uint32_t*>(matK + off) = out_k[i];
    *reinterpret_cast<uint32_t*>(matV + off) = out_v[i];
    *reinterpret_cast<uint32_t*>(matQ + off) = out_q[i];
  }
}

__device__ __forceinline__ void gdn_dv128_megafused_hm_i8_impl(
    void* __restrict__ h_state_void,
    const float* __restrict__ conv_state,
    const signed char* __restrict__ qkvz_q,
    const __half* __restrict__ qkvz_sc,
    const bf16* __restrict__ conv_w,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    const bf16* __restrict__ norm_w,
    uint8_t* __restrict__ out_fp4_opt,
    uint8_t* __restrict__ out_sf_swz_opt,
    unsigned int seq_len, unsigned int m_pad, unsigned int num_k_heads, unsigned int num_v_heads,
    unsigned int gb_stride, float norm_eps, float inv_g_a) {
  const int vh = blockIdx.y;
  if (vh >= static_cast<int>(num_v_heads) || seq_len == 0u) return;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, grp = lane >> 2, q = lane & 3;
  const int wk = warp & 7, wv = warp >> 3, mg = warp & 3, nv4 = warp >> 2;
  const unsigned int key_dim = num_k_heads * KD;
  const int kh = vh / static_cast<int>(num_v_heads / num_k_heads);
  const unsigned int q_col0 = static_cast<unsigned int>(kh * KD);
  const unsigned int k_col0 = key_dim + q_col0;
  const unsigned int v_col0 = 2u * key_dim + static_cast<unsigned int>(vh * VD);

  const size_t h_q_stride = static_cast<size_t>(seq_len) * 128u;
  const size_t h_s_stride = static_cast<size_t>(seq_len) * 8u;
  const unsigned int q_hid = static_cast<unsigned int>(kh);
  const unsigned int k_hid = num_k_heads + static_cast<unsigned int>(kh);
  const unsigned int v_hid = 2u * num_k_heads + static_cast<unsigned int>(vh);
  const unsigned int z_hid = 2u * num_k_heads + num_v_heads + static_cast<unsigned int>(vh);
  const signed char* qg_q = qkvz_q + q_hid * h_q_stride;
  const __half*      qg_s = qkvz_sc + q_hid * h_s_stride;
  const signed char* kg_q = qkvz_q + k_hid * h_q_stride;
  const __half*      kg_s = qkvz_sc + k_hid * h_s_stride;
  const signed char* vg_q = qkvz_q + v_hid * h_q_stride;
  const __half*      vg_s = qkvz_sc + v_hid * h_s_stride;
  const signed char* zg_q = qkvz_q + z_hid * h_q_stride;
  const __half*      zg_s = qkvz_sc + z_hid * h_s_stride;

  const float* gg = gate + vh;
  const float* bg = beta + vh;
  const float inv_sqrt_d = rsqrtf(static_cast<float>(KD));
  const int c2 = (tid & 63) * 2, seg8 = tid >> 6;
  extern __shared__ __align__(16) unsigned char raw_smem_dv128[];
  auto& sm = *reinterpret_cast<Smem*>(raw_smem_dv128);

  float S[8][4];
  {
    const bf16* H = static_cast<const bf16*>(h_state_void) + static_cast<size_t>(vh) * KD * VD;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
      for (int e = 0; e < 4; ++e)
        S[nt][e] = __bfloat162float(H[(16 * wk + erow(e, grp)) * VD + 64 * wv + nt * 8 + ecol(e, q)]);
  }
  stage_state_hi_x2(S, &sm.u.st.Sbuf[0][0], wk, wv, grp, q);
  {
    const int ce0 = (seq_len < static_cast<unsigned int>(CH)) ? static_cast<int>(seq_len) : CH;
    stage_64x128_hm_i8(&sm.Ks[0][0], kg_q, kg_s, 0u, ce0, tid);
    stage_64x128_hm_i8(&sm.vr.Vs[0][0], vg_q, vg_s, 0u, ce0, tid);
    stage_64x128_hm_i8(&sm.u.st.Qs[0][0], qg_q, qg_s, 0u, ce0, tid);
    asm volatile("cp.async.commit_group;\n" ::);
  }

  for (unsigned int cs = 0u; cs < seq_len; cs += static_cast<unsigned int>(CH)) {
    const int ce = ((seq_len - cs) < static_cast<unsigned int>(CH))
                       ? static_cast<int>(seq_len - cs)
                       : CH;
    const unsigned int cn = cs + static_cast<unsigned int>(CH);
    const int cen = (cn < seq_len) ? (((seq_len - cn) < static_cast<unsigned int>(CH))
                                          ? static_cast<int>(seq_len - cn)
                                          : CH)
                                   : 0;
    const int live = (ce + 15) >> 4;
    if (tid < CH) {
      float g = 0.0f, bt = 0.0f;
      if (tid < ce) {
        g = gg[static_cast<size_t>(cs + tid) * gb_stride] * kLog2E;
        bt = bg[static_cast<size_t>(cs + tid) * gb_stride];
      }
      sm.gc[tid] = g; sm.bet[tid] = bt;
    }
    asm volatile("cp.async.wait_all;\n" ::);
    __syncthreads();
    {
      float2 k1, k2, k3, v1, v2, v3, q1, q2, q3;
      conv1d_load_taps_hm_i8(&sm.Ks[0][0], kg_q, kg_s, conv_state + static_cast<size_t>(k_col0) * 4u,
                             cs, c2, seg8, k1, k2, k3);
      conv1d_load_taps_hm_i8(&sm.vr.Vs[0][0], vg_q, vg_s, conv_state + static_cast<size_t>(v_col0) * 4u,
                             cs, c2, seg8, v1, v2, v3);
      conv1d_load_taps_hm_i8(&sm.u.st.Qs[0][0], qg_q, qg_s, conv_state + static_cast<size_t>(q_col0) * 4u,
                             cs, c2, seg8, q1, q2, q3);
      if (tid < 64) {
        float v = (tid < ce) ? sm.gc[tid] : 0.0f;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
          const float n = __shfl_up_sync(0xFFFFFFFFu, v, off);
          if (lane >= off) v += n;
        }
        sm.gc[tid] = (tid < ce) ? v : 0.0f;
      }
      const uint2 kw0 = __ldg(reinterpret_cast<const uint2*>(conv_w + static_cast<size_t>(k_col0 + c2 + 0) * 4u));
      const uint2 kw1 = __ldg(reinterpret_cast<const uint2*>(conv_w + static_cast<size_t>(k_col0 + c2 + 1) * 4u));
      const uint2 vw0 = __ldg(reinterpret_cast<const uint2*>(conv_w + static_cast<size_t>(v_col0 + c2 + 0) * 4u));
      const uint2 vw1 = __ldg(reinterpret_cast<const uint2*>(conv_w + static_cast<size_t>(v_col0 + c2 + 1) * 4u));
      const uint2 qw0 = __ldg(reinterpret_cast<const uint2*>(conv_w + static_cast<size_t>(q_col0 + c2 + 0) * 4u));
      const uint2 qw1 = __ldg(reinterpret_cast<const uint2*>(conv_w + static_cast<size_t>(q_col0 + c2 + 1) * 4u));
      __syncthreads();
      if (tid >= 32 && tid < 64) {
        const float tot0 = sm.gc[31];
        sm.gc[tid] = (tid < ce) ? (sm.gc[tid] + tot0) : 0.0f;
      }
      if (ce == CH) {
        conv1d_run_8_hm_i8_kvq<true>(&sm.Ks[0][0], &sm.vr.Vs[0][0], &sm.u.st.Qs[0][0],
                                     kw0, kw1, vw0, vw1, qw0, qw1, c2, seg8 * 8, ce,
                                     k1, k2, k3, v1, v2, v3, q1, q2, q3);
      } else {
        conv1d_run_8_hm_i8_kvq<false>(&sm.Ks[0][0], &sm.vr.Vs[0][0], &sm.u.st.Qs[0][0],
                                      kw0, kw1, vw0, vw1, qw0, qw1, c2, seg8 * 8, ce,
                                      k1, k2, k3, v1, v2, v3, q1, q2, q3);
      }
    }
    __syncthreads();
    if (tid < CH) {
      const float gl = sm.gc[ce - 1];
      sm.egc[tid] = ex2_fast(sm.gc[tid]);
      sm.dec[tid] = (tid < ce) ? ex2_fast(gl - sm.gc[tid]) : 0.0f;
    }
    if (tid < 256) l2_norm_64x128_swz_lowreg(&sm.Ks[0][0], tid);
    else l2_norm_64x128_swz_lowreg(&sm.u.st.Qs[0][0], tid - 256);
    __syncthreads();

    const int r0 = 16 * mg, c0_v = 32 * nv4, c0_k = 16 * nv4;
    float o1[4][4] = {}, pk[2][4] = {};
    {
      float kS[4][4] = {};
      if (r0 < ce) {
        uint32_t ka[4], qa[4], h0, h1, h2, h3;
        lda_swz<KD>(ka, &sm.Ks[0][0], r0, 0, lane);
        lda_swz<KD>(qa, &sm.u.st.Qs[0][0], r0, 0, lane);
        ldb_swz_x4<KD>(h0, h1, h2, h3, &sm.u.st.Sbuf[0][0], c0_v, 0, lane);
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          uint32_t h4, h5, h6, h7;
          ldb_swz_x4<KD>(h4, h5, h6, h7, &sm.u.st.Sbuf[0][0], c0_v + 16, ks * 16, lane);
          mma(kS[0], ka, h0, h1); mma(o1[0], qa, h0, h1);
          mma(kS[1], ka, h2, h3); mma(o1[1], qa, h2, h3);
          uint32_t nka[4], nqa[4];
          if (ks + 1 < 8) {
            lda_swz<KD>(nka, &sm.Ks[0][0], r0, (ks + 1) * 16, lane);
            lda_swz<KD>(nqa, &sm.u.st.Qs[0][0], r0, (ks + 1) * 16, lane);
            ldb_swz_x4<KD>(h0, h1, h2, h3, &sm.u.st.Sbuf[0][0], c0_v, (ks + 1) * 16, lane);
          }
          mma(kS[2], ka, h4, h5); mma(o1[2], qa, h4, h5);
          mma(kS[3], ka, h6, h7); mma(o1[3], qa, h6, h7);
          if (ks + 1 < 8) {
            for (int z = 0; z < 4; ++z) { ka[z] = nka[z]; qa[z] = nqa[z]; }
          }
        }
      }
      uint32_t vr_p[4][2];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int rr = r0 + grp + 8 * h, cc = c0_v + nt * 8 + 2 * q;
          vr_p[nt][h] = *reinterpret_cast<const uint32_t*>(&sm.vr.Vs[rr][swz(rr, cc)]);
        }
      __syncthreads();
      const float er[2] = {sm.egc[r0 + grp], sm.egc[r0 + grp + 8]};
      const int is_odd = grp & 1, i_even_base = r0 + (grp & ~1);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int c_mine = c0_v + nt * 8 + 2 * q + is_odd;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float2 vf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr_p[nt][h]));
          const float r_0 = vf.x - er[h] * kS[nt][2 * h], r_1 = vf.y - er[h] * kS[nt][2 * h + 1];
          const float p_0 = __shfl_xor_sync(0xFFFFFFFFu, r_0, 4), p_1 = __shfl_xor_sync(0xFFFFFFFFu, r_1, 4);
          bf16 h_lo, l_lo, h_hi, l_hi;
          split(is_odd ? p_1 : r_0, h_lo, l_lo); split(is_odd ? r_1 : p_0, h_hi, l_hi);
          const int off = swz(c_mine, i_even_base + 8 * h);
          *reinterpret_cast<uint32_t*>(&sm.vr.Rh[c_mine][off]) = pack2(h_lo, h_hi);
          *reinterpret_cast<uint32_t*>(&sm.u.st.Rl[c_mine][off]) = pack2(l_lo, l_hi);
        }
      }
    }
    {
      float kk[2][4] = {};
      if (r0 < ce) {
        uint32_t qa[4], ka[4], b0, b1, b2, b3;
        lda_swz<KD>(qa, &sm.u.st.Qs[0][0], r0, 0, lane);
        lda_swz<KD>(ka, &sm.Ks[0][0], r0, 0, lane);
        ldb_swz_x4<KD>(b0, b1, b2, b3, &sm.Ks[0][0], c0_k, 0, lane);
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          uint32_t nqa[4], nka[4], nb0, nb1, nb2, nb3;
          if (ks + 1 < 8) {
            lda_swz<KD>(nqa, &sm.u.st.Qs[0][0], r0, (ks + 1) * 16, lane);
            lda_swz<KD>(nka, &sm.Ks[0][0], r0, (ks + 1) * 16, lane);
            ldb_swz_x4<KD>(nb0, nb1, nb2, nb3, &sm.Ks[0][0], c0_k, (ks + 1) * 16, lane);
          }
          mma(pk[0], qa, b0, b1); mma(kk[0], ka, b0, b1);
          mma(pk[1], qa, b2, b3); mma(kk[1], ka, b2, b3);
          if (ks + 1 < 8) {
            for (int z = 0; z < 4; ++z) { qa[z] = nqa[z]; ka[z] = nka[z]; }
            b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
          }
        }
      }
      __syncthreads();
      const float er[2] = {sm.egc[r0 + grp], sm.egc[r0 + grp + 8]};
      const float gr[2] = {sm.gc[r0 + grp], sm.gc[r0 + grp + 8]};
      const float br[2] = {sm.bet[r0 + grp], sm.bet[r0 + grp + 8]};
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) o1[nt][e] *= er[e >> 1];
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int c_even = c0_k + nt * 8 + 2 * q;
        const float gc0 = sm.gc[c_even], gc1 = sm.gc[c_even + 1];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int i = r0 + grp + 8 * h;
          const float ex0 = ex2_fast(fminf(gr[h] - gc0, 0.0f));
          const float ex1 = ex2_fast(fminf(gr[h] - gc1, 0.0f));
          pk[nt][2 * h + 0] = (c_even <= i) ? (ex0 * pk[nt][2 * h + 0]) : 0.0f;
          pk[nt][2 * h + 1] = (c_even + 1 <= i) ? (ex1 * pk[nt][2 * h + 1]) : 0.0f;
          const float tf0 = (c_even < i && i < ce) ? (br[h] * ex0 * kk[nt][2 * h + 0]) : 0.0f;
          const float tf1 = (c_even + 1 < i && i < ce) ? (br[h] * ex1 * kk[nt][2 * h + 1]) : 0.0f;
          *reinterpret_cast<float2*>(&sm.u.p3.Tf[i][c_even]) = make_float2(tf0, tf1);
        }
      }
      __syncthreads();
    }
    tri_inverse_64_w16(&sm.u.p3.Tf[0][0], tid);
    {
      const int ti = tid >> 3, tl0 = (tid & 7) * 8;
      float tv[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) tv[j] = sm.u.p3.Tf[ti][tl0 + j] * sm.bet[tl0 + j];
      __syncthreads();
#pragma unroll
      for (int j = 0; j < 8; j += 2) {
        bf16 h0, l0, h1, l1;
        split(tv[j], h0, l0); split(tv[j + 1], h1, l1);
        const int idx = swz(ti, tl0 + j);
        *reinterpret_cast<uint32_t*>(&sm.u.p4.tri.t.Th[ti][idx]) = pack2(h0, h1);
        *reinterpret_cast<uint32_t*>(&sm.u.p4.tri.t.Tl[ti][idx]) = pack2(l0, l1);
      }
    }
    __syncthreads();
    {
      float uc[4][4] = {};
      if (r0 < ce) {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          if (ks >= live) break;
          uint32_t th[4], tl[4], h0, h1, h2, h3, l0, l1, l2, l3, h4, h5, h6, h7, l4, l5, l6, l7;
          lda_swz<CH>(th, &sm.u.p4.tri.t.Th[0][0], r0, ks * 16, lane);
          lda_swz<CH>(tl, &sm.u.p4.tri.t.Tl[0][0], r0, ks * 16, lane);
          ldb_swz_x4<CH>(h0, h1, h2, h3, &sm.vr.Rh[0][0], c0_v, ks * 16, lane);
          ldb_swz_x4<CH>(l0, l1, l2, l3, &sm.u.p4.Rl[0][0], c0_v, ks * 16, lane);
          ldb_swz_x4<CH>(h4, h5, h6, h7, &sm.vr.Rh[0][0], c0_v + 16, ks * 16, lane);
          ldb_swz_x4<CH>(l4, l5, l6, l7, &sm.u.p4.Rl[0][0], c0_v + 16, ks * 16, lane);
          mma(uc[0], th, h0, h1); mma(uc[1], th, h2, h3);
          mma(uc[0], th, l0, l1); mma(uc[1], th, l2, l3);
          mma(uc[0], tl, h0, h1); mma(uc[1], tl, h2, h3);
          mma(uc[2], th, h4, h5); mma(uc[3], th, h6, h7);
          mma(uc[2], th, l4, l5); mma(uc[3], th, l6, l7);
          mma(uc[2], tl, h4, h5); mma(uc[3], tl, h6, h7);
        }
      }
      __syncthreads();
      const int is_odd = grp & 1, i_even_base = r0 + (grp & ~1);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int c_mine = c0_v + nt * 8 + 2 * q + is_odd;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float u0 = uc[nt][2 * h + 0], u1 = uc[nt][2 * h + 1];
          const float p0 = __shfl_xor_sync(0xFFFFFFFFu, u0, 4), p1 = __shfl_xor_sync(0xFFFFFFFFu, u1, 4);
          bf16 h_lo, l_lo, h_hi, l_hi;
          split(is_odd ? p1 : u0, h_lo, l_lo); split(is_odd ? u1 : p0, h_hi, l_hi);
          const int off = swz(c_mine, i_even_base + 8 * h);
          *reinterpret_cast<uint32_t*>(&sm.vr.Rh[c_mine][off]) = pack2(h_lo, h_hi);
          *reinterpret_cast<uint32_t*>(&sm.u.p4.Rl[c_mine][off]) = pack2(l_lo, l_hi);
        }
      }
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int c_even = c0_k + nt * 8 + 2 * q;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int i = r0 + grp + 8 * h;
          const __nv_bfloat162 p = __floats2bfloat162_rn(pk[nt][2 * h + 0], pk[nt][2 * h + 1]);
          *reinterpret_cast<uint32_t*>(&sm.u.p4.tri.t.Th[i][swz(i, c_even)]) = *reinterpret_cast<const uint32_t*>(&p);
        }
      }
      __syncthreads();
      if (r0 < ce) {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          if (ks >= live) break;
          uint32_t ph[4], h0, h1, h2, h3, h4, h5, h6, h7;
          lda_swz<CH>(ph, &sm.u.p4.tri.t.Th[0][0], r0, ks * 16, lane);
          ldb_swz_x4<CH>(h0, h1, h2, h3, &sm.vr.Rh[0][0], c0_v, ks * 16, lane);
          ldb_swz_x4<CH>(h4, h5, h6, h7, &sm.vr.Rh[0][0], c0_v + 16, ks * 16, lane);
          mma(o1[0], ph, h0, h1); mma(o1[1], ph, h2, h3);
          mma(o1[2], ph, h4, h5); mma(o1[3], ph, h6, h7);
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int i = r0 + grp + 8 * h, c = c0_v + nt * 8 + 2 * q;
            if (i < ce) {
              const __nv_bfloat162 val = __floats2bfloat162_rn(o1[nt][2 * h] * inv_sqrt_d,
                                                               o1[nt][2 * h + 1] * inv_sqrt_d);
              *reinterpret_cast<__nv_bfloat162*>(&sm.u.p4.O[i][swz(i, c)]) = val;
            }
          }
      }
      __syncthreads();
      stage_64x128_hm_i8(&sm.u.p4.tri.Zs[0][0], zg_q, zg_s, cs, ce, tid);
      if (cen > 0) stage_64x128_hm_i8(&sm.u.p4.Qs_live[0][0], qg_q, qg_s, cn, cen, tid);
      asm volatile("cp.async.commit_group;\n" ::);

      const float elast = sm.egc[ce - 1];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) S[nt][e] *= elast;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        if (ks >= live) break;
        uint32_t ah[4], al[4], raw_k[4];
        ldk_trans_x4(raw_k, &sm.Ks[0][0], 16 * wk, ks * 16, lane);
        const float d00 = sm.dec[ks * 16 + 2 * q], d01 = sm.dec[ks * 16 + 2 * q + 1];
        const float d10 = sm.dec[ks * 16 + 8 + 2 * q], d11 = sm.dec[ks * 16 + 8 + 2 * q + 1];
#pragma unroll
        for (int f = 0; f < 4; ++f) {
          const float2 kv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_k[f]));
          bf16 h0, l0, h1, l1;
          split(kv.x * ((f & 2) ? d10 : d00), h0, l0);
          split(kv.y * ((f & 2) ? d11 : d01), h1, l1);
          ah[f] = pack2(h0, h1); al[f] = pack2(l0, l1);
        }
        uint32_t h0, h1, h2, h3, l0, l1, l2, l3;
        ldb_swz_x4<CH>(h0, h1, h2, h3, &sm.vr.Rh[0][0], 64 * wv, ks * 16, lane);
        ldb_swz_x4<CH>(l0, l1, l2, l3, &sm.u.p4.Rl[0][0], 64 * wv, ks * 16, lane);
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          uint32_t nh0, nh1, nh2, nh3, nl0, nl1, nl2, nl3;
          if (np + 1 < 4) {
            ldb_swz_x4<CH>(nh0, nh1, nh2, nh3, &sm.vr.Rh[0][0], 64 * wv + (np + 1) * 16, ks * 16, lane);
            ldb_swz_x4<CH>(nl0, nl1, nl2, nl3, &sm.u.p4.Rl[0][0], 64 * wv + (np + 1) * 16, ks * 16, lane);
          }
          mma(S[2 * np], ah, h0, h1); mma(S[2 * np + 1], ah, h2, h3);
          mma(S[2 * np], ah, l0, l1); mma(S[2 * np + 1], ah, l2, l3);
          mma(S[2 * np], al, h0, h1); mma(S[2 * np + 1], al, h2, h3);
          h0 = nh0; h1 = nh1; h2 = nh2; h3 = nh3;
          l0 = nl0; l1 = nl1; l2 = nl2; l3 = nl3;
        }
      }

      const float inv_g6 = inv_g_a * (1.0f / 6.0f), g_a = rcp_fast(inv_g_a);
      asm volatile("cp.async.wait_all;\n" ::);
      __syncthreads();
      if (cen > 0) {
        stage_64x128_hm_i8(&sm.Ks[0][0], kg_q, kg_s, cn, cen, tid);
        stage_64x128_hm_i8(&sm.vr.Vs[0][0], vg_q, vg_s, cn, cen, tid);
        asm volatile("cp.async.commit_group;\n" ::);
      }
      const uint2 nw2 = __ldg(reinterpret_cast<const uint2*>(norm_w + lane * 4));
      const float2 nw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nw2.x));
      const float2 nw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nw2.y));
      const float nw[4] = {nw0.x, nw0.y, nw1.x, nw1.y};
      const signed char* szq = reinterpret_cast<const signed char*>(&sm.u.p4.tri.Zs[0][0]);
      const __half* szs = reinterpret_cast<const __half*>(
          reinterpret_cast<const unsigned char*>(&sm.u.p4.tri.Zs[0][0]) + 8192);
      constexpr unsigned int kPad = 256u;
#pragma unroll
      for (int ti = 0; ti < 4; ++ti) {
        const int t = warp * 4 + ti;
        if (t >= ce) break;
        const unsigned int r_abs = cs + static_cast<unsigned int>(t);
        const int col = swz(t, lane * 4);
        const uint2 xv = *reinterpret_cast<const uint2*>(&sm.u.p4.O[t][col]);
        const uint32_t zq4 = *reinterpret_cast<const uint32_t*>(szq + t * 128 + lane * 4);
        const float zs = __half2float(szs[t * 8 + (lane >> 2)]);
        const signed char* zb = reinterpret_cast<const signed char*>(&zq4);
        const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
        const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
        const float z0x = static_cast<float>(zb[0]) * zs, z0y = static_cast<float>(zb[1]) * zs;
        const float z1x = static_cast<float>(zb[2]) * zs, z1y = static_cast<float>(zb[3]) * zs;
        float sq = x0.x * x0.x + x0.y * x0.y + x1.x * x1.x + x1.y * x1.y;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
        const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + norm_eps);
        float e0, e1, e2, e3, rs0, rs1, rs2, rs3;
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e0) : "f"(__fmul_rn(-z0x, kLog2E)));
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e1) : "f"(__fmul_rn(-z0y, kLog2E)));
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e2) : "f"(__fmul_rn(-z1x, kLog2E)));
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e3) : "f"(__fmul_rn(-z1y, kLog2E)));
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rs0) : "f"(__fadd_rn(1.0f, e0)));
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rs1) : "f"(__fadd_rn(1.0f, e1)));
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rs2) : "f"(__fadd_rn(1.0f, e2)));
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rs3) : "f"(__fadd_rn(1.0f, e3)));
        const float y0 = x0.x * inv_rms * nw[0] * (z0x * rs0);
        const float y1 = x0.y * inv_rms * nw[1] * (z0y * rs1);
        const float y2 = x1.x * inv_rms * nw[2] * (z1x * rs2);
        const float y3 = x1.y * inv_rms * nw[3] * (z1y * rs3);
        float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        float f8_val;
        const unsigned int s0 = f32_to_e4m3_fast(amax * inv_g6, f8_val);
        const float dec = __fmul_rn(f8_val, g_a);
        const float inv = (dec > 0.0f) ? rcp_fast(dec) : 0.0f;
        unsigned int b0, b1;
        asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
            : "=r"(b0)
            : "f"(__fmul_rn(y0, inv)), "f"(__fmul_rn(y1, inv)));
        asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
            : "=r"(b1)
            : "f"(__fmul_rn(y2, inv)), "f"(__fmul_rn(y3, inv)));
        const uint32_t p16 = b0 | (b1 << 8);
        const uint32_t peer = __shfl_xor_sync(0xFFFFFFFFu, p16, 1);
        const uint32_t p32 = p16 | (peer << 16);
        const uint32_t p32_hi = __shfl_xor_sync(0xFFFFFFFFu, p32, 2);
        if ((lane & 3u) == 0u) {
          void* dst = reinterpret_cast<uint2*>(
                          out_fp4_opt + static_cast<size_t>(r_abs) * 2048u + vh * 64u) +
                      (lane >> 2);
          asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};"
                       :: "l"(dst), "r"(p32), "r"(p32_hi));
        }
        const unsigned int s1 = __shfl_down_sync(0xFFFFFFFFu, s0, 4);
        const unsigned int s2 = __shfl_down_sync(0xFFFFFFFFu, s0, 8);
        const unsigned int s3 = __shfl_down_sync(0xFFFFFFFFu, s0, 12);
        if ((lane & 15u) == 0u) {
          const unsigned int kb = static_cast<unsigned int>(vh) * 8u + (lane >> 2);
          const uint32_t sw = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
          void* sdst = out_sf_swz_opt + sf_swz_off(r_abs, kb, kPad);
          asm volatile("st.global.wb.u32 [%0], %1;" :: "l"(sdst), "r"(sw));
        }
      }
    }
    __syncthreads();
    stage_state_hi_x2(S, &sm.u.st.Sbuf[0][0], wk, wv, grp, q);
  }

  if (m_pad > seq_len) {
    constexpr unsigned int kPad = 256u;
    const unsigned int pad_rows = m_pad - seq_len;
    for (unsigned int i = tid; i < pad_rows * 2u; i += 512u) {
      const unsigned int r_abs = seq_len + (i >> 1);
      const unsigned int kb = static_cast<unsigned int>(vh) * 8u + (i & 1u) * 4u;
      *reinterpret_cast<uint32_t*>(out_sf_swz_opt + sf_swz_off(r_abs, kb, kPad)) = 0u;
    }
  }

  bf16* H = static_cast<bf16*>(h_state_void) + static_cast<size_t>(vh) * KD * VD;
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      H[(16 * wk + erow(e, grp)) * VD + 64 * wv + nt * 8 + ecol(e, q)] =
          __float2bfloat16_rn(S[nt][e]);
    }
  }
}

// ── Wave P6-7: Exact Head-Major BF16 QKV (`[64, seq_len, 128]`) + INT8-g16 Z (`[32, seq_len, 128]`) ──
// Zero recurrent drift (100% exact BF16 Q, K, V!) with contiguous 128-elem Head-Major reads and
// 7-bit-mantissa INT8-g16 on non-recurrent pointwise Z!
__device__ __forceinline__ void gdn_dv128_megafused_hm_zi8_impl(
    void* __restrict__ h_state_void,
    const float* __restrict__ conv_state,
    const bf16* __restrict__ qkv_hm_bf16,
    const signed char* __restrict__ z_q,
    const __half* __restrict__ z_sc,
    const bf16* __restrict__ conv_w,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    const bf16* __restrict__ norm_w,
    uint8_t* __restrict__ out_fp4_opt,
    uint8_t* __restrict__ out_sf_swz_opt,
    unsigned int seq_len, unsigned int m_pad, unsigned int num_k_heads, unsigned int num_v_heads,
    unsigned int gb_stride, float norm_eps, float inv_g_a) {
  const int vh = blockIdx.y;
  if (vh >= static_cast<int>(num_v_heads) || seq_len == 0u) return;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, grp = lane >> 2, q = lane & 3;
  const int wk = warp & 7, wv = warp >> 3, mg = warp & 3, nv4 = warp >> 2;
  const unsigned int key_dim = num_k_heads * KD;
  const int kh = vh / static_cast<int>(num_v_heads / num_k_heads);
  const unsigned int q_col0 = static_cast<unsigned int>(kh * KD);
  const unsigned int k_col0 = key_dim + q_col0;
  const unsigned int v_col0 = 2u * key_dim + static_cast<unsigned int>(vh * VD);

  const size_t h_stride = static_cast<size_t>(seq_len) * 128u;
  const bf16* qg_raw = qkv_hm_bf16 + static_cast<size_t>(kh) * h_stride;
  const bf16* kg_raw = qkv_hm_bf16 + static_cast<size_t>(num_k_heads + kh) * h_stride;
  const bf16* vg_raw = qkv_hm_bf16 + static_cast<size_t>(2u * num_k_heads + vh) * h_stride;
  const signed char* zg_q = z_q + static_cast<size_t>(vh) * h_stride;
  const __half*      zg_s = z_sc + static_cast<size_t>(vh) * (static_cast<size_t>(seq_len) * 8u);

  const float* gg = gate + vh;
  const float* bg = beta + vh;
  const float inv_sqrt_d = rsqrtf(static_cast<float>(KD));
  const int c2 = (tid & 63) * 2, seg8 = tid >> 6;
  extern __shared__ __align__(16) unsigned char raw_smem_dv128[];
  auto& sm = *reinterpret_cast<Smem*>(raw_smem_dv128);

  float S[8][4];
  {
    const bf16* H = static_cast<const bf16*>(h_state_void) + static_cast<size_t>(vh) * KD * VD;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
      for (int e = 0; e < 4; ++e)
        S[nt][e] = __bfloat162float(H[(16 * wk + erow(e, grp)) * VD + 64 * wv + nt * 8 + ecol(e, q)]);
  }
  stage_state_hi_x2(S, &sm.u.st.Sbuf[0][0], wk, wv, grp, q);
  {
    const int ce0 = (seq_len < static_cast<unsigned int>(CH)) ? static_cast<int>(seq_len) : CH;
    stage_64x128_swz(&sm.Ks[0][0], kg_raw, 128u, 0u, ce0, tid);
    stage_64x128_swz(&sm.vr.Vs[0][0], vg_raw, 128u, 0u, ce0, tid);
    stage_64x128_swz(&sm.u.st.Qs[0][0], qg_raw, 128u, 0u, ce0, tid);
    asm volatile("cp.async.commit_group;\n" ::);
  }

  for (unsigned int cs = 0u; cs < seq_len; cs += static_cast<unsigned int>(CH)) {
    const int ce = ((seq_len - cs) < static_cast<unsigned int>(CH))
                       ? static_cast<int>(seq_len - cs)
                       : CH;
    const unsigned int cn = cs + static_cast<unsigned int>(CH);
    const int cen = (cn < seq_len) ? (((seq_len - cn) < static_cast<unsigned int>(CH))
                                          ? static_cast<int>(seq_len - cn)
                                          : CH)
                                   : 0;
    const int live = (ce + 15) >> 4;
    if (tid < CH) {
      float g = 0.0f, bt = 0.0f;
      if (tid < ce) {
        g = gg[static_cast<size_t>(cs + tid) * gb_stride] * kLog2E;
        bt = bg[static_cast<size_t>(cs + tid) * gb_stride];
      }
      sm.gc[tid] = g; sm.bet[tid] = bt;
    }
    asm volatile("cp.async.wait_all;\n" ::);
    __syncthreads();
    {
      float2 k1, k2, k3, v1, v2, v3, q1, q2, q3;
      conv1d_load_taps_x2(&sm.Ks[0][0], kg_raw, 128u, conv_state + static_cast<size_t>(k_col0) * 4u,
                          cs, c2, seg8, k1, k2, k3);
      conv1d_load_taps_x2(&sm.vr.Vs[0][0], vg_raw, 128u, conv_state + static_cast<size_t>(v_col0) * 4u,
                          cs, c2, seg8, v1, v2, v3);
      conv1d_load_taps_x2(&sm.u.st.Qs[0][0], qg_raw, 128u, conv_state + static_cast<size_t>(q_col0) * 4u,
                          cs, c2, seg8, q1, q2, q3);
      if (tid < 64) {
        float v = (tid < ce) ? sm.gc[tid] : 0.0f;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
          const float n = __shfl_up_sync(0xFFFFFFFFu, v, off);
          if (lane >= off) v += n;
        }
        sm.gc[tid] = (tid < ce) ? v : 0.0f;
      }
      __syncthreads();
      if (tid >= 32 && tid < 64) {
        const float tot0 = sm.gc[31];
        sm.gc[tid] = (tid < ce) ? (sm.gc[tid] + tot0) : 0.0f;
      }
      const uint2 kw0 = __ldg(reinterpret_cast<const uint2*>(conv_w + static_cast<size_t>(k_col0 + c2 + 0) * 4u));
      const uint2 kw1 = __ldg(reinterpret_cast<const uint2*>(conv_w + static_cast<size_t>(k_col0 + c2 + 1) * 4u));
      const uint2 vw0 = __ldg(reinterpret_cast<const uint2*>(conv_w + static_cast<size_t>(v_col0 + c2 + 0) * 4u));
      const uint2 vw1 = __ldg(reinterpret_cast<const uint2*>(conv_w + static_cast<size_t>(v_col0 + c2 + 1) * 4u));
      const uint2 qw0 = __ldg(reinterpret_cast<const uint2*>(conv_w + static_cast<size_t>(q_col0 + c2 + 0) * 4u));
      const uint2 qw1 = __ldg(reinterpret_cast<const uint2*>(conv_w + static_cast<size_t>(q_col0 + c2 + 1) * 4u));
      if (ce == CH) {
        conv1d_run_8_full_kvq(&sm.Ks[0][0], &sm.vr.Vs[0][0], &sm.u.st.Qs[0][0], kw0, kw1, vw0,
                              vw1, qw0, qw1, c2, seg8 * 8, k1, k2, k3, v1, v2, v3, q1, q2, q3);
      } else {
        conv1d_run_8_x2_kvq(&sm.Ks[0][0], &sm.vr.Vs[0][0], &sm.u.st.Qs[0][0], kw0, kw1, vw0, vw1,
                            qw0, qw1, c2, seg8 * 8, ce, k1, k2, k3, v1, v2, v3, q1, q2, q3);
      }
    }
    __syncthreads();
    if (tid < CH) {
      const float gl = sm.gc[ce - 1];
      sm.egc[tid] = ex2_fast(sm.gc[tid]);
      sm.dec[tid] = (tid < ce) ? ex2_fast(gl - sm.gc[tid]) : 0.0f;
    }
    if (tid < 256) l2_norm_64x128_swz_lowreg(&sm.Ks[0][0], tid);
    else l2_norm_64x128_swz_lowreg(&sm.u.st.Qs[0][0], tid - 256);
    __syncthreads();

    const int r0 = 16 * mg, c0_v = 32 * nv4, c0_k = 16 * nv4;
    float o1[4][4] = {}, pk[2][4] = {};
    {
      float kS[4][4] = {};
      if (r0 < ce) {
        uint32_t ka[4], qa[4], h0, h1, h2, h3;
        lda_swz<KD>(ka, &sm.Ks[0][0], r0, 0, lane);
        lda_swz<KD>(qa, &sm.u.st.Qs[0][0], r0, 0, lane);
        ldb_swz_x4<KD>(h0, h1, h2, h3, &sm.u.st.Sbuf[0][0], c0_v, 0, lane);
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          uint32_t h4, h5, h6, h7;
          ldb_swz_x4<KD>(h4, h5, h6, h7, &sm.u.st.Sbuf[0][0], c0_v + 16, ks * 16, lane);
          mma(kS[0], ka, h0, h1); mma(o1[0], qa, h0, h1);
          mma(kS[1], ka, h2, h3); mma(o1[1], qa, h2, h3);
          uint32_t nka[4], nqa[4];
          if (ks + 1 < 8) {
            lda_swz<KD>(nka, &sm.Ks[0][0], r0, (ks + 1) * 16, lane);
            lda_swz<KD>(nqa, &sm.u.st.Qs[0][0], r0, (ks + 1) * 16, lane);
            ldb_swz_x4<KD>(h0, h1, h2, h3, &sm.u.st.Sbuf[0][0], c0_v, (ks + 1) * 16, lane);
          }
          mma(kS[2], ka, h4, h5); mma(o1[2], qa, h4, h5);
          mma(kS[3], ka, h6, h7); mma(o1[3], qa, h6, h7);
          if (ks + 1 < 8) {
            for (int z = 0; z < 4; ++z) { ka[z] = nka[z]; qa[z] = nqa[z]; }
          }
        }
      }
      uint32_t vr_p[4][2];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int rr = r0 + grp + 8 * h, cc = c0_v + nt * 8 + 2 * q;
          vr_p[nt][h] = *reinterpret_cast<const uint32_t*>(&sm.vr.Vs[rr][swz(rr, cc)]);
        }
      __syncthreads();
      const float er[2] = {sm.egc[r0 + grp], sm.egc[r0 + grp + 8]};
      const int is_odd = grp & 1, i_even_base = r0 + (grp & ~1);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int c_mine = c0_v + nt * 8 + 2 * q + is_odd;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float2 vf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr_p[nt][h]));
          const float r_0 = vf.x - er[h] * kS[nt][2 * h], r_1 = vf.y - er[h] * kS[nt][2 * h + 1];
          const float p_0 = __shfl_xor_sync(0xFFFFFFFFu, r_0, 4), p_1 = __shfl_xor_sync(0xFFFFFFFFu, r_1, 4);
          bf16 h_lo, l_lo, h_hi, l_hi;
          split(is_odd ? p_1 : r_0, h_lo, l_lo); split(is_odd ? r_1 : p_0, h_hi, l_hi);
          const int off = swz(c_mine, i_even_base + 8 * h);
          *reinterpret_cast<uint32_t*>(&sm.vr.Rh[c_mine][off]) = pack2(h_lo, h_hi);
          *reinterpret_cast<uint32_t*>(&sm.u.st.Rl[c_mine][off]) = pack2(l_lo, l_hi);
        }
      }
    }
    {
      float kk[2][4] = {};
      if (r0 < ce) {
        uint32_t qa[4], ka[4], b0, b1, b2, b3;
        lda_swz<KD>(qa, &sm.u.st.Qs[0][0], r0, 0, lane);
        lda_swz<KD>(ka, &sm.Ks[0][0], r0, 0, lane);
        ldb_swz_x4<KD>(b0, b1, b2, b3, &sm.Ks[0][0], c0_k, 0, lane);
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          uint32_t nqa[4], nka[4], nb0, nb1, nb2, nb3;
          if (ks + 1 < 8) {
            lda_swz<KD>(nqa, &sm.u.st.Qs[0][0], r0, (ks + 1) * 16, lane);
            lda_swz<KD>(nka, &sm.Ks[0][0], r0, (ks + 1) * 16, lane);
            ldb_swz_x4<KD>(nb0, nb1, nb2, nb3, &sm.Ks[0][0], c0_k, (ks + 1) * 16, lane);
          }
          mma(pk[0], qa, b0, b1); mma(kk[0], ka, b0, b1);
          mma(pk[1], qa, b2, b3); mma(kk[1], ka, b2, b3);
          if (ks + 1 < 8) {
            for (int z = 0; z < 4; ++z) { qa[z] = nqa[z]; ka[z] = nka[z]; }
            b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
          }
        }
      }
      __syncthreads();
      const float er[2] = {sm.egc[r0 + grp], sm.egc[r0 + grp + 8]};
      const float gr[2] = {sm.gc[r0 + grp], sm.gc[r0 + grp + 8]};
      const float br[2] = {sm.bet[r0 + grp], sm.bet[r0 + grp + 8]};
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) o1[nt][e] *= er[e >> 1];
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int c_even = c0_k + nt * 8 + 2 * q;
        const float gc0 = sm.gc[c_even], gc1 = sm.gc[c_even + 1];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int i = r0 + grp + 8 * h;
          const float ex0 = ex2_fast(fminf(gr[h] - gc0, 0.0f));
          const float ex1 = ex2_fast(fminf(gr[h] - gc1, 0.0f));
          pk[nt][2 * h + 0] = (c_even <= i) ? (ex0 * pk[nt][2 * h + 0]) : 0.0f;
          pk[nt][2 * h + 1] = (c_even + 1 <= i) ? (ex1 * pk[nt][2 * h + 1]) : 0.0f;
          const float tf0 = (c_even < i && i < ce) ? (br[h] * ex0 * kk[nt][2 * h + 0]) : 0.0f;
          const float tf1 = (c_even + 1 < i && i < ce) ? (br[h] * ex1 * kk[nt][2 * h + 1]) : 0.0f;
          *reinterpret_cast<float2*>(&sm.u.p3.Tf[i][c_even]) = make_float2(tf0, tf1);
        }
      }
      __syncthreads();
    }
    tri_inverse_64_w16(&sm.u.p3.Tf[0][0], tid);
    {
      const int ti = tid >> 3, tl0 = (tid & 7) * 8;
      float tv[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) tv[j] = sm.u.p3.Tf[ti][tl0 + j] * sm.bet[tl0 + j];
      __syncthreads();
#pragma unroll
      for (int j = 0; j < 8; j += 2) {
        bf16 h0, l0, h1, l1;
        split(tv[j], h0, l0); split(tv[j + 1], h1, l1);
        const int idx = swz(ti, tl0 + j);
        *reinterpret_cast<uint32_t*>(&sm.u.p4.tri.t.Th[ti][idx]) = pack2(h0, h1);
        *reinterpret_cast<uint32_t*>(&sm.u.p4.tri.t.Tl[ti][idx]) = pack2(l0, l1);
      }
    }
    __syncthreads();
    {
      float uc[4][4] = {};
      if (r0 < ce) {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          if (ks >= live) break;
          uint32_t th[4], tl[4], h0, h1, h2, h3, l0, l1, l2, l3, h4, h5, h6, h7, l4, l5, l6, l7;
          lda_swz<CH>(th, &sm.u.p4.tri.t.Th[0][0], r0, ks * 16, lane);
          lda_swz<CH>(tl, &sm.u.p4.tri.t.Tl[0][0], r0, ks * 16, lane);
          ldb_swz_x4<CH>(h0, h1, h2, h3, &sm.vr.Rh[0][0], c0_v, ks * 16, lane);
          ldb_swz_x4<CH>(l0, l1, l2, l3, &sm.u.p4.Rl[0][0], c0_v, ks * 16, lane);
          ldb_swz_x4<CH>(h4, h5, h6, h7, &sm.vr.Rh[0][0], c0_v + 16, ks * 16, lane);
          ldb_swz_x4<CH>(l4, l5, l6, l7, &sm.u.p4.Rl[0][0], c0_v + 16, ks * 16, lane);
          mma(uc[0], th, h0, h1); mma(uc[1], th, h2, h3);
          mma(uc[0], th, l0, l1); mma(uc[1], th, l2, l3);
          mma(uc[0], tl, h0, h1); mma(uc[1], tl, h2, h3);
          mma(uc[2], th, h4, h5); mma(uc[3], th, h6, h7);
          mma(uc[2], th, l4, l5); mma(uc[3], th, l6, l7);
          mma(uc[2], tl, h4, h5); mma(uc[3], tl, h6, h7);
        }
      }
      __syncthreads();
      const int is_odd = grp & 1, i_even_base = r0 + (grp & ~1);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int c_mine = c0_v + nt * 8 + 2 * q + is_odd;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float u0 = uc[nt][2 * h + 0], u1 = uc[nt][2 * h + 1];
          const float p0 = __shfl_xor_sync(0xFFFFFFFFu, u0, 4), p1 = __shfl_xor_sync(0xFFFFFFFFu, u1, 4);
          bf16 h_lo, l_lo, h_hi, l_hi;
          split(is_odd ? p1 : u0, h_lo, l_lo); split(is_odd ? u1 : p0, h_hi, l_hi);
          const int off = swz(c_mine, i_even_base + 8 * h);
          *reinterpret_cast<uint32_t*>(&sm.vr.Rh[c_mine][off]) = pack2(h_lo, h_hi);
          *reinterpret_cast<uint32_t*>(&sm.u.p4.Rl[c_mine][off]) = pack2(l_lo, l_hi);
        }
      }
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int c_even = c0_k + nt * 8 + 2 * q;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int i = r0 + grp + 8 * h;
          const __nv_bfloat162 p = __floats2bfloat162_rn(pk[nt][2 * h + 0], pk[nt][2 * h + 1]);
          *reinterpret_cast<uint32_t*>(&sm.u.p4.tri.t.Th[i][swz(i, c_even)]) = *reinterpret_cast<const uint32_t*>(&p);
        }
      }
      __syncthreads();
      if (r0 < ce) {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          if (ks >= live) break;
          uint32_t ph[4], h0, h1, h2, h3, h4, h5, h6, h7;
          lda_swz<CH>(ph, &sm.u.p4.tri.t.Th[0][0], r0, ks * 16, lane);
          ldb_swz_x4<CH>(h0, h1, h2, h3, &sm.vr.Rh[0][0], c0_v, ks * 16, lane);
          ldb_swz_x4<CH>(h4, h5, h6, h7, &sm.vr.Rh[0][0], c0_v + 16, ks * 16, lane);
          mma(o1[0], ph, h0, h1); mma(o1[1], ph, h2, h3);
          mma(o1[2], ph, h4, h5); mma(o1[3], ph, h6, h7);
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int i = r0 + grp + 8 * h, c = c0_v + nt * 8 + 2 * q;
            if (i < ce) {
              const __nv_bfloat162 val = __floats2bfloat162_rn(o1[nt][2 * h] * inv_sqrt_d,
                                                               o1[nt][2 * h + 1] * inv_sqrt_d);
              *reinterpret_cast<__nv_bfloat162*>(&sm.u.p4.O[i][swz(i, c)]) = val;
            }
          }
      }
      __syncthreads();
      stage_64x128_hm_i8(&sm.u.p4.tri.Zs[0][0], zg_q, zg_s, cs, ce, tid);
      if (cen > 0) stage_64x128_swz(&sm.u.p4.Qs_live[0][0], qg_raw, 128u, cn, cen, tid);
      asm volatile("cp.async.commit_group;\n" ::);

      const float elast = sm.egc[ce - 1];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) S[nt][e] *= elast;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        if (ks >= live) break;
        uint32_t ah[4], al[4], raw_k[4];
        ldk_trans_x4(raw_k, &sm.Ks[0][0], 16 * wk, ks * 16, lane);
        const float d00 = sm.dec[ks * 16 + 2 * q], d01 = sm.dec[ks * 16 + 2 * q + 1];
        const float d10 = sm.dec[ks * 16 + 8 + 2 * q], d11 = sm.dec[ks * 16 + 8 + 2 * q + 1];
#pragma unroll
        for (int f = 0; f < 4; ++f) {
          const float2 kv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_k[f]));
          bf16 h0, l0, h1, l1;
          split(kv.x * ((f & 2) ? d10 : d00), h0, l0);
          split(kv.y * ((f & 2) ? d11 : d01), h1, l1);
          ah[f] = pack2(h0, h1); al[f] = pack2(l0, l1);
        }
        uint32_t h0, h1, h2, h3, l0, l1, l2, l3;
        ldb_swz_x4<CH>(h0, h1, h2, h3, &sm.vr.Rh[0][0], 64 * wv, ks * 16, lane);
        ldb_swz_x4<CH>(l0, l1, l2, l3, &sm.u.p4.Rl[0][0], 64 * wv, ks * 16, lane);
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          uint32_t nh0, nh1, nh2, nh3, nl0, nl1, nl2, nl3;
          if (np + 1 < 4) {
            ldb_swz_x4<CH>(nh0, nh1, nh2, nh3, &sm.vr.Rh[0][0], 64 * wv + (np + 1) * 16, ks * 16, lane);
            ldb_swz_x4<CH>(nl0, nl1, nl2, nl3, &sm.u.p4.Rl[0][0], 64 * wv + (np + 1) * 16, ks * 16, lane);
          }
          mma(S[2 * np], ah, h0, h1); mma(S[2 * np + 1], ah, h2, h3);
          mma(S[2 * np], ah, l0, l1); mma(S[2 * np + 1], ah, l2, l3);
          mma(S[2 * np], al, h0, h1); mma(S[2 * np + 1], al, h2, h3);
          h0 = nh0; h1 = nh1; h2 = nh2; h3 = nh3;
          l0 = nl0; l1 = nl1; l2 = nl2; l3 = nl3;
        }
      }

      const float inv_g6 = inv_g_a * (1.0f / 6.0f), g_a = rcp_fast(inv_g_a);
      asm volatile("cp.async.wait_all;\n" ::);
      __syncthreads();
      if (cen > 0) {
        stage_64x128_swz(&sm.Ks[0][0], kg_raw, 128u, cn, cen, tid);
        stage_64x128_swz(&sm.vr.Vs[0][0], vg_raw, 128u, cn, cen, tid);
        asm volatile("cp.async.commit_group;\n" ::);
      }
      const uint2 nw2 = __ldg(reinterpret_cast<const uint2*>(norm_w + lane * 4));
      const float2 nw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nw2.x));
      const float2 nw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nw2.y));
      const float nw[4] = {nw0.x, nw0.y, nw1.x, nw1.y};
      const signed char* szq = reinterpret_cast<const signed char*>(&sm.u.p4.tri.Zs[0][0]);
      const __half* szs = reinterpret_cast<const __half*>(
          reinterpret_cast<const unsigned char*>(&sm.u.p4.tri.Zs[0][0]) + 8192);
      constexpr unsigned int kPad = 256u;
#pragma unroll
      for (int ti = 0; ti < 4; ++ti) {
        const int t = warp * 4 + ti;
        if (t >= ce) break;
        const unsigned int r_abs = cs + static_cast<unsigned int>(t);
        const int col = swz(t, lane * 4);
        const uint2 xv = *reinterpret_cast<const uint2*>(&sm.u.p4.O[t][col]);
        const uint32_t zq4 = *reinterpret_cast<const uint32_t*>(szq + t * 128 + lane * 4);
        const float zs = __half2float(szs[t * 8 + (lane >> 2)]);
        const signed char* zb = reinterpret_cast<const signed char*>(&zq4);
        const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
        const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
        const float z0x = static_cast<float>(zb[0]) * zs, z0y = static_cast<float>(zb[1]) * zs;
        const float z1x = static_cast<float>(zb[2]) * zs, z1y = static_cast<float>(zb[3]) * zs;
        float sq = x0.x * x0.x + x0.y * x0.y + x1.x * x1.x + x1.y * x1.y;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
        const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + norm_eps);
        float e0, e1, e2, e3, rs0, rs1, rs2, rs3;
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e0) : "f"(__fmul_rn(-z0x, kLog2E)));
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e1) : "f"(__fmul_rn(-z0y, kLog2E)));
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e2) : "f"(__fmul_rn(-z1x, kLog2E)));
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e3) : "f"(__fmul_rn(-z1y, kLog2E)));
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rs0) : "f"(__fadd_rn(1.0f, e0)));
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rs1) : "f"(__fadd_rn(1.0f, e1)));
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rs2) : "f"(__fadd_rn(1.0f, e2)));
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rs3) : "f"(__fadd_rn(1.0f, e3)));
        const float y0 = x0.x * inv_rms * nw[0] * (z0x * rs0);
        const float y1 = x0.y * inv_rms * nw[1] * (z0y * rs1);
        const float y2 = x1.x * inv_rms * nw[2] * (z1x * rs2);
        const float y3 = x1.y * inv_rms * nw[3] * (z1y * rs3);
        float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        float f8_val;
        const unsigned int s0 = f32_to_e4m3_fast(amax * inv_g6, f8_val);
        const float dec = __fmul_rn(f8_val, g_a);
        const float inv = (dec > 0.0f) ? rcp_fast(dec) : 0.0f;
        unsigned int b0, b1;
        asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
            : "=r"(b0)
            : "f"(__fmul_rn(y0, inv)), "f"(__fmul_rn(y1, inv)));
        asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
            : "=r"(b1)
            : "f"(__fmul_rn(y2, inv)), "f"(__fmul_rn(y3, inv)));
        const uint32_t p16 = b0 | (b1 << 8);
        const uint32_t peer = __shfl_xor_sync(0xFFFFFFFFu, p16, 1);
        const uint32_t p32 = p16 | (peer << 16);
        const uint32_t p32_hi = __shfl_xor_sync(0xFFFFFFFFu, p32, 2);
        if ((lane & 3u) == 0u) {
          void* dst = reinterpret_cast<uint2*>(
                          out_fp4_opt + static_cast<size_t>(r_abs) * 2048u + vh * 64u) +
                      (lane >> 2);
          asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};"
                       :: "l"(dst), "r"(p32), "r"(p32_hi));
        }
        const unsigned int s1 = __shfl_down_sync(0xFFFFFFFFu, s0, 4);
        const unsigned int s2 = __shfl_down_sync(0xFFFFFFFFu, s0, 8);
        const unsigned int s3 = __shfl_down_sync(0xFFFFFFFFu, s0, 12);
        if ((lane & 15u) == 0u) {
          const unsigned int kb = static_cast<unsigned int>(vh) * 8u + (lane >> 2);
          const uint32_t sw = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
          void* sdst = out_sf_swz_opt + sf_swz_off(r_abs, kb, kPad);
          asm volatile("st.global.wb.u32 [%0], %1;" :: "l"(sdst), "r"(sw));
        }
      }
    }
    __syncthreads();
    stage_state_hi_x2(S, &sm.u.st.Sbuf[0][0], wk, wv, grp, q);
  }

  if (m_pad > seq_len) {
    constexpr unsigned int kPad = 256u;
    const unsigned int pad_rows = m_pad - seq_len;
    for (unsigned int i = tid; i < pad_rows * 2u; i += 512u) {
      const unsigned int r_abs = seq_len + (i >> 1);
      const unsigned int kb = static_cast<unsigned int>(vh) * 8u + (i & 1u) * 4u;
      *reinterpret_cast<uint32_t*>(out_sf_swz_opt + sf_swz_off(r_abs, kb, kPad)) = 0u;
    }
  }

  bf16* H = static_cast<bf16*>(h_state_void) + static_cast<size_t>(vh) * KD * VD;
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      H[(16 * wk + erow(e, grp)) * VD + 64 * wv + nt * 8 + ecol(e, q)] =
          __float2bfloat16_rn(S[nt][e]);
    }
  }
}

}  // namespace gdn_dv128

extern "C" __global__ void __launch_bounds__(512, 1)
gdn_chunk_tc_dv128_megafused_bf16h_hm_zi8(
    void* __restrict__ h_state_void, const float* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ qkv_hm_bf16, const signed char* __restrict__ z_q,
    const __half* __restrict__ z_sc, const __nv_bfloat16* __restrict__ conv_w,
    const float* __restrict__ gate, const float* __restrict__ beta,
    const __nv_bfloat16* __restrict__ norm_w, uint8_t* __restrict__ out_fp4_opt,
    uint8_t* __restrict__ out_sf_swz_opt, unsigned int seq_len, unsigned int m_pad,
    unsigned int num_k_heads, unsigned int num_v_heads, unsigned int gb_stride, float norm_eps,
    float inv_g_a) {
  gdn_dv128::gdn_dv128_megafused_hm_zi8_impl(
      h_state_void, conv_state, qkv_hm_bf16, z_q, z_sc, conv_w, gate, beta, norm_w, out_fp4_opt,
      out_sf_swz_opt, seq_len, m_pad, num_k_heads, num_v_heads, gb_stride, norm_eps, inv_g_a);
}

extern "C" __global__ void __launch_bounds__(512, 1)
gdn_chunk_tc_dv128_megafused_bf16h_hm_i8(
    void* __restrict__ h_state_void, const float* __restrict__ conv_state,
    const signed char* __restrict__ qkvz_q, const __half* __restrict__ qkvz_sc,
    const __nv_bfloat16* __restrict__ conv_w, const float* __restrict__ gate,
    const float* __restrict__ beta, const __nv_bfloat16* __restrict__ norm_w,
    uint8_t* __restrict__ out_fp4_opt, uint8_t* __restrict__ out_sf_swz_opt,
    unsigned int seq_len, unsigned int m_pad, unsigned int num_k_heads, unsigned int num_v_heads,
    unsigned int gb_stride, float norm_eps, float inv_g_a) {
  gdn_dv128::gdn_dv128_megafused_hm_i8_impl(
      h_state_void, conv_state, qkvz_q, qkvz_sc, conv_w, gate, beta, norm_w, out_fp4_opt,
      out_sf_swz_opt, seq_len, m_pad, num_k_heads, num_v_heads, gb_stride, norm_eps, inv_g_a);
}

#define GDN_DV128_ARGS \
  void* __restrict__ h_state_void, const float* __restrict__ conv_state, \
  const __nv_bfloat16* __restrict__ qkvz_in, const __nv_bfloat16* __restrict__ conv_w, \
  const float* __restrict__ gate, const float* __restrict__ beta, \
  const __nv_bfloat16* __restrict__ norm_w, __nv_bfloat16* __restrict__ out_bf16_opt, \
  uint8_t* __restrict__ out_fp4_opt, uint8_t* __restrict__ out_sf_swz_opt, unsigned int seq_len, \
  unsigned int m_pad, unsigned int num_k_heads, unsigned int num_v_heads, \
  unsigned int qkvz_stride, unsigned int gb_stride, float norm_eps, float inv_g_a, \
  void* __restrict__ ckpt_h_opt, unsigned int ckpt_len

extern "C" __global__ void __launch_bounds__(512, 1)
gdn_chunk_tc_dv128_megafused_bf16h(GDN_DV128_ARGS) {
  gdn_dv128::gdn_dv128_megafused_impl<true, true, 0, false>(
      h_state_void, conv_state, qkvz_in, conv_w, gate, beta, norm_w, out_bf16_opt, out_fp4_opt,
      out_sf_swz_opt, seq_len, m_pad, num_k_heads, num_v_heads, qkvz_stride, gb_stride, norm_eps,
      inv_g_a, ckpt_h_opt, ckpt_len);
}
extern "C" __global__ void __launch_bounds__(512, 1)
gdn_chunk_tc_dv128_megafused_bf16h_hm_bf16(GDN_DV128_ARGS) {
  gdn_dv128::gdn_dv128_megafused_impl<true, true, 0, true>(
      h_state_void, conv_state, qkvz_in, conv_w, gate, beta, norm_w, out_bf16_opt, out_fp4_opt,
      out_sf_swz_opt, seq_len, m_pad, num_k_heads, num_v_heads, 128u, gb_stride, norm_eps, inv_g_a, ckpt_h_opt, ckpt_len);
}
extern "C" __global__ void __launch_bounds__(512, 1)
gdn_chunk_tc_dv128_megafused_f32h(GDN_DV128_ARGS) {
  gdn_dv128::gdn_dv128_megafused_impl<false, true, 0>(
      h_state_void, conv_state, qkvz_in, conv_w, gate, beta, norm_w, out_bf16_opt, out_fp4_opt,
      out_sf_swz_opt, seq_len, m_pad, num_k_heads, num_v_heads, qkvz_stride, gb_stride, norm_eps,
      inv_g_a, ckpt_h_opt, ckpt_len);
}
extern "C" __global__ void __launch_bounds__(512, 1)
gdn_chunk_tc_dv128_megafused_bf16h_uc(GDN_DV128_ARGS) {
  gdn_dv128::gdn_dv128_megafused_impl<true, true, 1>(
      h_state_void, conv_state, qkvz_in, conv_w, gate, beta, norm_w, out_bf16_opt, out_fp4_opt,
      out_sf_swz_opt, seq_len, m_pad, num_k_heads, num_v_heads, qkvz_stride, gb_stride, norm_eps,
      inv_g_a, ckpt_h_opt, ckpt_len);
}
extern "C" __global__ void __launch_bounds__(512, 1)
gdn_chunk_tc_dv128_megafused_f32h_uc(GDN_DV128_ARGS) {
  gdn_dv128::gdn_dv128_megafused_impl<false, true, 1>(
      h_state_void, conv_state, qkvz_in, conv_w, gate, beta, norm_w, out_bf16_opt, out_fp4_opt,
      out_sf_swz_opt, seq_len, m_pad, num_k_heads, num_v_heads, qkvz_stride, gb_stride, norm_eps,
      inv_g_a, ckpt_h_opt, ckpt_len);
}
extern "C" __global__ void __launch_bounds__(512, 1)
gdn_chunk_tc_dv128_megafused_bf16h_fast(GDN_DV128_ARGS) {
  gdn_dv128::gdn_dv128_megafused_impl<true, true, 2>(
      h_state_void, conv_state, qkvz_in, conv_w, gate, beta, norm_w, out_bf16_opt, out_fp4_opt,
      out_sf_swz_opt, seq_len, m_pad, num_k_heads, num_v_heads, qkvz_stride, gb_stride, norm_eps,
      inv_g_a, ckpt_h_opt, ckpt_len);
}
extern "C" __global__ void __launch_bounds__(512, 1)
gdn_chunk_tc_dv128_megafused_f32h_fast(GDN_DV128_ARGS) {
  gdn_dv128::gdn_dv128_megafused_impl<false, true, 2>(
      h_state_void, conv_state, qkvz_in, conv_w, gate, beta, norm_w, out_bf16_opt, out_fp4_opt,
      out_sf_swz_opt, seq_len, m_pad, num_k_heads, num_v_heads, qkvz_stride, gb_stride, norm_eps,
      inv_g_a, ckpt_h_opt, ckpt_len);
}

extern "C" __global__ void __launch_bounds__(512, 1)
gdn_chunk_tc_dv128_megafused_bf16h_mx8(GDN_DV128_ARGS) {
  gdn_dv128::gdn_dv128_megafused_impl<true, true, 0, false, true>(
      h_state_void, conv_state, qkvz_in, conv_w, gate, beta, norm_w, out_bf16_opt, out_fp4_opt,
      out_sf_swz_opt, seq_len, m_pad, num_k_heads, num_v_heads, qkvz_stride, gb_stride, norm_eps,
      inv_g_a, ckpt_h_opt, ckpt_len);
}
extern "C" __global__ void __launch_bounds__(512, 1)
gdn_chunk_tc_dv128_megafused_bf16h_hm_bf16_mx8(GDN_DV128_ARGS) {
  gdn_dv128::gdn_dv128_megafused_impl<true, true, 0, true, true>(
      h_state_void, conv_state, qkvz_in, conv_w, gate, beta, norm_w, out_bf16_opt, out_fp4_opt,
      out_sf_swz_opt, seq_len, m_pad, num_k_heads, num_v_heads, 128u, gb_stride, norm_eps, inv_g_a, ckpt_h_opt, ckpt_len);
}
