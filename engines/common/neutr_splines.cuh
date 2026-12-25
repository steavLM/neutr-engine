// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// NeuTR piecewise-linear ReLU spline evaluator (O(1) FastSeg lookup + 16-channel telemetry)
// Shared between CUDA sm_80 kernels and CPU reference backend.
#pragma once

#include <math.h>
#include <stdint.h>
#include <string.h>

#include <algorithm>
#include <vector>

#include "strata_gpu_compat.cuh"

#ifdef STRATA_GPU
#ifdef STRATA_CUDA_ONLY
#include <cuda_runtime.h>
#endif
#define ST_HD __host__ __device__ __forceinline__
#else
#define ST_HD static inline
#endif

namespace strata {

enum SplineSlot : int32_t {
  TBL_RSQRT = 0,     // rsqrt27: [1e-6, 16384], 48 knots/oct
  TBL_SILU = 1,      // silu27 (uses hybrid sigmoid * x)
  TBL_SIGMOID = 2,   // hybrid sigmoid: [-36, 20]
  TBL_SOFTPLUS = 3,  // hybrid softplus_residual: max(x,0) + f(|x|)
  TBL_EXP_DECAY = 4, // exp27: [-20, 0]
  TBL_EXP_ATTN = 5,  // exp27: [-20, 0] (shared by attn softmax + MoE router softmax)
  TBL_RECIP = 6,     // reciprocal_softmax: [1, 128]
  TBL_COUNT = 7,
};

enum TelemetryChannel : int32_t {
  CH_RMS_HC = 0,
  CH_HC_SILU = 1,
  CH_HC_SIG_GATE = 2,
  CH_HC_SIG_INJECT = 3,
  CH_PLE_RMS = 4,
  CH_PLE_SQRT = 5,
  CH_PLE_SIG_GATE = 6,
  CH_PLE_SILU_CONV = 7,
  CH_GDN_L2_RSQRT = 8,
  CH_GDN_SILU_CONV = 9,
  CH_GDN_SIG_BETA_Z = 10,
  CH_GDN_SOFTPLUS_EXP = 11,
  CH_ATTN_RMS_QK = 12,
  CH_ATTN_SOFTMAX_GATE = 13,
  CH_MOE_ROUTER = 14,
  CH_MOE_MLP = 15,
  CH_COUNT = 16,
};

static constexpr int kFastHintBuckets = 2048;

struct alignas(16) FastSeg {
  float k0;
  float v0;
  float slope;
  float k1;
};

struct alignas(16) FastSplineMeta {
  float k_min;
  float k_max;
  float inv_bw;
  float v_first;
  float v_last;
  float li0;
  float ri_last;
  float g_ex_lo;
  float g_ex_hi;
  float g_tl_lo;
  float g_tl_hi;
  uint32_t u_min;
  float u_inv;
  int32_t is_log;
  int32_t seg_off;
  int32_t seg_cnt;
  int32_t hint_off;
  uint32_t gmask;
  int32_t pad0;
  int32_t pad1;
};

struct SplinePack {
  const float* data;      // [4, total_M]: knots, values, left_inv, right_inv
  const int64_t* offsets; // [TBL_COUNT + 1]
  const float* guards;    // [TBL_COUNT, 4]: ex_lo, ex_hi, tl_lo, tl_hi
  int64_t total_M;
};

struct FastSplineTables {
  const FastSplineMeta* meta; // [TBL_COUNT]
  const FastSeg* segs;
  const uint32_t* hints;
  const FastSeg* direct;      // [TBL_COUNT * kFastHintBuckets] 1-load self-certifying fast path!
  const void* bl_l1;          // [TBL_COUNT] prebuilt BranchlessL1SplineBuf (15.5 KiB/tbl, 0% warp div!)
  const void* flat_l1 = nullptr; // [TBL_COUNT] Wave 7F 1-round FlatBlL1SplineBuf (0-ULP exact, 1 L1/L2 round-trip!)
};

#ifdef STRATA_GPU
// Multi-TU opt-in: define STRATA_SPLINE_META_EXTERN in secondary .cu TUs and
// STRATA_SPLINE_META_DEFINE in exactly one .cu TU to share one c_spline_meta symbol.
// When neither macro is defined, defaults to single-TU definition (legacy behavior).
#if defined(STRATA_SPLINE_META_EXTERN) && defined(STRATA_SPLINE_META_DEFINE)
#  error "Define at most one of STRATA_SPLINE_META_EXTERN or STRATA_SPLINE_META_DEFINE."
#elif defined(STRATA_SPLINE_META_EXTERN)
extern __constant__ FastSplineMeta c_spline_meta[TBL_COUNT];
extern void upload_fast_spline_meta_const(const FastSplineMeta h_meta[TBL_COUNT]);
#elif defined(STRATA_SPLINE_META_DEFINE)
__constant__ FastSplineMeta c_spline_meta[TBL_COUNT];
void upload_fast_spline_meta_const(const FastSplineMeta h_meta[TBL_COUNT]);
void upload_fast_spline_meta_const(const FastSplineMeta h_meta[TBL_COUNT]) {
  cudaMemcpyToSymbol(c_spline_meta, h_meta, TBL_COUNT * sizeof(FastSplineMeta));
}
#else
__constant__ FastSplineMeta c_spline_meta[TBL_COUNT];
static inline void upload_fast_spline_meta_const(const FastSplineMeta h_meta[TBL_COUNT]) {
  cudaMemcpyToSymbol(c_spline_meta, h_meta, TBL_COUNT * sizeof(FastSplineMeta));
}
#endif
#endif

ST_HD bool st_isnan(float x) {
  uint32_t bits = 0;
  memcpy(&bits, &x, sizeof(bits));
  return ((bits & 0x7f800000u) == 0x7f800000u) && ((bits & 0x007fffffu) != 0u);
}

ST_HD bool st_isfinite(float x) {
  uint32_t bits = 0;
  memcpy(&bits, &x, sizeof(bits));
  return (bits & 0x7f800000u) != 0x7f800000u;
}

ST_HD uint32_t st_f2u(float x) {
  uint32_t u = 0;
  memcpy(&u, &x, sizeof(u));
  return u;
}

ST_HD float st_u2f(uint32_t u) {
  float x = 0.0f;
  memcpy(&x, &u, sizeof(x));
  return x;
}

// Compute exact IEEE-754 segment bounds [out_lo[b], out_hi[b]] for every linear bucket b in [0, nb)
// covering BOTH non-FMA (x - k_min) * inv_bw and FMA-contracted fmaf(x, inv_bw, -k_min * inv_bw).
// By monotonicity of FP32 arithmetic, this guarantees out_lo[b(x)] <= true_seg(x) <= out_hi[b(x)]
// for every finite FP32 x in (k_min, k_max).
static inline int compute_exact_linear_bucket_bounds(
    float k_min, float inv_bw, const FastSeg* base, int seg_cnt, int nb,
    std::vector<int>& out_lo, std::vector<int>& out_hi) {
  out_lo.assign(static_cast<size_t>(nb), seg_cnt);
  out_hi.assign(static_cast<size_t>(nb), -1);
  if (seg_cnt <= 0 || nb <= 0) return 0;
  const float neg_off = -k_min * inv_bw;
  auto clamp_b = [nb](int b) -> int {
    return (b < 0) ? 0 : ((b >= nb) ? (nb - 1) : b);
  };
  auto b_mul = [&](float xv) -> int {
    return clamp_b(static_cast<int>((xv - k_min) * inv_bw));
  };
  auto b_fma = [&](float xv) -> int {
    return clamp_b(static_cast<int>(fmaf(xv, inv_bw, neg_off)));
  };
  for (int s = 0; s < seg_cnt; ++s) {
    float x_start = (s == 0) ? std::nextafterf(k_min, 1e38f) : base[s].k0;
    float x_end = std::nextafterf(base[s].k1, -1e38f);
    if (x_start > base[s].k1) x_start = base[s].k0;
    if (x_end < x_start) x_end = x_start;
    const int b0 = std::min(b_mul(x_start), b_fma(x_start));
    const int b1 = std::max(b_mul(x_end), b_fma(x_end));
    for (int b = b0; b <= b1; ++b) {
      if (s < out_lo[static_cast<size_t>(b)]) out_lo[static_cast<size_t>(b)] = s;
      if (s > out_hi[static_cast<size_t>(b)]) out_hi[static_cast<size_t>(b)] = s;
    }
  }
  // Fill any empty bucket (only possible for degenerate M <= 1 or huge inv_bw) from nearest neighbor.
  int last_s = 0;
  for (int b = 0; b < nb; ++b) {
    if (out_hi[static_cast<size_t>(b)] < 0) {
      out_lo[static_cast<size_t>(b)] = last_s;
      out_hi[static_cast<size_t>(b)] = last_s;
    } else {
      last_s = out_hi[static_cast<size_t>(b)];
    }
  }
  int max_sp = 0;
  for (int b = 0; b < nb; ++b) {
    const int sp = out_hi[static_cast<size_t>(b)] - out_lo[static_cast<size_t>(b)];
    if (sp > max_sp) max_sp = sp;
  }
  return max_sp;
}

ST_HD float ref_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
ST_HD float ref_silu(float x) { return x * ref_sigmoid(x); }
ST_HD float ref_softplus(float x) {
  return (x > 0.0f) ? (x + log1pf(expf(-x))) : log1pf(expf(x));
}

static inline void build_fast_splines(const SplinePack& pack,
                                      FastSplineMeta out_meta[TBL_COUNT],
                                      std::vector<FastSeg>& out_segs,
                                      std::vector<uint32_t>& out_hints,
                                      std::vector<FastSeg>& out_direct) {
  out_segs.clear();
  out_hints.clear();
  out_direct.clear();
  out_direct.reserve(static_cast<size_t>(TBL_COUNT) * kFastHintBuckets);
  for (int t = 0; t < TBL_COUNT; ++t) {
    const int off = static_cast<int>(pack.offsets[t]);
    const int M = static_cast<int>(pack.offsets[t + 1] - off);
    const float* kt = pack.data + 0 * pack.total_M + off;
    const float* vt = pack.data + 1 * pack.total_M + off;
    const float* lt = pack.data + 2 * pack.total_M + off;
    const float* rt = pack.data + 3 * pack.total_M + off;
    const float* gd = pack.guards + t * 4;

    FastSplineMeta meta{};
    meta.k_min = kt[0];
    meta.k_max = kt[M - 1];
    meta.v_first = vt[0];
    meta.v_last = vt[M - 1];
    meta.li0 = lt[0];
    meta.ri_last = rt[M - 1];
    meta.g_ex_lo = gd[0];
    meta.g_ex_hi = gd[1];
    meta.g_tl_lo = gd[2];
    meta.g_tl_hi = gd[3];
    const bool track_tail = []() {
      const char* ev = getenv("STRATA_TRACK_TAIL");
      return (ev && atoi(ev) != 0);
    }();
    meta.gmask = (st_isfinite(gd[0]) ? 1u : 0u) |
                 (st_isfinite(gd[1]) ? 2u : 0u) |
                 ((track_tail && st_isfinite(gd[2])) ? 4u : 0u) |
                 ((track_tail && st_isfinite(gd[3])) ? 8u : 0u);

    // Deduplicate identical tables (e.g. SILU == SIGMOID, EXP_DECAY == EXP_ATTN) by bit-exact
    // comparison of knots/values/left_inv/right_inv; each slot retains its own guard metadata.
    int alias_p = -1;
    const size_t nbytes = static_cast<size_t>(M) * sizeof(float);
    for (int p = 0; p < t; ++p) {
      const int poff = static_cast<int>(pack.offsets[p]);
      const int pM = static_cast<int>(pack.offsets[p + 1] - poff);
      if (pM != M) continue;
      const float* pkt = pack.data + 0 * pack.total_M + poff;
      const float* pvt = pack.data + 1 * pack.total_M + poff;
      const float* plt = pack.data + 2 * pack.total_M + poff;
      const float* prt = pack.data + 3 * pack.total_M + poff;
      if (memcmp(kt, pkt, nbytes) == 0 && memcmp(vt, pvt, nbytes) == 0 &&
          memcmp(lt, plt, nbytes) == 0 && memcmp(rt, prt, nbytes) == 0) {
        alias_p = p;
        break;
      }
    }
    if (alias_p >= 0) {
      const FastSplineMeta& pm = out_meta[alias_p];
      meta.inv_bw = pm.inv_bw;
      meta.u_min = pm.u_min;
      meta.u_inv = pm.u_inv;
      meta.is_log = pm.is_log;
      meta.seg_off = pm.seg_off;
      meta.seg_cnt = pm.seg_cnt;
      meta.hint_off = pm.hint_off;
      meta.pad0 = pm.pad0;
      const bool ex_lo_safe = !(meta.gmask & 1u) || (meta.g_ex_lo <= meta.k_min);
      const bool ex_hi_safe = !(meta.gmask & 2u) || (meta.g_ex_hi >= meta.k_max);
      const bool tl_lo_safe = !(meta.gmask & 4u) || (meta.g_tl_lo <= meta.k_min);
      const bool tl_hi_safe = !(meta.gmask & 8u) || (meta.g_tl_hi >= meta.k_max);
      meta.pad1 = (ex_lo_safe && ex_hi_safe && tl_lo_safe && tl_hi_safe) ? 1 : 0;
      out_meta[t] = meta;
      continue;
    }

    meta.seg_off = static_cast<int32_t>(out_segs.size());
    meta.seg_cnt = std::max(1, M - 1);
    meta.hint_off = static_cast<int32_t>(out_hints.size());

    for (int i = 0; i < M - 1; ++i) {
      FastSeg sg;
      sg.k0 = kt[i];
      sg.v0 = vt[i];
      sg.slope = (vt[i + 1] - vt[i]) * rt[i];
      sg.k1 = kt[i + 1];
      out_segs.push_back(sg);
    }
    if (M <= 1) {
      out_segs.push_back(FastSeg{kt[0], vt[0], 0.0f, kt[0]});
    }

    const bool use_log = (meta.k_min > 0.0f && meta.k_max > 100.0f * meta.k_min);
    meta.is_log = use_log ? 1 : 0;
    const uint32_t u_min = st_f2u(meta.k_min);
    const uint32_t u_max = st_f2u(meta.k_max);
    meta.u_min = u_min;
    meta.u_inv = (u_max > u_min)
                     ? (static_cast<float>(kFastHintBuckets) / static_cast<float>(u_max - u_min))
                     : 0.0f;
    float inv_bw = (meta.k_max > meta.k_min)
                       ? static_cast<float>(static_cast<double>(kFastHintBuckets) /
                                            (static_cast<double>(meta.k_max) - static_cast<double>(meta.k_min)))
                       : 0.0f;
    if (inv_bw > 0.0f &&
        static_cast<double>(inv_bw) * (static_cast<double>(meta.k_max) - static_cast<double>(meta.k_min)) >
            static_cast<double>(kFastHintBuckets)) {
      inv_bw = std::nextafterf(inv_bw, 0.0f);
    }
    meta.inv_bw = inv_bw;

    auto find_seg = [&](float xv) -> int {
      if (xv <= kt[0]) return 0;
      if (xv >= kt[M - 1]) return std::max(0, M - 2);
      int lo = 0, hi = M - 1;
      while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (kt[mid] <= xv) lo = mid;
        else hi = mid;
      }
      return std::min(lo, std::max(0, M - 2));
    };

    int max_span = 0;
    if (!use_log && M > 1) {
      std::vector<int> blo, bhi;
      max_span = compute_exact_linear_bucket_bounds(
          meta.k_min, meta.inv_bw, out_segs.data() + meta.seg_off, meta.seg_cnt, kFastHintBuckets, blo, bhi);
      for (int b = 0; b < kFastHintBuckets; ++b) {
        const int lo = blo[static_cast<size_t>(b)];
        const int hi = bhi[static_cast<size_t>(b)];
        out_hints.push_back(static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16));
        out_direct.push_back(out_segs[static_cast<size_t>(meta.seg_off + lo)]);
      }
    } else {
      for (int b = 0; b < kFastHintBuckets; ++b) {
        float x_lo, x_hi;
        if (use_log) {
          const double span = static_cast<double>(u_max - u_min);
          const uint32_t ul = u_min + static_cast<uint32_t>(floor(span * static_cast<double>(b) / kFastHintBuckets));
          const uint32_t uh = u_min + static_cast<uint32_t>(ceil(span * static_cast<double>(b + 1) / kFastHintBuckets));
          const uint32_t uh_c = std::min(uh, u_max);
          memcpy(&x_lo, &ul, sizeof(x_lo));
          memcpy(&x_hi, &uh_c, sizeof(x_hi));
        } else {
          x_lo = meta.k_min;
          x_hi = meta.k_max;
        }
        const int lo = find_seg(x_lo);
        const int hi = find_seg(x_hi);
        if (hi - lo > max_span) max_span = hi - lo;
        out_hints.push_back(static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16));
        out_direct.push_back(out_segs[static_cast<size_t>(meta.seg_off + lo)]);
      }
    }
    // Store max_hint_span in pad0 and no_in_dom_guards in pad1 (ABI-identical FastSplineMeta!)
    meta.pad0 = max_span;
    const bool ex_lo_safe = !(meta.gmask & 1u) || (meta.g_ex_lo <= meta.k_min);
    const bool ex_hi_safe = !(meta.gmask & 2u) || (meta.g_ex_hi >= meta.k_max);
    const bool tl_lo_safe = !(meta.gmask & 4u) || (meta.g_tl_lo <= meta.k_min);
    const bool tl_hi_safe = !(meta.gmask & 8u) || (meta.g_tl_hi >= meta.k_max);
    meta.pad1 = (ex_lo_safe && ex_hi_safe && tl_lo_safe && tl_hi_safe) ? 1 : 0;
    out_meta[t] = meta;
  }
}

ST_HD float eval_fast_hat(float x, const FastSplineMeta& meta,
                          const FastSeg* __restrict__ segs,
                          const uint32_t* __restrict__ hints,
                          const FastSeg* __restrict__ direct) {
  if (st_isnan(x)) return x;
  if (x <= meta.k_min) {
    if (meta.li0 == 0.0f) return meta.v_first;
    const float h0 = fmaxf(1.0f - fmaxf((meta.k_min - x) * meta.li0, 0.0f), 0.0f);
    return h0 * meta.v_first;
  }
  if (x >= meta.k_max) {
    if (meta.ri_last == 0.0f) return meta.v_last;
    const float h_last = fmaxf(1.0f - fmaxf((x - meta.k_max) * meta.ri_last, 0.0f), 0.0f);
    return h_last * meta.v_last;
  }
  int b;
  if (meta.is_log) {
    const uint32_t u = st_f2u(x);
    b = static_cast<int>(static_cast<float>(u - meta.u_min) * meta.u_inv);
  } else {
    b = static_cast<int>((x - meta.k_min) * meta.inv_bw);
  }
  if (b < 0) b = 0;
  if (b >= kFastHintBuckets) b = kFastHintBuckets - 1;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  if (direct != nullptr) {
    const float4 d4 = __ldg(reinterpret_cast<const float4*>(direct + meta.hint_off + b));
    if (x >= d4.x && x < d4.w) {
      return fmaf(x - d4.x, d4.z, d4.y);
    }
    if (meta.pad0 >= 1 && meta.pad0 <= 2) {
      const uint32_t packed = __ldg(hints + meta.hint_off + b);
      int lo = static_cast<int>(packed & 0xFFFFu);
      const int hi = static_cast<int>(packed >> 16);
      const FastSeg* base = segs + meta.seg_off;
      if (x < d4.x && lo > 0) {
        const float4 sg4 = __ldg(reinterpret_cast<const float4*>(base + lo - 1));
        return fmaf(x - sg4.x, sg4.z, sg4.y);
      }
      if (x >= d4.w && lo < hi) {
        ++lo;
        float4 sg4 = __ldg(reinterpret_cast<const float4*>(base + lo));
        if (__builtin_expect(x >= sg4.w && lo + 1 < meta.seg_cnt, 0)) {
          sg4 = __ldg(reinterpret_cast<const float4*>(base + lo + 1));
        }
        return fmaf(x - sg4.x, sg4.z, sg4.y);
      }
      return fmaf(x - d4.x, d4.z, d4.y);
    }
  }
  const uint32_t packed = __ldg(hints + meta.hint_off + b);
#else
  (void)direct;
  const uint32_t packed = hints[meta.hint_off + b];
#endif
  int lo = static_cast<int>(packed & 0xFFFFu);
  int hi = static_cast<int>(packed >> 16);
  const FastSeg* base = segs + meta.seg_off;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  if (lo == hi) {
    float4 sg4 = __ldg(reinterpret_cast<const float4*>(base + lo));
    if (x < sg4.x && lo > 0) {
      sg4 = __ldg(reinterpret_cast<const float4*>(base + lo - 1));
    } else if (x >= sg4.w && lo + 1 < meta.seg_cnt) {
      sg4 = __ldg(reinterpret_cast<const float4*>(base + lo + 1));
    }
    return fmaf(x - sg4.x, sg4.z, sg4.y);
  }
  if (hi - lo <= 4) {
    while (lo < hi && x >= __ldg(&base[lo].k1)) ++lo;
  } else {
    while (lo < hi) {
      const int mid = (lo + hi) >> 1;
      if (x >= __ldg(&base[mid].k1)) lo = mid + 1;
      else hi = mid;
    }
  }
  float4 sg4 = __ldg(reinterpret_cast<const float4*>(base + lo));
  if (x < sg4.x && lo > 0) sg4 = __ldg(reinterpret_cast<const float4*>(base + lo - 1));
  else if (x >= sg4.w && lo + 1 < meta.seg_cnt) sg4 = __ldg(reinterpret_cast<const float4*>(base + lo + 1));
  return fmaf(x - sg4.x, sg4.z, sg4.y);
#else
  if (lo > 0) --lo;
  if (hi + 1 < meta.seg_cnt) ++hi;
  if (hi - lo <= 4) {
    while (lo < hi && x >= base[lo].k1) ++lo;
  } else {
    while (lo < hi) {
      const int mid = (lo + hi) >> 1;
      if (x >= base[mid].k1) lo = mid + 1;
      else hi = mid;
    }
  }
  const FastSeg& sg = base[lo];
  return fmaf(x - sg.k0, sg.slope, sg.v0);
#endif
}

// mode: 0 = direct spline, 1 = x * spline(x) (SiLU), 2 = max(x,0) + spline(|x|) (Softplus)
ST_HD float eval_fast_tbl(const FastSplineTables& tbl, int tbl_idx, int mode, float x,
                          float* ex_acc, float* tl_acc) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  const FastSplineMeta& meta = c_spline_meta[tbl_idx];
#else
  const FastSplineMeta& meta = tbl.meta[tbl_idx];
#endif
  float y;
  if (mode == 1) {
    y = x * eval_fast_hat(x, meta, tbl.segs, tbl.hints, tbl.direct);
  } else if (mode == 2) {
    y = fmaxf(x, 0.0f) + eval_fast_hat(fabsf(x), meta, tbl.segs, tbl.hints, tbl.direct);
  } else {
    y = eval_fast_hat(x, meta, tbl.segs, tbl.hints, tbl.direct);
  }
  if (__builtin_expect(!(meta.pad1 && mode != 2 && x > meta.k_min && x < meta.k_max), 0)) {
    if (ex_acc) {
      if (st_isnan(x)) {
        *ex_acc += 1.0f;
      } else {
        float e = 0.0f;
        if (meta.gmask & 1u) e += fmaxf(meta.g_ex_lo - x, 0.0f);
        if (meta.gmask & 2u) e += fmaxf(x - meta.g_ex_hi, 0.0f);
        *ex_acc += e;
      }
    }
    if (tl_acc && !st_isnan(x)) {
      float t = 0.0f;
      if (meta.gmask & 4u) t += fmaxf(meta.g_tl_lo - x, 0.0f);
      if (meta.gmask & 8u) t += fmaxf(x - meta.g_tl_hi, 0.0f);
      *tl_acc += t;
    }
  }
  return y;
}

// Handles arbitrary softmax denominator den in [1, ctx] via NeuTR smooth scale folding.
ST_HD float eval_fast_softmax_recip(const FastSplineTables& tbl, float den, int64_t ctx,
                                    float* ex_acc, float* tl_acc) {
  float normalized = den;
  float total_scale = 1.0f;
  if (ctx > 128) {
    int64_t maximum = ctx;
    while (maximum > 128) {
      int64_t factor = (maximum + 127) / 128;
      if (factor > 64) factor = 64;
      const float offset = normalized - 128.0f;
      const float gate = 1.0f - fmaxf(1.0f - fmaxf(offset, 0.0f), 0.0f);
      const float scale = 1.0f - (1.0f - 1.0f / static_cast<float>(factor)) * gate;
      normalized *= scale;
      total_scale *= scale;
      maximum = (maximum + factor - 1) / factor;
      if (maximum < 128) maximum = 128;
    }
    if (ex_acc) {
      *ex_acc += fmaxf(1.0f - den, 0.0f) + fmaxf(den - static_cast<float>(ctx), 0.0f);
    }
  }
  const float recip = eval_fast_tbl(tbl, TBL_RECIP, 0, normalized, ex_acc, tl_acc);
  return recip * total_scale;
}

ST_HD float eval_rsqrt(int is_neutr, const FastSplineTables& tbl, float x,
                       float* ex_acc, float* tl_acc) {
  if (!is_neutr) return 1.0f / sqrtf(x);
  return eval_fast_tbl(tbl, TBL_RSQRT, 0, x, ex_acc, tl_acc);
}

ST_HD float eval_sigmoid(int is_neutr, const FastSplineTables& tbl, float x,
                         float* ex_acc, float* tl_acc) {
  if (!is_neutr) return ref_sigmoid(x);
  return eval_fast_tbl(tbl, TBL_SIGMOID, 0, x, ex_acc, tl_acc);
}

ST_HD float eval_silu(int is_neutr, const FastSplineTables& tbl, float x,
                      float* ex_acc, float* tl_acc) {
  if (!is_neutr) return ref_silu(x);
  return eval_fast_tbl(tbl, TBL_SILU, 1, x, ex_acc, tl_acc);
}

ST_HD float eval_softplus(int is_neutr, const FastSplineTables& tbl, float x,
                          float* ex_acc, float* tl_acc) {
  if (!is_neutr) return ref_softplus(x);
  return eval_fast_tbl(tbl, TBL_SOFTPLUS, 2, x, ex_acc, tl_acc);
}

ST_HD float eval_exp_neg(int is_neutr, const FastSplineTables& tbl, int slot, float x,
                         float* ex_acc, float* tl_acc) {
  if (!is_neutr) return expf(x);
  return eval_fast_tbl(tbl, slot, 0, x, ex_acc, tl_acc);
}

#ifdef STRATA_GPU

// V11 0-ULP Bit-Exact SMEM Spline Evaluator (13.5 KB FastSmemSplineBuf -> 0 global __ldg loads in FlashPrefill/SwiGLU!)
static constexpr int kStrataSmemSplineMaxSegs = 608;

struct alignas(16) FastSmemSplineBuf {
  uint16_t lo[kFastHintBuckets];            // 4,096 B
  float4 seg[kStrataSmemSplineMaxSegs];     // 9,728 B: (k0, v0, slope, k1) -> single LDS.128 load!
};                                          // Total = 13,824 B (13.5 KB, unchanged)

struct FastSmemSplineRegs {
  float k_min, k_max, inv_bw, li0, ri_last, v_first, v_last;
  float g_ex_lo, g_ex_hi, g_tl_lo, g_tl_hi;
  uint32_t gmask;
  int32_t tbl_idx, l1_idx, seg_cnt, seg_off, hint_off;
  int32_t max_hint_span, fast_span_ok, no_in_dom_guards;
};

__device__ __forceinline__ FastSmemSplineRegs load_fast_smem_spline_regs(int tbl_idx) {
  const FastSplineMeta& m = c_spline_meta[tbl_idx];
  FastSmemSplineRegs r;
  r.k_min = m.k_min; r.k_max = m.k_max; r.inv_bw = m.inv_bw;
  r.li0 = m.li0; r.ri_last = m.ri_last; r.v_first = m.v_first; r.v_last = m.v_last;
  r.g_ex_lo = m.g_ex_lo; r.g_ex_hi = m.g_ex_hi; r.g_tl_lo = m.g_tl_lo; r.g_tl_hi = m.g_tl_hi;
  r.gmask = m.gmask; r.tbl_idx = tbl_idx; r.l1_idx = tbl_idx; r.seg_cnt = m.seg_cnt;
  r.seg_off = m.seg_off; r.hint_off = m.hint_off;
  // Alias duplicate L1/L2 cache slots (SILU -> SIGMOID, EXP_DECAY -> EXP_ATTN) when
  // build_fast_splines proved identical knots/values (shared seg_off & hint_off).
  // Canonical slots TBL_SIGMOID (2) and TBL_EXP_ATTN (5) stay live for direct indexers.
  if (tbl_idx == TBL_SILU) {
    const FastSplineMeta& cm = c_spline_meta[TBL_SIGMOID];
    if (cm.seg_off == m.seg_off && cm.hint_off == m.hint_off &&
        cm.seg_cnt == m.seg_cnt && cm.inv_bw == m.inv_bw && cm.pad1 != 0) {
      r.l1_idx = TBL_SIGMOID;
    }
  } else if (tbl_idx == TBL_EXP_DECAY) {
    const FastSplineMeta& cm = c_spline_meta[TBL_EXP_ATTN];
    if (cm.seg_off == m.seg_off && cm.hint_off == m.hint_off &&
        cm.seg_cnt == m.seg_cnt && cm.inv_bw == m.inv_bw && cm.pad1 != 0) {
      r.l1_idx = TBL_EXP_ATTN;
    }
  }
  r.max_hint_span = m.pad0;
  r.no_in_dom_guards = m.pad1;
  r.fast_span_ok = (m.is_log == 0 && m.seg_cnt > 0 && m.seg_cnt <= kStrataSmemSplineMaxSegs &&
                    m.pad0 >= 0 && m.pad0 <= 3) ? 1 : 0;
  return r;
}

__device__ __forceinline__ void load_fast_smem_spline(
    const FastSmemSplineRegs& r, FastSmemSplineBuf* buf, const FastSplineTables& tbl,
    int tid, int nthreads) {
  if (!r.fast_span_ok) return;
  const uint32_t* hints = tbl.hints + r.hint_off;
  for (int b = tid; b < kFastHintBuckets; b += nthreads) {
    buf->lo[b] = static_cast<uint16_t>(__ldg(hints + b) & 0xFFFFu);
  }
  const float4* segs = reinterpret_cast<const float4*>(tbl.segs + r.seg_off);
  const int last = r.seg_cnt - 1;
  for (int i = tid; i < r.seg_cnt; i += nthreads) {
    float4 sg = __ldg(segs + i);
    if (i == last) sg.w = 1e38f;
    buf->seg[i] = sg;
  }
}

__device__ __forceinline__ void eval_fast_smem_guards(
    float x, const FastSmemSplineRegs& r, float* ex_acc, float* tl_acc) {
  if (ex_acc && __builtin_expect(st_isnan(x), 0)) {
    *ex_acc += 1.0f;
    return;
  }
  if (__builtin_expect(r.gmask != 0u, 1)) {
    if (__builtin_expect(
            ((r.gmask & 1u) && x < r.g_ex_lo) || ((r.gmask & 2u) && x > r.g_ex_hi) ||
            ((r.gmask & 4u) && x < r.g_tl_lo) || ((r.gmask & 8u) && x > r.g_tl_hi), 0)) {
      if (ex_acc) {
        float e = 0.0f;
        if (r.gmask & 1u) e += fmaxf(r.g_ex_lo - x, 0.0f);
        if (r.gmask & 2u) e += fmaxf(x - r.g_ex_hi, 0.0f);
        *ex_acc += e;
      }
      if (tl_acc) {
        float tl = 0.0f;
        if (r.gmask & 4u) tl += fmaxf(r.g_tl_lo - x, 0.0f);
        if (r.gmask & 8u) tl += fmaxf(x - r.g_tl_hi, 0.0f);
        *tl_acc += tl;
      }
    }
  }
}

// Mode 0 (exp / sigmoid): 0-ULP exact vs eval_fast_tbl(..., mode=0)
__device__ __forceinline__ float eval_fast_exp_smem(
    int is_neutr, float x, const FastSmemSplineRegs& r,
    const FastSmemSplineBuf* __restrict__ buf, const FastSplineTables& tbl,
    float* ex_acc, float* tl_acc) {
  if (!is_neutr) return expf(x);
  // Fast common out-of-domain tail for attention exp (x <= -20.0 -> v_first = 2.06e-9, 0 SMEM loads!)
  if (x <= r.k_min && r.no_in_dom_guards) {
    if (tl_acc && (r.gmask & 4u)) *tl_acc += fmaxf(r.g_tl_lo - x, 0.0f);
    if (ex_acc && (r.gmask & 1u) && __builtin_expect(x < r.g_ex_lo, 0)) *ex_acc += (r.g_ex_lo - x);
    return (r.li0 == 0.0f) ? r.v_first : (fmaxf(1.0f - fmaxf((r.k_min - x) * r.li0, 0.0f), 0.0f) * r.v_first);
  }
  if (__builtin_expect(x > r.k_min && x < r.k_max, 1)) {
    if (__builtin_expect(r.fast_span_ok != 0, 1)) {
      int b = __float2int_rz((x - r.k_min) * r.inv_bw);
      b = min(max(b, 0), kFastHintBuckets - 1);
      int idx = static_cast<int>(buf->lo[b]);
      float4 sg = buf->seg[idx];
      if (__builtin_expect(x < sg.x && idx > 0, 0)) { --idx; sg = buf->seg[idx]; }
      if (x >= sg.w) {
        ++idx; sg = buf->seg[idx];
        if (__builtin_expect(x >= sg.w, 0)) {
          ++idx; sg = buf->seg[idx];
          if (__builtin_expect(x >= sg.w, 0)) { ++idx; sg = buf->seg[idx]; }
        }
      }
      if (!r.no_in_dom_guards) eval_fast_smem_guards(x, r, ex_acc, tl_acc);
      return fmaf(x - sg.x, sg.z, sg.y);
    }
    return eval_fast_tbl(tbl, r.tbl_idx, 0, x, ex_acc, tl_acc);
  }
  eval_fast_smem_guards(x, r, ex_acc, tl_acc);
  if (__builtin_expect(st_isnan(x), 0)) return x;
  if (x <= r.k_min) {
    return (r.li0 == 0.0f) ? r.v_first : (fmaxf(1.0f - fmaxf((r.k_min - x) * r.li0, 0.0f), 0.0f) * r.v_first);
  }
  return (r.ri_last == 0.0f) ? r.v_last : (fmaxf(1.0f - fmaxf((x - r.k_max) * r.ri_last, 0.0f), 0.0f) * r.v_last);
}

// Mode 0 (sigmoid): 0-ULP exact vs eval_sigmoid / eval_fast_tbl(TBL_SIGMOID, mode=0)
__device__ __forceinline__ float eval_fast_sigmoid_smem(
    int is_neutr, float x, const FastSmemSplineRegs& r,
    const FastSmemSplineBuf* __restrict__ buf, const FastSplineTables& tbl,
    float* ex_acc, float* tl_acc) {
  if (!is_neutr) return ref_sigmoid(x);
  if (__builtin_expect(x > r.k_min && x < r.k_max, 1)) {
    if (__builtin_expect(r.fast_span_ok != 0, 1)) {
      int b = __float2int_rz((x - r.k_min) * r.inv_bw);
      b = min(max(b, 0), kFastHintBuckets - 1);
      int idx = static_cast<int>(buf->lo[b]);
      float4 sg = buf->seg[idx];
      if (__builtin_expect(x < sg.x && idx > 0, 0)) { --idx; sg = buf->seg[idx]; }
      if (x >= sg.w) {
        ++idx; sg = buf->seg[idx];
        if (__builtin_expect(x >= sg.w, 0)) {
          ++idx; sg = buf->seg[idx];
          if (__builtin_expect(x >= sg.w, 0)) { ++idx; sg = buf->seg[idx]; }
        }
      }
      if (!r.no_in_dom_guards) eval_fast_smem_guards(x, r, ex_acc, tl_acc);
      return fmaf(x - sg.x, sg.z, sg.y);
    }
    return eval_fast_tbl(tbl, r.tbl_idx, 0, x, ex_acc, tl_acc);
  }
  eval_fast_smem_guards(x, r, ex_acc, tl_acc);
  if (__builtin_expect(st_isnan(x), 0)) return x;
  if (x <= r.k_min) {
    return (r.li0 == 0.0f) ? r.v_first : (fmaxf(1.0f - fmaxf((r.k_min - x) * r.li0, 0.0f), 0.0f) * r.v_first);
  }
  return (r.ri_last == 0.0f) ? r.v_last : (fmaxf(1.0f - fmaxf((x - r.k_max) * r.ri_last, 0.0f), 0.0f) * r.v_last);
}

// Mode 1 (SiLU = x * hat(x)): 0-ULP exact vs eval_fast_tbl(..., mode=1)
__device__ __forceinline__ float eval_fast_silu_smem(
    int is_neutr, float x, const FastSmemSplineRegs& r,
    const FastSmemSplineBuf* __restrict__ buf, const FastSplineTables& tbl,
    float* ex_acc, float* tl_acc) {
  if (!is_neutr) return ref_silu(x);
  if (__builtin_expect(x > r.k_min && x < r.k_max, 1)) {
    if (__builtin_expect(r.fast_span_ok != 0, 1)) {
      int b = __float2int_rz((x - r.k_min) * r.inv_bw);
      b = min(max(b, 0), kFastHintBuckets - 1);
      int idx = static_cast<int>(buf->lo[b]);
      float4 sg = buf->seg[idx];
      if (__builtin_expect(x < sg.x && idx > 0, 0)) { --idx; sg = buf->seg[idx]; }
      if (x >= sg.w) {
        ++idx; sg = buf->seg[idx];
        if (__builtin_expect(x >= sg.w, 0)) {
          ++idx; sg = buf->seg[idx];
          if (__builtin_expect(x >= sg.w, 0)) { ++idx; sg = buf->seg[idx]; }
        }
      }
      if (!r.no_in_dom_guards) eval_fast_smem_guards(x, r, ex_acc, tl_acc);
      return x * fmaf(x - sg.x, sg.z, sg.y);
    }
    return eval_fast_tbl(tbl, r.tbl_idx, 1, x, ex_acc, tl_acc);
  }
  eval_fast_smem_guards(x, r, ex_acc, tl_acc);
  if (__builtin_expect(st_isnan(x), 0)) return x;
  if (x <= r.k_min) {
    const float h = (r.li0 == 0.0f) ? r.v_first : (fmaxf(1.0f - fmaxf((r.k_min - x) * r.li0, 0.0f), 0.0f) * r.v_first);
    return x * h;
  }
  const float h = (r.ri_last == 0.0f) ? r.v_last : (fmaxf(1.0f - fmaxf((x - r.k_max) * r.ri_last, 0.0f), 0.0f) * r.v_last);
  return x * h;
}

// Wave V13.6 100%-Branchless Sentinel Compact SMEM Spline Evaluator (11,424 B <= 13,824 B FastSmemSplineBuf!)
//   - lo[0] = seg_cnt (lo sentinel), lo[1..2048] = bucket hints, lo[2049] = seg_cnt+1 (hi sentinel)
//   - sb[i] = float2(slope, v0 - slope*k0); sentinels = (0, v_first) and (0, v_last)
//   - k1[seg_cnt-1] = k1[seg_cnt] = k1[seg_cnt+1] = 1e38f -> zero warp divergence, 4/8-way ILP, exact guards!
struct alignas(16) BranchlessSmemSplineBuf {
  uint16_t lo[kFastHintBuckets + 2];          // 4,100 B
  float2   sb[kStrataSmemSplineMaxSegs + 2];  // 4,880 B
  float    k1[kStrataSmemSplineMaxSegs + 2];  // 2,440 B
};                                            // 11,424 B

struct alignas(16) FastOrBlSmemSplineBuf {
  union {
    FastSmemSplineBuf orig;
    BranchlessSmemSplineBuf bl;
  };
};                                            // 13,824 B (identical size to FastSmemSplineBuf!)

__device__ __forceinline__ bool branchless_smem_spline_ok(const FastSmemSplineRegs& r) {
  return (r.fast_span_ok != 0 && r.max_hint_span <= 2 && r.no_in_dom_guards != 0 &&
          r.li0 == 0.0f && r.ri_last == 0.0f);
}

__device__ __forceinline__ void load_branchless_smem_spline(
    const FastSmemSplineRegs& r, BranchlessSmemSplineBuf* buf, const FastSplineTables& tbl,
    int tid, int nthreads) {
  if (!branchless_smem_spline_ok(r)) return;
  const float k1_stop = st_u2f(0x7fc00000u);  // quiet NaN: (x >= k1_stop) & (x < k1_stop) always false for all x!
  const uint32_t* hints = tbl.hints + r.hint_off;
  for (int b = tid; b < kFastHintBuckets; b += nthreads) {
    buf->lo[b + 1] = static_cast<uint16_t>(__ldg(hints + b) & 0xFFFFu);
  }
  if (tid == 0) {
    buf->lo[0] = static_cast<uint16_t>(r.seg_cnt);
    buf->lo[kFastHintBuckets + 1] = static_cast<uint16_t>(r.seg_cnt + 1);
    buf->sb[r.seg_cnt]     = make_float2(0.0f, r.v_first);
    buf->k1[r.seg_cnt]     = k1_stop;
    buf->sb[r.seg_cnt + 1] = make_float2(0.0f, r.v_last);
    buf->k1[r.seg_cnt + 1] = k1_stop;
  }
  const float4* segs = reinterpret_cast<const float4*>(tbl.segs + r.seg_off);
  const int last = r.seg_cnt - 1;
  for (int i = tid; i < r.seg_cnt; i += nthreads) {
    const float4 sg = __ldg(segs + i);
    buf->sb[i] = make_float2(sg.z, fmaf(-sg.z, sg.x, sg.y));
    buf->k1[i] = (i == last) ? k1_stop : sg.w;
  }
}

__device__ __forceinline__ void load_fast_or_bl_smem_spline(
    const FastSmemSplineRegs& r, FastOrBlSmemSplineBuf* buf, const FastSplineTables& tbl,
    int tid, int nthreads) {
  if (branchless_smem_spline_ok(r)) load_branchless_smem_spline(r, &buf->bl, tbl, tid, nthreads);
  else load_fast_smem_spline(r, &buf->orig, tbl, tid, nthreads);
}

// Zero-stack-frame noinline slow fallbacks: scalar/pointer args only + return float3(y, dex, dtl) by value
// so caller locals (r, tbl, ex, tl) NEVER have their address taken -> 0 B stack frame, 0 STL/LDL on hot paths!
// Governed by the same STRATA_SPLINE_META_EXTERN / STRATA_SPLINE_META_DEFINE opt-in as c_spline_meta:
// secondary TUs get extern declarations, one DEFINE TU (or legacy single-TU default) emits the definitions.
#if defined(STRATA_SPLINE_META_EXTERN)
extern __device__ __noinline__ float3 eval_fast_exp_smem_fb(
    float x, int tbl_idx, const FastSmemSplineBuf* __restrict__ buf,
    const FastSplineMeta* meta, const FastSeg* segs, const uint32_t* hints, const FastSeg* direct);

extern __device__ __noinline__ float3 eval_fast_sigmoid_smem_fb(
    float x, int tbl_idx, const FastSmemSplineBuf* __restrict__ buf,
    const FastSplineMeta* meta, const FastSeg* segs, const uint32_t* hints, const FastSeg* direct);

extern __device__ __noinline__ float3 eval_fast_silu_smem_fb(
    float x, int tbl_idx, const FastSmemSplineBuf* __restrict__ buf,
    const FastSplineMeta* meta, const FastSeg* segs, const uint32_t* hints, const FastSeg* direct);
#else
__device__ __noinline__ float3 eval_fast_exp_smem_fb(
    float x, int tbl_idx, const FastSmemSplineBuf* __restrict__ buf,
    const FastSplineMeta* meta, const FastSeg* segs, const uint32_t* hints, const FastSeg* direct) {
  const FastSmemSplineRegs r = load_fast_smem_spline_regs(tbl_idx);
  const FastSplineTables tbl{meta, segs, hints, direct, nullptr};
  float dex = 0.0f, dtl = 0.0f;
  const float y = eval_fast_exp_smem(1, x, r, buf, tbl, &dex, &dtl);
  return make_float3(y, dex, dtl);
}

__device__ __noinline__ float3 eval_fast_sigmoid_smem_fb(
    float x, int tbl_idx, const FastSmemSplineBuf* __restrict__ buf,
    const FastSplineMeta* meta, const FastSeg* segs, const uint32_t* hints, const FastSeg* direct) {
  const FastSmemSplineRegs r = load_fast_smem_spline_regs(tbl_idx);
  const FastSplineTables tbl{meta, segs, hints, direct, nullptr};
  float dex = 0.0f, dtl = 0.0f;
  const float y = eval_fast_sigmoid_smem(1, x, r, buf, tbl, &dex, &dtl);
  return make_float3(y, dex, dtl);
}

__device__ __noinline__ float3 eval_fast_silu_smem_fb(
    float x, int tbl_idx, const FastSmemSplineBuf* __restrict__ buf,
    const FastSplineMeta* meta, const FastSeg* segs, const uint32_t* hints, const FastSeg* direct) {
  const FastSmemSplineRegs r = load_fast_smem_spline_regs(tbl_idx);
  const FastSplineTables tbl{meta, segs, hints, direct, nullptr};
  float dex = 0.0f, dtl = 0.0f;
  const float y = eval_fast_silu_smem(1, x, r, buf, tbl, &dex, &dtl);
  return make_float3(y, dex, dtl);
}
#endif

// Fail-closed scalar and vector guard helpers (NaN-safe, full gmask & 3u excess, optional gmask & 12u tail).
__device__ __forceinline__ void st_bl_guard_scalar(
    float x, const FastSmemSplineRegs& r, float* ex_acc, float* tl_acc) {
  if (ex_acc) {
    if ((r.gmask & 1u) && __builtin_expect(!(x >= r.g_ex_lo), 0))
      *ex_acc += (x < r.g_ex_lo) ? (r.g_ex_lo - x) : 1.0f;
    if ((r.gmask & 2u) && __builtin_expect(!(x <= r.g_ex_hi), 0))
      *ex_acc += (x > r.g_ex_hi) ? (x - r.g_ex_hi) : 1.0f;
    if ((r.gmask & 3u) == 0u && __builtin_expect(!(x == x), 0))
      *ex_acc += 1.0f;
  }
  if (tl_acc && (r.gmask & 12u)) {
    if ((r.gmask & 4u) && __builtin_expect(x < r.g_tl_lo, 0)) *tl_acc += (r.g_tl_lo - x);
    if ((r.gmask & 8u) && __builtin_expect(x > r.g_tl_hi, 0)) *tl_acc += (x - r.g_tl_hi);
  }
}

template <int N>
__device__ __forceinline__ void st_bl_guard_vec(
    const float v[N], const FastSmemSplineRegs& r, float* ex_acc, float* tl_acc) {
  if (__builtin_expect((ex_acc != nullptr || (tl_acc != nullptr && (r.gmask & 12u) != 0u)), 1)) {
    float mn = v[0], mx = v[0], sum = v[0];
    #pragma unroll
    for (int i = 1; i < N; ++i) {
      mn = fminf(mn, v[i]);
      mx = fmaxf(mx, v[i]);
      sum += v[i];
    }
    const bool hit_g = !(sum == sum) ||
        ((r.gmask & 1u) && mn < r.g_ex_lo) || ((r.gmask & 2u) && mx > r.g_ex_hi) ||
        ((r.gmask & 4u) && mn < r.g_tl_lo) || ((r.gmask & 8u) && mx > r.g_tl_hi);
    if (__builtin_expect(__any_sync(__activemask(), hit_g), 0)) {
      if (ex_acc) {
        float e = 0.0f;
        #pragma unroll
        for (int i = 0; i < N; ++i) {
          if (!(v[i] == v[i])) {
            e += 1.0f;
          } else {
            if (r.gmask & 1u) e += fmaxf(r.g_ex_lo - v[i], 0.0f);
            if (r.gmask & 2u) e += fmaxf(v[i] - r.g_ex_hi, 0.0f);
          }
        }
        *ex_acc += e;
      }
      if (tl_acc && (r.gmask & 12u)) {
        float t = 0.0f;
        if (r.gmask & 4u) {
          #pragma unroll
          for (int i = 0; i < N; ++i) t += fmaxf(r.g_tl_lo - v[i], 0.0f);
        }
        if (r.gmask & 8u) {
          #pragma unroll
          for (int i = 0; i < N; ++i) t += fmaxf(v[i] - r.g_tl_hi, 0.0f);
        }
        *tl_acc += t;
      }
    }
  }
}

// Scalar branchless exp_neg evaluator (full domain clamped to [v_first, v_last] + NaN/hi fail-closed!)
__device__ __forceinline__ float eval1_exp_bl_smem(
    int is_neutr, float x, const FastSmemSplineRegs& r,
    const FastOrBlSmemSplineBuf* __restrict__ buf, const FastSplineTables& tbl,
    float* ex_acc, float* tl_acc) {
  if (!is_neutr) return expf(x);
  if (__builtin_expect(branchless_smem_spline_ok(r), 1)) {
    st_bl_guard_scalar(x, r, ex_acc, tl_acc);
    const int br = __float2int_rz((x - r.k_min) * r.inv_bw) + 1;
    const int b  = (x <= r.k_min) ? 0 : ((x >= r.k_max) ? (kFastHintBuckets + 1) : min(max(br, 1), kFastHintBuckets));
    int idx = static_cast<int>(buf->bl.lo[b]);
    const float k0 = buf->bl.k1[max(idx - 1, 0)];
    const float k1 = buf->bl.k1[idx];
    idx += static_cast<int>(x >= k1) - static_cast<int>(idx > 0 && x < k0);
    idx += static_cast<int>(x >= buf->bl.k1[idx]);
    const float2 p = buf->bl.sb[idx];
    return fmaf(x, p.x, p.y);
  }
  const float3 fb = eval_fast_exp_smem_fb(x, r.tbl_idx, &buf->orig, tbl.meta, tbl.segs, tbl.hints, tbl.direct);
  if (ex_acc) *ex_acc += fb.y;
  if (tl_acc) *tl_acc += fb.z;
  return fb.x;
}

// Scalar branchless sigmoid evaluator (full (-inf, +inf) domain with lo & hi sentinels, low VGPR!)
__device__ __forceinline__ float eval1_sigmoid_bl_smem(
    int is_neutr, float x, const FastSmemSplineRegs& r,
    const FastOrBlSmemSplineBuf* __restrict__ buf, const FastSplineTables& tbl,
    float* ex_acc, float* tl_acc) {
  if (!is_neutr) return ref_sigmoid(x);
  if (__builtin_expect(branchless_smem_spline_ok(r), 1)) {
    st_bl_guard_scalar(x, r, ex_acc, tl_acc);
    const int br = __float2int_rz((x - r.k_min) * r.inv_bw) + 1;
    const int b  = (x <= r.k_min) ? 0 : ((x >= r.k_max) ? (kFastHintBuckets + 1) : min(max(br, 1), kFastHintBuckets));
    int idx = static_cast<int>(buf->bl.lo[b]);
    const float k0 = buf->bl.k1[max(idx - 1, 0)];
    const float k1 = buf->bl.k1[idx];
    idx += static_cast<int>(x >= k1) - static_cast<int>(idx > 0 && x < k0);
    idx += static_cast<int>(x >= buf->bl.k1[idx]);
    const float2 p = buf->bl.sb[idx];
    return fmaf(x, p.x, p.y);
  }
  const float3 fb = eval_fast_sigmoid_smem_fb(x, r.tbl_idx, &buf->orig, tbl.meta, tbl.segs, tbl.hints, tbl.direct);
  if (ex_acc) *ex_acc += fb.y;
  if (tl_acc) *tl_acc += fb.z;
  return fb.x;
}

// Scalar branchless SiLU evaluator (x * hat(x), full (-inf, +inf) domain, low VGPR!)
__device__ __forceinline__ float eval1_silu_bl_smem(
    int is_neutr, float x, const FastSmemSplineRegs& r,
    const FastOrBlSmemSplineBuf* __restrict__ buf, const FastSplineTables& tbl,
    float* ex_acc, float* tl_acc) {
  if (!is_neutr) return ref_silu(x);
  if (__builtin_expect(branchless_smem_spline_ok(r), 1)) {
    st_bl_guard_scalar(x, r, ex_acc, tl_acc);
    const int br = __float2int_rz((x - r.k_min) * r.inv_bw) + 1;
    const int b  = (x <= r.k_min) ? 0 : ((x >= r.k_max) ? (kFastHintBuckets + 1) : min(max(br, 1), kFastHintBuckets));
    int idx = static_cast<int>(buf->bl.lo[b]);
    const float k0 = buf->bl.k1[max(idx - 1, 0)];
    const float k1 = buf->bl.k1[idx];
    idx += static_cast<int>(x >= k1) - static_cast<int>(idx > 0 && x < k0);
    idx += static_cast<int>(x >= buf->bl.k1[idx]);
    const float2 p = buf->bl.sb[idx];
    return x * fmaf(x, p.x, p.y);
  }
  const float3 fb = eval_fast_silu_smem_fb(x, r.tbl_idx, &buf->orig, tbl.meta, tbl.segs, tbl.hints, tbl.direct);
  if (ex_acc) *ex_acc += fb.y;
  if (tl_acc) *tl_acc += fb.z;
  return fb.x;
}

// Zero-ABI-call inline branchless LDS spline evaluators (for AMDGPU heavy-register kernels where
// caller has verified branchless_smem_spline_ok(r) -> avoids __noinline__ call ABI scratch spills!)
__device__ __forceinline__ float eval1_exp_bl_smem_nofb(
    int is_neutr, float x, const FastSmemSplineRegs& r,
    const FastOrBlSmemSplineBuf* __restrict__ buf,
    float* ex_acc, float* tl_acc) {
  if (!is_neutr) return expf(x);
  st_bl_guard_scalar(x, r, ex_acc, tl_acc);
  const int br = __float2int_rz((x - r.k_min) * r.inv_bw) + 1;
  const int b  = (x <= r.k_min) ? 0 : ((x >= r.k_max) ? (kFastHintBuckets + 1) : min(max(br, 1), kFastHintBuckets));
  int idx = static_cast<int>(buf->bl.lo[b]);
  const float k0 = buf->bl.k1[max(idx - 1, 0)];
  const float k1 = buf->bl.k1[idx];
  idx += static_cast<int>(x >= k1) - static_cast<int>(idx > 0 && x < k0);
  idx += static_cast<int>(x >= buf->bl.k1[idx]);
  const float2 p = buf->bl.sb[idx];
  return fmaf(x, p.x, p.y);
}

__device__ __forceinline__ float eval1_sigmoid_bl_smem_nofb(
    int is_neutr, float x, const FastSmemSplineRegs& r,
    const FastOrBlSmemSplineBuf* __restrict__ buf,
    float* ex_acc, float* tl_acc) {
  if (!is_neutr) return ref_sigmoid(x);
  st_bl_guard_scalar(x, r, ex_acc, tl_acc);
  const int br = __float2int_rz((x - r.k_min) * r.inv_bw) + 1;
  const int b  = (x <= r.k_min) ? 0 : ((x >= r.k_max) ? (kFastHintBuckets + 1) : min(max(br, 1), kFastHintBuckets));
  int idx = static_cast<int>(buf->bl.lo[b]);
  const float k0 = buf->bl.k1[max(idx - 1, 0)];
  const float k1 = buf->bl.k1[idx];
  idx += static_cast<int>(x >= k1) - static_cast<int>(idx > 0 && x < k0);
  idx += static_cast<int>(x >= buf->bl.k1[idx]);
  const float2 p = buf->bl.sb[idx];
  return fmaf(x, p.x, p.y);
}

__device__ __forceinline__ float eval1_silu_bl_smem_nofb(
    int is_neutr, float x, const FastSmemSplineRegs& r,
    const FastOrBlSmemSplineBuf* __restrict__ buf,
    float* ex_acc, float* tl_acc) {
  if (!is_neutr) return ref_silu(x);
  st_bl_guard_scalar(x, r, ex_acc, tl_acc);
  const int br = __float2int_rz((x - r.k_min) * r.inv_bw) + 1;
  const int b  = (x <= r.k_min) ? 0 : ((x >= r.k_max) ? (kFastHintBuckets + 1) : min(max(br, 1), kFastHintBuckets));
  int idx = static_cast<int>(buf->bl.lo[b]);
  const float k0 = buf->bl.k1[max(idx - 1, 0)];
  const float k1 = buf->bl.k1[idx];
  idx += static_cast<int>(x >= k1) - static_cast<int>(idx > 0 && x < k0);
  idx += static_cast<int>(x >= buf->bl.k1[idx]);
  const float2 p = buf->bl.sb[idx];
  return x * fmaf(x, p.x, p.y);
}

// Stage 6 Wave 4 Zero-LDS L1-Direct Self-Certifying NeuTR Evaluators (0-ULP exact vs eval_fast_tbl, 0 B LDS!)
// Uses prebuilt tbl.direct (1 float4 __ldg load on >95% hit) with exact hints/segs fallback and exact guard telemetry!
__device__ __forceinline__ float eval_direct_l1_hat(
    float x, const FastSmemSplineRegs& r, const FastSplineTables& tbl) {
  if (__builtin_expect(x <= r.k_min, 0)) {
    return (r.li0 == 0.0f) ? r.v_first : (fmaxf(1.0f - fmaxf((r.k_min - x) * r.li0, 0.0f), 0.0f) * r.v_first);
  }
  if (__builtin_expect(x >= r.k_max, 0)) {
    return (r.ri_last == 0.0f) ? r.v_last : (fmaxf(1.0f - fmaxf((x - r.k_max) * r.ri_last, 0.0f), 0.0f) * r.v_last);
  }
  if (__builtin_expect(tbl.direct == nullptr, 0)) {
    return eval_fast_hat(x, c_spline_meta[r.tbl_idx], tbl.segs, tbl.hints, nullptr);
  }
  const int b = min(max(__float2int_rz((x - r.k_min) * r.inv_bw), 0), kFastHintBuckets - 1);
  const float4 d4 = __ldg(reinterpret_cast<const float4*>(tbl.direct + r.hint_off + b));
  if (__builtin_expect(x >= d4.x && x < d4.w, 1)) {
    return fmaf(x - d4.x, d4.z, d4.y);
  }
  const uint32_t packed = __ldg(tbl.hints + r.hint_off + b);
  int lo = static_cast<int>(packed & 0xFFFFu);
  const int hi = static_cast<int>(packed >> 16);
  const FastSeg* base = tbl.segs + r.seg_off;
  if (x < d4.x && lo > 0) {
    const float4 sg4 = __ldg(reinterpret_cast<const float4*>(base + lo - 1));
    return fmaf(x - sg4.x, sg4.z, sg4.y);
  }
  if (x >= d4.w && lo < hi) {
    ++lo;
    float4 sg4 = __ldg(reinterpret_cast<const float4*>(base + lo));
    if (__builtin_expect(x >= sg4.w && lo < hi, 0)) {
      while (lo < hi && x >= sg4.w) {
        ++lo;
        sg4 = __ldg(reinterpret_cast<const float4*>(base + lo));
      }
    }
    return fmaf(x - sg4.x, sg4.z, sg4.y);
  }
  return fmaf(x - d4.x, d4.z, d4.y);
}

__device__ __forceinline__ float eval1_exp_direct_l1_nofb(
    int is_neutr, float x, const FastSmemSplineRegs& r, const FastSplineTables& tbl,
    float* ex_acc, float* tl_acc) {
  if (!is_neutr) return expf(x);
  st_bl_guard_scalar(x, r, ex_acc, tl_acc);
  return eval_direct_l1_hat(x, r, tbl);
}

__device__ __forceinline__ float eval1_sigmoid_direct_l1_nofb(
    int is_neutr, float x, const FastSmemSplineRegs& r, const FastSplineTables& tbl,
    float* ex_acc, float* tl_acc) {
  if (!is_neutr) return ref_sigmoid(x);
  st_bl_guard_scalar(x, r, ex_acc, tl_acc);
  return eval_direct_l1_hat(x, r, tbl);
}

__device__ __forceinline__ float eval1_silu_direct_l1_nofb(
    int is_neutr, float x, const FastSmemSplineRegs& r, const FastSplineTables& tbl,
    float* ex_acc, float* tl_acc) {
  if (!is_neutr) return ref_silu(x);
  st_bl_guard_scalar(x, r, ex_acc, tl_acc);
  return x * eval_direct_l1_hat(x, r, tbl);
}

// 8-way ILP Direct-L1 Sigmoid (issues all 8 float4 __ldg loads in parallel before FMA!)
__device__ __forceinline__ void eval8_sigmoid_direct_l1_nofb(
    int is_neutr, float v[8], const FastSmemSplineRegs& r, const FastSplineTables& tbl,
    float* ex_acc, float* tl_acc) {
  if (!is_neutr) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = ref_sigmoid(v[i]);
    return;
  }
  st_bl_guard_vec<8>(v, r, ex_acc, tl_acc);
  if (__builtin_expect(tbl.direct == nullptr, 0)) {
    #pragma unroll 1
    for (int i = 0; i < 8; ++i) v[i] = eval_fast_hat(v[i], c_spline_meta[r.tbl_idx], tbl.segs, tbl.hints, nullptr);
    return;
  }
  const float4* dir = reinterpret_cast<const float4*>(tbl.direct + r.hint_off);
  int b[8];
  float4 d4[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float x = v[i];
    b[i] = min(max(__float2int_rz((x - r.k_min) * r.inv_bw), 0), kFastHintBuckets - 1);
  }
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    d4[i] = __ldg(dir + b[i]);
  }
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float x = v[i];
    if (__builtin_expect(x > r.k_min && x < r.k_max && x >= d4[i].x && x < d4[i].w, 1)) {
      v[i] = fmaf(x - d4[i].x, d4[i].z, d4[i].y);
    } else {
      v[i] = eval_direct_l1_hat(x, r, tbl);
    }
  }
}

// Host builder for prebuilt 4096-bucket BranchlessL1SplineBuf[TBL_COUNT] (15.1 KiB/tbl -> max_span=1 for ALL 5 non-log splines!)
static constexpr int kBlL1Buckets = 4096;

struct alignas(16) BranchlessL1SplineBuf {
  uint16_t lo[kBlL1Buckets + 2];             // 8,196 B (+4 B pad = 8,200 B)
  float2   sb[kStrataSmemSplineMaxSegs + 2]; // 4,880 B
  float    k1[kStrataSmemSplineMaxSegs + 2]; // 2,440 B
  int32_t  max_span;                         // 1 for SILU, SIGMOID, SOFTPLUS, EXP_DECAY, EXP_ATTN!
  int32_t  valid;
};

static inline void build_branchless_spline_l1(
    const FastSplineMeta h_meta[TBL_COUNT],
    const std::vector<FastSeg>& h_segs,
    const std::vector<uint32_t>& /*h_hints*/,
    std::vector<BranchlessL1SplineBuf>& out_bl) {
  out_bl.assign(TBL_COUNT, BranchlessL1SplineBuf{});
  const float k1_stop = st_u2f(0x7fc00000u);  // quiet NaN: (x >= k1_stop) & (x < k1_stop) always false for all x!
  for (int t = 0; t < TBL_COUNT; ++t) {
    const FastSplineMeta& m = h_meta[t];
    if (m.is_log != 0 || m.seg_cnt <= 0 || m.seg_cnt > kStrataSmemSplineMaxSegs ||
        m.pad1 == 0 || m.li0 != 0.0f || m.ri_last != 0.0f) {
      continue;
    }
    bool copied = false;
    for (int p = 0; p < t; ++p) {
      if (out_bl[p].valid &&
          h_meta[p].seg_off == m.seg_off && h_meta[p].seg_cnt == m.seg_cnt &&
          h_meta[p].k_min == m.k_min && h_meta[p].k_max == m.k_max &&
          h_meta[p].inv_bw == m.inv_bw && h_meta[p].v_first == m.v_first &&
          h_meta[p].v_last == m.v_last) {
        out_bl[t] = out_bl[p];
        copied = true;
        break;
      }
    }
    if (copied) continue;
    BranchlessL1SplineBuf& b = out_bl[t];
    const FastSeg* base = h_segs.data() + m.seg_off;
    const int last = m.seg_cnt - 1;
    const float inv_bw4 = m.inv_bw * (static_cast<float>(kBlL1Buckets) / static_cast<float>(kFastHintBuckets));
    std::vector<int> blo, bhi;
    const int max_sp = compute_exact_linear_bucket_bounds(
        m.k_min, inv_bw4, base, m.seg_cnt, kBlL1Buckets, blo, bhi);
    if (max_sp > 2) continue;
    b.lo[0] = static_cast<uint16_t>(m.seg_cnt);
    for (int i = 0; i < kBlL1Buckets; ++i) {
      b.lo[i + 1] = static_cast<uint16_t>(blo[static_cast<size_t>(i)]);
    }
    b.lo[kBlL1Buckets + 1] = static_cast<uint16_t>(m.seg_cnt + 1);
    for (int i = 0; i < m.seg_cnt; ++i) {
      const FastSeg& sg = base[i];
      b.sb[i] = make_float2(sg.slope, fmaf(-sg.slope, sg.k0, sg.v0));
      b.k1[i] = (i == last) ? k1_stop : sg.k1;
    }
    b.sb[m.seg_cnt]     = make_float2(0.0f, m.v_first);
    b.k1[m.seg_cnt]     = k1_stop;
    b.sb[m.seg_cnt + 1] = make_float2(0.0f, m.v_last);
    b.k1[m.seg_cnt + 1] = k1_stop;
    b.max_span = max_sp;
    b.valid = 1;
  }
}

// Wave 7F: 1-Round Flat 4K-Bucket L1/L2 Spline Table (0-ULP bit-exact, unread lo_f dropped -> -8,208 B/slot!)
// When max_span <= 1 (true for SILU, SIGMOID, SOFTPLUS, EXP_DECAY, EXP_ATTN):
//   - sb01[b] = {s0, b0, s1, b1} & k1[b] issue in ONE parallel memory round-trip (eliminates 3-load dependency chain!)
struct alignas(16) FlatBlL1SplineBuf {
  float4  sb01[kBlL1Buckets + 2]; // 65,568 B
  float   k1[kBlL1Buckets + 2];   // 16,392 B
  int32_t valid;                  //      4 B
  int32_t pad;                    //      4 B -> 81,968 B total (16 B aligned, down from 90,176 B!)
};

static inline void build_flat_spline_l1(
    const FastSplineMeta h_meta[TBL_COUNT],
    const std::vector<FastSeg>& h_segs,
    const std::vector<BranchlessL1SplineBuf>& h_bl,
    std::vector<FlatBlL1SplineBuf>& out_flat) {
  out_flat.assign(TBL_COUNT, FlatBlL1SplineBuf{});
  const float k1_stop = st_u2f(0x7fc00000u);  // quiet NaN: (x >= k1_stop) always false for all x!
  for (int t = 0; t < TBL_COUNT; ++t) {
    const FastSplineMeta& m = h_meta[t];
    const BranchlessL1SplineBuf& bl = h_bl[t];
    if (!bl.valid || bl.max_span > 1 || m.seg_cnt <= 0) continue;
    bool copied = false;
    for (int p = 0; p < t; ++p) {
      if (out_flat[p].valid &&
          h_meta[p].seg_off == m.seg_off && h_meta[p].seg_cnt == m.seg_cnt &&
          h_meta[p].k_min == m.k_min && h_meta[p].k_max == m.k_max &&
          h_meta[p].inv_bw == m.inv_bw && h_meta[p].v_first == m.v_first &&
          h_meta[p].v_last == m.v_last) {
        out_flat[t] = out_flat[p];
        copied = true;
        break;
      }
    }
    if (copied) continue;
    FlatBlL1SplineBuf& fl = out_flat[t];
    const FastSeg* base = h_segs.data() + m.seg_off;
    const float inv_bw4 = m.inv_bw * (static_cast<float>(kBlL1Buckets) / static_cast<float>(kFastHintBuckets));
    std::vector<int> blo, bhi;
    const int max_sp = compute_exact_linear_bucket_bounds(
        m.k_min, inv_bw4, base, m.seg_cnt, kBlL1Buckets, blo, bhi);
    if (max_sp > 1) continue;
    // Sentinels: b = 0 (x <= k_min -> v_first) and b = kBlL1Buckets + 1 (x >= k_max -> v_last)
    {
      const float2 p_lo = bl.sb[bl.lo[0]];
      fl.sb01[0] = make_float4(p_lo.x, p_lo.y, p_lo.x, p_lo.y);
      fl.k1[0] = k1_stop;
      const float2 p_hi = bl.sb[bl.lo[kBlL1Buckets + 1]];
      fl.sb01[kBlL1Buckets + 1] = make_float4(p_hi.x, p_hi.y, p_hi.x, p_hi.y);
      fl.k1[kBlL1Buckets + 1] = k1_stop;
    }
    for (int i = 0; i < kBlL1Buckets; ++i) {
      const int s0 = blo[static_cast<size_t>(i)];
      const int s1 = bhi[static_cast<size_t>(i)];
      const bool cross = (s1 > s0);
      const float2 p0 = bl.sb[s0];
      const float2 p1 = bl.sb[cross ? (s0 + 1) : s0];
      fl.sb01[i + 1] = make_float4(p0.x, p0.y, p1.x, p1.y);
      fl.k1[i + 1] = cross ? bl.k1[s0] : k1_stop;
    }
    fl.valid = 1;
  }
}

// Wave 7F 8-Way 1-Round Flat L1/L2 NeuTR Evaluators (0-ULP bit-exact, 1 guard ballot per 8 elems!)
__device__ __forceinline__ void eval8_sigmoid_flat_l1_nofb(
    int is_neutr, float v[8], const FastSmemSplineRegs& r, const FastSplineTables& tbl,
    float* ex_acc, float* tl_acc) {
  if (!is_neutr) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = ref_sigmoid(v[i]);
    return;
  }
  if (__builtin_expect(branchless_smem_spline_ok(r) && tbl.flat_l1 != nullptr, 1)) {
    const FlatBlL1SplineBuf* __restrict__ fl =
        reinterpret_cast<const FlatBlL1SplineBuf*>(tbl.flat_l1) + r.l1_idx;
    if (__builtin_expect(fl->valid != 0, 1)) {
      st_bl_guard_vec<8>(v, r, ex_acc, tl_acc);
      const float inv_bw4 = r.inv_bw * (static_cast<float>(kBlL1Buckets) / static_cast<float>(kFastHintBuckets));
      int bv[8];
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float x = v[i];
        const int br = __float2int_rz((x - r.k_min) * inv_bw4) + 1;
        bv[i] = (x <= r.k_min) ? 0 : ((x >= r.k_max) ? (kBlL1Buckets + 1) : min(max(br, 1), kBlL1Buckets));
      }
      float4 sb[8]; float k1a[8];
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        sb[i]  = __ldg(&fl->sb01[bv[i]]);
        k1a[i] = __ldg(&fl->k1[bv[i]]);
      }
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const bool hi = (v[i] >= k1a[i]);
        v[i] = fmaf(v[i], hi ? sb[i].z : sb[i].x, hi ? sb[i].w : sb[i].y);
      }
      return;
    }
  }
  #pragma unroll 1
  for (int i = 0; i < 8; ++i) v[i] = eval1_sigmoid_direct_l1_nofb(1, v[i], r, tbl, ex_acc, tl_acc);
}

__device__ __forceinline__ void eval8_silu_flat_l1_nofb(
    int is_neutr, float v[8], const FastSmemSplineRegs& r, const FastSplineTables& tbl,
    float* ex_acc, float* tl_acc) {
  if (!is_neutr) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = ref_silu(v[i]);
    return;
  }
  if (__builtin_expect(branchless_smem_spline_ok(r) && tbl.flat_l1 != nullptr, 1)) {
    const FlatBlL1SplineBuf* __restrict__ fl =
        reinterpret_cast<const FlatBlL1SplineBuf*>(tbl.flat_l1) + r.l1_idx;
    if (__builtin_expect(fl->valid != 0, 1)) {
      st_bl_guard_vec<8>(v, r, ex_acc, tl_acc);
      const float inv_bw4 = r.inv_bw * (static_cast<float>(kBlL1Buckets) / static_cast<float>(kFastHintBuckets));
      int bv[8];
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float x = v[i];
        const int br = __float2int_rz((x - r.k_min) * inv_bw4) + 1;
        bv[i] = (x <= r.k_min) ? 0 : ((x >= r.k_max) ? (kBlL1Buckets + 1) : min(max(br, 1), kBlL1Buckets));
      }
      float4 sb[8]; float k1a[8];
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        sb[i]  = __ldg(&fl->sb01[bv[i]]);
        k1a[i] = __ldg(&fl->k1[bv[i]]);
      }
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const bool hi = (v[i] >= k1a[i]);
        v[i] = v[i] * fmaf(v[i], hi ? sb[i].z : sb[i].x, hi ? sb[i].w : sb[i].y);
      }
      return;
    }
  }
  #pragma unroll 1
  for (int i = 0; i < 8; ++i) v[i] = eval1_silu_direct_l1_nofb(1, v[i], r, tbl, ex_acc, tl_acc);
}

// Wave 7G Low-VGPR 4-Wide 1-Round Flat L1/L2 Evaluators (0-ULP bit-exact, half the VGPRs of eval8 -> keeps moe_gu<=192 & hc_up<=128!)
__device__ __forceinline__ void eval4_sigmoid_flat_l1_nofb(
    int is_neutr, float v[4], const FastSmemSplineRegs& r, const FastSplineTables& tbl,
    float* ex_acc, float* tl_acc) {
  if (!is_neutr) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = ref_sigmoid(v[i]);
    return;
  }
  if (__builtin_expect(branchless_smem_spline_ok(r) && tbl.flat_l1 != nullptr, 1)) {
    const FlatBlL1SplineBuf* __restrict__ fl =
        reinterpret_cast<const FlatBlL1SplineBuf*>(tbl.flat_l1) + r.l1_idx;
    if (__builtin_expect(fl->valid != 0, 1)) {
      st_bl_guard_vec<4>(v, r, ex_acc, tl_acc);
      const float inv_bw4 = r.inv_bw * (static_cast<float>(kBlL1Buckets) / static_cast<float>(kFastHintBuckets));
      int bv[4];
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float x = v[i];
        const int br = __float2int_rz((x - r.k_min) * inv_bw4) + 1;
        bv[i] = (x <= r.k_min) ? 0 : ((x >= r.k_max) ? (kBlL1Buckets + 1) : min(max(br, 1), kBlL1Buckets));
      }
      float4 sb[4]; float k1a[4];
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        sb[i]  = __ldg(&fl->sb01[bv[i]]);
        k1a[i] = __ldg(&fl->k1[bv[i]]);
      }
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const bool hi = (v[i] >= k1a[i]);
        v[i] = fmaf(v[i], hi ? sb[i].z : sb[i].x, hi ? sb[i].w : sb[i].y);
      }
      return;
    }
  }
  v[0] = eval1_sigmoid_direct_l1_nofb(1, v[0], r, tbl, ex_acc, tl_acc);
  v[1] = eval1_sigmoid_direct_l1_nofb(1, v[1], r, tbl, ex_acc, tl_acc);
  v[2] = eval1_sigmoid_direct_l1_nofb(1, v[2], r, tbl, ex_acc, tl_acc);
  v[3] = eval1_sigmoid_direct_l1_nofb(1, v[3], r, tbl, ex_acc, tl_acc);
}

__device__ __forceinline__ void eval4_silu_flat_l1_nofb(
    int is_neutr, float v[4], const FastSmemSplineRegs& r, const FastSplineTables& tbl,
    float* ex_acc, float* tl_acc) {
  if (!is_neutr) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = ref_silu(v[i]);
    return;
  }
  if (__builtin_expect(branchless_smem_spline_ok(r) && tbl.flat_l1 != nullptr, 1)) {
    const FlatBlL1SplineBuf* __restrict__ fl =
        reinterpret_cast<const FlatBlL1SplineBuf*>(tbl.flat_l1) + r.l1_idx;
    if (__builtin_expect(fl->valid != 0, 1)) {
      st_bl_guard_vec<4>(v, r, ex_acc, tl_acc);
      const float inv_bw4 = r.inv_bw * (static_cast<float>(kBlL1Buckets) / static_cast<float>(kFastHintBuckets));
      int bv[4];
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float x = v[i];
        const int br = __float2int_rz((x - r.k_min) * inv_bw4) + 1;
        bv[i] = (x <= r.k_min) ? 0 : ((x >= r.k_max) ? (kBlL1Buckets + 1) : min(max(br, 1), kBlL1Buckets));
      }
      float4 sb[4]; float k1a[4];
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        sb[i]  = __ldg(&fl->sb01[bv[i]]);
        k1a[i] = __ldg(&fl->k1[bv[i]]);
      }
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const bool hi = (v[i] >= k1a[i]);
        v[i] = v[i] * fmaf(v[i], hi ? sb[i].z : sb[i].x, hi ? sb[i].w : sb[i].y);
      }
      return;
    }
  }
  v[0] = eval1_silu_direct_l1_nofb(1, v[0], r, tbl, ex_acc, tl_acc);
  v[1] = eval1_silu_direct_l1_nofb(1, v[1], r, tbl, ex_acc, tl_acc);
  v[2] = eval1_silu_direct_l1_nofb(1, v[2], r, tbl, ex_acc, tl_acc);
  v[3] = eval1_silu_direct_l1_nofb(1, v[3], r, tbl, ex_acc, tl_acc);
}

// Stage 6 Wave 6 100%-Branchless Zero-LDS 4K-Bucket (max_span=1 -> 1 k0/k1 round!) L1/L2 NeuTR Evaluators (0-ULP bit-exact!)
__device__ __forceinline__ void eval4_sigmoid_bl_l1_nofb(
    int is_neutr, float v[4], const FastSmemSplineRegs& r, const FastSplineTables& tbl,
    float* ex_acc, float* tl_acc) {
  if (!is_neutr) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = ref_sigmoid(v[i]);
    return;
  }
  if (__builtin_expect(branchless_smem_spline_ok(r) && tbl.bl_l1 != nullptr, 1)) {
    const BranchlessL1SplineBuf* __restrict__ bl =
        reinterpret_cast<const BranchlessL1SplineBuf*>(tbl.bl_l1) + r.l1_idx;
    if (__builtin_expect(bl->valid != 0, 1)) {
      st_bl_guard_vec<4>(v, r, ex_acc, tl_acc);
      const float inv_bw4 = r.inv_bw * (static_cast<float>(kBlL1Buckets) / static_cast<float>(kFastHintBuckets));
      int idx[4];
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float x = v[i];
        const int br = __float2int_rz((x - r.k_min) * inv_bw4) + 1;
        const int b = (x <= r.k_min) ? 0 : ((x >= r.k_max) ? (kBlL1Buckets + 1) : min(max(br, 1), kBlL1Buckets));
        idx[i] = static_cast<int>(__ldg(&bl->lo[b]));
      }
      float k0a[4], k1a[4];
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        k0a[i] = __ldg(&bl->k1[max(idx[i] - 1, 0)]);
        k1a[i] = __ldg(&bl->k1[idx[i]]);
      }
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        idx[i] += static_cast<int>(v[i] >= k1a[i]) - static_cast<int>(idx[i] > 0 && v[i] < k0a[i]);
      }
      if (__builtin_expect(bl->max_span >= 2, 0)) {
        float k1b[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) k1b[i] = __ldg(&bl->k1[idx[i]]);
        #pragma unroll
        for (int i = 0; i < 4; ++i) idx[i] += static_cast<int>(v[i] >= k1b[i]);
      }
      float2 p[4];
      #pragma unroll
      for (int i = 0; i < 4; ++i) p[i] = __ldg(&bl->sb[idx[i]]);
      #pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = fmaf(v[i], p[i].x, p[i].y);
      return;
    }
  }
  #pragma unroll 1
  for (int i = 0; i < 4; ++i) v[i] = eval1_sigmoid_direct_l1_nofb(1, v[i], r, tbl, ex_acc, tl_acc);
}

__device__ __forceinline__ void eval4_silu_bl_l1_nofb(
    int is_neutr, float v[4], const FastSmemSplineRegs& r, const FastSplineTables& tbl,
    float* ex_acc, float* tl_acc) {
  if (!is_neutr) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = ref_silu(v[i]);
    return;
  }
  if (__builtin_expect(branchless_smem_spline_ok(r) && tbl.bl_l1 != nullptr, 1)) {
    const BranchlessL1SplineBuf* __restrict__ bl =
        reinterpret_cast<const BranchlessL1SplineBuf*>(tbl.bl_l1) + r.l1_idx;
    if (__builtin_expect(bl->valid != 0, 1)) {
      st_bl_guard_vec<4>(v, r, ex_acc, tl_acc);
      const float inv_bw4 = r.inv_bw * (static_cast<float>(kBlL1Buckets) / static_cast<float>(kFastHintBuckets));
      int idx[4];
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float x = v[i];
        const int br = __float2int_rz((x - r.k_min) * inv_bw4) + 1;
        const int b = (x <= r.k_min) ? 0 : ((x >= r.k_max) ? (kBlL1Buckets + 1) : min(max(br, 1), kBlL1Buckets));
        idx[i] = static_cast<int>(__ldg(&bl->lo[b]));
      }
      float k0a[4], k1a[4];
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        k0a[i] = __ldg(&bl->k1[max(idx[i] - 1, 0)]);
        k1a[i] = __ldg(&bl->k1[idx[i]]);
      }
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        idx[i] += static_cast<int>(v[i] >= k1a[i]) - static_cast<int>(idx[i] > 0 && v[i] < k0a[i]);
      }
      if (__builtin_expect(bl->max_span >= 2, 0)) {
        float k1b[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) k1b[i] = __ldg(&bl->k1[idx[i]]);
        #pragma unroll
        for (int i = 0; i < 4; ++i) idx[i] += static_cast<int>(v[i] >= k1b[i]);
      }
      float2 p[4];
      #pragma unroll
      for (int i = 0; i < 4; ++i) p[i] = __ldg(&bl->sb[idx[i]]);
      #pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = v[i] * fmaf(v[i], p[i].x, p[i].y);
      return;
    }
  }
  #pragma unroll 1
  for (int i = 0; i < 4; ++i) v[i] = eval1_silu_direct_l1_nofb(1, v[i], r, tbl, ex_acc, tl_acc);
}

__device__ __forceinline__ float eval1_sigmoid_bl_l1_nofb(
    int is_neutr, float x, const FastSmemSplineRegs& r, const FastSplineTables& tbl,
    float* ex_acc, float* tl_acc) {
  if (!is_neutr) return ref_sigmoid(x);
  if (__builtin_expect(branchless_smem_spline_ok(r) && tbl.bl_l1 != nullptr, 1)) {
    const BranchlessL1SplineBuf* __restrict__ bl =
        reinterpret_cast<const BranchlessL1SplineBuf*>(tbl.bl_l1) + r.l1_idx;
    if (__builtin_expect(bl->valid != 0, 1)) {
      st_bl_guard_scalar(x, r, ex_acc, tl_acc);
      const float inv_bw4 = r.inv_bw * (static_cast<float>(kBlL1Buckets) / static_cast<float>(kFastHintBuckets));
      const int br = __float2int_rz((x - r.k_min) * inv_bw4) + 1;
      const int b  = (x <= r.k_min) ? 0 : ((x >= r.k_max) ? (kBlL1Buckets + 1) : min(max(br, 1), kBlL1Buckets));
      int idx = static_cast<int>(__ldg(&bl->lo[b]));
      const float k0 = __ldg(&bl->k1[max(idx - 1, 0)]);
      const float k1 = __ldg(&bl->k1[idx]);
      idx += static_cast<int>(x >= k1) - static_cast<int>(idx > 0 && x < k0);
      if (__builtin_expect(bl->max_span >= 2, 0)) idx += static_cast<int>(x >= __ldg(&bl->k1[idx]));
      const float2 p = __ldg(&bl->sb[idx]);
      return fmaf(x, p.x, p.y);
    }
  }
  return eval1_sigmoid_direct_l1_nofb(1, x, r, tbl, ex_acc, tl_acc);
}

__device__ __forceinline__ float eval1_silu_bl_l1_nofb(
    int is_neutr, float x, const FastSmemSplineRegs& r, const FastSplineTables& tbl,
    float* ex_acc, float* tl_acc) {
  if (!is_neutr) return ref_silu(x);
  if (__builtin_expect(branchless_smem_spline_ok(r) && tbl.bl_l1 != nullptr, 1)) {
    const BranchlessL1SplineBuf* __restrict__ bl =
        reinterpret_cast<const BranchlessL1SplineBuf*>(tbl.bl_l1) + r.l1_idx;
    if (__builtin_expect(bl->valid != 0, 1)) {
      st_bl_guard_scalar(x, r, ex_acc, tl_acc);
      const float inv_bw4 = r.inv_bw * (static_cast<float>(kBlL1Buckets) / static_cast<float>(kFastHintBuckets));
      const int br = __float2int_rz((x - r.k_min) * inv_bw4) + 1;
      const int b  = (x <= r.k_min) ? 0 : ((x >= r.k_max) ? (kBlL1Buckets + 1) : min(max(br, 1), kBlL1Buckets));
      int idx = static_cast<int>(__ldg(&bl->lo[b]));
      const float k0 = __ldg(&bl->k1[max(idx - 1, 0)]);
      const float k1 = __ldg(&bl->k1[idx]);
      idx += static_cast<int>(x >= k1) - static_cast<int>(idx > 0 && x < k0);
      if (__builtin_expect(bl->max_span >= 2, 0)) idx += static_cast<int>(x >= __ldg(&bl->k1[idx]));
      const float2 p = __ldg(&bl->sb[idx]);
      return x * fmaf(x, p.x, p.y);
    }
  }
  return eval1_silu_direct_l1_nofb(1, x, r, tbl, ex_acc, tl_acc);
}

__device__ __forceinline__ float eval1_exp_bl_l1_nofb(
    int is_neutr, float x, const FastSmemSplineRegs& r, const FastSplineTables& tbl,
    float* ex_acc, float* tl_acc) {
  if (!is_neutr) return expf(x);
  if (__builtin_expect(branchless_smem_spline_ok(r) && tbl.bl_l1 != nullptr, 1)) {
    const BranchlessL1SplineBuf* __restrict__ bl =
        reinterpret_cast<const BranchlessL1SplineBuf*>(tbl.bl_l1) + r.l1_idx;
    if (__builtin_expect(bl->valid != 0, 1)) {
      st_bl_guard_scalar(x, r, ex_acc, tl_acc);
      if (__builtin_expect(x <= r.k_min, 0)) return r.v_first;
      if (__builtin_expect(x >= r.k_max, 0)) return r.v_last;
      const float inv_bw4 = r.inv_bw * (static_cast<float>(kBlL1Buckets) / static_cast<float>(kFastHintBuckets));
      const int br = __float2int_rz((x - r.k_min) * inv_bw4) + 1;
      const int b  = min(max(br, 1), kBlL1Buckets);
      int idx = static_cast<int>(__ldg(&bl->lo[b]));
      const float k0 = __ldg(&bl->k1[max(idx - 1, 0)]);
      const float k1 = __ldg(&bl->k1[idx]);
      idx += static_cast<int>(x >= k1) - static_cast<int>(idx > 0 && x < k0);
      if (__builtin_expect(bl->max_span >= 2, 0)) idx += static_cast<int>(x >= __ldg(&bl->k1[idx]));
      const float2 p = __ldg(&bl->sb[idx]);
      return fmaf(x, p.x, p.y);
    }
  }
  return eval1_exp_direct_l1_nofb(1, x, r, tbl, ex_acc, tl_acc);
}

// Wave 9K: 2-Way Interleaved Compact 15 KiB bl_l1 Exp (halves dependent DRAM latency from 6 -> 3 rounds, 1 fallback!)
__device__ __forceinline__ void eval2_exp_bl_l1_nofb(
    int is_neutr, float& v0, float& v1, const FastSmemSplineRegs& r, const FastSplineTables& tbl,
    bool en0, bool en1, float* ex_acc, float* tl_acc) {
  if (!is_neutr) {
    if (en0) v0 = expf(v0);
    if (en1) v1 = expf(v1);
    return;
  }
  if (__builtin_expect(branchless_smem_spline_ok(r) && tbl.bl_l1 != nullptr, 1)) {
    const BranchlessL1SplineBuf* __restrict__ bl =
        reinterpret_cast<const BranchlessL1SplineBuf*>(tbl.bl_l1) + r.l1_idx;
    if (__builtin_expect(bl->valid != 0, 1)) {
      const float x0 = en0 ? v0 : 0.0f;
      const float x1 = en1 ? v1 : 0.0f;
      if (en0) st_bl_guard_scalar(x0, r, ex_acc, tl_acc);
      if (en1) st_bl_guard_scalar(x1, r, ex_acc, tl_acc);
      const bool lo0 = (x0 <= r.k_min);
      const bool lo1 = (x1 <= r.k_min);
      const bool hi0_c = (x0 >= r.k_max);
      const bool hi1_c = (x1 >= r.k_max);
      const float inv_bw4 = r.inv_bw * (static_cast<float>(kBlL1Buckets) / static_cast<float>(kFastHintBuckets));
      const int b0 = lo0 ? 0 : (hi0_c ? (kBlL1Buckets + 1) : min(max(__float2int_rz((x0 - r.k_min) * inv_bw4) + 1, 1), kBlL1Buckets));
      const int b1 = lo1 ? 0 : (hi1_c ? (kBlL1Buckets + 1) : min(max(__float2int_rz((x1 - r.k_min) * inv_bw4) + 1, 1), kBlL1Buckets));
      int idx0 = static_cast<int>(__ldg(&bl->lo[b0]));
      int idx1 = static_cast<int>(__ldg(&bl->lo[b1]));
      const float k0a0 = __ldg(&bl->k1[max(idx0 - 1, 0)]);
      const float k1a0 = __ldg(&bl->k1[idx0]);
      const float k0a1 = __ldg(&bl->k1[max(idx1 - 1, 0)]);
      const float k1a1 = __ldg(&bl->k1[idx1]);
      idx0 += static_cast<int>(x0 >= k1a0) - static_cast<int>(idx0 > 0 && x0 < k0a0);
      idx1 += static_cast<int>(x1 >= k1a1) - static_cast<int>(idx1 > 0 && x1 < k0a1);
      if (__builtin_expect(bl->max_span >= 2, 0)) {
        const float k1b0 = __ldg(&bl->k1[idx0]);
        const float k1b1 = __ldg(&bl->k1[idx1]);
        idx0 += static_cast<int>(x0 >= k1b0);
        idx1 += static_cast<int>(x1 >= k1b1);
      }
      const float2 p0 = __ldg(&bl->sb[idx0]);
      const float2 p1 = __ldg(&bl->sb[idx1]);
      if (en0) v0 = lo0 ? r.v_first : (hi0_c ? r.v_last : fmaf(x0, p0.x, p0.y));
      if (en1) v1 = lo1 ? r.v_first : (hi1_c ? r.v_last : fmaf(x1, p1.x, p1.y));
      return;
    }
  }
  float vv[2] = {v0, v1};
  const bool en[2] = {en0, en1};
  #pragma unroll 1
  for (int i = 0; i < 2; ++i) {
    if (en[i]) vv[i] = eval1_exp_direct_l1_nofb(1, vv[i], r, tbl, ex_acc, tl_acc);
  }
  v0 = vv[0]; v1 = vv[1];
}

// Wave 9L: 2-Way 1-Round Flat L1/L2 Exp (1 DRAM/L2 round-trip for both elements vs 3-6!)
__device__ __forceinline__ void eval2_exp_flat_l1_nofb(
    int is_neutr, float& v0, float& v1, const FastSmemSplineRegs& r, const FastSplineTables& tbl,
    bool en0, bool en1, float* ex_acc, float* tl_acc) {
  if (!is_neutr) {
    if (en0) v0 = expf(v0);
    if (en1) v1 = expf(v1);
    return;
  }
  if (__builtin_expect(branchless_smem_spline_ok(r) && tbl.flat_l1 != nullptr, 1)) {
    const FlatBlL1SplineBuf* __restrict__ fl =
        reinterpret_cast<const FlatBlL1SplineBuf*>(tbl.flat_l1) + r.l1_idx;
    if (__builtin_expect(fl->valid != 0, 1)) {
      const float x0 = en0 ? v0 : 0.0f;
      const float x1 = en1 ? v1 : 0.0f;
      if (en0) st_bl_guard_scalar(x0, r, ex_acc, tl_acc);
      if (en1) st_bl_guard_scalar(x1, r, ex_acc, tl_acc);
      const bool lo0 = (x0 <= r.k_min);
      const bool lo1 = (x1 <= r.k_min);
      const bool hi0_c = (x0 >= r.k_max);
      const bool hi1_c = (x1 >= r.k_max);
      const float inv_bw4 = r.inv_bw * (static_cast<float>(kBlL1Buckets) / static_cast<float>(kFastHintBuckets));
      const int b0 = lo0 ? 0 : (hi0_c ? (kBlL1Buckets + 1) : min(max(__float2int_rz((x0 - r.k_min) * inv_bw4) + 1, 1), kBlL1Buckets));
      const int b1 = lo1 ? 0 : (hi1_c ? (kBlL1Buckets + 1) : min(max(__float2int_rz((x1 - r.k_min) * inv_bw4) + 1, 1), kBlL1Buckets));
      const float4 sb0 = __ldg(&fl->sb01[b0]);
      const float  k10 = __ldg(&fl->k1[b0]);
      const float4 sb1 = __ldg(&fl->sb01[b1]);
      const float  k11 = __ldg(&fl->k1[b1]);
      const bool hi0 = (x0 >= k10);
      const bool hi1 = (x1 >= k11);
      if (en0) v0 = lo0 ? r.v_first : (hi0_c ? r.v_last : fmaf(x0, hi0 ? sb0.z : sb0.x, hi0 ? sb0.w : sb0.y));
      if (en1) v1 = lo1 ? r.v_first : (hi1_c ? r.v_last : fmaf(x1, hi1 ? sb1.z : sb1.x, hi1 ? sb1.w : sb1.y));
      return;
    }
  }
  eval2_exp_bl_l1_nofb(1, v0, v1, r, tbl, en0, en1, ex_acc, tl_acc);
}

// Wave 9H: 1-Round Scalar & 4-Way Flat L1/L2 NeuTR Evaluators (1 DRAM/L2 round-trip vs 3-4 dependent loads, 0-ULP exact!)
__device__ __forceinline__ float eval1_sigmoid_flat_l1_nofb(
    int is_neutr, float x, const FastSmemSplineRegs& r, const FastSplineTables& tbl,
    float* ex_acc, float* tl_acc) {
  if (!is_neutr) return ref_sigmoid(x);
  if (__builtin_expect(branchless_smem_spline_ok(r) && tbl.flat_l1 != nullptr, 1)) {
    const FlatBlL1SplineBuf* __restrict__ fl =
        reinterpret_cast<const FlatBlL1SplineBuf*>(tbl.flat_l1) + r.l1_idx;
    if (__builtin_expect(fl->valid != 0, 1)) {
      st_bl_guard_scalar(x, r, ex_acc, tl_acc);
      const float inv_bw4 = r.inv_bw * (static_cast<float>(kBlL1Buckets) / static_cast<float>(kFastHintBuckets));
      const int br = __float2int_rz((x - r.k_min) * inv_bw4) + 1;
      const int b  = (x <= r.k_min) ? 0 : ((x >= r.k_max) ? (kBlL1Buckets + 1) : min(max(br, 1), kBlL1Buckets));
      const float4 sb = __ldg(&fl->sb01[b]);
      const float k1a = __ldg(&fl->k1[b]);
      const bool hi = (x >= k1a);
      return fmaf(x, hi ? sb.z : sb.x, hi ? sb.w : sb.y);
    }
  }
  return eval1_sigmoid_bl_l1_nofb(1, x, r, tbl, ex_acc, tl_acc);
}

__device__ __forceinline__ float eval1_silu_flat_l1_nofb(
    int is_neutr, float x, const FastSmemSplineRegs& r, const FastSplineTables& tbl,
    float* ex_acc, float* tl_acc) {
  if (!is_neutr) return ref_silu(x);
  if (__builtin_expect(branchless_smem_spline_ok(r) && tbl.flat_l1 != nullptr, 1)) {
    const FlatBlL1SplineBuf* __restrict__ fl =
        reinterpret_cast<const FlatBlL1SplineBuf*>(tbl.flat_l1) + r.l1_idx;
    if (__builtin_expect(fl->valid != 0, 1)) {
      st_bl_guard_scalar(x, r, ex_acc, tl_acc);
      const float inv_bw4 = r.inv_bw * (static_cast<float>(kBlL1Buckets) / static_cast<float>(kFastHintBuckets));
      const int br = __float2int_rz((x - r.k_min) * inv_bw4) + 1;
      const int b  = (x <= r.k_min) ? 0 : ((x >= r.k_max) ? (kBlL1Buckets + 1) : min(max(br, 1), kBlL1Buckets));
      const float4 sb = __ldg(&fl->sb01[b]);
      const float k1a = __ldg(&fl->k1[b]);
      const bool hi = (x >= k1a);
      return x * fmaf(x, hi ? sb.z : sb.x, hi ? sb.w : sb.y);
    }
  }
  return eval1_silu_bl_l1_nofb(1, x, r, tbl, ex_acc, tl_acc);
}

__device__ __forceinline__ float eval1_exp_flat_l1_nofb(
    int is_neutr, float x, const FastSmemSplineRegs& r, const FastSplineTables& tbl,
    float* ex_acc, float* tl_acc) {
  if (!is_neutr) return expf(x);
  if (__builtin_expect(branchless_smem_spline_ok(r) && tbl.flat_l1 != nullptr, 1)) {
    const FlatBlL1SplineBuf* __restrict__ fl =
        reinterpret_cast<const FlatBlL1SplineBuf*>(tbl.flat_l1) + r.l1_idx;
    if (__builtin_expect(fl->valid != 0, 1)) {
      st_bl_guard_scalar(x, r, ex_acc, tl_acc);
      if (__builtin_expect(x <= r.k_min, 0)) return r.v_first;
      if (__builtin_expect(x >= r.k_max, 0)) return r.v_last;
      const float inv_bw4 = r.inv_bw * (static_cast<float>(kBlL1Buckets) / static_cast<float>(kFastHintBuckets));
      const int br = __float2int_rz((x - r.k_min) * inv_bw4) + 1;
      const int b  = min(max(br, 1), kBlL1Buckets);
      const float4 sb = __ldg(&fl->sb01[b]);
      const float k1a = __ldg(&fl->k1[b]);
      const bool hi = (x >= k1a);
      return fmaf(x, hi ? sb.z : sb.x, hi ? sb.w : sb.y);
    }
  }
  return eval1_exp_bl_l1_nofb(1, x, r, tbl, ex_acc, tl_acc);
}

__device__ __forceinline__ void eval4_exp_flat_l1_nofb(
    int is_neutr, float v[4], const FastSmemSplineRegs& r, const FastSplineTables& tbl,
    float* ex_acc, float* tl_acc) {
  if (!is_neutr) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = expf(v[i]);
    return;
  }
  if (__builtin_expect(branchless_smem_spline_ok(r) && tbl.flat_l1 != nullptr, 1)) {
    const FlatBlL1SplineBuf* __restrict__ fl =
        reinterpret_cast<const FlatBlL1SplineBuf*>(tbl.flat_l1) + r.l1_idx;
    if (__builtin_expect(fl->valid != 0, 1)) {
      st_bl_guard_vec<4>(v, r, ex_acc, tl_acc);
      const float inv_bw4 = r.inv_bw * (static_cast<float>(kBlL1Buckets) / static_cast<float>(kFastHintBuckets));
      int bv[4];
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float x = v[i];
        const int br = __float2int_rz((x - r.k_min) * inv_bw4) + 1;
        bv[i] = (x <= r.k_min) ? 0 : ((x >= r.k_max) ? (kBlL1Buckets + 1) : min(max(br, 1), kBlL1Buckets));
      }
      float4 sb[4]; float k1a[4];
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        sb[i]  = __ldg(&fl->sb01[bv[i]]);
        k1a[i] = __ldg(&fl->k1[bv[i]]);
      }
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const bool hi = (v[i] >= k1a[i]);
        v[i] = fmaf(v[i], hi ? sb[i].z : sb[i].x, hi ? sb[i].w : sb[i].y);
      }
      return;
    }
  }
  #pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = eval1_exp_bl_l1_nofb(1, v[i], r, tbl, ex_acc, tl_acc);
}

// 4-way ILP + scalar branchless exp_neg over compact 11.4 KiB BranchlessSmemSplineBuf in LDS (zero L1D conflict!)
__device__ __forceinline__ float eval1_exp_bl_ptr_nofb(
    int is_neutr, float x, const FastSmemSplineRegs& r,
    const BranchlessSmemSplineBuf* __restrict__ bl,
    float* ex_acc, float* tl_acc) {
  if (!is_neutr) return expf(x);
  st_bl_guard_scalar(x, r, ex_acc, tl_acc);
  const int br = __float2int_rz((x - r.k_min) * r.inv_bw) + 1;
  const int b  = (x <= r.k_min) ? 0 : ((x >= r.k_max) ? (kFastHintBuckets + 1) : min(max(br, 1), kFastHintBuckets));
  int idx = static_cast<int>(bl->lo[b]);
  const float k0 = bl->k1[max(idx - 1, 0)];
  const float k1 = bl->k1[idx];
  idx += static_cast<int>(x >= k1) - static_cast<int>(idx > 0 && x < k0);
  idx += static_cast<int>(x >= bl->k1[idx]);
  const float2 p = bl->sb[idx];
  return fmaf(x, p.x, p.y);
}

__device__ __forceinline__ void eval4_exp_bl_ptr_nofb(
    int is_neutr, float v[4], const FastSmemSplineRegs& r,
    const BranchlessSmemSplineBuf* __restrict__ bl,
    float* ex_acc, float* tl_acc) {
  if (!is_neutr) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = expf(v[i]);
    return;
  }
  st_bl_guard_vec<4>(v, r, ex_acc, tl_acc);
  int idx[4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float x = v[i];
    const int br = __float2int_rz((x - r.k_min) * r.inv_bw) + 1;
    const int b = (x <= r.k_min) ? 0 : ((x >= r.k_max) ? (kFastHintBuckets + 1) : min(max(br, 1), kFastHintBuckets));
    idx[i] = static_cast<int>(bl->lo[b]);
  }
  float k0a[4], k1a[4], k1b[4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    k0a[i] = bl->k1[max(idx[i] - 1, 0)];
    k1a[i] = bl->k1[idx[i]];
  }
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    idx[i] += static_cast<int>(v[i] >= k1a[i]) - static_cast<int>(idx[i] > 0 && v[i] < k0a[i]);
  }
  #pragma unroll
  for (int i = 0; i < 4; ++i) k1b[i] = bl->k1[idx[i]];
  #pragma unroll
  for (int i = 0; i < 4; ++i) idx[i] += static_cast<int>(v[i] >= k1b[i]);
  float2 p[4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) p[i] = bl->sb[idx[i]];
  #pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = fmaf(v[i], p[i].x, p[i].y);
}

// 8-way ILP branchless exp_neg evaluator (caller passes 0.0f for masked lanes & masks output to 0.0f!)
__device__ __forceinline__ void eval8_exp_bl_smem(
    int is_neutr, float v[8], const FastSmemSplineRegs& r,
    const FastOrBlSmemSplineBuf* __restrict__ buf, const FastSplineTables& tbl,
    float* ex_acc, float* tl_acc) {
  if (!is_neutr) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = expf(v[i]);
    return;
  }
  if (__builtin_expect(branchless_smem_spline_ok(r), 1)) {
    st_bl_guard_vec<8>(v, r, ex_acc, tl_acc);
    int idx[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float x = v[i];
      const int br = __float2int_rz((x - r.k_min) * r.inv_bw) + 1;
      const int b = (x <= r.k_min) ? 0 : ((x >= r.k_max) ? (kFastHintBuckets + 1) : min(max(br, 1), kFastHintBuckets));
      idx[i] = static_cast<int>(buf->bl.lo[b]);
    }
    float k0a[8], k1a[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      k0a[i] = buf->bl.k1[max(idx[i] - 1, 0)];
      k1a[i] = buf->bl.k1[idx[i]];
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      idx[i] += static_cast<int>(v[i] >= k1a[i]) - static_cast<int>(idx[i] > 0 && v[i] < k0a[i]);
    }
    float k1b[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) k1b[i] = buf->bl.k1[idx[i]];
    #pragma unroll
    for (int i = 0; i < 8; ++i) idx[i] += static_cast<int>(v[i] >= k1b[i]);
    float2 p[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) p[i] = buf->bl.sb[idx[i]];
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = fmaf(v[i], p[i].x, p[i].y);
    return;
  }
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float3 fb = eval_fast_exp_smem_fb(v[i], r.tbl_idx, &buf->orig, tbl.meta, tbl.segs, tbl.hints, tbl.direct);
    if (ex_acc) *ex_acc += fb.y;
    if (tl_acc) *tl_acc += fb.z;
    v[i] = fb.x;
  }
}

// 4-way ILP branchless sigmoid evaluator (full (-inf, +inf) domain with lo & hi sentinels + exact guards!)
__device__ __forceinline__ void eval4_sigmoid_bl_smem(
    int is_neutr, float v[4], const FastSmemSplineRegs& r,
    const FastOrBlSmemSplineBuf* __restrict__ buf, const FastSplineTables& tbl,
    float* ex_acc, float* tl_acc) {
  if (!is_neutr) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = ref_sigmoid(v[i]);
    return;
  }
  if (__builtin_expect(branchless_smem_spline_ok(r), 1)) {
    st_bl_guard_vec<4>(v, r, ex_acc, tl_acc);
    int idx[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float x = v[i];
      const int br = __float2int_rz((x - r.k_min) * r.inv_bw) + 1;
      const int b = (x <= r.k_min) ? 0 : ((x >= r.k_max) ? (kFastHintBuckets + 1) : min(max(br, 1), kFastHintBuckets));
      idx[i] = static_cast<int>(buf->bl.lo[b]);
    }
    float k0a[4], k1a[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      k0a[i] = buf->bl.k1[max(idx[i] - 1, 0)];
      k1a[i] = buf->bl.k1[idx[i]];
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      idx[i] += static_cast<int>(v[i] >= k1a[i]) - static_cast<int>(idx[i] > 0 && v[i] < k0a[i]);
    }
    float k1b[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) k1b[i] = buf->bl.k1[idx[i]];
    #pragma unroll
    for (int i = 0; i < 4; ++i) idx[i] += static_cast<int>(v[i] >= k1b[i]);
    float2 p[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) p[i] = buf->bl.sb[idx[i]];
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = fmaf(v[i], p[i].x, p[i].y);
    return;
  }
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float3 fb = eval_fast_sigmoid_smem_fb(v[i], r.tbl_idx, &buf->orig, tbl.meta, tbl.segs, tbl.hints, tbl.direct);
    if (ex_acc) *ex_acc += fb.y;
    if (tl_acc) *tl_acc += fb.z;
    v[i] = fb.x;
  }
}

// 4-way ILP branchless SiLU evaluator (x * hat(x), full (-inf, +inf) domain + exact guards!)
__device__ __forceinline__ void eval4_silu_bl_smem(
    int is_neutr, float v[4], const FastSmemSplineRegs& r,
    const FastOrBlSmemSplineBuf* __restrict__ buf, const FastSplineTables& tbl,
    float* ex_acc, float* tl_acc) {
  if (!is_neutr) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = ref_silu(v[i]);
    return;
  }
  if (__builtin_expect(branchless_smem_spline_ok(r), 1)) {
    st_bl_guard_vec<4>(v, r, ex_acc, tl_acc);
    int idx[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float x = v[i];
      const int br = __float2int_rz((x - r.k_min) * r.inv_bw) + 1;
      const int b = (x <= r.k_min) ? 0 : ((x >= r.k_max) ? (kFastHintBuckets + 1) : min(max(br, 1), kFastHintBuckets));
      idx[i] = static_cast<int>(buf->bl.lo[b]);
    }
    float k0a[4], k1a[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      k0a[i] = buf->bl.k1[max(idx[i] - 1, 0)];
      k1a[i] = buf->bl.k1[idx[i]];
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      idx[i] += static_cast<int>(v[i] >= k1a[i]) - static_cast<int>(idx[i] > 0 && v[i] < k0a[i]);
    }
    float k1b[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) k1b[i] = buf->bl.k1[idx[i]];
    #pragma unroll
    for (int i = 0; i < 4; ++i) idx[i] += static_cast<int>(v[i] >= k1b[i]);
    float2 p[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) p[i] = buf->bl.sb[idx[i]];
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = v[i] * fmaf(v[i], p[i].x, p[i].y);
    return;
  }
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float3 fb = eval_fast_silu_smem_fb(v[i], r.tbl_idx, &buf->orig, tbl.meta, tbl.segs, tbl.hints, tbl.direct);
    if (ex_acc) *ex_acc += fb.y;
    if (tl_acc) *tl_acc += fb.z;
    v[i] = fb.x;
  }
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
  v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
  v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
  v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
  v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
  v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
  return v;
}

__device__ __forceinline__ void warp_record_telemetry(float ex, float tl,
                                                      float* d_ex, float* d_tl, int ch) {
  if (!__any_sync(0xFFFFFFFFu, (ex != 0.0f) | (tl != 0.0f))) return;
  ex = warp_reduce_sum(ex);
  tl = warp_reduce_sum(tl);
  if ((threadIdx.x & 31) == 0) {
    if (ex != 0.0f && d_ex != nullptr) atomicAdd(d_ex + ch, ex);
    if (tl != 0.0f && d_tl != nullptr) atomicAdd(d_tl + ch, tl);
  }
}

// CTA-level telemetry reduction (1 atomicAdd per CTA instead of NWARPS -> 4x-8x less L2 contention in prefill!).
// Caller MUST guarantee all threads in the CTA execute this unconditionally.
template <int NWARPS>
__device__ __forceinline__ void cta_record_telemetry(float ex, float tl,
                                                     float* d_ex, float* d_tl, int ch) {
  __shared__ float s_ex[NWARPS];
  __shared__ float s_tl[NWARPS];
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  ex = warp_reduce_sum(ex);
  tl = warp_reduce_sum(tl);
  if (lane == 0) {
    s_ex[wid] = ex;
    s_tl[wid] = tl;
  }
  __syncthreads();
  if (wid == 0) {
    float tex = (lane < NWARPS) ? s_ex[lane] : 0.0f;
    float ttl = (lane < NWARPS) ? s_tl[lane] : 0.0f;
    #pragma unroll
    for (int off = (NWARPS >> 1); off > 0; off >>= 1) {
      tex += __shfl_down_sync(0xFFFFFFFFu, tex, off);
      ttl += __shfl_down_sync(0xFFFFFFFFu, ttl, off);
    }
    if (lane == 0) {
      if (tex != 0.0f && d_ex != nullptr) atomicAdd(d_ex + ch, tex);
      if (ttl != 0.0f && d_tl != nullptr) atomicAdd(d_tl + ch, ttl);
    }
  }
}
#endif

}  // namespace strata
