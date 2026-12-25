// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_nvfp4_tc.cuh (inside namespace glimmer_tc).
// =============================================================================
// Public Device-Side Single-Row Planar-P6 / Planar-8 Readers
//   Allows Rescore-64, SLMC01, and W2 shortlist builders to read rows directly
//   from `Nvfp4Matrix` (`h->lm_head`) with 0.0 error — deleting 721.4 MiB of
//   duplicate planar `d_lm_planar_q/sc`!
// =============================================================================

namespace detail {

template <typename XType>
__device__ __forceinline__ void load8_x_to_f2(
    const XType* __restrict__ x_row, int32_t k_loc, int32_t K, float2 out[4]) {
  if (k_loc + 8 <= K) {
    if constexpr (std::is_same_v<XType, float>) {
      const float4 a = __ldg(reinterpret_cast<const float4*>(x_row + k_loc));
      const float4 b = __ldg(reinterpret_cast<const float4*>(x_row + k_loc + 4));
      out[0] = make_float2(a.x, a.y);
      out[1] = make_float2(a.z, a.w);
      out[2] = make_float2(b.x, b.y);
      out[3] = make_float2(b.z, b.w);
    } else if constexpr (std::is_same_v<XType, __nv_bfloat16>) {
      const uint4 u = __ldg(reinterpret_cast<const uint4*>(x_row + k_loc));
      out[0] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
      out[1] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
      out[2] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
      out[3] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
    } else {
      const uint4 u = __ldg(reinterpret_cast<const uint4*>(x_row + k_loc));
      out[0] = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
      out[1] = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
      out[2] = __half22float2(*reinterpret_cast<const __half2*>(&u.z));
      out[3] = __half22float2(*reinterpret_cast<const __half2*>(&u.w));
    }
  } else {
    auto rd = [&](int32_t idx) -> float {
      if (idx >= K) return 0.0f;
      if constexpr (std::is_same_v<XType, float>) return __ldg(x_row + idx);
      else if constexpr (std::is_same_v<XType, __nv_bfloat16>) return __bfloat162float(__ldg(x_row + idx));
      else return __half2float(__ldg(x_row + idx));
    };
    out[0] = make_float2(rd(k_loc + 0), rd(k_loc + 1));
    out[1] = make_float2(rd(k_loc + 2), rd(k_loc + 3));
    out[2] = make_float2(rd(k_loc + 4), rd(k_loc + 5));
    out[3] = make_float2(rd(k_loc + 6), rd(k_loc + 7));
  }
}

}  // namespace detail

// Warp-cooperative exact dot product of one row `row` in an `Nvfp4Matrix`
// (Planar-P6 OR Planar-8) with `x_row[K]` (float, __nv_bfloat16, or __half).
// Must be invoked by all 32 lanes of a warp; returns the final scaled dot
// product `(sum_k dequant(W[row, k]) * x_row[k]) * scale_2` on all 32 lanes.
template <typename XType>
__device__ __forceinline__ float warp_dot_nvfp4_p6_row(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t row,
    int32_t K,
    int32_t n_k128,
    int32_t n_k256,
    bool is_p6,
    uint8_t p6_base_off,
    float scale_2,
    const XType* __restrict__ x_row) {
  if (row < 0 || K <= 0) return 0.0f;
  const int lane     = static_cast<int>(threadIdx.x) & 31;
  const int rg       = row >> 4;
  const int r_loc    = row & 15;
  const int grp      = r_loc & 7;
  const int row_half = r_loc >> 3;
  const int s_idx    = (grp << 1) | row_half;
  const uint32_t bo4 = is_p6 ? (static_cast<uint32_t>(p6_base_off) * 0x01010101u) : 0u;

  const int k128_step = lane >> 2;  // 0..7 -> 8 consecutive k128 tiles (1024 elems) per warp iter
  const int t4        = lane & 3;   // 0..3 -> 4 consecutive lane_q (128B coalesced line!)
  const int lane_q    = (grp << 2) | t4;
  const int b16_hi    = t4 >> 1;
  const int sh_lo     = b16_hi * 8;
  const int sh_hi     = (b16_hi + 2) * 8;

  float acc = 0.0f;
  for (int k128_base = 0; k128_base < n_k128; k128_base += 8) {
    const int k128 = k128_base + k128_step;
    if (k128 < n_k128) {
      const int k256  = k128 >> 1;
      const int k_odd = k128 & 1;

      uint4 sfa;
      if (is_p6) {
        const uint32_t* tp = reinterpret_cast<const uint32_t*>(
            s_tiles + static_cast<size_t>(rg * n_k256 + k256) * 192ull);
        sfa = detail::nvfp4_p6_unpack16(
            __ldg(tp + s_idx), __ldg(tp + 16 + s_idx), __ldg(tp + 32 + s_idx), bo4);
      } else {
        const uint4* tp = reinterpret_cast<const uint4*>(
            s_tiles + static_cast<size_t>(rg * n_k256 + k256) * 256ull);
        sfa = __ldg(tp + s_idx);
      }
      const uint32_t sc0 = k_odd ? sfa.z : sfa.x;
      const uint32_t sc1 = k_odd ? sfa.w : sfa.y;

      const float sa = detail::ue4m3_to_f32(static_cast<uint8_t>(sc0 >> sh_lo));
      const float sb = detail::ue4m3_to_f32(static_cast<uint8_t>(sc0 >> sh_hi));
      const float sc = detail::ue4m3_to_f32(static_cast<uint8_t>(sc1 >> sh_lo));
      const float sd = detail::ue4m3_to_f32(static_cast<uint8_t>(sc1 >> sh_hi));

      const uint4* qp = reinterpret_cast<const uint4*>(
          q_tiles + static_cast<size_t>(rg * n_k128 + k128) * 1024ull);
      const uint4 q0 = __ldg(qp + lane_q * 2 + 0);
      const uint4 q1 = __ldg(qp + lane_q * 2 + 1);
      const uint32_t wa = row_half ? q0.y : q0.x;
      const uint32_t wb = row_half ? q0.w : q0.z;
      const uint32_t wc = row_half ? q1.y : q1.x;
      const uint32_t wd = row_half ? q1.w : q1.z;

      const int k_loc = (k128 << 7) + (t4 << 3);
      float2 xv[4];
      detail::load8_x_to_f2(x_row, k_loc +  0, K, xv);
      acc = fmaf(detail::dot8_fp4_bf16(wa, xv), sa, acc);
      detail::load8_x_to_f2(x_row, k_loc + 32, K, xv);
      acc = fmaf(detail::dot8_fp4_bf16(wb, xv), sb, acc);
      detail::load8_x_to_f2(x_row, k_loc + 64, K, xv);
      acc = fmaf(detail::dot8_fp4_bf16(wc, xv), sc, acc);
      detail::load8_x_to_f2(x_row, k_loc + 96, K, xv);
      acc = fmaf(detail::dot8_fp4_bf16(wd, xv), sd, acc);
    }
  }
  return detail::warp_reduce_sum(acc) * scale_2;
}

// Convenience overload accepting `Nvfp4Matrix` directly (handles segment scale_2!).
template <typename XType>
__device__ __forceinline__ float warp_dot_nvfp4_p6_row(
    const Nvfp4Matrix& W,
    int32_t row,
    const XType* __restrict__ x_row) {
  if (row < 0 || row >= W.N) return 0.0f;
  return warp_dot_nvfp4_p6_row<XType>(
      W.q_tiles, W.s_tiles, row, W.K, W.n_k128_tiles, W.n_k256_tiles,
      W.is_p6 != 0u, W.p6_base_off, W.seg_desc.get(row), x_row);
}

// Single-thread exact reader of 16-element NVFP4 block `(row, blk16)` directly from
// `Nvfp4Matrix` Planar-P6 / Planar-8 tiles (useful for W2 shortlist builder & SLMC01!).
__device__ __forceinline__ void read_nvfp4_p6_row_block16(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t row, int32_t blk16,
    int32_t n_k128, int32_t n_k256,
    bool is_p6, uint8_t p6_base_off,
    uint2& q64_out, uint8_t& sc8_out) {
  const int rg       = row >> 4;
  const int r_loc    = row & 15;
  const int grp      = r_loc & 7;
  const int row_half = r_loc >> 3;
  const int s_idx    = (grp << 1) | row_half;
  const int k128     = blk16 >> 3;
  const int sub8     = blk16 & 7;   // 0..7 within k128 (8 blocks of 16)
  const int k256     = blk16 >> 4;
  const int sub16    = blk16 & 15;  // 0..15 within k256

  // Which 2 consecutive t4 lanes hold the 16 elements of `sub8`?
  // sub8 in {0,2,4,6} -> t4 = 0,1; sub8 in {1,3,5,7} -> t4 = 2,3
  // word slot inside (q0,q1): q0.x/y -> sub8={0,1}, q0.z/w -> {2,3}, q1.x/y -> {4,5}, q1.z/w -> {6,7}
  const int t4_base  = (sub8 & 1) << 1;
  const int word_grp = sub8 >> 1;  // 0..3
  const int lane_q0  = (grp << 2) | (t4_base + 0);
  const int lane_q1  = (grp << 2) | (t4_base + 1);
  const uint4* qp = reinterpret_cast<const uint4*>(
      q_tiles + static_cast<size_t>(rg * n_k128 + k128) * 1024ull);
  const int q_half = word_grp >> 1;  // 0 -> q0, 1 -> q1
  const int q_pair = word_grp & 1;   // 0 -> .x/.y, 1 -> .z/.w
  const uint4 qa = __ldg(qp + lane_q0 * 2 + q_half);
  const uint4 qb = __ldg(qp + lane_q1 * 2 + q_half);
  auto pick = [&](const uint4& q) -> uint32_t {
    if (q_pair == 0) return row_half ? q.y : q.x;
    return row_half ? q.w : q.z;
  };
  q64_out = make_uint2(pick(qa), pick(qb));

  if (is_p6) {
    const uint32_t bo4 = static_cast<uint32_t>(p6_base_off) * 0x01010101u;
    const uint32_t* tp = reinterpret_cast<const uint32_t*>(
        s_tiles + static_cast<size_t>(rg * n_k256 + k256) * 192ull);
    const uint4 sfa = detail::nvfp4_p6_unpack16(
        __ldg(tp + s_idx), __ldg(tp + 16 + s_idx), __ldg(tp + 32 + s_idx), bo4);
    const uint32_t sw = (sub16 < 4) ? sfa.x : (sub16 < 8) ? sfa.y : (sub16 < 12) ? sfa.z : sfa.w;
    sc8_out = static_cast<uint8_t>(sw >> ((sub16 & 3) << 3));
  } else {
    const uint8_t* bp = s_tiles + static_cast<size_t>(rg * n_k256 + k256) * 256ull + s_idx * 16;
    sc8_out = __ldg(bp + sub16);
  }
}

// =============================================================================
// Public Lifecycle & Repacker APIs
// =============================================================================

inline void free_nvfp4_matrix(Nvfp4Matrix* mat) {
  if (!mat) return;
  if (mat->q_tiles)    { cudaFree(mat->q_tiles);    mat->q_tiles = nullptr; }
  if (mat->s_tiles)    { cudaFree(mat->s_tiles);    mat->s_tiles = nullptr; }
  if (mat->row_id_map) { cudaFree(mat->row_id_map); mat->row_id_map = nullptr; }
  *mat = Nvfp4Matrix{};
}

inline void free_nvfp4_embed_table(Nvfp4EmbedTable* tbl) {
  if (!tbl) return;
  if (tbl->q_plane) { cudaFree(tbl->q_plane); tbl->q_plane = nullptr; }
  if (tbl->s_plane) { cudaFree(tbl->s_plane); tbl->s_plane = nullptr; }
  *tbl = Nvfp4EmbedTable{};
}

inline void free_nvfp4_act(Nvfp4ActMatrix* act) {
  if (!act) return;
  if (act->q)  { cudaFree(act->q);  act->q  = nullptr; }
  if (act->sc) { cudaFree(act->sc); act->sc = nullptr; }
  if (act->s2) { cudaFree(act->s2); act->s2 = nullptr; }
  *act = Nvfp4ActMatrix{};
}

inline cudaError_t alloc_nvfp4_act(int32_t max_M, int32_t K, Nvfp4ActMatrix* out) {
  if (!out || max_M <= 0 || K <= 0 || (K & 15) != 0) return cudaErrorInvalidValue;
  free_nvfp4_act(out);
  const int32_t K_pad = (K + 127) & ~127;
  out->M     = max_M;
  out->K     = K;
  out->K_pad = K_pad;
  cudaError_t err = cudaMalloc(&out->q, static_cast<size_t>(max_M) * (K_pad >> 1));
  if (err != cudaSuccess) { free_nvfp4_act(out); return err; }
  err = cudaMalloc(&out->sc, static_cast<size_t>(max_M) * (K_pad >> 4));
  if (err != cudaSuccess) { free_nvfp4_act(out); return err; }
  err = cudaMalloc(&out->s2, static_cast<size_t>(max_M) * sizeof(float));
  if (err != cudaSuccess) { free_nvfp4_act(out); return err; }
  return cudaSuccess;
}

inline void free_lm_head_workspace(LmHeadWorkspace* ws) {
  if (!ws) return;
  if (ws->d_argmax_keys)  { cudaFree(ws->d_argmax_keys);  ws->d_argmax_keys  = nullptr; }
  if (ws->d_partial_topk) { cudaFree(ws->d_partial_topk); ws->d_partial_topk = nullptr; }
  *ws = LmHeadWorkspace{};
}

inline cudaError_t alloc_lm_head_workspace(
    int32_t max_M, int32_t max_V, int32_t max_K, LmHeadWorkspace* ws) {
  if (!ws || max_M <= 0 || max_V <= 0) return cudaErrorInvalidValue;
  free_lm_head_workspace(ws);
  const int32_t max_gx = (max_V + 63) / 64;
  ws->max_M      = max_M;
  ws->max_grid_x = max_gx;
  ws->max_K      = (max_K < 1) ? 1 : max_K;
  cudaError_t err = cudaMalloc(&ws->d_argmax_keys, static_cast<size_t>(max_M) * sizeof(uint64_t));
  if (err != cudaSuccess) { free_lm_head_workspace(ws); return err; }
  if (ws->max_K > 1) {
    // Exact per-CTA top-K extraction emits `topk <= max_K` keys per CTA
    err = cudaMalloc(&ws->d_partial_topk,
                     static_cast<size_t>(max_M) * static_cast<size_t>(max_gx) *
                     static_cast<size_t>(ws->max_K) * sizeof(uint64_t));
    if (err != cudaSuccess) { free_lm_head_workspace(ws); return err; }
  }
  return cudaSuccess;
}

// GPU-accelerated load-time repacker (auto-selects lossless Planar-P6 when span<=63, else Planar-8!)
// Streams in chunks of <= 16384 rows to keep temporary staging VRAM <= ~64 MiB even for V=202,048!
inline cudaError_t repack_nvfp4_matrix(
    const HostNvfp4Segment* segs,
    int32_t num_segs,
    int32_t K,
    bool allow_p6,
    bool is_w4a4_trained,
    Nvfp4Matrix* out,
    cudaStream_t stream = nullptr,
    bool allow_sm86_stride4 = false) {
  if (!segs || num_segs <= 0 || num_segs > kMaxFusedSegments || K <= 0 || (K & 15) != 0 || !out) {
    return cudaErrorInvalidValue;
  }
  *out = Nvfp4Matrix{};

  int32_t total_N = 0;
  uint8_t min_sc = 255u, max_sc = 0u;
  bool all_s2_equal = true;
  const float first_s2 = segs[0].scale_2;
  const size_t sc_rb = static_cast<size_t>(K >> 4);
  const size_t q_rb  = static_cast<size_t>(K >> 1);

  SegmentScale2Desc sdesc{};
  sdesc.uniform_s2 = first_s2;

  for (int32_t i = 0; i < num_segs; ++i) {
    if (!segs[i].weight || !segs[i].weight_scale || segs[i].rows <= 0) return cudaErrorInvalidValue;
    total_N += segs[i].rows;
    sdesc.seg_end[i] = total_N;
    sdesc.seg_s2[i]  = segs[i].scale_2;
    if (segs[i].scale_2 != first_s2) all_s2_equal = false;

    if (allow_p6) {
      const size_t nbytes = static_cast<size_t>(segs[i].rows) * sc_rb;
      const uint8_t* p = segs[i].weight_scale;
      for (size_t j = 0; j < nbytes; ++j) {
        const uint8_t v = p[j];
        if (v < min_sc) min_sc = v;
        if (v > max_sc) max_sc = v;
      }
    }
  }
  sdesc.num_segments = all_s2_equal ? 1u : static_cast<uint8_t>(num_segs);

  const bool use_p6 = allow_p6 &&
                      (max_sc <= ::strata::p6::kP6MaxFiniteScaleByte) &&
                      (static_cast<int>(max_sc) - static_cast<int>(min_sc) <=
                       static_cast<int>(::strata::p6::kP6MaxCode));
  const bool use_s4 = allow_sm86_stride4 && sm86_stride4_enabled();
  const int32_t n_row_tiles = (total_N + 15) >> 4;
  const int32_t n_k128      = (K + 127) >> 7;
  const int32_t n_k256      = (K + 255) >> 8;

  out->N               = total_N;
  out->K               = K;
  out->n_row_tiles     = n_row_tiles;
  out->n_k128_tiles    = n_k128;
  out->n_k256_tiles    = n_k256;
  out->uniform_scale_2 = first_s2;
  out->input_scale     = segs[0].input_scale;
  out->is_p6           = use_p6 ? 1u : 0u;
  out->p6_base_off     = use_p6 ? min_sc : 0u;
  out->is_w4a4_trained = is_w4a4_trained ? 1u : 0u;
  out->is_sm86_stride4 = use_s4 ? 1u : 0u;
  out->seg_desc        = sdesc;

  cudaError_t err = cudaMalloc(&out->q_tiles, out->q_bytes());
  if (err != cudaSuccess) { *out = Nvfp4Matrix{}; return err; }
  err = cudaMalloc(&out->s_tiles, out->s_bytes());
  if (err != cudaSuccess) { free_nvfp4_matrix(out); return err; }

  // Chunked GPU staging (multiple of 16 rows <= 16384 rows -> <= 64 MiB staging VRAM!)
  const int32_t chunk_rows = std::min<int32_t>(
      ((total_N + 15) & ~15),
      std::max<int32_t>(16, static_cast<int32_t>((64ull * 1024ull * 1024ull) / (q_rb + sc_rb)) & ~15));

  uint8_t* d_tmp_q  = nullptr;
  uint8_t* d_tmp_sc = nullptr;
  err = cudaMalloc(&d_tmp_q, static_cast<size_t>(chunk_rows) * q_rb);
  if (err != cudaSuccess) { free_nvfp4_matrix(out); return err; }
  err = cudaMalloc(&d_tmp_sc, static_cast<size_t>(chunk_rows) * sc_rb);
  if (err != cudaSuccess) { cudaFree(d_tmp_q); free_nvfp4_matrix(out); return err; }

  // Helper to copy a logical row slice [row_beg, row_beg + cnt) across segments into d_tmp_q/d_tmp_sc
  for (int32_t row_beg = 0; row_beg < total_N; row_beg += chunk_rows) {
    const int32_t cnt      = std::min<int32_t>(chunk_rows, total_N - row_beg);
    const int32_t rg_beg   = row_beg >> 4;
    const int32_t n_rg_chk = (cnt + 15) >> 4;

    int32_t seg_off = 0;
    for (int32_t s = 0; s < num_segs; ++s) {
      const int32_t seg_beg = seg_off;
      const int32_t seg_end = seg_off + segs[s].rows;
      seg_off = seg_end;

      const int32_t ov_beg = std::max(row_beg, seg_beg);
      const int32_t ov_end = std::min(row_beg + cnt, seg_end);
      if (ov_beg >= ov_end) continue;

      const int32_t copy_rows = ov_end - ov_beg;
      const int32_t src_row   = ov_beg - seg_beg;
      const int32_t dst_row   = ov_beg - row_beg;
      err = cudaMemcpyAsync(
          d_tmp_q + static_cast<size_t>(dst_row) * q_rb,
          segs[s].weight + static_cast<size_t>(src_row) * q_rb,
          static_cast<size_t>(copy_rows) * q_rb,
          cudaMemcpyHostToDevice, stream);
      if (err != cudaSuccess) break;
      err = cudaMemcpyAsync(
          d_tmp_sc + static_cast<size_t>(dst_row) * sc_rb,
          segs[s].weight_scale + static_cast<size_t>(src_row) * sc_rb,
          static_cast<size_t>(copy_rows) * sc_rb,
          cudaMemcpyHostToDevice, stream);
      if (err != cudaSuccess) break;
    }
    if (err != cudaSuccess) break;

    const int32_t n_q_tiles = n_rg_chk * n_k128;
    const int32_t n_s_tiles = n_rg_chk * n_k256;
    if (use_s4) {
      detail::k_repack_q_tiles<true><<<(n_q_tiles + 7) / 8, 256, 0, stream>>>(
          d_tmp_q,
          out->q_tiles + static_cast<size_t>(rg_beg) * static_cast<size_t>(n_k128) * 1024ull,
          cnt, K, n_rg_chk, n_k128);
      if (use_p6) {
        detail::k_repack_s_tiles<true, true><<<(n_s_tiles + 15) / 16, 256, 0, stream>>>(
            d_tmp_sc,
            out->s_tiles + static_cast<size_t>(rg_beg) * static_cast<size_t>(n_k256) * 192ull,
            cnt, K, n_rg_chk, n_k256, min_sc);
      } else {
        detail::k_repack_s_tiles<false, true><<<(n_s_tiles + 15) / 16, 256, 0, stream>>>(
            d_tmp_sc,
            out->s_tiles + static_cast<size_t>(rg_beg) * static_cast<size_t>(n_k256) * 256ull,
            cnt, K, n_rg_chk, n_k256, 0u);
      }
    } else {
      detail::k_repack_q_tiles<false><<<(n_q_tiles + 7) / 8, 256, 0, stream>>>(
          d_tmp_q,
          out->q_tiles + static_cast<size_t>(rg_beg) * static_cast<size_t>(n_k128) * 1024ull,
          cnt, K, n_rg_chk, n_k128);
      if (use_p6) {
        detail::k_repack_s_tiles<true, false><<<(n_s_tiles + 15) / 16, 256, 0, stream>>>(
            d_tmp_sc,
            out->s_tiles + static_cast<size_t>(rg_beg) * static_cast<size_t>(n_k256) * 192ull,
            cnt, K, n_rg_chk, n_k256, min_sc);
      } else {
        detail::k_repack_s_tiles<false, false><<<(n_s_tiles + 15) / 16, 256, 0, stream>>>(
            d_tmp_sc,
            out->s_tiles + static_cast<size_t>(rg_beg) * static_cast<size_t>(n_k256) * 256ull,
            cnt, K, n_rg_chk, n_k256, 0u);
      }
    }
  }

  const cudaError_t sync_err = cudaStreamSynchronize(stream);
  cudaFree(d_tmp_q);
  cudaFree(d_tmp_sc);
  if (err != cudaSuccess) { free_nvfp4_matrix(out); return err; }
  if (sync_err != cudaSuccess) { free_nvfp4_matrix(out); return sync_err; }
  return cudaGetLastError();
}

// Convenience single-tensor repacker (O-Proj, Down-Proj, Full LM-Head)
inline cudaError_t repack_single_nvfp4(
    const uint8_t* h_weight, const uint8_t* h_scale,
    int32_t N, int32_t K, float scale_2, float input_scale,
    bool allow_p6, bool is_w4a4_trained,
    Nvfp4Matrix* out, cudaStream_t stream = nullptr,
    bool allow_sm86_stride4 = false) {
  HostNvfp4Segment seg{h_weight, h_scale, N, scale_2, input_scale};
  return repack_nvfp4_matrix(&seg, 1, K, allow_p6, is_w4a4_trained, out, stream, allow_sm86_stride4);
}

// Convenience Fused QKVGate slab builder: [Q(4096), K(256), V(256), Gate(4096)] = [8704, 6656]
inline cudaError_t repack_qkv_gate_slab(
    const HostNvfp4Segment& q_seg,
    const HostNvfp4Segment& k_seg,
    const HostNvfp4Segment& v_seg,
    const HostNvfp4Segment& gate_seg,
    int32_t K, bool allow_p6,
    Nvfp4Matrix* out, cudaStream_t stream = nullptr,
    bool allow_sm86_stride4 = false) {
  HostNvfp4Segment segs[4] = {q_seg, k_seg, v_seg, gate_seg};
  return repack_nvfp4_matrix(segs, 4, K, allow_p6, /*is_w4a4_trained=*/false, out, stream, allow_sm86_stride4);
}

// Convenience Fused GateUp slab builder: [Gate(19968), Up(19968)] = [39936, 6656]
inline cudaError_t repack_gate_up_slab(
    const HostNvfp4Segment& gate_seg,
    const HostNvfp4Segment& up_seg,
    int32_t K, bool allow_p6,
    Nvfp4Matrix* out, cudaStream_t stream = nullptr,
    bool allow_sm86_stride4 = false) {
  HostNvfp4Segment segs[2] = {gate_seg, up_seg};
  return repack_nvfp4_matrix(segs, 2, K, allow_p6, /*is_w4a4_trained=*/true, out, stream, allow_sm86_stride4);
}

// W2 Shortlist LM-Head Repacker (64K / 96K compact shortlist + global ID mapping)
inline cudaError_t repack_nvfp4_shortlist(
    const uint8_t* h_weight, const uint8_t* h_scale,
    float scale_2, int32_t V_full, int32_t K,
    const int32_t* h_shortlist_ids, int32_t V_short,
    bool allow_p6, Nvfp4Matrix* out, cudaStream_t stream = nullptr) {
  if (!h_weight || !h_scale || !h_shortlist_ids || V_short <= 0 || V_full <= 0 ||
      K <= 0 || (K & 15) != 0 || !out) {
    return cudaErrorInvalidValue;
  }
  const size_t q_rb  = static_cast<size_t>(K >> 1);
  const size_t sc_rb = static_cast<size_t>(K >> 4);
  std::vector<uint8_t> sub_w(static_cast<size_t>(V_short) * q_rb);
  std::vector<uint8_t> sub_s(static_cast<size_t>(V_short) * sc_rb);
  for (int32_t i = 0; i < V_short; ++i) {
    const int32_t gid = h_shortlist_ids[i];
    if (gid < 0 || gid >= V_full) return cudaErrorInvalidValue;
    std::memcpy(sub_w.data() + static_cast<size_t>(i) * q_rb,
                h_weight + static_cast<size_t>(gid) * q_rb, q_rb);
    std::memcpy(sub_s.data() + static_cast<size_t>(i) * sc_rb,
                h_scale + static_cast<size_t>(gid) * sc_rb, sc_rb);
  }
  cudaError_t err = repack_single_nvfp4(
      sub_w.data(), sub_s.data(), V_short, K, scale_2, 0.0f, allow_p6, false, out, stream);
  if (err != cudaSuccess) return err;
  err = cudaMalloc(&out->row_id_map, static_cast<size_t>(V_short) * sizeof(int32_t));
  if (err != cudaSuccess) { free_nvfp4_matrix(out); return err; }
  err = cudaMemcpyAsync(out->row_id_map, h_shortlist_ids,
                        static_cast<size_t>(V_short) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream);
  if (err != cudaSuccess) { free_nvfp4_matrix(out); return err; }
  return cudaStreamSynchronize(stream);
}

// Upload row-major NVFP4 embedding table (full V=202,048 or a slice)
inline cudaError_t upload_nvfp4_embed_table(
    const uint8_t* h_weight, const uint8_t* h_scale,
    float scale_2, int32_t V, int32_t K,
    Nvfp4EmbedTable* out, cudaStream_t stream = nullptr) {
  if (!h_weight || !h_scale || V <= 0 || K <= 0 || (K & 15) != 0 || !out) {
    return cudaErrorInvalidValue;
  }
  *out = Nvfp4EmbedTable{};
  out->V       = V;
  out->K       = K;
  out->scale_2 = scale_2;
  const size_t qb = static_cast<size_t>(V) * (K >> 1);
  const size_t sb = static_cast<size_t>(V) * (K >> 4);
  cudaError_t err = cudaMalloc(&out->q_plane, qb);
  if (err != cudaSuccess) return err;
  err = cudaMalloc(&out->s_plane, sb);
  if (err != cudaSuccess) { free_nvfp4_embed_table(out); return err; }
  err = cudaMemcpyAsync(out->q_plane, h_weight, qb, cudaMemcpyHostToDevice, stream);
  if (err == cudaSuccess) {
    err = cudaMemcpyAsync(out->s_plane, h_scale, sb, cudaMemcpyHostToDevice, stream);
  }
  if (err != cudaSuccess) { free_nvfp4_embed_table(out); return err; }
  return cudaStreamSynchronize(stream);
}

