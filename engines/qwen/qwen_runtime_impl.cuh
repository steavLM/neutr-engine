// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Engine-side implementation fragment for qwen_runtime.cu (included ONLY by qwen_device_tu.cu).
// Houses Qwen38Engine::cpu_step/cpu_restore/cpu_mtp_step, cuda_step/cuda_prefill*,
// and the 121 C ABI bodies inside namespace strata::cabi_impl.
// Original strata_qwen38_flash.cu ranges:
//   L11410-L12103, L26368-L27048, L39032-L40782, L40791-L40817, L40904-L41852, L42133-L42757.

#ifdef QWEN_FLASH_SEC_RUNTIME_CPU_REF
  // ---------------------------------------------------------------------------
  // CPU Forward Step (exact mathematical mirror of CUDA kernels + W-TinyLFU bypass!)
  // ---------------------------------------------------------------------------
  int32_t cpu_step(int32_t tok, int32_t pos, float* out_logits) {
    const int H = cfg.hidden;
    const int hc = cfg.hc_count;
    const int hc_dim = hc * H;
    const int hc_lr = cfg.hc_lowrank;
    const int Hk = cfg.gdn_key_heads, Hv = cfg.gdn_value_heads;
    const int dk = cfg.gdn_key_dim, dv = cfg.gdn_value_dim;
    const int conv_dim = 2 * Hk * dk + Hv * dv;
    const int Hq = cfg.n_heads, Hkv = cfg.n_kv_heads, hd = cfg.head_dim;
    const int max_cols = std::max({H, hc_dim, Hq * hd * 2, Hv * dv, conv_dim, cfg.moe_inter, cfg.shexp_inter});
    std::vector<float> scratch_row(static_cast<size_t>(max_cols));

    std::vector<float> ple_emb(static_cast<size_t>(std::max(1, cfg.ple_n_heads * cfg.ple_head_dim)), 0.0f);
    if (cfg.ple_layer_id >= 0) {
      lookup_ple_host_ram(tok, ple_emb.data());
    }

    std::vector<float> emb(static_cast<size_t>(H));
    cpu_dequant_row(tok_embd.qtype,
                    tok_embd.ptr + static_cast<size_t>(tok) * tok_embd.row_bytes,
                    emb.data(), H);
    cpu_res_hc.resize(static_cast<size_t>(hc_dim));
    for (int s = 0; s < hc; ++s) {
      memcpy(cpu_res_hc.data() + s * H, emb.data(), static_cast<size_t>(H) * sizeof(float));
    }

    auto grouped_rms = [&](const float* in, const float* w, float* out, int groups, int dim, int ch) {
      for (int g = 0; g < groups; ++g) {
        const float* ig = in + g * dim;
        const float* wg = w + g * dim;
        float* og = out + g * dim;
        float ss = 0.0f;
        for (int i = 0; i < dim; ++i) ss += ig[i] * ig[i];
        float ex = 0.0f, tl = 0.0f;
        const float inv = eval_rsqrt(cfg.is_neutr, h_tbl, ss / static_cast<float>(dim) + cfg.rms_eps, &ex, &tl);
        if (cfg.is_neutr) { excess[ch] += ex; tail[ch] += tl; }
        for (int i = 0; i < dim; ++i) og[i] = ig[i] * inv * wg[i];
      }
    };

    std::vector<float> xn(static_cast<size_t>(hc_dim));
    std::vector<float> lo(static_cast<size_t>(hc_lr));
    std::vector<float> hc_gate(static_cast<size_t>(hc_dim));
    std::vector<float> mixed(static_cast<size_t>(H));
    std::vector<float> inject(static_cast<size_t>(hc));
    std::vector<float> block_out(static_cast<size_t>(H));

    auto do_hc_mix = [&](const float* w_norm, const RawMatrixDesc& w_down, const RawMatrixDesc& w_up,
                         const RawMatrixDesc* w_inj) {
      grouped_rms(cpu_res_hc.data(), w_norm, xn.data(), hc, H, CH_RMS_HC);
      cpu_gemv_raw(w_down, xn.data(), lo.data(), scratch_row.data());
      const float inv_hc = 1.0f / static_cast<float>(hc);
      for (int j = 0; j < hc_lr; ++j) {
        float ex = 0.0f, tl = 0.0f;
        lo[j] = eval_silu(cfg.is_neutr, h_tbl, lo[j] * inv_hc, &ex, &tl);
        if (cfg.is_neutr) { excess[CH_HC_SILU] += ex; tail[CH_HC_SILU] += tl; }
      }
      cpu_gemv_raw(w_up, lo.data(), hc_gate.data(), scratch_row.data());
      for (int i = 0; i < H; ++i) {
        float acc = 0.0f;
        for (int s = 0; s < hc; ++s) {
          float ex = 0.0f, tl = 0.0f;
          const float sig = eval_sigmoid(cfg.is_neutr, h_tbl, hc_gate[s * H + i], &ex, &tl);
          if (cfg.is_neutr) { excess[CH_HC_SIG_GATE] += ex; tail[CH_HC_SIG_GATE] += tl; }
          acc += xn[s * H + i] * sig;
        }
        mixed[i] = acc * inv_hc;
      }
      if (w_inj) {
        cpu_gemv_raw(*w_inj, xn.data(), inject.data(), scratch_row.data());
        for (int s = 0; s < hc; ++s) inject[s] *= inv_hc;
      }
    };

    auto do_hc_combine = [&]() {
      for (int s = 0; s < hc; ++s) {
        float ex = 0.0f, tl = 0.0f;
        const float w = 2.0f * eval_sigmoid(cfg.is_neutr, h_tbl, inject[s], &ex, &tl);
        if (cfg.is_neutr) { excess[CH_HC_SIG_INJECT] += ex; tail[CH_HC_SIG_INJECT] += tl; }
        for (int i = 0; i < H; ++i) cpu_res_hc[s * H + i] += block_out[i] * w;
      }
    };

    for (int il = 0; il < cfg.n_layers; ++il) {
      const auto& L = layers[static_cast<size_t>(il)];

      if (L.is_ple && cfg.ple_layer_id >= 0) {
        std::vector<float> pk(static_cast<size_t>(hc_dim)), pv(static_cast<size_t>(H));
        std::vector<float> pkn(static_cast<size_t>(hc_dim)), pqn(static_cast<size_t>(hc_dim));
        std::vector<float> pgated(static_cast<size_t>(hc_dim)), pnormc(static_cast<size_t>(hc_dim));
        cpu_gemv_raw(L.ple_key, ple_emb.data(), pk.data(), scratch_row.data());
        cpu_gemv_raw(L.ple_value, ple_emb.data(), pv.data(), scratch_row.data());
        grouped_rms(pk.data(), L.ple_norm_key, pkn.data(), hc, H, CH_PLE_RMS);
        grouped_rms(cpu_res_hc.data(), L.ple_norm_query, pqn.data(), hc, H, CH_PLE_RMS);
        const float inv_sqH = 1.0f / sqrtf(static_cast<float>(H));
        for (int s = 0; s < hc; ++s) {
          float dot = 0.0f;
          for (int i = 0; i < H; ++i) dot += pkn[s * H + i] * pqn[s * H + i];
          const float sc = dot * inv_sqH;
          const float mag_in = fmaxf(fabsf(sc), 1e-6f);
          float mag;
          if (cfg.is_neutr) {
            float ex = 0.0f, tl = 0.0f;
            mag = mag_in * eval_rsqrt(1, h_tbl, mag_in, &ex, &tl);
            excess[CH_PLE_SQRT] += ex; tail[CH_PLE_SQRT] += tl;
          } else {
            mag = sqrtf(mag_in);
          }
          const float sgn = (sc > 0.0f) ? 1.0f : ((sc < 0.0f) ? -1.0f : 0.0f);
          float ex = 0.0f, tl = 0.0f;
          const float g = eval_sigmoid(cfg.is_neutr, h_tbl, sgn * mag, &ex, &tl);
          if (cfg.is_neutr) { excess[CH_PLE_SIG_GATE] += ex; tail[CH_PLE_SIG_GATE] += tl; }
          for (int i = 0; i < H; ++i) pgated[s * H + i] = pv[i] * g;
        }
        grouped_rms(pgated.data(), L.ple_norm_conv, pnormc.data(), hc, H, CH_PLE_RMS);
        const int kern = cfg.ple_conv_kernel;
        const int dil = cfg.ple_ngram_size;
        const int hist = (kern - 1) * dil;
        for (int c = 0; c < hc_dim; ++c) {
          float* st = cpu_ple_conv_state.data() + c * hist;
          const float* wc = L.ple_conv1d + c * kern;
          float acc = 0.0f;
          for (int k = 0; k < kern - 1; ++k) acc += wc[k] * st[hist - (kern - 1 - k) * dil];
          acc += wc[kern - 1] * pnormc[c];
          for (int j = 0; j < hist - 1; ++j) st[j] = st[j + 1];
          st[hist - 1] = pnormc[c];
          float ex = 0.0f, tl = 0.0f;
          const float ca = eval_silu(cfg.is_neutr, h_tbl, acc, &ex, &tl);
          if (cfg.is_neutr) { excess[CH_PLE_SILU_CONV] += ex; tail[CH_PLE_SILU_CONV] += tl; }
          cpu_res_hc[c] += pgated[c] + ca;
        }
      }

      do_hc_mix(L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up, &L.hc_attn_inject);

      if (!L.is_full) {
        std::vector<float> qkv(static_cast<size_t>(conv_dim)), qkv_act(static_cast<size_t>(conv_dim));
        std::vector<float> z(static_cast<size_t>(Hv * dv)), beta_r(static_cast<size_t>(Hv)), alpha_r(static_cast<size_t>(Hv));
        cpu_gemv_raw(L.ssm_qkv, mixed.data(), qkv.data(), scratch_row.data());
        cpu_gemv_raw(L.ssm_gate, mixed.data(), z.data(), scratch_row.data());
        cpu_gemv_raw(L.ssm_beta, mixed.data(), beta_r.data(), scratch_row.data());
        cpu_gemv_raw(L.ssm_alpha, mixed.data(), alpha_r.data(), scratch_row.data());

        const int K = cfg.gdn_conv_kernel, hist = K - 1;
        auto& cst = cpu_gdn_conv[static_cast<size_t>(L.state_index)];
        for (int c = 0; c < conv_dim; ++c) {
          float* st = cst.data() + c * hist;
          const float* wc = L.ssm_conv1d + c * K;
          float acc = 0.0f;
          for (int k = 0; k < hist; ++k) acc += wc[k] * st[k];
          acc += wc[hist] * qkv[c];
          for (int k = 0; k < hist - 1; ++k) st[k] = st[k + 1];
          st[hist - 1] = qkv[c];
          float ex = 0.0f, tl = 0.0f;
          qkv_act[c] = eval_silu(cfg.is_neutr, h_tbl, acc, &ex, &tl);
          if (cfg.is_neutr) { excess[CH_GDN_SILU_CONV] += ex; tail[CH_GDN_SILU_CONV] += tl; }
        }
        for (int h = 0; h < 2 * Hk; ++h) {
          float* vec = qkv_act.data() + h * dk;
          float ss = 0.0f;
          for (int i = 0; i < dk; ++i) ss += vec[i] * vec[i];
          float ex = 0.0f, tl = 0.0f;
          const float inv = eval_rsqrt(cfg.is_neutr, h_tbl, ss + cfg.rms_eps, &ex, &tl);
          if (cfg.is_neutr) { excess[CH_GDN_L2_RSQRT] += ex; tail[CH_GDN_L2_RSQRT] += tl; }
          for (int i = 0; i < dk; ++i) vec[i] *= inv;
        }
        auto& S = cpu_gdn_S[static_cast<size_t>(L.state_index)];
        std::vector<float> final_v(static_cast<size_t>(Hv * dv));
        const float q_scale = 1.0f / sqrtf(static_cast<float>(dv));
        for (int hv = 0; hv < Hv; ++hv) {
          const int hk = hv % Hk;
          const float* qh = qkv_act.data() + hk * dk;
          const float* kh = qkv_act.data() + (Hk + hk) * dk;
          const float* vh = qkv_act.data() + (2 * Hk * dk) + hv * dv;
          float ex_b = 0.0f, tl_b = 0.0f, ex_g = 0.0f, tl_g = 0.0f;
          const float beta = eval_sigmoid(cfg.is_neutr, h_tbl, beta_r[hv], &ex_b, &tl_b);
          const float sp = eval_softplus(cfg.is_neutr, h_tbl, alpha_r[hv] + L.ssm_dt[hv], &ex_g, &tl_g);
          const float g_val = eval_exp_neg(cfg.is_neutr, h_tbl, TBL_EXP_DECAY, sp * L.ssm_a[hv], &ex_g, &tl_g);
          if (cfg.is_neutr) {
            excess[CH_GDN_SIG_BETA_Z] += ex_b; tail[CH_GDN_SIG_BETA_Z] += tl_b;
            excess[CH_GDN_SOFTPLUS_EXP] += ex_g; tail[CH_GDN_SOFTPLUS_EXP] += tl_g;
          }
          std::vector<float> o_h(static_cast<size_t>(dv));
          for (int col = 0; col < dv; ++col) {
            float* S_col = S.data() + (static_cast<size_t>(hv) * dv + col) * dk;
            float kv_col = 0.0f;
            for (int i = 0; i < dk; ++i) kv_col += S_col[i] * kh[i];
            const float delta_col = (vh[col] - g_val * kv_col) * beta;
            float a_col = 0.0f;
            for (int i = 0; i < dk; ++i) {
              const float sn = g_val * S_col[i] + kh[i] * delta_col;
              S_col[i] = sn;
              a_col += sn * qh[i];
            }
            o_h[col] = a_col * q_scale;
          }
          float ss = 0.0f;
          for (int i = 0; i < dv; ++i) ss += o_h[i] * o_h[i];
          float ex_r = 0.0f, tl_r = 0.0f;
          const float inv_r = eval_rsqrt(cfg.is_neutr, h_tbl, ss / static_cast<float>(dv) + cfg.rms_eps, &ex_r, &tl_r);
          if (cfg.is_neutr) { excess[CH_ATTN_RMS_QK] += ex_r; tail[CH_ATTN_RMS_QK] += tl_r; }
          for (int i = 0; i < dv; ++i) {
            float ex_z = 0.0f, tl_z = 0.0f;
            const float sig_z = eval_sigmoid(cfg.is_neutr, h_tbl, z[hv * dv + i], &ex_z, &tl_z);
            if (cfg.is_neutr) { excess[CH_GDN_SIG_BETA_Z] += ex_z; tail[CH_GDN_SIG_BETA_Z] += tl_z; }
            final_v[hv * dv + i] = (o_h[i] * inv_r * L.ssm_norm[i]) * sig_z;
          }
        }
        cpu_gemv_raw(L.ssm_out, final_v.data(), block_out.data(), scratch_row.data());
      } else {
        std::vector<float> qfull(static_cast<size_t>(Hq * 2 * hd));
        std::vector<float> qrot(static_cast<size_t>(Hq * hd));
        std::vector<float> kcur(static_cast<size_t>(Hkv * hd));
        std::vector<float> vcur(static_cast<size_t>(Hkv * hd));
        cpu_gemv_raw(L.attn_q, mixed.data(), qfull.data(), scratch_row.data());
        cpu_gemv_raw(L.attn_k, mixed.data(), kcur.data(), scratch_row.data());
        cpu_gemv_raw(L.attn_v, mixed.data(), vcur.data(), scratch_row.data());

        auto norm_and_rope = [&](const float* src, const float* nw, float* dst) {
          float ss = 0.0f;
          for (int i = 0; i < hd; ++i) ss += src[i] * src[i];
          float ex = 0.0f, tl = 0.0f;
          const float inv = eval_rsqrt(cfg.is_neutr, h_tbl, ss / static_cast<float>(hd) + cfg.rms_eps, &ex, &tl);
          if (cfg.is_neutr) { excess[CH_ATTN_RMS_QK] += ex; tail[CH_ATTN_RMS_QK] += tl; }
          for (int i = 0; i < hd; ++i) dst[i] = src[i] * inv * nw[i];
          const int half_r = cfg.rotary_dim >> 1;
          for (int i = 0; i < half_r; ++i) {
            const float freq = powf(cfg.rope_theta, -static_cast<float>(2 * i) / static_cast<float>(cfg.rotary_dim));
            const float ang = static_cast<float>(pos) * freq;
            const float c = cosf(ang), sn = sinf(ang);
            const float x0 = dst[i], x1 = dst[i + half_r];
            dst[i] = x0 * c - x1 * sn;
            dst[i + half_r] = x0 * sn + x1 * c;
          }
        };

        auto& Kcache = cpu_kv_k[static_cast<size_t>(L.state_index)];
        auto& Vcache = cpu_kv_v[static_cast<size_t>(L.state_index)];
        for (int h = 0; h < Hq; ++h) norm_and_rope(qfull.data() + h * 2 * hd, L.attn_q_norm, qrot.data() + h * hd);
        for (int h = 0; h < Hkv; ++h) {
          norm_and_rope(kcur.data() + h * hd, L.attn_k_norm, Kcache.data() + (static_cast<size_t>(pos) * Hkv + h) * hd);
          memcpy(Vcache.data() + (static_cast<size_t>(pos) * Hkv + h) * hd, vcur.data() + h * hd, static_cast<size_t>(hd) * sizeof(float));
        }
        std::vector<float> ctx(static_cast<size_t>(Hq * hd));
        const int len = pos + 1;
        const float kq_scale = 1.0f / sqrtf(static_cast<float>(hd));
        std::vector<float> sc(static_cast<size_t>(len));
        for (int qh = 0; qh < Hq; ++qh) {
          const int kvh = qh / (Hq / Hkv);
          const float* q = qrot.data() + qh * hd;
          float max_s = -1e30f;
          for (int t = 0; t < len; ++t) {
            const float* kt = Kcache.data() + (static_cast<size_t>(t) * Hkv + kvh) * hd;
            float dot = 0.0f;
            for (int d = 0; d < hd; ++d) dot += q[d] * kt[d];
            sc[t] = dot * kq_scale;
            if (sc[t] > max_s) max_s = sc[t];
          }
          float den = 0.0f;
          for (int t = 0; t < len; ++t) {
            float ex = 0.0f, tl = 0.0f;
            sc[t] = eval_exp_neg(cfg.is_neutr, h_tbl, TBL_EXP_ATTN, sc[t] - max_s, &ex, &tl);
            if (cfg.is_neutr) { excess[CH_ATTN_SOFTMAX_GATE] += ex; tail[CH_ATTN_SOFTMAX_GATE] += tl; }
            den += sc[t];
          }
          float inv_den;
          if (cfg.is_neutr) {
            float ex = 0.0f, tl = 0.0f;
            inv_den = eval_fast_softmax_recip(h_tbl, den, len, &ex, &tl);
            excess[CH_ATTN_SOFTMAX_GATE] += ex; tail[CH_ATTN_SOFTMAX_GATE] += tl;
          } else {
            inv_den = 1.0f / den;
          }
          for (int d = 0; d < hd; ++d) {
            float acc = 0.0f;
            for (int t = 0; t < len; ++t) {
              acc += (sc[t] * inv_den) * Vcache[(static_cast<size_t>(t) * Hkv + kvh) * hd + d];
            }
            float ex = 0.0f, tl = 0.0f;
            const float sig = eval_sigmoid(cfg.is_neutr, h_tbl, qfull[qh * 2 * hd + hd + d], &ex, &tl);
            if (cfg.is_neutr) { excess[CH_ATTN_SOFTMAX_GATE] += ex; tail[CH_ATTN_SOFTMAX_GATE] += tl; }
            ctx[qh * hd + d] = acc * sig;
          }
        }
        cpu_gemv_raw(L.attn_o, ctx.data(), block_out.data(), scratch_row.data());
      }

      do_hc_combine();
      do_hc_mix(L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up, &L.hc_ffn_inject);

      const int E = cfg.n_experts, K_exp = cfg.n_experts_used;
      std::vector<float> r_logits(static_cast<size_t>(E)), r_probs(static_cast<size_t>(E));
      cpu_gemv_raw(L.ffn_gate_inp, mixed.data(), r_logits.data(), scratch_row.data());
      float max_r = -1e30f;
      for (int e = 0; e < E; ++e) if (r_logits[e] > max_r) max_r = r_logits[e];
      float den_r = 0.0f;
      for (int e = 0; e < E; ++e) {
        float ex = 0.0f, tl = 0.0f;
        r_probs[e] = eval_exp_neg(cfg.is_neutr, h_tbl, TBL_EXP_ATTN, r_logits[e] - max_r, &ex, &tl);
        if (cfg.is_neutr) { excess[CH_MOE_ROUTER] += ex; tail[CH_MOE_ROUTER] += tl; }
        den_r += r_probs[e];
      }
      float inv_den_r;
      if (cfg.is_neutr) {
        float ex = 0.0f, tl = 0.0f;
        inv_den_r = eval_fast_softmax_recip(h_tbl, den_r, E, &ex, &tl);
        excess[CH_MOE_ROUTER] += ex; tail[CH_MOE_ROUTER] += tl;
      } else {
        inv_den_r = 1.0f / den_r;
      }
      for (int e = 0; e < E; ++e) r_probs[e] *= inv_den_r;

      std::vector<int32_t> sel_ids(static_cast<size_t>(K_exp));
      std::vector<float> sel_w(static_cast<size_t>(K_exp));
      float sum_p = 0.0f;
      for (int k = 0; k < K_exp; ++k) {
        int best_e = 0;
        float best_v = -1.0f;
        for (int e = 0; e < E; ++e) {
          if (r_probs[e] > best_v) { best_v = r_probs[e]; best_e = e; }
        }
        sel_ids[k] = best_e;
        sel_w[k] = best_v;
        sum_p += best_v;
        r_probs[best_e] = -2.0f;
      }
      const float clamped_sum = fmaxf(sum_p, 6.103515625e-5f);
      float inv_sum_p;
      if (cfg.is_neutr) {
        float ex = 0.0f, tl = 0.0f;
        const float rs = eval_rsqrt(1, h_tbl, clamped_sum, &ex, &tl);
        excess[CH_MOE_ROUTER] += ex; tail[CH_MOE_ROUTER] += tl;
        inv_sum_p = rs * rs;
      } else {
        inv_sum_p = 1.0f / clamped_sum;
      }
      for (int k = 0; k < K_exp; ++k) sel_w[k] *= inv_sum_p;

      std::vector<const uint8_t*> g_ptrs(static_cast<size_t>(K_exp));
      std::vector<const uint8_t*> u_ptrs(static_cast<size_t>(K_exp));
      std::vector<const uint8_t*> d_ptrs(static_cast<size_t>(K_exp));
      if (cfg.exec_mode == 1) {
        auto& ec = expert_caches[static_cast<size_t>(il)];
        ec.begin_batch();
        for (int k = 0; k < K_exp; ++k) {
          const int32_t eid = sel_ids[k];
          int32_t s = ec.expert_to_slot[static_cast<size_t>(eid)];
          if (s >= 0) ec.touch_hit(s, eid);
        }
        int bypass_used = 0;
        for (int k = 0; k < K_exp; ++k) {
          const int32_t eid = sel_ids[k];
          int32_t s = ec.expert_to_slot[static_cast<size_t>(eid)];
          if (s >= 0) {
            stats.strata_hits += 1;
            g_ptrs[k] = ec.slot_gate(s);
            u_ptrs[k] = ec.slot_up(s);
            d_ptrs[k] = ec.slot_down(s);
          } else {
            stats.strata_misses += 1;
            const auto t0 = std::chrono::steady_clock::now();
            s = ec.resolve_miss(eid, bypass_used < kMaxBypassSlots);
            uint8_t* dst_g = nullptr;
            uint8_t* dst_u = nullptr;
            uint8_t* dst_d = nullptr;
            if (s >= 0) {
              stats.strata_admitted_misses += 1;
              dst_g = ec.slot_gate(s);
              dst_u = ec.slot_up(s);
              dst_d = ec.slot_down(s);
            } else {
              stats.strata_bypass_misses += 1;
              uint8_t* bp = cpu_bypass_pool.data() + static_cast<size_t>(bypass_used++) * max_slot_stride;
              dst_g = bp;
              dst_u = bp + ec.aligned_gb;
              dst_d = bp + ec.aligned_gb + ec.aligned_ub;
            }
            memcpy(dst_g, ec.host_gate_base + static_cast<size_t>(eid) * ec.gate_exp_bytes, static_cast<size_t>(ec.gate_exp_bytes));
            memcpy(dst_u, ec.host_up_base   + static_cast<size_t>(eid) * ec.up_exp_bytes,   static_cast<size_t>(ec.up_exp_bytes));
            memcpy(dst_d, ec.host_down_base + static_cast<size_t>(eid) * ec.down_exp_bytes, static_cast<size_t>(ec.down_exp_bytes));
            const auto t1 = std::chrono::steady_clock::now();
            stats.strata_miss_copy_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
            stats.strata_pcie_bytes += ec.gate_exp_bytes + ec.up_exp_bytes + ec.down_exp_bytes;
            g_ptrs[k] = dst_g;
            u_ptrs[k] = dst_u;
            d_ptrs[k] = dst_d;
          }
        }
      } else {
        for (int k = 0; k < K_exp; ++k) {
          int32_t eid = sel_ids[k];
          g_ptrs[k] = L.ffn_gate_exps.ptr + static_cast<size_t>(eid) * L.gate_exp_bytes;
          u_ptrs[k] = L.ffn_up_exps.ptr   + static_cast<size_t>(eid) * L.up_exp_bytes;
          d_ptrs[k] = L.ffn_down_exps.ptr + static_cast<size_t>(eid) * L.down_exp_bytes;
        }
      }

      const int inter = cfg.moe_inter;
      std::vector<float> moe_act(static_cast<size_t>(K_exp * inter));
      for (int k = 0; k < K_exp; ++k) {
        if (ep_size > 1) {
          const int32_t eid = sel_ids[k];
          if (eid < ep_e_beg || eid >= ep_e_beg + ep_e_local) continue;
        }
        RawMatrixDesc gm{L.ffn_gate_exps.qtype, inter, H, L.ffn_gate_exps.row_bytes, g_ptrs[k]};
        RawMatrixDesc um{L.ffn_up_exps.qtype,   inter, H, L.ffn_up_exps.row_bytes,   u_ptrs[k]};
        std::vector<float> gv(static_cast<size_t>(inter)), uv(static_cast<size_t>(inter));
        cpu_gemv_raw(gm, mixed.data(), gv.data(), scratch_row.data());
        cpu_gemv_raw(um, mixed.data(), uv.data(), scratch_row.data());
        for (int r = 0; r < inter; ++r) {
          float ex = 0.0f, tl = 0.0f;
          moe_act[k * inter + r] = eval_silu(cfg.is_neutr, h_tbl, gv[r], &ex, &tl) * uv[r];
          if (cfg.is_neutr) { excess[CH_MOE_MLP] += ex; tail[CH_MOE_MLP] += tl; }
        }
      }
      std::fill(block_out.begin(), block_out.end(), 0.0f);
      std::vector<float> down_tmp(static_cast<size_t>(H));
      for (int k = 0; k < K_exp; ++k) {
        if (ep_size > 1) {
          const int32_t eid = sel_ids[k];
          if (eid < ep_e_beg || eid >= ep_e_beg + ep_e_local) continue;
        }
        RawMatrixDesc dm{L.ffn_down_exps.qtype, H, inter, L.ffn_down_exps.row_bytes, d_ptrs[k]};
        cpu_gemv_raw(dm, moe_act.data() + k * inter, down_tmp.data(), scratch_row.data());
        for (int i = 0; i < H; ++i) block_out[i] += sel_w[k] * down_tmp[i];
      }
      if (ep_size > 1 && dist_group) {
        dist_group->allreduce_sum_cpu(ep_rank, block_out.data(), static_cast<size_t>(H));
      }

      const int sinter = cfg.shexp_inter;
      std::vector<float> sg(static_cast<size_t>(sinter)), su(static_cast<size_t>(sinter)), sa(static_cast<size_t>(sinter)), so(static_cast<size_t>(H));
      cpu_gemv_raw(L.ffn_gate_shexp, mixed.data(), sg.data(), scratch_row.data());
      cpu_gemv_raw(L.ffn_up_shexp, mixed.data(), su.data(), scratch_row.data());
      for (int r = 0; r < sinter; ++r) {
        float ex = 0.0f, tl = 0.0f;
        sa[r] = eval_silu(cfg.is_neutr, h_tbl, sg[r], &ex, &tl) * su[r];
        if (cfg.is_neutr) { excess[CH_MOE_MLP] += ex; tail[CH_MOE_MLP] += tl; }
      }
      cpu_gemv_raw(L.ffn_down_shexp, sa.data(), so.data(), scratch_row.data());
      float sh_dot = 0.0f;
      for (int i = 0; i < H; ++i) sh_dot += L.ffn_gate_inp_shexp[i] * mixed[i];
      float ex_sh = 0.0f, tl_sh = 0.0f;
      const float sh_gate = eval_sigmoid(cfg.is_neutr, h_tbl, sh_dot, &ex_sh, &tl_sh);
      if (cfg.is_neutr) { excess[CH_MOE_MLP] += ex_sh; tail[CH_MOE_MLP] += tl_sh; }
      for (int i = 0; i < H; ++i) block_out[i] += so[i] * sh_gate;

      do_hc_combine();
    }

    cpu_last_res_hc = cpu_res_hc;
    single_last_res_hc_valid = !cpu_last_res_hc.empty();
    do_hc_mix(hc_head_norm, hc_head_down, hc_head_up, nullptr);

    cpu_logits.resize(static_cast<size_t>(cfg.vocab));
    cpu_gemv_raw(lm_head, mixed.data(), cpu_logits.data(), scratch_row.data());
    if (out_logits) {
      memcpy(out_logits, cpu_logits.data(), static_cast<size_t>(cfg.vocab) * sizeof(float));
    }
    int32_t best = 0;
    float best_v = cpu_logits[0];
    for (int32_t i = 1; i < cfg.vocab; ++i) {
      if (cpu_logits[i] > best_v) { best_v = cpu_logits[i]; best = i; }
    }
    single_last_argmax_tok = best;
    return best;
  }

  // Full-Prompt-Hit Zero-Layer Resume (CPU fallback): run ONLY final hc_head + lm_head + argmax!
  int32_t cpu_resume_lm_head(float* out_last_logits) {
    if (sleep_level != 0) return -1;
    const int H = cfg.hidden;
    const int hc = cfg.hc_count;
    const int hc_dim = hc * H;
    const int hc_lr = cfg.hc_lowrank;
    if (!single_last_res_hc_valid || static_cast<int>(cpu_last_res_hc.size()) != hc_dim) return -1;
    std::vector<float> scratch_row(static_cast<size_t>(std::max({H, hc_dim, hc_lr})));
    std::vector<float> xn(static_cast<size_t>(hc_dim));
    std::vector<float> lo(static_cast<size_t>(hc_lr));
    std::vector<float> hc_gate(static_cast<size_t>(hc_dim));
    std::vector<float> mixed(static_cast<size_t>(H));
    for (int g = 0; g < hc; ++g) {
      const float* ig = cpu_last_res_hc.data() + g * H;
      const float* wg = hc_head_norm + g * H;
      float* og = xn.data() + g * H;
      float ss = 0.0f;
      for (int i = 0; i < H; ++i) ss += ig[i] * ig[i];
      float ex = 0.0f, tl = 0.0f;
      const float inv = eval_rsqrt(cfg.is_neutr, h_tbl, ss / static_cast<float>(H) + cfg.rms_eps, &ex, &tl);
      for (int i = 0; i < H; ++i) og[i] = ig[i] * inv * wg[i];
    }
    cpu_gemv_raw(hc_head_down, xn.data(), lo.data(), scratch_row.data());
    const float inv_hc = 1.0f / static_cast<float>(hc);
    for (int j = 0; j < hc_lr; ++j) {
      float ex = 0.0f, tl = 0.0f;
      lo[j] = eval_silu(cfg.is_neutr, h_tbl, lo[j] * inv_hc, &ex, &tl);
    }
    cpu_gemv_raw(hc_head_up, lo.data(), hc_gate.data(), scratch_row.data());
    for (int i = 0; i < H; ++i) {
      float acc = 0.0f;
      for (int s = 0; s < hc; ++s) {
        float ex = 0.0f, tl = 0.0f;
        const float sig = eval_sigmoid(cfg.is_neutr, h_tbl, hc_gate[s * H + i], &ex, &tl);
        acc += xn[s * H + i] * sig;
      }
      mixed[i] = acc * inv_hc;
    }
    cpu_logits.resize(static_cast<size_t>(cfg.vocab));
    cpu_gemv_raw(lm_head, mixed.data(), cpu_logits.data(), scratch_row.data());
    if (out_last_logits) {
      memcpy(out_last_logits, cpu_logits.data(), static_cast<size_t>(cfg.vocab) * sizeof(float));
    }
    int32_t best = 0;
    float best_v = cpu_logits[0];
    for (int32_t i = 1; i < cfg.vocab; ++i) {
      if (cpu_logits[i] > best_v) { best_v = cpu_logits[i]; best = i; }
    }
    single_last_argmax_tok = best;
    return best;
  }

  // CPU exact speculative verification + rollback (used for local CPU unit tests!)
  struct CpuStateSnap {
    std::vector<int32_t> tok_hist;
    std::vector<float> ple_conv;
    std::vector<std::vector<float>> gdn_conv;
    std::vector<std::vector<float>> gdn_S;
    std::vector<std::vector<float>> kv_k;
    std::vector<std::vector<float>> kv_v;
    float excess[CH_COUNT]{};
    float tail[CH_COUNT]{};
  };

  CpuStateSnap cpu_snapshot() const {
    CpuStateSnap s;
    s.tok_hist = tok_hist;
    s.ple_conv = cpu_ple_conv_state;
    s.gdn_conv = cpu_gdn_conv;
    s.gdn_S = cpu_gdn_S;
    s.kv_k = cpu_kv_k;
    s.kv_v = cpu_kv_v;
    memcpy(s.excess, excess, sizeof(excess));
    memcpy(s.tail, tail, sizeof(tail));
    return s;
  }

  void cpu_restore(const CpuStateSnap& s) {
    tok_hist = s.tok_hist;
    cpu_ple_conv_state = s.ple_conv;
    cpu_gdn_conv = s.gdn_conv;
    cpu_gdn_S = s.gdn_S;
    cpu_kv_k = s.kv_k;
    cpu_kv_v = s.kv_v;
    memcpy(excess, s.excess, sizeof(excess));
    memcpy(tail, s.tail, sizeof(tail));
  }

  // CPU MTP single-step forward (exact mathematical mirror of CUDA MTP!)
  int32_t cpu_mtp_step(int32_t tok, const std::vector<float>& r_in, int32_t pos,
                       bool kv_only, std::vector<float>* r_out_next) {
    const int H = cfg.hidden, hc = cfg.hc_count, hc_dim = hc * H, hc_lr = cfg.hc_lowrank;
    const int Hq = cfg.n_heads, Hkv = cfg.n_kv_heads, hd = cfg.head_dim;
    const int max_cols = std::max({H, hc_dim, Hq * hd * 2, cfg.moe_inter, cfg.shexp_inter});
    std::vector<float> scratch_row(static_cast<size_t>(max_cols));

    std::vector<float> emb(static_cast<size_t>(H)), en(static_cast<size_t>(H)), e2(static_cast<size_t>(H));
    cpu_dequant_row(tok_embd.qtype, tok_embd.ptr + static_cast<size_t>(tok) * tok_embd.row_bytes, emb.data(), H);
    {
      float ss = 0.0f;
      for (int i = 0; i < H; ++i) ss += emb[i] * emb[i];
      const float inv = eval_rsqrt(cfg.is_neutr, h_tbl, ss / static_cast<float>(H) + cfg.rms_eps, nullptr, nullptr);
      for (int i = 0; i < H; ++i) en[i] = emb[i] * inv * mtp_enorm[i];
    }
    cpu_gemv_raw(mtp_fc_emb, en.data(), e2.data(), scratch_row.data());

    std::vector<float> hn(static_cast<size_t>(hc_dim)), r_cur(static_cast<size_t>(hc_dim));
    {
      float ss = 0.0f;
      for (int i = 0; i < hc_dim; ++i) ss += r_in[i] * r_in[i];
      const float inv = eval_rsqrt(cfg.is_neutr, h_tbl, ss / static_cast<float>(hc_dim) + cfg.rms_eps, nullptr, nullptr);
      for (int i = 0; i < hc_dim; ++i) hn[i] = r_in[i] * inv * mtp_hnorm[i];
    }
    std::vector<float> h2(static_cast<size_t>(H));
    for (int s = 0; s < hc; ++s) {
      cpu_gemv_raw(mtp_fc_hid, hn.data() + s * H, h2.data(), scratch_row.data());
      for (int i = 0; i < H; ++i) r_cur[s * H + i] = h2[i] + e2[i];
    }

    auto grouped_rms = [&](const float* in, const float* w, float* out, int groups, int dim) {
      for (int g = 0; g < groups; ++g) {
        const float* ig = in + g * dim;
        const float* wg = w + g * dim;
        float* og = out + g * dim;
        float ss = 0.0f;
        for (int i = 0; i < dim; ++i) ss += ig[i] * ig[i];
        const float inv = eval_rsqrt(cfg.is_neutr, h_tbl, ss / static_cast<float>(dim) + cfg.rms_eps, nullptr, nullptr);
        for (int i = 0; i < dim; ++i) og[i] = ig[i] * inv * wg[i];
      }
    };
    std::vector<float> xn(static_cast<size_t>(hc_dim)), lo(static_cast<size_t>(hc_lr));
    std::vector<float> hc_gate(static_cast<size_t>(hc_dim)), mixed(static_cast<size_t>(H));
    std::vector<float> inject(static_cast<size_t>(hc)), block_out(static_cast<size_t>(H));

    auto do_hc_mix = [&](const float* w_norm, const RawMatrixDesc& w_down, const RawMatrixDesc& w_up,
                         const RawMatrixDesc* w_inj) {
      grouped_rms(r_cur.data(), w_norm, xn.data(), hc, H);
      cpu_gemv_raw(w_down, xn.data(), lo.data(), scratch_row.data());
      const float inv_hc = 1.0f / static_cast<float>(hc);
      for (int j = 0; j < hc_lr; ++j) lo[j] = eval_silu(cfg.is_neutr, h_tbl, lo[j] * inv_hc, nullptr, nullptr);
      cpu_gemv_raw(w_up, lo.data(), hc_gate.data(), scratch_row.data());
      for (int i = 0; i < H; ++i) {
        float acc = 0.0f;
        for (int s = 0; s < hc; ++s) {
          acc += xn[s * H + i] * eval_sigmoid(cfg.is_neutr, h_tbl, hc_gate[s * H + i], nullptr, nullptr);
        }
        mixed[i] = acc * inv_hc;
      }
      if (w_inj) {
        cpu_gemv_raw(*w_inj, xn.data(), inject.data(), scratch_row.data());
        for (int s = 0; s < hc; ++s) inject[s] *= inv_hc;
      }
    };
    auto do_hc_combine = [&]() {
      for (int s = 0; s < hc; ++s) {
        const float w = 2.0f * eval_sigmoid(cfg.is_neutr, h_tbl, inject[s], nullptr, nullptr);
        for (int i = 0; i < H; ++i) r_cur[s * H + i] += block_out[i] * w;
      }
    };

    const auto& L = mtp_layer;
    do_hc_mix(L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up, kv_only ? nullptr : &L.hc_attn_inject);
    std::vector<float> kcur(static_cast<size_t>(Hkv * hd)), vcur(static_cast<size_t>(Hkv * hd));
    cpu_gemv_raw(L.attn_k, mixed.data(), kcur.data(), scratch_row.data());
    cpu_gemv_raw(L.attn_v, mixed.data(), vcur.data(), scratch_row.data());
    auto norm_and_rope = [&](const float* src, const float* nw, float* dst) {
      float ss = 0.0f;
      for (int i = 0; i < hd; ++i) ss += src[i] * src[i];
      const float inv = eval_rsqrt(cfg.is_neutr, h_tbl, ss / static_cast<float>(hd) + cfg.rms_eps, nullptr, nullptr);
      for (int i = 0; i < hd; ++i) dst[i] = src[i] * inv * nw[i];
      const int half_r = cfg.rotary_dim >> 1;
      for (int i = 0; i < half_r; ++i) {
        const float freq = powf(cfg.rope_theta, -static_cast<float>(2 * i) / static_cast<float>(cfg.rotary_dim));
        const float ang = static_cast<float>(pos) * freq;
        const float c = cosf(ang), sn = sinf(ang);
        const float x0 = dst[i], x1 = dst[i + half_r];
        dst[i] = x0 * c - x1 * sn;
        dst[i + half_r] = x0 * sn + x1 * c;
      }
    };
    for (int h = 0; h < Hkv; ++h) {
      norm_and_rope(kcur.data() + h * hd, L.attn_k_norm, cpu_mtp_kv_k.data() + (static_cast<size_t>(pos) * Hkv + h) * hd);
      memcpy(cpu_mtp_kv_v.data() + (static_cast<size_t>(pos) * Hkv + h) * hd, vcur.data() + h * hd, static_cast<size_t>(hd) * sizeof(float));
    }
    if (kv_only) return 0;

    std::vector<float> qfull(static_cast<size_t>(Hq * 2 * hd)), qrot(static_cast<size_t>(Hq * hd));
    cpu_gemv_raw(L.attn_q, mixed.data(), qfull.data(), scratch_row.data());
    for (int h = 0; h < Hq; ++h) norm_and_rope(qfull.data() + h * 2 * hd, L.attn_q_norm, qrot.data() + h * hd);
    std::vector<float> ctx(static_cast<size_t>(Hq * hd));
    const int len = pos + 1;
    const float kq_scale = 1.0f / sqrtf(static_cast<float>(hd));
    std::vector<float> sc(static_cast<size_t>(len));
    for (int qh = 0; qh < Hq; ++qh) {
      const int kvh = qh / (Hq / Hkv);
      const float* q = qrot.data() + qh * hd;
      float max_s = -1e30f;
      for (int t = 0; t < len; ++t) {
        const float* kt = cpu_mtp_kv_k.data() + (static_cast<size_t>(t) * Hkv + kvh) * hd;
        float dot = 0.0f;
        for (int d = 0; d < hd; ++d) dot += q[d] * kt[d];
        sc[t] = dot * kq_scale;
        if (sc[t] > max_s) max_s = sc[t];
      }
      float den = 0.0f;
      for (int t = 0; t < len; ++t) {
        sc[t] = eval_exp_neg(cfg.is_neutr, h_tbl, TBL_EXP_ATTN, sc[t] - max_s, nullptr, nullptr);
        den += sc[t];
      }
      const float inv_den = cfg.is_neutr ? eval_fast_softmax_recip(h_tbl, den, len, nullptr, nullptr) : (1.0f / den);
      for (int d = 0; d < hd; ++d) {
        float acc = 0.0f;
        for (int t = 0; t < len; ++t) acc += (sc[t] * inv_den) * cpu_mtp_kv_v[(static_cast<size_t>(t) * Hkv + kvh) * hd + d];
        ctx[qh * hd + d] = acc * eval_sigmoid(cfg.is_neutr, h_tbl, qfull[qh * 2 * hd + hd + d], nullptr, nullptr);
      }
    }
    cpu_gemv_raw(L.attn_o, ctx.data(), block_out.data(), scratch_row.data());
    do_hc_combine();
    do_hc_mix(L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up, &L.hc_ffn_inject);

    const int E = cfg.n_experts, K_exp = cfg.n_experts_used;
    std::vector<float> r_logits(static_cast<size_t>(E)), r_probs(static_cast<size_t>(E));
    cpu_gemv_raw(L.ffn_gate_inp, mixed.data(), r_logits.data(), scratch_row.data());
    float max_r = -1e30f;
    for (int e = 0; e < E; ++e) if (r_logits[e] > max_r) max_r = r_logits[e];
    float den_r = 0.0f;
    for (int e = 0; e < E; ++e) { r_probs[e] = eval_exp_neg(cfg.is_neutr, h_tbl, TBL_EXP_ATTN, r_logits[e] - max_r, nullptr, nullptr); den_r += r_probs[e]; }
    const float inv_dr = cfg.is_neutr ? eval_fast_softmax_recip(h_tbl, den_r, E, nullptr, nullptr) : (1.0f / den_r);
    for (int e = 0; e < E; ++e) r_probs[e] *= inv_dr;
    std::vector<int32_t> sel_ids(static_cast<size_t>(K_exp));
    std::vector<float> sel_w(static_cast<size_t>(K_exp));
    float sum_p = 0.0f;
    for (int k = 0; k < K_exp; ++k) {
      int be = 0; float bv = -1.0f;
      for (int e = 0; e < E; ++e) if (r_probs[e] > bv) { bv = r_probs[e]; be = e; }
      sel_ids[k] = be; sel_w[k] = bv; sum_p += bv; r_probs[be] = -2.0f;
    }
    const float clamped = fmaxf(sum_p, 6.103515625e-5f);
    const float inv_sp = cfg.is_neutr ? (eval_rsqrt(1, h_tbl, clamped, nullptr, nullptr) * eval_rsqrt(1, h_tbl, clamped, nullptr, nullptr)) : (1.0f / clamped);
    for (int k = 0; k < K_exp; ++k) sel_w[k] *= inv_sp;

    const int inter = cfg.moe_inter;
    std::fill(block_out.begin(), block_out.end(), 0.0f);
    std::vector<float> gv(static_cast<size_t>(inter)), uv(static_cast<size_t>(inter)), av(static_cast<size_t>(inter)), dt(static_cast<size_t>(H));
    for (int k = 0; k < K_exp; ++k) {
      const int eid = sel_ids[k];
      RawMatrixDesc gm{L.ffn_gate_exps.qtype, inter, H, L.ffn_gate_exps.row_bytes, L.ffn_gate_exps.ptr + static_cast<size_t>(eid) * L.gate_exp_bytes};
      RawMatrixDesc um{L.ffn_up_exps.qtype,   inter, H, L.ffn_up_exps.row_bytes,   L.ffn_up_exps.ptr   + static_cast<size_t>(eid) * L.up_exp_bytes};
      RawMatrixDesc dm{L.ffn_down_exps.qtype, H, inter, L.ffn_down_exps.row_bytes, L.ffn_down_exps.ptr + static_cast<size_t>(eid) * L.down_exp_bytes};
      cpu_gemv_raw(gm, mixed.data(), gv.data(), scratch_row.data());
      cpu_gemv_raw(um, mixed.data(), uv.data(), scratch_row.data());
      for (int r = 0; r < inter; ++r) av[r] = eval_silu(cfg.is_neutr, h_tbl, gv[r], nullptr, nullptr) * uv[r];
      cpu_gemv_raw(dm, av.data(), dt.data(), scratch_row.data());
      for (int i = 0; i < H; ++i) block_out[i] += sel_w[k] * dt[i];
    }
    const int sinter = cfg.shexp_inter;
    std::vector<float> sg(static_cast<size_t>(sinter)), su(static_cast<size_t>(sinter)), sa(static_cast<size_t>(sinter)), so(static_cast<size_t>(H));
    cpu_gemv_raw(L.ffn_gate_shexp, mixed.data(), sg.data(), scratch_row.data());
    cpu_gemv_raw(L.ffn_up_shexp, mixed.data(), su.data(), scratch_row.data());
    for (int r = 0; r < sinter; ++r) sa[r] = eval_silu(cfg.is_neutr, h_tbl, sg[r], nullptr, nullptr) * su[r];
    cpu_gemv_raw(L.ffn_down_shexp, sa.data(), so.data(), scratch_row.data());
    float sh_dot = 0.0f;
    for (int i = 0; i < H; ++i) sh_dot += L.ffn_gate_inp_shexp[i] * mixed[i];
    const float sh_g = eval_sigmoid(cfg.is_neutr, h_tbl, sh_dot, nullptr, nullptr);
    for (int i = 0; i < H; ++i) block_out[i] += so[i] * sh_g;
    do_hc_combine();
    if (r_out_next) *r_out_next = r_cur;

    do_hc_mix(mtp_hc_head_norm, mtp_hc_head_down, mtp_hc_head_up, nullptr);
    std::vector<float> logits(static_cast<size_t>(cfg.vocab));
    cpu_gemv_raw(lm_head, mixed.data(), logits.data(), scratch_row.data());
    int32_t best = 0;
    float best_v = logits[0];
    for (int32_t i = 1; i < cfg.vocab; ++i) if (logits[i] > best_v) { best_v = logits[i]; best = i; }
    return best;
  }

#endif  // QWEN_FLASH_SEC_RUNTIME_CPU_REF

#ifdef QWEN_FLASH_SEC_RUNTIME_CUDA_STEP
#ifdef STRATA_GPU
  // [v16.0] Cache last pinned B=1 GDN persisting-L2 window (stream, slot_id, base_ptr, size)
  // on engine state so repeated SpecDevLoop bursts skip redundant CUDA driver calls
  // (cudaStreamIsCapturing / cudaStreamSetAttribute) when the pinned buffer is unchanged.
  cudaStream_t l2_pin_cache_stream = nullptr;
  int32_t      l2_pin_cache_slot   = -1;
  const void*  l2_pin_cache_base   = nullptr;
  size_t       l2_pin_cache_bytes  = 0;

  inline void reset_l2_pin_cache() {
    l2_pin_cache_stream = nullptr;
    l2_pin_cache_slot   = -1;
    l2_pin_cache_base   = nullptr;
    l2_pin_cache_bytes  = 0;
  }

  inline void pin_gdn_state_cached(int32_t slot_id, const void* base, size_t bytes) {
    if (!l2_pin.active || !stream || !base || bytes == 0 || l2_pin.budget_bytes == 0) return;
    const size_t win_bytes = std::min<size_t>(
        bytes, std::min<size_t>(l2_pin.budget_bytes, l2_pin.max_win_bytes));
    if (win_bytes == 0) return;
    if (l2_pin_cache_stream == stream &&
        l2_pin_cache_slot   == slot_id &&
        l2_pin_cache_base   == base &&
        l2_pin_cache_bytes  == win_bytes &&
        l2_pin.last_stream  == stream &&
        l2_pin.last_base    == base &&
        l2_pin.last_bytes   == win_bytes &&
        l2_pin.last_miss    == cudaAccessPropertyNormal) {
      return;
    }
    l2_pin.pin_gdn_state(stream, base, bytes);
    if (l2_pin.last_stream == stream &&
        l2_pin.last_base   == base &&
        l2_pin.last_bytes  == win_bytes &&
        l2_pin.last_miss   == cudaAccessPropertyNormal) {
      l2_pin_cache_stream = stream;
      l2_pin_cache_slot   = slot_id;
      l2_pin_cache_base   = base;
      l2_pin_cache_bytes  = win_bytes;
    } else {
      reset_l2_pin_cache();
    }
  }

  int32_t cuda_step(int32_t tok, int32_t pos, float* out_logits) {
    if (dist_device_id >= 0) CUDA_CHECK(cudaSetDevice(dist_device_id));
    if (batch_async_tail_pending) {
      CUDA_CHECK(cudaStreamSynchronize(stream));
      batch_async_tail_pending = false;
    }
    if (!ensure_single_kv_mapped(pos + 64)) return 0;
    const int ple_dim = cfg.ple_n_heads * cfg.ple_head_dim;
    if (cfg.ple_layer_id >= 0) {
      lookup_ple_host_ram(tok, h_ple_emb_pinned);
      CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_pinned,
                                 static_cast<size_t>(ple_dim) * sizeof(float),
                                 cudaMemcpyHostToDevice, stream));
    }
    h_step_toks_pinned[0] = tok;
    h_step_pos_pinned[0] = pos;
    CUDA_CHECK(cudaMemcpyAsync(d_step_toks, h_step_toks_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_step_pos, h_step_pos_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    const bool do_b1_prof = (decode_profile_mode > 0 && decode_prof_b1_cnt == 3);
    if (decode_profile_mode > 0) ++decode_prof_b1_cnt;
    // [NEW-P0-2] Resolve eff_loop_T explicitly, guarantee scratch_cap_m >= 1, and pass explicit loop_T_override!
    const int32_t orig_base_T = (loop_pack.loaded && cur_single_loop_passes > 1)
        ? loop_pack.clamp_passes(cur_single_loop_passes) : 1;
    int32_t eff_loop_T = resolve_single_loop_passes();
    if (eff_loop_T >= 2 && loop_pack.scratch_cap_m < 1) {
      bool realloced = false;
      if (!loop_pack.ensure_scratch_cap(1, stream, &realloced)) {
        eff_loop_T = 1;
      } else if (realloced) {
        destroy_loop_graphs();
      }
    }
    const bool use_b1_lm6 = (out_logits == nullptr && eff_loop_T == 1 && can_use_fused_lm_plain(1));
    const int32_t b1_lm_mode = use_b1_lm6 ? 6 : 0;
    // [M9-1A] Pin B=1 contiguous GDN recurrent state S in GB10 18 MiB persisting L2 BEFORE graph launch!
    pin_gdn_state_cached(-2, d_gdn_S_slab, d_gdn_S_slab_bytes);
    if (do_b1_prof) {
      b8_prof_force_step = true;
      enqueue_cuda_forward_batch(1, b1_lm_mode, false, has_mtp, false, 1, 0, false, 0, nullptr, nullptr, -1, nullptr, nullptr, nullptr, eff_loop_T);
      b8_prof_force_step = false;
    } else if (cfg.exec_mode == 0 && cfg.use_cuda_graph && ep_graph_safe() &&
               !hyperloop_cfg.enabled &&
               !loop_pack.adaptive_halt_active(eff_loop_T)) {
      if (eff_loop_T == 1) {
        if (use_b1_lm6) {
          if (!graph_b1_lm6_captured) {
            graph_b1_lm6_captured = true;
            if (try_capture_and_instantiate_graph(stream, &decode_graph_b1_lm6, &decode_graph_b1_lm6_exec, "b1_decode_lm6", [&]() {
                  enqueue_cuda_forward_batch(1, 6, false, has_mtp, false, 1, 0, false, 0, nullptr, nullptr, -1, nullptr, nullptr, nullptr, 1);
                })) {
              stats.cuda_graph_captured = 1;
            }
          }
          if (decode_graph_b1_lm6_exec != nullptr) {
            CUDA_CHECK(cudaGraphLaunch(decode_graph_b1_lm6_exec, stream));
          } else {
            enqueue_cuda_forward_batch(1, 6, false, has_mtp, false, 1, 0, false, 0, nullptr, nullptr, -1, nullptr, nullptr, nullptr, 1);
          }
        } else {
          if (!graph_captured[1]) {
            graph_captured[1] = true;
            if (try_capture_and_instantiate_graph(stream, &decode_graphs[1], &decode_graph_execs[1], "b1_decode", [&]() {
                  enqueue_cuda_forward_batch(1, 0, false, has_mtp, false, 1, 0, false, 0, nullptr, nullptr, -1, nullptr, nullptr, nullptr, 1);
                })) {
              stats.cuda_graph_captured = 1;
            }
          }
          if (decode_graph_execs[1] != nullptr) {
            CUDA_CHECK(cudaGraphLaunch(decode_graph_execs[1], stream));
          } else {
            enqueue_cuda_forward_batch(1, 0, false, has_mtp, false, 1, 0, false, 0, nullptr, nullptr, -1, nullptr, nullptr, nullptr, 1);
          }
        }
      } else {
        const int32_t ep = eff_loop_T - 2;
        if (!loop_graph_captured[ep][1]) {
          loop_graph_captured[ep][1] = true;
          if (try_capture_and_instantiate_graph(stream, &loop_decode_graphs[ep][1], &loop_decode_graph_execs[ep][1], "b1_loop_decode", [&]() {
                enqueue_cuda_forward_batch(1, 0, false, has_mtp, false, 1, 0, false, 0, nullptr, nullptr, -1, nullptr, nullptr, nullptr, eff_loop_T);
              })) {
            stats.cuda_graph_captured = 1;
          }
        }
        if (loop_decode_graph_execs[ep][1] != nullptr) {
          CUDA_CHECK(cudaGraphLaunch(loop_decode_graph_execs[ep][1], stream));
        } else {
          enqueue_cuda_forward_batch(1, 0, false, has_mtp, false, 1, 0, false, 0, nullptr, nullptr, -1, nullptr, nullptr, nullptr, eff_loop_T);
        }
      }
    } else if (cfg.exec_mode == 0 && cfg.use_cuda_graph && ep_graph_safe() &&
               !hyperloop_cfg.enabled &&
               try_launch_loop_cond_halt_graph(
                   strata::LOOP_COND_KIND_SINGLE_DECODE, eff_loop_T, 1,
                   has_mtp ? 1u : 0u,
                   0, false, has_mtp, false, 1, 0, 0, eff_loop_T, []() {})) {
      stats.cuda_graph_captured = 1;
    } else {
      enqueue_cuda_forward_batch(1, b1_lm_mode, false, has_mtp, false, 1, 0, false, 0, nullptr, nullptr, -1, nullptr, nullptr, nullptr, eff_loop_T);
    }

    if (has_mtp && d_mtp_rin_hist && pos >= 0 && pos < cfg.max_context) {
      mtp_rin_ring_write_d2d(pos, d_mtp_rin, 1);
    }
    if (df2.loaded && df2.enabled) {
      df2.run_inject_accepted(cublas, pos, 1, cfg.use_cuda_graph, cfg.is_neutr, d_tbl, d_excess, d_tail, stream);
    }
    // [P0-1] Exact zero-hole KV/GDN/QSA bank propagation strictly when Hyper-Loop runs exec_T == 1 < orig_base_T!
    if (hyperloop_cfg.enabled && loop_pack.loaded && orig_base_T >= 2 && eff_loop_T == 1) {
      propagate_hyperloop_banks_single(pos, 1, orig_base_T, 1);
    }

    CUDA_CHECK(cudaMemcpyAsync(h_next_toks_pinned, d_next_toks, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    float h_step_margin = single_last_margin;
    const bool read_hl_margin =
        (hyperloop_cfg.enabled && b1_lm_mode == 6 && !hyperlmhead_cfg.enabled &&
         lm_head.qtype == GGML_NVFP4 && d_flm_margin != nullptr);
    if (read_hl_margin) {
      CUDA_CHECK(cudaMemcpyAsync(&h_step_margin, d_flm_margin, sizeof(float), cudaMemcpyDeviceToHost, stream));
    }
    // [Track D Item #4 + NEW-P1-2] Zero-extra-sync single-seq QSA attention Lock/Mirror score slice gated on exact want_single_qsa_layer preconditions!
    int32_t single_mon_n = 0;
    const bool sample_qsa_mon_single =
        (hyperloop_attn_mon_cfg.enabled && hyperloop_cfg.enabled && h_qsa_mon_u16 != nullptr &&
         qsa_enabled && qsa_loaded && qsa_n_full > 0 &&
         d_qsa_blk_k != nullptr && d_qsa_raw_k != nullptr &&
         (use_nvfp4_kv || use_fp8_kv || use_fp16_kv) &&
         d_qsa_scores_u != nullptr && 1 <= qsa_score_tile_m);
    if (sample_qsa_mon_single) {
      const int32_t max_blks = std::max<int32_t>(1, cfg.max_context >> 2);
      const int32_t nb = std::min<int32_t>(max_blks, (pos + 1) >> 2);
      if (nb > kQsaTopkBlks) {
        single_mon_n = std::min<int32_t>(nb, strata::coherence::kMaxMonitorBlocks);
        const int32_t b_start = nb - single_mon_n;
        CUDA_CHECK(cudaMemcpyAsync(
            h_qsa_mon_u16, d_qsa_scores_u + static_cast<size_t>(b_start),
            static_cast<size_t>(single_mon_n) * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
      }
    }
    if (out_logits) {
      CUDA_CHECK(cudaMemcpyAsync(out_logits, d_logits, static_cast<size_t>(cfg.vocab) * sizeof(float), cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (read_hl_margin && std::isfinite(h_step_margin) && h_step_margin >= 0.0f) {
      single_last_margin = h_step_margin;
      const float clamped_m = std::min<float>(20.0f, h_step_margin);
      single_last_top1_prob = 1.0f / (1.0f + std::exp(-clamped_m));
    }
    if (hyperloop_attn_mon_cfg.enabled) {
      if (sample_qsa_mon_single && single_mon_n >= 2) {
        float mon_f32[strata::coherence::kMaxMonitorBlocks]{};
        for (int32_t k = 0; k < single_mon_n; ++k) mon_f32[k] = qsa_u16_to_f32_host(h_qsa_mon_u16[k]);
        (void)update_single_attn_monitor(mon_f32, single_mon_n);
      } else {
        single_attn_escalate = false;
      }
    }
    single_last_res_hc_valid = (d_single_last_res_hc != nullptr);
    single_last_argmax_tok = h_next_toks_pinned[0];
    return h_next_toks_pinned[0];
  }

  // Full-Prompt-Hit Zero-Layer Resume (0 transformer layers):
  // Runs ONLY hc_head + exact full-vocab lm_head + argmax on cached d_single_last_res_hc!
  int32_t cuda_resume_lm_head(float* out_last_logits) {
    if (!cfg.use_cuda || sleep_level != 0 || !single_last_res_hc_valid || !d_single_last_res_hc) return -1;
    if (dist_device_id >= 0) CUDA_CHECK(cudaSetDevice(dist_device_id));
    if (batch_async_tail_pending) {
      CUDA_CHECK(cudaStreamSynchronize(stream));
      batch_async_tail_pending = false;
    }
    const int H = cfg.hidden;
    bool hip_m1_head_fwht = false;
    bool head_mixed_e4m3_ready = false;
#ifdef STRATA_HIP_AMD
    if (!try_launch_rdna35_hc_mix_i4h(d_single_last_res_hc, hc_head_norm, hc_head_down_i4h, hc_head_up_i4h, nullptr, 1,
                                      false, false, false, false, nullptr, true, nullptr, false, nullptr, false,
                                      &hip_m1_head_fwht))
#endif
    launch_hc_mix_batch(d_single_last_res_hc, hc_head_norm, hc_head_down, hc_head_up, nullptr, 1,
                        false, false, false, false, nullptr, false, true, false, nullptr,
                        nullptr, nullptr, nullptr, nullptr, nullptr, false, false, -1, false,
                        false, nullptr, &head_mixed_e4m3_ready, false, false, nullptr, false, false,
                        false, nullptr, hc_head_up_soa_ptr);
    const bool skip_lm_x = ((lm_head.qtype == GGML_I4_H && hip_m1_head_fwht) ||
                            (head_mixed_e4m3_ready && is_w3_qtype(lm_head.qtype)));
    if (all_trunk_mixed_nvfp4 && qtype_supports_dp4a(lm_head.qtype)) launch_quant_q8_1(d_mixed, q_mixed, H, 1);
    dispatch_gemm_q8_1_cuda(lm_head, q_mixed, d_mixed, 1, d_logits, 1.0f, stream, nullptr, nullptr, d_fp16_x, skip_lm_x);
    k_argmax_stage1_batch<<<dim3(kArgmaxBlocks, 1), 256, 0, stream>>>(d_logits, cfg.vocab, d_argmax_val, d_argmax_idx);
    k_argmax_stage2_batch<<<dim3(1, 1), kArgmaxBlocks, 0, stream>>>(d_argmax_val, d_argmax_idx, d_next_toks);
    CUDA_CHECK(cudaMemcpyAsync(h_next_toks_pinned, d_next_toks, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    if (out_last_logits) {
      CUDA_CHECK(cudaMemcpyAsync(out_last_logits, d_logits, static_cast<size_t>(cfg.vocab) * sizeof(float), cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    single_last_argmax_tok = h_next_toks_pinned[0];
    return h_next_toks_pinned[0];
  }

  inline void record_committed_token(int32_t pos_idx, int32_t tok) {
    if (pos_idx >= 0) {
      if (static_cast<int32_t>(mtp_tok_hist.size()) <= pos_idx) {
        mtp_tok_hist.resize(static_cast<size_t>(pos_idx + 1), -1);
      }
      mtp_tok_hist[static_cast<size_t>(pos_idx)] = tok;
    }
    suffix_cache.push_token(tok);
  }

  // Batched CUDA Prompt Prefill (chunks of up to kMaxPrefillChunk -> 3x-4x faster prefill!)
  // Also populates MTP KV cache & d_mtp_rin_hist for positions [start_pos .. start_pos+n_toks-1] when has_mtp == 1!
  // When preempt_flag != nullptr: checks *preempt_flag between chunks; if non-zero, stops cleanly after the
  // completed chunk and writes completed token count to *out_done_toks so the scheduler can interleave new users!
  int32_t cuda_prefill_impl(const int32_t* toks, int32_t n_toks, int32_t start_pos, float* out_last_logits,
                            const volatile uint8_t* preempt_flag = nullptr, int32_t* out_done_toks = nullptr) {
    if (out_done_toks) *out_done_toks = 0;
    if (dist_device_id >= 0) CUDA_CHECK(cudaSetDevice(dist_device_id));
    if (batch_async_tail_pending) {
      CUDA_CHECK(cudaStreamSynchronize(stream));
      batch_async_tail_pending = false;
    }
    if (n_toks <= 0) return 0;
    if (dynamic_yarn_enabled && start_pos == 0 &&
        static_cast<float>(n_toks) > orig_max_pos * cur_single_yarn_factor) {
      set_single_yarn_for_ctx(n_toks);
    }
    if (!ensure_single_kv_mapped(start_pos + n_toks + 64)) return 0;
    df2_dyn_ctx_ingest_prefill(kDf2SingleDynSlot, toks, n_toks, start_pos);  // [W6-A]
    sdl_hist_ingest_prefill(kDf2SingleDynSlot, toks, n_toks, start_pos);     // [W7-A]
    const size_t hc_dim = static_cast<size_t>(cfg.hc_count) * cfg.hidden;
    static const bool keep_mtp_prefill_with_df2 =
        (getenv("STRATA_KEEP_MTP_PREFILL_WITH_DF2") && atoi(getenv("STRATA_KEEP_MTP_PREFILL_WITH_DF2")) != 0);
    const bool skip_mtp_prefill_df2 = (df2.loaded && df2.enabled && !keep_mtp_prefill_with_df2);
    // If resuming from a prefix snapshot at start_pos > 0, pair saved Rin[start_pos - 1] with toks[0]
    // so MTP KV cache has zero gap between the restored prefix and the new delta tokens!
    if (has_mtp && !skip_mtp_prefill_df2 && start_pos > 0 && mtp_kv_len == start_pos - 1 && d_mtp_rin_hist) {
      CUDA_CHECK(cudaMemcpyAsync(d_mtp_rin,
                                 mtp_rin_ring_ptr(start_pos - 1),
                                 hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, stream));
      h_step_toks_pinned[2 * kMaxPrefillChunk - 1] = toks[0];
      h_step_pos_pinned[2] = start_pos - 1;
      CUDA_CHECK(cudaMemcpyAsync(d_mtp_toks, h_step_toks_pinned + (2 * kMaxPrefillChunk - 1), sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_mtp_pos, h_step_pos_pinned + 2, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      enqueue_cuda_mtp_forward(1, true);
      mtp_kv_len = start_pos;
    }
    if (n_toks == 1) {
      record_committed_token(start_pos, toks[0]);
      if (out_done_toks) *out_done_toks = 1;
      return cuda_step(toks[0], start_pos, out_last_logits);
    }
    const int ple_dim = cfg.ple_n_heads * cfg.ple_head_dim;
    int32_t next_tok = 0;

    if (n_toks >= 64) ensure_wy64_scratch();
    float* ple_cur_buf = h_ple_emb_pinned;
    float* ple_nxt_buf = h_ple_emb_pinned_next ? h_ple_emb_pinned_next : h_ple_emb_pinned;
    std::thread ple_prefetch_thr;
    bool ple_preloaded = false;
    size_t tok_hist_before_nxt = tok_hist.size();

    const int32_t chunk_sz = std::max<int32_t>(16, std::min<int32_t>(scratch_max_m, prefill_chunk_m));
    int32_t done_toks = 0;
    for (int32_t off = 0; off < n_toks; off += chunk_sz) {
      const int32_t M = std::min(chunk_sz, n_toks - off);
      const bool is_last = (off + M == n_toks);
      for (int32_t i = 0; i < M; ++i) {
        record_committed_token(start_pos + off + i, toks[off + i]);
      }

      const auto t_chunk_0 = std::chrono::steady_clock::now();
      double ple_cpu_ms = 0.0, mtp_gpu_ms = 0.0;
      const int32_t lm_mode = is_last ? 1 : 2;
#ifdef STRATA_HIP_AMD
      static const int32_t hip_qsa_sp_min = []() {
        const char* ev = getenv("STRATA_QSA_SP_THRESH");
        return (ev && ev[0]) ? atoi(ev) : 2048;
      }();
      const int32_t qsa_sp_thresh = std::max(qsa_budget, hip_qsa_sp_min);
#else
      const int32_t qsa_sp_thresh = (use_fp8_kv || use_nvfp4_kv) ? std::max(qsa_budget, 4096) : std::max(qsa_budget, 8192);
#endif
      const bool qsa_sp = (qsa_enabled && qsa_loaded && (start_pos + off + M > qsa_sp_thresh));
      const bool graph_m = ((M >= 2 && M <= 8) || M == 32 || M == 64 || M == 128 || M == 256 || M == 512 || M == 1024 || M == 2048 || M == 3072 || M == 4096 || M == chunk_sz);
#ifdef STRATA_HIP_AMD
      // On HIP, use_hip_f8_br64 bakes kv_tot_f8 = host_start_pos + M into d_fp16_w staging offsets & grid!
      // Also skip graph on Chunk 0 when NVMe PLE can be overlapped behind Layer 0 (saves ~50ms vs ~2ms launch).
      const bool defer_ple_chunk0 = (cfg.ple_layer_id >= 1 && !ple_preloaded && ple_io_nvme && M >= 256);
      const bool hip_skip_graph = (start_pos + off > 0) || defer_ple_chunk0;
#else
      constexpr bool defer_ple_chunk0 = false;
      constexpr bool hip_skip_graph = false;
#endif
      struct PleDeferCtx {
        Qwen38Engine* self;
        std::thread* thr;
        const int32_t* toks;
        int32_t n_toks, off, M, chunk_sz, ple_dim;
        float* cur_buf;
        float* nxt_buf;
        bool* preloaded;
        size_t* hist_before_nxt;
        double* ple_cpu_ms;
      };
      PleDeferCtx defer_ctx{this, &ple_prefetch_thr, toks, n_toks, off, M, chunk_sz, ple_dim,
                            ple_cur_buf, ple_nxt_buf, &ple_preloaded, &tok_hist_before_nxt, &ple_cpu_ms};
      auto finish_ple_and_kick_next = [](void* raw) {
        auto* c = static_cast<PleDeferCtx*>(raw);
        const auto t_w0 = std::chrono::steady_clock::now();
        if (c->thr->joinable()) c->thr->join();
        *(c->ple_cpu_ms) += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_w0).count();
        CUDA_CHECK(cudaMemcpyAsync(c->self->d_ple_emb, c->cur_buf,
                                   static_cast<size_t>(c->M) * c->ple_dim * sizeof(float),
                                   cudaMemcpyHostToDevice, c->self->stream));
        const int32_t nxt_off = c->off + c->M;
        if (nxt_off < c->n_toks && c->nxt_buf != c->cur_buf) {
          const int32_t nxt_M = std::min(c->chunk_sz, c->n_toks - nxt_off);
          *(c->hist_before_nxt) = c->self->tok_hist.size();
          *(c->thr) = std::thread([self = c->self, toks = c->toks, nxt_off, nxt_M, nb = c->nxt_buf]() {
            self->lookup_ple_batch_hist(toks + nxt_off, nxt_M, self->tok_hist, nb);
          });
          *(c->preloaded) = true;
        } else {
          *(c->preloaded) = false;
        }
      };

      const bool use_graph_now =
          (cfg.exec_mode == 0 && cfg.use_cuda_graph && !prefill_profile_enabled && !hip_skip_graph && ep_graph_safe() && graph_m);
      const bool use_defer_ple = (defer_ple_chunk0 && !use_graph_now);

      if (cfg.ple_layer_id >= 0) {
        if (use_defer_ple) {
          // Overlap Chunk-0 NVMe PLE lookup behind Layer 0 (~50ms GPU work before Layer 1 reads d_ple_emb)!
          ple_prefetch_thr = std::thread([this, toks, off, M, ple_cur_buf]() {
            lookup_ple_batch_hist(toks + off, M, tok_hist, ple_cur_buf);
          });
        } else {
          const auto t_ple0 = std::chrono::steady_clock::now();
          if (ple_prefetch_thr.joinable()) ple_prefetch_thr.join();
          if (!ple_preloaded) {
            lookup_ple_batch_hist(toks + off, M, tok_hist, ple_cur_buf);
          }
          ple_cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ple0).count();
          CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, ple_cur_buf,
                                     static_cast<size_t>(M) * ple_dim * sizeof(float),
                                     cudaMemcpyHostToDevice, stream));
          const int32_t nxt_off = off + M;
          if (nxt_off < n_toks && ple_nxt_buf != ple_cur_buf) {
            const int32_t nxt_M = std::min(chunk_sz, n_toks - nxt_off);
            tok_hist_before_nxt = tok_hist.size();
            ple_prefetch_thr = std::thread([this, toks, nxt_off, nxt_M, ple_nxt_buf]() {
              lookup_ple_batch_hist(toks + nxt_off, nxt_M, tok_hist, ple_nxt_buf);
            });
            ple_preloaded = true;
          } else {
            ple_preloaded = false;
          }
        }
      }
      if (df2.loaded && df2.enabled && M > df2.feat_cap) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (!df2.ensure_feat_cap(M)) {
          fprintf(stderr, "[DFLASH2] failed to grow feat_buf to M=%d\n", M);
        } else {
          for (int g = 0; g <= kMaxVerifyM; ++g) {
            if (decode_graph_execs[g]) { cudaGraphExecDestroy(decode_graph_execs[g]); decode_graph_execs[g] = nullptr; }
            if (decode_graphs[g])      { cudaGraphDestroy(decode_graphs[g]);          decode_graphs[g] = nullptr; }
            graph_captured[g] = false;
          }
          for (int m = 0; m <= kMaxBatchSlots; ++m) {
            if (batch_graph_execs[m]) { cudaGraphExecDestroy(batch_graph_execs[m]); batch_graph_execs[m] = nullptr; }
            if (batch_graphs[m])      { cudaGraphDestroy(batch_graphs[m]);          batch_graphs[m] = nullptr; }
            batch_graph_captured[m] = false;
            for (int s = 0; s <= kMaxBatchDraftK + 1; ++s) {
              if (batch_ver_graph_execs[m][s]) { cudaGraphExecDestroy(batch_ver_graph_execs[m][s]); batch_ver_graph_execs[m][s] = nullptr; }
              if (batch_ver_graphs[m][s])      { cudaGraphDestroy(batch_ver_graphs[m][s]);          batch_ver_graphs[m][s] = nullptr; }
              batch_ver_graph_captured[m][s] = false;
            }
          }
          for (auto& kv : batch_ver_ragged_graphs) {
            if (kv.second.second) cudaGraphExecDestroy(kv.second.second);
            if (kv.second.first)  cudaGraphDestroy(kv.second.first);
          }
          batch_ver_ragged_graphs.clear();
          destroy_loop_graphs();
          for (auto& kv : prefill_graphs) {
            if (kv.second.second) cudaGraphExecDestroy(kv.second.second);
            if (kv.second.first)  cudaGraphDestroy(kv.second.first);
          }
          prefill_graphs.clear();
        }
      }
      memcpy(h_step_toks_pinned, toks + off, static_cast<size_t>(M) * sizeof(int32_t));
      h_step_pos_pinned[0] = start_pos + off;
      CUDA_CHECK(cudaMemcpyAsync(d_step_toks, h_step_toks_pinned, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_step_pos, h_step_pos_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, stream));

      // Prefill MUST ALWAYS execute at full base_T (cur_single_loop_passes) so prompt KV/GDN/QSA
      // across all active loop banks ep=-1..base_T-2 and DFlash2 prompt taps match base_T natively!
      // [P2-1] Reset confidence & attn monitor on BOTH fresh (start_pos==0) AND continuation (start_pos>0) prefills!
      if (off == 0) {
        single_last_top1_prob = 0.5f;
        single_last_margin    = 1.0f;
        single_attn_escalate  = false;
      }
      int32_t eff_loop_T = (loop_pack.loaded && cur_single_loop_passes > 1)
          ? loop_pack.clamp_passes(cur_single_loop_passes) : 1;
      if (eff_loop_T >= 2 && M > loop_pack.scratch_cap_m) {
        bool realloced = false;
        if (!loop_pack.ensure_scratch_cap(M, stream, &realloced)) {
          fprintf(stderr, "[STRATA-LOOP] ERROR: failed to grow loop scratch to M=%d; clamping eff_loop_T=1\n", M);
          eff_loop_T = 1;
        } else if (realloced) {
          destroy_loop_graphs();
          for (auto& kv : prefill_graphs) {
            if (kv.second.second) cudaGraphExecDestroy(kv.second.second);
            if (kv.second.first)  cudaGraphDestroy(kv.second.first);
          }
          prefill_graphs.clear();
        }
      }
      // [P2-10] Reset d_qsa_guide_n_sel to -1 before chunks where QSA guide will NOT populate it!
      if ((qsa_sp || M >= 16) && d_qsa_guide_n_sel) {
        CUDA_CHECK(cudaMemsetAsync(d_qsa_guide_n_sel, 0xFF,
                                   static_cast<size_t>(kMaxBatchVerM) * sizeof(int32_t), stream));
      }
      if (use_graph_now && !hyperloop_cfg.enabled && !loop_pack.adaptive_halt_active(eff_loop_T)) {
        const uint64_t gkey = (static_cast<uint64_t>(eff_loop_T & 0xF) << 28) |
                              (static_cast<uint64_t>(w3_fp4_prefill_mode() & 3) << 24) |
                              (static_cast<uint64_t>(M) << 5) | (static_cast<uint64_t>(qsa_sp ? 1 : 0) << 4) |
                              (static_cast<uint64_t>(lm_mode) << 1) | (has_mtp ? 1ULL : 0ULL);
        auto it = prefill_graphs.find(gkey);
        if (it == prefill_graphs.end() && prefill_graphs.size() < 64) {
          cudaGraph_t pg = nullptr;
          cudaGraphExec_t pe = nullptr;
          (void)try_capture_and_instantiate_graph(stream, &pg, &pe, "single_prefill", [&]() {
            enqueue_cuda_forward_batch(M, lm_mode, false, has_mtp, false, 1, 0, qsa_sp, 0, nullptr, nullptr, start_pos + off, nullptr, nullptr, nullptr, eff_loop_T);
          });
          it = prefill_graphs.emplace(gkey, std::make_pair(pg, pe)).first;
        }
        if (it != prefill_graphs.end() && it->second.second != nullptr) {
          CUDA_CHECK(cudaGraphLaunch(it->second.second, stream));
        } else {
          enqueue_cuda_forward_batch(M, lm_mode, false, has_mtp, false, 1, 0, qsa_sp, 0, nullptr, nullptr, start_pos + off, nullptr, nullptr, nullptr, eff_loop_T);
        }
      } else {
        enqueue_cuda_forward_batch(M, lm_mode, false, has_mtp, false, 1, 0, qsa_sp, 0, nullptr, nullptr, start_pos + off, nullptr,
                                   use_defer_ple ? +finish_ple_and_kick_next : nullptr,
                                   use_defer_ple ? &defer_ctx : nullptr,
                                   eff_loop_T);
      }
      if (ple_preloaded) std::swap(ple_cur_buf, ple_nxt_buf);

      // Populate DFlash2 SWA KV cache for prompt positions falling within the last sliding_window tokens!
      if (df2.loaded && df2.enabled) {
        const int32_t total_end = start_pos + n_toks;
        const int32_t win_start = std::max<int32_t>(start_pos, total_end - df2.cfg.sliding_window);
        const int32_t chunk_p0  = start_pos + off;
        const int32_t chunk_p1  = chunk_p0 + M;
        const int32_t inj_p0    = std::max<int32_t>(chunk_p0, win_start);
        const int32_t inj_cnt   = chunk_p1 - inj_p0;
        if (inj_cnt > 0) {
          df2.inject_prefill_range(cublas, inj_p0 - chunk_p0, inj_cnt, inj_p0,
                                   cfg.is_neutr, d_tbl, d_excess, d_tail, stream);
        }
      }

      const bool preempt_now = (!is_last && preempt_flag != nullptr &&
                                __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0);

      // Save layer-47 hidden history & populate MTP KV cache for prompt positions [start_pos+off .. +M-1]
      if (has_mtp) {
        if (prefill_profile_enabled) CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto t_mtp0 = std::chrono::steady_clock::now();
        if (d_mtp_rin_hist && start_pos + off >= 0 && start_pos + off + M <= cfg.max_context) {
          mtp_rin_ring_write_d2d(start_pos + off, d_mtp_rin, M);
        }
        const int32_t kv_cnt = (is_last || preempt_now) ? (M - 1) : M;
        if (kv_cnt > 0 && !skip_mtp_prefill_df2) {
          // Pair hidden Rin[m] (at pos start_pos+off+m) with token toks[off+m+1]!
          memcpy(h_step_toks_pinned + kMaxPrefillChunk, toks + off + 1, static_cast<size_t>(kv_cnt) * sizeof(int32_t));
          h_step_pos_pinned[1] = start_pos + off;
          CUDA_CHECK(cudaMemcpyAsync(d_mtp_toks, h_step_toks_pinned + kMaxPrefillChunk, static_cast<size_t>(kv_cnt) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_mtp_pos, h_step_pos_pinned + 1, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
          enqueue_cuda_mtp_forward(kv_cnt, true);
          mtp_kv_len = start_pos + off + kv_cnt;
        }
        if (is_last && mtp_qsa_share_enabled && qsa_enabled && qsa_loaded && d_mtp_qsa_sel_blks) {
          // [P2-10] M==1 tail chunk already snapshotted d_mtp_qsa_sel_blks + d_qsa_guide_n_sel[0] directly
          // inside qwen_attn_gdn.cu; only snapshot from guide for 2 <= M < 16!
          if (!qsa_sp && M > 1 && M < 16) {
            const int32_t* src_blks = d_qsa_guide_sel_blks ? d_qsa_guide_sel_blks : d_qsa_sel_blks;
            const int32_t* src_nsel = d_qsa_guide_n_sel ? d_qsa_guide_n_sel : d_qsa_n_sel;
            k_mtp_qsa_snapshot_single<<<1, 256, 0, stream>>>(
                src_blks, src_nsel, d_step_pos, M - 1,
                d_mtp_qsa_sel_blks, d_mtp_qsa_n_sel, d_mtp_qsa_tail0,
                1, mtp_qsa_min_ctx, mtp_qsa_local_win);
          } else if (!qsa_sp && M >= 16) {
            invalidate_single_mtp_qsa();
          }
        }
        if (prefill_profile_enabled) {
          CUDA_CHECK(cudaStreamSynchronize(stream));
          mtp_gpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_mtp0).count();
        }
      }

      if (is_last) {
        if (ple_prefetch_thr.joinable()) ple_prefetch_thr.join();
        CUDA_CHECK(cudaMemcpyAsync(h_next_toks_pinned, d_next_toks, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        if (out_last_logits) {
          CUDA_CHECK(cudaMemcpyAsync(out_last_logits, d_logits, static_cast<size_t>(cfg.vocab) * sizeof(float), cudaMemcpyDeviceToHost, stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        next_tok = h_next_toks_pinned[0];
        single_last_res_hc_valid = (d_single_last_res_hc != nullptr);
        single_last_argmax_tok = next_tok;
      } else {
        // Multi-chunk prefill: sync before next chunk reuses pinned H2D staging buffers
        // (h_step_toks_pinned, h_step_pos_pinned, ple_cur_buf). Next chunk's CPU PLE prefetch already overlapped!
        CUDA_CHECK(cudaStreamSynchronize(stream));
      }
      done_toks = off + M;
      if (prefill_profile_enabled && M >= 256) {
        const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_chunk_0).count();
        fprintf(stderr, "[STRATA-CHUNK] pos0=%d M=%d wall=%.1fms (%.1f tok/s) | ple_cpu=%.1fms mtp=%.1fms\n",
                start_pos + off, M, wall_ms, static_cast<double>(M) * 1000.0 / std::max(wall_ms, 1e-6), ple_cpu_ms, mtp_gpu_ms);
      }
      if (preempt_now) {
        if (ple_prefetch_thr.joinable()) {
          ple_prefetch_thr.join();
          if (ple_preloaded && tok_hist.size() > tok_hist_before_nxt) {
            tok_hist.resize(tok_hist_before_nxt);
          }
        }
        break;
      }
    }
    cur_pos = start_pos + done_toks - 1;
    if (out_done_toks) *out_done_toks = done_toks;
    return next_tok;
  }

  bool ensure_vision_staging(int32_t need_mrope, int32_t need_vis) {
    if (need_mrope > mrope_pos_cap) {
      if (d_mrope_pos) { cudaFree(d_mrope_pos); d_mrope_pos = nullptr; }
      const int32_t cap = std::max<int32_t>(need_mrope, 256);
      if (cudaMalloc(&d_mrope_pos, static_cast<size_t>(cap) * 3 * sizeof(int32_t)) != cudaSuccess) {
        mrope_pos_cap = 0;
        return false;
      }
      mrope_pos_cap = cap;
    }
    if (need_vis > vis_buf_cap) {
      auto df = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
      df(d_vis_embeds);
      df(d_vis_tok_idx);
      df(d_vis_embeds_mtp);
      df(d_vis_tok_idx_mtp);
      const int32_t cap = std::max<int32_t>(need_vis, 256);
      const bool ok =
          cudaMalloc(&d_vis_embeds,      static_cast<size_t>(cap) * cfg.hidden * sizeof(float)) == cudaSuccess &&
          cudaMalloc(&d_vis_tok_idx,     static_cast<size_t>(cap) * sizeof(int32_t)) == cudaSuccess &&
          cudaMalloc(&d_vis_embeds_mtp,  static_cast<size_t>(cap) * cfg.hidden * sizeof(float)) == cudaSuccess &&
          cudaMalloc(&d_vis_tok_idx_mtp, static_cast<size_t>(cap) * sizeof(int32_t)) == cudaSuccess;
      if (!ok) {
        df(d_vis_embeds); df(d_vis_tok_idx); df(d_vis_embeds_mtp); df(d_vis_tok_idx_mtp);
        vis_buf_cap = 0;
        return false;
      }
      vis_buf_cap = cap;
    }
    return true;
  }

  int32_t cuda_prefill_vision(
      const int32_t* toks, int32_t n_toks, int32_t start_pos,
      const int32_t* mrope_pos3, int32_t rope_delta,
      const float* vis_embeds, const int32_t* vis_tok_idx, int32_t n_vis,
      int32_t want_logits, float* out_logits) {
    if (dist_device_id >= 0) CUDA_CHECK(cudaSetDevice(dist_device_id));
    if (batch_async_tail_pending) {
      CUDA_CHECK(cudaStreamSynchronize(stream));
      batch_async_tail_pending = false;
    }
    if (!toks || n_toks <= 0) return -1;
    if (n_vis > 0 && (!vis_embeds || !vis_tok_idx)) return -1;
    if (!ensure_single_kv_mapped(start_pos + n_toks + 64)) return -1;

    // [P2-1] Reset confidence & attn monitor on BOTH fresh (start_pos==0) AND continuation (start_pos>0) prefills!
    single_last_top1_prob = 0.5f;
    single_last_margin    = 1.0f;
    single_attn_escalate  = false;
    int32_t eff_loop_T = (loop_pack.loaded && cur_single_loop_passes > 1)
        ? loop_pack.clamp_passes(cur_single_loop_passes) : 1;
    const int32_t chunk_sz = std::max<int32_t>(16, std::min<int32_t>(scratch_max_m, prefill_chunk_m));
    if (!ensure_vision_staging(std::min(chunk_sz, n_toks), std::max<int32_t>(1, n_vis))) return -1;
    if (eff_loop_T >= 2) {
      bool realloc_lp = false;
      if (!loop_pack.ensure_scratch_cap(std::min(chunk_sz, n_toks), stream, &realloc_lp)) {
        eff_loop_T = 1;
      } else if (realloc_lp) {
        destroy_loop_graphs();
      }
    }
    if (df2.loaded && df2.enabled) {
      if (df2.ensure_feat_cap(std::min(chunk_sz, n_toks))) {
        if (start_pos == 0) df2.kv_len = 0;
      }
    }
    df2_dyn_ctx_ingest_prefill(kDf2SingleDynSlot, toks, n_toks, start_pos);  // [W6-A]
    sdl_hist_ingest_prefill(kDf2SingleDynSlot, toks, n_toks, start_pos);     // [W7-A]

    const size_t H = static_cast<size_t>(cfg.hidden);
    const size_t hc_dim = static_cast<size_t>(cfg.hc_count) * H;
    const int ple_dim = cfg.ple_n_heads * cfg.ple_head_dim;

    static const bool keep_mtp_prefill_with_df2_v =
        (getenv("STRATA_KEEP_MTP_PREFILL_WITH_DF2") && atoi(getenv("STRATA_KEEP_MTP_PREFILL_WITH_DF2")) != 0);
    const bool skip_mtp_prefill_df2_v = (df2.loaded && df2.enabled && !keep_mtp_prefill_with_df2_v);
    if (has_mtp && !skip_mtp_prefill_df2_v && start_pos > 0 && mtp_kv_len == start_pos - 1 && d_mtp_rin_hist) {
      CUDA_CHECK(cudaMemcpyAsync(d_mtp_rin, mtp_rin_ring_ptr(start_pos - 1),
                                 hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, stream));
      h_step_toks_pinned[2 * kMaxPrefillChunk - 1] = toks[0];
      h_step_pos_pinned[2] = start_pos - 1;
      CUDA_CHECK(cudaMemcpyAsync(d_mtp_toks, h_step_toks_pinned + (2 * kMaxPrefillChunk - 1), sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_mtp_pos, h_step_pos_pinned + 2, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      n_vis_in_mtp_chunk = 0;
      for (int32_t i = 0; i < n_vis; ++i) {
        if (vis_tok_idx[i] == 0) {
          const int32_t zero_idx = 0;
          CUDA_CHECK(cudaMemcpyAsync(d_vis_embeds_mtp, vis_embeds + static_cast<size_t>(i) * H, H * sizeof(float), cudaMemcpyHostToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_vis_tok_idx_mtp, &zero_idx, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
          n_vis_in_mtp_chunk = 1;
          break;
        }
      }
      d_mrope_pos_cur = nullptr;
      enqueue_cuda_mtp_forward(1, true);
      n_vis_in_mtp_chunk = 0;
      mtp_kv_len = start_pos;
    }

    if (n_toks >= 64) ensure_wy64_scratch();

    std::vector<float>   h_vis_chunk;
    std::vector<int32_t> h_idx_chunk;
    std::vector<float>   h_vis_mtp;
    std::vector<int32_t> h_idx_mtp;
    int32_t next_tok = 0;

    for (int32_t off = 0; off < n_toks; off += chunk_sz) {
      const int32_t M = std::min(chunk_sz, n_toks - off);
      const bool is_last = (off + M == n_toks);
      for (int32_t i = 0; i < M; ++i) {
        record_committed_token(start_pos + off + i, toks[off + i]);
      }

      if (cfg.ple_layer_id >= 0) {
        lookup_ple_batch_hist(toks + off, M, tok_hist, h_ple_emb_pinned);
        CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_pinned,
                                   static_cast<size_t>(M) * ple_dim * sizeof(float),
                                   cudaMemcpyHostToDevice, stream));
      }

      if (mrope_pos3 != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(d_mrope_pos, mrope_pos3 + static_cast<size_t>(off) * 3,
                                   static_cast<size_t>(M) * 3 * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
        d_mrope_pos_cur = d_mrope_pos;
      } else {
        d_mrope_pos_cur = nullptr;
      }

      h_vis_chunk.clear();
      h_idx_chunk.clear();
      for (int32_t i = 0; i < n_vis; ++i) {
        const int32_t ti = vis_tok_idx[i];
        if (ti >= off && ti < off + M) {
          h_idx_chunk.push_back(ti - off);
          const float* src = vis_embeds + static_cast<size_t>(i) * H;
          h_vis_chunk.insert(h_vis_chunk.end(), src, src + H);
        }
      }
      n_vis_in_chunk = static_cast<int32_t>(h_idx_chunk.size());
      if (n_vis_in_chunk > 0) {
        CUDA_CHECK(cudaMemcpyAsync(d_vis_embeds, h_vis_chunk.data(),
                                   h_vis_chunk.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_vis_tok_idx, h_idx_chunk.data(),
                                   h_idx_chunk.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      }

      memcpy(h_step_toks_pinned, toks + off, static_cast<size_t>(M) * sizeof(int32_t));
      h_step_pos_pinned[0] = start_pos + off;
      CUDA_CHECK(cudaMemcpyAsync(d_step_toks, h_step_toks_pinned, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_step_pos, h_step_pos_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, stream));

      const int32_t lm_mode = is_last ? 1 : 2;
      const int32_t qsa_sp_thresh = (use_fp8_kv || use_nvfp4_kv) ? std::max(qsa_budget, 4096) : std::max(qsa_budget, 8192);
      const bool qsa_sp = (qsa_enabled && qsa_loaded && (start_pos + off + M > qsa_sp_thresh));

      enqueue_cuda_forward_batch(M, lm_mode, false, has_mtp, false, 1, 0, qsa_sp, 0, nullptr, nullptr, start_pos + off, nullptr, nullptr, nullptr, eff_loop_T);

      if (df2.loaded && df2.enabled) {
        const int32_t keep_win = std::min<int32_t>(df2.cfg.sliding_window, n_toks);
        const int32_t win_beg = n_toks - keep_win;
        const int32_t c_beg = std::max<int32_t>(off, win_beg);
        const int32_t c_cnt = (off + M) - c_beg;
        if (c_cnt > 0) {
          df2.inject_prefill_range(cublas, c_beg - off, c_cnt, start_pos + c_beg,
                                   cfg.is_neutr, d_tbl, d_excess, d_tail, stream);
        }
      }

      if (has_mtp) {
        if (d_mtp_rin_hist && start_pos + off >= 0 && start_pos + off + M <= cfg.max_context) {
          mtp_rin_ring_write_d2d(start_pos + off, d_mtp_rin, M);
        }
        const int32_t kv_cnt = is_last ? (M - 1) : M;
        if (kv_cnt > 0 && !skip_mtp_prefill_df2_v) {
          memcpy(h_step_toks_pinned + kMaxPrefillChunk, toks + off + 1, static_cast<size_t>(kv_cnt) * sizeof(int32_t));
          h_step_pos_pinned[1] = start_pos + off;
          CUDA_CHECK(cudaMemcpyAsync(d_mtp_toks, h_step_toks_pinned + kMaxPrefillChunk, static_cast<size_t>(kv_cnt) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_mtp_pos, h_step_pos_pinned + 1, sizeof(int32_t), cudaMemcpyHostToDevice, stream));

          h_vis_mtp.clear();
          h_idx_mtp.clear();
          for (int32_t i = 0; i < n_vis; ++i) {
            const int32_t ti = vis_tok_idx[i];
            if (ti >= off + 1 && ti < off + 1 + kv_cnt) {
              h_idx_mtp.push_back(ti - (off + 1));
              const float* src = vis_embeds + static_cast<size_t>(i) * H;
              h_vis_mtp.insert(h_vis_mtp.end(), src, src + H);
            }
          }
          n_vis_in_mtp_chunk = static_cast<int32_t>(h_idx_mtp.size());
          if (n_vis_in_mtp_chunk > 0) {
            CUDA_CHECK(cudaMemcpyAsync(d_vis_embeds_mtp, h_vis_mtp.data(),
                                       h_vis_mtp.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_vis_tok_idx_mtp, h_idx_mtp.data(),
                                       h_idx_mtp.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
          }
          enqueue_cuda_mtp_forward(kv_cnt, true);
          n_vis_in_mtp_chunk = 0;
          mtp_kv_len = start_pos + off + kv_cnt;
        }
      }

      if (is_last) {
        CUDA_CHECK(cudaMemcpyAsync(h_next_toks_pinned, d_next_toks, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        if (want_logits && out_logits) {
          CUDA_CHECK(cudaMemcpyAsync(out_logits, d_logits, static_cast<size_t>(cfg.vocab) * sizeof(float), cudaMemcpyDeviceToHost, stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        next_tok = h_next_toks_pinned[0];
        single_last_res_hc_valid = (d_single_last_res_hc != nullptr);
        single_last_argmax_tok = next_tok;
      } else {
        CUDA_CHECK(cudaStreamSynchronize(stream));
      }
    }

    d_mrope_pos_cur = nullptr;
    n_vis_in_chunk = 0;
    n_vis_in_mtp_chunk = 0;
    set_single_rope_delta(rope_delta);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cur_pos = start_pos + n_toks - 1;
    return next_tok;
  }

  int32_t cuda_slot_prefill_vision(
      int32_t slot_id, const int32_t* toks, int32_t n_toks, int32_t start_pos,
      const int32_t* mrope_pos3, int32_t rope_delta,
      const float* vis_embeds, const int32_t* vis_tok_idx, int32_t n_vis,
      int32_t want_logits, float* out_logits) {
    if (slot_id < 0 || slot_id >= kMaxBatchSlots) return -1;
    const int32_t saved_single_T = cur_single_loop_passes;
    const int32_t slot_T = get_slot_loop_passes(slot_id);
    if (start_pos > 0) {
      if (cuda_slot_to_single(slot_id, start_pos) != 0) return -1;
    } else {
      reset_state();
      set_single_loop_passes(slot_T);
    }
    const int32_t first_tok = cuda_prefill_vision(
        toks, n_toks, start_pos, mrope_pos3, rope_delta,
        vis_embeds, vis_tok_idx, n_vis, want_logits, out_logits);
    if (first_tok < 0) {
      set_single_loop_passes(saved_single_T);
      return first_tok;
    }
    if (cuda_single_to_slot(slot_id, start_pos + n_toks) != 0) {
      set_single_loop_passes(saved_single_T);
      return -1;
    }
    set_single_loop_passes(saved_single_T);
    return first_tok;
  }

  int32_t cuda_prefill(const int32_t* toks, int32_t n_toks, int32_t start_pos, float* out_last_logits) {
    return cuda_prefill_impl(toks, n_toks, start_pos, out_last_logits, nullptr, nullptr);
  }


  // Run one exact batched verification round on CUDA:
  // Input: tokens [first_tok, drafts[0..K-1]] at positions [pos .. pos+K] (M = K + 1 <= kMaxVerifyM).
  // Output: exact accepted tokens written to out_emitted[0..n_emitted-1], returns n_emitted (1 <= m <= K+1).
  // Guarantees 100.000% bit-exact greedy parity & state identity vs sequential single-token steps!
#endif  // STRATA_GPU
#endif  // QWEN_FLASH_SEC_RUNTIME_CUDA_STEP

#ifdef QWEN_FLASH_SEC_RUNTIME_CABI_BLOCK1
namespace strata {
namespace cabi_impl {
// -----------------------------------------------------------------------------
// Exported C ABI
// -----------------------------------------------------------------------------

#ifdef STRATA_GPU
// [W8-B] Parse optional STRATA_W2_SHORTLIST env override (e.g. "32k", "32768", "48k", "49152", "64k", "96k").
// Empty when unset -> defaults to 96k; always falls back to 96k if requested shortlist file is absent.
static std::string w8b_parse_w2_shortlist_tag() {
  const char* ev = getenv("STRATA_W2_SHORTLIST");
  if (!ev || !ev[0]) return std::string();
  std::string s(ev);
  while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) s.pop_back();
  size_t b = 0;
  while (b < s.size() && (s[b] == ' ' || s[b] == '\t')) ++b;
  s = s.substr(b);
  if (s.empty()) return std::string();
  bool has_k = false;
  if (s.back() == 'k' || s.back() == 'K') {
    has_k = true;
    s.pop_back();
  }
  char* ep = nullptr;
  const long val = std::strtol(s.c_str(), &ep, 10);
  if (ep == s.c_str() || *ep != '\0' || val <= 0) return std::string();
  if (has_k) return std::to_string(val) + "k";
  if ((val % 1024L) == 0 && val >= 1024L) return std::to_string(val / 1024L) + "k";
  if ((val % 32L) == 0) return std::to_string(val);
  return std::string();
}
#endif

// [moved to namespace strata::cabi_impl] extern "C" {

// [LANE-C] 2C: Forward declaration for SW2V / dual-file W2 + vmap auto-loader
int32_t strata_load_w2_draft_lm_head_vmap_file(void* handle, const char* file_path,
                                               const char* vmap_path,
                                               int64_t file_offset, int32_t rows,
                                               int32_t cols, int64_t nbytes);

#ifdef STRATA_GPU
// [W6-A] + [W8-B]: Auto-prefer <cache_dir>/lm_head_w2_<tag>_freq.sw2v (STRATA_W2_SHORTLIST if set, else 96k;
// always falls back to 96k SW2V -> 96k bin; unless STRATA_NO_SW2V=1; explicit STRATA_W2_DRAFT_PATH always wins).
static void w6a_auto_load_w2_draft(strata::Qwen38Engine* eng, int32_t n_shards,
                                   const char* const* shard_paths) {
  if (!eng || !eng->cfg.use_cuda) return;
  if (const char* w2_ev = getenv("STRATA_W2_DRAFT_PATH"); w2_ev && w2_ev[0]) {
    if (strata_load_w2_draft_lm_head_vmap_file(eng, w2_ev, getenv("STRATA_W2_VMAP_PATH"), 0, 0, eng->cfg.hidden, 0) == 0) {
      eng->w2_draft_env_override = true;
    }
    return;
  }
  if (const char* no_w2 = getenv("STRATA_NO_W2_DRAFT"); no_w2 && atoi(no_w2) != 0) return;
  if (!shard_paths || n_shards <= 0) return;
  std::string cache_dir;
  for (int32_t i = 0; i < n_shards; ++i) {
    if (shard_paths[i] && shard_paths[i][0]) {
      const std::string sp(shard_paths[i]);
      const size_t sl = sp.rfind('/');
      cache_dir = (sl != std::string::npos) ? sp.substr(0, sl + 1) : std::string();
      break;
    }
  }
  const bool no_sw2v = (getenv("STRATA_NO_SW2V") && atoi(getenv("STRATA_NO_SW2V")) != 0);
  const std::string req_tag = w8b_parse_w2_shortlist_tag();
  std::vector<std::string> tags;
  if (!req_tag.empty() && req_tag != "96k") tags.push_back(req_tag);
  tags.push_back("96k");
  for (const std::string& tag : tags) {
    if (!no_sw2v) {
      const std::string sw2v_path = cache_dir + "lm_head_w2_" + tag + "_freq.sw2v";
      if (access(sw2v_path.c_str(), R_OK) == 0 &&
          strata_load_w2_draft_lm_head_vmap_file(eng, sw2v_path.c_str(), nullptr, 0, 0, eng->cfg.hidden, 0) == 0) {
        eng->w2_draft_sw2v_autoloaded = true;
        fprintf(stderr, "[qwen:shortlist] Auto-preferred frequency-sorted %s SW2V shortlist %s\n",
                tag.c_str(), sw2v_path.c_str());
        return;
      }
    }
    if (tag != "96k") {
      const std::string freq_bin = cache_dir + "lm_head_w2_" + tag + "_freq.bin";
      if (access(freq_bin.c_str(), R_OK) == 0 &&
          strata_load_w2_draft_lm_head_vmap_file(eng, freq_bin.c_str(), nullptr, 0, 0, eng->cfg.hidden, 0) == 0) {
        eng->w2_draft_sw2v_autoloaded = true;
        fprintf(stderr, "[qwen:shortlist] Auto-loaded requested %s W2 shortlist %s\n", tag.c_str(), freq_bin.c_str());
        return;
      }
    }
    const std::string bin_path = cache_dir + "lm_head_w2_" + tag + ".bin";
    if (access(bin_path.c_str(), R_OK) == 0 &&
        strata_load_w2_draft_lm_head_vmap_file(eng, bin_path.c_str(), nullptr, 0, 0, eng->cfg.hidden, 0) == 0) {
      if (tag != "96k") eng->w2_draft_sw2v_autoloaded = true;
      fprintf(stderr, "[qwen:shortlist] Auto-loaded %s W2 shortlist %s\n", tag.c_str(), bin_path.c_str());
      return;
    }
  }
}
#endif

#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
// [W8-B][M9-A3] Auto-discover <cache_dir>/l20_compact_probe.sl20 and l12_compact_probe.sl12 unless disabled.
static void w8b_auto_load_l20_probe(strata::Qwen38Engine* eng, int32_t n_shards,
                                    const char* const* shard_paths) {
  if (!eng || !eng->cfg.use_cuda) return;
  std::string cache_dir;
  if (shard_paths && n_shards > 0) {
    for (int32_t i = 0; i < n_shards; ++i) {
      if (shard_paths[i] && shard_paths[i][0]) {
        const std::string sp(shard_paths[i]);
        const size_t sl = sp.rfind('/');
        cache_dir = (sl != std::string::npos) ? sp.substr(0, sl + 1) : std::string();
        break;
      }
    }
  }
  // Stage-2 SL20 probe
  if (!(getenv("STRATA_NO_L20_PROBE") && atoi(getenv("STRATA_NO_L20_PROBE")) != 0)) {
    if (const char* l20_ev = getenv("STRATA_L20_PROBE"); l20_ev && l20_ev[0]) {
      (void)eng->l20_probe.load_from_file(l20_ev, eng->cfg.hidden);
    } else if (!cache_dir.empty()) {
      const std::string sl20_path = cache_dir + "l20_compact_probe.sl20";
      if (access(sl20_path.c_str(), R_OK) == 0 &&
          eng->l20_probe.load_from_file(sl20_path.c_str(), eng->cfg.hidden)) {
        fprintf(stderr, "[qwen] Auto-loaded Layer-20 compaction probe %s\n", sl20_path.c_str());
      }
    }
  }
  // Stage-1 SL12 probe ([M9-A3]): opt-in via STRATA_L12_PROBE=1 (or STRATA_L12_PROBE_PATH=<file>)
  // Empirical GB10 ablation: SL12 (tau=0.85, 2.63% false-cut) shaved -0.3 ms/r but cut conv.ids emit/r 2.40->2.28 -> opt-in default OFF.
  const bool want_sl12 =
      !(getenv("STRATA_NO_L12_PROBE") && atoi(getenv("STRATA_NO_L12_PROBE")) != 0) &&
      ((getenv("STRATA_L12_PROBE_PATH") && getenv("STRATA_L12_PROBE_PATH")[0]) ||
       (getenv("STRATA_L12_PROBE") && getenv("STRATA_L12_PROBE")[0] && strcmp(getenv("STRATA_L12_PROBE"), "0") != 0));
  if (want_sl12) {
    float tau12_ov = -1.0f;
    if (const char* t12_ev = getenv("STRATA_L12_TAU"); t12_ev && t12_ev[0]) {
      tau12_ov = static_cast<float>(atof(t12_ev));
    }
    const char* l12_ev = getenv("STRATA_L12_PROBE_PATH");
    if ((!l12_ev || !l12_ev[0]) && getenv("STRATA_L12_PROBE") &&
        strcmp(getenv("STRATA_L12_PROBE"), "1") != 0) {
      l12_ev = getenv("STRATA_L12_PROBE");
    }
    if (l12_ev && l12_ev[0]) {
      (void)eng->df2.l12_probe.load_from_file(l12_ev, eng->cfg.hidden, tau12_ov, 12);
    } else if (!cache_dir.empty()) {
      const std::string sl12_path = cache_dir + "l12_compact_probe.sl12";
      if (access(sl12_path.c_str(), R_OK) == 0 &&
          eng->df2.l12_probe.load_from_file(sl12_path.c_str(), eng->cfg.hidden, tau12_ov, 12)) {
        fprintf(stderr, "[qwen] Loaded opt-in Stage-1 Layer-12 compaction probe %s\n", sl12_path.c_str());
      }
    }
  }
}
#endif

#ifdef STRATA_GPU
// [Wave 11 / H3] Opt-in Adaptive Target lm_head Shortlist (32K/48K/64K/96K Planar-P6, 0 B VRAM when unset!)
static void hd_auto_build_target_shortlist(strata::Qwen38Engine* eng, int32_t n_shards,
                                           const char* const* shard_paths) {
  if (!eng || !eng->cfg.use_cuda || eng->lm_head.ptr == nullptr) return;
  int32_t req_rows = strata::hyperdrive::TargetLmHeadShortlist::env_target_shortlist_rows();
  if (req_rows <= 0 && eng->hyperlmhead_cfg.enabled) {
    req_rows = eng->hyperlmhead_cfg.shortlist_vocab;  // Hyper-LMHead Tier B default 32K shortlist
  }
  if (req_rows <= 0 || req_rows >= eng->cfg.vocab) return;
  std::string cache_dir;
  if (shard_paths && n_shards > 0) {
    for (int32_t i = 0; i < n_shards; ++i) {
      if (shard_paths[i] && shard_paths[i][0]) {
        const std::string sp(shard_paths[i]);
        const size_t sl = sp.rfind('/');
        cache_dir = (sl != std::string::npos) ? sp.substr(0, sl + 1) : std::string();
        break;
      }
    }
  }
  const int32_t init_max_m = std::max<int32_t>(strata::kMaxBatchVerM, 64);
  const bool no_lm_p6 = strata_env_bool("STRATA_NO_LM_P6", false);
  if (eng->target_lm_shortlist.build_from_full_output(
          eng->lm_head, req_rows, cache_dir, eng->stream, init_max_m, /*pack_p6_if_raw=*/!no_lm_p6)) {
    eng->target_lm_shortlist.fill_matrix_desc(eng->lm_head_target_short);
    eng->align_w2_shortlist_with_target();  // [Wave 12 / W12-A]
    fprintf(stderr,
            "[STRATA-HYPERDRIVE] Target lm_head shortlist active: %d/%d rows (p6=%u, %.2f MiB, max_M=%d, "
            "fb_maxl=%.2f, fb_margin=%.2f, fb_ptop1=%.2f, vmap=%s)\n",
            eng->target_lm_shortlist.v_short, eng->target_lm_shortlist.v_full,
            static_cast<unsigned>(eng->lm_head_target_short.p6_dense_active),
            static_cast<double>(eng->target_lm_shortlist.weight_bytes) / 1048576.0,
            eng->target_lm_shortlist.max_M,
            eng->target_lm_shortlist.fallback_max_logit_thresh,
            eng->target_lm_shortlist.fallback_margin_thresh,
            eng->target_lm_shortlist.fallback_ptop1_thresh,
            eng->target_lm_shortlist.vmap_source.c_str());
  }
}

// [Galaxy G1.2 / v17.2] Certified 0.000000 KL SLMC01 lm_head skip auto-loader + <1s GPU SVD builder.
// Opt-in via STRATA_LM_CERT_SKIP=1 (or STRATA_LM_CERT_PATH=...); default OFF on M=8..12 tree verify.
static void slmc_auto_init_lm_cert_sketch(strata::Qwen38Engine* eng, int32_t n_shards,
                                          const char* const* shard_paths) {
  if (!eng || !eng->cfg.use_cuda) return;
  if (eng->lm_head.qtype != strata::GGML_NVFP4 || eng->lm_head.ptr == nullptr ||
      eng->lm_head.rows != eng->cfg.vocab || eng->lm_head.cols != eng->cfg.hidden ||
      eng->cfg.vocab <= 0 || eng->cfg.hidden <= 0 || (eng->cfg.hidden & 15) != 0) {
    return;
  }

  const char* cert_ev = getenv("STRATA_LM_CERT_SKIP");
  const char* path_ev = getenv("STRATA_LM_CERT_PATH");
  bool enable_cert = false;
  if (cert_ev && cert_ev[0]) {
    enable_cert = (atoi(cert_ev) != 0);
  } else if (path_ev && path_ev[0]) {
    enable_cert = true;
  } else {
    enable_cert = false;
  }
  if (!enable_cert) return;

  std::string sketch_path;
  if (path_ev && path_ev[0]) {
    sketch_path = path_ev;
  } else if (shard_paths && n_shards > 0) {
    for (int32_t i = 0; i < n_shards; ++i) {
      if (shard_paths[i] && shard_paths[i][0]) {
        const std::string sp(shard_paths[i]);
        const size_t sl = sp.rfind('/');
        sketch_path = ((sl != std::string::npos) ? sp.substr(0, sl + 1) : std::string()) +
                      "lm_head_cert_sketch.slmc";
        break;
      }
    }
  }

  // Fast path (<30 ms): load cached SLMC01 sketch from disk if present and dimension-matched.
  if (!sketch_path.empty() && access(sketch_path.c_str(), R_OK) == 0) {
    if (eng->lm_cert_sketch.load(sketch_path)) {
      if (eng->lm_cert_sketch.vocab == eng->cfg.vocab && eng->lm_cert_sketch.hidden == eng->cfg.hidden) {
        return;
      }
      fprintf(stderr,
              "[qwen:lm-cert] Dimension mismatch in %s (sketch V=%d H=%d vs model V=%d H=%d) -> rebuilding on GPU\n",
              sketch_path.c_str(), eng->lm_cert_sketch.vocab, eng->lm_cert_sketch.hidden,
              eng->cfg.vocab, eng->cfg.hidden);
      eng->lm_cert_sketch.destroy();
    }
  }

  // Auto-build <1s exact randomized SVD (r=32) SLMC01 sketch directly on GPU from NVFP4 / Planar-P6 lm_head!
  strata::lm_cert::Nvfp4MatrixView lm_view{};
  lm_view.ptr               = eng->lm_head.ptr;
  lm_view.rows              = eng->lm_head.rows;
  lm_view.cols              = eng->lm_head.cols;
  lm_view.row_bytes         = eng->lm_head.row_bytes;
  lm_view.uniform_s2        = eng->lm_head.uniform_s2;
  lm_view.p6_dense_active   = eng->lm_head.p6_dense_active;
  lm_view.p6_dense_base_off = eng->lm_head.p6_dense_base_off;

  const auto t0 = std::chrono::steady_clock::now();
  if (!eng->lm_cert_sketch.build_from_nvfp4_weights_gpu(
          lm_view, 32, 2, 16,
          strata::lm_cert::kDefaultMaxM, strata::lm_cert::kDefaultMaxCands, eng->stream)) {
    fprintf(stderr,
            "[qwen:lm-cert] GPU SLMC01 sketch auto-build failed (V=%d H=%d p6=%u) -> disabled\n",
            eng->cfg.vocab, eng->cfg.hidden, static_cast<unsigned>(lm_view.p6_dense_active));
    return;
  }
  const double build_ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - t0).count();

  bool saved = false;
  if (!sketch_path.empty() && eng->ep_rank <= 0) {
    saved = eng->lm_cert_sketch.save(sketch_path);
  }
  fprintf(stderr,
          "[SLMC01] Built certified lm_head sketch on GPU in %.1f ms (V=%d H=%d r=%d p6=%u, %.2f MiB VRAM, "
          "eps_ortho=%.2e, max_err=%.2e%s%s)\n",
          build_ms, eng->lm_cert_sketch.vocab, eng->lm_cert_sketch.hidden, eng->lm_cert_sketch.rank,
          static_cast<unsigned>(lm_view.p6_dense_active),
          static_cast<double>(eng->lm_cert_sketch.vram_bytes) / (1024.0 * 1024.0),
          eng->lm_cert_sketch.eps_ortho, eng->lm_cert_sketch.max_fp16_err,
          saved ? ", cached -> " : (sketch_path.empty() ? ", live in GPU RAM" : ", cache write skipped (read-only?) -> "),
          sketch_path.empty() ? "" : sketch_path.c_str());
}
#endif

static inline void invalidate_engine_graphs(strata::Qwen38Engine* eng);

#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
// Auto-load calibrated ModelOpt per-expert MoE input_scale tensors (s2 = amax / 2688.0) for
// Blackwell NVFP4 W4A4 prefill. Reads <cache_dir>/moe_input_scales.bin when present; otherwise
// auto-discovers model.safetensors.index.json (or model.safetensors) in the parent model directory
// via pread (0 B bulk payload reads) and caches the ~41 KiB sidecar for subsequent boots.
static void auto_load_moe_input_scales(strata::Qwen38Engine* eng, int32_t n_shards,
                                       const char* const* shard_paths) {
  if (!eng || !eng->cfg.use_cuda || !eng->has_blackwell_fp4_tc) return;
  if (const char* no_sc = getenv("STRATA_NO_MOE_INPUT_SCALE"); no_sc && atoi(no_sc) != 0) return;
  const int32_t n_layers = eng->cfg.n_layers;
  const int32_t n_experts = eng->cfg.n_experts;
  if (n_layers <= 0 || n_experts <= 0 || !shard_paths || n_shards <= 0) return;
  if (static_cast<size_t>(n_layers) > eng->layers.size()) return;

  std::string cache_dir;
  for (int32_t i = 0; i < n_shards; ++i) {
    if (shard_paths[i] && shard_paths[i][0]) {
      const std::string sp(shard_paths[i]);
      const size_t sl = sp.rfind('/');
      cache_dir = (sl != std::string::npos) ? sp.substr(0, sl + 1) : std::string();
      break;
    }
  }
  if (cache_dir.empty()) return;

  constexpr uint32_t kMisMagic = 0x53494D4Eu;  // "NMIS"
  constexpr uint32_t kMisVersion = 1u;
  const uint64_t total_down = static_cast<uint64_t>(n_layers) * static_cast<uint64_t>(n_experts);
  if (total_down == 0u || total_down > (16ull << 20)) return;

  std::vector<float> gu_s2(static_cast<size_t>(n_layers), 0.0f);
  std::vector<float> down_s2(static_cast<size_t>(total_down), 0.0f);
  std::string loaded_src;

  auto valid_scale = [](float v) -> bool {
    return std::isfinite(v) && v > 0.0f && v <= 64.0f;
  };

  // 1. Fast path: load pre-packed <cache_dir>/moe_input_scales.bin (~41 KiB)
  const std::string sidecar_path = cache_dir + "moe_input_scales.bin";
  {
    std::string raw;
    const uint64_t expect_bytes = 16ull + (static_cast<uint64_t>(n_layers) + total_down) * 4ull;
    if (strata::safetensors_json::read_file_all(sidecar_path, raw, static_cast<size_t>(expect_bytes + 64ull)) &&
        raw.size() == static_cast<size_t>(expect_bytes)) {
      uint32_t hdr[4] = {};
      std::memcpy(hdr, raw.data(), 16);
      if (hdr[0] == kMisMagic && hdr[1] == kMisVersion &&
          hdr[2] == static_cast<uint32_t>(n_layers) && hdr[3] == static_cast<uint32_t>(n_experts)) {
        const size_t gu_off = 16u;
        const size_t dn_off = gu_off + static_cast<size_t>(n_layers) * 4u;
        std::memcpy(gu_s2.data(), raw.data() + gu_off, static_cast<size_t>(n_layers) * 4u);
        std::memcpy(down_s2.data(), raw.data() + dn_off, static_cast<size_t>(total_down) * 4u);
        bool ok = true;
        for (float v : gu_s2) {
          if (v != 0.0f && !valid_scale(v)) { ok = false; break; }
        }
        if (ok) {
          for (float v : down_s2) {
            if (v != 0.0f && !valid_scale(v)) { ok = false; break; }
          }
        }
        if (ok) {
          loaded_src = sidecar_path;
        } else {
          std::fill(gu_s2.begin(), gu_s2.end(), 0.0f);
          std::fill(down_s2.begin(), down_s2.end(), 0.0f);
        }
      }
    }
  }

  // 2. Fallback: auto-discover from HF ModelOpt safetensors in parent model_dir (zero repack needed)
  if (loaded_src.empty()) {
    std::vector<std::string> search_dirs;
    {
      std::string trimmed = cache_dir;
      while (trimmed.size() > 1 && trimmed.back() == '/') trimmed.pop_back();
      const size_t psl = trimmed.rfind('/');
      if (psl != std::string::npos) {
        search_dirs.push_back(trimmed.substr(0, psl + 1));
      }
      if (search_dirs.empty() || search_dirs.back() != cache_dir) {
        search_dirs.push_back(cache_dir);
      }
    }

    auto parse_exp_input_scale_key = [&](const std::string& key, int32_t& out_il,
                                         int32_t& out_e, int& out_kind) -> bool {
      // Matches "...layers.<il>.mlp.experts.<e>.<gate_proj|up_proj|down_proj>.input_scale"
      static const char kSuffix[] = ".input_scale";
      constexpr size_t kSufLen = sizeof(kSuffix) - 1u;
      if (key.size() <= kSufLen || key.compare(key.size() - kSufLen, kSufLen, kSuffix) != 0) return false;
      const size_t lp = key.find("layers.");
      if (lp == std::string::npos) return false;
      if (lp > 0 && key[lp - 1] != '.') return false;
      size_t p = lp + 7u;
      if (p >= key.size() || key[p] < '0' || key[p] > '9') return false;
      int32_t il = 0;
      while (p < key.size() && key[p] >= '0' && key[p] <= '9') {
        il = il * 10 + (key[p] - '0');
        if (il >= n_layers) return false;
        ++p;
      }
      static const char kMid[] = ".mlp.experts.";
      constexpr size_t kMidLen = sizeof(kMid) - 1u;
      if (p + kMidLen >= key.size() || key.compare(p, kMidLen, kMid) != 0) return false;
      p += kMidLen;
      if (p >= key.size() || key[p] < '0' || key[p] > '9') return false;
      int32_t e = 0;
      while (p < key.size() && key[p] >= '0' && key[p] <= '9') {
        e = e * 10 + (key[p] - '0');
        if (e >= n_experts) return false;
        ++p;
      }
      const std::string tail = key.substr(p);
      if (tail == ".down_proj.input_scale") {
        out_kind = 2;
      } else if (tail == ".gate_proj.input_scale" || tail == ".up_proj.input_scale") {
        out_kind = 1;
      } else {
        return false;
      }
      out_il = il;
      out_e = e;
      return true;
    };

    auto read_scalar_scale = [&](int fd, const strata::safetensors_json::SafeTensorMeta& meta, float& out_v) -> bool {
      if (meta.dtype == "F32" && meta.byte_length == 4u) {
        uint8_t b[4] = {};
        if (!strata::safetensors_json::pread_all(fd, b, 4u, meta.file_offset)) return false;
        float v = 0.0f;
        std::memcpy(&v, b, 4u);
        if (!valid_scale(v)) return false;
        out_v = v;
        return true;
      }
      if (meta.dtype == "BF16" && meta.byte_length == 2u) {
        uint8_t b[2] = {};
        if (!strata::safetensors_json::pread_all(fd, b, 2u, meta.file_offset)) return false;
        const uint32_t u = (static_cast<uint32_t>(b[0]) << 16) | (static_cast<uint32_t>(b[1]) << 24);
        float v = 0.0f;
        std::memcpy(&v, &u, 4u);
        if (!valid_scale(v)) return false;
        out_v = v;
        return true;
      }
      return false;
    };

    auto is_safe_rel_shard = [](const std::string& name) -> bool {
      if (name.empty() || name[0] == '/' || name[0] == '\\') return false;
      if (name.find("..") != std::string::npos) return false;
      return true;
    };

    for (const std::string& mdir : search_dirs) {
      std::vector<std::string> shard_files;
      const std::string idx_path = mdir + "model.safetensors.index.json";
      std::string idx_txt;
      if (strata::safetensors_json::read_file_all(idx_path, idx_txt)) {
        size_t wm_beg = 0u, wm_end = 0u;
        std::unordered_map<std::string, std::string> wm;
        if (strata::safetensors_json::extract_json_object(idx_txt, 0u, idx_txt.size(), "weight_map", wm_beg, wm_end) &&
            strata::safetensors_json::parse_json_string_map(idx_txt, wm_beg, wm_end, wm)) {
          std::unordered_map<std::string, bool> seen_sh;
          for (const auto& kv : wm) {
            int32_t il = 0, e = 0;
            int kind = 0;
            if (!parse_exp_input_scale_key(kv.first, il, e, kind)) continue;
            if (!is_safe_rel_shard(kv.second)) continue;
            if (seen_sh.emplace(kv.second, true).second) {
              shard_files.push_back(mdir + kv.second);
            }
          }
        }
      } else {
        const std::string single_path = mdir + "model.safetensors";
        if (access(single_path.c_str(), R_OK) == 0) {
          shard_files.push_back(single_path);
        }
      }
      if (shard_files.empty()) continue;

      int64_t found_count = 0;
      auto filter_fn = [&](const std::string& k) -> bool {
        int32_t il = 0, e = 0;
        int kind = 0;
        return parse_exp_input_scale_key(k, il, e, kind);
      };
      for (const std::string& spath : shard_files) {
        const int fd = ::open(spath.c_str(), O_RDONLY);
        if (fd < 0) continue;
        auto fd_guard = strata::safetensors_json::make_scope_exit([fd]() { ::close(fd); });
        std::unordered_map<std::string, strata::safetensors_json::SafeTensorMeta> metas;
        if (!strata::safetensors_json::parse_safetensors_header_from_fd(fd, metas, filter_fn)) continue;
        for (const auto& kv : metas) {
          int32_t il = 0, e = 0;
          int kind = 0;
          if (!parse_exp_input_scale_key(kv.first, il, e, kind)) continue;
          float v = 0.0f;
          if (!read_scalar_scale(fd, kv.second, v)) continue;
          if (kind == 2) {
            down_s2[static_cast<size_t>(il) * static_cast<size_t>(n_experts) + static_cast<size_t>(e)] = v;
            ++found_count;
          } else if (kind == 1) {
            if (v > gu_s2[static_cast<size_t>(il)]) gu_s2[static_cast<size_t>(il)] = v;
            ++found_count;
          }
        }
      }
      if (found_count > 0) {
        loaded_src = mdir + "safetensors";
        // Best-effort cache write so subsequent boots load in <0.1 ms (ignored on read-only mounts)
        const std::string tmp_path = sidecar_path + ".tmp." + std::to_string(static_cast<long>(::getpid()));
        FILE* fp = std::fopen(tmp_path.c_str(), "wb");
        if (fp) {
          const uint32_t hdr[4] = {kMisMagic, kMisVersion, static_cast<uint32_t>(n_layers), static_cast<uint32_t>(n_experts)};
          const bool w_ok =
              (std::fwrite(hdr, 4u, 4u, fp) == 4u) &&
              (std::fwrite(gu_s2.data(), 4u, static_cast<size_t>(n_layers), fp) == static_cast<size_t>(n_layers)) &&
              (std::fwrite(down_s2.data(), 4u, static_cast<size_t>(total_down), fp) == static_cast<size_t>(total_down)) &&
              (std::fflush(fp) == 0);
          const bool c_ok = (std::fclose(fp) == 0);
          if (w_ok && c_ok) {
            if (std::rename(tmp_path.c_str(), sidecar_path.c_str()) != 0) {
              (void)std::remove(tmp_path.c_str());
            }
          } else {
            (void)std::remove(tmp_path.c_str());
          }
        }
        break;
      }
    }
  }

  if (loaded_src.empty()) return;

  // 3. Slice for EP rank (if EP>1), upload to GPU, and bind per-layer pointers
  const int32_t e_beg = (eng->ep_size > 1) ? eng->ep_e_beg : 0;
  const int32_t n_exp_loc = (eng->ep_size > 1 && eng->ep_e_local > 0) ? eng->ep_e_local : n_experts;
  if (e_beg < 0 || n_exp_loc <= 0 || e_beg + n_exp_loc > n_experts) return;

  std::vector<float> h_down_loc(static_cast<size_t>(n_layers) * static_cast<size_t>(n_exp_loc), 0.0f);
  std::vector<uint8_t> layer_down_ok(static_cast<size_t>(n_layers), 0u);
  int32_t n_dn_layers = 0;
  int32_t n_gu_layers = 0;
  float dn_min = std::numeric_limits<float>::infinity();
  float dn_max = 0.0f;
  float gu_min = std::numeric_limits<float>::infinity();
  float gu_max = 0.0f;

  for (int32_t il = 0; il < n_layers; ++il) {
    bool all_pos = true;
    for (int32_t j = 0; j < n_exp_loc; ++j) {
      const float v = down_s2[static_cast<size_t>(il) * static_cast<size_t>(n_experts) + static_cast<size_t>(e_beg + j)];
      h_down_loc[static_cast<size_t>(il) * static_cast<size_t>(n_exp_loc) + static_cast<size_t>(j)] = v;
      if (v > 0.0f) {
        if (v < dn_min) dn_min = v;
        if (v > dn_max) dn_max = v;
      } else {
        all_pos = false;
      }
    }
    if (all_pos) {
      layer_down_ok[static_cast<size_t>(il)] = 1u;
      ++n_dn_layers;
    }
    const float gv = gu_s2[static_cast<size_t>(il)];
    if (gv > 0.0f) {
      eng->layers[static_cast<size_t>(il)].moe_gu_input_scale = gv;
      if (gv < gu_min) gu_min = gv;
      if (gv > gu_max) gu_max = gv;
      ++n_gu_layers;
    }
  }

  if (n_dn_layers > 0) {
    if (eng->dist_device_id >= 0) {
      (void)cudaSetDevice(eng->dist_device_id);
    }
    if (eng->d_moe_down_input_scales) {
      cudaFree(eng->d_moe_down_input_scales);
      eng->d_moe_down_input_scales = nullptr;
    }
    const size_t nbytes = h_down_loc.size() * sizeof(float);
    if (cudaMalloc(&eng->d_moe_down_input_scales, nbytes) == cudaSuccess &&
        cudaMemcpy(eng->d_moe_down_input_scales, h_down_loc.data(), nbytes, cudaMemcpyHostToDevice) == cudaSuccess) {
      for (int32_t il = 0; il < n_layers; ++il) {
        if (layer_down_ok[static_cast<size_t>(il)]) {
          eng->layers[static_cast<size_t>(il)].moe_down_input_scale_dev =
              eng->d_moe_down_input_scales + static_cast<size_t>(il) * static_cast<size_t>(n_exp_loc);
        }
      }
    } else {
      if (eng->d_moe_down_input_scales) {
        cudaFree(eng->d_moe_down_input_scales);
        eng->d_moe_down_input_scales = nullptr;
      }
      n_dn_layers = 0;
    }
  }

  if (n_dn_layers > 0 || n_gu_layers > 0) {
    fprintf(stderr,
            "[qwen:nvfp4] Loaded calibrated ModelOpt MoE input_scale (down=%d/%d layers [%.6g, %.6g], gu=%d/%d layers [%.6g, %.6g]) from %s\n",
            n_dn_layers, n_layers,
            (n_dn_layers > 0) ? dn_min : 0.0f, (n_dn_layers > 0) ? dn_max : 0.0f,
            n_gu_layers, n_layers,
            (n_gu_layers > 0) ? gu_min : 0.0f, (n_gu_layers > 0) ? gu_max : 0.0f,
            loaded_src.c_str());
  }
}
#endif

void* strata_create(const strata::Qwen38Config* cfg,
                    const strata::LayerSpec* layers,
                    const strata::SplinePack* splines,
                    int32_t n_shards,
                    const char* const* shard_paths,
                    const uint8_t* const* mem_shards,
                    const int64_t* mem_sizes) {
  auto* eng = new strata::Qwen38Engine();
  if (!strata::init_engine(eng, *cfg, layers, *splines, n_shards, shard_paths, mem_shards, mem_sizes)) {
    delete eng;
    return nullptr;
  }
#ifdef STRATA_GPU
  w6a_auto_load_w2_draft(eng, n_shards, shard_paths);  // [W6-A]
#endif
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
  if (const char* ph_ev = getenv("NEUTR_PHOTON"); ph_ev && ph_ev[0]) {
    int32_t th = 8192, ls = 32, fa = 1024, te = 1536, dl = 1;
    float ar = 0.0f;
    if (const char* ev_th = getenv("NEUTR_PHOTON_THRESHOLD");   ev_th && ev_th[0]) th = atoi(ev_th);
    if (const char* ev_ls = getenv("NEUTR_PHOTON_LAZY_SPANS");  ev_ls && ev_ls[0]) ls = atoi(ev_ls);
    if (const char* ev_fa = getenv("NEUTR_PHOTON_FRONT");       ev_fa && ev_fa[0]) fa = atoi(ev_fa);
    if (const char* ev_te = getenv("NEUTR_PHOTON_TAIL");        ev_te && ev_te[0]) te = atoi(ev_te);
    if (const char* ev_ar = getenv("NEUTR_PHOTON_ADAPTIVE_R");  ev_ar && ev_ar[0]) ar = static_cast<float>(atof(ev_ar));
    if (const char* ev_dl = getenv("NEUTR_PHOTON_DECODE_LAZY"); ev_dl && ev_dl[0]) dl = atoi(ev_dl);
    if (eng->load_photon_ex(ph_ev, th, ls, fa, te, ar, dl) == 0) {
      // [LANE-E] Optional secondary C=4 adapter for dynamic C=8/C=4/C=1 routing
      if (const char* ph_c4_ev = getenv("NEUTR_PHOTON_C4"); ph_c4_ev && ph_c4_ev[0]) {
        float ar_c4 = 0.0f;
        if (const char* ev_arc4 = getenv("NEUTR_PHOTON_ADAPTIVE_R_C4"); ev_arc4 && ev_arc4[0]) {
          ar_c4 = static_cast<float>(atof(ev_arc4));
        }
        (void)eng->load_photon_c4(ph_c4_ev, ar_c4);
      }
    }
  }
  w8b_auto_load_l20_probe(eng, n_shards, shard_paths);  // [W8-B]
  auto_load_moe_input_scales(eng, n_shards, shard_paths);
#endif
#ifdef STRATA_GPU
  slmc_auto_init_lm_cert_sketch(eng, n_shards, shard_paths);  // [Galaxy G1.2 / v17]
  hd_auto_build_target_shortlist(eng, n_shards, shard_paths);  // [Wave 11 / H3]
#endif
  return eng;
}

void* strata_create_distributed(const strata::Qwen38Config* cfg,
                                const strata::LayerSpec* layers,
                                const strata::SplinePack* splines,
                                int32_t n_shards,
                                const char* const* shard_paths,
                                const uint8_t* const* mem_shards,
                                const int64_t* mem_sizes,
                                int32_t ep_rank,
                                int32_t ep_size,
                                int32_t device_id,
                                int32_t group_id) {
  auto* eng = new strata::Qwen38Engine();
  if (!strata::init_engine(eng, *cfg, layers, *splines, n_shards, shard_paths, mem_shards, mem_sizes,
                           ep_rank, ep_size, device_id, group_id)) {
    delete eng;
    return nullptr;
  }
#ifdef STRATA_GPU
  w6a_auto_load_w2_draft(eng, n_shards, shard_paths);  // [W6-A]
#endif
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
  w8b_auto_load_l20_probe(eng, n_shards, shard_paths);  // [W8-B]
  auto_load_moe_input_scales(eng, n_shards, shard_paths);
#endif
#ifdef STRATA_GPU
  slmc_auto_init_lm_cert_sketch(eng, n_shards, shard_paths);  // [Galaxy G1.2 / v17]
  hd_auto_build_target_shortlist(eng, n_shards, shard_paths);  // [Wave 11 / H3]
#endif
  return eng;
}

void strata_get_scale_info(void* handle, strata::StrataScaleInfo* out_info) {
  if (!handle || !out_info) return;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  memset(out_info, 0, sizeof(*out_info));
  out_info->ep_rank = eng->ep_rank;
  out_info->ep_size = eng->ep_size;
  out_info->ep_e_beg = eng->ep_e_beg;
  out_info->ep_e_local = eng->ep_e_local;
  out_info->dist_device_id = eng->dist_device_id;
  out_info->dist_backend = eng->dist_group ? static_cast<int32_t>(eng->dist_group->backend) : 0;
  out_info->kv_is_fp16 = eng->use_nvfp4_kv ? 3 : (eng->use_fp8_kv ? 2 : (eng->use_fp16_kv ? 1 : 0));
  out_info->batch_kv_is_fp16 = eng->use_batch_nvfp4_kv ? 3 : (eng->use_batch_fp8_kv ? 2 : (eng->use_batch_fp16_kv ? 1 : 0));
  out_info->splitk_enabled = eng->use_splitk_attn ? 1 : 0;
  out_info->max_batch_slots = strata::kMaxBatchSlots;
  out_info->max_batch_ver_m = strata::kMaxBatchVerM;
  out_info->max_context = eng->cfg.max_context;
  out_info->local_experts_bytes = eng->stats.experts_vram_bytes;
  out_info->total_experts_bytes = eng->total_experts_bytes_logical;
}

#ifdef STRATA_GPU
#define STRATA_SET_DEV(eng_ptr) do { \
  if ((eng_ptr) && (eng_ptr)->cfg.use_cuda && (eng_ptr)->dist_device_id >= 0) { \
    (void)cudaSetDevice((eng_ptr)->dist_device_id); \
  } \
} while (0)
#else
#define STRATA_SET_DEV(eng_ptr) do { (void)(eng_ptr); } while (0)
#endif

void strata_destroy(void* handle) {
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
#ifdef STRATA_GPU
  if (eng) eng->gm_rt.abort_for_teardown();
#endif
  strata_sdl_invalidate_or_destroy(handle, true);
  STRATA_SET_DEV(eng);
#ifdef STRATA_GPU
  if (eng) eng->reset_l2_pin_cache();
#endif
  delete eng;
}

void strata_reset(void* handle) {
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
#ifdef STRATA_GPU
  if (eng) eng->reset_l2_pin_cache();
#endif
  if (eng) {
    std::lock_guard<std::mutex> gm_lk(eng->gm_mu);
    for (int32_t s = 0; s < strata::kMaxBatchSlots; ++s) {
      eng->slot_async_gram_active[s] = 0u;
      eng->slot_async_gram_gen[s] = 0ULL;
#ifdef STRATA_GPU
      if (eng->gm_rt.initialized && eng->stream != nullptr) {
        (void)eng->gm_rt.set_slot_state(s, 0ULL, false, eng->stream);
        (void)eng->gm_rt.clear_slot_carryover(s, eng->stream);
      }
#endif
    }
    eng->async_gram_active_count = 0;
  }
  eng->reset_state();
  eng->refresh_hyperdrive_stats_on_gpu_thread();
  eng->refresh_orbital_stats_on_gpu_thread();
}

void strata_reset_cache_stats(void* handle, int32_t flush_cache) {
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  eng->reset_strata_cache_stats(flush_cache != 0);
}

int32_t strata_step(void* handle, int32_t tok, int32_t pos, float* out_logits) {
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  return eng->step(tok, pos, out_logits);
}

int32_t strata_prefill(void* handle, const int32_t* toks, int32_t n_toks,
                       int32_t start_pos, float* out_last_logits) {
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  return eng->prefill(toks, n_toks, start_pos, out_last_logits);
}

int32_t strata_prefill_interruptible(void* handle, const int32_t* toks, int32_t n_toks,
                                     int32_t start_pos, float* out_last_logits,
                                     const volatile uint8_t* preempt_flag, int32_t* out_done_toks) {
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  return eng->prefill_interruptible(toks, n_toks, start_pos, out_last_logits, preempt_flag, out_done_toks);
}

int32_t strata_spec_decode(void* handle, int32_t first_tok, int32_t start_pos,
                           int32_t n_gen, int32_t draft_k, float min_p, int32_t* out_tokens) {
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  return eng->spec_decode(first_tok, start_pos, n_gen, draft_k, min_p, out_tokens);
}

int32_t strata_spec_decode_stream(void* handle, int32_t first_tok, int32_t start_pos,
                                  int32_t n_gen, int32_t draft_k, float min_p,
                                  const int32_t* stop_toks, int32_t n_stop_toks,
                                  strata::strata_token_cb_t on_tokens, void* user_data,
                                  int32_t* out_tokens) {
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  return eng->spec_decode_stream(
      first_tok, start_pos, n_gen, draft_k, min_p, stop_toks, n_stop_toks, on_tokens, user_data, out_tokens);
}

int32_t strata_spec_verify_custom(void* handle, int32_t first_tok, int32_t start_pos,
                                  const int32_t* custom_drafts, int32_t draft_k,
                                  int32_t* out_accepted) {
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  return eng->spec_verify_custom(
      first_tok, start_pos, custom_drafts, draft_k, out_accepted);
}

int32_t strata_generate_batch(void* handle, int32_t B,
                              const int32_t* prompts_flat, const int32_t* prompt_offsets,
                              int32_t n_gen, int32_t* out_tokens,
                              double* out_prefill_ms, double* out_decode_ms) {
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  return eng->generate_batch(
      B, prompts_flat, prompt_offsets, n_gen, out_tokens, out_prefill_ms, out_decode_ms);
}

int32_t strata_slot_pool_init(void* handle, int32_t max_slots) {
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
#ifdef STRATA_GPU
  if (eng) eng->reset_l2_pin_cache();
#endif
  return eng->slot_pool_init(max_slots);
}

int32_t strata_single_to_slot(void* handle, int32_t slot_id, int32_t kv_len) {
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  return eng->single_to_slot(slot_id, kv_len);
}

int32_t strata_slot_to_single(void* handle, int32_t slot_id, int32_t kv_len) {
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  return eng->slot_to_single(slot_id, kv_len);
}

int32_t strata_slot_step_batch(void* handle, int32_t B,
                               const int32_t* slot_ids, const int32_t* toks, const int32_t* positions,
                               int32_t* out_next_toks, float* out_logits) {
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  return eng->slot_step_batch(
      B, slot_ids, toks, positions, out_next_toks, out_logits);
}

int32_t strata_slot_spec_step_batch(void* handle, int32_t B,
                                    const int32_t* slot_ids, const int32_t* cur_toks,
                                    const int32_t* positions, int32_t draft_k,
                                    int32_t* out_emitted, int32_t* out_counts) {
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  return eng->slot_spec_step_batch(
      B, slot_ids, cur_toks, positions, draft_k, out_emitted, out_counts);
}

int32_t strata_slot_prefill_batch(void* handle, int32_t B,
                                  const int32_t* slot_ids, const int32_t* toks_flat,
                                  const int32_t* tok_offsets, const int32_t* start_positions,
                                  int32_t* out_first_toks, float* out_logits) {
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  return eng->slot_prefill_batch(
      B, slot_ids, toks_flat, tok_offsets, start_positions, out_first_toks, out_logits);
}

int32_t strata_warmup_batch_graphs(void* handle, int32_t max_slots, int32_t draft_k) {
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  return eng->warmup_batch_graphs(max_slots, draft_k);
}

int32_t strata_prefix_save(void* handle, int32_t kv_len) {
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  return eng->prefix_save(kv_len);
}

int32_t strata_slot_prefix_save(void* handle, int32_t slot_id, int32_t kv_len) {
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  return eng->slot_prefix_save(slot_id, kv_len);
}

int32_t strata_prefix_restore(void* handle, int32_t snap_id) {
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  return eng->prefix_restore(snap_id);
}

void strata_prefix_free(void* handle, int32_t snap_id) {
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  eng->prefix_free(snap_id);
}

void strata_get_telemetry(void* handle, float* out_excess, float* out_tail) {
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  eng->fetch_telemetry(out_excess, out_tail);
  static const bool trace_ex = (getenv("STRATA_TRACE_EX") && atoi(getenv("STRATA_TRACE_EX")) != 0);
  if (trace_ex && out_excess != nullptr) {
    float tot = 0.0f;
    for (int i = 0; i < strata::CH_COUNT; ++i) tot += out_excess[i];
    if (tot > 0.0f) {
      fprintf(stderr, "[STRATA-TRACE-EX] tot=%.6f", tot);
      for (int i = 0; i < strata::CH_COUNT; ++i) {
        if (out_excess[i] != 0.0f) fprintf(stderr, " ch%d=%.6f", i, out_excess[i]);
      }
      fprintf(stderr, "\n");
    }
  }
}

void strata_get_stats(void* handle, strata::RuntimeStats* out_stats) {
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  *out_stats = eng->stats;
#ifdef STRATA_GPU
  if (eng->vmm_kv_enabled) {
    const int64_t mapped = static_cast<int64_t>(eng->vmm_pool.mapped_bytes());
    out_stats->state_vram_bytes += mapped;
    out_stats->total_vram_bytes += mapped;
  }
#endif
}

void strata_slot_release(void* handle, int32_t slot_id) {
  if (!handle) return;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
#ifdef STRATA_GPU
  if (eng->l2_pin_cache_slot == slot_id) eng->reset_l2_pin_cache();
  if (eng->cfg.use_cuda) {
    eng->release_batch_slot(slot_id);
    eng->refresh_hyperdrive_stats_on_gpu_thread();
    eng->refresh_orbital_stats_on_gpu_thread();
    return;
  }
#endif
  if (slot_id >= 0) {
    if (static_cast<size_t>(slot_id) < eng->slot_mtp_kv_len.size()) eng->slot_mtp_kv_len[static_cast<size_t>(slot_id)] = -1;
    if (static_cast<size_t>(slot_id) < eng->slot_tok_hists.size()) eng->slot_tok_hists[static_cast<size_t>(slot_id)].clear();
    if (static_cast<size_t>(slot_id) < eng->slot_suffix_caches.size()) eng->slot_suffix_caches[static_cast<size_t>(slot_id)].clear_all();
    eng->shadow_reset_slot(slot_id);
    if (slot_id < strata::kMaxBatchSlots) eng->slot_exp_race_seed[slot_id] = 0ULL;
  }
}

int32_t strata_get_vmm_stats(void* handle,
                             int64_t* out_mapped_bytes,
                             int64_t* out_cap_bytes,
                             int64_t* out_free_cache_bytes,
                             int64_t* out_peak_bytes) {
  if (out_mapped_bytes) *out_mapped_bytes = 0;
  if (out_cap_bytes) *out_cap_bytes = 0;
  if (out_free_cache_bytes) *out_free_cache_bytes = 0;
  if (out_peak_bytes) *out_peak_bytes = 0;
  if (!handle) return 0;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
#ifdef STRATA_GPU
  if (eng->vmm_kv_enabled) {
    if (out_mapped_bytes) *out_mapped_bytes = static_cast<int64_t>(eng->vmm_pool.mapped_bytes());
    if (out_cap_bytes) *out_cap_bytes = static_cast<int64_t>(eng->vmm_pool.cap_bytes());
    if (out_free_cache_bytes) *out_free_cache_bytes = static_cast<int64_t>(eng->vmm_pool.cached_free_bytes());
    if (out_peak_bytes) *out_peak_bytes = static_cast<int64_t>(eng->vmm_pool.peak_mapped_bytes());
    return 1;
  }
#endif
  return 0;
}

int64_t strata_get_vmm_warm_cap(void* handle) {
  if (!handle) return 0;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
#ifdef STRATA_GPU
  if (eng->vmm_kv_enabled) return static_cast<int64_t>(eng->vmm_pool.warm_cap_bytes());
#endif
  return 0;
}

float strata_set_single_yarn(void* handle, int32_t need_ctx) {
  if (!handle) return 1.0f;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  return eng->set_single_yarn_for_ctx(need_ctx);
}

float strata_set_slot_yarn(void* handle, int32_t slot_id, int32_t need_ctx) {
  if (!handle) return 1.0f;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  return eng->set_slot_yarn_for_ctx(slot_id, need_ctx);
}

int32_t strata_get_yarn_info(void* handle,
                             float* out_orig_max_pos,
                             float* out_max_yarn,
                             int32_t* out_dynamic) {
  if (out_orig_max_pos) *out_orig_max_pos = 262144.0f;
  if (out_max_yarn) *out_max_yarn = 1.0f;
  if (out_dynamic) *out_dynamic = 0;
  if (!handle) return 0;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  if (out_orig_max_pos) *out_orig_max_pos = eng->orig_max_pos;
  if (out_max_yarn) *out_max_yarn = eng->yarn_factor;
  if (out_dynamic) *out_dynamic = eng->dynamic_yarn_enabled ? 1 : 0;
  return eng->dynamic_yarn_enabled ? 1 : 0;
}

int32_t strata_get_moe_info(void* handle,
                            int32_t* out_mode,
                            float* out_mass_thresh,
                            int32_t* out_min_k,
                            int32_t* out_max_k,
                            int64_t* out_experts_vram_bytes) {
  if (out_mode) *out_mode = 0;
  if (out_mass_thresh) *out_mass_thresh = 0.0f;
  if (out_min_k) *out_min_k = 0;
  if (out_max_k) *out_max_k = 0;
  if (out_experts_vram_bytes) *out_experts_vram_bytes = 0;
  if (!handle) return 0;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  if (out_mode) {
    *out_mode = (eng->moe_sub4_qtype == strata::GGML_Q3_32) ? 1 :
                ((eng->moe_sub4_qtype == strata::GGML_Q2_16) ? 2 : 0);
  }
  if (out_mass_thresh) *out_mass_thresh = eng->moe_prune_mass_thresh;
  if (out_min_k) *out_min_k = eng->moe_prune_min_k;
  if (out_max_k) *out_max_k = eng->moe_prune_max_k;
  if (out_experts_vram_bytes) *out_experts_vram_bytes = eng->stats.experts_vram_bytes;
#ifdef STRATA_GPU
  return (eng->cfg.use_cuda && eng->cfg.exec_mode == 0 && eng->ep_size <= 1) ? 1 : 0;
#else
  return 0;
#endif
}

void strata_test_dequant_row(int32_t qtype, const uint8_t* src, float* dst, int32_t cols) {
  strata::cpu_dequant_row(qtype, src, dst, cols);
}

void strata_set_batch_spec_params(void* handle, float min_p, int32_t min_k) {
  if (!handle) return;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  eng->batch_spec_min_p = min_p;
  eng->batch_spec_min_k = std::max<int32_t>(0, std::min<int32_t>(strata::kMaxBatchDraftK, min_k));
}

void strata_clear_suffix_cache(void* handle) {
  if (!handle) return;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  eng->suffix_cache.clear_all();
  for (auto& sc : eng->slot_suffix_caches) sc.clear_all();
  for (int32_t s = 0; s < static_cast<int32_t>(eng->slot_shadow_drafters.size()); ++s) {
    eng->shadow_reset_slot(s);
  }
  for (int32_t s = 0; s < strata::kMaxBatchSlots; ++s) eng->slot_exp_race_seed[s] = 0ULL;
}

void strata_set_prefill_chunk(void* handle, int32_t chunk_m) {
#ifdef STRATA_GPU
  if (!handle) return;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  eng->prefill_chunk_m = std::max<int32_t>(16, std::min<int32_t>(eng->scratch_max_m, chunk_m));
#else
  (void)handle; (void)chunk_m;
#endif
}

void strata_set_prefill_profile(void* handle, int32_t enabled) {
#ifdef STRATA_GPU
  if (!handle) return;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  eng->prefill_profile_enabled = (enabled != 0);
#else
  (void)handle; (void)enabled;
#endif
}

void strata_set_w3_fp4_prefill(int32_t mode) {
#if defined(STRATA_GPU) && defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0) && !defined(STRATA_HIP_AMD)
  int cur_dev = 0;
  cudaDeviceProp prop{};
  if (cudaGetDevice(&cur_dev) == cudaSuccess &&
      cudaGetDeviceProperties(&prop, cur_dev) == cudaSuccess &&
      prop.major >= 12) {
    strata::w3_fp4_prefill_mode_storage() = (mode == 1 || mode == 2) ? mode : 0;
  } else {
    strata::w3_fp4_prefill_mode_storage() = 0;
  }
#else
  (void)mode;
#endif
}

void strata_set_v135_lt_mask(void* handle, int32_t mask) {
#ifdef STRATA_GPU
  if (!handle) return;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  eng->v135_lt_mask = mask;
#else
  (void)handle; (void)mask;
#endif
}

static inline void invalidate_engine_graphs(strata::Qwen38Engine* eng) {
#ifdef STRATA_GPU
  if (!eng) return;
  if (eng->stream) cudaStreamSynchronize(eng->stream);
  if (eng->copy_stream) cudaStreamSynchronize(eng->copy_stream);
  eng->batch_async_tail_pending = false;
  if (eng->decode_graph_b1_lm6_exec) { cudaGraphExecDestroy(eng->decode_graph_b1_lm6_exec); eng->decode_graph_b1_lm6_exec = nullptr; }
  if (eng->decode_graph_b1_lm6) { cudaGraphDestroy(eng->decode_graph_b1_lm6); eng->decode_graph_b1_lm6 = nullptr; }
  eng->graph_b1_lm6_captured = false;
  for (int m = 0; m <= strata::kMaxVerifyM; ++m) {
    if (eng->decode_graph_execs[m]) { cudaGraphExecDestroy(eng->decode_graph_execs[m]); eng->decode_graph_execs[m] = nullptr; }
    if (eng->decode_graphs[m]) { cudaGraphDestroy(eng->decode_graphs[m]); eng->decode_graphs[m] = nullptr; }
    eng->graph_captured[m] = false;
    if (eng->rollback_graph_execs[m]) { cudaGraphExecDestroy(eng->rollback_graph_execs[m]); eng->rollback_graph_execs[m] = nullptr; }
    if (eng->rollback_graphs[m]) { cudaGraphDestroy(eng->rollback_graphs[m]); eng->rollback_graphs[m] = nullptr; }
    eng->rollback_captured[m] = false;
    if (eng->mtp_kv_graph_execs[m]) { cudaGraphExecDestroy(eng->mtp_kv_graph_execs[m]); eng->mtp_kv_graph_execs[m] = nullptr; }
    if (eng->mtp_kv_graphs[m]) { cudaGraphDestroy(eng->mtp_kv_graphs[m]); eng->mtp_kv_graphs[m] = nullptr; }
    eng->mtp_kv_captured[m] = false;
    for (int a = 0; a <= strata::kMaxVerifyM; ++a) {
      if (eng->tree_decode_graph_execs[m][a]) { cudaGraphExecDestroy(eng->tree_decode_graph_execs[m][a]); eng->tree_decode_graph_execs[m][a] = nullptr; }
      if (eng->tree_decode_graphs[m][a]) { cudaGraphDestroy(eng->tree_decode_graphs[m][a]); eng->tree_decode_graphs[m][a] = nullptr; }
      eng->tree_decode_captured[m][a] = false;
    }
    for (int a = 0; a < 3; ++a) {
      if (eng->tree_rb_graph_execs[m][a]) { cudaGraphExecDestroy(eng->tree_rb_graph_execs[m][a]); eng->tree_rb_graph_execs[m][a] = nullptr; }
      if (eng->tree_rb_graphs[m][a]) { cudaGraphDestroy(eng->tree_rb_graphs[m][a]); eng->tree_rb_graphs[m][a] = nullptr; }
      eng->tree_rb_captured[m][a] = false;
    }
  }
  if (eng->mtp_step_graph_exec) { cudaGraphExecDestroy(eng->mtp_step_graph_exec); eng->mtp_step_graph_exec = nullptr; }
  if (eng->mtp_step_graph) { cudaGraphDestroy(eng->mtp_step_graph); eng->mtp_step_graph = nullptr; }
  eng->mtp_graph_captured = false;
  for (int k = 0; k < strata::kMaxVerifyM; ++k) {
    if (eng->mtp_chain_graph_execs[k]) { cudaGraphExecDestroy(eng->mtp_chain_graph_execs[k]); eng->mtp_chain_graph_execs[k] = nullptr; }
    if (eng->mtp_chain_graphs[k]) { cudaGraphDestroy(eng->mtp_chain_graphs[k]); eng->mtp_chain_graphs[k] = nullptr; }
    eng->mtp_chain_captured[k] = false;
    if (eng->mtp_chain_prob_graph_execs[k]) { cudaGraphExecDestroy(eng->mtp_chain_prob_graph_execs[k]); eng->mtp_chain_prob_graph_execs[k] = nullptr; }
    if (eng->mtp_chain_prob_graphs[k]) { cudaGraphDestroy(eng->mtp_chain_prob_graphs[k]); eng->mtp_chain_prob_graphs[k] = nullptr; }
    eng->mtp_chain_prob_captured[k] = false;
    for (int a = 0; a < 3; ++a) {
      if (eng->mtp_tree_graph_execs[k][a]) { cudaGraphExecDestroy(eng->mtp_tree_graph_execs[k][a]); eng->mtp_tree_graph_execs[k][a] = nullptr; }
      if (eng->mtp_tree_graphs[k][a]) { cudaGraphDestroy(eng->mtp_tree_graphs[k][a]); eng->mtp_tree_graphs[k][a] = nullptr; }
      eng->mtp_tree_captured[k][a] = false;
    }
  }
  for (int m = 0; m <= strata::kMaxBatchSlots; ++m) {
    if (eng->batch_graph_execs[m]) { cudaGraphExecDestroy(eng->batch_graph_execs[m]); eng->batch_graph_execs[m] = nullptr; }
    if (eng->batch_graphs[m]) { cudaGraphDestroy(eng->batch_graphs[m]); eng->batch_graphs[m] = nullptr; }
    eng->batch_graph_captured[m] = false;
    if (eng->batch_graph_lm6_execs[m]) { cudaGraphExecDestroy(eng->batch_graph_lm6_execs[m]); eng->batch_graph_lm6_execs[m] = nullptr; }
    if (eng->batch_graph_lm6[m]) { cudaGraphDestroy(eng->batch_graph_lm6[m]); eng->batch_graph_lm6[m] = nullptr; }
    eng->batch_graph_lm6_captured[m] = false;
    if (eng->batch_mtp_graph_execs[m]) { cudaGraphExecDestroy(eng->batch_mtp_graph_execs[m]); eng->batch_mtp_graph_execs[m] = nullptr; }
    if (eng->batch_mtp_graphs[m]) { cudaGraphDestroy(eng->batch_mtp_graphs[m]); eng->batch_mtp_graphs[m] = nullptr; }
    eng->batch_mtp_graph_captured[m] = false;
    if (eng->batch_mtp_suf_kv_graph_execs[m]) { cudaGraphExecDestroy(eng->batch_mtp_suf_kv_graph_execs[m]); eng->batch_mtp_suf_kv_graph_execs[m] = nullptr; }
    if (eng->batch_mtp_suf_kv_graphs[m]) { cudaGraphDestroy(eng->batch_mtp_suf_kv_graphs[m]); eng->batch_mtp_suf_kv_graphs[m] = nullptr; }
    eng->batch_mtp_suf_kv_captured[m] = false;
    if (eng->batch_rb_ragged_graph_execs[m]) { cudaGraphExecDestroy(eng->batch_rb_ragged_graph_execs[m]); eng->batch_rb_ragged_graph_execs[m] = nullptr; }
    if (eng->batch_rb_ragged_graphs[m]) { cudaGraphDestroy(eng->batch_rb_ragged_graphs[m]); eng->batch_rb_ragged_graphs[m] = nullptr; }
    eng->batch_rb_ragged_captured[m] = false;
    for (int k = 0; k <= strata::kMaxBatchDraftK; ++k) {
      if (eng->batch_mtp_chain_graph_execs[m][k]) { cudaGraphExecDestroy(eng->batch_mtp_chain_graph_execs[m][k]); eng->batch_mtp_chain_graph_execs[m][k] = nullptr; }
      if (eng->batch_mtp_chain_graphs[m][k]) { cudaGraphDestroy(eng->batch_mtp_chain_graphs[m][k]); eng->batch_mtp_chain_graphs[m][k] = nullptr; }
      eng->batch_mtp_chain_captured[m][k] = false;
      if (eng->batch_mtp_chain_prob_graph_execs[m][k]) { cudaGraphExecDestroy(eng->batch_mtp_chain_prob_graph_execs[m][k]); eng->batch_mtp_chain_prob_graph_execs[m][k] = nullptr; }
      if (eng->batch_mtp_chain_prob_graphs[m][k]) { cudaGraphDestroy(eng->batch_mtp_chain_prob_graphs[m][k]); eng->batch_mtp_chain_prob_graphs[m][k] = nullptr; }
      eng->batch_mtp_chain_prob_captured[m][k] = false;
      if (eng->batch_mtp_chain_spec_graph_execs[m][k]) { cudaGraphExecDestroy(eng->batch_mtp_chain_spec_graph_execs[m][k]); eng->batch_mtp_chain_spec_graph_execs[m][k] = nullptr; }
      if (eng->batch_mtp_chain_spec_graphs[m][k]) { cudaGraphDestroy(eng->batch_mtp_chain_spec_graphs[m][k]); eng->batch_mtp_chain_spec_graphs[m][k] = nullptr; }
      eng->batch_mtp_chain_spec_captured[m][k] = false;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
      eng->batch_mtp_chain_prob_is_cond[m][k] = false;
#endif
    }
#ifdef STRATA_HIP_AMD
    for (int k = 0; k < 2; ++k) {
      if (eng->batch_mtp_hip_step_prob_execs[m][k]) { cudaGraphExecDestroy(eng->batch_mtp_hip_step_prob_execs[m][k]); eng->batch_mtp_hip_step_prob_execs[m][k] = nullptr; }
      if (eng->batch_mtp_hip_step_prob_graphs[m][k]) { cudaGraphDestroy(eng->batch_mtp_hip_step_prob_graphs[m][k]); eng->batch_mtp_hip_step_prob_graphs[m][k] = nullptr; }
      eng->batch_mtp_hip_step_prob_captured[m][k] = false;
    }
    for (int k = 0; k < strata::kMaxBatchDraftK; ++k) {
      if (eng->batch_mtp_hip_step_spec_execs[m][k]) { cudaGraphExecDestroy(eng->batch_mtp_hip_step_spec_execs[m][k]); eng->batch_mtp_hip_step_spec_execs[m][k] = nullptr; }
      if (eng->batch_mtp_hip_step_spec_graphs[m][k]) { cudaGraphDestroy(eng->batch_mtp_hip_step_spec_graphs[m][k]); eng->batch_mtp_hip_step_spec_graphs[m][k] = nullptr; }
      eng->batch_mtp_hip_step_spec_captured[m][k] = false;
    }
#endif
    for (int s = 0; s <= strata::kMaxBatchDraftK + 1; ++s) {
      if (eng->batch_ver_graph_execs[m][s]) { cudaGraphExecDestroy(eng->batch_ver_graph_execs[m][s]); eng->batch_ver_graph_execs[m][s] = nullptr; }
      if (eng->batch_ver_graphs[m][s]) { cudaGraphDestroy(eng->batch_ver_graphs[m][s]); eng->batch_ver_graphs[m][s] = nullptr; }
      eng->batch_ver_graph_captured[m][s] = false;
      if (eng->batch_rb_graph_execs[m][s]) { cudaGraphExecDestroy(eng->batch_rb_graph_execs[m][s]); eng->batch_rb_graph_execs[m][s] = nullptr; }
      if (eng->batch_rb_graphs[m][s]) { cudaGraphDestroy(eng->batch_rb_graphs[m][s]); eng->batch_rb_graphs[m][s] = nullptr; }
      eng->batch_rb_graph_captured[m][s] = false;
    }
  }
  for (int c = 0; c <= strata::kMaxBatchVerM; ++c) {
    if (eng->batch_mtp_kv_graph_execs[c]) { cudaGraphExecDestroy(eng->batch_mtp_kv_graph_execs[c]); eng->batch_mtp_kv_graph_execs[c] = nullptr; }
    if (eng->batch_mtp_kv_graphs[c]) { cudaGraphDestroy(eng->batch_mtp_kv_graphs[c]); eng->batch_mtp_kv_graphs[c] = nullptr; }
    eng->batch_mtp_kv_graph_captured[c] = false;
  }
  for (auto& kv : eng->batch_ver_ragged_graphs) {
    if (kv.second.second) cudaGraphExecDestroy(kv.second.second);
    if (kv.second.first) cudaGraphDestroy(kv.second.first);
  }
  eng->batch_ver_ragged_graphs.clear();
  for (auto& kv : eng->prefill_graphs) {
    if (kv.second.second) cudaGraphExecDestroy(kv.second.second);
    if (kv.second.first) cudaGraphDestroy(kv.second.first);
  }
  eng->prefill_graphs.clear();
  eng->destroy_loop_graphs();
  eng->df2.destroy_graphs();
  strata_sdl_invalidate_or_destroy(eng, false);
  eng->stats.cuda_graph_captured = 0;
  eng->stats.mtp_graph_captured = 0;
  (void)cudaGetLastError();  // Clear any non-fatal HIP graph teardown error on caller thread
#else
  (void)eng;
#endif
}

int32_t strata_hotswap_moe(void* handle,
                           int32_t target_mode,
                           float mass_thresh,
                           int32_t min_k,
                           int32_t max_k,
                           int64_t vmm_cap_mib,
                           int64_t vmm_warm_mib) {
#ifdef STRATA_GPU
  if (!handle) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  if (!eng->cfg.use_cuda || eng->cfg.exec_mode != 0 || eng->ep_size > 1) return -1;
  int32_t target_sub4 = 0;
#ifdef STRATA_HIP_AMD
  // Wave 8 Items 5 & 6: Native RDNA 3.5 QuaRot Hadamard MoE hotswap modes (0=I4_H, 1=Q3_H, 2=Q2_H)
  if (target_mode == 0) {
    target_sub4 = strata::GGML_I4_H;
  } else if (target_mode == 1) {
    target_sub4 = strata::GGML_Q3_H;
  } else if (target_mode == 2) {
    target_sub4 = strata::GGML_Q2_H;
  } else {
    return -1;
  }
#else
  if (target_mode == 0) {
    target_sub4 = 0;
  } else if (target_mode == 1) {
    target_sub4 = strata::GGML_Q3_32;
  } else if (target_mode == 2) {
    target_sub4 = strata::GGML_Q2_16;
  } else {
    return -1;
  }
#endif

  auto apply_params = [&](bool apply_vmm) {
    if (mass_thresh >= 0.0f) {
      eng->moe_prune_mass_thresh = (mass_thresh > 0.0f && mass_thresh < 1.0f) ? mass_thresh : 0.0f;
    }
    if (min_k > 0) {
      eng->moe_prune_min_k = std::max<int32_t>(1, std::min<int32_t>(eng->cfg.n_experts_used, min_k));
    }
    if (max_k >= 0) {
      eng->moe_prune_max_k = (max_k > 0 && max_k < eng->cfg.n_experts_used) ? max_k : 0;
    }
    if (apply_vmm && eng->vmm_kv_enabled && vmm_cap_mib >= 256) {
      const size_t new_cap = static_cast<size_t>(vmm_cap_mib) << 20;
      const size_t new_warm = (vmm_warm_mib >= 0)
          ? (static_cast<size_t>(vmm_warm_mib) << 20)
          : eng->vmm_pool.warm_cap_bytes();
      eng->vmm_pool.set_limits(new_cap, new_warm);
    }
  };

  // Fast path: same MoE weight quantization (e.g. Q3_32 unpruned <-> Q3_32 + 0.90 pruning) -> 0 ms NVMe I/O!
  if (target_sub4 == eng->moe_sub4_qtype) {
    invalidate_engine_graphs(eng);
    apply_params(true);
    fprintf(stderr, "[STRATA-MOE-HOTSWAP] Fast-path param update (mode=%d, thresh=%.3f, min_k=%d, max_k=%d, 0 ms I/O)\n",
            target_mode, eng->moe_prune_mass_thresh, eng->moe_prune_min_k, eng->moe_prune_max_k);
    return 1;
  }

  if (eng->stream) cudaStreamSynchronize(eng->stream);
  if (eng->copy_stream) cudaStreamSynchronize(eng->copy_stream);
  invalidate_engine_graphs(eng);
  eng->release_single_kv();
  for (int32_t s = 0; s < eng->batch_pool_cap; ++s) {
    eng->release_batch_slot(s);
  }
  eng->reset_l2_pin_cache();
  if (eng->vmm_kv_enabled) {
    // When switching to larger NVFP4 weights (or shrinking KV cap), release warm VMM handles BEFORE cudaMalloc
    // so Linux unified memory has maximum contiguous headroom (~96 GiB free during the swap).
    if (vmm_cap_mib >= 256 && (static_cast<size_t>(vmm_cap_mib) << 20) < eng->vmm_pool.cap_bytes()) {
      const size_t new_cap = static_cast<size_t>(vmm_cap_mib) << 20;
      const size_t new_warm = (vmm_warm_mib >= 0)
          ? (static_cast<size_t>(vmm_warm_mib) << 20)
          : eng->vmm_pool.warm_cap_bytes();
      eng->vmm_pool.set_limits(new_cap, new_warm);
    }
    if (target_mode == 0) {
      eng->vmm_pool.trim_free_cache();
    }
  }

  const int32_t prev_sub4 = eng->moe_sub4_qtype;
  eng->free_vmm_weight_slab(eng->vmm_experts_slab, eng->d_experts);
  eng->d_experts_bytes = 0;
  if (eng->d_experts_p6_meta) {
    cudaFree(eng->d_experts_p6_meta);
    eng->d_experts_p6_meta = nullptr;
  }

  if (!strata::load_mode0_moe_experts(eng, target_sub4, true)) {
    fprintf(stderr, "[STRATA-MOE-HOTSWAP] Reload failed; attempting rollback to previous qtype=%d...\n", prev_sub4);
    (void)strata::load_mode0_moe_experts(eng, prev_sub4, true);
    eng->stats.experts_vram_bytes = static_cast<int64_t>(eng->d_experts_bytes + eng->d_bypass_bytes);
    eng->stats.total_vram_bytes = eng->stats.backbone_vram_bytes + eng->stats.experts_vram_bytes +
                                  eng->stats.state_vram_bytes + eng->stats.mtp_vram_bytes;
    return -2;
  }

  apply_params(true);
  eng->stats.experts_vram_bytes = static_cast<int64_t>(eng->d_experts_bytes + eng->d_bypass_bytes);
  eng->stats.total_vram_bytes = eng->stats.backbone_vram_bytes + eng->stats.experts_vram_bytes +
                                eng->stats.state_vram_bytes + eng->stats.mtp_vram_bytes;
  return 0;
#else
  (void)handle; (void)target_mode; (void)mass_thresh; (void)min_k; (void)max_k; (void)vmm_cap_mib; (void)vmm_warm_mib;
  return -1;
#endif
}

void strata_set_qsa_enabled(void* handle, int32_t enabled) {
#ifdef STRATA_GPU
  if (!handle) return;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  const bool next_en = (enabled != 0);
  if (eng->qsa_enabled == next_en) return;
  eng->qsa_enabled = next_en;
  invalidate_engine_graphs(eng);
  eng->invalidate_single_mtp_qsa();
  if (eng->d_b_mtp_qsa_n_sel && eng->batch_pool_cap > 0 && eng->stream) {
    cudaMemsetAsync(eng->d_b_mtp_qsa_n_sel, 0xFF, static_cast<size_t>(eng->batch_pool_cap) * sizeof(int32_t), eng->stream);
    if (eng->d_b_mtp_qsa_tail0) {
      cudaMemsetAsync(eng->d_b_mtp_qsa_tail0, 0xFF, static_cast<size_t>(eng->batch_pool_cap) * sizeof(int32_t), eng->stream);
    }
    cudaStreamSynchronize(eng->stream);
  }
#else
  (void)handle; (void)enabled;
#endif
}

void strata_test_q8x2_quant_dequant(const float* src, float* dst, int32_t cols) {
  std::vector<int8_t> qh(static_cast<size_t>(cols)), ql(static_cast<size_t>(cols));
  std::vector<float> sh(static_cast<size_t>(cols >> 4));
  strata::cpu_q8x2_quant16(src, cols, qh.data(), ql.data(), sh.data(), nullptr);
  strata::cpu_q8x2_dequant16(qh.data(), ql.data(), sh.data(), cols, dst);
}

int32_t strata_load_dflash2(void* handle, const char* dir_path) {
#ifdef STRATA_GPU
  if (!handle || !dir_path || !dir_path[0]) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  if (!eng->cfg.use_cuda) return -1;
  invalidate_engine_graphs(eng);
  const bool ok = eng->df2.load_from_dir(
      dir_path, eng->cfg.hidden, eng->cfg.vocab, eng->cfg.n_layers,
      eng->lm_head, eng->lm_head_mtp_nvfp4, eng->stream);
  if (!ok) return -1;
  // [PR-QWEN-90-P5C] Auto-discover lm_head_w2_{96k,48k,32k}_freq.sw2v in DFlash2 dir when manifest.lm_head_w2_98k is absent.
  const bool no_w2_df2   = (getenv("STRATA_NO_W2_DRAFT") && atoi(getenv("STRATA_NO_W2_DRAFT")) != 0);
  const bool no_sw2v_df2 = (getenv("STRATA_NO_SW2V") && atoi(getenv("STRATA_NO_SW2V")) != 0);
  if (eng->lm_head_w2_draft.ptr == nullptr && !no_w2_df2 && !no_sw2v_df2) {
    std::string df2_dir(dir_path);
    if (!df2_dir.empty() && df2_dir.back() != '/') df2_dir.push_back('/');
    const std::string req_tag = w8b_parse_w2_shortlist_tag();
    std::vector<std::string> sw2v_tags;
    if (!req_tag.empty()) sw2v_tags.push_back(req_tag);
    for (const char* def_tag : {"96k", "48k", "32k"}) {
      if (req_tag != def_tag) sw2v_tags.emplace_back(def_tag);
    }
    for (const std::string& tag : sw2v_tags) {
      const std::string sw2v_p = df2_dir + "lm_head_w2_" + tag + "_freq.sw2v";
      if (access(sw2v_p.c_str(), R_OK) == 0 &&
          strata_load_w2_draft_lm_head_vmap_file(eng, sw2v_p.c_str(), nullptr, 0, 0, eng->cfg.hidden, 0) == 0) {
        eng->w2_draft_sw2v_autoloaded = true;
        fprintf(stderr, "[qwen:shortlist] Auto-discovered %s W2 shortlist %s in DFlash2 dir\n",
                tag.c_str(), sw2v_p.c_str());
        break;
      }
    }
  }
  const strata::RawMatrixDesc& base_draft =
      eng->lm_head_mtp_nvfp4.ptr ? eng->lm_head_mtp_nvfp4
      : (eng->df2.own_lm_nvfp4.ptr ? eng->df2.own_lm_nvfp4
         : ((eng->lm_head.qtype == strata::GGML_NVFP4) ? eng->lm_head : eng->df2.own_lm_nvfp4));
  if (eng->lm_head_mtp_short.ptr == nullptr && base_draft.ptr != nullptr &&
      base_draft.rows >= 131072) {
    const int32_t v_short = 65536;
    std::vector<int32_t> h_vmap(static_cast<size_t>(v_short));
    int32_t n_spec = 0;
    constexpr int32_t spec_start = 248044;
    if (base_draft.rows >= 248077) n_spec = std::min<int32_t>(64, base_draft.rows - spec_start);
    const int32_t n_base = v_short - n_spec;
    for (int32_t i = 0; i < n_base; ++i) h_vmap[static_cast<size_t>(i)] = i;
    for (int32_t i = 0; i < n_spec; ++i) h_vmap[static_cast<size_t>(n_base + i)] = spec_start + i;
    const bool base_is_p6 = (base_draft.qtype == strata::GGML_NVFP4 && base_draft.p6_dense_active != 0u &&
                             (base_draft.cols & 255) == 0);
    const int32_t q_rb_s  = base_draft.cols >> 1;
    const int32_t s6_rb_s = strata::nvfp4_p6_s6_row_bytes(base_draft.cols);
    const size_t short_bytes = base_is_p6
        ? (static_cast<size_t>(v_short) * static_cast<size_t>(q_rb_s + s6_rb_s))
        : (static_cast<size_t>(v_short) * static_cast<size_t>(base_draft.row_bytes));
    if (cudaMalloc(&eng->d_mtp_draft_vocab_map, static_cast<size_t>(v_short) * sizeof(int32_t)) == cudaSuccess &&
        cudaMalloc(&eng->d_lm_head_mtp_short, short_bytes) == cudaSuccess) {
      cudaMemcpy(eng->d_mtp_draft_vocab_map, h_vmap.data(), static_cast<size_t>(v_short) * sizeof(int32_t), cudaMemcpyHostToDevice);
      if (base_is_p6) {
        strata::k_gather_rows_u8<<<v_short, 256, 0, eng->stream>>>(
            base_draft.ptr, eng->d_lm_head_mtp_short, eng->d_mtp_draft_vocab_map, v_short, q_rb_s);
        strata::k_gather_rows_u8<<<v_short, 256, 0, eng->stream>>>(
            base_draft.ptr + static_cast<size_t>(base_draft.rows) * static_cast<size_t>(q_rb_s),
            eng->d_lm_head_mtp_short + static_cast<size_t>(v_short) * static_cast<size_t>(q_rb_s),
            eng->d_mtp_draft_vocab_map, v_short, s6_rb_s);
      } else {
        strata::k_gather_rows_u8<<<v_short, 256, 0, eng->stream>>>(
            base_draft.ptr, eng->d_lm_head_mtp_short, eng->d_mtp_draft_vocab_map, v_short, base_draft.row_bytes);
      }
      cudaStreamSynchronize(eng->stream);
      eng->lm_head_mtp_short = base_draft;
      eng->lm_head_mtp_short.ptr = eng->d_lm_head_mtp_short;
      eng->lm_head_mtp_short.rows = v_short;
    }
  }
  // Handle load-after-slot_pool_init ordering: allocate DFlash2 batch pool + verify/rollback buffers if needed!
  if (eng->batch_pool_cap > 0) {
    if (!eng->d_b_gdn_S_bak || !eng->d_b_ver_qkv) {
      const int32_t prev_cap = eng->batch_pool_cap;
      eng->batch_pool_cap = 0;
      eng->ensure_cuda_batch_pool(prev_cap);
    } else {
      eng->df2.ensure_batch_pool(eng->batch_pool_cap);
      if (eng->loop_pack.loaded && eng->loop_n_core_lin > 0 &&
          (!eng->loop_batch_state[0].ready || !eng->loop_batch_state[0].d_b_gdn_S_bak)) {
        eng->init_loop_batch_state(eng->batch_pool_cap);
      }
    }
  }
  // [LANE-C] 2F: Build CoactTree Layer-0 router signatures once (~1.98 MiB, ~5 ms; kill-switch STRATA_NO_COACT_TREE=1)
  eng->build_df2_l0_router_sig();
  // [W6-A] Bind fixed-address DynCtx buffers to DFlash2State after load_from_dir
  eng->df2.set_dyn_ctx_ptrs(eng->d_df2_dyn_ctx_ids, eng->d_df2_dyn_ctx_cnt,
                            strata::Qwen38Engine::kDf2DynSlots, strata::Qwen38Engine::kDf2SingleDynSlot);
  // [W8-B] Bind fixed-address per-slot GPU suffix rings to DFlash2State after load_from_dir
  eng->df2.set_sdl_hist_ptrs(eng->d_sdl_hist_toks, eng->d_sdl_hist_len, strata::Qwen38Engine::kDf2DynSlots);
  return 0;
#else
  (void)handle; (void)dir_path;
  return -1;
#endif
}

void strata_set_dflash2_enabled(void* handle, int32_t enabled) {
#ifdef STRATA_GPU
  if (!handle) return;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  const bool next_en = (enabled != 0) && eng->df2.loaded;
  if (eng->df2.enabled == next_en) return;
  eng->df2.enabled = next_en;
  eng->df2.kv_len = 0;
  std::fill(eng->df2.slot_kv_len.begin(), eng->df2.slot_kv_len.end(), -1);
  invalidate_engine_graphs(eng);
#else
  (void)handle; (void)enabled;
#endif
}

// =============================================================================
// Generic Looped-Core Sidecar Pack (NTLP v1) C ABI Exports
// =============================================================================

int32_t strata_load_loop_pack(void* handle, const char* dir_path) {
#ifdef STRATA_GPU
  if (!handle || !dir_path || !dir_path[0]) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  if (!eng->cfg.use_cuda) return -1;
  invalidate_engine_graphs(eng);
  return eng->load_loop_pack(dir_path) ? 0 : -1;
#else
  (void)handle; (void)dir_path;
  return -1;
#endif
}

int32_t strata_set_default_loop_passes(void* handle, int32_t num_passes) {
#ifdef STRATA_GPU
  if (!handle) return 1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  if (!eng->loop_pack.loaded) return 1;
  const int32_t eff = eng->loop_pack.clamp_passes(num_passes);
  eng->loop_pack.default_passes = eff;
  eng->cur_single_loop_passes = eff;
  return eff;
#else
  (void)handle; (void)num_passes;
  return 1;
#endif
}

int32_t strata_set_single_loop_passes(void* handle, int32_t num_passes) {
#ifdef STRATA_GPU
  if (!handle) return 1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  return eng->set_single_loop_passes(num_passes);
#else
  (void)handle; (void)num_passes;
  return 1;
#endif
}

int32_t strata_set_slot_loop_passes(void* handle, int32_t slot_id, int32_t num_passes) {
#ifdef STRATA_GPU
  if (!handle) return 1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  return eng->set_slot_loop_passes(slot_id, num_passes);
#else
  (void)handle; (void)slot_id; (void)num_passes;
  return 1;
#endif
}

float strata_set_default_loop_cd_omega(void* handle, float omega) {
#ifdef STRATA_GPU
  if (!handle) return 0.0f;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  return eng->set_default_loop_cd_omega(omega);
#else
  (void)handle; (void)omega;
  return 0.0f;
#endif
}

float strata_set_single_loop_cd_omega(void* handle, float omega) {
#ifdef STRATA_GPU
  if (!handle) return 0.0f;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  return eng->set_single_loop_cd_omega(omega);
#else
  (void)handle; (void)omega;
  return 0.0f;
#endif
}

float strata_set_slot_loop_cd_omega(void* handle, int32_t slot_id, float omega) {
#ifdef STRATA_GPU
  if (!handle) return 0.0f;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  return eng->set_slot_loop_cd_omega(slot_id, omega);
#else
  (void)handle; (void)slot_id; (void)omega;
  return 0.0f;
#endif
}

int32_t strata_get_loop_info(void* handle,
                             int32_t* out_loaded,
                             int32_t* out_default_passes,
                             int32_t* out_max_passes,
                             int32_t* out_core_start,
                             int32_t* out_core_end) {
  if (out_loaded) *out_loaded = 0;
  if (out_default_passes) *out_default_passes = 1;
  if (out_max_passes) *out_max_passes = 1;
  if (out_core_start) *out_core_start = 0;
  if (out_core_end) *out_core_end = 0;
#ifdef STRATA_GPU
  if (!handle) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  if (eng->loop_pack.loaded) {
    if (out_loaded) *out_loaded = 1;
    if (out_default_passes) *out_default_passes = eng->loop_pack.default_passes;
    if (out_max_passes) *out_max_passes = eng->loop_pack.max_passes;
    if (out_core_start) *out_core_start = eng->loop_pack.core_start;
    if (out_core_end) *out_core_end = eng->loop_pack.core_end;
  }
  return 0;
#else
  (void)handle;
  return 0;
#endif
}

// [GCPU Upgrade #1] Query CUDA 12.4+ Conditional-IF loop-halt graph support & live telemetry.
// Returns 1 if compiled AND runtime-enabled on this GPU, 0 otherwise (-1 on null handle when STRATA_GPU).
int32_t strata_get_loop_cond_graph_info(void* handle,
                                        int32_t* out_compiled,
                                        int32_t* out_runtime_enabled,
                                        int32_t* out_captured_slots,
                                        uint64_t* out_total_launches,
                                        int32_t* out_last_halted_pass) {
#ifdef STRATA_GPU
  if (out_compiled)         *out_compiled = strata::CondGraphSupportInfo::compiled_with_cond_graphs() ? 1 : 0;
  if (out_runtime_enabled)  *out_runtime_enabled = strata::CondGraphSupportInfo::runtime_enabled() ? 1 : 0;
#else
  if (out_compiled)         *out_compiled = 0;
  if (out_runtime_enabled)  *out_runtime_enabled = 0;
#endif
  if (out_captured_slots)   *out_captured_slots = 0;
  if (out_total_launches)   *out_total_launches = 0;
  if (out_last_halted_pass) *out_last_halted_pass = -1;
#ifdef STRATA_GPU
  if (!handle) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  if (out_captured_slots)   *out_captured_slots   = static_cast<int32_t>(eng->loop_cond_pool.size());
  if (out_total_launches)   *out_total_launches   = eng->loop_cond_pool.total_launches();
  if (out_last_halted_pass) *out_last_halted_pass = eng->loop_cond_ctrl.last_halted_pass();
  return strata::CondGraphSupportInfo::runtime_enabled() ? 1 : 0;
#else
  (void)handle;
  return 0;
#endif
}

// [Weitzman] Configure scalar halt_eps (disables per-pass mode; bit-identical to default path).
int32_t strata_set_loop_halt_eps(void* handle, float halt_eps) {
#ifdef STRATA_GPU
  if (!handle) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  if (!eng->loop_pack.loaded) return -1;
  if (eng->stream) cudaStreamSynchronize(eng->stream);
  const float clean_eps = (std::isfinite(halt_eps) && halt_eps > 0.0f) ? halt_eps : 0.0f;
  eng->loop_pack.halt_eps = clean_eps;
  eng->loop_pack.use_per_pass_halt_eps = false;
  eng->loop_cond_pool.destroy(eng->stream);
  eng->loop_cond_failed_keys.clear();
  return 0;
#else
  (void)handle; (void)halt_eps;
  return -1;
#endif
}

// [Weitzman] Opt-in per-pass halt_eps_by_pass[0..7] setter (index 0 forced to 0.0f for Pass-1 invariance).
// Updates GPU table in-place (32B H2D copy); only invalidates conditional graph pool if toggling mode.
int32_t strata_set_loop_halt_eps_by_pass(void* handle, int32_t enabled, const float* eps_by_pass_8) {
#ifdef STRATA_GPU
  if (!handle) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  if (!eng->loop_pack.loaded) return -1;
  if (eng->stream) cudaStreamSynchronize(eng->stream);
  const bool next_en = (enabled != 0);
  const bool mode_changed = (eng->loop_pack.use_per_pass_halt_eps != next_en);
  if (!eng->loop_pack.set_per_pass_halt_eps(next_en, eps_by_pass_8)) return -1;
  if (mode_changed) {
    eng->loop_cond_pool.destroy(eng->stream);
    eng->loop_cond_failed_keys.clear();
  }
  return 0;
#else
  (void)handle; (void)enabled; (void)eps_by_pass_8;
  return -1;
#endif
}

// [Weitzman Telemetry] Read last computed per-token residual velocity from d_tok_vel (read-only).
int32_t strata_get_last_tok_vel(void* handle, float* out_vel, int32_t max_m) {
#ifdef STRATA_GPU
  if (!handle || !out_vel || max_m <= 0) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  if (!eng->loop_pack.loaded || eng->loop_pack.d_tok_vel == nullptr) return -1;
  const int32_t n = std::min<int32_t>(max_m, 256);
  if (eng->stream) cudaStreamSynchronize(eng->stream);
  if (cudaMemcpy(out_vel, eng->loop_pack.d_tok_vel,
                 static_cast<size_t>(n) * sizeof(float),
                 cudaMemcpyDeviceToHost) != cudaSuccess) {
    return -1;
  }
  return n;
#else
  (void)handle; (void)out_vel; (void)max_m;
  return -1;
#endif
}

// =============================================================================
// Wave V14 Ultrafast C ABI Exports (100% Backward-Compatible)
// =============================================================================

int32_t strata_set_w2_draft_lm_head(void* handle, const uint8_t* host_ptr,
                                    int32_t rows, int32_t cols, int64_t nbytes,
                                    const int32_t* vocab_map) {
#ifdef STRATA_GPU
  if (!handle || !host_ptr || rows <= 0 || cols <= 0 || nbytes <= 0 || (rows & 31) != 0 || (cols & 127) != 0) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  if (!eng->cfg.use_cuda) return -1;
  const int32_t rb = strata::w3_row_bytes(cols, 2);
  if (static_cast<int64_t>(rows) * static_cast<int64_t>(rb) != nbytes) return -2;
  invalidate_engine_graphs(eng);
  if (eng->d_lm_head_w2_draft) { cudaFree(eng->d_lm_head_w2_draft); eng->d_lm_head_w2_draft = nullptr; }
  if (eng->d_lm_head_w2_vmap)  { cudaFree(eng->d_lm_head_w2_vmap);  eng->d_lm_head_w2_vmap = nullptr; }
  if (cudaMalloc(&eng->d_lm_head_w2_draft, static_cast<size_t>(nbytes)) != cudaSuccess) return -3;
  if (cudaMemcpy(eng->d_lm_head_w2_draft, host_ptr, static_cast<size_t>(nbytes), cudaMemcpyHostToDevice) != cudaSuccess) {
    cudaFree(eng->d_lm_head_w2_draft); eng->d_lm_head_w2_draft = nullptr; return -4;
  }
  if (vocab_map != nullptr) {
    if (cudaMalloc(&eng->d_lm_head_w2_vmap, static_cast<size_t>(rows) * sizeof(int32_t)) != cudaSuccess) return -5;
    if (cudaMemcpy(eng->d_lm_head_w2_vmap, vocab_map, static_cast<size_t>(rows) * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) return -6;
  }
  eng->lm_head_w2_draft = strata::RawMatrixDesc{strata::GGML_W2, rows, cols, rb, eng->d_lm_head_w2_draft, 0.0f};
  eng->rebuild_w2_shortlist_bitmap(vocab_map, rows);  // [W6-A]
  eng->d_mtp_bytes += static_cast<size_t>(nbytes);
  eng->stats.mtp_vram_bytes = static_cast<int64_t>(eng->d_mtp_bytes);
  fprintf(stderr, "[STRATA-V14-W2] Loaded W2 %dK draft shortlist (%.2f MiB, rows=%d, cols=%d, vmap=%s)\n",
          rows / 1024, static_cast<double>(nbytes) / (1024.0 * 1024.0), rows, cols, vocab_map ? "custom" : "identity+special4");
  return 0;
#else
  (void)handle; (void)host_ptr; (void)rows; (void)cols; (void)nbytes; (void)vocab_map;
  return -1;
#endif
}

// [LANE-C] 2C: Frequency-sorted W2 shortlist + vmap loader (supports single-file SW2V header OR dual bin + vmap!)
int32_t strata_load_w2_draft_lm_head_vmap_file(void* handle, const char* file_path,
                                               const char* vmap_path,
                                               int64_t file_offset, int32_t rows,
                                               int32_t cols, int64_t nbytes) {
#ifdef STRATA_GPU
  if (!handle || !file_path || !file_path[0] || file_offset < 0) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  int fd = open(file_path, O_RDONLY);
  if (fd < 0) return -2;
  struct stat st{};
  if (fstat(fd, &st) != 0) { close(fd); return -2; }
  const int64_t fsize = static_cast<int64_t>(st.st_size);

  auto pread_exact = [](int f, void* dst, size_t len, int64_t off) -> bool {
    size_t done = 0;
    uint8_t* p = static_cast<uint8_t*>(dst);
    while (done < len) {
      ssize_t r = pread(f, p + done, len - done, static_cast<off_t>(off + static_cast<int64_t>(done)));
      if (r < 0) { if (errno == EINTR) continue; return false; }
      if (r == 0) return false;
      done += static_cast<size_t>(r);
    }
    return true;
  };

  // Auto-detect single-file SW2V container ("SW2V", v1, 32-byte header + int32[rows] vmap + 256B-aligned W2 payload)
  struct Sw2vHeader {
    uint32_t magic, version, rows, cols, row_bytes, vmap_off, data_off, flags;
  } hdr{};
  if (file_offset + 32 <= fsize && pread_exact(fd, &hdr, sizeof(hdr), file_offset) &&
      hdr.magic == 0x56325753u && hdr.version == 1u &&
      hdr.rows > 0 && hdr.cols > 0 && (hdr.rows & 31u) == 0u && (hdr.cols & 127u) == 0u) {
    const int32_t h_rows = static_cast<int32_t>(hdr.rows);
    const int32_t h_cols = static_cast<int32_t>(hdr.cols);
    if (cols > 0 && h_cols != cols) {
      close(fd);
      return -5;
    }
    const int64_t w_bytes = static_cast<int64_t>(h_rows) * static_cast<int64_t>(hdr.row_bytes);
    const size_t vm_bytes = static_cast<size_t>(h_rows) * sizeof(int32_t);
    if (file_offset + static_cast<int64_t>(hdr.vmap_off) + static_cast<int64_t>(vm_bytes) > fsize ||
        file_offset + static_cast<int64_t>(hdr.data_off) + w_bytes > fsize) {
      close(fd);
      return -4;
    }
    std::vector<int32_t> vmap(static_cast<size_t>(h_rows));
    std::vector<uint8_t> buf(static_cast<size_t>(w_bytes));
    if (!pread_exact(fd, vmap.data(), vm_bytes, file_offset + static_cast<int64_t>(hdr.vmap_off)) ||
        !pread_exact(fd, buf.data(), static_cast<size_t>(w_bytes), file_offset + static_cast<int64_t>(hdr.data_off))) {
      close(fd);
      return -3;
    }
#ifdef __linux__
    (void)posix_fadvise(fd, static_cast<off_t>(file_offset), static_cast<off_t>(fsize - file_offset), POSIX_FADV_DONTNEED);
#endif
    close(fd);
    return strata_set_w2_draft_lm_head(handle, buf.data(), h_rows, h_cols, w_bytes, vmap.data());
  }

  // Raw W2 payload (with optional explicit, env, or sidecar vmap!)
  if (cols <= 0) cols = eng->cfg.hidden;
  const int32_t rb = strata::w3_row_bytes(cols, 2);
  if (nbytes <= 0) nbytes = fsize - file_offset;
  if (rows <= 0 && rb > 0) rows = static_cast<int32_t>(nbytes / rb);
  if (rows <= 0 || cols <= 0 || nbytes <= 0 || file_offset + nbytes > fsize) { close(fd); return -1; }

  std::vector<uint8_t> buf(static_cast<size_t>(nbytes));
  if (!pread_exact(fd, buf.data(), static_cast<size_t>(nbytes), file_offset)) { close(fd); return -3; }
#ifdef __linux__
  (void)posix_fadvise(fd, static_cast<off_t>(file_offset), static_cast<off_t>(nbytes), POSIX_FADV_DONTNEED);
#endif
  close(fd);

  // Locate optional int32[rows] vmap: explicit arg -> STRATA_W2_VMAP_PATH -> sidecar .vmap / lm_head_w2_96k_vmap.bin
  std::vector<std::string> vmap_cands;
  if (vmap_path && vmap_path[0]) vmap_cands.emplace_back(vmap_path);
  if (const char* ev = getenv("STRATA_W2_VMAP_PATH"); ev && ev[0]) vmap_cands.emplace_back(ev);
  {
    const std::string fp_s(file_path);
    vmap_cands.push_back(fp_s + ".vmap");
    const size_t dot = fp_s.rfind('.');
    if (dot != std::string::npos) vmap_cands.push_back(fp_s.substr(0, dot) + "_vmap.bin");
    const size_t sl = fp_s.rfind('/');
    const std::string dir = (sl != std::string::npos) ? fp_s.substr(0, sl + 1) : std::string();
    if (rows > 0 && (rows % 1024) == 0) {
      const std::string dyn_tag = std::to_string(rows / 1024) + "k";
      vmap_cands.push_back(dir + "lm_head_w2_" + dyn_tag + "_freq_vmap.bin");  // [W8-B]
      vmap_cands.push_back(dir + "lm_head_w2_" + dyn_tag + "_vmap.bin");
    }
    vmap_cands.push_back(dir + "lm_head_w2_96k_vmap.bin");
  }
  std::vector<int32_t> vmap;
  const size_t want_vm_bytes = static_cast<size_t>(rows) * sizeof(int32_t);
  for (const auto& vp : vmap_cands) {
    int vfd = open(vp.c_str(), O_RDONLY);
    if (vfd < 0) continue;
    struct stat vst{};
    if (fstat(vfd, &vst) == 0 && static_cast<size_t>(vst.st_size) == want_vm_bytes) {
      vmap.resize(static_cast<size_t>(rows));
      if (pread_exact(vfd, vmap.data(), want_vm_bytes, 0)) {
        fprintf(stderr, "[qwen:shortlist] Loaded frequency-sorted vmap sidecar %s (%d rows)\n", vp.c_str(), rows);
        close(vfd);
        break;
      }
      vmap.clear();
    }
    close(vfd);
  }
  return strata_set_w2_draft_lm_head(handle, buf.data(), rows, cols, nbytes, vmap.empty() ? nullptr : vmap.data());
#else
  (void)handle; (void)file_path; (void)vmap_path; (void)file_offset; (void)rows; (void)cols; (void)nbytes;
  return -1;
#endif
}

int32_t strata_load_w2_draft_lm_head_file(void* handle, const char* file_path,
                                          int64_t file_offset, int32_t rows,
                                          int32_t cols, int64_t nbytes) {
#ifdef STRATA_GPU
  if (!handle || !file_path || !file_path[0] || file_offset < 0 || nbytes <= 0) return -1;
  // [LANE-C] 2C: Preserve env-overridden STRATA_W2_DRAFT_PATH instead of letting cache loader clobber it!
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  if (eng->w2_draft_env_override && eng->lm_head_w2_draft.ptr != nullptr) {
    const char* w2_ev = getenv("STRATA_W2_DRAFT_PATH");
    if (w2_ev && w2_ev[0] && strcmp(w2_ev, file_path) != 0) return 0;
  }
  // [W6-A] + [W8-B] Auto-prefer <cache_dir>/lm_head_w2_<tag>_freq.sw2v (STRATA_W2_SHORTLIST or 96k) unless STRATA_NO_SW2V=1
  const bool no_sw2v = (getenv("STRATA_NO_SW2V") && atoi(getenv("STRATA_NO_SW2V")) != 0);
  const size_t fp_len = strlen(file_path);
  const bool req_is_sw2v = (fp_len >= 5 && strcmp(file_path + fp_len - 5, ".sw2v") == 0);
  if (!no_sw2v && !req_is_sw2v) {
    if (eng->w2_draft_sw2v_autoloaded && eng->lm_head_w2_draft.ptr != nullptr) return 0;
    const std::string fp_s(file_path);
    const size_t sl = fp_s.rfind('/');
    const std::string dir = (sl != std::string::npos) ? fp_s.substr(0, sl + 1) : std::string();
    const std::string req_tag = w8b_parse_w2_shortlist_tag();
    std::vector<std::string> sw2v_tags;
    if (!req_tag.empty() && req_tag != "96k") sw2v_tags.push_back(req_tag);
    sw2v_tags.push_back("96k");
    for (const std::string& tag : sw2v_tags) {
      const std::string sw2v_p = dir + "lm_head_w2_" + tag + "_freq.sw2v";
      if (access(sw2v_p.c_str(), R_OK) == 0 &&
          strata_load_w2_draft_lm_head_vmap_file(handle, sw2v_p.c_str(), nullptr, 0, 0, eng->cfg.hidden, 0) == 0) {
        eng->w2_draft_sw2v_autoloaded = true;
        fprintf(stderr, "[qwen:shortlist] Auto-preferred frequency-sorted %s SW2V shortlist %s\n", tag.c_str(), sw2v_p.c_str());
        return 0;
      }
    }
  }
  return strata_load_w2_draft_lm_head_vmap_file(handle, file_path, nullptr, file_offset, rows, cols, nbytes);
#else
  (void)handle; (void)file_path; (void)file_offset; (void)rows; (void)cols; (void)nbytes;
  return -1;
#endif
}

void strata_set_moe_union_budget(void* handle, int32_t cap_per_req, int32_t cap_max,
                                 int32_t keep_min, float beta) {
  if (!handle) return;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  invalidate_engine_graphs(eng);
  eng->moe_union_cap_per_req = std::max<int32_t>(0, cap_per_req);
  if (cap_max > 0) eng->moe_union_cap_max = cap_max;
  if (keep_min >= 0 && keep_min <= 16) eng->moe_union_keep = keep_min;
  eng->moe_union_beta = beta;
#ifdef STRATA_GPU
  eng->hd_sparsity.union_cap_per_req = std::max<int32_t>(0, cap_per_req);
  if (cap_max > 0) eng->hd_sparsity.union_cap_max = cap_max;
  if (keep_min >= 0 && keep_min <= 16) eng->hd_sparsity.union_keep_core = keep_min;
  if (beta >= 0.0f && beta <= 1.0f) eng->hd_sparsity.union_beta = beta;
#endif
}

// [Wave 11 / H2+H4] Fast KL-audit C-ABI setters (zero model reload, auto-invalidates captured CUDA graphs!)
void strata_set_moe_union_cap(void* handle, int32_t cap_per_req, int32_t cap_max,
                              int32_t keep_core, float beta) {
  strata_set_moe_union_budget(handle, cap_per_req, cap_max, keep_core, beta);
}

void strata_set_moe_skip_mask(void* handle, uint64_t skip_mask) {
  if (!handle) return;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  invalidate_engine_graphs(eng);
#ifdef STRATA_GPU
  eng->hd_sparsity.moe_skip_mask  = strata::hyperdrive::sanitize_skip_mask(skip_mask, eng->cfg.n_layers);
  eng->hd_sparsity.moe_skip_count = strata::hyperdrive::popcount_u64(eng->hd_sparsity.moe_skip_mask);
#else
  (void)skip_mask;
#endif
}

void strata_set_moe_mass_prune(void* handle, float mass_thresh, int32_t min_k,
                               int32_t max_k, int32_t prune_all) {
  if (!handle) return;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  invalidate_engine_graphs(eng);
  const int32_t model_k = std::max<int32_t>(1, eng->cfg.n_experts_used);
  const float clean_tau = (mass_thresh > 0.0f && mass_thresh < 1.0f) ? mass_thresh : 0.0f;
  const int32_t clean_min_k = std::max<int32_t>(1, std::min<int32_t>(model_k, min_k));
  const int32_t clean_max_k = (max_k > 0 && max_k < model_k) ? max_k : 0;
  eng->moe_prune_mass_thresh = clean_tau;
  eng->moe_prune_min_k = clean_min_k;
  eng->moe_prune_max_k = clean_max_k;
  eng->moe_prune_all_m = (prune_all != 0);
#ifdef STRATA_GPU
  eng->hd_sparsity.moe_mass_tau  = clean_tau;
  eng->hd_sparsity.moe_min_k     = clean_min_k;
  eng->hd_sparsity.moe_prefill_k = (prune_all != 0 && clean_max_k > 0) ? clean_max_k : 0;
#endif
}

void strata_set_spec_verify_params(void* handle, int32_t accept_top_k, float accept_margin,
                                   float accept_soft, int32_t mtp_sample) {
  if (!handle) return;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  eng->v14_default_accept_top_k = std::max<int32_t>(1, accept_top_k);
  eng->v14_default_accept_margin = std::max<float>(0.0f, accept_margin);
  eng->v14_default_accept_soft = std::min<float>(0.45f, std::max<float>(0.0f, accept_soft));
  eng->v14_mtp_sample_enabled = (mtp_sample != 0);
}

int32_t strata_slot_spec_step_batch_ex(void* handle, int32_t B,
                                       const int32_t* slot_ids, const int32_t* cur_toks,
                                       const int32_t* positions, int32_t draft_k,
                                       const strata::SlotSpecParams* slot_params,
                                       int32_t* out_emitted, int32_t* out_counts) {
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  return eng->slot_spec_step_batch(
      B, slot_ids, cur_toks, positions, draft_k, out_emitted, out_counts, slot_params);
}

int32_t strata_slot_spec_last_noeos(void* handle, int32_t B, int32_t* out_noeos) {
  if (!handle || !out_noeos || B <= 0) return 0;
#ifdef STRATA_GPU
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  const int32_t n = std::min<int32_t>(B, strata::kMaxBatchSlots);
  for (int32_t b = 0; b < n; ++b) {
    out_noeos[b] = eng->h_last_spec_noeos[b];
  }
  return n;
#else
  const int32_t n = std::min<int32_t>(B, strata::kMaxBatchSlots);
  for (int32_t b = 0; b < n; ++b) out_noeos[b] = -1;
  return n;
#endif
}

int32_t strata_slot_set_grammar_bitmaps(void* handle, const uint32_t* host_bitmaps,
                                        int32_t n_rows, int32_t words_per_row) {
  if (!handle) return -1;
#ifdef STRATA_GPU
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  return eng->set_grammar_bitmaps(host_bitmaps, n_rows, words_per_row);
#else
  (void)host_bitmaps; (void)n_rows; (void)words_per_row;
  return -1;
#endif
}

int32_t strata_slot_set_grammar_draft_cb(void* handle, ::StrataGrammarDraftCb cb, void* ctx) {
  if (!handle) return -1;
#ifdef STRATA_GPU
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  std::lock_guard<std::mutex> lk(eng->grammar_draft_cb_mu);
  eng->grammar_draft_cb = cb;
  eng->grammar_draft_cb_ctx = ctx;
  return 0;
#else
  (void)cb; (void)ctx;
  return -1;
#endif
}

int32_t strata_cuda_device_name(char* buf, int32_t max_len) {
  if (!buf || max_len <= 0) return -1;
#ifdef STRATA_GPU
  int dev = 0;
  cudaDeviceProp prop{};
  if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
    return static_cast<int32_t>(snprintf(buf, static_cast<size_t>(max_len), "%s", prop.name));
  }
  return static_cast<int32_t>(snprintf(buf, static_cast<size_t>(max_len), "%s", "cuda-unknown"));
#else
  return static_cast<int32_t>(snprintf(buf, static_cast<size_t>(max_len), "%s", "cpu"));
#endif
}

// [W6-B] Extended vision loader supporting dynamic on-demand VRAM staging (dynamic_mode != 0)
int32_t strata_load_vision_ex(void* handle, const char* model_dir, int32_t dynamic_mode) {
  if (!handle || !model_dir || !model_dir[0]) return -1;
#ifdef STRATA_GPU
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  if (!eng->vision_vit.load_from_model_dir(model_dir, dynamic_mode != 0)) return -1;
  if (eng->vision_vit.cfg.out_hidden_size != eng->cfg.hidden) {
    fprintf(stderr, "[STRATA-VIT] out_hidden_size (%d) != LLM hidden (%d)\n",
            eng->vision_vit.cfg.out_hidden_size, eng->cfg.hidden);
    eng->vision_vit.cleanup();
    return -2;
  }
  return 0;
#else
  (void)dynamic_mode;
  return -1;
#endif
}

int32_t strata_load_vision(void* handle, const char* model_dir) {
  // [W6-B] Backward-compatible default: resident unless STRATA_VISION_DYNAMIC=1
  const char* dyn_env = getenv("STRATA_VISION_DYNAMIC");
  const int32_t dyn = (dyn_env && strcmp(dyn_env, "1") == 0) ? 1 : 0;
  return strata_load_vision_ex(handle, model_dir, dyn);
}

// [W6-B] Query current vision runtime mode: 0=off, 1=resident, 2=dynamic
int32_t strata_get_vision_mode(void* handle) {
  if (!handle) return 0;
#ifdef STRATA_GPU
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  return eng->vision_vit.get_vision_mode();
#else
  return 0;
#endif
}

int32_t strata_get_vision_info(void* handle, int32_t* out_loaded, int32_t* out_hidden,
                               int32_t* out_patch_size, int32_t* out_merge_size,
                               int64_t* out_vram_bytes) {
  if (out_loaded) *out_loaded = 0;
  if (out_hidden) *out_hidden = 0;
  if (out_patch_size) *out_patch_size = 16;
  if (out_merge_size) *out_merge_size = 2;
  if (out_vram_bytes) *out_vram_bytes = 0;
  if (!handle) return 0;
#ifdef STRATA_GPU
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  // [W6-B] Atomic reads so /health safely observes live dynamic VRAM (0 when idle)
  const bool is_loaded = eng->vision_vit.is_loaded();
  if (out_loaded) *out_loaded = is_loaded ? 1 : 0;
  if (out_hidden) *out_hidden = eng->vision_vit.cfg.out_hidden_size;
  if (out_patch_size) *out_patch_size = eng->vision_vit.cfg.patch_size;
  if (out_merge_size) *out_merge_size = eng->vision_vit.cfg.spatial_merge_size;
  if (out_vram_bytes) *out_vram_bytes = eng->vision_vit.get_vram_weight_bytes();
  return is_loaded ? 1 : 0;
#else
  return 0;
#endif
}

int32_t strata_vision_encode_image(void* handle, const float* patches_f32,
                                   int32_t grid_t, int32_t grid_h, int32_t grid_w,
                                   float* out_embeds_host) {
  if (!handle || !patches_f32 || !out_embeds_host) return -1;
#ifdef STRATA_GPU
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  return eng->vision_vit.encode_image_to_host(patches_f32, grid_t, grid_h, grid_w, out_embeds_host);
#else
  (void)grid_t; (void)grid_h; (void)grid_w;
  return -1;
#endif
}

int32_t strata_prefill_vision(void* handle, const int32_t* toks, int32_t n_tok,
                              int32_t start_pos, const int32_t* mrope_pos3, int32_t rope_delta,
                              const float* vis_embeds, const int32_t* vis_tok_idx, int32_t n_vis,
                              int32_t want_logits, float* out_logits) {
  if (!handle) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
#ifdef STRATA_GPU
  if (eng->cfg.use_cuda) {
    return eng->cuda_prefill_vision(
        toks, n_tok, start_pos, mrope_pos3, rope_delta,
        vis_embeds, vis_tok_idx, n_vis, want_logits, out_logits);
  }
#endif
  (void)toks; (void)n_tok; (void)start_pos; (void)mrope_pos3; (void)rope_delta;
  (void)vis_embeds; (void)vis_tok_idx; (void)n_vis; (void)want_logits; (void)out_logits;
  return -1;
}

int32_t strata_slot_prefill_vision(void* handle, int32_t slot_id,
                                   const int32_t* toks, int32_t n_tok, int32_t start_pos,
                                   const int32_t* mrope_pos3, int32_t rope_delta,
                                   const float* vis_embeds, const int32_t* vis_tok_idx, int32_t n_vis,
                                   int32_t want_logits, float* out_logits) {
  if (!handle) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
#ifdef STRATA_GPU
  if (eng->cfg.use_cuda) {
    return eng->cuda_slot_prefill_vision(
        slot_id, toks, n_tok, start_pos, mrope_pos3, rope_delta,
        vis_embeds, vis_tok_idx, n_vis, want_logits, out_logits);
  }
#endif
  (void)slot_id; (void)toks; (void)n_tok; (void)start_pos; (void)mrope_pos3; (void)rope_delta;
  (void)vis_embeds; (void)vis_tok_idx; (void)n_vis; (void)want_logits; (void)out_logits;
  return -1;
}

int32_t strata_seed_shared_sam(void* handle, const int32_t* toks, int32_t n_toks) {
  if (!handle || !toks || n_toks <= 0) return 0;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  if (!eng->shared_sam_enabled()) return 0;
  eng->shared_suffix_cache.ingest_span(toks, n_toks);
  return n_toks;
}

int32_t strata_set_rope_delta(void* handle, int32_t slot_id, int32_t delta) {
  if (!handle) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  if (slot_id < 0) {
    eng->set_single_rope_delta(delta);
  } else {
    eng->set_slot_rope_delta(slot_id, delta);
  }
  return 0;
}

// [end namespace strata::cabi_impl] }  // extern "C"
}  // namespace cabi_impl
}  // namespace strata
#endif  // QWEN_FLASH_SEC_RUNTIME_CABI_BLOCK1

#ifdef QWEN_FLASH_SEC_RUNTIME_CABI_BLOCK2
namespace strata {
namespace cabi_impl {
// [moved to namespace strata::cabi_impl] extern "C" {
int64_t strata_slot_prefix_state_bytes(void* h, int32_t sid, int32_t kv_len) {
  if (!h) return -1;
  auto* e = static_cast<strata::Qwen38Engine*>(h); STRATA_SET_DEV(e);
  return strata::strata_slot_prefix_state_bytes_impl(e, sid, kv_len);
}
int64_t strata_slot_export_prefix_state(void* h, int32_t sid, int32_t kv_len, uint8_t* out, int64_t cap) {
  if (!h) return -1;
  auto* e = static_cast<strata::Qwen38Engine*>(h); STRATA_SET_DEV(e);
  return strata::strata_slot_export_prefix_state_impl(e, sid, kv_len, out, cap);
}
int32_t strata_slot_import_prefix_state(void* h, int32_t sid, const uint8_t* in, int64_t nbytes) {
  if (!h) return -1;
  auto* e = static_cast<strata::Qwen38Engine*>(h); STRATA_SET_DEV(e);
  return strata::strata_slot_import_prefix_state_impl(e, sid, in, nbytes);
}
int32_t strata_slot_set_cpu_suffix_hints(void* h, int32_t sid, const int32_t* ids, int32_t len) {
  if (!h) return -1;
  auto* e = static_cast<strata::Qwen38Engine*>(h);
  return strata::strata_slot_set_cpu_suffix_hints_impl(e, sid, ids, len);
}
int32_t strata_slot_set_cpu_suffix_hints_ex(
    void* h, int32_t sid, const int32_t* ids, int32_t len,
    int32_t matched_len, int32_t from_cursor, int32_t source_kind, int32_t recommended_tier) {
  if (!h) return -1;
  auto* e = static_cast<strata::Qwen38Engine*>(h);
  return strata::strata_slot_set_cpu_suffix_hints_ex_impl(
      e, sid, ids, len, matched_len, from_cursor, source_kind, recommended_tier);
}
const uint8_t* strata_get_ple_host_ptr(void* h, int64_t* out_nbytes, int32_t* out_row_bytes) {
  if (!h) return nullptr;
  auto* e = static_cast<strata::Qwen38Engine*>(h);
  return strata::strata_get_ple_host_ptr_impl(e, out_nbytes, out_row_bytes);
}
// [end namespace strata::cabi_impl] }  // extern "C"
}  // namespace cabi_impl
}  // namespace strata
#endif  // QWEN_FLASH_SEC_RUNTIME_CABI_BLOCK2

#ifdef QWEN_FLASH_SEC_RUNTIME_CABI_BLOCK3
namespace strata {
namespace cabi_impl {
// [moved to namespace strata::cabi_impl] extern "C" {

// [LANE-F] LoopD Cross-Depth Pipeline + Track-2 LDRA C-ABI exports
int32_t strata_slot_loopd_pipeline(
    void* handle, int32_t slot_id, int32_t cur_tok, int32_t pos0,
    int32_t max_rounds, int32_t token_budget,
    const strata::SlotSpecParams* sp, const int32_t* eos_ids, int32_t n_eos,
    int32_t ignore_eos, int32_t block_premature_eos,
    int32_t* out_toks, int32_t* out_eos_guard_saves) {
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD) && STRATA_ENABLE_LOOPD_ENABLED
  if (!handle || !sp || !out_toks) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  // [P1-2] Keep Hyper-Loop slots on unified {1, base_T} routing with hole-free bank propagation.
  if (eng->hyperloop_cfg.enabled && eng->loop_pack.loaded && eng->get_slot_loop_passes(slot_id) >= 2) return -1;
  STRATA_SET_DEV(eng);
  strata::StrataLoopDPipeline* pipe = nullptr;
  {
    std::lock_guard<std::mutex> lk(g_loopd_mu);
    auto it = g_loopd_map.find(handle);
    if (it == g_loopd_map.end()) {
      auto* created = new strata::StrataLoopDPipeline();
      g_loopd_map.emplace(handle, created);
      pipe = created;
    } else {
      pipe = it->second;
    }
  }
  if (!pipe) return -1;
  return pipe->run_burst(eng, slot_id, cur_tok, pos0, max_rounds, token_budget,
                         sp, eos_ids, n_eos, ignore_eos, block_premature_eos,
                         out_toks, out_eos_guard_saves);
#else
  (void)handle; (void)slot_id; (void)cur_tok; (void)pos0; (void)max_rounds; (void)token_budget;
  (void)sp; (void)eos_ids; (void)n_eos; (void)ignore_eos; (void)block_premature_eos;
  (void)out_toks; (void)out_eos_guard_saves;
  return -1;
#endif
}

int32_t strata_load_loopd_lora(void* handle, const char* ldra_path) {
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD) && STRATA_ENABLE_LOOPD_ENABLED
  if (!handle) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  if (!ldra_path || !ldra_path[0]) {
    eng->loopd_lora.destroy();
    return 0;
  }
  if (!eng->loop_pack.loaded) {
    fprintf(stderr, "[STRATA-LOOPD] ERROR: cannot load LDRA before NTLP loop pack is loaded\n");
    return -2;
  }
  return eng->loopd_lora.load(
      ldra_path, eng->cfg.n_layers, eng->loop_pack.core_start, eng->loop_pack.core_end,
      eng->cfg.hidden, eng->cfg.hc_count, eng->cfg.n_kv_heads, eng->cfg.head_dim, eng->stream) ? 0 : -3;
#else
  (void)handle; (void)ldra_path;
  return -1;
#endif
}

int32_t strata_get_loopd_info(
    void* handle, int32_t* out_lora_loaded, int32_t* out_rank,
    int32_t* out_has_bridge, int64_t* out_vram_bytes) {
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD) && STRATA_ENABLE_LOOPD_ENABLED
  if (!handle) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  if (out_lora_loaded) *out_lora_loaded = eng->loopd_lora.loaded ? 1 : 0;
  if (out_rank)        *out_rank        = eng->loopd_lora.loaded ? static_cast<int32_t>(eng->loopd_lora.hdr.rank) : 0;
  if (out_has_bridge)  *out_has_bridge  = eng->loopd_lora.has_coda_bridge() ? 1 : 0;
  int64_t vram = static_cast<int64_t>(eng->loopd_lora.total_vram_bytes());
  {
    std::lock_guard<std::mutex> lk(g_loopd_mu);
    auto it = g_loopd_map.find(handle);
    if (it != g_loopd_map.end() && it->second) vram += static_cast<int64_t>(it->second->total_vram_bytes);
  }
  if (out_vram_bytes) *out_vram_bytes = vram;
  return 0;
#else
  if (out_lora_loaded) *out_lora_loaded = 0;
  if (out_rank)        *out_rank        = 0;
  if (out_has_bridge)  *out_has_bridge  = 0;
  if (out_vram_bytes)  *out_vram_bytes  = 0;
  (void)handle;
  return 0;
#endif
}

int32_t strata_test_loopd_parity(
    void* handle, int32_t slot_id, const int32_t* prompt_toks, int32_t n_prompt,
    int32_t n_steps, int32_t target_T,
    int32_t* out_ref_toks, int32_t* out_pipe_toks, float* out_unsafe_excess) {
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD) && STRATA_ENABLE_LOOPD_ENABLED
  if (!handle || !prompt_toks) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  strata::StrataLoopDPipeline* pipe = nullptr;
  {
    std::lock_guard<std::mutex> lk(g_loopd_mu);
    auto it = g_loopd_map.find(handle);
    if (it == g_loopd_map.end()) {
      auto* created = new strata::StrataLoopDPipeline();
      g_loopd_map.emplace(handle, created);
      pipe = created;
    } else {
      pipe = it->second;
    }
  }
  if (!pipe) return -1;
  return pipe->eval_parity(eng, slot_id, prompt_toks, n_prompt, n_steps, target_T,
                           out_ref_toks, out_pipe_toks, out_unsafe_excess);
#else
  (void)handle; (void)slot_id; (void)prompt_toks; (void)n_prompt; (void)n_steps;
  (void)target_T; (void)out_ref_toks; (void)out_pipe_toks; (void)out_unsafe_excess;
  return -1;
#endif
}

int32_t strata_extract_loopd_teacher(
    void* handle, const int32_t* prompt_toks, int32_t n_prompt,
    int32_t n_gen, int32_t target_T, int32_t top_k,
    int32_t* out_rollout_toks, int32_t* out_topk_ids, float* out_topk_probs,
    uint16_t* out_p1_anchor_f16, uint16_t* out_p1_s0_f16, uint16_t* out_pT_hfinal_f16) {
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD) && STRATA_ENABLE_LOOPD_ENABLED
  if (!handle) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  return strata::loopd_extract_teacher(
      eng, prompt_toks, n_prompt, n_gen, target_T, top_k,
      out_rollout_toks, out_topk_ids, out_topk_probs,
      out_p1_anchor_f16, out_p1_s0_f16, out_pT_hfinal_f16);
#else
  (void)handle; (void)prompt_toks; (void)n_prompt; (void)n_gen; (void)target_T; (void)top_k;
  (void)out_rollout_toks; (void)out_topk_ids; (void)out_topk_probs;
  (void)out_p1_anchor_f16; (void)out_p1_s0_f16; (void)out_pT_hfinal_f16;
  return -1;
#endif
}

int32_t strata_slot_loop_self_spec(
    void* handle, int32_t slot_id, int32_t cur_tok, int32_t pos0, int32_t draft_k_df2,
    int32_t max_rounds, int32_t token_budget,
    const strata::SlotSpecParams* sp, const int32_t* eos_ids, int32_t n_eos,
    int32_t ignore_eos, int32_t block_premature_eos, int32_t self_spec_mode,
    int32_t* out_toks, int32_t* out_eos_guard_saves) {
#if defined(STRATA_GPU) && STRATA_ENABLE_LOOP_SELF_SPEC_ENABLED
  if (!handle || !sp || !out_toks) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  // [P1-2] Keep Hyper-Loop slots on unified {1, base_T} routing with hole-free bank propagation.
  if (eng->hyperloop_cfg.enabled && eng->loop_pack.loaded && eng->get_slot_loop_passes(slot_id) >= 2) return -1;
  STRATA_SET_DEV(eng);
  strata::LoopSelfSpecState* hv = nullptr;
  {
    std::lock_guard<std::mutex> lk(g_sdl_mu);
    auto it = g_hv_map.find(handle);
    if (it == g_hv_map.end()) {
      auto* created = new strata::LoopSelfSpecState();
      g_hv_map.emplace(handle, created);
      hv = created;
    } else {
      hv = it->second;
    }
  }
  if (!hv) return -1;
  return hv->run_burst(eng, slot_id, cur_tok, pos0, draft_k_df2, max_rounds, token_budget,
                       sp, eos_ids, n_eos, ignore_eos, block_premature_eos, self_spec_mode,
                       out_toks, out_eos_guard_saves);
#else
  (void)handle; (void)slot_id; (void)cur_tok; (void)pos0; (void)draft_k_df2;
  (void)max_rounds; (void)token_budget; (void)sp; (void)eos_ids; (void)n_eos;
  (void)ignore_eos; (void)block_premature_eos; (void)self_spec_mode;
  (void)out_toks; (void)out_eos_guard_saves;
  return -1;
#endif
}

int32_t strata_slot_ponder_on_fork(
    void* handle, int32_t slot_id, int32_t cur_tok, int32_t pos0, int32_t draft_k_df2,
    int32_t max_rounds, int32_t token_budget,
    const strata::SlotSpecParams* sp, const int32_t* eos_ids, int32_t n_eos,
    int32_t ignore_eos, int32_t block_premature_eos,
    float tau_ponder, float fork_omega,
    int32_t* out_toks, int32_t* out_eos_guard_saves) {
#if defined(STRATA_GPU) && STRATA_ENABLE_LOOP_SELF_SPEC_ENABLED
  if (!handle || !sp || !out_toks) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  // [P1-2] Keep Hyper-Loop slots on unified {1, base_T} routing with hole-free bank propagation.
  if (eng->hyperloop_cfg.enabled && eng->loop_pack.loaded && eng->get_slot_loop_passes(slot_id) >= 2) return -1;
  STRATA_SET_DEV(eng);
  strata::LoopSelfSpecState* hv = nullptr;
  {
    std::lock_guard<std::mutex> lk(g_sdl_mu);
    auto it = g_hv_map.find(handle);
    if (it == g_hv_map.end()) {
      auto* created = new strata::LoopSelfSpecState();
      g_hv_map.emplace(handle, created);
      hv = created;
    } else {
      hv = it->second;
    }
  }
  if (!hv) return -1;
  return hv->run_ponder_on_fork(
      eng, slot_id, cur_tok, pos0, draft_k_df2, max_rounds, token_budget,
      sp, eos_ids, n_eos, ignore_eos, block_premature_eos,
      tau_ponder, fork_omega, out_toks, out_eos_guard_saves);
#else
  (void)handle; (void)slot_id; (void)cur_tok; (void)pos0; (void)draft_k_df2;
  (void)max_rounds; (void)token_budget; (void)sp; (void)eos_ids; (void)n_eos;
  (void)ignore_eos; (void)block_premature_eos; (void)tau_ponder; (void)fork_omega;
  (void)out_toks; (void)out_eos_guard_saves;
  return -1;
#endif
}

int32_t strata_test_half_verify_logits(
    void* handle, int32_t slot_id, const int32_t* toks, int32_t N,
    int32_t pos0, int32_t target_T, int32_t run_half, float* out_logits_f32) {
#if defined(STRATA_GPU) && STRATA_ENABLE_LOOP_SELF_SPEC_ENABLED
  if (!handle || !toks || !out_logits_f32) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  strata::LoopSelfSpecState* hv = nullptr;
  {
    std::lock_guard<std::mutex> lk(g_sdl_mu);
    auto it = g_hv_map.find(handle);
    if (it == g_hv_map.end()) {
      auto* created = new strata::LoopSelfSpecState();
      g_hv_map.emplace(handle, created);
      hv = created;
    } else {
      hv = it->second;
    }
  }
  if (!hv) return -1;
  return hv->eval_logits_compare(eng, slot_id, toks, N, pos0, target_T, run_half, out_logits_f32);
#else
  (void)handle; (void)slot_id; (void)toks; (void)N; (void)pos0; (void)target_T;
  (void)run_half; (void)out_logits_f32;
  return -1;
#endif
}

int32_t strata_slot_spec_devloop(
    void* handle, int32_t slot_id, int32_t cur_tok, int32_t pos0, int32_t draft_k,
    int32_t max_rounds, int32_t token_budget,
    const strata::SlotSpecParams* sp, const int32_t* eos_ids, int32_t n_eos,
    int32_t ignore_eos, int32_t block_premature_eos,
    int32_t* out_toks, int32_t* out_eos_guard_saves) {
#ifdef STRATA_GPU
  static const bool disabled = []() {
    const char* ev = getenv("STRATA_NO_SPEC_DEVLOOP");
    return (ev && atoi(ev) != 0);
  }();
  if (disabled || !handle || !sp || !out_toks) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  // [M9-1A + v16.0] Pin active B=1 slot's contiguous GDN recurrent state S in persisting L2 BEFORE SpecDevLoop (cached per stream/slot/base/size)!
  if (eng->d_b_gdn_S != nullptr && slot_id >= 0 && slot_id < eng->batch_pool_cap) {
    const size_t gdn_s_seq = static_cast<size_t>(eng->cfg.n_linear) * eng->cfg.gdn_value_heads * eng->cfg.gdn_key_dim * eng->cfg.gdn_value_dim;
    eng->pin_gdn_state_cached(slot_id, eng->d_b_gdn_S + static_cast<size_t>(slot_id) * gdn_s_seq, gdn_s_seq * sizeof(__nv_bfloat16));
  }
  const bool async_gram_flag = ((sp->think_mask_flags & strata::kMaskBitAsyncGrammar) != 0);
  // Looped Self-Speculation with 28L/44L Half-Verify (strictly lossless):
  //   STRATA_LOOP_SELF_SPEC=0 -> disabled (direct SpecDevLoop / host loop for all T)
  //   STRATA_LOOP_SELF_SPEC=1 -> Cascaded (DFlash2 -> T=1 -> Half-Verify) for T >= 2
  //   STRATA_LOOP_SELF_SPEC=2 -> Pure AR (T=1 -> Half-Verify, zero DFlash2) for T >= 2
  //   STRATA_LOOP_SELF_SPEC=3 -> (Default) Cascaded for T >= 3 (T=2 stays on direct path
  //                              when DFlash2 is loaded; auto Pure AR for T >= 2 if !df2.loaded)
  // Hyper-Loop unified-routing guard: when STRATA_HYPERLOOP=1 on a looped slot (sl_T >= 2), bypass
  // LoopD / Ponder-on-Fork / LoopSelfSpec / StrataSpecDevLoop so ALL decode routes through
  // cuda_slot_spec_step_batch / cuda_slot_step_batch with unified Bellman depth + exact bank cloning!
  if (eng->hyperloop_cfg.enabled && eng->loop_pack.loaded && eng->get_slot_loop_passes(slot_id) >= 2) {
    return -1;
  }
#if STRATA_ENABLE_LOOPD_ENABLED
  // [LANE-F] Opt-in Track-1/2 LoopD Cross-Depth L12..L27 Pipeline (default OFF: STRATA_LOOPD_PIPE=0)
  static const int32_t loopd_pipe_en = []() {
    const char* ev = getenv("STRATA_LOOPD_PIPE");
    return ev ? atoi(ev) : 0;
  }();
  if (!async_gram_flag && loopd_pipe_en > 0 && eng->loop_pack.loaded) {
    const int32_t sl_T = eng->get_slot_loop_passes(slot_id);
    if (sl_T >= 2 && sl_T <= eng->loop_pack.trained_max_passes && !eng->loop_pack.adaptive_halt_active(sl_T)) {
      const int32_t rc_ld = strata_slot_loopd_pipeline(
          handle, slot_id, cur_tok, pos0, max_rounds, token_budget,
          sp, eos_ids, n_eos, ignore_eos, block_premature_eos,
          out_toks, out_eos_guard_saves);
      if (rc_ld > 0) return rc_ld;
    }
  }
#endif
#if STRATA_ENABLE_LOOP_SELF_SPEC_ENABLED
  // Opt-in Wave-B Idea #1: Ponder-on-Fork (Batch-Amortized 16L/32L Core Catch-Up + Fork-Only T=2/3 & LoopCD)
  static const int32_t ponder_on_fork_en = []() {
    const char* ev = getenv("STRATA_PONDER_ON_FORK");
    return ev ? atoi(ev) : 0;
  }();
  static const float ponder_tau_env = []() {
    const char* ev = getenv("STRATA_PONDER_TAU");
    return (ev && ev[0]) ? static_cast<float>(atof(ev)) : 1.40f;
  }();
  static const float ponder_omega_env = []() {
    const char* ev = getenv("STRATA_PONDER_OMEGA");
    return (ev && ev[0]) ? static_cast<float>(atof(ev)) : 0.0f;
  }();
  if (!async_gram_flag && ponder_on_fork_en > 0 && eng->loop_pack.loaded) {
    const int32_t sl_T = eng->get_slot_loop_passes(slot_id);
    if (sl_T >= 2 && sl_T <= eng->loop_pack.trained_max_passes && !eng->loop_pack.adaptive_halt_active(sl_T)) {
      const int32_t rc_pf = strata_slot_ponder_on_fork(
          handle, slot_id, cur_tok, pos0, draft_k, max_rounds, token_budget,
          sp, eos_ids, n_eos, ignore_eos, block_premature_eos,
          ponder_tau_env, ponder_omega_env, out_toks, out_eos_guard_saves);
      if (rc_pf > 0) return rc_pf;
    }
  }
  static const int32_t loop_self_spec_mode = []() {
    const char* ev = getenv("STRATA_LOOP_SELF_SPEC");
    return ev ? atoi(ev) : 3;
  }();
  if (!async_gram_flag && loop_self_spec_mode > 0 && eng->loop_pack.loaded) {
    const int32_t sl_T = eng->get_slot_loop_passes(slot_id);
    const bool has_df2 = (eng->df2.loaded && eng->df2.enabled && eng->df2.batch_cap > 0);
    const bool match_T = (loop_self_spec_mode == 3)
        ? (sl_T >= 3 || (!has_df2 && sl_T >= 2))
        : (sl_T >= 2);
    if (match_T && sl_T <= eng->loop_pack.trained_max_passes && !eng->loop_pack.adaptive_halt_active(sl_T)) {
      const int32_t eff_mode = (loop_self_spec_mode == 2 || !has_df2) ? 2 : 1;
      const int32_t rc_hv = strata_slot_loop_self_spec(
          handle, slot_id, cur_tok, pos0, draft_k, max_rounds, token_budget,
          sp, eos_ids, n_eos, ignore_eos, block_premature_eos,
          eff_mode, out_toks, out_eos_guard_saves);
      if (rc_hv > 0) return rc_hv;
    }
  }
#endif
#if defined(STRATA_HIP_AMD) || (defined(__CUDACC__) && defined(CUDART_VERSION) && CUDART_VERSION >= 12040)
  // [LANE-C] 2D: Opt-in Lossless Two-Stage Sparse-Expert Self-Speculation (Top-3 Draft -> S<=16 Top-8 Verify, 0.0 KL)
  static const bool sparse_self_spec_en = []() {
    const char* ev = getenv("STRATA_SPARSE_SELF_SPEC");
    return (ev && atoi(ev) != 0);
  }();
  if (!async_gram_flag && sparse_self_spec_en && eng->get_slot_loop_passes(slot_id) == 1) {
    strata::SparseSelfSpecState* sp_st = nullptr;
    {
      std::lock_guard<std::mutex> slk(g_sparse_mu);
      auto sit = g_sparse_map.find(handle);
      if (sit == g_sparse_map.end()) {
        auto* created = new strata::SparseSelfSpecState();
        if (!created->ensure_init(eng)) {
          delete created;
          g_sparse_map.emplace(handle, nullptr);
        } else {
          g_sparse_map.emplace(handle, created);
          sp_st = created;
        }
      } else {
        sp_st = sit->second;
      }
    }
    if (sp_st != nullptr) {
      const int32_t rc_sp = sp_st->run_burst(
          slot_id, cur_tok, pos0, 0, max_rounds, token_budget,
          *sp, eos_ids, n_eos, ignore_eos, block_premature_eos,
          out_toks, out_eos_guard_saves);
      if (rc_sp > 0) return rc_sp;
    }
  }
  // [Wave 16-C] Weight-tied PLT unrolling (T > trained_max_passes) or adaptive velocity halting
  // cleanly falls back to host step loop (cuda_slot_step_batch) rather than shared-GDN spec devloop.
  if (eng->loop_pack.loaded) {
    const int32_t sl_T_sdl = eng->get_slot_loop_passes(slot_id);
    if (sl_T_sdl > eng->loop_pack.trained_max_passes || eng->loop_pack.adaptive_halt_active(sl_T_sdl)) {
      return -1;
    }
  }
  strata::StrataSpecDevLoop* sdl = nullptr;
  {
    std::lock_guard<std::mutex> lk(g_sdl_mu);
    auto it = g_sdl_map.find(handle);
    if (it == g_sdl_map.end()) {
      auto* created = new strata::StrataSpecDevLoop();
      if (!created->init(eng)) {
        delete created;
        g_sdl_map.emplace(handle, nullptr);
        return -1;
      }
      g_sdl_map.emplace(handle, created);
      sdl = created;
    } else {
      sdl = it->second;
    }
  }
  if (!sdl || eng->sleep_level != 0) return -1;
  {
    // Query both Zig's UTF-8 Shadow Suffix hints (JSON/diff/line-strip/numeric) and
    // engine-local ShadowSuffixDrafter (raw SAM + cursor + numeric progression).
    if (cur_tok >= 0) eng->shadow_observe_slot(slot_id, pos0, &cur_tok, 1);

    int32_t zig_ids[64]{};
    strata::CpuSuffixHintExMeta zig_meta{};
    const int32_t n_zig = strata::strata_slot_consume_cpu_suffix_hints_ex_impl(slot_id, 63, zig_ids, &zig_meta);

    int32_t eng_ids[64]{};
    neutr_spec::ShadowProposal eng_prop{};
    if (slot_id >= 0 && static_cast<size_t>(slot_id) < eng->slot_shadow_drafters.size()) {
      eng_prop = eng->slot_shadow_drafters[static_cast<size_t>(slot_id)].propose(eng_ids, 63);
    }

    int32_t best_ids[64]{};
    int32_t best_len = 0;
    int32_t best_ml = 0;
    bool best_cursor = false;
    int32_t best_tier = static_cast<int32_t>(neutr_spec::WIDE_VERIFY_16);
    const neutr_spec::WideVerifyPolicy wpol{};

    if (n_zig > 0) {
      best_len = std::min<int32_t>(n_zig, 63);
      std::memcpy(best_ids, zig_ids, static_cast<size_t>(best_len) * sizeof(int32_t));
      best_ml = zig_meta.matched_len;
      best_cursor = (zig_meta.from_cursor != 0);
      best_tier = std::max<int32_t>(
          zig_meta.recommended_tier,
          static_cast<int32_t>(wpol.select_tier(best_len, best_ml, best_cursor)));
    }
    if (eng_prop.draft_len > 0 &&
        (best_len == 0 || eng_prop.draft_len > best_len ||
         (eng_prop.draft_len == best_len && eng_prop.matched_len > best_ml))) {
      best_len = std::min<int32_t>(eng_prop.draft_len, 63);
      std::memcpy(best_ids, eng_ids, static_cast<size_t>(best_len) * sizeof(int32_t));
      best_ml = eng_prop.matched_len;
      best_cursor = eng_prop.from_cursor;
      best_tier = static_cast<int32_t>(eng_prop.recommended_tier);
    }

    auto is_stop_eos_tok = [&](int32_t tk) -> bool {
      if (tk == 248044 || tk == 248046) return true;
      for (int32_t e = 0; e < n_eos; ++e) {
        if (eos_ids && eos_ids[e] == tk) return true;
      }
      return false;
    };
    const bool stop_on_think_close = ((sp->think_mask_flags & (strata::kMaskBitBanInThink | 16)) != 0);
    const bool ban_tok_active = ((sp->think_mask_flags & 1) != 0);  // kMaskBitThinkClose
    const int32_t ban_tok_id = sp->ban_tok_id;
    int32_t valid_len = 0;
    for (int32_t i = 0; i < best_len; ++i) {
      const int32_t tk = best_ids[i];
      if (tk < 0 || tk >= eng->cfg.vocab) break;
      if (ban_tok_active && ban_tok_id >= 0 && tk == ban_tok_id) break;
      if (!ignore_eos && is_stop_eos_tok(tk)) break;
      if (stop_on_think_close && tk == strata::kTokThinkClose) break;
      ++valid_len;
    }
    best_len = valid_len;
    const int32_t policy_tier = static_cast<int32_t>(wpol.select_tier(best_len, best_ml, best_cursor));
    const int32_t eff_tier = (best_len >= 18) ? std::max<int32_t>(policy_tier, (best_len >= 36 ? best_tier : std::min<int32_t>(best_tier, 32))) : 16;

    // Host-orchestrated B = 1 Wide Target Verify (W = 32 / 64, 0 B extra VRAM, strictly 0.000000 KL!):
    // Reuses existing kMaxBatchVerM = 256 target verify buffers when WideVerifyPolicy authorizes W >= 32.
    if (!async_gram_flag &&
        eng->wide_verify_enabled() &&
        best_len >= 18 && eff_tier >= static_cast<int32_t>(neutr_spec::WIDE_VERIFY_32) &&
        token_budget >= 18 &&
        eng->cfg.use_cuda && eng->cfg.exec_mode == 0 &&
        slot_id >= 0 && slot_id < eng->batch_pool_cap &&
        sp->grammar_row_base < 0 &&
        sp->accept_soft <= 0.0f && sp->accept_top_k <= 1 &&
        (sp->slot_max_k == 0 || sp->slot_max_k >= 31) &&
        !(eng->qsa_enabled && eng->qsa_loaded && eng->batch_qsa_enabled) &&
        eng->get_slot_loop_passes(slot_id) == 1 &&
        eng->d_slot_spec_params != nullptr && eng->d_ver_row_draft_tok != nullptr &&
        eng->d_ver_row_draft_q != nullptr && eng->d_ver_accepted != nullptr &&
        eng->d_ver_corr_tok != nullptr && eng->d_b_m_acc != nullptr &&
        eng->h_slot_spec_params != nullptr && eng->h_ver_row_draft_tok != nullptr &&
        eng->h_ver_row_draft_q != nullptr && eng->h_ver_accepted != nullptr &&
        eng->h_ver_corr_tok != nullptr && eng->h_b_m_acc_pinned != nullptr) {
      int32_t S_wide = (eff_tier >= static_cast<int32_t>(neutr_spec::WIDE_VERIFY_64) &&
                        best_len >= 36 &&
                        (sp->slot_max_k == 0 || sp->slot_max_k >= 63)) ? 64 : 32;
      if (eng->hypermoe_cfg.tree_ctrl_enabled) {
        // Hyper-MoE Mode A (0.000000 KL): prevent blind M=64 MoE unique-expert thrash via Coupon-Collector Bellman.
        const float q_hat_w = strata::hypermoe::q_hat_from_ema_acc(
            std::min<float>(static_cast<float>(best_len), static_cast<float>(strata::kGdnMaxPendS)));
        const int32_t m_star_w = eng->hypermoe_select_verify_width(
            q_hat_w, std::min<int32_t>(S_wide, strata::kGdnMaxPendS));
        if (m_star_w >= 18) S_wide = std::min<int32_t>(S_wide, m_star_w);
      }
      auto wide_fits = [&](int32_t s_try) -> bool {
        if (pos0 + s_try >= eng->cfg.max_context) return false;
        if (s_try > eng->batch_ver_cap || s_try > eng->scratch_max_m || s_try > strata::kMaxBatchVerM) return false;
        if (eng->df2.loaded && eng->df2.enabled && s_try > eng->df2.feat_cap) return false;
        return true;
      };
      if (S_wide == 64 && !wide_fits(64)) S_wide = 32;
      if (wide_fits(S_wide)) {
        const int32_t k_cap_slot = (sp->slot_max_k > 0) ? sp->slot_max_k : (S_wide - 1);
        const int32_t K_wide = std::min<int32_t>({best_len, S_wide - 1, k_cap_slot, token_budget - 1});
        if (K_wide >= 17 && eng->ensure_slot_kv_mapped(slot_id, pos0 + K_wide + 65)) {
          const int32_t S_run = K_wide + 1;  // 18..64
          const auto tw0 = std::chrono::steady_clock::now();
          if (eng->batch_async_tail_pending) {
            CUDA_CHECK(cudaStreamSynchronize(eng->stream));
            eng->batch_async_tail_pending = false;
          }
          eng->flush_pending_gdn_slot(slot_id);

          eng->h_step_toks_pinned[0] = cur_tok;
          for (int32_t j = 0; j < K_wide; ++j) eng->h_step_toks_pinned[1 + j] = best_ids[j];
          eng->h_b_pos_pinned[0] = pos0;
          eng->h_b_slot_ids_pinned[0] = slot_id;
          eng->h_b_tok_off_pinned[0] = 0;
          eng->h_b_tok_off_pinned[1] = S_run;

          const int32_t ple_dim = (eng->cfg.ple_layer_id >= 0) ? (eng->cfg.ple_n_heads * eng->cfg.ple_head_dim) : 0;
          if (ple_dim > 0) {
            eng->lookup_ple_batch_slots(1, S_run, &slot_id, eng->h_step_toks_pinned, eng->h_ple_emb_pinned);
            CUDA_CHECK(cudaMemcpyAsync(eng->d_ple_emb, eng->h_ple_emb_pinned,
                                       static_cast<size_t>(S_run) * ple_dim * sizeof(float),
                                       cudaMemcpyHostToDevice, eng->stream));
          }
          CUDA_CHECK(cudaMemcpyAsync(eng->d_step_toks, eng->h_step_toks_pinned,
                                     static_cast<size_t>(S_run) * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, eng->stream));
          CUDA_CHECK(cudaMemcpyAsync(eng->d_b_pos, eng->h_b_pos_pinned, sizeof(int32_t),
                                     cudaMemcpyHostToDevice, eng->stream));
          CUDA_CHECK(cudaMemcpyAsync(eng->d_b_slot_ids, eng->h_b_slot_ids_pinned, sizeof(int32_t),
                                     cudaMemcpyHostToDevice, eng->stream));

          const strata::SlotSpecParams sp_w = *sp;
          const bool is_sampled = (sp_w.temp > 0.0f);
          const bool want_p_export = (is_sampled && eng->d_ver_p_ids != nullptr &&
                                      eng->d_ver_p_probs != nullptr && eng->d_ver_p_nkeep != nullptr &&
                                      eng->h_ver_p_ids != nullptr && eng->h_ver_p_probs != nullptr &&
                                      eng->h_ver_p_nkeep != nullptr);
          eng->h_slot_spec_params[0] = sp_w;
          for (int32_t j = 0; j < K_wide; ++j) {
            eng->h_ver_row_draft_tok[j] = best_ids[j];
            eng->h_ver_row_draft_q[j] = 1.0f;
          }
          eng->h_ver_row_draft_tok[K_wide] = -1;
          eng->h_ver_row_draft_q[K_wide] = 1.0f;
          CUDA_CHECK(cudaMemcpyAsync(eng->d_slot_spec_params, eng->h_slot_spec_params,
                                     sizeof(strata::SlotSpecParams), cudaMemcpyHostToDevice, eng->stream));
          CUDA_CHECK(cudaMemcpyAsync(eng->d_ver_row_draft_tok, eng->h_ver_row_draft_tok,
                                     static_cast<size_t>(S_run) * sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
          CUDA_CHECK(cudaMemcpyAsync(eng->d_ver_row_draft_q, eng->h_ver_row_draft_q,
                                     static_cast<size_t>(S_run) * sizeof(float), cudaMemcpyHostToDevice, eng->stream));
          if (is_sampled && eng->d_ver_row_q_ids && eng->d_ver_row_q_probs &&
              eng->h_ver_row_q_ids && eng->h_ver_row_q_probs) {
            for (int32_t j = 0; j < S_run; ++j) {
              int32_t* qi = eng->h_ver_row_q_ids + static_cast<size_t>(j) * strata::kSpecMaxQSupport;
              float*   qp = eng->h_ver_row_q_probs + static_cast<size_t>(j) * strata::kSpecMaxQSupport;
              if (j < K_wide) {
                qi[0] = best_ids[j];
                qp[0] = 1.0f;
                qi[1] = -1;
                qp[1] = 0.0f;
              } else {
                qi[0] = -1;
                qp[0] = 0.0f;
              }
            }
            CUDA_CHECK(cudaMemcpyAsync(eng->d_ver_row_q_ids, eng->h_ver_row_q_ids,
                                       static_cast<size_t>(S_run) * strata::kSpecMaxQSupport * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, eng->stream));
            CUDA_CHECK(cudaMemcpyAsync(eng->d_ver_row_q_probs, eng->h_ver_row_q_probs,
                                       static_cast<size_t>(S_run) * strata::kSpecMaxQSupport * sizeof(float),
                                       cudaMemcpyHostToDevice, eng->stream));
          }

          eng->enqueue_cuda_forward_batch(
              S_run, /*lm_mode=*/4, /*save_verify_bufs=*/true, /*save_mtp_rin=*/false,
              /*batch_seqs=*/true, /*seqs_S=*/S_run, /*tree_alt_start=*/0,
              /*qsa_sparse_prefill=*/false, /*ragged_B=*/0,
              nullptr, nullptr, -1, nullptr, nullptr, nullptr, /*loop_T_override=*/1);

          strata::k_spec_verify_logits_batch<<<static_cast<unsigned>(S_run), 256, 0, eng->stream>>>(
              eng->d_logits, eng->cfg.vocab, S_run, S_run,
              nullptr, nullptr, eng->d_slot_spec_params,
              eng->d_ver_row_draft_tok, eng->d_ver_row_draft_q,
              (is_sampled ? eng->d_ver_row_q_ids : nullptr),
              (is_sampled ? eng->d_ver_row_q_probs : nullptr),
              eng->d_ver_accepted, eng->d_ver_corr_tok,
              want_p_export ? eng->d_ver_p_ids : nullptr,
              want_p_export ? eng->d_ver_p_probs : nullptr,
              want_p_export ? eng->d_ver_p_nkeep : nullptr,
              eng->d_ver_noeos_tok,
              nullptr, 0, 0,
              nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);

          CUDA_CHECK(cudaMemcpyAsync(eng->h_ver_accepted, eng->d_ver_accepted,
                                     static_cast<size_t>(S_run) * sizeof(int32_t), cudaMemcpyDeviceToHost, eng->stream));
          CUDA_CHECK(cudaMemcpyAsync(eng->h_ver_corr_tok, eng->d_ver_corr_tok,
                                     static_cast<size_t>(S_run) * sizeof(int32_t), cudaMemcpyDeviceToHost, eng->stream));
          if (eng->d_ver_noeos_tok && eng->h_ver_noeos_tok) {
            CUDA_CHECK(cudaMemcpyAsync(eng->h_ver_noeos_tok, eng->d_ver_noeos_tok,
                                       static_cast<size_t>(S_run) * sizeof(int32_t), cudaMemcpyDeviceToHost, eng->stream));
          }
          if (want_p_export) {
            CUDA_CHECK(cudaMemcpyAsync(eng->h_ver_p_ids, eng->d_ver_p_ids,
                                       static_cast<size_t>(S_run) * 128 * sizeof(int32_t), cudaMemcpyDeviceToHost, eng->stream));
            CUDA_CHECK(cudaMemcpyAsync(eng->h_ver_p_probs, eng->d_ver_p_probs,
                                       static_cast<size_t>(S_run) * 128 * sizeof(float), cudaMemcpyDeviceToHost, eng->stream));
            CUDA_CHECK(cudaMemcpyAsync(eng->h_ver_p_nkeep, eng->d_ver_p_nkeep,
                                       static_cast<size_t>(S_run) * sizeof(int32_t), cudaMemcpyDeviceToHost, eng->stream));
          }
          CUDA_CHECK(cudaStreamSynchronize(eng->stream));

          int32_t emitted[64]{};
          int32_t m_acc = 1;
          if (!is_sampled) {
            for (int32_t j = 0; j < K_wide; ++j) {
              if (eng->h_ver_accepted[j] != 0) {
                emitted[j] = best_ids[j];
                m_acc = j + 2;
              } else {
                emitted[j] = eng->h_ver_corr_tok[j];
                break;
              }
            }
            if (m_acc == K_wide + 1) emitted[K_wide] = eng->h_ver_corr_tok[K_wide];
          } else {
            uint64_t req_seed = 0ULL;
            if (slot_id >= 0 && slot_id < strata::kMaxBatchSlots) {
              if (eng->slot_exp_race_seed[slot_id] == 0ULL) {
                const uint64_t raw_seed = (sp_w.rng_seed != 0ULL)
                    ? sp_w.rng_seed
                    : (0x9e3779b97f4a7c15ULL ^ static_cast<uint64_t>(slot_id + 1));
                uint64_t mixed = neutr_spec::splitmix64_mix(raw_seed ^ 0x517cc1b727220a95ULL);
                if (mixed == 0ULL) mixed = 0x517cc1b727220a95ULL;
                eng->slot_exp_race_seed[slot_id] = mixed;
              }
              req_seed = eng->slot_exp_race_seed[slot_id];
            } else {
              req_seed = neutr_spec::splitmix64_mix(
                  (sp_w.rng_seed ? sp_w.rng_seed : 0x9e3779b97f4a7c15ULL) ^ 0x517cc1b727220a95ULL);
            }
            auto draw_wide_er = [&](int32_t j, bool& used_er) -> int32_t {
              if (want_p_export && eng->exp_race_spec_enabled() && eng->h_ver_p_nkeep[j] > 0) {
                const int32_t* pids = eng->h_ver_p_ids + static_cast<size_t>(j) * 128;
                const float*   pprs = eng->h_ver_p_probs + static_cast<size_t>(j) * 128;
                const auto er = neutr_spec::exp_race_draw(
                    pids, pprs, static_cast<size_t>(eng->h_ver_p_nkeep[j]),
                    req_seed, static_cast<uint64_t>(pos0) + static_cast<uint64_t>(j));
                if (er.token_id >= 0) {
                  used_er = true;
                  return er.token_id;
                }
              }
              used_er = false;
              return eng->h_ver_corr_tok[j];
            };
            for (int32_t j = 0; j < K_wide; ++j) {
              bool er_ok = false;
              const int32_t drawn = draw_wide_er(j, er_ok);
              if (er_ok) {
                if (drawn == best_ids[j]) {
                  emitted[j] = drawn;
                  m_acc = j + 2;
                } else {
                  emitted[j] = drawn;
                  break;
                }
              } else {
                if (eng->h_ver_accepted[j] != 0) {
                  emitted[j] = best_ids[j];
                  m_acc = j + 2;
                } else {
                  emitted[j] = eng->h_ver_corr_tok[j];
                  break;
                }
              }
            }
            if (m_acc == K_wide + 1) {
              bool er_ok = false;
              emitted[K_wide] = draw_wide_er(K_wide, er_ok);
            }
          }

          bool hit_eos = false;
          for (int32_t j = 0; j < m_acc; ++j) {
            const int32_t et = emitted[j];
            if (!ignore_eos && is_stop_eos_tok(et)) {
              m_acc = j + 1;
              hit_eos = true;
              break;
            }
            if (stop_on_think_close && et == strata::kTokThinkClose) {
              m_acc = j + 1;
              break;
            }
          }
          int32_t eos_saves = 0;
          if (hit_eos && !ignore_eos && block_premature_eos && eng->h_ver_noeos_tok != nullptr) {
            int32_t alt = eng->h_ver_noeos_tok[m_acc - 1];
            if (is_sampled && want_p_export && eng->h_ver_p_nkeep[m_acc - 1] > 0) {
              const int32_t nk_l = eng->h_ver_p_nkeep[m_acc - 1];
              const int32_t* pids_l = eng->h_ver_p_ids + static_cast<size_t>(m_acc - 1) * 128;
              for (int32_t k = 0; k < nk_l; ++k) {
                if (!is_stop_eos_tok(pids_l[k])) { alt = pids_l[k]; break; }
              }
            }
            if (alt >= 0) {
              emitted[m_acc - 1] = alt;
              eos_saves = 1;
            }
          }
          if (m_acc > token_budget) m_acc = token_budget;

          eng->h_b_m_acc_pinned[0] = m_acc;
          CUDA_CHECK(cudaMemcpyAsync(eng->d_b_m_acc, eng->h_b_m_acc_pinned, sizeof(int32_t),
                                     cudaMemcpyHostToDevice, eng->stream));
          const bool use_defer_wide = (eng->gdn_defer_ready(1) && S_run <= strata::kGdnMaxPendS);
          if (m_acc < S_run) {
            eng->cuda_rollback_batch_seqs(1, S_run, false, 1, nullptr, nullptr, /*skip_deferred_gdn=*/use_defer_wide, S_run);
          }
          if (use_defer_wide) {
            eng->cuda_commit_deferred_gdn(1, S_run, false, 1, 0, 0, nullptr, nullptr, S_run);
          } else {
            if (eng->gdn_defer_enabled && eng->d_b_gdn_pend_cnt && eng->d_b_gdn_pend_alt) {
              strata::k_gdn_clear_pend_cnt<<<1, 32, 0, eng->stream>>>(
                  eng->d_b_gdn_pend_cnt, eng->d_b_gdn_pend_alt, eng->d_b_slot_ids, 1);
            }
            if (eng->d_b_gdn_S_buf_idx && eng->d_b_gdn_S_bak) {
              strata::k_gdn_flip_accepted_buf_idx<<<1, 64, 0, eng->stream>>>(
                  eng->d_b_gdn_S_buf_idx, eng->d_b_slot_ids, eng->d_b_m_acc, 1, S_run, nullptr, nullptr);
            }
          }

          const bool df2_was_synced = (eng->df2.loaded && eng->df2.enabled &&
                                       static_cast<size_t>(slot_id) < eng->df2.slot_kv_len.size() &&
                                       eng->df2.slot_kv_len[static_cast<size_t>(slot_id)] == pos0);
          for (int32_t off = 0; off < m_acc; off += 16) {
            const int32_t cnt = std::min<int32_t>(16, m_acc - off);
            if (df2_was_synced) {
              int32_t src_i[16], sid_i[16], pos_i[16];
              for (int32_t j = 0; j < cnt; ++j) {
                src_i[j] = off + j;
                sid_i[j] = slot_id;
                pos_i[j] = pos0 + off + j;
              }
              eng->df2.run_inject_accepted_batch_ragged(
                  eng->cublas, cnt, src_i, sid_i, pos_i, eng->cfg.use_cuda_graph,
                  eng->cfg.is_neutr, eng->d_tbl, eng->d_excess, eng->d_tail, eng->stream, false);
              eng->df2_dyn_ctx_append_emitted_batch(1, &slot_id, emitted + off, 64, &cnt);
            }
            const int32_t chunk_cur = (off == 0) ? cur_tok : -1;
            const int32_t chunk_pos = pos0 + off;
            eng->sdl_hist_append_step_batch(1, &slot_id, &chunk_cur, &chunk_pos, emitted + off, 64, &cnt);
            CUDA_CHECK(cudaStreamSynchronize(eng->stream));
          }
          if (df2_was_synced) {
            eng->df2.slot_kv_len[static_cast<size_t>(slot_id)] = pos0 + m_acc;
          }
          if (static_cast<size_t>(slot_id) < eng->slot_mtp_kv_len.size()) {
            eng->slot_mtp_kv_len[static_cast<size_t>(slot_id)] = -1;
          }
          if (static_cast<size_t>(slot_id) < eng->slot_tok_hists.size()) {
            auto& sh = eng->slot_tok_hists[static_cast<size_t>(slot_id)];
            sh.push_back(cur_tok);
            for (int32_t j = 0; j < m_acc - 1; ++j) sh.push_back(emitted[j]);
          }
          if (static_cast<size_t>(slot_id) < eng->slot_suffix_caches.size()) {
            auto& sc = eng->slot_suffix_caches[static_cast<size_t>(slot_id)];
            if (cur_tok >= 0 && static_cast<int32_t>(sc.cur_toks.size()) == pos0) sc.push_token(cur_tok);
            for (int32_t j = 0; j < m_acc - 1; ++j) sc.push_token(emitted[j]);
          }
          if (m_acc > 1) eng->shadow_observe_slot(slot_id, pos0 + 1, emitted, m_acc - 1);
          std::memcpy(out_toks, emitted, static_cast<size_t>(m_acc) * sizeof(int32_t));
          if (out_eos_guard_saves) *out_eos_guard_saves = eos_saves;
          const auto tw1 = std::chrono::steady_clock::now();
          eng->stats.spec_rounds += 1;
          eng->stats.spec_drafts_offered += K_wide;
          eng->stats.spec_drafts_accepted += (m_acc - 1);
          eng->stats.spec_suffix_drafts_offered += K_wide;
          eng->stats.spec_suffix_drafts_accepted += (m_acc - 1);
          eng->stats.spec_verify_ms += std::chrono::duration<double, std::milli>(tw1 - tw0).count();
          return m_acc;
        }
      }
    }

    if (best_len > 0) {
      const int32_t eff_ml = (best_ml > 0)
          ? best_ml
          : ((sp->temp > 0.0f) ? strata::sampled_suffix_min_match_len() : 6);
      sdl->set_cpu_suffix_hints(slot_id, best_ids, std::min<int32_t>(best_len, 16), cur_tok, pos0, eff_ml, eng->stream);
    }
  }
  return sdl->run_burst(slot_id, cur_tok, pos0, draft_k, max_rounds, token_budget,
                        *sp, eos_ids, n_eos, ignore_eos, block_premature_eos,
                        out_toks, out_eos_guard_saves);
#else
  return -1;
#endif
#else
  (void)handle; (void)slot_id; (void)cur_tok; (void)pos0; (void)draft_k;
  (void)max_rounds; (void)token_budget; (void)sp; (void)eos_ids; (void)n_eos;
  (void)ignore_eos; (void)block_premature_eos; (void)out_toks; (void)out_eos_guard_saves;
  return -1;
#endif
}

int32_t strata_slot_spec_devloop_batch(
    void* handle, int32_t B,
    const int32_t* slot_ids, const int32_t* cur_toks, const int32_t* pos0s,
    int32_t draft_k, int32_t max_rounds, const int32_t* token_budgets,
    const strata::SlotSpecParams* sp_arr, const int32_t* eos_ids, int32_t n_eos,
    const int32_t* ignore_eos_arr, const int32_t* block_premature_eos_arr,
    int32_t out_stride, int32_t* out_toks, int32_t* out_counts, int32_t* out_eos_guard_saves) {
#if defined(STRATA_HIP_AMD) || (defined(__CUDACC__) && defined(CUDART_VERSION) && CUDART_VERSION >= 12040)
  static const bool disabled = []() {
    const char* ev = getenv("STRATA_NO_SPEC_DEVLOOP");
    const char* ev2 = getenv("STRATA_BATCH_DEVLOOP");
    return (ev && atoi(ev) != 0) || !(ev2 && atoi(ev2) != 0);
  }();
  if (disabled || !handle || B < 2 || B > strata::kDf2MaxBatchB || !slot_ids || !cur_toks || !pos0s ||
      !token_budgets || !sp_arr || !out_toks || !out_counts) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  // [M9-1A] Multi-slot B>=2 GDN state exceeds 18 MiB persisting L2; restore default spline window!
  eng->l2_pin.pin_default(eng->stream);
#ifdef STRATA_GPU
  eng->reset_l2_pin_cache();
#endif
  // [Wave 16-C] Weight-tied PLT unrolling (T > trained_max_passes), adaptive velocity halting,
  // or Hyper-Loop on any looped slot (sl_T >= 2) falls back cleanly to cuda_slot_spec_step_batch /
  // cuda_slot_step_batch so unified Bellman depth + exact bank propagation govern every step.
  if (eng->loop_pack.loaded) {
    for (int32_t b = 0; b < B; ++b) {
      const int32_t sl_T_sdl = eng->get_slot_loop_passes(slot_ids[b]);
      if ((eng->hyperloop_cfg.enabled && sl_T_sdl >= 2) ||
          sl_T_sdl > eng->loop_pack.trained_max_passes ||
          eng->loop_pack.adaptive_halt_active(sl_T_sdl)) {
        return -1;
      }
    }
  }
  strata::StrataSpecDevLoop* sdl = nullptr;
  {
    std::lock_guard<std::mutex> lk(g_sdl_mu);
    auto it = g_sdl_map.find(handle);
    if (it == g_sdl_map.end()) {
      auto* created = new strata::StrataSpecDevLoop();
      if (!created->init(eng)) {
        delete created;
        g_sdl_map.emplace(handle, nullptr);
        return -1;
      }
      g_sdl_map.emplace(handle, created);
      sdl = created;
    } else {
      sdl = it->second;
    }
  }
  if (!sdl) return -1;
  return sdl->run_burst_batch(
      B, slot_ids, cur_toks, pos0s, draft_k, max_rounds, token_budgets,
      sp_arr, eos_ids, n_eos, ignore_eos_arr, block_premature_eos_arr,
      out_stride, out_toks, out_counts, out_eos_guard_saves);
#else
  (void)handle; (void)B; (void)slot_ids; (void)cur_toks; (void)pos0s; (void)draft_k;
  (void)max_rounds; (void)token_budgets; (void)sp_arr; (void)eos_ids; (void)n_eos;
  (void)ignore_eos_arr; (void)block_premature_eos_arr; (void)out_stride; (void)out_toks;
  (void)out_counts; (void)out_eos_guard_saves;
  return -1;
#endif
}

// Lever #8 helper: extract exact Hybrid full_nvfp4 DFlash2 hidden taps [n_toks, n_extract * hidden] as BF16!
// Chunk-safe for arbitrarily long sequences (loops in chunks <= min(scratch_max_m, prefill_chunk_m)).
int32_t strata_extract_dflash2_taps(
    void* handle, const int32_t* toks, int32_t n_toks, int32_t loop_passes,
    uint16_t* out_bf16_feats) {
#ifdef STRATA_GPU
  if (!handle || !toks || n_toks <= 0 || !out_bf16_feats) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  if (!eng->cfg.use_cuda || !eng->df2.loaded) return -1;
  eng->reset_state();
  if (eng->loop_pack.loaded) eng->set_single_loop_passes(loop_passes);
  const int32_t feat_w = eng->df2.cfg.n_extract * eng->cfg.hidden;
  const int32_t max_chunk = std::max<int32_t>(16, std::min<int32_t>(eng->scratch_max_m, eng->prefill_chunk_m));
  const int32_t cap_need = std::min<int32_t>(n_toks, max_chunk);
  if (!eng->df2.ensure_feat_cap(cap_need)) return -2;
  const int32_t prev_en = eng->df2.enabled ? 1 : 0;
  eng->df2.enabled = true;
  std::vector<float> tmp(static_cast<size_t>(cap_need) * static_cast<size_t>(feat_w));
  for (int32_t off = 0; off < n_toks; off += max_chunk) {
    const int32_t chunk = std::min<int32_t>(max_chunk, n_toks - off);
    (void)eng->cuda_prefill(toks + off, chunk, off, nullptr);
    CUDA_CHECK(cudaStreamSynchronize(eng->stream));
    const size_t n_elems = static_cast<size_t>(chunk) * static_cast<size_t>(feat_w);
    CUDA_CHECK(cudaMemcpy(tmp.data(), eng->df2.d_feat_buf, n_elems * sizeof(float), cudaMemcpyDeviceToHost));
    uint16_t* dst = out_bf16_feats + static_cast<size_t>(off) * static_cast<size_t>(feat_w);
    for (size_t i = 0; i < n_elems; ++i) {
      uint32_t bits;
      memcpy(&bits, &tmp[i], 4);
      uint32_t lsb = (bits >> 16) & 1u;
      bits += 0x7FFFu + lsb;
      dst[i] = static_cast<uint16_t>(bits >> 16);
    }
  }
  eng->df2.enabled = (prev_en != 0);
  return n_toks;
#else
  (void)handle; (void)toks; (void)n_toks; (void)loop_passes; (void)out_bf16_feats;
  return -1;
#endif
}

// [W12-E] Copy last captured DFlash2 tap rows [min(max_rows, feat_cap), n_extract * H] F32 to host.
// Returns feat_w (= n_extract * H) on success, < 0 on error.
int32_t strata_df2_copy_last_taps(void* handle, float* host_out, int32_t max_rows) {
#ifdef STRATA_GPU
  if (!handle || !host_out || max_rows <= 0) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  if (!eng->cfg.use_cuda || !eng->df2.loaded || !eng->df2.d_feat_buf) return -1;
  const int32_t rows = std::min<int32_t>(max_rows, eng->df2.feat_cap);
  if (rows <= 0) return -1;
  const int32_t feat_w = eng->df2.cfg.n_extract * eng->cfg.hidden;
  CUDA_CHECK(cudaStreamSynchronize(eng->stream));
  CUDA_CHECK(cudaMemcpy(host_out, eng->df2.d_feat_buf,
                        static_cast<size_t>(rows) * static_cast<size_t>(feat_w) * sizeof(float),
                        cudaMemcpyDeviceToHost));
  return feat_w;
#else
  (void)handle; (void)host_out; (void)max_rows;
  return -1;
#endif
}

// Phase 5 helper: extract BOTH exact DFlash2 hidden taps [n_toks, n_extract * H] AND final pre-lm_head hidden state [n_toks, H] as BF16!
int32_t strata_extract_dflash2_taps_and_hfinal(
    void* handle, const int32_t* toks, int32_t n_toks, int32_t loop_passes,
    uint16_t* out_bf16_feats, uint16_t* out_bf16_h_final) {
#ifdef STRATA_GPU
  if (!handle || !toks || n_toks <= 0 || !out_bf16_feats || !out_bf16_h_final) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  if (!eng->cfg.use_cuda || !eng->df2.loaded) return -1;
  eng->reset_state();
  if (eng->loop_pack.loaded) eng->set_single_loop_passes(loop_passes);
  const int32_t H = eng->cfg.hidden;
  const int32_t feat_w = eng->df2.cfg.n_extract * H;
  const int32_t max_chunk = std::max<int32_t>(16, std::min<int32_t>(eng->scratch_max_m, eng->prefill_chunk_m));
  const int32_t cap_need = std::min<int32_t>(n_toks, max_chunk);
  if (!eng->df2.ensure_feat_cap(cap_need)) return -2;
  const int32_t prev_en = eng->df2.enabled ? 1 : 0;
  eng->df2.enabled = true;
  std::vector<float> tmp_f(static_cast<size_t>(cap_need) * static_cast<size_t>(feat_w));
  std::vector<float> tmp_h(static_cast<size_t>(cap_need) * static_cast<size_t>(H));
  auto f32_to_bf16_vec = [](const float* src, uint16_t* dst, size_t n) {
    for (size_t i = 0; i < n; ++i) {
      uint32_t bits;
      memcpy(&bits, &src[i], 4);
      uint32_t lsb = (bits >> 16) & 1u;
      bits += 0x7FFFu + lsb;
      dst[i] = static_cast<uint16_t>(bits >> 16);
    }
  };
  for (int32_t off = 0; off < n_toks; off += max_chunk) {
    const int32_t chunk = std::min<int32_t>(max_chunk, n_toks - off);
    (void)eng->cuda_prefill(toks + off, chunk, off, nullptr);
    eng->launch_hc_mix_batch(eng->d_res_hc, eng->hc_head_norm, eng->hc_head_down, eng->hc_head_up, nullptr, chunk,
                             false, false, false, false, nullptr, false, true, false, nullptr,
                             nullptr, nullptr, nullptr, nullptr, nullptr, false, false, -1, false,
                             false, nullptr, nullptr, false, false, nullptr, false, false,
                             false, nullptr, eng->hc_head_up_soa_ptr);
    CUDA_CHECK(cudaStreamSynchronize(eng->stream));
    const size_t n_f = static_cast<size_t>(chunk) * static_cast<size_t>(feat_w);
    const size_t n_h = static_cast<size_t>(chunk) * static_cast<size_t>(H);
    CUDA_CHECK(cudaMemcpy(tmp_f.data(), eng->df2.d_feat_buf, n_f * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(tmp_h.data(), eng->d_mixed,        n_h * sizeof(float), cudaMemcpyDeviceToHost));
    f32_to_bf16_vec(tmp_f.data(), out_bf16_feats   + static_cast<size_t>(off) * static_cast<size_t>(feat_w), n_f);
    f32_to_bf16_vec(tmp_h.data(), out_bf16_h_final + static_cast<size_t>(off) * static_cast<size_t>(H),      n_h);
  }
  eng->df2.enabled = (prev_en != 0);
  return n_toks;
#else
  (void)handle; (void)toks; (void)n_toks; (void)loop_passes; (void)out_bf16_feats; (void)out_bf16_h_final;
  return -1;
#endif
}

// Phase 5 helper: export exact dequantized target lm_head [vocab, hidden] as FP16 for full-vocab soft-logit KL distillation!
int32_t strata_export_lm_head_fp16(void* handle, uint16_t* out_fp16) {
#ifdef STRATA_GPU
  if (!handle || !out_fp16) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  if (!eng->cfg.use_cuda || !eng->lm_head.ptr) return -1;
  const int32_t rows = eng->lm_head.rows;
  const int32_t cols = eng->lm_head.cols;
  const int32_t rb   = eng->lm_head.row_bytes;
  const int32_t qt   = eng->lm_head.qtype;
  if (qt == strata::GGML_NVFP4 && eng->lm_head.p6_dense_active != 0u) return -4;
  const int32_t chunk_r = 16384;
  __half* d_tmp = nullptr;
  if (cudaMalloc(&d_tmp, static_cast<size_t>(chunk_r) * cols * sizeof(__half)) != cudaSuccess) return -2;
  for (int32_t r0 = 0; r0 < rows; r0 += chunk_r) {
    const int32_t rc = std::min<int32_t>(chunk_r, rows - r0);
    const uint8_t* src = eng->lm_head.ptr + static_cast<size_t>(r0) * rb;
    dim3 g(static_cast<unsigned>((cols + 255) / 256), static_cast<unsigned>(rc));
    if (qt == strata::GGML_NVFP4) {
      strata::k_dequant_mat_to_fp16<strata::GGML_NVFP4><<<g, 256, 0, eng->stream>>>(src, rc, cols, rb, d_tmp);
    } else if (qt == strata::GGML_BF16) {
      strata::k_dequant_mat_to_fp16<strata::GGML_BF16><<<g, 256, 0, eng->stream>>>(src, rc, cols, rb, d_tmp);
    } else if (qt == strata::GGML_F16) {
      strata::k_dequant_mat_to_fp16<strata::GGML_F16><<<g, 256, 0, eng->stream>>>(src, rc, cols, rb, d_tmp);
    } else if (qt == strata::GGML_Q8_0) {  // [W6-C]
      strata::k_dequant_mat_to_fp16<strata::GGML_Q8_0><<<g, 256, 0, eng->stream>>>(src, rc, cols, rb, d_tmp);
    } else {
      cudaFree(d_tmp);
      return -3;
    }
    CUDA_CHECK(cudaStreamSynchronize(eng->stream));
    CUDA_CHECK(cudaMemcpy(out_fp16 + static_cast<size_t>(r0) * cols, d_tmp,
                          static_cast<size_t>(rc) * cols * sizeof(uint16_t), cudaMemcpyDeviceToHost));
  }
  cudaFree(d_tmp);
  return rows;
#else
  (void)handle; (void)out_fp16;
  return -1;
#endif
}

int32_t strata_load_photon_ex(void* handle, const char* hfp_path, int32_t threshold, int32_t lazy_spans,
                              int32_t front_anchor, int32_t tail_exact,
                              float adaptive_r_thresh, int32_t decode_lazy) {
  if (!handle) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  return eng->load_photon_ex(hfp_path, threshold, lazy_spans, front_anchor, tail_exact,
                             adaptive_r_thresh, decode_lazy);
}

int32_t strata_load_photon(void* handle, const char* hfp_path, int32_t threshold, int32_t lazy_spans) {
  return strata_load_photon_ex(handle, hfp_path, threshold, lazy_spans, -1, -1, -1.0f, -1);
}

// [LANE-E] Load optional secondary C=4 adapter reusing shared scratch VRAM
int32_t strata_load_photon_c4(void* handle, const char* hfp_c4_path, float adaptive_r_c4) {
  if (!handle) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  return eng->load_photon_c4(hfp_c4_path, adaptive_r_c4);
}

// [LANE-E] Race-free per-request PHOTON prefill override (adaptive_r_override: <0 inherit, 0 off, >0 thresh; force_c4: 0|1)
int32_t strata_slot_prefill_photon_ex(void* handle, int32_t slot_id, const int32_t* toks, int32_t n_toks,
                                      int32_t start_pos, float adaptive_r_override, int32_t force_c4,
                                      int32_t* out_first_tok, float* out_logits) {
  if (!handle) return 0;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  return eng->slot_prefill_photon_ex(slot_id, toks, n_toks, start_pos,
                                     adaptive_r_override, force_c4, out_first_tok, out_logits);
}

int32_t strata_slot_prefill_photon(void* handle, int32_t slot_id, const int32_t* toks, int32_t n_toks,
                                   int32_t start_pos, int32_t* out_first_tok, float* out_logits) {
  return strata_slot_prefill_photon_ex(handle, slot_id, toks, n_toks, start_pos, -1.0f, 0, out_first_tok, out_logits);
}

int32_t strata_slot_photon_lazy_tick(void* handle, int32_t slot_id) {
  if (!handle) return 0;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  return eng->slot_photon_lazy_tick(slot_id);
}

int32_t strata_get_photon_info(void* handle, int32_t* out_loaded, int32_t* out_compress_factor,
                               int32_t* out_threshold, int32_t* out_lazy_spans, int64_t* out_vram_bytes) {
  if (out_loaded) *out_loaded = 0;
  if (out_compress_factor) *out_compress_factor = 0;
  if (out_threshold) *out_threshold = 0;
  if (out_lazy_spans) *out_lazy_spans = 0;
  if (out_vram_bytes) *out_vram_bytes = 0;
  if (!handle) return 0;
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  if (eng->photon.loaded) {
    if (out_loaded) *out_loaded = 1;
    if (out_compress_factor) *out_compress_factor = static_cast<int32_t>(eng->photon.primary_weights.hdr.compress_factor);
    if (out_threshold) *out_threshold = eng->photon.threshold;
    if (out_lazy_spans) *out_lazy_spans = eng->photon.lazy_spans;
    if (out_vram_bytes) *out_vram_bytes = static_cast<int64_t>(eng->photon.total_vram_bytes);
    return 1;
  }
#else
  (void)handle;
#endif
  return 0;
}

int32_t strata_get_photon_info_ex(void* handle, int32_t* out_front_anchor, int32_t* out_tail_exact,
                                  float* out_adaptive_r_thresh, int32_t* out_decode_lazy) {
  if (out_front_anchor) *out_front_anchor = 0;
  if (out_tail_exact) *out_tail_exact = 0;
  if (out_adaptive_r_thresh) *out_adaptive_r_thresh = 0.0f;
  if (out_decode_lazy) *out_decode_lazy = 0;
  if (!handle) return 0;
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  if (eng->photon.loaded) {
    if (out_front_anchor) *out_front_anchor = eng->photon.front_anchor;
    if (out_tail_exact) *out_tail_exact = eng->photon.tail_exact;
    if (out_adaptive_r_thresh) *out_adaptive_r_thresh = eng->photon.adaptive_r_thresh;
    if (out_decode_lazy) *out_decode_lazy = eng->photon.decode_lazy;
    return 1;
  }
#else
  (void)handle;
#endif
  return 0;
}

// [LANE-E] Query secondary C=4 adapter status, threshold, and weight VRAM
int32_t strata_get_photon_c4_info(void* handle, int32_t* out_c4_loaded,
                                  float* out_adaptive_r_c4, int64_t* out_c4_weight_bytes) {
  if (out_c4_loaded) *out_c4_loaded = 0;
  if (out_adaptive_r_c4) *out_adaptive_r_c4 = 0.0f;
  if (out_c4_weight_bytes) *out_c4_weight_bytes = 0;
  if (!handle) return 0;
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  if (eng->photon.loaded && eng->photon.c4_loaded) {
    if (out_c4_loaded) *out_c4_loaded = 1;
    if (out_adaptive_r_c4) *out_adaptive_r_c4 = eng->photon.adaptive_r_c4;
    if (out_c4_weight_bytes) *out_c4_weight_bytes = static_cast<int64_t>(eng->photon.c4_weights.weight_bytes);
    return 1;
  }
#else
  (void)handle;
#endif
  return 0;
}

// [LANE-E] Stage-2 Teacher Extractor v2 (adds exact post-RoPE Q_ex & idxQ_ex probes at all 10 QSA layers)
int32_t strata_extract_photon_teacher_v2(
    void* handle,
    const int32_t* toks, int32_t n_toks,
    int32_t compress_factor,
    uint16_t* out_hbar2_f16,
    uint16_t* out_qsa_k_ex_f16,
    uint16_t* out_qsa_v_ex_f16,
    uint16_t* out_qsa_idxk_ex_f16,
    uint16_t* out_qsa_kc_f16,
    uint16_t* out_qsa_vc_f16,
    uint16_t* out_qsa_idxkc_f16,
    uint16_t* out_gdn_qkv_c_f16,
    float*    out_gdn_ba_c_f32,
    uint16_t* out_gdn_S_ex_f16,
    float*    out_gdn_dt_a_f32,
    float*    out_qsa_knorm_f32,
    float*    out_qsa_idxknorm_f32,
    int32_t   n_q_probes,
    uint16_t* out_qsa_q_ex_f16,
    uint16_t* out_qsa_idxq_ex_f16) {
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
  if (!handle) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  return eng->cuda_extract_photon_teacher_v2(
      toks, n_toks, compress_factor,
      out_hbar2_f16,
      out_qsa_k_ex_f16, out_qsa_v_ex_f16, out_qsa_idxk_ex_f16,
      out_qsa_kc_f16, out_qsa_vc_f16, out_qsa_idxkc_f16,
      out_gdn_qkv_c_f16, out_gdn_ba_c_f32,
      out_gdn_S_ex_f16, out_gdn_dt_a_f32,
      out_qsa_knorm_f32, out_qsa_idxknorm_f32,
      n_q_probes, out_qsa_q_ex_f16, out_qsa_idxq_ex_f16);
#else
  (void)handle; (void)toks; (void)n_toks; (void)compress_factor;
  (void)out_hbar2_f16;
  (void)out_qsa_k_ex_f16; (void)out_qsa_v_ex_f16; (void)out_qsa_idxk_ex_f16;
  (void)out_qsa_kc_f16; (void)out_qsa_vc_f16; (void)out_qsa_idxkc_f16;
  (void)out_gdn_qkv_c_f16; (void)out_gdn_ba_c_f32;
  (void)out_gdn_S_ex_f16; (void)out_gdn_dt_a_f32;
  (void)out_qsa_knorm_f32; (void)out_qsa_idxknorm_f32;
  (void)n_q_probes; (void)out_qsa_q_ex_f16; (void)out_qsa_idxq_ex_f16;
  return -1;
#endif
}

int32_t strata_extract_photon_teacher(
    void* handle,
    const int32_t* toks, int32_t n_toks,
    int32_t compress_factor,
    uint16_t* out_hbar2_f16,
    uint16_t* out_qsa_k_ex_f16,
    uint16_t* out_qsa_v_ex_f16,
    uint16_t* out_qsa_idxk_ex_f16,
    uint16_t* out_qsa_kc_f16,
    uint16_t* out_qsa_vc_f16,
    uint16_t* out_qsa_idxkc_f16,
    uint16_t* out_gdn_qkv_c_f16,
    float*    out_gdn_ba_c_f32,
    uint16_t* out_gdn_S_ex_f16,
    float*    out_gdn_dt_a_f32,
    float*    out_qsa_knorm_f32,
    float*    out_qsa_idxknorm_f32) {
  return strata_extract_photon_teacher_v2(
      handle, toks, n_toks, compress_factor,
      out_hbar2_f16,
      out_qsa_k_ex_f16, out_qsa_v_ex_f16, out_qsa_idxk_ex_f16,
      out_qsa_kc_f16, out_qsa_vc_f16, out_qsa_idxkc_f16,
      out_gdn_qkv_c_f16, out_gdn_ba_c_f32,
      out_gdn_S_ex_f16, out_gdn_dt_a_f32,
      out_qsa_knorm_f32, out_qsa_idxknorm_f32,
      0, nullptr, nullptr);
}

// =============================================================================
// [LANE-C] 2D & 2E Exported C ABI (100% Strictly Lossless, 0.0 KL)
// =============================================================================

int32_t strata_load_l20_probe(void* handle, const char* path, float tau_override) {
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
  if (!handle) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  if (!path || !path[0]) {
    eng->l20_probe.cleanup();
    strata_sdl_invalidate_or_destroy(handle, false);
    return 0;
  }
  const bool ok = eng->l20_probe.load_from_file(path, eng->cfg.hidden, tau_override);
  if (ok) strata_sdl_invalidate_or_destroy(handle, false);
  return ok ? 0 : -1;
#else
  (void)handle; (void)path; (void)tau_override;
  return -1;
#endif
}

int32_t strata_extract_l20_traces(
    void* handle,
    const int32_t* prompt_ids, int32_t prompt_len,
    int32_t max_steps, int32_t draft_k,
    uint16_t* out_h20_fp16, uint16_t* out_emb_fp16,
    uint8_t* out_rejected, int32_t* out_draft_pos,
    int32_t max_samples) {
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
  if (!handle) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  return eng->cuda_extract_l20_traces(
      prompt_ids, prompt_len, max_steps, draft_k,
      out_h20_fp16, out_emb_fp16, out_rejected, out_draft_pos, max_samples, 1, 2);
#else
  (void)handle; (void)prompt_ids; (void)prompt_len; (void)max_steps; (void)draft_k;
  (void)out_h20_fp16; (void)out_emb_fp16; (void)out_rejected; (void)out_draft_pos; (void)max_samples;
  return -1;
#endif
}

int32_t strata_load_l12_probe(void* handle, const char* path, float tau_override) {
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
  if (!handle) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  if (!path || !path[0]) {
    eng->df2.l12_probe.cleanup();
    strata_sdl_invalidate_or_destroy(handle, false);
    return 0;
  }
  const bool ok = eng->df2.l12_probe.load_from_file(path, eng->cfg.hidden, tau_override, 12);
  if (ok) strata_sdl_invalidate_or_destroy(handle, false);
  return ok ? 0 : -1;
#else
  (void)handle; (void)path; (void)tau_override;
  return -1;
#endif
}

int32_t strata_extract_l12_traces(
    void* handle,
    const int32_t* prompt_ids, int32_t prompt_len,
    int32_t max_steps, int32_t draft_k,
    uint16_t* out_h12_fp16, uint16_t* out_emb_fp16,
    uint8_t* out_rejected, int32_t* out_draft_pos,
    int32_t max_samples) {
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
  if (!handle) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  return eng->cuda_extract_l20_traces(
      prompt_ids, prompt_len, max_steps, draft_k,
      out_h12_fp16, out_emb_fp16, out_rejected, out_draft_pos, max_samples, 3, 5);
#else
  (void)handle; (void)prompt_ids; (void)prompt_len; (void)max_steps; (void)draft_k;
  (void)out_h12_fp16; (void)out_emb_fp16; (void)out_rejected; (void)out_draft_pos; (void)max_samples;
  return -1;
#endif
}

int32_t strata_slot_sparse_self_spec(
    void* handle, int32_t slot_id, int32_t cur_tok, int32_t pos0,
    int32_t draft_k, int32_t max_rounds, int32_t token_budget,
    const strata::SlotSpecParams* sp, const int32_t* eos_ids, int32_t n_eos,
    int32_t ignore_eos, int32_t block_premature_eos,
    int32_t* out_toks, int32_t* out_eos_guard_saves) {
#ifdef STRATA_GPU
  if (!handle || !sp || !out_toks) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  strata::SparseSelfSpecState* sp_st = nullptr;
  {
    std::lock_guard<std::mutex> slk(g_sparse_mu);
    auto sit = g_sparse_map.find(handle);
    if (sit == g_sparse_map.end()) {
      auto* created = new strata::SparseSelfSpecState();
      if (!created->ensure_init(eng)) {
        delete created;
        g_sparse_map.emplace(handle, nullptr);
        return -1;
      }
      g_sparse_map.emplace(handle, created);
      sp_st = created;
    } else {
      sp_st = sit->second;
    }
  }
  if (!sp_st) return -1;
  if (max_rounds <= 1) {
    return sp_st->run_step(
        slot_id, cur_tok, pos0, draft_k, token_budget,
        *sp, eos_ids, n_eos, ignore_eos, block_premature_eos,
        out_toks, out_eos_guard_saves, true);
  }
  return sp_st->run_burst(
      slot_id, cur_tok, pos0, draft_k, max_rounds, token_budget,
      *sp, eos_ids, n_eos, ignore_eos, block_premature_eos,
      out_toks, out_eos_guard_saves);
#else
  (void)handle; (void)slot_id; (void)cur_tok; (void)pos0; (void)draft_k;
  (void)max_rounds; (void)token_budget; (void)sp; (void)eos_ids; (void)n_eos;
  (void)ignore_eos; (void)block_premature_eos; (void)out_toks; (void)out_eos_guard_saves;
  return -1;
#endif
}

// [W6-C] Query opt-in SI8D v1 BF16-matched INT8 dense + lm_head override status
int32_t strata_get_dense_int8_info(void* handle, int32_t* out_loaded,
                                   int32_t* out_n_tensors, int64_t* out_vram_bytes) {
  if (out_loaded) *out_loaded = 0;
  if (out_n_tensors) *out_n_tensors = 0;
  if (out_vram_bytes) *out_vram_bytes = 0;
#if STRATA_ENABLE_DENSE_INT8_ENABLED
  if (!handle) return 0;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  if (eng->dense_int8.loaded) {
    if (out_loaded) *out_loaded = 1;
    if (out_n_tensors) *out_n_tensors = eng->dense_int8.n_tensors;
    if (out_vram_bytes) *out_vram_bytes = eng->dense_int8.vram_bytes;
    return 1;
  }
#else
  (void)handle;
#endif
  return 0;
}

// [end namespace strata::cabi_impl] }  // extern "C"
}  // namespace cabi_impl
}  // namespace strata
#endif  // QWEN_FLASH_SEC_RUNTIME_CABI_BLOCK3

#ifdef QWEN_FLASH_SEC_RUNTIME_CABI_BLOCK4
namespace strata {
namespace cabi_impl {
// [moved to namespace strata::cabi_impl] extern "C" {

// [W8-C] Extract exact target-matched DFlash2 distillation supervision for tokens[0..n_toks-1]:
//   - out_taps_bf16:     [n_toks, n_extract * hidden] BF16 exact target taps (e.g. attn_mix(+1) at [19,23,27,31,35])
//   - out_topk_ids:      [n_toks, top_k] int32 exact target lm_head Top-K token IDs (top_k in 1..64; col 0 = exact argmax)
//   - out_topk_logits:   [n_toks, top_k] float32 exact target lm_head Top-K logits
//   - out_lse_f32:       [n_toks] float32 exact full-vocab log-sum-exp (optional, may be nullptr)
//   - out_unsafe_excess: [1] float32 total unsafe spline excess across this pass (optional, may be nullptr)
// Returns n_toks on success, < 0 on error.
int32_t strata_extract_dflash2_teacher(
    void*          handle,
    const int32_t* toks,
    int32_t        n_toks,
    int32_t        top_k,
    uint16_t*      out_taps_bf16,
    int32_t*       out_topk_ids,
    float*         out_topk_logits,
    float*         out_lse_f32,
    float*         out_unsafe_excess) {
#ifdef STRATA_GPU
  if (!handle || !toks || n_toks <= 0 || top_k < 1 || top_k > 64 ||
      !out_taps_bf16 || !out_topk_ids || !out_topk_logits) {
    return -1;
  }
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  if (!eng->cfg.use_cuda || !eng->df2.loaded || !eng->lm_head.ptr ||
      n_toks > eng->cfg.max_context || eng->cfg.vocab > 524288) {
    return -1;
  }

  eng->reset_state();
  const int32_t H      = eng->cfg.hidden;
  const int32_t V      = eng->cfg.vocab;
  const int32_t feat_w = eng->df2.cfg.n_extract * H;
  const int32_t max_chunk = std::max<int32_t>(16, std::min<int32_t>(eng->scratch_max_m, eng->prefill_chunk_m));
  const int32_t cap_need  = std::min<int32_t>(n_toks, max_chunk);
  if (!eng->df2.ensure_feat_cap(cap_need)) return -2;

  constexpr int32_t kMbCap = 32;
  float*    d_tmp_logits = nullptr;
  float*    d_part_vals  = nullptr;
  int32_t*  d_part_ids   = nullptr;
  float*    d_part_max   = nullptr;
  double*   d_part_sum   = nullptr;
  int32_t*  d_out_ids    = nullptr;
  float*    d_out_vals   = nullptr;
  float*    d_out_lse    = nullptr;
  uint16_t* d_taps_bf16  = nullptr;

  auto cleanup_tmp = [&]() {
    if (d_tmp_logits) cudaFree(d_tmp_logits);
    if (d_part_vals)  cudaFree(d_part_vals);
    if (d_part_ids)   cudaFree(d_part_ids);
    if (d_part_max)   cudaFree(d_part_max);
    if (d_part_sum)   cudaFree(d_part_sum);
    if (d_out_ids)    cudaFree(d_out_ids);
    if (d_out_vals)   cudaFree(d_out_vals);
    if (d_out_lse)    cudaFree(d_out_lse);
    if (d_taps_bf16)  cudaFree(d_taps_bf16);
  };

  if (cudaMalloc(&d_tmp_logits, static_cast<size_t>(kMbCap) * static_cast<size_t>(V) * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&d_part_vals,  static_cast<size_t>(kMbCap) * 256ULL * 16ULL * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&d_part_ids,   static_cast<size_t>(kMbCap) * 256ULL * 16ULL * sizeof(int32_t)) != cudaSuccess ||
      cudaMalloc(&d_part_max,   static_cast<size_t>(kMbCap) * 256ULL * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&d_part_sum,   static_cast<size_t>(kMbCap) * 256ULL * sizeof(double)) != cudaSuccess ||
      cudaMalloc(&d_out_ids,    static_cast<size_t>(kMbCap) * static_cast<size_t>(top_k) * sizeof(int32_t)) != cudaSuccess ||
      cudaMalloc(&d_out_vals,   static_cast<size_t>(kMbCap) * static_cast<size_t>(top_k) * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&d_out_lse,    static_cast<size_t>(kMbCap) * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&d_taps_bf16,  static_cast<size_t>(cap_need) * static_cast<size_t>(feat_w) * sizeof(uint16_t)) != cudaSuccess) {
    cleanup_tmp();
    return -3;
  }

  const bool prev_en = eng->df2.enabled;
  eng->df2.enabled = true;

  for (int32_t off = 0; off < n_toks; off += max_chunk) {
    const int32_t chunk = std::min<int32_t>(max_chunk, n_toks - off);
    (void)eng->cuda_prefill(toks + off, chunk, off, nullptr);

    const int64_t n_f = static_cast<int64_t>(chunk) * static_cast<int64_t>(feat_w);
    strata::k_f32_to_bf16<<<static_cast<unsigned>(((n_f >> 2) + 255) / 256), 256, 0, eng->stream>>>(
        eng->df2.d_feat_buf, reinterpret_cast<__nv_bfloat16*>(d_taps_bf16), n_f);
    CUDA_CHECK(cudaMemcpyAsync(
        out_taps_bf16 + static_cast<size_t>(off) * static_cast<size_t>(feat_w),
        d_taps_bf16, static_cast<size_t>(n_f) * sizeof(uint16_t),
        cudaMemcpyDeviceToHost, eng->stream));

    // Exact pre-lm_head collapse over all `chunk` rows in d_res_hc -> FP32 d_mixed[0..chunk-1, H]
    eng->launch_hc_mix_batch(eng->d_res_hc, eng->hc_head_norm, eng->hc_head_down, eng->hc_head_up, nullptr, chunk,
                             false, false, false, false, nullptr, false, true, false, nullptr,
                             nullptr, nullptr, nullptr, nullptr, nullptr, false, false, -1, false,
                             false, nullptr, nullptr, false, false, nullptr, false, false,
                             false, nullptr, eng->hc_head_up_soa_ptr);

    for (int32_t m0 = 0; m0 < chunk; m0 += kMbCap) {
      const int32_t mc = std::min<int32_t>(kMbCap, chunk - m0);
      const float* x_mb = eng->d_mixed + static_cast<size_t>(m0) * static_cast<size_t>(H);
      if (strata::qtype_supports_dp4a(eng->lm_head.qtype)) {
        eng->launch_quant_q8_1(x_mb, eng->q_mixed, H, mc);
      }
      strata::dispatch_gemm_q8_1_cuda(
          eng->lm_head, eng->q_mixed, x_mb, mc, d_tmp_logits, 1.0f, eng->stream,
          eng->cublas, nullptr, eng->d_fp16_x, false, strata::NVFP4Mat{}, eng->dense_nvfp4_mma_min_m);
      strata::k_w8c_topk_lse_stage1<<<dim3(256u, static_cast<unsigned>(mc)), 256, 0, eng->stream>>>(
          d_tmp_logits, mc, V, d_part_vals, d_part_ids, d_part_max, d_part_sum);
      strata::k_w8c_topk_lse_stage2<<<static_cast<unsigned>(mc), 256, 0, eng->stream>>>(
          d_part_vals, d_part_ids, d_part_max, d_part_sum, mc, top_k, d_out_vals, d_out_ids, d_out_lse);
      CUDA_CHECK(cudaStreamSynchronize(eng->stream));

      const size_t row_off = static_cast<size_t>(off + m0);
      CUDA_CHECK(cudaMemcpy(
          out_topk_ids + row_off * static_cast<size_t>(top_k),
          d_out_ids, static_cast<size_t>(mc) * static_cast<size_t>(top_k) * sizeof(int32_t),
          cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(
          out_topk_logits + row_off * static_cast<size_t>(top_k),
          d_out_vals, static_cast<size_t>(mc) * static_cast<size_t>(top_k) * sizeof(float),
          cudaMemcpyDeviceToHost));
      if (out_lse_f32 != nullptr) {
        CUDA_CHECK(cudaMemcpy(
            out_lse_f32 + row_off,
            d_out_lse, static_cast<size_t>(mc) * sizeof(float),
            cudaMemcpyDeviceToHost));
      }
    }
  }

  CUDA_CHECK(cudaStreamSynchronize(eng->stream));
  if (out_unsafe_excess != nullptr) {
    float ex_arr[strata::CH_COUNT]{};
    float tl_arr[strata::CH_COUNT]{};
    eng->fetch_telemetry(ex_arr, tl_arr);
    float sum_ex = 0.0f;
    for (int i = 0; i < strata::CH_COUNT; ++i) sum_ex += ex_arr[i];
    *out_unsafe_excess = sum_ex;
  }

  eng->df2.enabled = prev_en;
  cleanup_tmp();
  return n_toks;
#else
  (void)handle; (void)toks; (void)n_toks; (void)top_k;
  (void)out_taps_bf16; (void)out_topk_ids; (void)out_topk_logits;
  (void)out_lse_f32; (void)out_unsafe_excess;
  return -1;
#endif
}

// [W8-C] Export exact dequantized target tok_embd and/or lm_head [vocab, hidden] as BF16.
//        Supports Planar-P6 NVFP4, raw NVFP4, Q8_0, Q8_P, BF16, F16, F32.
//        Either pointer may be nullptr to skip exporting that matrix. Returns vocab on success.
int32_t strata_export_dflash2_shared_weights(
    void*     handle,
    uint16_t* out_tok_embd_bf16,
    uint16_t* out_lm_head_bf16) {
#ifdef STRATA_GPU
  if (!handle || (!out_tok_embd_bf16 && !out_lm_head_bf16)) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  if (!eng->cfg.use_cuda) return -1;

  auto export_mat = [&](const strata::RawMatrixDesc& m, uint16_t* dst_host) -> int32_t {
    if (!m.ptr || m.rows <= 0 || m.cols <= 0) return -2;
    if (m.qtype != strata::GGML_NVFP4 && m.qtype != strata::GGML_Q8_0 &&
        m.qtype != strata::GGML_Q8_P  && m.qtype != strata::GGML_BF16 &&
        m.qtype != strata::GGML_F16   && m.qtype != strata::GGML_F32) {
      return -3;
    }
    const int32_t chunk_r = 16384;
    uint16_t* d_tmp = nullptr;
    if (cudaMalloc(&d_tmp, static_cast<size_t>(chunk_r) * static_cast<size_t>(m.cols) * sizeof(uint16_t)) != cudaSuccess) {
      return -4;
    }
    for (int32_t r0 = 0; r0 < m.rows; r0 += chunk_r) {
      const int32_t rc = std::min<int32_t>(chunk_r, m.rows - r0);
      dim3 g(static_cast<unsigned>((m.cols + 255) / 256), static_cast<unsigned>(rc));
      strata::k_w8c_dequant_mat_bf16<<<g, 256, 0, eng->stream>>>(
          m.ptr, m.qtype, m.row_bytes, m.rows, m.cols,
          m.p6_dense_active, m.p6_dense_base_off, m.uniform_s2,
          r0, rc, d_tmp);
      CUDA_CHECK(cudaStreamSynchronize(eng->stream));
      CUDA_CHECK(cudaMemcpy(
          dst_host + static_cast<size_t>(r0) * static_cast<size_t>(m.cols),
          d_tmp, static_cast<size_t>(rc) * static_cast<size_t>(m.cols) * sizeof(uint16_t),
          cudaMemcpyDeviceToHost));
    }
    cudaFree(d_tmp);
    return m.rows;
  };

  int32_t ret_rows = eng->cfg.vocab;
  if (out_tok_embd_bf16 != nullptr) {
    const int32_t r = export_mat(eng->tok_embd, out_tok_embd_bf16);
    if (r < 0) return r;
    ret_rows = r;
  }
  if (out_lm_head_bf16 != nullptr) {
    const int32_t r = export_mat(eng->lm_head, out_lm_head_bf16);
    if (r < 0) return r;
    ret_rows = r;
  }
  return ret_rows;
#else
  (void)handle; (void)out_tok_embd_bf16; (void)out_lm_head_bf16;
  return -1;
#endif
}

// [W8-C] Parity verifier: prefills prompt_ids[0..prompt_len-1], populates DFlash2 KV cache,
//        runs one live C++ DFlash2 draft round, and exports chosen drafts + top-16 unary logits/IDs +
//        selector hidden projections + target taps for 1-to-1 PyTorch vs C++ parity verification!
// Returns effective anchor_tok (>= 0) on success, < 0 on error (-4 if non-W2 Planar-P6 lm_head).
int32_t strata_dflash2_debug_draft(
    void*          handle,
    const int32_t* prompt_ids,
    int32_t        prompt_len,
    int32_t        anchor_tok,
    int32_t        draft_k,
    int32_t        use_w2_shortlist,
    int32_t*       out_drafts,
    int32_t*       out_top_ids,
    float*         out_top_vals,
    float*         out_sel_hid,
    uint16_t*      out_taps_bf16) {
#ifdef STRATA_GPU
  if (!handle || !prompt_ids || prompt_len <= 0 || !out_drafts ||
      draft_k < 1 || draft_k >= strata::kDf2MaxBlock) {
    return -1;
  }
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  if (!eng->cfg.use_cuda || !eng->df2.loaded) return -1;

  const strata::RawMatrixDesc& full_df_lm =
      eng->lm_head_mtp_nvfp4.ptr ? eng->lm_head_mtp_nvfp4
      : (eng->df2.own_lm_nvfp4.ptr ? eng->df2.own_lm_nvfp4 : eng->lm_head);
  const bool use_w2 = (use_w2_shortlist != 0 &&
                       eng->lm_head_w2_draft.ptr != nullptr &&
                       eng->lm_head_w2_draft.cols == eng->cfg.hidden);
  if (!use_w2 && full_df_lm.qtype == strata::GGML_NVFP4 && full_df_lm.p6_dense_active != 0u) {
    fprintf(stderr, "[qwen] strata_dflash2_debug_draft: non-W2 full_df_lm has Planar-P6 active; set STRATA_NO_LM_P6=1 or pass use_w2_shortlist=1\n");
    return -4;
  }

  eng->reset_state();
  const int32_t H      = eng->cfg.hidden;
  const int32_t feat_w = eng->df2.cfg.n_extract * H;
  const int32_t max_chunk = std::max<int32_t>(16, std::min<int32_t>(eng->scratch_max_m, eng->prefill_chunk_m));
  const int32_t cap_need  = std::min<int32_t>(prompt_len, max_chunk);
  if (!eng->df2.ensure_feat_cap(cap_need)) return -2;

  const bool prev_en = eng->df2.enabled;
  eng->df2.enabled = true;

  uint16_t* d_taps_bf16 = nullptr;
  if (out_taps_bf16 != nullptr) {
    if (cudaMalloc(&d_taps_bf16, static_cast<size_t>(cap_need) * static_cast<size_t>(feat_w) * sizeof(uint16_t)) != cudaSuccess) {
      eng->df2.enabled = prev_en;
      return -3;
    }
  }

  int32_t prefill_next = 0;
  for (int32_t off = 0; off < prompt_len; off += max_chunk) {
    const int32_t chunk = std::min<int32_t>(max_chunk, prompt_len - off);
    prefill_next = eng->cuda_prefill(prompt_ids + off, chunk, off, nullptr);
    if (out_taps_bf16 != nullptr) {
      const int64_t n_f = static_cast<int64_t>(chunk) * static_cast<int64_t>(feat_w);
      strata::k_f32_to_bf16<<<static_cast<unsigned>(((n_f >> 2) + 255) / 256), 256, 0, eng->stream>>>(
          eng->df2.d_feat_buf, reinterpret_cast<__nv_bfloat16*>(d_taps_bf16), n_f);
      CUDA_CHECK(cudaStreamSynchronize(eng->stream));
      CUDA_CHECK(cudaMemcpy(
          out_taps_bf16 + static_cast<size_t>(off) * static_cast<size_t>(feat_w),
          d_taps_bf16, static_cast<size_t>(n_f) * sizeof(uint16_t),
          cudaMemcpyDeviceToHost));
    }
  }
  if (d_taps_bf16) cudaFree(d_taps_bf16);

  const int32_t eff_anchor = (anchor_tok >= 0) ? anchor_tok : prefill_next;
  if (use_w2) {
    const int32_t single_sid = strata::Qwen38Engine::kDf2SingleDynSlot;
    eng->df2_dyn_ctx_append_anchors_batch(1, &single_sid, &eff_anchor);
  }
  const strata::RawMatrixDesc& df_lm = use_w2 ? eng->lm_head_w2_draft : full_df_lm;
  const int32_t* df_vmap = use_w2 ? eng->d_lm_head_w2_vmap : nullptr;
  int32_t n_valid = draft_k;
  eng->df2.run_draft_round(
      eng->cublas, eff_anchor, prompt_len, draft_k, 0.0f,
      eng->tok_embd, df_lm, df_vmap, false,
      eng->cfg.is_neutr, eng->d_tbl, eng->d_excess, eng->d_tail, eng->stream,
      out_drafts, &n_valid, use_w2 ? &full_df_lm : nullptr);

  const bool do_w2_rescore = (use_w2 && eng->lm_head_w2_draft.qtype == strata::GGML_W2 &&
                              full_df_lm.ptr != nullptr && strata::df2_rescore_qtype_supported(full_df_lm.qtype));
  const int32_t stage2_k = do_w2_rescore
      ? std::max<int32_t>(eng->df2.cfg.selector_top_k, eng->df2.cfg.rescore_top_k)
      : eng->df2.cfg.selector_top_k;
  const int32_t copy_k = std::min<int32_t>(16, stage2_k);
  if (out_top_ids != nullptr || out_top_vals != nullptr) {
    std::vector<int32_t> h_ids(static_cast<size_t>(draft_k) * static_cast<size_t>(stage2_k));
    std::vector<float>   h_vals(static_cast<size_t>(draft_k) * static_cast<size_t>(stage2_k));
    CUDA_CHECK(cudaMemcpy(h_ids.data(),  eng->df2.d_top_ids,  h_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_vals.data(), eng->df2.d_top_vals, h_vals.size() * sizeof(float),  cudaMemcpyDeviceToHost));
    for (int32_t i = 0; i < draft_k; ++i) {
      for (int32_t c = 0; c < 16; ++c) {
        if (out_top_ids)  out_top_ids[i * 16 + c]  = (c < copy_k) ? h_ids[i * stage2_k + c]  : -1;
        if (out_top_vals) out_top_vals[i * 16 + c] = (c < copy_k) ? h_vals[i * stage2_k + c] : -1e30f;
      }
    }
  }
  if (out_sel_hid != nullptr) {
    CUDA_CHECK(cudaMemcpy(
        out_sel_hid, eng->df2.d_sel_hid,
        static_cast<size_t>(draft_k) * static_cast<size_t>(eng->df2.cfg.selector_rank) * sizeof(float),
        cudaMemcpyDeviceToHost));
  }

  eng->df2.enabled = prev_en;
  return eff_anchor;
#else
  (void)handle; (void)prompt_ids; (void)prompt_len; (void)anchor_tok; (void)draft_k;
  (void)use_w2_shortlist; (void)out_drafts; (void)out_top_ids; (void)out_top_vals;
  (void)out_sel_hid; (void)out_taps_bf16;
  return -1;
#endif
}

// [Galaxy G1.2] Runtime loader for SLMC01 certified lm_head skip sketch
int32_t strata_load_lm_cert_sketch(void* handle, const char* path) {
#ifdef STRATA_GPU
  if (!handle || !path || !path[0]) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  if (!eng->cfg.use_cuda) return -1;
  if (!eng->lm_cert_sketch.load(std::string(path))) return -2;
  if (eng->lm_cert_sketch.vocab != eng->cfg.vocab || eng->lm_cert_sketch.hidden != eng->cfg.hidden) {
    eng->lm_cert_sketch.destroy();
    return -3;
  }
  return 0;
#else
  (void)handle; (void)path;
  return -1;
#endif
}

// [Galaxy G1.2] Empirical live-engine benchmark & 0.0 KL verifier for certified exact lm_head skip.
// Prefills prompt_ids on the loaded Qwen4 engine, runs n_decode_steps real decode steps (with real
// DFlash2 draft seeds if df2 is loaded), times BOTH LmHeadCertSketch::dispatch_check_greedy and
// full NVFP4 lm_head on the identical pre-lm_head hidden state d_mixed, and verifies 0 mismatches.
int32_t strata_eval_lm_cert_skip_on_prompt(
    void* handle,
    const int32_t* prompt_ids,
    int32_t prompt_len,
    int32_t n_decode_steps,
    int32_t draft_k,
    int32_t max_cands,
    int32_t* out_total_rows,
    int32_t* out_direct_pass,
    int32_t* out_refine_pass,
    int32_t* out_exact_matches,
    double* out_avg_cands,
    double* out_cert_ms,
    double* out_full_ms) {
#ifdef STRATA_GPU
  if (!handle || !prompt_ids || prompt_len < 1 || n_decode_steps < 1) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  if (!eng->cfg.use_cuda || !eng->lm_cert_sketch.active || eng->lm_head.qtype != strata::GGML_NVFP4) return -2;

  strata::lm_cert::Nvfp4MatrixView lm_view{};
  lm_view.ptr               = eng->lm_head.ptr;
  lm_view.rows              = eng->lm_head.rows;
  lm_view.cols              = eng->lm_head.cols;
  lm_view.row_bytes         = eng->lm_head.row_bytes;
  lm_view.uniform_s2        = eng->lm_head.uniform_s2;
  lm_view.p6_dense_active   = eng->lm_head.p6_dense_active;
  lm_view.p6_dense_base_off = eng->lm_head.p6_dense_base_off;

  const int32_t eff_max_cands = (max_cands > 0 && max_cands <= eng->lm_cert_sketch.max_cands)
      ? max_cands : eng->lm_cert_sketch.max_cands;
  const int32_t eff_k = (draft_k >= 1 && draft_k < strata::kDf2MaxBlock) ? draft_k : 1;

  int32_t* d_seed = nullptr;
  if (cudaMalloc(&d_seed, sizeof(int32_t)) != cudaSuccess) return -3;
  cudaEvent_t ev0 = nullptr, ev1 = nullptr, ev2 = nullptr;
  cudaEventCreate(&ev0);
  cudaEventCreate(&ev1);
  cudaEventCreate(&ev2);

  eng->reset_state();
  const bool prev_df2 = eng->df2.enabled;
  if (eng->df2.loaded) eng->df2.enabled = true;

  const int32_t max_chunk = std::max<int32_t>(16, std::min<int32_t>(eng->scratch_max_m, eng->prefill_chunk_m));
  if (eng->df2.loaded) {
    eng->df2.ensure_feat_cap(std::min<int32_t>(prompt_len, max_chunk));
  }
  int32_t cur_tok = prompt_ids[prompt_len - 1];
  for (int32_t off = 0; off < prompt_len; off += max_chunk) {
    const int32_t chunk = std::min<int32_t>(max_chunk, prompt_len - off);
    cur_tok = eng->cuda_prefill(prompt_ids + off, chunk, off, nullptr);
  }
  int32_t pos = prompt_len;

  const strata::RawMatrixDesc& full_df_lm =
      eng->lm_head_mtp_nvfp4.ptr ? eng->lm_head_mtp_nvfp4
      : (eng->df2.own_lm_nvfp4.ptr ? eng->df2.own_lm_nvfp4 : eng->lm_head);
  const bool use_w2 = (eng->lm_head_w2_draft.ptr != nullptr && eng->lm_head_w2_draft.cols == eng->cfg.hidden);
  const strata::RawMatrixDesc& df_lm = use_w2 ? eng->lm_head_w2_draft : full_df_lm;
  const int32_t* df_vmap = use_w2 ? eng->d_lm_head_w2_vmap : nullptr;

  int32_t total_rows = 0, direct_pass = 0, refine_pass = 0, exact_matches = 0;
  int64_t sum_cands = 0;
  double tot_cert_ms = 0.0, tot_full_ms = 0.0;

  for (int32_t step = 0; step < n_decode_steps; ++step) {
    int32_t seed_tok = cur_tok;
    if (eng->df2.loaded && eng->df2.enabled) {
      int32_t drafts[strata::kDf2MaxBlock]{};
      int32_t n_valid = eff_k;
      const int32_t single_sid = strata::Qwen38Engine::kDf2SingleDynSlot;
      if (use_w2) eng->df2_dyn_ctx_append_anchors_batch(1, &single_sid, &cur_tok);
      eng->df2.run_draft_round(
          eng->cublas, cur_tok, pos, eff_k, 0.0f,
          eng->tok_embd, df_lm, df_vmap, false,
          eng->cfg.is_neutr, eng->d_tbl, eng->d_excess, eng->d_tail, eng->stream,
          drafts, &n_valid, use_w2 ? &full_df_lm : nullptr);
      if (n_valid >= 1 && drafts[0] >= 0 && drafts[0] < eng->cfg.vocab) {
        seed_tok = drafts[0];
      }
    }

    // Run real single-token target step -> populates exact pre-lm_head d_mixed & exact_tok
    const int32_t exact_tok = eng->cuda_step(cur_tok, pos, nullptr);

    CUDA_CHECK(cudaMemcpyAsync(d_seed, &seed_tok, sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
    CUDA_CHECK(cudaEventRecord(ev0, eng->stream));
    eng->lm_cert_sketch.dispatch_check_greedy<false>(
        lm_view, eng->d_mixed, 1, d_seed, 1, nullptr,
        nullptr, nullptr, nullptr, nullptr, eng->stream, 0, -1, eff_max_cands);
    CUDA_CHECK(cudaEventRecord(ev1, eng->stream));
    strata::dispatch_gemm_q8_1_cuda(
        eng->lm_head, strata::Q8_1Mat{}, eng->d_mixed, 1, eng->d_logits, 1.0f, eng->stream,
        eng->cublas, nullptr, eng->d_fp16_x, false, strata::NVFP4Mat{}, eng->dense_nvfp4_mma_min_m);
    CUDA_CHECK(cudaEventRecord(ev2, eng->stream));
    CUDA_CHECK(cudaStreamSynchronize(eng->stream));

    float cert_ms_step = 0.0f, full_ms_step = 0.0f;
    cudaEventElapsedTime(&cert_ms_step, ev0, ev1);
    cudaEventElapsedTime(&full_ms_step, ev1, ev2);
    tot_cert_ms += static_cast<double>(cert_ms_step);
    tot_full_ms += static_cast<double>(full_ms_step);

    int32_t h_pass = 0, h_nc = 0, h_arg = -1;
    CUDA_CHECK(cudaMemcpy(&h_pass, eng->lm_cert_sketch.d_cert_pass,  sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_nc,   eng->lm_cert_sketch.d_n_cands,    sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_arg,  eng->lm_cert_sketch.d_out_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost));

    ++total_rows;
    sum_cands += static_cast<int64_t>(h_nc);
    if (h_pass != 0) {
      if (h_nc == 0) ++direct_pass;
      else           ++refine_pass;
      if (h_arg == exact_tok) ++exact_matches;
    }
    cur_tok = exact_tok;
    ++pos;
  }

  eng->df2.enabled = prev_df2;
  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
  cudaEventDestroy(ev2);
  cudaFree(d_seed);

  if (out_total_rows)    *out_total_rows    = total_rows;
  if (out_direct_pass)   *out_direct_pass   = direct_pass;
  if (out_refine_pass)   *out_refine_pass   = refine_pass;
  if (out_exact_matches) *out_exact_matches = exact_matches;
  if (out_avg_cands)     *out_avg_cands     = (total_rows > 0) ? (static_cast<double>(sum_cands) / total_rows) : 0.0;
  if (out_cert_ms)       *out_cert_ms       = (total_rows > 0) ? (tot_cert_ms / total_rows) : 0.0;
  if (out_full_ms)       *out_full_ms       = (total_rows > 0) ? (tot_full_ms / total_rows) : 0.0;
  return 0;
#else
  (void)handle; (void)prompt_ids; (void)prompt_len; (void)n_decode_steps;
  (void)draft_k; (void)max_cands; (void)out_total_rows; (void)out_direct_pass;
  (void)out_refine_pass; (void)out_exact_matches; (void)out_avg_cands;
  (void)out_cert_ms; (void)out_full_ms;
  return -1;
#endif
}

// =============================================================================
// [Wave 11 / H4] GPU MoE Calibration Hessian Collector (X^T X for gate/up & down)
// =============================================================================
int32_t strata_collect_moe_hessians(
    void* handle,
    const int32_t* toks_flat,
    const int32_t* seq_offs,
    int32_t n_seqs,
    float* out_H_gu,
    float* out_H_dn) {
#if defined(__CUDACC__) && !defined(STRATA_HIP_AMD)
  if (!handle || !toks_flat || !seq_offs || n_seqs <= 0 || (!out_H_gu && !out_H_dn)) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  STRATA_SET_DEV(eng);
  if (!eng->cfg.use_cuda || !eng->cublas) return -1;
  const size_t n_gu = static_cast<size_t>(eng->cfg.n_layers) * eng->cfg.hidden * eng->cfg.hidden;
  const size_t n_dn = static_cast<size_t>(eng->cfg.n_layers) * eng->cfg.moe_inter * eng->cfg.moe_inter;
  float* d_gu = nullptr;
  float* d_dn = nullptr;
  if (out_H_gu && (cudaMalloc(&d_gu, n_gu * sizeof(float)) != cudaSuccess ||
                   cudaMemset(d_gu, 0, n_gu * sizeof(float)) != cudaSuccess)) {
    if (d_gu) cudaFree(d_gu);
    return -2;
  }
  if (out_H_dn && (cudaMalloc(&d_dn, n_dn * sizeof(float)) != cudaSuccess ||
                   cudaMemset(d_dn, 0, n_dn * sizeof(float)) != cudaSuccess)) {
    if (d_gu) cudaFree(d_gu);
    if (d_dn) cudaFree(d_dn);
    return -2;
  }
  const bool prev_v125 = eng->v125_fused_moe_nv;
  const uint64_t prev_skip_mask = eng->hd_sparsity.moe_skip_mask;
  eng->v125_fused_moe_nv = false;  // materialize contiguous SwiGLU acts in d_moe_act_f32
  eng->hd_sparsity.moe_skip_mask = 0ULL;
  eng->moe_hess_d_gu = d_gu;
  eng->moe_hess_d_dn = d_dn;
  cublasSetStream(eng->cublas, eng->stream);
  const int32_t max_chunk = std::max<int32_t>(16, std::min<int32_t>(eng->scratch_max_m, eng->prefill_chunk_m));
  int64_t tot_toks = 0;
  for (int32_t s = 0; s < n_seqs; ++s) {
    const int32_t beg = seq_offs[s];
    const int32_t end = seq_offs[s + 1];
    const int32_t len = end - beg;
    if (len <= 0 || len > eng->cfg.max_context) continue;
    eng->reset_state();
    for (int32_t off = 0; off < len; off += max_chunk) {
      const int32_t chunk = std::min<int32_t>(max_chunk, len - off);
      (void)eng->cuda_prefill(toks_flat + beg + off, chunk, off, nullptr);
    }
    tot_toks += len;
  }
  CUDA_CHECK(cudaStreamSynchronize(eng->stream));
  eng->moe_hess_d_gu = nullptr;
  eng->moe_hess_d_dn = nullptr;
  eng->v125_fused_moe_nv = prev_v125;
  eng->hd_sparsity.moe_skip_mask = prev_skip_mask;
  if (d_gu) {
    CUDA_CHECK(cudaMemcpy(out_H_gu, d_gu, n_gu * sizeof(float), cudaMemcpyDeviceToHost));
    cudaFree(d_gu);
  }
  if (d_dn) {
    CUDA_CHECK(cudaMemcpy(out_H_dn, d_dn, n_dn * sizeof(float), cudaMemcpyDeviceToHost));
    cudaFree(d_dn);
  }
  const float inv_t = (tot_toks > 0) ? static_cast<float>(1.0 / static_cast<double>(tot_toks)) : 1.0f;
  const float inv_e = (tot_toks > 0)
                          ? static_cast<float>(1.0 / static_cast<double>(tot_toks * std::max<int32_t>(1, eng->cfg.n_experts_used)))
                          : 1.0f;
  if (out_H_gu) {
    for (size_t i = 0; i < n_gu; ++i) out_H_gu[i] *= inv_t;
  }
  if (out_H_dn) {
    for (size_t i = 0; i < n_dn; ++i) out_H_dn[i] *= inv_e;
  }
  return static_cast<int32_t>(tot_toks);
#else
  (void)handle; (void)toks_flat; (void)seq_offs; (void)n_seqs; (void)out_H_gu; (void)out_H_dn;
  return -1;
#endif
}

// =============================================================================
// [Wave 11 / H5] Live Hyperdrive Telemetry C-ABI for `/health` (56-byte Zig ABI)
// =============================================================================

int32_t strata_get_hyperdrive_stats(void* handle, StrataHyperdriveCStats* out) {
  if (!handle || !out) return -1;
  std::memset(out, 0, sizeof(StrataHyperdriveCStats));
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  // [Q1] Defense-in-depth: NEVER call cudaMemcpyAsync/cudaStreamSynchronize(eng->stream) here
  // (HTTP /health worker threads may call this concurrently with active CUDA Graph capture).
  // Return the cached snapshot refreshed on the owning GPU scheduler thread outside capture.
  {
    std::lock_guard<std::mutex> lk(eng->hd_stats_mu);
    if (eng->cached_hd_stats_valid) {
      *out = eng->cached_hd_stats;
      return 0;
    }
  }
  out->avg_k_eff = static_cast<double>(std::max<int32_t>(1, eng->cfg.n_experts_used));
#ifdef STRATA_GPU
  out->lenient_eps        = eng->hd_spec_rt.cfg.is_lenient_active() ? eng->hd_spec_rt.cfg.lenient_eps : 0.0f;
  out->skipped_moe_layers = strata::hyperdrive::popcount_u64(eng->hd_sparsity.moe_skip_mask);
  out->shortlist_vocab    = eng->target_lm_shortlist.active ? eng->target_lm_shortlist.v_short : 0;
#endif
  out->pad0 = 0u;
  return 0;
}

// =============================================================================
// [Tier 2 Orbital C2C] Forced-Block Injection into Qwen 4 QSA (:8086 ONLY)
// =============================================================================

int32_t strata_qwen_orbital_init(
    void* handle,
    uint64_t tier_commit_hash,
    int32_t max_slots,
    int32_t max_forced,
    int32_t sink_blks,
    int32_t local_blks) {
  if (!handle) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  std::lock_guard<std::mutex> lk(eng->orbital_c2c.mu);
  // Fail-closed: reject :8085 lossless, STRATA_NO_HYPERDRIVE=1, TP/EP>1, CPU fallback.
  if (!eng->is_orbital_superluminal_allowed()) return -2;
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
  STRATA_SET_DEV(eng);
  if (max_slots <= 0) {
    max_slots = (eng->batch_pool_cap > 0)
                    ? std::min<int32_t>(eng->batch_pool_cap, strata::orbital_c2c::kMaxSlots)
                    : strata::orbital_c2c::kMaxSlots;
  }
  if (max_forced <= 0) max_forced = strata::orbital_c2c::kMaxOrbitalForced;
  if (sink_blks < 0)   sink_blks  = strata::orbital_c2c::kDefaultSinkBlks;
  if (local_blks < 0)  local_blks = strata::orbital_c2c::kDefaultLocalBlks;
  const bool was_armed = eng->orbital_c2c.armed.load(std::memory_order_acquire);
  if (was_armed && eng->stream) {
    (void)cudaStreamSynchronize(eng->stream);
  }
  const int32_t rc = eng->orbital_c2c.init(
      tier_commit_hash, max_slots, max_forced, sink_blks, local_blks);
  if (was_armed || rc == 0) invalidate_engine_graphs(eng);
  return rc;
#else
  (void)tier_commit_hash; (void)max_slots; (void)max_forced;
  (void)sink_blks; (void)local_blks;
  return -2;
#endif
}

void* strata_qwen_orbital_get_ring_ptr(void* handle, int32_t* out_max_slots) {
  if (out_max_slots) *out_max_slots = 0;
  if (!handle) return nullptr;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  std::lock_guard<std::mutex> lk(eng->orbital_c2c.mu);
  if (!eng->is_orbital_superluminal_allowed() ||
      !eng->orbital_c2c.armed.load(std::memory_order_acquire) ||
      eng->orbital_c2c.h_ring == nullptr ||
      eng->orbital_c2c.n_slots <= 0) {
    return nullptr;
  }
  if (out_max_slots) *out_max_slots = eng->orbital_c2c.n_slots;
  return static_cast<void*>(eng->orbital_c2c.h_ring);
}

int32_t strata_qwen_orbital_set_forced_blocks(
    void* handle,
    int32_t slot_id,
    uint64_t tier_commit_hash,
    const uint32_t* blk_ids,
    int32_t count,
    int32_t query_pos,
    uint32_t max_l1_blk_hint,
    uint32_t flags) {
  if (!handle) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  std::lock_guard<std::mutex> lk(eng->orbital_c2c.mu);
  if (!eng->is_orbital_superluminal_allowed() ||
      !eng->orbital_c2c.armed.load(std::memory_order_acquire)) return -2;
  if (eng->orbital_c2c.h_ring == nullptr) return -2;
  if (slot_id < 0 || slot_id >= eng->orbital_c2c.n_slots) return -3;
  if (tier_commit_hash == 0ULL || tier_commit_hash != eng->orbital_c2c.tier_commit_hash) return -3;
  if (count < 0 || count > eng->orbital_c2c.max_forced || count > strata::orbital_c2c::kMaxOrbitalForced) return -3;
  if (count > 0 && blk_ids == nullptr) return -3;
  const uint32_t seq = strata::orbital_c2c::host_publish_orbital_forced(
      &eng->orbital_c2c.h_ring[slot_id],
      slot_id,
      tier_commit_hash,
      blk_ids,
      static_cast<uint32_t>(count),
      query_pos,
      max_l1_blk_hint,
      flags,
      strata::orbital_c2c::kTierMagic);
  if (seq == 0u) return -4;

  // When TP/dist world_size > 1, mirror & verify the immutable 1664 B ORBS
  // snapshot across all rank slots in DistGroup under setup_mu without
  // blocking on an unmatched collective barrier.
  if (eng->dist_group && eng->dist_group->world_size > 1) {
    namespace otp = ::neutr::orbital_tp;
    static_assert(sizeof(strata::orbital_c2c::QwenOrbitalForcedBlocks) ==
                      sizeof(otp::OrbitalForcedFrame),
                  "QwenOrbitalForcedBlocks / OrbitalForcedFrame size mismatch");
    auto* dg = eng->dist_group.get();
    const int32_t ws = dg->world_size;
    if (ws > neutr_dist::kMaxWorldSize) {
      eng->orbital_c2c.clear_slot(slot_id);
      return -5;
    }
    const auto* r0_frame = reinterpret_cast<const otp::OrbitalForcedFrame*>(
        &eng->orbital_c2c.h_ring[slot_id]);
    otp::OrbitalStepSnapshot snap{};
    if (otp::snapshot_orbital_ring_entry(
            r0_frame, slot_id, tier_commit_hash, static_cast<uint64_t>(seq), &snap) !=
        otp::STATUS_OK) {
      {
        std::lock_guard<std::mutex> dg_lk(dg->setup_mu);
        for (int32_t r = 0; r < ws; ++r) {
          std::memset(&dg->orbital_rank_snaps[r], 0, sizeof(dg->orbital_rank_snaps[r]));
          dg->orbital_rank_valid[r] = 0u;
          dg->orbital_rank_seq_gens[r] = otp::kInvalidSeqGen;
          dg->orbital_rank_checksums[r] = otp::kInvalidChecksum;
          dg->orbital_rank_span_checksums[r] = otp::kInvalidSpanChecksum;
        }
      }
      eng->orbital_c2c.clear_slot(slot_id);
      return -5;
    }
    bool agree = false;
    {
      std::lock_guard<std::mutex> dg_lk(dg->setup_mu);
      bool all_ok = true;
      for (int32_t r = 0; r < ws; ++r) {
        dg->orbital_rank_snaps[r] = snap;
        const bool ok = otp::validate_broadcast_snapshot(
            dg->orbital_rank_snaps[r], slot_id, tier_commit_hash, static_cast<uint64_t>(seq));
        if (!ok) all_ok = false;
        dg->orbital_rank_valid[r] = ok ? 1u : 0u;
        dg->orbital_rank_seq_gens[r] =
            ok ? dg->orbital_rank_snaps[r].rank0_seq_gen : otp::kInvalidSeqGen;
        dg->orbital_rank_checksums[r] =
            ok ? dg->orbital_rank_snaps[r].frame.checksum_xor : otp::kInvalidChecksum;
        dg->orbital_rank_span_checksums[r] =
            ok ? dg->orbital_rank_snaps[r].span_checksum_xor : otp::kInvalidSpanChecksum;
      }
      agree = all_ok && otp::verify_rank_agreement(
          dg->orbital_rank_seq_gens, dg->orbital_rank_checksums,
          dg->orbital_rank_span_checksums, ws);
      if (!agree) {
        for (int32_t r = 0; r < ws; ++r) {
          std::memset(&dg->orbital_rank_snaps[r], 0, sizeof(dg->orbital_rank_snaps[r]));
          dg->orbital_rank_valid[r] = 0u;
          dg->orbital_rank_seq_gens[r] = otp::kInvalidSeqGen;
          dg->orbital_rank_checksums[r] = otp::kInvalidChecksum;
          dg->orbital_rank_span_checksums[r] = otp::kInvalidSpanChecksum;
        }
      }
    }
    if (!agree) {
      eng->orbital_c2c.clear_slot(slot_id);
      return -5;
    }
  }
  return 0;
}

int32_t strata_qwen_orbital_clear_slot(void* handle, int32_t slot_id) {
  if (!handle) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  std::lock_guard<std::mutex> lk(eng->orbital_c2c.mu);
  if (!eng->orbital_c2c.armed.load(std::memory_order_acquire) ||
      eng->orbital_c2c.h_ring == nullptr) return 0;
  if (slot_id < 0 || slot_id >= eng->orbital_c2c.n_slots) return -3;
  eng->orbital_c2c.clear_slot(slot_id);
  return 0;
}

int32_t strata_qwen_orbital_get_stats(void* handle, StrataQwenOrbitalStats* out_stats) {
  if (!handle || !out_stats) return -1;
  std::memset(out_stats, 0, sizeof(StrataQwenOrbitalStats));
  out_stats->qsa_blk_tokens = strata::orbital_c2c::kQsaBlkTokens;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  std::lock_guard<std::mutex> lk(eng->orbital_c2c.mu);
  if (!eng->orbital_c2c.armed.load(std::memory_order_acquire)) return 0;
  out_stats->enabled                       = 1;
  out_stats->tier_commit_hash              = eng->orbital_c2c.tier_commit_hash;
  out_stats->tier_magic                    = strata::orbital_c2c::kTierMagic;
  out_stats->max_slots                     = eng->orbital_c2c.n_slots;
  out_stats->max_forced                    = eng->orbital_c2c.max_forced;
  // [Q2] Read cached snapshot refreshed on the GPU scheduler thread outside capture (zero TOCTOU / stream sync).
  out_stats->orbital_blocks_injected_total = eng->orbital_c2c.cached_tel.injected_total;
  out_stats->orbital_calls_total           = eng->orbital_c2c.cached_tel.calls_total;
  out_stats->orbital_evictions_total       = eng->orbital_c2c.cached_tel.evictions_total;
  out_stats->orbital_rejects_total         = eng->orbital_c2c.cached_tel.rejects_total;
  out_stats->last_status                   = eng->orbital_c2c.cached_tel.last_status;
  return 0;
}

int32_t strata_qwen_orbital_disable(void* handle) {
  if (!handle) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  std::lock_guard<std::mutex> lk(eng->orbital_c2c.mu);
#ifdef STRATA_GPU
  STRATA_SET_DEV(eng);
  const bool was_armed = eng->orbital_c2c.armed.load(std::memory_order_acquire);
  if (was_armed && eng->stream) {
    (void)cudaStreamSynchronize(eng->stream);
  }
  eng->orbital_c2c.clear_all_slots();
  eng->orbital_c2c.destroy();
  if (was_armed) invalidate_engine_graphs(eng);
#else
  eng->orbital_c2c.destroy();
#endif
  return 0;
}

// =============================================================================
// Zero-Recapture VMM GPU Sleep & Wake + Full-Prompt-Hit Zero-Layer Resume
// =============================================================================

int32_t strata_sleep(void* handle, int32_t level) {
  if (!handle || level != 1) {
    if (handle && level == 2) {
      fprintf(stderr,
              "[neutr] Qwen sleep level=2 (weight discard without host backup) is not supported until disk reload on wake is implemented; use level=1\n");
    }
    return -1;
  }
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  if (eng->sleep_level != 0) return 0;
#ifdef STRATA_GPU
  if (eng->cfg.use_cuda) {
    STRATA_SET_DEV(eng);
    CUDA_CHECK(cudaDeviceSynchronize());
    eng->batch_async_tail_pending = false;

    // 1. Release all VMM KV / MTP-KV / QSA / loop-pass physical pages (keep_pages = 0)
    //    while keeping every reserved va_base & captured CUDA/HIP Graph intact!
    eng->release_all_vmm_kv_for_sleep();

    // 2. Release physical backing of read-only VMM weight slabs (keeping VA intact!)
    //    Level 1 preserves host RAM backup (for fast wake); Level 2 discards (for weight reload).
    const bool exp_preserve_l1 = (eng->cfg.exec_mode == 0);
    bool bb_slept = false, exp_slept = false, mtp_slept = false;
    if (eng->vmm_backbone_slab && eng->vmm_backbone_slab->active()) {
      if (!eng->vmm_backbone_slab->sleep(level, true)) return -2;
      bb_slept = true;
    }
    if (eng->vmm_experts_slab && eng->vmm_experts_slab->active()) {
      if (!eng->vmm_experts_slab->sleep(level, exp_preserve_l1)) {
        if (bb_slept) (void)eng->vmm_backbone_slab->wake(eng->stream, false);
        return -2;
      }
      exp_slept = true;
    }
    if (eng->vmm_mtp_weights_slab && eng->vmm_mtp_weights_slab->active()) {
      if (!eng->vmm_mtp_weights_slab->sleep(level, true)) {
        if (exp_slept) (void)eng->vmm_experts_slab->wake(eng->stream, false);
        if (bb_slept) (void)eng->vmm_backbone_slab->wake(eng->stream, false);
        return -2;
      }
      mtp_slept = true;
    }
    (void)mtp_slept;

    // In tiered-cache mode (exec_mode == 1), cold host arena still owns expert weights; reset cache directory.
    if (eng->cfg.exec_mode != 0) {
      for (auto& ec : eng->expert_caches) ec.reset();
    }
    eng->df2.kv_len = 0;
    std::fill(eng->df2.slot_kv_len.begin(), eng->df2.slot_kv_len.end(), -1);
    eng->reset_l2_pin_cache();
  }
#endif
  eng->cur_pos = 0;
  eng->mtp_kv_len = 0;
  eng->tok_hist.clear();
  eng->mtp_tok_hist.clear();
  eng->suffix_cache.clear_all();
  eng->single_last_argmax_tok = -1;
  eng->single_last_res_hc_valid = false;
  std::fill(eng->slot_mtp_kv_len.begin(), eng->slot_mtp_kv_len.end(), -1);
  for (auto& sh : eng->slot_tok_hists) sh.clear();
  for (auto& sc : eng->slot_suffix_caches) sc.clear_all();
  for (int32_t s = 0; s < static_cast<int32_t>(eng->slot_shadow_drafters.size()); ++s) eng->shadow_reset_slot(s);
  for (int32_t s = 0; s < strata::kMaxBatchSlots; ++s) eng->slot_exp_race_seed[s] = 0ULL;
  eng->sleep_level = level;
  return 0;
}

int32_t strata_wake_up(void* handle) {
  if (!handle) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  if (eng->sleep_level == 0) return 0;
#ifdef STRATA_GPU
  if (eng->cfg.use_cuda) {
    STRATA_SET_DEV(eng);
    if (eng->vmm_backbone_slab && eng->vmm_backbone_slab->active()) {
      if (!eng->vmm_backbone_slab->wake(eng->stream, false)) return -2;
    }
    if (eng->vmm_experts_slab && eng->vmm_experts_slab->active()) {
      if (!eng->vmm_experts_slab->wake(eng->stream, false)) return -2;
    }
    if (eng->vmm_mtp_weights_slab && eng->vmm_mtp_weights_slab->active()) {
      if (!eng->vmm_mtp_weights_slab->wake(eng->stream, false)) return -2;
    }
#ifdef STRATA_HIP_AMD
    CUDA_CHECK(cudaDeviceSynchronize());
#endif
  }
#endif
  eng->sleep_level = 0;
  return 0;
}

int32_t strata_is_sleeping(void* handle) {
  if (!handle) return -1;
  return static_cast<strata::Qwen38Engine*>(handle)->sleep_level;
}

int32_t strata_resume_lm_head(void* handle, float* out_last_logits) {
  if (!handle) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  if (eng->sleep_level != 0) return -1;
  STRATA_SET_DEV(eng);
#ifdef STRATA_GPU
  if (eng->cfg.use_cuda) return eng->cuda_resume_lm_head(out_last_logits);
#endif
  return eng->cpu_resume_lm_head(out_last_logits);
}

int32_t strata_get_cached_argmax(void* handle) {
  if (!handle) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  if (eng->sleep_level != 0 || !eng->single_last_res_hc_valid) return -1;
  return eng->single_last_argmax_tok;
}

// =============================================================================
// Lossless KV + GDN Codec & Async Grammar Mailbox C-ABI Implementations
// =============================================================================

static_assert(sizeof(StrataKvCodecStats) == 80, "StrataKvCodecStats must be 80 bytes");
static_assert(sizeof(StrataAsyncGrammarStats) == 64, "StrataAsyncGrammarStats must be 64 bytes");
static_assert(sizeof(StrataKvCodecStats) == sizeof(neutr_kv_codec::CodecStats),
              "StrataKvCodecStats must match neutr_kv_codec::CodecStats");
static_assert(sizeof(StrataAsyncGrammarStats) == sizeof(neutr_grammar::NeutrGmStatsPod),
              "StrataAsyncGrammarStats must match neutr_grammar::NeutrGmStatsPod");

int32_t strata_set_kv_codec_mode(void* handle, int32_t mode, int32_t codec_sms) {
  if (!handle || mode < 0 || mode > 2) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  const int32_t eff_sms = (codec_sms > 0)
      ? std::min<int32_t>(codec_sms, 256)
      : eng->engine_cfg.kv_codec_sms;
  if (mode == 0) {
    eng->kv_codec.destroy();
    return 0;
  }
  auto cm = neutr_kv_codec::mode_from_int(mode);
  int32_t dev_id = 0;
#ifdef STRATA_GPU
  if (eng->cfg.use_cuda) {
    STRATA_SET_DEV(eng);
    dev_id = (eng->dist_device_id >= 0) ? eng->dist_device_id : 0;
    (void)cudaGetDevice(&dev_id);
  } else if (cm == neutr_kv_codec::CodecMode::GPU) {
    cm = neutr_kv_codec::CodecMode::CPU;
  }
#else
  if (cm == neutr_kv_codec::CodecMode::GPU) {
    cm = neutr_kv_codec::CodecMode::CPU;
  }
#endif
  const int32_t rc = eng->kv_codec.configure(
      cm, eng->engine_cfg.kv_codec_green_ctx, eff_sms, dev_id);
  if (rc != neutr_kv_codec::kOk && cm == neutr_kv_codec::CodecMode::GPU) {
    return (eng->kv_codec.configure(neutr_kv_codec::CodecMode::CPU, false, eff_sms, dev_id) == neutr_kv_codec::kOk)
        ? 0 : -2;
  }
  return (rc == neutr_kv_codec::kOk) ? 0 : -2;
}

int32_t strata_get_kv_codec_stats(void* handle, StrataKvCodecStats* out_stats) {
  if (!handle || !out_stats) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  const neutr_kv_codec::CodecStats st = eng->kv_codec.stats();
  memcpy(out_stats, &st, sizeof(StrataKvCodecStats));
  return 0;
}

void* strata_get_grammar_mailbox_ptr(void* handle, uint64_t* out_bytes) {
  if (out_bytes) *out_bytes = 0ULL;
  if (!handle) return nullptr;
#ifdef STRATA_GPU
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  if (!eng->cfg.use_cuda) return nullptr;
  STRATA_SET_DEV(eng);
  if (!eng->ensure_gm_initialized()) return nullptr;
  if (out_bytes) *out_bytes = static_cast<uint64_t>(eng->gm_rt.total_bytes());
  return eng->gm_rt.arena_host_ptr();
#else
  (void)handle;
  return nullptr;
#endif
}

int32_t strata_slot_set_async_grammar(void* handle, int32_t slot_id, uint64_t generation, int32_t enable) {
  if (!handle || slot_id < 0 || slot_id >= strata::kMaxBatchSlots) return -1;
#ifdef STRATA_GPU
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  if (!eng->cfg.use_cuda) return -1;
  STRATA_SET_DEV(eng);
  const bool now_active = (enable != 0);
  if (now_active && !eng->ensure_gm_initialized()) return -2;
  std::lock_guard<std::mutex> lk(eng->gm_mu);
  const bool was_active = (eng->slot_async_gram_active[slot_id] != 0u);
  const uint64_t prev_gen = eng->slot_async_gram_gen[slot_id];
  if (now_active && !was_active) {
    eng->slot_async_gram_active[slot_id] = 1u;
    eng->async_gram_active_count += 1;
  } else if (!now_active && was_active) {
    eng->slot_async_gram_active[slot_id] = 0u;
    if (eng->async_gram_active_count > 0) eng->async_gram_active_count -= 1;
  }
  eng->slot_async_gram_gen[slot_id] = now_active ? generation : 0ULL;
  if (eng->gm_rt.initialized && eng->stream != nullptr) {
    if (!eng->gm_rt.set_slot_state(slot_id, now_active ? generation : 0ULL, now_active, eng->stream)) {
      return -3;
    }
    if (!now_active || !was_active || generation != prev_gen) {
      if (!eng->gm_rt.clear_slot_carryover(slot_id, eng->stream)) return -4;
    }
  }
  return 0;
#else
  (void)handle; (void)slot_id; (void)generation; (void)enable;
  return -1;
#endif
}

int32_t strata_slot_clear_async_grammar_carryover(void* handle, int32_t slot_id) {
  if (!handle || slot_id < 0 || slot_id >= strata::kMaxBatchSlots) return -1;
#ifdef STRATA_GPU
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  if (!eng->cfg.use_cuda) return 0;
  STRATA_SET_DEV(eng);
  std::lock_guard<std::mutex> lk(eng->gm_mu);
  if (eng->gm_rt.initialized && eng->stream != nullptr) {
    if (!eng->gm_rt.clear_slot_carryover(slot_id, eng->stream)) return -2;
  }
  return 0;
#else
  (void)handle; (void)slot_id;
  return 0;
#endif
}

int32_t strata_get_grammar_mailbox_stats(void* handle, StrataAsyncGrammarStats* out_stats) {
  if (!handle || !out_stats) return -1;
  auto* eng = static_cast<strata::Qwen38Engine*>(handle);
  memset(out_stats, 0, sizeof(StrataAsyncGrammarStats));
  std::lock_guard<std::mutex> lk(eng->gm_mu);
  const int32_t act = eng->async_gram_active_count;
#ifdef STRATA_GPU
  neutr_grammar::NeutrGmStatsPod pod{};
  eng->gm_rt.read_stats(&pod, act);
  memcpy(out_stats, &pod, sizeof(StrataAsyncGrammarStats));
#else
  out_stats->active_slots = act;
#endif
  return 0;
}

// [end namespace strata::cabi_impl] }  // extern "C"
}  // namespace cabi_impl
}  // namespace strata
#endif  // QWEN_FLASH_SEC_RUNTIME_CABI_BLOCK4
