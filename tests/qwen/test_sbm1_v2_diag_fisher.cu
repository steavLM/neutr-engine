// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Lightweight GB10 GPU Round-Trip Test for SBM1 v1/v2 + Lane 6 Winning diag_fisher Schedule
//   - Peak VRAM < 250 MiB, runtime < 10s (safe alongside live servers).
//   - Verifies:
//       1. SBM1 v1 (uniform r=64) backward-compatible load + bit-for-bit baseline parity.
//       2. SBM1 v2 (40-layer diag_fisher variable-rank profile: L0-11 high, L28-39=32)
//          exact 0 B payload diff vs v1, Planar-S8/P6 GPU execution across all 40 layers
//          (M=1 and M=4) with max_abs_err < 1e-4 vs CPU FP32 ref, 0 illegal accesses,
//          and exact pass == 0 bypass (0.0 diff).
//       3. Fail-closed rejection of non-multiple-of-32 ranks, zero/oversized ranks,
//          corrupted per-layer offsets/strides, and unsupported versions.
//
// Build on Spark (GB10 sm_121a):
//   /usr/local/cuda/bin/nvcc -O3 -std=c++17 \
//     -gencode=arch=compute_121a,code=sm_121a -DSTRATA_HAS_BLACKWELL_FP4=1 \
//     -I. \
//     test_sbm1_v2_diag_fisher.cu -o /tmp/sbm1v2_build/test_sbm1_v2_diag_fisher

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

#include "strata_shared_basis_moe.cuh"

using namespace strata::sbm;

#define CHECK_CUDA(x)                                                               \
  do {                                                                              \
    cudaError_t err__ = (x);                                                        \
    if (err__ != cudaSuccess) {                                                     \
      fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                 \
              cudaGetErrorString(err__));                                           \
      std::exit(1);                                                                 \
    }                                                                               \
  } while (0)

// Exact Lane 6 winning diag_fisher (kl_single) 40-layer rank schedule (rank_schedules.json)
static constexpr int32_t kNumLayers = 40;
static constexpr uint16_t kDiagFisherRGu[kNumLayers] = {
    256, 192, 32, 224, 64, 32, 224, 128, 64, 32, 32, 32,
    32,  64,  96, 64,  32, 192, 32, 32,
    64,  32,  32, 32,  32, 64,  32, 32,
    32,  32,  32, 32,  32, 32,  32, 32, 32, 32, 32, 32,
};
static constexpr uint16_t kDiagFisherRDn[kNumLayers] = {
    224, 32, 32, 160, 32, 64,  192, 160, 96, 32, 32, 32,
    32,  96, 160, 128, 32, 160, 32,  32,
    64,  32, 32,  64,  32, 128, 32,  32,
    32,  32, 32,  32,  32, 32,  32,  32, 32, 32, 32, 32,
};

static inline uint64_t splitmix64(uint64_t& x) {
  uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static inline float det_randf(uint64_t& st, float scale = 1.0f) {
  const uint32_t u = static_cast<uint32_t>(splitmix64(st) >> 40);
  return (static_cast<float>(u) / 8388608.0f - 1.0f) * scale;
}

static void fill_synthetic_p6(
    std::vector<uint8_t>& buf, size_t offset, int32_t rows, int32_t cols,
    uint64_t& rng, float& out_s2, uint8_t& out_bo) {
  const int q_rb  = cols >> 1;
  const int s6_rb = sbm_p6_s6_row_bytes(cols);
  const int nb16  = cols >> 4;
  out_s2 = 0.0009f + 0.0002f * std::fabs(det_randf(rng, 1.0f));
  out_bo = 48u;
  uint8_t* qp = buf.data() + offset;
  uint8_t* sp = qp + static_cast<size_t>(rows) * q_rb;
  for (int r = 0; r < rows; ++r) {
    uint8_t* qr = qp + static_cast<size_t>(r) * q_rb;
    for (int i = 0; i < q_rb; ++i) qr[i] = static_cast<uint8_t>(splitmix64(rng) & 0xFFu);
    uint8_t* sr = sp + static_cast<size_t>(r) * s6_rb;
    for (int g = 0; g < (nb16 >> 2); ++g) {
      const uint32_t c0 = static_cast<uint32_t>(splitmix64(rng) & 31u);
      const uint32_t c1 = static_cast<uint32_t>(splitmix64(rng) & 31u);
      const uint32_t c2 = static_cast<uint32_t>(splitmix64(rng) & 31u);
      const uint32_t c3 = static_cast<uint32_t>(splitmix64(rng) & 31u);
      const uint32_t w24 = c0 | (c1 << 6) | (c2 << 12) | (c3 << 18);
      sr[3 * g + 0] = static_cast<uint8_t>(w24 & 0xFFu);
      sr[3 * g + 1] = static_cast<uint8_t>((w24 >> 8) & 0xFFu);
      sr[3 * g + 2] = static_cast<uint8_t>((w24 >> 16) & 0xFFu);
    }
  }
}

static void fill_synthetic_s8(
    std::vector<uint8_t>& buf, size_t offset, int32_t rows, int32_t cols,
    uint64_t& rng, float& out_s2) {
  const int q_rb  = cols >> 1;
  const int s8_rb = cols >> 4;
  out_s2 = 0.0009f + 0.0002f * std::fabs(det_randf(rng, 1.0f));
  uint8_t* qp = buf.data() + offset;
  uint8_t* sp = qp + static_cast<size_t>(rows) * q_rb;
  for (int r = 0; r < rows; ++r) {
    uint8_t* qr = qp + static_cast<size_t>(r) * q_rb;
    for (int i = 0; i < q_rb; ++i) qr[i] = static_cast<uint8_t>(splitmix64(rng) & 0xFFu);
    uint8_t* sr = sp + static_cast<size_t>(r) * s8_rb;
    for (int b = 0; b < s8_rb; ++b) sr[b] = static_cast<uint8_t>(48u + (splitmix64(rng) & 31u));
  }
}

static bool write_synthetic_sbm1_file(
    const std::string& path,
    uint32_t version,
    int32_t n_layers,
    int32_t H,
    int32_t I,
    int32_t E,
    const uint16_t* r_gu_arr,
    const uint16_t* r_dn_arr,
    uint64_t seed) {
  std::vector<Sbm1LayerEntry> entries(static_cast<size_t>(n_layers));
  uint64_t running_off = 0ULL;
  uint32_t max_r_gu = 0u, max_r_dn = 0u;
  for (int il = 0; il < n_layers; ++il) {
    const int32_t rg = r_gu_arr[il];
    const int32_t rd = r_dn_arr[il];
    max_r_gu = std::max<uint32_t>(max_r_gu, static_cast<uint32_t>(rg));
    max_r_dn = std::max<uint32_t>(max_r_dn, static_cast<uint32_t>(rd));
    const Sbm1LayerLayout lo = sbm1_calc_layer_layout(H, I, E, rg, rd);
    Sbm1LayerEntry& ent = entries[static_cast<size_t>(il)];
    std::memset(&ent, 0, sizeof(ent));
    ent.off_w_gu_base = running_off;
    ent.off_w_dn_base = ent.off_w_gu_base + lo.w_gu_base_bytes;
    ent.off_v_gu      = ent.off_w_dn_base + lo.w_dn_base_bytes;
    ent.off_u_gu      = ent.off_v_gu + static_cast<uint64_t>(E) * lo.stride_v_gu;
    ent.off_v_dn      = ent.off_u_gu + static_cast<uint64_t>(E) * lo.stride_u_gu;
    ent.off_u_dn      = ent.off_v_dn + static_cast<uint64_t>(E) * lo.stride_v_dn;
    ent.off_scales    = ent.off_u_dn + static_cast<uint64_t>(E) * lo.stride_u_dn;
    ent.layer_bytes   = lo.layer_bytes;
    ent.stride_v_gu   = lo.stride_v_gu;
    ent.stride_u_gu   = lo.stride_u_gu;
    ent.stride_v_dn   = lo.stride_v_dn;
    ent.stride_u_dn   = lo.stride_u_dn;
    running_off += lo.layer_bytes;
  }

  const uint64_t hdr_bytes = (version == kSbm1Version) ? sizeof(Sbm1Header) : sizeof(Sbm1HeaderV2);
  const uint64_t payload_off = sbm_align64(hdr_bytes + static_cast<uint64_t>(n_layers) * sizeof(Sbm1LayerEntry));

  FILE* fp = std::fopen(path.c_str(), "wb");
  if (!fp) return false;
  std::vector<uint8_t> zeros(static_cast<size_t>(payload_off), 0u);
  if (std::fwrite(zeros.data(), 1, zeros.size(), fp) != zeros.size()) { std::fclose(fp); return false; }

  uint64_t rng = seed;
  for (int il = 0; il < n_layers; ++il) {
    Sbm1LayerEntry& ent = entries[static_cast<size_t>(il)];
    const int32_t rg = r_gu_arr[il];
    const int32_t rd = r_dn_arr[il];
    std::vector<uint8_t> lbuf(static_cast<size_t>(ent.layer_bytes), 0u);
    const uint64_t b0 = ent.off_w_gu_base;

    fill_synthetic_p6(lbuf, static_cast<size_t>(ent.off_w_gu_base - b0), 2 * I, H, rng, ent.s2_w_gu_base, ent.bo_w_gu_base);
    fill_synthetic_p6(lbuf, static_cast<size_t>(ent.off_w_dn_base - b0), H, I, rng, ent.s2_w_dn_base, ent.bo_w_dn_base);

    uint8_t* sc_ptr = lbuf.data() + static_cast<size_t>(ent.off_scales - b0);
    float*   s2_vgu = reinterpret_cast<float*>(sc_ptr + 0ULL * E * 4);
    float*   s2_ugu = reinterpret_cast<float*>(sc_ptr + 1ULL * E * 4);
    float*   s2_vdn = reinterpret_cast<float*>(sc_ptr + 2ULL * E * 4);
    float*   s2_udn = reinterpret_cast<float*>(sc_ptr + 3ULL * E * 4);
    float*   a_gu   = reinterpret_cast<float*>(sc_ptr + 4ULL * E * 4);
    float*   a_dn   = reinterpret_cast<float*>(sc_ptr + 5ULL * E * 4);
    uint8_t* bo_vgu = sc_ptr + 6ULL * E * 4;
    uint8_t* bo_vdn = sc_ptr + 6ULL * E * 4 + E;

    for (int e = 0; e < E; ++e) {
      fill_synthetic_p6(lbuf, static_cast<size_t>(ent.off_v_gu - b0) + static_cast<size_t>(e) * ent.stride_v_gu, rg, H, rng, s2_vgu[e], bo_vgu[e]);
      fill_synthetic_s8(lbuf, static_cast<size_t>(ent.off_u_gu - b0) + static_cast<size_t>(e) * ent.stride_u_gu, 2 * I, rg, rng, s2_ugu[e]);
      fill_synthetic_p6(lbuf, static_cast<size_t>(ent.off_v_dn - b0) + static_cast<size_t>(e) * ent.stride_v_dn, rd, I, rng, s2_vdn[e], bo_vdn[e]);
      fill_synthetic_s8(lbuf, static_cast<size_t>(ent.off_u_dn - b0) + static_cast<size_t>(e) * ent.stride_u_dn, H, rd, rng, s2_udn[e]);
      a_gu[e] = 0.7f + det_randf(rng, 0.3f);
      a_dn[e] = 0.7f + det_randf(rng, 0.3f);
    }
    if (std::fwrite(lbuf.data(), 1, lbuf.size(), fp) != lbuf.size()) { std::fclose(fp); return false; }
  }

  Sbm1HeaderV2 h2{};
  std::memcpy(h2.base.magic, kSbm1Magic, 4);
  h2.base.version = version;
  h2.base.n_layers = static_cast<uint32_t>(n_layers);
  h2.base.hidden = static_cast<uint32_t>(H);
  h2.base.moe_inter = static_cast<uint32_t>(I);
  h2.base.n_experts = static_cast<uint32_t>(E);
  h2.base.rank_gu = max_r_gu;
  h2.base.rank_dn = max_r_dn;
  h2.base.flags = kSbm1FlagHasAlpha | kSbm1FlagFisherSvd | ((version == kSbm1VersionV2) ? kSbm1FlagVarRankV2 : 0u);
  h2.base.base_qtype = kSbm1BaseQtypeP6;
  h2.base.uv_qtype = kSbm1UvQtypeP6S8;
  h2.base.total_payload_bytes = running_off;
  for (int il = 0; il < n_layers; ++il) {
    h2.rank_gu_per_layer[il] = r_gu_arr[il];
    h2.rank_dn_per_layer[il] = r_dn_arr[il];
  }

  std::rewind(fp);
  if (version == kSbm1Version) {
    if (std::fwrite(&h2.base, 1, sizeof(Sbm1Header), fp) != sizeof(Sbm1Header)) { std::fclose(fp); return false; }
  } else {
    if (std::fwrite(&h2, 1, sizeof(Sbm1HeaderV2), fp) != sizeof(Sbm1HeaderV2)) { std::fclose(fp); return false; }
  }
  if (std::fwrite(entries.data(), sizeof(Sbm1LayerEntry), entries.size(), fp) != entries.size()) {
    std::fclose(fp);
    return false;
  }
  std::fclose(fp);
  return true;
}

static void build_routing(
    int32_t M, int32_t K, int32_t E, uint64_t seed,
    std::vector<int32_t>& ids, std::vector<float>& weights) {
  ids.resize(static_cast<size_t>(M) * K);
  weights.resize(static_cast<size_t>(M) * K);
  uint64_t rng = seed;
  for (int m = 0; m < M; ++m) {
    std::vector<int32_t> perm(E);
    for (int e = 0; e < E; ++e) perm[e] = e;
    for (int i = E - 1; i > 0; --i) {
      const int j = static_cast<int>(splitmix64(rng) % static_cast<uint64_t>(i + 1));
      std::swap(perm[i], perm[j]);
    }
    float wsum = 0.0f;
    for (int k = 0; k < K; ++k) {
      ids[m * K + k] = perm[k];
      const float w = 0.1f + 0.3f * std::fabs(det_randf(rng, 1.0f));
      weights[m * K + k] = w;
      wsum += w;
    }
    for (int k = 0; k < K; ++k) weights[m * K + k] /= wsum;
  }
}

static double calc_cosine(const std::vector<float>& a, const std::vector<float>& b) {
  double d = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    d  += double(a[i]) * double(b[i]);
    na += double(a[i]) * double(a[i]);
    nb += double(b[i]) * double(b[i]);
  }
  return d / (std::sqrt(na * nb) + 1e-18);
}

static bool copy_layer_to_host_desc(
    const StrataSharedBasisMoePack& pack, int32_t il,
    std::vector<uint8_t>& h_layer_buf, SbmLayerDesc& h_desc) {
  const Sbm1LayerEntry& ent = pack.entries[static_cast<size_t>(il)];
  h_layer_buf.resize(static_cast<size_t>(ent.layer_bytes));
  CHECK_CUDA(cudaMemcpy(h_layer_buf.data(), pack.d_payload + ent.off_w_gu_base,
                        static_cast<size_t>(ent.layer_bytes), cudaMemcpyDeviceToHost));
  Sbm1LayerEntry rel = ent;
  const uint64_t b0 = ent.off_w_gu_base;
  rel.off_w_gu_base -= b0; rel.off_w_dn_base -= b0;
  rel.off_v_gu -= b0; rel.off_u_gu -= b0;
  rel.off_v_dn -= b0; rel.off_u_dn -= b0; rel.off_scales -= b0;
  return StrataSharedBasisMoePack::bind_layer_desc(
      pack.hdr, rel, h_layer_buf.data(), h_desc,
      pack.layer_rank_gu(il), pack.layer_rank_dn(il));
}

static bool copy_and_patch_file(
    const std::string& src_path, const std::string& dst_path,
    size_t offset, const void* data, size_t nbytes) {
  FILE* fi = std::fopen(src_path.c_str(), "rb");
  if (!fi) return false;
  std::fseek(fi, 0, SEEK_END);
  const long sz = std::ftell(fi);
  std::rewind(fi);
  std::vector<uint8_t> buf(static_cast<size_t>(sz));
  if (std::fread(buf.data(), 1, buf.size(), fi) != buf.size()) { std::fclose(fi); return false; }
  std::fclose(fi);
  if (offset + nbytes > buf.size()) return false;
  std::memcpy(buf.data() + offset, data, nbytes);
  FILE* fo = std::fopen(dst_path.c_str(), "wb");
  if (!fo) return false;
  const bool ok = (std::fwrite(buf.data(), 1, buf.size(), fo) == buf.size());
  std::fclose(fo);
  return ok;
}

int main(int argc, char** argv) {
  const auto t_start = std::chrono::steady_clock::now();
  std::string v1_path;
  std::string v2_path;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--v1") == 0 && i + 1 < argc) v1_path = argv[++i];
    else if (std::strcmp(argv[i], "--v2") == 0 && i + 1 < argc) v2_path = argv[++i];
  }

  const bool generated = (v1_path.empty() || v2_path.empty());
  const std::string tmp_prefix = "/tmp/sbm1v2_gpu_test_" + std::to_string(static_cast<long>(getpid()));
  if (generated) {
    v1_path = tmp_prefix + "_v1.sbm1";
    v2_path = tmp_prefix + "_v2.sbm1";
    uint16_t uni_r[kNumLayers];
    for (int il = 0; il < kNumLayers; ++il) uni_r[il] = 64u;
    if (!write_synthetic_sbm1_file(v1_path, kSbm1Version, kNumLayers, 2048, 512, 16, uni_r, uni_r, 0x1111ULL)) {
      fprintf(stderr, "Failed to write synthetic v1 file\n");
      return 1;
    }
    if (!write_synthetic_sbm1_file(v2_path, kSbm1VersionV2, kNumLayers, 2048, 512, 16, kDiagFisherRGu, kDiagFisherRDn, 0x2222ULL)) {
      fprintf(stderr, "Failed to write synthetic v2 file\n");
      return 1;
    }
  }

  cudaDeviceProp prop{};
  CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
  printf("=== SBM1 v2 diag_fisher GB10 GPU Round-Trip Test (%s, CC %d.%d) ===\n",
         prop.name, prop.major, prop.minor);

  bool all_ok = true;
  size_t v1_payload_bytes = 0;
  constexpr int32_t K = 8;

  // ---------------------------------------------------------------------------
  // TEST 1: SBM1 v1 Uniform Backward-Compatibility + Bit-Exact Baseline Parity
  // ---------------------------------------------------------------------------
  {
    printf("\n[TEST 1] SBM1 v1 Uniform Load & Bit-for-Bit Baseline Parity (%s)\n", v1_path.c_str());
    StrataSharedBasisMoePack pack;
    std::string err;
    if (!pack.load_from_file(v1_path.c_str(), &err)) {
      fprintf(stderr, "  FAIL: v1 load_from_file error: %s\n", err.c_str());
      return 1;
    }
    v1_payload_bytes = pack.payload_bytes;
    const int32_t H = static_cast<int32_t>(pack.hdr.hidden);
    const int32_t I = static_cast<int32_t>(pack.hdr.moe_inter);
    const int32_t E = static_cast<int32_t>(pack.hdr.n_experts);
    const int32_t L = static_cast<int32_t>(pack.hdr.n_layers);

    bool v1_ranks_ok = (pack.hdr.version == kSbm1Version) && pack.is_uniform_ranks() &&
                       (pack.max_rank_gu == 64) && (pack.max_rank_dn == 64);
    for (int il = 0; il < L; ++il) {
      if (pack.layer_rank_gu(il) != 64 || pack.layer_rank_dn(il) != 64) v1_ranks_ok = false;
    }
    printf("  Loaded v%u: L=%d H=%d I=%d E=%d r=(%d,%d) payload=%.2f MiB uniform=%s\n",
           pack.hdr.version, L, H, I, E, pack.max_rank_gu, pack.max_rank_dn,
           pack.payload_bytes / 1048576.0, v1_ranks_ok ? "OK" : "FAIL");
    if (!v1_ranks_ok) all_ok = false;

    SbmWorkspace ws;
    CHECK_CUDA(ws.allocate(4, K, H, I, E, pack.max_rank()));
    float *d_x = nullptr, *d_y_base = nullptr, *d_y_new = nullptr, *d_sw = nullptr;
    int32_t *d_ids = nullptr;
    CHECK_CUDA(cudaMalloc(&d_x,      static_cast<size_t>(4) * H * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y_base, static_cast<size_t>(4) * H * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y_new,  static_cast<size_t>(4) * H * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ids,    static_cast<size_t>(4) * K * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_sw,     static_cast<size_t>(4) * K * sizeof(float)));

    const int32_t check_layers[] = {0, 12, 20, L - 1};
    const int32_t ms[] = {1, 4};
    float worst_v1_err = 0.0f;
    float worst_k8_base_diff = 0.0f;
    bool bit_exact_k1_ok = true;
    bool desc_exact_ok = true;

    // 1A. Verify 0-ULP bit-for-bit identical output vs baseline scalar dispatch (K=1, no atomicAdd race)
    {
      uint64_t rng1 = 0xA101ULL;
      std::vector<float> h_x1(static_cast<size_t>(H));
      for (auto& v : h_x1) v = det_randf(rng1, 0.35f);
      int32_t h_id1 = 3;
      float h_sw1 = 1.0f;
      CHECK_CUDA(cudaMemcpy(d_x, h_x1.data(), h_x1.size() * sizeof(float), cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaMemcpy(d_ids, &h_id1, sizeof(int32_t), cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaMemcpy(d_sw, &h_sw1, sizeof(float), cudaMemcpyHostToDevice));
      for (int32_t il : check_layers) {
        // Also verify legacy 4-arg bind_layer_desc matches pack.layers[il] pointers/strides bit-for-bit
        SbmLayerDesc legacy_desc{};
        StrataSharedBasisMoePack::bind_layer_desc(pack.hdr, pack.entries[static_cast<size_t>(il)], pack.d_payload, legacy_desc);
        if (std::memcmp(&legacy_desc, &pack.layers[static_cast<size_t>(il)], sizeof(SbmLayerDesc)) != 0) {
          desc_exact_ok = false;
        }
        strata_sbm_moe_forward(
            legacy_desc, 1, 1, H, I, E,
            static_cast<int32_t>(pack.hdr.rank_gu), static_cast<int32_t>(pack.hdr.rank_dn),
            d_x, d_ids, d_sw, d_y_base, ws, nullptr, false);
        const bool ran = strata_sbm_moe_forward_layer(
            pack, il, /*loop_pass=*/1, 1, 1, H, I, E,
            d_x, d_ids, d_sw, d_y_new, ws, nullptr, false);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> h_base(static_cast<size_t>(H)), h_new(static_cast<size_t>(H));
        CHECK_CUDA(cudaMemcpy(h_base.data(), d_y_base, h_base.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_new.data(),  d_y_new,  h_new.size()  * sizeof(float), cudaMemcpyDeviceToHost));
        if (!ran || std::memcmp(h_base.data(), h_new.data(), h_base.size() * sizeof(float)) != 0) {
          bit_exact_k1_ok = false;
        }
      }
    }

    // 1B. Verify full K=8 M=1 & M=4 parity vs baseline dispatch + CPU FP32 reference
    for (int32_t M : ms) {
      uint64_t rng = 0xA100ULL + M;
      std::vector<float> h_x(static_cast<size_t>(M) * H);
      for (auto& v : h_x) v = det_randf(rng, 0.35f);
      std::vector<int32_t> h_ids;
      std::vector<float> h_sw;
      build_routing(M, K, E, 0xB100ULL + M, h_ids, h_sw);
      CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaMemcpy(d_sw, h_sw.data(), h_sw.size() * sizeof(float), cudaMemcpyHostToDevice));

      for (int32_t il : check_layers) {
        strata_sbm_moe_forward(
            pack.layers[static_cast<size_t>(il)], M, K, H, I, E,
            static_cast<int32_t>(pack.hdr.rank_gu), static_cast<int32_t>(pack.hdr.rank_dn),
            d_x, d_ids, d_sw, d_y_base, ws, nullptr, false);
        const bool ran = strata_sbm_moe_forward_layer(
            pack, il, /*loop_pass=*/1, M, K, H, I, E,
            d_x, d_ids, d_sw, d_y_new, ws, nullptr, false);
        CHECK_CUDA(cudaDeviceSynchronize());
        if (!ran) all_ok = false;

        std::vector<float> h_base(h_x.size()), h_new(h_x.size()), h_cpu(h_x.size());
        CHECK_CUDA(cudaMemcpy(h_base.data(), d_y_base, h_base.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_new.data(),  d_y_new,  h_new.size()  * sizeof(float), cudaMemcpyDeviceToHost));
        for (size_t idx = 0; idx < h_base.size(); ++idx) {
          worst_k8_base_diff = std::max(worst_k8_base_diff, std::fabs(h_base[idx] - h_new[idx]));
        }

        std::vector<uint8_t> h_lbuf;
        SbmLayerDesc h_desc{};
        copy_layer_to_host_desc(pack, il, h_lbuf, h_desc);
        strata_sbm_moe_cpu_ref(h_desc, M, K, H, I, 64, 64, h_x.data(), h_ids.data(), h_sw.data(), h_cpu.data());
        for (size_t idx = 0; idx < h_cpu.size(); ++idx) {
          worst_v1_err = std::max(worst_v1_err, std::fabs(h_new[idx] - h_cpu[idx]));
        }
      }
    }
    const bool t1_ok = v1_ranks_ok && desc_exact_ok && bit_exact_k1_ok &&
                       (worst_k8_base_diff < 1e-6f) && (worst_v1_err < 1e-4f) && std::isfinite(worst_v1_err);
    printf("  [TEST 1 RESULT] desc_bit_exact=%s  k1_bit_exact=%s  k8_atomic_diff=%.3e  cpu_max_err=%.3e (<1e-4)  %s\n",
           desc_exact_ok ? "TRUE" : "FALSE", bit_exact_k1_ok ? "TRUE" : "FALSE",
           worst_k8_base_diff, worst_v1_err, t1_ok ? "PASS" : "FAIL");
    if (!t1_ok) all_ok = false;

    cudaFree(d_x); cudaFree(d_y_base); cudaFree(d_y_new); cudaFree(d_ids); cudaFree(d_sw);
  }  // pack + ws freed here -> VRAM returns to ~0 before loading v2!

  // ---------------------------------------------------------------------------
  // TEST 2: SBM1 v2 diag_fisher 40-Layer Variable-Rank GPU Parity + Pass-0 Bypass
  // ---------------------------------------------------------------------------
  {
    printf("\n[TEST 2] SBM1 v2 diag_fisher 40-Layer Variable-Rank GPU Parity & pass==0 Bypass (%s)\n", v2_path.c_str());
    StrataSharedBasisMoePack pack;
    std::string err;
    if (!pack.load_from_file(v2_path.c_str(), &err)) {
      fprintf(stderr, "  FAIL: v2 load_from_file error: %s\n", err.c_str());
      return 1;
    }
    const int32_t H = static_cast<int32_t>(pack.hdr.hidden);
    const int32_t I = static_cast<int32_t>(pack.hdr.moe_inter);
    const int32_t E = static_cast<int32_t>(pack.hdr.n_experts);
    const int32_t L = static_cast<int32_t>(pack.hdr.n_layers);

    bool sched_ok = (pack.hdr.version == kSbm1VersionV2) && !pack.is_uniform_ranks() &&
                    (L == kNumLayers) && (pack.payload_bytes == v1_payload_bytes) &&
                    (pack.max_rank_gu == 256) && (pack.max_rank_dn == 224);
    for (int il = 0; il < L; ++il) {
      if (pack.layer_rank_gu(il) != kDiagFisherRGu[il] || pack.layer_rank_dn(il) != kDiagFisherRDn[il]) {
        sched_ok = false;
      }
    }
    printf("  Loaded v%u: L=%d H=%d I=%d E=%d max_r=(%d,%d) payload=%zu B (diff_vs_v1=%lld B) schedule=%s\n",
           pack.hdr.version, L, H, I, E, pack.max_rank_gu, pack.max_rank_dn,
           pack.payload_bytes, static_cast<long long>(pack.payload_bytes) - static_cast<long long>(v1_payload_bytes),
           sched_ok ? "EXACT" : "MISMATCH");
    if (!sched_ok) all_ok = false;

    SbmWorkspace ws;
    CHECK_CUDA(ws.allocate(4, K, H, I, E, pack.max_rank()));
    const double total_vram_mib = (pack.payload_bytes + ws.total_bytes) / 1048576.0;
    printf("  Active GPU VRAM (weights + workspace): %.2f MiB (limit < 512 MiB)\n", total_vram_mib);

    float *d_x = nullptr, *d_y = nullptr, *d_sw = nullptr;
    int32_t *d_ids = nullptr;
    CHECK_CUDA(cudaMalloc(&d_x,   static_cast<size_t>(4) * H * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y,   static_cast<size_t>(4) * H * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ids, static_cast<size_t>(4) * K * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_sw,  static_cast<size_t>(4) * K * sizeof(float)));

    float worst_err_m1 = 0.0f, worst_err_m4 = 0.0f;
    double min_cos_m1 = 1.0, min_cos_m4 = 1.0;
    int worst_l_m1 = -1, worst_l_m4 = -1;
    bool all_40_ok = true;

    const int32_t ms[] = {1, 4};
    for (int32_t M : ms) {
      uint64_t rng = 0xC200ULL + M;
      std::vector<float> h_x(static_cast<size_t>(M) * H);
      for (auto& v : h_x) v = det_randf(rng, 0.35f);
      std::vector<int32_t> h_ids;
      std::vector<float> h_sw;
      build_routing(M, K, E, 0xD200ULL + M, h_ids, h_sw);
      CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaMemcpy(d_sw, h_sw.data(), h_sw.size() * sizeof(float), cudaMemcpyHostToDevice));

      for (int il = 0; il < L; ++il) {
        const int32_t rg = pack.layer_rank_gu(il);
        const int32_t rd = pack.layer_rank_dn(il);
        const bool ran = strata_sbm_moe_forward_layer(
            pack, il, /*loop_pass=*/1, M, K, H, I, E,
            d_x, d_ids, d_sw, d_y, ws, nullptr, false);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<float> h_gpu(h_x.size()), h_cpu(h_x.size());
        CHECK_CUDA(cudaMemcpy(h_gpu.data(), d_y, h_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));

        std::vector<uint8_t> h_lbuf;
        SbmLayerDesc h_desc{};
        copy_layer_to_host_desc(pack, il, h_lbuf, h_desc);
        strata_sbm_moe_cpu_ref(h_desc, M, K, H, I, rg, rd, h_x.data(), h_ids.data(), h_sw.data(), h_cpu.data());

        float max_abs = 0.0f;
        for (size_t idx = 0; idx < h_cpu.size(); ++idx) {
          max_abs = std::max(max_abs, std::fabs(h_gpu[idx] - h_cpu[idx]));
        }
        const double cos_v = calc_cosine(h_gpu, h_cpu);
        if (!ran || !std::isfinite(max_abs) || max_abs >= 1e-4f) {
          all_40_ok = false;
          fprintf(stderr, "  FAIL at M=%d L%02d r=(%d,%d): max_abs_err=%.3e cos=%.7f\n",
                  M, il, rg, rd, max_abs, cos_v);
        }
        if (M == 1) {
          if (max_abs > worst_err_m1) { worst_err_m1 = max_abs; worst_l_m1 = il; }
          min_cos_m1 = std::min(min_cos_m1, cos_v);
        } else {
          if (max_abs > worst_err_m4) { worst_err_m4 = max_abs; worst_l_m4 = il; }
          min_cos_m4 = std::min(min_cos_m4, cos_v);
        }
      }
    }
    printf("  [40/40 Layers M=1] worst_max_abs_err=%.3e (at L%02d r=(%d,%d))  min_cos=%.7f  %s\n",
           worst_err_m1, worst_l_m1, pack.layer_rank_gu(worst_l_m1), pack.layer_rank_dn(worst_l_m1),
           min_cos_m1, (worst_err_m1 < 1e-4f) ? "PASS" : "FAIL");
    printf("  [40/40 Layers M=4] worst_max_abs_err=%.3e (at L%02d r=(%d,%d))  min_cos=%.7f  %s\n",
           worst_err_m4, worst_l_m4, pack.layer_rank_gu(worst_l_m4), pack.layer_rank_dn(worst_l_m4),
           min_cos_m4, (worst_err_m4 < 1e-4f) ? "PASS" : "FAIL");

    // Test 2B: Exact pass == 0 bypass (0.0 diff, KL(T=1) == 0.0 invariance)
    pack.pass_ge1_only = true;
    std::vector<float> h_pass1_ref(static_cast<size_t>(H));
    uint64_t rng_p1 = 0xBEEF0001ULL;
    for (int i = 0; i < H; ++i) h_pass1_ref[i] = det_randf(rng_p1, 1.0f);
    CHECK_CUDA(cudaMemcpy(d_y, h_pass1_ref.data(), h_pass1_ref.size() * sizeof(float), cudaMemcpyHostToDevice));

    bool pass0_bypass_ok = true;
    for (int il = 0; il < L; ++il) {
      const bool ran = strata_sbm_moe_forward_layer(
          pack, il, /*loop_pass=*/0, 1, K, H, I, E,
          d_x, d_ids, d_sw, d_y, ws, nullptr, false);
      if (ran) pass0_bypass_ok = false;
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<float> h_pass1_after(static_cast<size_t>(H));
    CHECK_CUDA(cudaMemcpy(h_pass1_after.data(), d_y, h_pass1_after.size() * sizeof(float), cudaMemcpyDeviceToHost));
    float pass0_max_diff = 0.0f;
    for (size_t i = 0; i < h_pass1_ref.size(); ++i) {
      pass0_max_diff = std::max(pass0_max_diff, std::fabs(h_pass1_after[i] - h_pass1_ref[i]));
    }
    const bool pass0_bit_exact = (std::memcmp(h_pass1_after.data(), h_pass1_ref.data(), h_pass1_ref.size() * sizeof(float)) == 0);
    // Confirm pass >= 1 still executes cleanly when pass_ge1_only == true
    const bool pass1_runs = strata_sbm_moe_forward_layer(
        pack, 0, /*loop_pass=*/1, 1, K, H, I, E, d_x, d_ids, d_sw, d_y, ws, nullptr, false);
    const bool pass2_runs = strata_sbm_moe_forward_layer(
        pack, L - 1, /*loop_pass=*/2, 1, K, H, I, E, d_x, d_ids, d_sw, d_y, ws, nullptr, false);
    CHECK_CUDA(cudaDeviceSynchronize());
    const bool t2b_ok = pass0_bypass_ok && pass0_bit_exact && (pass0_max_diff == 0.0f) && pass1_runs && pass2_runs;
    printf("  [PASS==0 BYPASS]   bypassed_all_40=%s  bit_exact=%s  max_diff=%.1f  pass1_ran=%s  pass2_ran=%s  %s\n",
           pass0_bypass_ok ? "TRUE" : "FALSE", pass0_bit_exact ? "TRUE" : "FALSE", pass0_max_diff,
           pass1_runs ? "TRUE" : "FALSE", pass2_runs ? "TRUE" : "FALSE", t2b_ok ? "PASS" : "FAIL");

    if (!sched_ok || !all_40_ok || !t2b_ok) all_ok = false;
    cudaFree(d_x); cudaFree(d_y); cudaFree(d_ids); cudaFree(d_sw);
  }

  // ---------------------------------------------------------------------------
  // TEST 3: Fail-Closed Rejection of Invalid Ranks & Malformed Headers
  // ---------------------------------------------------------------------------
  {
    printf("\n[TEST 3] Fail-Closed Rejection of Invalid Ranks & Malformed Files\n");
    struct BadCase {
      const char* name;
      std::string src;
      size_t      off;
      uint32_t    val32;
      size_t      nbytes;
    };
    const std::vector<BadCase> cases = {
        {"v2 rank_gu_per_layer[7]=48 (not %32)", v2_path, 64 + 7 * 2, 48u, 2},
        {"v2 rank_dn_per_layer[15]=95 (not %32)", v2_path, 64 + kMaxLayers * 2 + 15 * 2, 95u, 2},
        {"v2 rank_gu_per_layer[3]=0 (zero)", v2_path, 64 + 3 * 2, 0u, 2},
        {"v2 rank_dn_per_layer[0]=288 (>256)", v2_path, 64 + kMaxLayers * 2 + 0 * 2, 288u, 2},
        {"v1 scalar rank_gu=48 (not %32)", v1_path, 24, 48u, 4},
        {"v2 layer 17 stride_u_gu mismatch", v2_path, 576 + 17 * 128 + 84, 12345u, 4},
        {"unsupported header version=99", v2_path, 4, 99u, 4},
    };
    bool t3_ok = true;
    for (size_t ci = 0; ci < cases.size(); ++ci) {
      const auto& bc = cases[ci];
      const std::string bad_path = tmp_prefix + "_bad_" + std::to_string(ci) + ".sbm1";
      uint8_t le[4] = {
          static_cast<uint8_t>(bc.val32 & 0xFFu),
          static_cast<uint8_t>((bc.val32 >> 8) & 0xFFu),
          static_cast<uint8_t>((bc.val32 >> 16) & 0xFFu),
          static_cast<uint8_t>((bc.val32 >> 24) & 0xFFu),
      };
      if (!copy_and_patch_file(bc.src, bad_path, bc.off, le, bc.nbytes)) {
        fprintf(stderr, "  FAIL creating bad fixture: %s\n", bc.name);
        t3_ok = false;
        continue;
      }
      StrataSharedBasisMoePack bad_pack;
      std::string err;
      const bool loaded = bad_pack.load_from_file(bad_path.c_str(), &err);
      std::remove(bad_path.c_str());
      const bool rejected = (!loaded) && (bad_pack.d_payload == nullptr) && bad_pack.layers.empty();
      printf("  [%s] %s (err: %s)\n", rejected ? "PASS" : "FAIL", bc.name, err.c_str());
      if (!rejected) t3_ok = false;
    }
    if (!t3_ok) all_ok = false;
  }

  if (generated) {
    std::remove(v1_path.c_str());
    std::remove(v2_path.c_str());
  }

  const double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
  printf("\n=== OVERALL RESULT: %s (elapsed=%.2fs, cudaErr=%s) ===\n",
         all_ok ? "ALL TESTS PASSED" : "FAILED", elapsed_s, cudaGetErrorString(cudaGetLastError()));
  return all_ok ? 0 : 1;
}
