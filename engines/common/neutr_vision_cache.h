// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// neutr_vision_cache.h — Deterministic Host-RAM SHA-256 Vision Embedding Cache
//                        (0 B Persistent GPU VRAM; Strict 0.000000 KL Lossless)
//
// Pure header-only C++17/C++20 LRU cache for deterministic ViT-G/14 BF16 output
// tensors keyed by full 256-bit FIPS 180-4 SHA-256 over:
//   (domain_tag, vit_config_fingerprint, gt, gh, gw, is_video, pixel_patches_bytes)
//
// Security & Numeric Invariants:
//   - Full 32-byte SHA-256 keys (zero hash truncation collisions).
//   - Rejects any BF16 embedding containing NaN or Inf before caching.
//   - Hard byte-capacity LRU ceiling in host RAM (default 0 = disabled).
//   - Zero persistent GPU memory; cache hits skip both 1.61 GiB dynamic ViT
//     weight staging and 50-layer ViT-G/14 compute with bit-exact BF16 output.
// =============================================================================

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <list>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace neutr_vision {

struct Sha256Digest {
  std::array<uint8_t, 32> bytes{};

  bool operator==(const Sha256Digest& other) const noexcept {
    return bytes == other.bytes;
  }
};

struct Sha256DigestHash {
  size_t operator()(const Sha256Digest& d) const noexcept {
    uint64_t h = 0ULL;
    std::memcpy(&h, d.bytes.data(), sizeof(h));
    return static_cast<size_t>(h);
  }
};

namespace detail {

inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
  return (x >> n) | (x << (32u - n));
}

inline void sha256_compress(uint32_t state[8], const uint8_t block[64]) noexcept {
  static constexpr uint32_t kRound[64] = {
      0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
      0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
      0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
      0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
      0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
      0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
      0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
      0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

  uint32_t w[64];
  for (int i = 0; i < 16; ++i) {
    w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
           (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
           (static_cast<uint32_t>(block[i * 4 + 2]) << 8)  |
           (static_cast<uint32_t>(block[i * 4 + 3]));
  }
  for (int i = 16; i < 64; ++i) {
    const uint32_t s0 = rotr32(w[i - 15], 7u) ^ rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3);
    const uint32_t s1 = rotr32(w[i - 2], 17u) ^ rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }

  uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
  uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
  for (int i = 0; i < 64; ++i) {
    const uint32_t S1   = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
    const uint32_t ch   = (e & f) ^ ((~e) & g);
    const uint32_t tmp1 = h + S1 + ch + kRound[i] + w[i];
    const uint32_t S0   = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
    const uint32_t maj  = (a & b) ^ (a & c) ^ (b & c);
    const uint32_t tmp2 = S0 + maj;

    h = g; g = f; f = e; e = d + tmp1;
    d = c; c = b; b = a; a = tmp1 + tmp2;
  }
  state[0] += a; state[1] += b; state[2] += c; state[3] += d;
  state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

class Sha256Hasher {
 public:
  Sha256Hasher() noexcept { reset(); }

  void reset() noexcept {
    state_[0] = 0x6a09e667u; state_[1] = 0xbb67ae85u;
    state_[2] = 0x3c6ef372u; state_[3] = 0xa54ff53au;
    state_[4] = 0x510e527fu; state_[5] = 0x9b05688cu;
    state_[6] = 0x1f83d9abu; state_[7] = 0x5be0cd19u;
    buf_len_    = 0u;
    total_bits_ = 0ULL;
  }

  void update(const void* data, size_t len) noexcept {
    if (!data || len == 0u) return;
    const auto* p = static_cast<const uint8_t*>(data);
    total_bits_ += static_cast<uint64_t>(len) * 8ULL;

    if (buf_len_ > 0u) {
      const size_t take = (len < (64u - buf_len_)) ? len : (64u - buf_len_);
      std::memcpy(buf_ + buf_len_, p, take);
      buf_len_ += take;
      p += take;
      len -= take;
      if (buf_len_ == 64u) {
        sha256_compress(state_, buf_);
        buf_len_ = 0u;
      }
    }
    while (len >= 64u) {
      sha256_compress(state_, p);
      p += 64u;
      len -= 64u;
    }
    if (len > 0u) {
      std::memcpy(buf_, p, len);
      buf_len_ = len;
    }
  }

  void update_u32_le(uint32_t v) noexcept {
    uint8_t b[4] = {
        static_cast<uint8_t>(v & 0xFFu),
        static_cast<uint8_t>((v >> 8) & 0xFFu),
        static_cast<uint8_t>((v >> 16) & 0xFFu),
        static_cast<uint8_t>((v >> 24) & 0xFFu)};
    update(b, sizeof(b));
  }

  void update_u64_le(uint64_t v) noexcept {
    uint8_t b[8] = {
        static_cast<uint8_t>(v & 0xFFu),
        static_cast<uint8_t>((v >> 8) & 0xFFu),
        static_cast<uint8_t>((v >> 16) & 0xFFu),
        static_cast<uint8_t>((v >> 24) & 0xFFu),
        static_cast<uint8_t>((v >> 32) & 0xFFu),
        static_cast<uint8_t>((v >> 40) & 0xFFu),
        static_cast<uint8_t>((v >> 48) & 0xFFu),
        static_cast<uint8_t>((v >> 56) & 0xFFu)};
    update(b, sizeof(b));
  }

  Sha256Digest finish() noexcept {
    uint8_t pad[64];
    std::memset(pad, 0, sizeof(pad));
    std::memcpy(pad, buf_, buf_len_);
    pad[buf_len_] = 0x80u;
    if (buf_len_ >= 56u) {
      sha256_compress(state_, pad);
      std::memset(pad, 0, sizeof(pad));
    }
    for (int i = 0; i < 8; ++i) {
      pad[56 + i] = static_cast<uint8_t>((total_bits_ >> (56 - i * 8)) & 0xFFu);
    }
    sha256_compress(state_, pad);

    Sha256Digest out;
    for (int i = 0; i < 8; ++i) {
      out.bytes[static_cast<size_t>(i * 4 + 0)] = static_cast<uint8_t>((state_[i] >> 24) & 0xFFu);
      out.bytes[static_cast<size_t>(i * 4 + 1)] = static_cast<uint8_t>((state_[i] >> 16) & 0xFFu);
      out.bytes[static_cast<size_t>(i * 4 + 2)] = static_cast<uint8_t>((state_[i] >> 8) & 0xFFu);
      out.bytes[static_cast<size_t>(i * 4 + 3)] = static_cast<uint8_t>(state_[i] & 0xFFu);
    }
    return out;
  }

 private:
  uint32_t state_[8]{};
  uint8_t  buf_[64]{};
  size_t   buf_len_    = 0u;
  uint64_t total_bits_ = 0ULL;
};

}  // namespace detail

// Verify all BF16 elements are finite (reject NaN and +/-Inf before caching).
inline bool bf16_slice_all_finite(const uint16_t* data, size_t count) noexcept {
  if (count > 0u && !data) return false;
  for (size_t i = 0u; i < count; ++i) {
    if ((data[i] & 0x7F80u) == 0x7F80u) return false;
  }
  return true;
}

// Compute domain-separated full 256-bit SHA-256 key for a vision media patch tensor.
inline Sha256Digest compute_media_key(
    uint64_t vit_fingerprint,
    int32_t gt,
    int32_t gh,
    int32_t gw,
    bool is_video,
    const float* patches_f32,
    size_t n_floats) noexcept {
  detail::Sha256Hasher h;
  static constexpr char kDomain[] = "neutr.vision.cache.v1";
  h.update(kDomain, sizeof(kDomain) - 1u);
  h.update_u64_le(vit_fingerprint);
  h.update_u32_le(static_cast<uint32_t>(gt));
  h.update_u32_le(static_cast<uint32_t>(gh));
  h.update_u32_le(static_cast<uint32_t>(gw));
  h.update_u32_le(is_video ? 1u : 0u);
  h.update_u64_le(static_cast<uint64_t>(n_floats));
  if (patches_f32 && n_floats > 0u) {
    h.update(patches_f32, n_floats * sizeof(float));
  }
  return h.finish();
}

struct VisionCacheSnapshot {
  int32_t  enabled       = 0;
  int32_t  entries       = 0;
  uint64_t max_bytes     = 0ULL;
  uint64_t current_bytes = 0ULL;
  uint64_t hits          = 0ULL;
  uint64_t misses        = 0ULL;
  uint64_t evictions     = 0ULL;
};

// Thread-safe bounded host-RAM LRU cache storing verified BF16 vision embeddings.
class HostVisionCache {
 public:
  static constexpr int32_t kMaxConfigMb = 16384;

  // Configure capacity in MiB (0 disables and frees all cached host RAM).
  bool configure_mb(int32_t max_mb) {
    if (max_mb < 0 || max_mb > kMaxConfigMb) return false;
    std::lock_guard<std::mutex> lock(mu_);
    const uint64_t new_cap = static_cast<uint64_t>(max_mb) * 1024ULL * 1024ULL;
    max_bytes_ = new_cap;
    if (max_bytes_ == 0ULL) {
      index_.clear();
      lru_.clear();
      current_bytes_ = 0ULL;
      return true;
    }
    evict_to_fit_locked(0ULL);
    return true;
  }

  bool is_enabled() const {
    std::lock_guard<std::mutex> lock(mu_);
    return max_bytes_ > 0ULL;
  }

  void clear() {
    std::lock_guard<std::mutex> lock(mu_);
    index_.clear();
    lru_.clear();
    current_bytes_ = 0ULL;
  }

  // Lookup key; on hit, copies verified BF16 embedding into `out_bf16` and returns true.
  // `expected_tokens` must match the stored token count to guard against malformed inputs.
  bool lookup(const Sha256Digest& key, int32_t expected_tokens, std::vector<uint16_t>& out_bf16) {
    std::lock_guard<std::mutex> lock(mu_);
    if (max_bytes_ == 0ULL) return false;
    auto it = index_.find(key);
    if (it == index_.end()) {
      ++misses_;
      return false;
    }
    auto list_it = it->second;
    if (list_it->n_tokens != expected_tokens) {
      ++misses_;
      return false;
    }
    lru_.splice(lru_.begin(), lru_, list_it);
    out_bf16 = list_it->bf16;
    ++hits_;
    return true;
  }

  // Insert a verified finite BF16 embedding. Rejects NaN/Inf or entries larger than max_bytes_.
  bool insert(const Sha256Digest& key, int32_t n_tokens, const uint16_t* bf16_data, size_t n_u16) {
    if (n_tokens <= 0 || !bf16_data || n_u16 == 0u) return false;
    if (!bf16_slice_all_finite(bf16_data, n_u16)) return false;
    const uint64_t entry_bytes = static_cast<uint64_t>(n_u16) * sizeof(uint16_t);

    std::lock_guard<std::mutex> lock(mu_);
    if (max_bytes_ == 0ULL || entry_bytes > max_bytes_) return false;

    auto existing = index_.find(key);
    if (existing != index_.end()) {
      auto list_it = existing->second;
      current_bytes_ -= list_it->bytes();
      index_.erase(existing);
      lru_.erase(list_it);
    }

    evict_to_fit_locked(entry_bytes);
    if (current_bytes_ + entry_bytes > max_bytes_) return false;

    Entry e;
    e.key      = key;
    e.n_tokens = n_tokens;
    e.bf16.assign(bf16_data, bf16_data + n_u16);
    lru_.push_front(std::move(e));
    index_[key] = lru_.begin();
    current_bytes_ += entry_bytes;
    return true;
  }

  VisionCacheSnapshot snapshot() const {
    std::lock_guard<std::mutex> lock(mu_);
    VisionCacheSnapshot s;
    s.enabled       = (max_bytes_ > 0ULL) ? 1 : 0;
    s.entries       = static_cast<int32_t>(lru_.size());
    s.max_bytes     = max_bytes_;
    s.current_bytes = current_bytes_;
    s.hits          = hits_;
    s.misses        = misses_;
    s.evictions     = evictions_;
    return s;
  }

 private:
  struct Entry {
    Sha256Digest          key{};
    int32_t               n_tokens = 0;
    std::vector<uint16_t> bf16;

    uint64_t bytes() const noexcept {
      return static_cast<uint64_t>(bf16.size()) * sizeof(uint16_t);
    }
  };

  void evict_to_fit_locked(uint64_t incoming_bytes) {
    while (!lru_.empty() && current_bytes_ + incoming_bytes > max_bytes_) {
      const Entry& tail = lru_.back();
      current_bytes_ -= tail.bytes();
      index_.erase(tail.key);
      lru_.pop_back();
      ++evictions_;
    }
  }

  mutable std::mutex mu_;
  uint64_t max_bytes_     = 0ULL;
  uint64_t current_bytes_ = 0ULL;
  uint64_t hits_          = 0ULL;
  uint64_t misses_        = 0ULL;
  uint64_t evictions_     = 0ULL;
  std::list<Entry> lru_;
  std::unordered_map<Sha256Digest, std::list<Entry>::iterator, Sha256DigestHash> index_;
};

}  // namespace neutr_vision
