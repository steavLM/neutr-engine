// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// glimmer_safetensors.h — Multi-Shard mmap + O_DIRECT Safetensors Reader
//                         for Meta Muse Glimmer 1.5 (Base + DFlash-2 Assistant)
//
// Zero external dependencies (C++17/C++20 + nvcc clean).
// Supports:
//   - Multi-shard directories via `model.safetensors.index.json` (5-shard base)
//   - Single-file `model.safetensors` (directory or explicit file path)
//   - Zero-copy `mmap` mode + zero-page-cache `O_DIRECT` streaming read mode
//   - Fast metadata & shape-validated lookups for NVFP4 (W4A16/W4A4), MXFP8,
//     BF16, and F32 tensors (accepting both `[]` and `[1]` scalar F32 scales)
// =============================================================================
#pragma once
#ifndef STRATA_GLIMMER_SAFETENSORS_H
#define STRATA_GLIMMER_SAFETENSORS_H

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace glimmer {

enum class StDType : int32_t {
  UNKNOWN = 0,
  F32     = 1,
  BF16    = 2,
  F16     = 3,
  F8_E4M3 = 4,
  F8_E5M2 = 5,
  U8      = 6,
  I8      = 7,
  I16     = 8,
  I32     = 9,
  I64     = 10,
  BOOL    = 11,
};

inline const char* st_dtype_name(StDType dt) {
  switch (dt) {
    case StDType::F32:     return "F32";
    case StDType::BF16:    return "BF16";
    case StDType::F16:     return "F16";
    case StDType::F8_E4M3: return "F8_E4M3";
    case StDType::F8_E5M2: return "F8_E5M2";
    case StDType::U8:      return "U8";
    case StDType::I8:      return "I8";
    case StDType::I16:     return "I16";
    case StDType::I32:     return "I32";
    case StDType::I64:     return "I64";
    case StDType::BOOL:    return "BOOL";
    default:               return "UNKNOWN";
  }
}

inline size_t st_dtype_elem_bytes(StDType dt) {
  switch (dt) {
    case StDType::F32:
    case StDType::I32:     return 4;
    case StDType::BF16:
    case StDType::F16:
    case StDType::I16:     return 2;
    case StDType::F8_E4M3:
    case StDType::F8_E5M2:
    case StDType::U8:
    case StDType::I8:
    case StDType::BOOL:    return 1;
    case StDType::I64:     return 8;
    default:               return 0;
  }
}

struct StTensorView {
  std::string          name;
  StDType              dtype       = StDType::UNKNOWN;
  std::vector<int64_t> shape;
  int32_t              shard_idx   = -1;
  uint64_t             file_offset = 0;  // absolute byte offset in shard file
  uint64_t             data_offset = 0;  // offset relative to data_base_
  uint64_t             nbytes      = 0;
  const uint8_t*       ptr         = nullptr;  // non-null when mmap'd

  int64_t numel() const {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    return n;
  }

  bool is_scalar_or_len1() const {
    return shape.empty() || (shape.size() == 1 && shape[0] == 1);
  }
};

struct Nvfp4TensorSpec {
  const StTensorView* weight         = nullptr;  // U8 [M, K/2]
  const StTensorView* weight_scale   = nullptr;  // F8_E4M3 [M, K/16]
  const StTensorView* weight_scale_2 = nullptr;  // F32 [] or [1]
  const StTensorView* input_scale    = nullptr;  // optional F32 [] or [1] (W4A4 MLP)
  int64_t             rows           = 0;        // M
  int64_t             cols           = 0;        // K (unpacked FP4 count)
  float               scale_2        = 0.0f;     // amax_w / 2688.0
  float               act_scale      = 0.0f;     // amax_a / 2688.0 (0 if W4A16)
  bool                has_input_scale = false;
};

struct Mxfp8TensorSpec {
  const StTensorView* weight           = nullptr;  // F8_E4M3 [M, K]
  const StTensorView* weight_scale_inv = nullptr;  // U8 UE8M0 [M, K/32]
  int64_t             rows             = 0;        // M
  int64_t             cols             = 0;        // K
};

// =============================================================================
// Minimal Zero-Dependency JSON Scanner Helpers
// =============================================================================
namespace detail {

inline void skip_ws(const std::string& s, size_t& i) {
  while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
}

inline bool parse_string(const std::string& s, size_t& i, std::string& out) {
  skip_ws(s, i);
  if (i >= s.size() || s[i] != '"') return false;
  ++i;
  out.clear();
  while (i < s.size()) {
    char c = s[i++];
    if (c == '"') return true;
    if (c == '\\' && i < s.size()) {
      char e = s[i++];
      if (e == '"' || e == '\\' || e == '/') out.push_back(e);
      else if (e == 'n') out.push_back('\n');
      else if (e == 't') out.push_back('\t');
      else if (e == 'r') out.push_back('\r');
      else if (e == 'b') out.push_back('\b');
      else if (e == 'f') out.push_back('\f');
      else out.push_back(e);
    } else {
      out.push_back(c);
    }
  }
  return false;
}

inline bool parse_int64(const std::string& s, size_t& i, int64_t& out) {
  skip_ws(s, i);
  if (i >= s.size()) return false;
  bool neg = false;
  if (s[i] == '-') { neg = true; ++i; }
  if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
  uint64_t val = 0;
  while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
    val = val * 10 + static_cast<uint64_t>(s[i++] - '0');
  }
  out = neg ? -static_cast<int64_t>(val) : static_cast<int64_t>(val);
  return true;
}

inline bool skip_json_value(const std::string& s, size_t& i) {
  skip_ws(s, i);
  if (i >= s.size()) return false;
  char c = s[i];
  if (c == '"') {
    std::string tmp;
    return parse_string(s, i, tmp);
  }
  if (c == '{') {
    ++i;
    skip_ws(s, i);
    if (i < s.size() && s[i] == '}') { ++i; return true; }
    while (i < s.size()) {
      std::string k;
      if (!parse_string(s, i, k)) return false;
      skip_ws(s, i);
      if (i >= s.size() || s[i++] != ':') return false;
      if (!skip_json_value(s, i)) return false;
      skip_ws(s, i);
      if (i < s.size() && s[i] == ',') { ++i; continue; }
      if (i < s.size() && s[i] == '}') { ++i; return true; }
      return false;
    }
    return false;
  }
  if (c == '[') {
    ++i;
    skip_ws(s, i);
    if (i < s.size() && s[i] == ']') { ++i; return true; }
    while (i < s.size()) {
      if (!skip_json_value(s, i)) return false;
      skip_ws(s, i);
      if (i < s.size() && s[i] == ',') { ++i; continue; }
      if (i < s.size() && s[i] == ']') { ++i; return true; }
      return false;
    }
    return false;
  }
  while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' &&
         s[i] != ' ' && s[i] != '\n' && s[i] != '\r' && s[i] != '\t') {
    ++i;
  }
  return true;
}

inline StDType parse_dtype(const std::string& d) {
  if (d == "F32")     return StDType::F32;
  if (d == "BF16")    return StDType::BF16;
  if (d == "F16")     return StDType::F16;
  if (d == "F8_E4M3") return StDType::F8_E4M3;
  if (d == "F8_E5M2") return StDType::F8_E5M2;
  if (d == "U8")      return StDType::U8;
  if (d == "I8")      return StDType::I8;
  if (d == "I16")     return StDType::I16;
  if (d == "I32")     return StDType::I32;
  if (d == "I64")     return StDType::I64;
  if (d == "BOOL")    return StDType::BOOL;
  return StDType::UNKNOWN;
}

inline bool file_exists(const std::string& p) {
  struct stat st {};
  return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

inline bool dir_exists(const std::string& p) {
  struct stat st {};
  return ::stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

inline bool read_file_text(const std::string& path, std::string& out) {
  FILE* fp = std::fopen(path.c_str(), "rb");
  if (!fp) return false;
  if (std::fseek(fp, 0, SEEK_END) != 0) { std::fclose(fp); return false; }
  long sz = std::ftell(fp);
  if (sz < 0) { std::fclose(fp); return false; }
  std::rewind(fp);
  out.resize(static_cast<size_t>(sz));
  size_t got = (sz > 0) ? std::fread(&out[0], 1, static_cast<size_t>(sz), fp) : 0;
  std::fclose(fp);
  return got == static_cast<size_t>(sz);
}

inline bool pread_exact(int fd, void* dst, size_t nbytes, uint64_t offset) {
  uint8_t* p = static_cast<uint8_t*>(dst);
  size_t done = 0;
  while (done < nbytes) {
    ssize_t r = ::pread(fd, p + done, nbytes - done, static_cast<off_t>(offset + done));
    if (r < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (r == 0) return false;
    done += static_cast<size_t>(r);
  }
  return true;
}

}  // namespace detail

// =============================================================================
// Single Shard Safetensors Handle (mmap OR O_DIRECT)
// =============================================================================
class SafetensorsShard {
 public:
  static constexpr size_t kDirectAlign    = 4096;
  static constexpr size_t kDirectChunkCap = 4 * 1024 * 1024;  // 4 MiB aligned bounce

  SafetensorsShard() = default;
  ~SafetensorsShard() { close(); }

  SafetensorsShard(const SafetensorsShard&) = delete;
  SafetensorsShard& operator=(const SafetensorsShard&) = delete;

  bool open(const std::string& path, int32_t shard_idx, bool prefer_odirect,
            std::unordered_map<std::string, StTensorView>& out_map) {
    close();
    path_      = path;
    shard_idx_ = shard_idx;

    // Regular fd for header parsing + mmap / fallback pread
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
      std::fprintf(stderr, "[glimmer_st] failed to open %s (errno=%d)\n", path.c_str(), errno);
      return false;
    }
    struct stat st {};
    if (::fstat(fd_, &st) != 0 || st.st_size < 8) {
      std::fprintf(stderr, "[glimmer_st] invalid file size for %s\n", path.c_str());
      close();
      return false;
    }
    file_size_ = static_cast<size_t>(st.st_size);

    // Read 8-byte header length + JSON header via pread (tiny metadata)
    uint64_t hdr_len = 0;
    if (!detail::pread_exact(fd_, &hdr_len, sizeof(uint64_t), 0) || 8 + hdr_len > file_size_) {
      std::fprintf(stderr, "[glimmer_st] corrupt header len %llu in %s\n",
                   (unsigned long long)hdr_len, path.c_str());
      close();
      return false;
    }
    data_start_ = 8 + hdr_len;

    std::string hdr(static_cast<size_t>(hdr_len), '\0');
    if (hdr_len > 0 && !detail::pread_exact(fd_, &hdr[0], static_cast<size_t>(hdr_len), 8)) {
      std::fprintf(stderr, "[glimmer_st] failed reading header of %s\n", path.c_str());
      close();
      return false;
    }

    if (prefer_odirect) {
#ifdef O_DIRECT
      direct_fd_ = ::open(path.c_str(), O_RDONLY | O_DIRECT);
      if (direct_fd_ >= 0) {
        using_odirect_ = true;
      } else {
        // Filesystem may not support O_DIRECT (e.g., tmpfs/FUSE); fall back to DONTNEED pread
        using_odirect_ = false;
      }
#else
      using_odirect_ = false;
#endif
      // Allocate reusable 4096B-aligned bounce buffer for direct reads
      void* buf = nullptr;
      if (::posix_memalign(&buf, kDirectAlign, kDirectChunkCap) != 0 || !buf) {
        std::fprintf(stderr, "[glimmer_st] posix_memalign failed for %s\n", path.c_str());
        close();
        return false;
      }
      bounce_buf_ = static_cast<uint8_t*>(buf);
      bounce_cap_ = kDirectChunkCap;
#ifdef POSIX_FADV_DONTNEED
      (void)::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
#endif
    } else {
      void* p = ::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
      if (p == MAP_FAILED) {
        std::fprintf(stderr, "[glimmer_st] mmap failed for %s (errno=%d)\n", path.c_str(), errno);
        close();
        return false;
      }
      base_      = static_cast<const uint8_t*>(p);
      data_base_ = base_ + data_start_;
    }

    if (!parse_header(hdr, out_map)) {
      std::fprintf(stderr, "[glimmer_st] failed to parse JSON header in %s\n", path.c_str());
      close();
      return false;
    }
    return true;
  }

  void close() {
    if (base_ && file_size_ > 0) {
      ::munmap(const_cast<uint8_t*>(base_), file_size_);
    }
    if (bounce_buf_) {
      std::free(bounce_buf_);
    }
    if (direct_fd_ >= 0) ::close(direct_fd_);
    if (fd_ >= 0) ::close(fd_);
    base_          = nullptr;
    data_base_     = nullptr;
    bounce_buf_    = nullptr;
    bounce_cap_    = 0;
    file_size_     = 0;
    data_start_    = 0;
    fd_            = -1;
    direct_fd_     = -1;
    using_odirect_ = false;
  }

  // Read [file_offset .. file_offset + nbytes) into `dst` (works in both mmap and O_DIRECT modes).
  bool read_bytes(uint64_t file_offset, void* dst, size_t nbytes) const {
    if (nbytes == 0) return true;
    if (!dst || file_offset + nbytes > file_size_) return false;
    if (base_) {
      std::memcpy(dst, base_ + file_offset, nbytes);
      return true;
    }
    if (using_odirect_ && direct_fd_ >= 0 && bounce_buf_) {
      return read_odirect(file_offset, dst, nbytes);
    }
    bool ok = detail::pread_exact(fd_, dst, nbytes, file_offset);
#ifdef POSIX_FADV_DONTNEED
    if (ok && nbytes >= 65536) {
      (void)::posix_fadvise(fd_, static_cast<off_t>(file_offset), static_cast<off_t>(nbytes),
                            POSIX_FADV_DONTNEED);
    }
#endif
    return ok;
  }

  void evict_page_cache() const {
    if (base_ && file_size_ > 0) {
      (void)::madvise(const_cast<uint8_t*>(base_), file_size_, MADV_DONTNEED);
    }
#ifdef POSIX_FADV_DONTNEED
    if (fd_ >= 0) {
      (void)::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
    }
#endif
  }

  const std::string& path() const { return path_; }
  size_t file_size() const { return file_size_; }
  bool is_mmap() const { return base_ != nullptr; }
  bool is_odirect() const { return using_odirect_; }

 private:
  std::string    path_;
  int32_t        shard_idx_     = -1;
  int            fd_            = -1;
  int            direct_fd_     = -1;
  bool           using_odirect_ = false;
  size_t         file_size_     = 0;
  uint64_t       data_start_    = 0;
  const uint8_t* base_          = nullptr;
  const uint8_t* data_base_     = nullptr;
  uint8_t*       bounce_buf_    = nullptr;
  size_t         bounce_cap_    = 0;

  bool read_odirect(uint64_t file_offset, void* dst, size_t nbytes) const {
    uint8_t* out = static_cast<uint8_t*>(dst);
    uint64_t cur = file_offset;
    size_t   rem = nbytes;
    while (rem > 0) {
      const uint64_t aligned_off  = cur & ~static_cast<uint64_t>(kDirectAlign - 1);
      const size_t   lead_skip    = static_cast<size_t>(cur - aligned_off);
      const size_t   max_payload  = bounce_cap_ - lead_skip;
      const size_t   want_copy    = std::min<size_t>(rem, max_payload);
      size_t         raw_end_want = lead_skip + want_copy;
      size_t         read_len     = (raw_end_want + kDirectAlign - 1) & ~(kDirectAlign - 1);
      if (read_len > bounce_cap_) read_len = bounce_cap_;
      const uint64_t file_rem     = file_size_ - aligned_off;
      // On EOF tail, O_DIRECT returns short read up to actual file size.
      ssize_t got = ::pread(direct_fd_, bounce_buf_, read_len, static_cast<off_t>(aligned_off));
      if (got < 0) {
        if (errno == EINTR) continue;
        // Fallback to buffered pread + DONTNEED if O_DIRECT fails unexpectedly
        if (!detail::pread_exact(fd_, out, rem, cur)) return false;
#ifdef POSIX_FADV_DONTNEED
        (void)::posix_fadvise(fd_, static_cast<off_t>(cur), static_cast<off_t>(rem), POSIX_FADV_DONTNEED);
#endif
        return true;
      }
      if (static_cast<size_t>(got) < lead_skip + want_copy) {
        if (static_cast<uint64_t>(got) < file_rem) {
          // Partial direct read: advance by what we got or fall back
          if (static_cast<size_t>(got) <= lead_skip) return false;
          const size_t avail = static_cast<size_t>(got) - lead_skip;
          std::memcpy(out, bounce_buf_ + lead_skip, avail);
          out += avail;
          cur += avail;
          rem -= avail;
          continue;
        }
        return false;
      }
      std::memcpy(out, bounce_buf_ + lead_skip, want_copy);
      out += want_copy;
      cur += want_copy;
      rem -= want_copy;
    }
    return true;
  }

  bool parse_header(const std::string& s,
                    std::unordered_map<std::string, StTensorView>& out_map) {
    size_t i = 0;
    detail::skip_ws(s, i);
    if (i >= s.size() || s[i++] != '{') return false;
    detail::skip_ws(s, i);
    if (i < s.size() && s[i] == '}') return true;
    while (i < s.size()) {
      std::string key;
      if (!detail::parse_string(s, i, key)) return false;
      detail::skip_ws(s, i);
      if (i >= s.size() || s[i++] != ':') return false;
      if (key == "__metadata__") {
        if (!detail::skip_json_value(s, i)) return false;
      } else {
        detail::skip_ws(s, i);
        if (i >= s.size() || s[i++] != '{') return false;
        StTensorView tv;
        tv.name      = key;
        tv.shard_idx = shard_idx_;
        uint64_t off0 = 0, off1 = 0;
        detail::skip_ws(s, i);
        while (i < s.size() && s[i] != '}') {
          std::string fk;
          if (!detail::parse_string(s, i, fk)) return false;
          detail::skip_ws(s, i);
          if (i >= s.size() || s[i++] != ':') return false;
          if (fk == "dtype") {
            std::string ds;
            if (!detail::parse_string(s, i, ds)) return false;
            tv.dtype = detail::parse_dtype(ds);
          } else if (fk == "shape") {
            detail::skip_ws(s, i);
            if (i >= s.size() || s[i++] != '[') return false;
            detail::skip_ws(s, i);
            while (i < s.size() && s[i] != ']') {
              int64_t d = 0;
              if (!detail::parse_int64(s, i, d)) return false;
              tv.shape.push_back(d);
              detail::skip_ws(s, i);
              if (i < s.size() && s[i] == ',') ++i;
              detail::skip_ws(s, i);
            }
            if (i >= s.size() || s[i++] != ']') return false;
          } else if (fk == "data_offsets") {
            detail::skip_ws(s, i);
            if (i >= s.size() || s[i++] != '[') return false;
            int64_t a = 0, b = 0;
            if (!detail::parse_int64(s, i, a)) return false;
            detail::skip_ws(s, i);
            if (i >= s.size() || s[i++] != ',') return false;
            if (!detail::parse_int64(s, i, b)) return false;
            detail::skip_ws(s, i);
            if (i >= s.size() || s[i++] != ']') return false;
            off0 = static_cast<uint64_t>(a);
            off1 = static_cast<uint64_t>(b);
          } else {
            if (!detail::skip_json_value(s, i)) return false;
          }
          detail::skip_ws(s, i);
          if (i < s.size() && s[i] == ',') ++i;
          detail::skip_ws(s, i);
        }
        if (i >= s.size() || s[i++] != '}') return false;
        if (off1 < off0 || data_start_ + off1 > file_size_) return false;
        tv.data_offset = off0;
        tv.file_offset = data_start_ + off0;
        tv.nbytes      = off1 - off0;
        tv.ptr         = data_base_ ? (data_base_ + off0) : nullptr;
        out_map.emplace(std::move(key), std::move(tv));
      }
      detail::skip_ws(s, i);
      if (i < s.size() && s[i] == ',') { ++i; continue; }
      if (i < s.size() && s[i] == '}') { ++i; return true; }
      return false;
    }
    return false;
  }
};

// =============================================================================
// Multi-Shard Safetensors Store (auto-detects index.json vs single .safetensors)
// =============================================================================
class SafetensorsStore {
 public:
  SafetensorsStore() = default;
  ~SafetensorsStore() { close(); }

  SafetensorsStore(const SafetensorsStore&) = delete;
  SafetensorsStore& operator=(const SafetensorsStore&) = delete;

  // Open either:
  //   1. A single `.safetensors` file path
  //   2. A directory containing `model.safetensors` (single shard)
  //   3. A directory containing `model.safetensors.index.json` (multi-shard)
  // Note: If a directory contains BOTH `model.safetensors` and `model.safetensors.index.json`
  // (as HuggingFace assistant repos sometimes do), prefer `index.json` shard list if valid,
  // deduplicating shard filenames.
  bool open(const std::string& path_or_dir, bool use_odirect = false) {
    close();
    use_odirect_ = use_odirect;

    std::vector<std::string> shard_paths;
    if (detail::file_exists(path_or_dir)) {
      shard_paths.push_back(path_or_dir);
    } else if (detail::dir_exists(path_or_dir)) {
      const std::string idx_path    = path_or_dir + "/model.safetensors.index.json";
      const std::string single_path = path_or_dir + "/model.safetensors";
      if (detail::file_exists(idx_path)) {
        if (!parse_index_shards(idx_path, path_or_dir, shard_paths)) {
          std::fprintf(stderr, "[glimmer_st] failed parsing %s\n", idx_path.c_str());
          return false;
        }
      } else if (detail::file_exists(single_path)) {
        shard_paths.push_back(single_path);
      } else {
        std::fprintf(stderr, "[glimmer_st] no model.safetensors[.index.json] in %s\n",
                     path_or_dir.c_str());
        return false;
      }
    } else {
      std::fprintf(stderr, "[glimmer_st] path not found: %s\n", path_or_dir.c_str());
      return false;
    }

    if (shard_paths.empty()) {
      std::fprintf(stderr, "[glimmer_st] empty shard list for %s\n", path_or_dir.c_str());
      return false;
    }

    shards_.reserve(shard_paths.size());
    for (size_t s = 0; s < shard_paths.size(); ++s) {
      auto sh = std::make_unique<SafetensorsShard>();
      if (!sh->open(shard_paths[s], static_cast<int32_t>(s), use_odirect, tensors_)) {
        close();
        return false;
      }
      total_bytes_ += sh->file_size();
      shards_.push_back(std::move(sh));
    }
    return true;
  }

  void close() {
    tensors_.clear();
    shards_.clear();
    total_bytes_ = 0;
  }

  size_t num_shards() const { return shards_.size(); }
  size_t num_tensors() const { return tensors_.size(); }
  uint64_t total_file_bytes() const { return total_bytes_; }
  bool using_odirect() const { return use_odirect_; }

  void evict_page_cache() const {
    for (const auto& sh : shards_) sh->evict_page_cache();
  }

  const StTensorView* find(const std::string& name) const {
    auto it = tensors_.find(name);
    return (it == tensors_.end()) ? nullptr : &it->second;
  }

  const StTensorView& require(const std::string& name) const {
    const StTensorView* v = find(name);
    if (!v) {
      std::fprintf(stderr, "[glimmer_st] FATAL: missing required tensor '%s'\n", name.c_str());
      std::abort();
    }
    return *v;
  }

  const std::unordered_map<std::string, StTensorView>& all() const { return tensors_; }

  // Read full tensor bytes into caller buffer (zero-copy memcpy under mmap, O_DIRECT pread otherwise).
  bool read_tensor(const StTensorView& tv, void* dst, size_t dst_cap) const {
    if (!dst || dst_cap < tv.nbytes) return false;
    if (tv.shard_idx < 0 || static_cast<size_t>(tv.shard_idx) >= shards_.size()) return false;
    return shards_[static_cast<size_t>(tv.shard_idx)]->read_bytes(
        tv.file_offset, dst, static_cast<size_t>(tv.nbytes));
  }

  // Read a byte slice [byte_off .. byte_off + nbytes) of a tensor (useful for chunked GPU upload / row gather).
  bool read_tensor_slice(const StTensorView& tv, uint64_t byte_off, void* dst, size_t nbytes) const {
    if (nbytes == 0) return true;
    if (!dst || byte_off + nbytes > tv.nbytes) return false;
    if (tv.shard_idx < 0 || static_cast<size_t>(tv.shard_idx) >= shards_.size()) return false;
    return shards_[static_cast<size_t>(tv.shard_idx)]->read_bytes(
        tv.file_offset + byte_off, dst, nbytes);
  }

  // Read a scalar F32 tensor (handles both shape=[] and shape=[1]).
  bool read_scalar_f32(const std::string& name, float* out_val) const {
    if (!out_val) return false;
    const StTensorView* tv = find(name);
    if (!tv || tv->dtype != StDType::F32 || !tv->is_scalar_or_len1() || tv->nbytes != 4) {
      return false;
    }
    return read_tensor(*tv, out_val, sizeof(float));
  }

  // Fast validated lookup for ModelOpt NVFP4 linear/embedding tensors:
  //   `<prefix>.weight`         : U8       [M, K/2]  (packed 2x FP4 E2M1, low nibble first)
  //   `<prefix>.weight_scale`   : F8_E4M3  [M, K/16] (block-16 FP8 scales)
  //   `<prefix>.weight_scale_2` : F32      [] or [1] (amax_w / 2688.0)
  //   `<prefix>.input_scale`    : F32      [] or [1] (optional, present on W4A4 MLP layers)
  bool find_nvfp4(const std::string& prefix, Nvfp4TensorSpec* out) const {
    if (!out) return false;
    *out = Nvfp4TensorSpec{};
    const StTensorView* w   = find(prefix + ".weight");
    const StTensorView* ws  = find(prefix + ".weight_scale");
    const StTensorView* ws2 = find(prefix + ".weight_scale_2");
    if (!w || !ws || !ws2) return false;
    if (w->dtype != StDType::U8 || ws->dtype != StDType::F8_E4M3 || ws2->dtype != StDType::F32) {
      return false;
    }
    if (w->shape.size() != 2 || ws->shape.size() != 2 || !ws2->is_scalar_or_len1()) {
      return false;
    }
    const int64_t M = w->shape[0];
    const int64_t K = w->shape[1] * 2;
    if (ws->shape[0] != M || ws->shape[1] * 16 != K) return false;

    float s2 = 0.0f;
    if (!read_tensor(*ws2, &s2, sizeof(float))) return false;

    out->weight         = w;
    out->weight_scale   = ws;
    out->weight_scale_2 = ws2;
    out->rows           = M;
    out->cols           = K;
    out->scale_2        = s2;

    const StTensorView* isc = find(prefix + ".input_scale");
    if (isc && isc->dtype == StDType::F32 && isc->is_scalar_or_len1() && isc->nbytes == 4) {
      float a_sc = 0.0f;
      if (read_tensor(*isc, &a_sc, sizeof(float))) {
        out->input_scale     = isc;
        out->act_scale       = a_sc;
        out->has_input_scale = true;
      }
    }
    return true;
  }

  // Fast validated lookup for Vision MXFP8 tensors:
  //   `<prefix>.weight`           : F8_E4M3 [M, K]
  //   `<prefix>.weight_scale_inv` : U8      [M, K/32] (UE8M0 exponent: scale = 2^(u8 - 127))
  bool find_mxfp8(const std::string& prefix, Mxfp8TensorSpec* out) const {
    if (!out) return false;
    *out = Mxfp8TensorSpec{};
    const StTensorView* w  = find(prefix + ".weight");
    const StTensorView* si = find(prefix + ".weight_scale_inv");
    if (!w || !si) return false;
    if (w->dtype != StDType::F8_E4M3 || si->dtype != StDType::U8) return false;
    if (w->shape.size() != 2 || si->shape.size() != 2) return false;
    const int64_t M = w->shape[0];
    const int64_t K = w->shape[1];
    if (si->shape[0] != M || si->shape[1] * 32 != K) return false;
    out->weight           = w;
    out->weight_scale_inv = si;
    out->rows             = M;
    out->cols             = K;
    return true;
  }

 private:
  bool                                          use_odirect_ = false;
  uint64_t                                      total_bytes_ = 0;
  std::vector<std::unique_ptr<SafetensorsShard>> shards_;
  std::unordered_map<std::string, StTensorView> tensors_;

  static bool parse_index_shards(const std::string& idx_path,
                                 const std::string& dir,
                                 std::vector<std::string>& out_shards) {
    std::string text;
    if (!detail::read_file_text(idx_path, text)) return false;

    size_t i = 0;
    detail::skip_ws(text, i);
    if (i >= text.size() || text[i++] != '{') return false;

    std::unordered_set<std::string> seen;
    while (i < text.size()) {
      detail::skip_ws(text, i);
      if (i < text.size() && text[i] == '}') break;
      std::string key;
      if (!detail::parse_string(text, i, key)) return false;
      detail::skip_ws(text, i);
      if (i >= text.size() || text[i++] != ':') return false;
      if (key == "weight_map") {
        detail::skip_ws(text, i);
        if (i >= text.size() || text[i++] != '{') return false;
        while (i < text.size()) {
          detail::skip_ws(text, i);
          if (i < text.size() && text[i] == '}') { ++i; break; }
          std::string tname, fname;
          if (!detail::parse_string(text, i, tname)) return false;
          detail::skip_ws(text, i);
          if (i >= text.size() || text[i++] != ':') return false;
          if (!detail::parse_string(text, i, fname)) return false;
          if (seen.insert(fname).second) {
            out_shards.push_back(dir + "/" + fname);
          }
          detail::skip_ws(text, i);
          if (i < text.size() && text[i] == ',') ++i;
        }
      } else {
        if (!detail::skip_json_value(text, i)) return false;
      }
      detail::skip_ws(text, i);
      if (i < text.size() && text[i] == ',') ++i;
    }
    std::sort(out_shards.begin(), out_shards.end());
    return !out_shards.empty();
  }
};

}  // namespace glimmer

#endif  // STRATA_GLIMMER_SAFETENSORS_H
