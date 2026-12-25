// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// safetensors_json.h — Pure-Host ScopeExit, File I/O, JSON & Safetensors Parser
// =============================================================================
// Zero-dependency, header-only, C++17/C++20 host utilities with zero GPU/CUDA/
// HIP dependencies and no engine-specific includes.
// =============================================================================
#pragma once

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <sys/types.h>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace strata {
namespace safetensors_json {

inline constexpr size_t   kDefaultMaxFileBytes   = 128ull * 1024u * 1024u;
inline constexpr uint64_t kDefaultMaxHeaderBytes = 256ull * 1024u * 1024u;

// -----------------------------------------------------------------------------
// Lightweight RAII Scope Guard
// -----------------------------------------------------------------------------

template <typename Fn>
struct ScopeExit {
  Fn   fn;
  bool active = true;

  explicit ScopeExit(Fn f, bool act = true) : fn(std::move(f)), active(act) {}
  ScopeExit(ScopeExit&& other) noexcept(std::is_nothrow_move_constructible<Fn>::value)
      : fn(std::move(other.fn)), active(other.active) {
    other.active = false;
  }
  ~ScopeExit() {
    if (active) fn();
  }

  ScopeExit(const ScopeExit&)            = delete;
  ScopeExit& operator=(const ScopeExit&) = delete;
  ScopeExit& operator=(ScopeExit&&)      = delete;

  void dismiss() noexcept { active = false; }
};

template <typename Fn>
inline ScopeExit<std::decay_t<Fn>> make_scope_exit(Fn&& fn, bool active = true) {
  return ScopeExit<std::decay_t<Fn>>(std::forward<Fn>(fn), active);
}

// -----------------------------------------------------------------------------
// Host File I/O Helpers
// -----------------------------------------------------------------------------

inline bool read_file_all(
    const std::string& path,
    std::string&       out,
    size_t             max_bytes = kDefaultMaxFileBytes) {
  out.clear();
  FILE* fp = std::fopen(path.c_str(), "rb");
  if (!fp) return false;
  auto fp_guard = make_scope_exit([fp]() { std::fclose(fp); });

#if defined(_WIN32)
  if (std::fseek(fp, 0, SEEK_END) != 0) return false;
  const long sz_signed = std::ftell(fp);
  if (sz_signed < 0) return false;
  const uint64_t sz = static_cast<uint64_t>(sz_signed);
  if (sz > static_cast<uint64_t>(max_bytes)) return false;
  if (std::fseek(fp, 0, SEEK_SET) != 0) return false;
#else
  if (::fseeko(fp, 0, SEEK_END) != 0) return false;
  const off_t sz_signed = ::ftello(fp);
  if (sz_signed < 0) return false;
  const uint64_t sz = static_cast<uint64_t>(sz_signed);
  if (sz > static_cast<uint64_t>(max_bytes)) return false;
  if (::fseeko(fp, 0, SEEK_SET) != 0) return false;
#endif

  if (sz == 0u) return true;
  out.resize(static_cast<size_t>(sz));
  if (std::fread(out.data(), 1, static_cast<size_t>(sz), fp) != static_cast<size_t>(sz)) {
    out.clear();
    return false;
  }
  return true;
}

#if !defined(_WIN32)
inline bool pread_all(int fd, void* dst, size_t nbytes, uint64_t offset) {
  if (nbytes == 0u) return true;
  if (!dst) return false;
  const uint64_t max_off = static_cast<uint64_t>(std::numeric_limits<off_t>::max());
  uint8_t* p   = static_cast<uint8_t*>(dst);
  size_t   rem = nbytes;
  uint64_t off = offset;
  while (rem > 0u) {
    if (off > max_off) return false;
    const ssize_t r = ::pread(fd, p, rem, static_cast<off_t>(off));
    if (r < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (r == 0) return false;
    const size_t got = static_cast<size_t>(r);
    if (got > rem || got > UINT64_MAX - off) return false;
    p   += got;
    off += static_cast<uint64_t>(got);
    rem -= got;
  }
  return true;
}
#endif

// -----------------------------------------------------------------------------
// Minimal Bounds-Checked JSON Scanners
// -----------------------------------------------------------------------------

namespace detail {

inline bool is_ws(char c) noexcept {
  return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

inline int hex_digit(char c) noexcept {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
  if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
  return -1;
}

inline bool parse_hex4(const std::string& s, size_t& p, size_t end, uint32_t& out) noexcept {
  if (end - p < 4u) return false;
  uint32_t v = 0u;
  for (int i = 0; i < 4; ++i) {
    const int d = hex_digit(s[p++]);
    if (d < 0) return false;
    v = (v << 4) | static_cast<uint32_t>(d);
  }
  out = v;
  return true;
}

inline void append_utf8(std::string& out, uint32_t cp) {
  if (cp <= 0x7Fu) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FFu) {
    out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp <= 0xFFFFu) {
    out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else {
    out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  }
}

inline bool is_delim(char c) noexcept {
  return is_ws(c) || c == ',' || c == '}' || c == ']';
}

inline bool scan_number_token(
    const std::string& s, size_t& p, size_t end, std::string& tok, bool allow_float) {
  const size_t start = p;
  if (p < end && s[p] == '-') ++p;
  if (p >= end) return false;
  if (s[p] == '0') {
    ++p;
  } else if (s[p] >= '1' && s[p] <= '9') {
    while (p < end && s[p] >= '0' && s[p] <= '9') ++p;
  } else {
    return false;
  }
  if (allow_float) {
    if (p < end && s[p] == '.') {
      ++p;
      if (p >= end || s[p] < '0' || s[p] > '9') return false;
      while (p < end && s[p] >= '0' && s[p] <= '9') ++p;
    }
    if (p < end && (s[p] == 'e' || s[p] == 'E')) {
      ++p;
      if (p < end && (s[p] == '+' || s[p] == '-')) ++p;
      if (p >= end || s[p] < '0' || s[p] > '9') return false;
      while (p < end && s[p] >= '0' && s[p] <= '9') ++p;
    }
  }
  if (p < end && !is_delim(s[p])) return false;
  tok.assign(s, start, p - start);
  return true;
}

inline uint64_t decode_u64_le(const uint8_t b[8]) noexcept {
  return static_cast<uint64_t>(b[0]) |
         (static_cast<uint64_t>(b[1]) << 8) |
         (static_cast<uint64_t>(b[2]) << 16) |
         (static_cast<uint64_t>(b[3]) << 24) |
         (static_cast<uint64_t>(b[4]) << 32) |
         (static_cast<uint64_t>(b[5]) << 40) |
         (static_cast<uint64_t>(b[6]) << 48) |
         (static_cast<uint64_t>(b[7]) << 56);
}

}  // namespace detail

inline void skip_ws(const std::string& s, size_t& p, size_t end) noexcept {
  while (p < end && detail::is_ws(s[p])) ++p;
}

inline void skip_ws(const std::string& s, size_t& p) noexcept {
  skip_ws(s, p, s.size());
}

inline bool parse_json_string(const std::string& s, size_t& p, size_t end, std::string& out) {
  skip_ws(s, p, end);
  if (p >= end || s[p] != '"') return false;
  ++p;
  out.clear();
  while (p < end) {
    const unsigned char uch = static_cast<unsigned char>(s[p++]);
    if (uch == '"') return true;
    if (uch < 0x20u) return false;
    if (uch == '\\') {
      if (p >= end) return false;
      const char esc = s[p++];
      switch (esc) {
        case '"':  out.push_back('"');  break;
        case '\\': out.push_back('\\'); break;
        case '/':  out.push_back('/');  break;
        case 'b':  out.push_back('\b'); break;
        case 'f':  out.push_back('\f'); break;
        case 'n':  out.push_back('\n'); break;
        case 'r':  out.push_back('\r'); break;
        case 't':  out.push_back('\t'); break;
        case 'u': {
          uint32_t cp = 0u;
          if (!detail::parse_hex4(s, p, end, cp)) return false;
          if (cp >= 0xD800u && cp <= 0xDBFFu) {
            if (end - p < 2u || s[p] != '\\' || s[p + 1u] != 'u') return false;
            p += 2u;
            uint32_t low = 0u;
            if (!detail::parse_hex4(s, p, end, low)) return false;
            if (low < 0xDC00u || low > 0xDFFFu) return false;
            cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
          } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
            return false;
          }
          detail::append_utf8(out, cp);
          break;
        }
        default:
          return false;
      }
    } else {
      out.push_back(static_cast<char>(uch));
    }
  }
  return false;
}

inline bool parse_json_string(const std::string& s, size_t& p, std::string& out) {
  return parse_json_string(s, p, s.size(), out);
}

inline bool parse_json_int64(const std::string& s, size_t& p, size_t end, int64_t& out) {
  skip_ws(s, p, end);
  std::string tok;
  if (!detail::scan_number_token(s, p, end, tok, false)) return false;
  errno = 0;
  char* ep = nullptr;
  const long long v = std::strtoll(tok.c_str(), &ep, 10);
  if (errno == ERANGE || ep != tok.c_str() + tok.size()) return false;
  out = static_cast<int64_t>(v);
  return true;
}

inline bool parse_json_int64(const std::string& s, size_t& p, int64_t& out) {
  return parse_json_int64(s, p, s.size(), out);
}

inline bool parse_json_uint64(const std::string& s, size_t& p, size_t end, uint64_t& out) {
  skip_ws(s, p, end);
  if (p >= end || s[p] == '-') return false;
  std::string tok;
  if (!detail::scan_number_token(s, p, end, tok, false)) return false;
  errno = 0;
  char* ep = nullptr;
  const unsigned long long v = std::strtoull(tok.c_str(), &ep, 10);
  if (errno == ERANGE || ep != tok.c_str() + tok.size()) return false;
  out = static_cast<uint64_t>(v);
  return true;
}

inline bool parse_json_uint64(const std::string& s, size_t& p, uint64_t& out) {
  return parse_json_uint64(s, p, s.size(), out);
}

inline bool parse_json_double(const std::string& s, size_t& p, size_t end, double& out) {
  skip_ws(s, p, end);
  std::string tok;
  if (!detail::scan_number_token(s, p, end, tok, true)) return false;
  errno = 0;
  char* ep = nullptr;
  const double v = std::strtod(tok.c_str(), &ep);
  if (ep != tok.c_str() + tok.size()) return false;
  if (!std::isfinite(v)) return false;
  out = v;
  return true;
}

inline bool parse_json_double(const std::string& s, size_t& p, double& out) {
  return parse_json_double(s, p, s.size(), out);
}

inline bool skip_json_value(const std::string& s, size_t& p, size_t end) {
  skip_ws(s, p, end);
  if (p >= end) return false;
  const char c = s[p];
  if (c == '"') {
    std::string dummy;
    return parse_json_string(s, p, end, dummy);
  }
  if (c == '{' || c == '[') {
    std::vector<char> stack;
    stack.reserve(16);
    while (p < end) {
      const char ch = s[p++];
      if (ch == '"') {
        --p;
        std::string dummy;
        if (!parse_json_string(s, p, end, dummy)) return false;
      } else if (ch == '{' || ch == '[') {
        stack.push_back((ch == '{') ? '}' : ']');
      } else if (ch == '}' || ch == ']') {
        if (stack.empty() || stack.back() != ch) return false;
        stack.pop_back();
        if (stack.empty()) return true;
      }
    }
    return false;
  }
  const size_t start = p;
  while (p < end && !detail::is_delim(s[p])) ++p;
  return p > start;
}

inline bool skip_json_value(const std::string& s, size_t& p) {
  return skip_json_value(s, p, s.size());
}

namespace detail {

inline bool find_object_value_span(
    const std::string& s,
    size_t             obj_beg,
    size_t             obj_end,
    const char*        target_key,
    size_t&            val_beg,
    size_t&            val_end) {
  if (!target_key) return false;
  size_t p = obj_beg;
  skip_ws(s, p, obj_end);
  if (p >= obj_end || s[p] != '{') return false;
  ++p;
  bool first = true;
  while (p < obj_end) {
    skip_ws(s, p, obj_end);
    if (p >= obj_end) return false;
    if (s[p] == '}') return false;
    if (!first) {
      if (s[p] != ',') return false;
      ++p;
      skip_ws(s, p, obj_end);
    }
    first = false;
    std::string key;
    if (!parse_json_string(s, p, obj_end, key)) return false;
    skip_ws(s, p, obj_end);
    if (p >= obj_end || s[p] != ':') return false;
    ++p;
    skip_ws(s, p, obj_end);
    const size_t vb = p;
    if (!skip_json_value(s, p, obj_end)) return false;
    const size_t ve = p;
    if (key == target_key) {
      val_beg = vb;
      val_end = ve;
      return true;
    }
  }
  return false;
}

}  // namespace detail

inline bool extract_json_object(
    const std::string& s,
    size_t             obj_beg,
    size_t             obj_end,
    const char*        target_key,
    size_t&            out_beg,
    size_t&            out_end) {
  size_t vb = 0u, ve = 0u;
  if (!detail::find_object_value_span(s, obj_beg, obj_end, target_key, vb, ve)) return false;
  if (vb >= ve || s[vb] != '{') return false;
  out_beg = vb;
  out_end = ve;
  return true;
}

inline bool extract_json_object(
    const std::string& json,
    const std::string& target_key,
    std::string&       out_obj) {
  size_t ob = 0u, oe = 0u;
  if (!extract_json_object(json, 0u, json.size(), target_key.c_str(), ob, oe)) return false;
  out_obj.assign(json, ob, oe - ob);
  return true;
}

inline bool read_json_int(
    const std::string& s,
    size_t             obj_beg,
    size_t             obj_end,
    const char*        target_key,
    int64_t&           out) {
  size_t vb = 0u, ve = 0u;
  if (!detail::find_object_value_span(s, obj_beg, obj_end, target_key, vb, ve)) return false;
  size_t p = vb;
  int64_t v = 0;
  if (!parse_json_int64(s, p, ve, v)) return false;
  skip_ws(s, p, ve);
  if (p != ve) return false;
  out = v;
  return true;
}

inline bool read_json_int(
    const std::string& s,
    size_t             obj_beg,
    size_t             obj_end,
    const char*        target_key,
    int32_t&           out) {
  int64_t v = 0;
  if (!read_json_int(s, obj_beg, obj_end, target_key, v)) return false;
  if (v < static_cast<int64_t>(std::numeric_limits<int32_t>::min()) ||
      v > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
    return false;
  }
  out = static_cast<int32_t>(v);
  return true;
}

inline bool read_json_float(
    const std::string& s,
    size_t             obj_beg,
    size_t             obj_end,
    const char*        target_key,
    float&             out) {
  size_t vb = 0u, ve = 0u;
  if (!detail::find_object_value_span(s, obj_beg, obj_end, target_key, vb, ve)) return false;
  size_t p = vb;
  double v = 0.0;
  if (!parse_json_double(s, p, ve, v)) return false;
  skip_ws(s, p, ve);
  if (p != ve) return false;
  const float fv = static_cast<float>(v);
  if (!std::isfinite(fv)) return false;
  out = fv;
  return true;
}

inline bool read_json_int_array(
    const std::string&    s,
    size_t&               p,
    size_t                end,
    std::vector<int64_t>& out) {
  skip_ws(s, p, end);
  if (p >= end || s[p] != '[') return false;
  ++p;
  out.clear();
  bool first = true;
  while (p < end) {
    skip_ws(s, p, end);
    if (p >= end) return false;
    if (s[p] == ']') {
      ++p;
      return true;
    }
    if (!first) {
      if (s[p] != ',') return false;
      ++p;
      skip_ws(s, p, end);
      if (p >= end || s[p] == ']') return false;
    }
    first = false;
    int64_t v = 0;
    if (!parse_json_int64(s, p, end, v)) return false;
    out.push_back(v);
  }
  return false;
}

inline bool read_json_int_array(
    const std::string&    s,
    size_t&               p,
    std::vector<int64_t>& out) {
  return read_json_int_array(s, p, s.size(), out);
}

inline bool parse_json_u64_array(
    const std::string&     s,
    size_t&                p,
    size_t                 end,
    std::vector<uint64_t>& out) {
  skip_ws(s, p, end);
  if (p >= end || s[p] != '[') return false;
  ++p;
  out.clear();
  bool first = true;
  while (p < end) {
    skip_ws(s, p, end);
    if (p >= end) return false;
    if (s[p] == ']') {
      ++p;
      return true;
    }
    if (!first) {
      if (s[p] != ',') return false;
      ++p;
      skip_ws(s, p, end);
      if (p >= end || s[p] == ']') return false;
    }
    first = false;
    uint64_t v = 0u;
    if (!parse_json_uint64(s, p, end, v)) return false;
    out.push_back(v);
  }
  return false;
}

inline bool parse_json_string_map(
    const std::string&                             s,
    size_t                                         obj_beg,
    size_t                                         obj_end,
    std::unordered_map<std::string, std::string>&  out) {
  size_t p = obj_beg;
  skip_ws(s, p, obj_end);
  if (p >= obj_end || s[p] != '{') return false;
  ++p;
  bool first = true;
  while (p < obj_end) {
    skip_ws(s, p, obj_end);
    if (p >= obj_end) return false;
    if (s[p] == '}') {
      ++p;
      return true;
    }
    if (!first) {
      if (s[p] != ',') return false;
      ++p;
      skip_ws(s, p, obj_end);
      if (p >= obj_end || s[p] == '}') return false;
    }
    first = false;
    std::string key, val;
    if (!parse_json_string(s, p, obj_end, key)) return false;
    skip_ws(s, p, obj_end);
    if (p >= obj_end || s[p] != ':') return false;
    ++p;
    if (!parse_json_string(s, p, obj_end, val)) return false;
    out.emplace(std::move(key), std::move(val));
  }
  return false;
}

// -----------------------------------------------------------------------------
// Safetensors Header Metadata & Parser
// -----------------------------------------------------------------------------

struct SafeTensorMeta {
  int32_t              shard_idx   = -1;
  std::string          dtype;
  std::vector<int64_t> shape;
  uint64_t             off_begin   = 0u;
  uint64_t             off_end     = 0u;
  uint64_t             file_offset = 0u;
  uint64_t             byte_length = 0u;

  uint64_t numel() const noexcept {
    if (shape.empty()) return 0u;
    uint64_t n = 1u;
    for (int64_t d : shape) {
      if (d < 0) return 0u;
      n *= static_cast<uint64_t>(d);
    }
    return n;
  }
};

inline bool parse_safetensors_header(
    const std::string&                               json_str,
    std::unordered_map<std::string, SafeTensorMeta>& out,
    const std::function<bool(const std::string&)>&   key_filter = {},
    uint64_t                                         data_base  = 0u,
    int32_t                                          shard_idx  = -1) {
  size_t p = 0u;
  const size_t end = json_str.size();
  skip_ws(json_str, p, end);
  if (p >= end || json_str[p] != '{') return false;
  ++p;

  bool closed = false;
  bool first  = true;
  while (p < end) {
    skip_ws(json_str, p, end);
    if (p >= end) return false;
    if (json_str[p] == '}') {
      ++p;
      closed = true;
      break;
    }
    if (!first) {
      if (json_str[p] != ',') return false;
      ++p;
      skip_ws(json_str, p, end);
      if (p >= end || json_str[p] == '}') return false;
    }
    first = false;

    std::string tname;
    if (!parse_json_string(json_str, p, end, tname)) return false;
    skip_ws(json_str, p, end);
    if (p >= end || json_str[p] != ':') return false;
    ++p;
    skip_ws(json_str, p, end);

    if (tname == "__metadata__" || (key_filter && !key_filter(tname))) {
      if (!skip_json_value(json_str, p, end)) return false;
      continue;
    }

    if (p >= end || json_str[p] != '{') return false;
    ++p;

    SafeTensorMeta info{};
    info.shard_idx   = shard_idx;
    bool has_dtype   = false;
    bool has_shape   = false;
    bool has_offsets = false;
    bool entry_first = true;
    bool entry_done  = false;

    while (p < end) {
      skip_ws(json_str, p, end);
      if (p >= end) return false;
      if (json_str[p] == '}') {
        ++p;
        entry_done = true;
        break;
      }
      if (!entry_first) {
        if (json_str[p] != ',') return false;
        ++p;
        skip_ws(json_str, p, end);
        if (p >= end || json_str[p] == '}') return false;
      }
      entry_first = false;

      std::string fkey;
      if (!parse_json_string(json_str, p, end, fkey)) return false;
      skip_ws(json_str, p, end);
      if (p >= end || json_str[p] != ':') return false;
      ++p;
      skip_ws(json_str, p, end);

      if (fkey == "dtype") {
        if (!parse_json_string(json_str, p, end, info.dtype)) return false;
        has_dtype = true;
      } else if (fkey == "shape") {
        std::vector<uint64_t> sh;
        if (!parse_json_u64_array(json_str, p, end, sh)) return false;
        info.shape.clear();
        info.shape.reserve(sh.size());
        const uint64_t max_i64 = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
        for (uint64_t d : sh) {
          if (d > max_i64) return false;
          info.shape.push_back(static_cast<int64_t>(d));
        }
        has_shape = true;
      } else if (fkey == "data_offsets") {
        std::vector<uint64_t> offs;
        if (!parse_json_u64_array(json_str, p, end, offs) || offs.size() != 2u) return false;
        if (offs[1] < offs[0]) return false;
        info.off_begin = offs[0];
        info.off_end   = offs[1];
        has_offsets    = true;
      } else {
        if (!skip_json_value(json_str, p, end)) return false;
      }
    }

    if (!entry_done || !has_dtype || !has_shape || !has_offsets) return false;
    if (info.off_begin > UINT64_MAX - data_base) return false;
    info.file_offset = data_base + info.off_begin;
    info.byte_length = info.off_end - info.off_begin;
    out.emplace(std::move(tname), std::move(info));
  }

  if (!closed) return false;
  skip_ws(json_str, p, end);
  return p == end;
}

#if !defined(_WIN32)
inline bool parse_safetensors_header_from_fd(
    int                                              fd,
    std::unordered_map<std::string, SafeTensorMeta>& out,
    const std::function<bool(const std::string&)>&   key_filter       = {},
    int32_t                                          shard_idx        = -1,
    uint64_t*                                        out_data_base    = nullptr,
    uint64_t                                         max_header_bytes = kDefaultMaxHeaderBytes) {
  if (fd < 0) return false;
  uint8_t len_buf[8] = {};
  if (!pread_all(fd, len_buf, sizeof(len_buf), 0u)) return false;
  const uint64_t hdr_len = detail::decode_u64_le(len_buf);
  if (hdr_len == 0u || hdr_len > max_header_bytes || hdr_len > UINT64_MAX - 8u) return false;

  std::string hdr(static_cast<size_t>(hdr_len), '\0');
  if (!pread_all(fd, hdr.data(), static_cast<size_t>(hdr_len), 8u)) return false;
  const uint64_t data_base = 8u + hdr_len;
  if (!parse_safetensors_header(hdr, out, key_filter, data_base, shard_idx)) return false;
  if (out_data_base) *out_data_base = data_base;
  return true;
}
#endif

inline bool parse_safetensors_header_from_fp(
    FILE*                                            fp,
    std::unordered_map<std::string, SafeTensorMeta>& out,
    const std::function<bool(const std::string&)>&   key_filter       = {},
    int32_t                                          shard_idx        = -1,
    uint64_t*                                        out_data_base    = nullptr,
    uint64_t                                         max_header_bytes = kDefaultMaxHeaderBytes) {
  if (!fp) return false;
#if defined(_WIN32)
  if (std::fseek(fp, 0, SEEK_SET) != 0) return false;
#else
  if (::fseeko(fp, 0, SEEK_SET) != 0) return false;
#endif
  uint8_t len_buf[8] = {};
  if (std::fread(len_buf, 1, sizeof(len_buf), fp) != sizeof(len_buf)) return false;
  const uint64_t hdr_len = detail::decode_u64_le(len_buf);
  if (hdr_len == 0u || hdr_len > max_header_bytes || hdr_len > UINT64_MAX - 8u) return false;

  std::string hdr(static_cast<size_t>(hdr_len), '\0');
  if (std::fread(hdr.data(), 1, static_cast<size_t>(hdr_len), fp) != static_cast<size_t>(hdr_len)) {
    return false;
  }
  const uint64_t data_base = 8u + hdr_len;
  if (!parse_safetensors_header(hdr, out, key_filter, data_base, shard_idx)) return false;
  if (out_data_base) *out_data_base = data_base;
  return true;
}

inline bool parse_safetensors_header_from_path(
    const std::string&                               path,
    std::unordered_map<std::string, SafeTensorMeta>& out,
    const std::function<bool(const std::string&)>&   key_filter       = {},
    int32_t                                          shard_idx        = -1,
    uint64_t*                                        out_data_base    = nullptr,
    uint64_t                                         max_header_bytes = kDefaultMaxHeaderBytes) {
#if !defined(_WIN32)
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) return false;
  auto fd_guard = make_scope_exit([fd]() { ::close(fd); });
  return parse_safetensors_header_from_fd(
      fd, out, key_filter, shard_idx, out_data_base, max_header_bytes);
#else
  FILE* fp = std::fopen(path.c_str(), "rb");
  if (!fp) return false;
  auto fp_guard = make_scope_exit([fp]() { std::fclose(fp); });
  return parse_safetensors_header_from_fp(
      fp, out, key_filter, shard_idx, out_data_base, max_header_bytes);
#endif
}

}  // namespace safetensors_json
}  // namespace strata
