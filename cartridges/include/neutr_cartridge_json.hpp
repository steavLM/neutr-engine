// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once
// Zero-dependency C++20 RFC 8259 JSON parser & serializer for NeuTR Cartridges.
// Includes strict UTF-8 / \uXXXX surrogate pair decoding and nesting-depth guard.

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace neutr {
namespace json {

struct Value {
  enum class Kind { Null, Bool, Int, Float, String, Array, Object };

  Kind kind = Kind::Null;
  bool b = false;
  int64_t i = 0;
  double f = 0.0;
  std::string s;
  std::vector<Value> arr;
  std::map<std::string, Value> obj;

  Value() = default;
  Value(std::nullptr_t) : kind(Kind::Null) {}
  Value(bool v) : kind(Kind::Bool), b(v) {}
  Value(int v) : kind(Kind::Int), i(v), f(static_cast<double>(v)) {}
  Value(int64_t v) : kind(Kind::Int), i(v), f(static_cast<double>(v)) {}
  Value(size_t v) : kind(Kind::Int), i(static_cast<int64_t>(v)), f(static_cast<double>(v)) {}
  Value(double v) : kind(Kind::Float), f(v) {}
  Value(const char* v) : kind(Kind::String), s(v ? v : "") {}
  Value(std::string v) : kind(Kind::String), s(std::move(v)) {}
  Value(std::string_view v) : kind(Kind::String), s(v) {}
  Value(std::vector<Value> v) : kind(Kind::Array), arr(std::move(v)) {}
  Value(std::map<std::string, Value> v) : kind(Kind::Object), obj(std::move(v)) {}

  static Value array() {
    Value v;
    v.kind = Kind::Array;
    return v;
  }
  static Value object() {
    Value v;
    v.kind = Kind::Object;
    return v;
  }

  bool is_null() const { return kind == Kind::Null; }
  bool is_bool() const { return kind == Kind::Bool; }
  bool is_number() const { return kind == Kind::Int || kind == Kind::Float; }
  bool is_string() const { return kind == Kind::String; }
  bool is_array() const { return kind == Kind::Array; }
  bool is_object() const { return kind == Kind::Object; }

  double as_double(double def = 0.0) const {
    if (kind == Kind::Float) return f;
    if (kind == Kind::Int) return static_cast<double>(i);
    return def;
  }
  int64_t as_int(int64_t def = 0) const {
    if (kind == Kind::Int) return i;
    if (kind == Kind::Float) return static_cast<int64_t>(f);
    return def;
  }
  bool as_bool(bool def = false) const {
    if (kind == Kind::Bool) return b;
    return def;
  }
  const std::string& as_string() const {
    static const std::string empty;
    return kind == Kind::String ? s : empty;
  }

  bool has(const std::string& k) const {
    return kind == Kind::Object && obj.find(k) != obj.end();
  }
  const Value& get(const std::string& k) const {
    static const Value null_v;
    if (kind != Kind::Object) return null_v;
    auto it = obj.find(k);
    return it == obj.end() ? null_v : it->second;
  }
  Value& operator[](const std::string& k) {
    if (kind != Kind::Object) {
      kind = Kind::Object;
      obj.clear();
    }
    return obj[k];
  }
  void push_back(Value v) {
    if (kind != Kind::Array) {
      kind = Kind::Array;
      arr.clear();
    }
    arr.push_back(std::move(v));
  }
};

inline void append_utf8(std::string& out, uint32_t cp) {
  if (cp <= 0x7Fu) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FFu) {
    out.push_back(static_cast<char>(0xC0u | ((cp >> 6) & 0x1Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp <= 0xFFFFu) {
    out.push_back(static_cast<char>(0xE0u | ((cp >> 12) & 0x0Fu)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp <= 0x10FFFFu) {
    out.push_back(static_cast<char>(0xF0u | ((cp >> 18) & 0x07u)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  }
}

inline void escape_string(const std::string& in, std::string& out) {
  out.push_back('"');
  for (unsigned char c : in) {
    switch (c) {
      case '"':  out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20u) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  out.push_back('"');
}

inline void dump_into(const Value& v, std::string& out) {
  switch (v.kind) {
    case Value::Kind::Null:
      out += "null";
      return;
    case Value::Kind::Bool:
      out += (v.b ? "true" : "false");
      return;
    case Value::Kind::Int:
      out += std::to_string(v.i);
      return;
    case Value::Kind::Float: {
      if (!std::isfinite(v.f)) {
        out += "null";
        return;
      }
      char buf[64];
      std::snprintf(buf, sizeof(buf), "%.10g", v.f);
      out += buf;
      return;
    }
    case Value::Kind::String:
      escape_string(v.s, out);
      return;
    case Value::Kind::Array:
      out.push_back('[');
      for (size_t i = 0; i < v.arr.size(); ++i) {
        if (i) out.push_back(',');
        dump_into(v.arr[i], out);
      }
      out.push_back(']');
      return;
    case Value::Kind::Object: {
      out.push_back('{');
      bool first = true;
      for (const auto& [k, val] : v.obj) {
        if (!first) out.push_back(',');
        first = false;
        escape_string(k, out);
        out.push_back(':');
        dump_into(val, out);
      }
      out.push_back('}');
      return;
    }
  }
}

inline std::string dump(const Value& v) {
  std::string out;
  out.reserve(256);
  dump_into(v, out);
  return out;
}

class Parser {
 public:
  explicit Parser(std::string_view src) : src_(src), pos_(0) {}

  Value parse() {
    skip_ws();
    Value v = parse_value();
    skip_ws();
    if (pos_ != src_.size()) {
      throw std::runtime_error("JSON: unexpected trailing data");
    }
    return v;
  }

 private:
  std::string_view src_;
  size_t pos_;
  int depth_ = 0;
  static constexpr int kMaxDepth = 64;

  struct DepthGuard {
    int& d;
    ~DepthGuard() { --d; }
  };

  void skip_ws() {
    while (pos_ < src_.size() &&
           (src_[pos_] == ' ' || src_[pos_] == '\t' || src_[pos_] == '\r' || src_[pos_] == '\n')) {
      ++pos_;
    }
  }

  char peek() const { return pos_ < src_.size() ? src_[pos_] : '\0'; }
  char get() { return pos_ < src_.size() ? src_[pos_++] : '\0'; }

  uint32_t parse_hex4() {
    if (pos_ + 4 > src_.size()) throw std::runtime_error("JSON: truncated \\u escape");
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
      char c = src_[pos_++];
      v <<= 4;
      if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(10 + c - 'a');
      else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(10 + c - 'A');
      else throw std::runtime_error("JSON: invalid hex in \\u escape");
    }
    return v;
  }

  std::string parse_string() {
    if (get() != '"') throw std::runtime_error("JSON: expected '\"'");
    std::string out;
    while (pos_ < src_.size()) {
      char c = get();
      if (c == '"') return out;
      if (c == '\\') {
        if (pos_ >= src_.size()) throw std::runtime_error("JSON: unterminated escape");
        char e = get();
        switch (e) {
          case '"':  out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/':  out.push_back('/'); break;
          case 'b':  out.push_back('\b'); break;
          case 'f':  out.push_back('\f'); break;
          case 'n':  out.push_back('\n'); break;
          case 'r':  out.push_back('\r'); break;
          case 't':  out.push_back('\t'); break;
          case 'u': {
            uint32_t cp = parse_hex4();
            if (cp >= 0xD800u && cp <= 0xDBFFu) {
              size_t saved_pos = pos_;
              bool paired = false;
              if (pos_ + 6 <= src_.size() && src_[pos_] == '\\' && src_[pos_ + 1] == 'u') {
                pos_ += 2;
                uint32_t lo = parse_hex4();
                if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                  cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                  paired = true;
                } else {
                  pos_ = saved_pos;
                }
              }
              if (!paired) cp = 0xFFFDu;
            } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
              cp = 0xFFFDu;
            }
            append_utf8(out, cp);
            break;
          }
          default:
            out.push_back(e);
            break;
        }
      } else {
        out.push_back(c);
      }
    }
    throw std::runtime_error("JSON: unterminated string");
  }

  Value parse_number() {
    size_t start = pos_;
    if (peek() == '-') ++pos_;
    if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
      throw std::runtime_error("JSON: invalid number (expected digit)");
    }
    if (src_[pos_] == '0') {
      ++pos_;
      if (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
        throw std::runtime_error("JSON: invalid number (leading zero)");
      }
    } else {
      while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) ++pos_;
    }
    bool is_float = false;
    if (peek() == '.') {
      is_float = true;
      ++pos_;
      if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
        throw std::runtime_error("JSON: invalid number (expected digit after '.')");
      }
      while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) ++pos_;
    }
    if (peek() == 'e' || peek() == 'E') {
      is_float = true;
      ++pos_;
      if (peek() == '+' || peek() == '-') ++pos_;
      if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
        throw std::runtime_error("JSON: invalid number (expected digit in exponent)");
      }
      while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) ++pos_;
    }
    if (pos_ < src_.size()) {
      unsigned char next = static_cast<unsigned char>(src_[pos_]);
      if (next == '.' || next == 'e' || next == 'E' || std::isalnum(next)) {
        throw std::runtime_error("JSON: invalid number suffix");
      }
    }
    std::string tok(src_.substr(start, pos_ - start));
    if (!is_float) {
      errno = 0;
      char* end = nullptr;
      long long v = std::strtoll(tok.c_str(), &end, 10);
      if (errno == 0 && end && *end == '\0') return Value(static_cast<int64_t>(v));
    }
    errno = 0;
    char* end = nullptr;
    double dv = std::strtod(tok.c_str(), &end);
    if (!end || *end != '\0' || !std::isfinite(dv)) {
      throw std::runtime_error("JSON: invalid or out-of-range float");
    }
    return Value(dv);
  }

  Value parse_array() {
    if (++depth_ > kMaxDepth) throw std::runtime_error("JSON: max nesting depth exceeded");
    DepthGuard g{depth_};
    get();
    Value arr = Value::array();
    skip_ws();
    if (peek() == ']') {
      get();
      return arr;
    }
    while (true) {
      skip_ws();
      arr.push_back(parse_value());
      skip_ws();
      char c = get();
      if (c == ']') return arr;
      if (c != ',') throw std::runtime_error("JSON: expected ',' or ']'");
    }
  }

  Value parse_object() {
    if (++depth_ > kMaxDepth) throw std::runtime_error("JSON: max nesting depth exceeded");
    DepthGuard g{depth_};
    get();
    Value obj = Value::object();
    skip_ws();
    if (peek() == '}') {
      get();
      return obj;
    }
    while (true) {
      skip_ws();
      std::string key = parse_string();
      skip_ws();
      if (get() != ':') throw std::runtime_error("JSON: expected ':'");
      skip_ws();
      obj[key] = parse_value();
      skip_ws();
      char c = get();
      if (c == '}') return obj;
      if (c != ',') throw std::runtime_error("JSON: expected ',' or '}'");
    }
  }

  Value parse_value() {
    skip_ws();
    char c = peek();
    if (c == '"') return Value(parse_string());
    if (c == '{') return parse_object();
    if (c == '[') return parse_array();
    if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) return parse_number();
    if (src_.substr(pos_, 4) == "true")  { pos_ += 4; return Value(true); }
    if (src_.substr(pos_, 5) == "false") { pos_ += 5; return Value(false); }
    if (src_.substr(pos_, 4) == "null")  { pos_ += 4; return Value(nullptr); }
    throw std::runtime_error(std::string("JSON: unexpected char '") + c + "'");
  }
};

inline Value parse(std::string_view src) {
  return Parser(src).parse();
}

}  // namespace json
}  // namespace neutr
