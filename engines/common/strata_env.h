// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// strata_env.h — Strict Zero-Dependency C11/C++17 Environment Variable Parsers
// =============================================================================
// Header-only helpers safe inside C11, C++17/20, CUDA/HIP, Zig @cImport, and
// C++ static-local lambda initializers. No heap allocation, no exceptions, and
// locale-independent ASCII whitespace/case handling.
// =============================================================================
#pragma once

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

static inline bool strata_env_is_ascii_space_(unsigned char c) {
  return (c == ' ') || (c == '\t') || (c == '\n') ||
         (c == '\r') || (c == '\v') || (c == '\f');
}

static inline unsigned char strata_env_tolower_ascii_(unsigned char c) {
  return (c >= (unsigned char)'A' && c <= (unsigned char)'Z')
             ? (unsigned char)(c + ((unsigned char)'a' - (unsigned char)'A'))
             : c;
}

static inline bool strata_env_trim_span_(const char* raw,
                                         const char** out_begin,
                                         size_t* out_len) {
  if (raw == NULL) {
    *out_begin = NULL;
    *out_len = 0u;
    return false;
  }
  const char* begin = raw;
  while (*begin != '\0' && strata_env_is_ascii_space_((unsigned char)*begin)) {
    ++begin;
  }
  if (*begin == '\0') {
    *out_begin = NULL;
    *out_len = 0u;
    return false;
  }
  const char* end = begin + strlen(begin);
  while (end > begin && strata_env_is_ascii_space_((unsigned char)end[-1])) {
    --end;
  }
  *out_begin = begin;
  *out_len = (size_t)(end - begin);
  return true;
}

static inline bool strata_env_ieq_span_(const char* span,
                                        size_t len,
                                        const char* lower_lit) {
  if (strlen(lower_lit) != len) {
    return false;
  }
  for (size_t i = 0u; i < len; ++i) {
    if (strata_env_tolower_ascii_((unsigned char)span[i]) !=
        (unsigned char)lower_lit[i]) {
      return false;
    }
  }
  return true;
}

// Parse boolean environment variable.
// Truthy (case-insensitive, trimmed): "1", "true", "yes", "on".
// Falsy  (case-insensitive, trimmed): "0", "false", "no", "off".
// Unset, empty, whitespace-only, or any other value returns default_val.
static inline bool strata_env_bool(const char* name, bool default_val) {
  if (name == NULL || name[0] == '\0') {
    return default_val;
  }
  const char* span = NULL;
  size_t len = 0u;
  if (!strata_env_trim_span_(getenv(name), &span, &len)) {
    return default_val;
  }
  if (strata_env_ieq_span_(span, len, "1") ||
      strata_env_ieq_span_(span, len, "true") ||
      strata_env_ieq_span_(span, len, "yes") ||
      strata_env_ieq_span_(span, len, "on")) {
    return true;
  }
  if (strata_env_ieq_span_(span, len, "0") ||
      strata_env_ieq_span_(span, len, "false") ||
      strata_env_ieq_span_(span, len, "no") ||
      strata_env_ieq_span_(span, len, "off")) {
    return false;
  }
  return default_val;
}

// Parse strict base-10 int32_t environment variable clamped to [min_val, max_val].
// Unset, empty, whitespace-only, invalid/trailing chars, int32_t/long overflow,
// or min_val > max_val returns default_val.
static inline int32_t strata_env_int(const char* name,
                                     int32_t default_val,
                                     int32_t min_val,
                                     int32_t max_val) {
  if (name == NULL || name[0] == '\0' || min_val > max_val) {
    return default_val;
  }
  const char* span = NULL;
  size_t len = 0u;
  if (!strata_env_trim_span_(getenv(name), &span, &len)) {
    return default_val;
  }
  const char* end = span + len;
  errno = 0;
  char* endptr = NULL;
  const long v = strtol(span, &endptr, 10);
  if (endptr == span || endptr != end || errno == ERANGE ||
      v < (long)INT32_MIN || v > (long)INT32_MAX) {
    return default_val;
  }
  if (v < (long)min_val) {
    return min_val;
  }
  if (v > (long)max_val) {
    return max_val;
  }
  return (int32_t)v;
}

// Parse strict finite float environment variable clamped to [min_val, max_val].
// Unset, empty, whitespace-only, invalid/trailing chars, ERANGE overflow/underflow,
// non-finite values (NaN/Inf), or invalid bounds (min_val > max_val / NaN)
// returns default_val.
static inline float strata_env_float(const char* name,
                                     float default_val,
                                     float min_val,
                                     float max_val) {
  if (name == NULL || name[0] == '\0' || !(min_val <= max_val)) {
    return default_val;
  }
  const char* span = NULL;
  size_t len = 0u;
  if (!strata_env_trim_span_(getenv(name), &span, &len)) {
    return default_val;
  }
  const char* end = span + len;
  errno = 0;
  char* endptr = NULL;
  const float v = strtof(span, &endptr);
  if (endptr == span || endptr != end || errno == ERANGE || !isfinite(v)) {
    return default_val;
  }
  if (v < min_val) {
    return min_val;
  }
  if (v > max_val) {
    return max_val;
  }
  return v;
}

// Return raw environment string if set and non-blank (contains at least one
// non-whitespace ASCII character); otherwise return default_val.
static inline const char* strata_env_str(const char* name,
                                         const char* default_val) {
  if (name == NULL || name[0] == '\0') {
    return default_val;
  }
  const char* raw = getenv(name);
  const char* span = NULL;
  size_t len = 0u;
  if (!strata_env_trim_span_(raw, &span, &len)) {
    return default_val;
  }
  return raw;
}

#ifdef __cplusplus
}  // extern "C"
#endif
