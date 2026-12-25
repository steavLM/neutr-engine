// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_strata_env.cpp — Host Unit Tests for engines/common/strata_env.h
//
// Build & run:
//   g++ -O2 -std=c++20 -Wall -Wextra -Wpedantic -Werror -Iengines/common
//     tests/common/test_strata_env.cpp -o /tmp/test_strata_env
//   /tmp/test_strata_env
// =============================================================================

#include "strata_env.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace {

int g_checks = 0;
int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
  ++g_checks;
  if (!cond) {
    ++g_failures;
    std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
  }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

struct ScopedEnv {
  const char* name;
  explicit ScopedEnv(const char* n, const char* val) : name(n) {
    if (val == nullptr) {
      ::unsetenv(name);
    } else {
      ::setenv(name, val, 1);
    }
  }
  ~ScopedEnv() { ::unsetenv(name); }
};

void set_env(const char* name, const char* val) {
  if (val == nullptr) {
    ::unsetenv(name);
  } else {
    ::setenv(name, val, 1);
  }
}

void test_null_and_empty_names() {
  CHECK(strata_env_bool(nullptr, true) == true);
  CHECK(strata_env_bool(nullptr, false) == false);
  CHECK(strata_env_bool("", true) == true);
  CHECK(strata_env_bool("", false) == false);

  CHECK(strata_env_int(nullptr, 17, 0, 100) == 17);
  CHECK(strata_env_int("", -5, -10, 10) == -5);

  CHECK(strata_env_float(nullptr, 2.5f, 0.0f, 10.0f) == 2.5f);
  CHECK(strata_env_float("", -1.25f, -5.0f, 5.0f) == -1.25f);

  CHECK(std::strcmp(strata_env_str(nullptr, "fallback"), "fallback") == 0);
  CHECK(strata_env_str(nullptr, nullptr) == nullptr);
  CHECK(std::strcmp(strata_env_str("", "empty_name"), "empty_name") == 0);
}

void test_bool() {
  constexpr const char* kVar = "STRATA_TEST_ENV_BOOL";
  ScopedEnv guard(kVar, nullptr);

  // Unset, empty, whitespace-only preserve default_val.
  const char* fallback_cases[] = {nullptr, "", " ", "   \t\n\r\v\f  "};
  for (const char* v : fallback_cases) {
    set_env(kVar, v);
    CHECK(strata_env_bool(kVar, false) == false);
    CHECK(strata_env_bool(kVar, true) == true);
  }

  // Truthy variants (exact + mixed case + surrounding whitespace).
  const char* truthy[] = {
      "1", "true", "TRUE", "True", "tRuE",
      "yes", "YES", "Yes", "yEs",
      "on", "ON", "On", "oN",
      "  1\t", "\ntrue\r", "\vYES\f", "  On  ",
  };
  for (const char* v : truthy) {
    set_env(kVar, v);
    CHECK(strata_env_bool(kVar, false) == true);
    CHECK(strata_env_bool(kVar, true) == true);
  }

  // Falsy variants (exact + mixed case + surrounding whitespace).
  const char* falsy[] = {
      "0", "false", "FALSE", "False", "fAlSe",
      "no", "NO", "No", "nO",
      "off", "OFF", "Off", "oFf",
      "  0\t", "\nfalse\r", "\vNO\f", "  Off  ",
  };
  for (const char* v : falsy) {
    set_env(kVar, v);
    CHECK(strata_env_bool(kVar, true) == false);
    CHECK(strata_env_bool(kVar, false) == false);
  }

  // Invalid strings preserve default_val.
  const char* invalid[] = {
      "2", "-1", "+1", "-0", "00", "01", "10",
      "y", "n", "t", "f", "maybe", "true1", "false0",
      "on off", "yes!", "0x1", "1.0", "true\tnow",
  };
  for (const char* v : invalid) {
    set_env(kVar, v);
    CHECK(strata_env_bool(kVar, false) == false);
    CHECK(strata_env_bool(kVar, true) == true);
  }
}

void test_int() {
  constexpr const char* kVar = "STRATA_TEST_ENV_INT";
  ScopedEnv guard(kVar, nullptr);

  // Unset, empty, whitespace-only preserve default_val.
  const char* fallback_cases[] = {nullptr, "", " ", "\t \r\n\v\f"};
  for (const char* v : fallback_cases) {
    set_env(kVar, v);
    CHECK(strata_env_int(kVar, 42, 0, 100) == 42);
    CHECK(strata_env_int(kVar, -7, -100, 100) == -7);
  }

  // Valid base-10 integers, sign, leading zeros (not octal!), whitespace.
  struct ValidCase {
    const char* raw;
    int32_t     expected;
  };
  const ValidCase valid[] = {
      {"0", 0},
      {"-0", 0},
      {"+0", 0},
      {"42", 42},
      {"+42", 42},
      {"-42", -42},
      {"08", 8},
      {"010", 10},
      {"  -123\t\n", -123},
      {"\r+999\f", 999},
  };
  for (const ValidCase& c : valid) {
    set_env(kVar, c.raw);
    CHECK(strata_env_int(kVar, 77, -1000, 1000) == c.expected);
  }

  // Clamping and exact endpoints.
  set_env(kVar, "-500");
  CHECK(strata_env_int(kVar, 10, -10, 20) == -10);
  set_env(kVar, "-10");
  CHECK(strata_env_int(kVar, 10, -10, 20) == -10);
  set_env(kVar, "20");
  CHECK(strata_env_int(kVar, 10, -10, 20) == 20);
  set_env(kVar, "500");
  CHECK(strata_env_int(kVar, 10, -10, 20) == 20);

  // Full int32_t bounds accepted and clamped cleanly.
  set_env(kVar, "2147483647");
  CHECK(strata_env_int(kVar, 5, INT32_MIN, INT32_MAX) == INT32_MAX);
  CHECK(strata_env_int(kVar, 5, 0, 100) == 100);
  set_env(kVar, "-2147483648");
  CHECK(strata_env_int(kVar, 5, INT32_MIN, INT32_MAX) == INT32_MIN);
  CHECK(strata_env_int(kVar, 5, 0, 100) == 0);

  // Overflow (int32_t and long) falls back to default_val.
  const char* overflow[] = {
      "2147483648",
      "-2147483649",
      "99999999999999999999999999999999",
      "-99999999999999999999999999999999",
  };
  for (const char* v : overflow) {
    set_env(kVar, v);
    CHECK(strata_env_int(kVar, 33, INT32_MIN, INT32_MAX) == 33);
  }

  // Invalid strings fall back to default_val.
  const char* invalid[] = {
      "abc", "12abc", "12.0", "12.5", "12 34", "0x10", "0X10",
      "+", "-", "--1", "++1", "1e3", "1_000", "42!",
  };
  for (const char* v : invalid) {
    set_env(kVar, v);
    CHECK(strata_env_int(kVar, 55, -1000, 1000) == 55);
  }

  // Invalid range (min_val > max_val) falls back to default_val.
  set_env(kVar, "10");
  CHECK(strata_env_int(kVar, 77, 20, 10) == 77);
}

void test_float() {
  constexpr const char* kVar = "STRATA_TEST_ENV_FLOAT";
  ScopedEnv guard(kVar, nullptr);

  // Unset, empty, whitespace-only preserve default_val.
  const char* fallback_cases[] = {nullptr, "", " ", "\t \r\n\v\f"};
  for (const char* v : fallback_cases) {
    set_env(kVar, v);
    CHECK(strata_env_float(kVar, 1.5f, 0.0f, 10.0f) == 1.5f);
    CHECK(strata_env_float(kVar, -2.25f, -10.0f, 10.0f) == -2.25f);
  }

  // Valid floating-point representations.
  struct ValidCase {
    const char* raw;
    float       expected;
  };
  const ValidCase valid[] = {
      {"0", 0.0f},
      {"-0.0", 0.0f},
      {"+0.5", 0.5f},
      {".25", 0.25f},
      {"3.", 3.0f},
      {"-1.75", -1.75f},
      {"1.5e-3", 1.5e-3f},
      {"-2.5E2", -250.0f},
      {"  1.25\t\n", 1.25f},
  };
  for (const ValidCase& c : valid) {
    set_env(kVar, c.raw);
    const float got = strata_env_float(kVar, 9.0f, -1000.0f, 1000.0f);
    CHECK(std::fabs(got - c.expected) <= 1e-6f);
  }

  // Clamping and exact endpoints.
  set_env(kVar, "-10.5");
  CHECK(strata_env_float(kVar, 0.0f, -2.0f, 5.0f) == -2.0f);
  set_env(kVar, "-2.0");
  CHECK(strata_env_float(kVar, 0.0f, -2.0f, 5.0f) == -2.0f);
  set_env(kVar, "5.0");
  CHECK(strata_env_float(kVar, 0.0f, -2.0f, 5.0f) == 5.0f);
  set_env(kVar, "99.5");
  CHECK(strata_env_float(kVar, 0.0f, -2.0f, 5.0f) == 5.0f);

  // Overflow, non-finite, and invalid strings fall back to default_val.
  const char* invalid[] = {
      "1e50", "-1e50", "1e39", "-1e39",
      "nan", "NaN", "-nan", "inf", "INF", "-inf", "infinity", "-INFINITY",
      "abc", "1.25abc", "1.0 2.0", ".", "+", "-", "1.2.3",
  };
  const float inf = std::numeric_limits<float>::infinity();
  for (const char* v : invalid) {
    set_env(kVar, v);
    CHECK(strata_env_float(kVar, 3.25f, -100.0f, 100.0f) == 3.25f);
    CHECK(strata_env_float(kVar, 3.25f, -inf, inf) == 3.25f);
  }

  // Unclamped finite bounds accept valid large finite values.
  set_env(kVar, "1e20");
  CHECK(strata_env_float(kVar, 0.0f, -inf, inf) == 1e20f);

  // Invalid bounds (inverted or NaN) return default_val.
  const float nan = std::numeric_limits<float>::quiet_NaN();
  set_env(kVar, "1.0");
  CHECK(strata_env_float(kVar, 4.5f, 5.0f, 2.0f) == 4.5f);
  CHECK(strata_env_float(kVar, 4.5f, nan, 2.0f) == 4.5f);
  CHECK(strata_env_float(kVar, 4.5f, 0.0f, nan) == 4.5f);
}

void test_str() {
  constexpr const char* kVar = "STRATA_TEST_ENV_STR";
  ScopedEnv guard(kVar, nullptr);

  // Unset, empty, whitespace-only preserve default_val.
  const char* fallback_cases[] = {nullptr, "", " ", "\t \r\n\v\f"};
  for (const char* v : fallback_cases) {
    set_env(kVar, v);
    CHECK(std::strcmp(strata_env_str(kVar, "def"), "def") == 0);
    CHECK(strata_env_str(kVar, nullptr) == nullptr);
  }

  // Valid strings returned verbatim (including interior spaces and edge padding).
  const char* valid[] = {"abc", "hello world", "  padded path  ", "0", "false"};
  for (const char* v : valid) {
    set_env(kVar, v);
    CHECK(std::strcmp(strata_env_str(kVar, "def"), v) == 0);
  }
}

void test_static_lambda_usage() {
  ScopedEnv b("STRATA_TEST_ENV_LAMBDA_B", "yes");
  ScopedEnv i("STRATA_TEST_ENV_LAMBDA_I", "16");
  ScopedEnv f("STRATA_TEST_ENV_LAMBDA_F", "0.75");
  ScopedEnv s("STRATA_TEST_ENV_LAMBDA_S", "ok");

  static const bool bv = []() { return strata_env_bool("STRATA_TEST_ENV_LAMBDA_B", false); }();
  static const int32_t iv = []() { return strata_env_int("STRATA_TEST_ENV_LAMBDA_I", 4, 1, 64); }();
  static const float fv = []() { return strata_env_float("STRATA_TEST_ENV_LAMBDA_F", 0.5f, 0.0f, 1.0f); }();
  static const char* sv = []() { return strata_env_str("STRATA_TEST_ENV_LAMBDA_S", "bad"); }();

  CHECK(bv == true);
  CHECK(iv == 16);
  CHECK(fv == 0.75f);
  CHECK(sv != nullptr && std::strcmp(sv, "ok") == 0);
}

}  // namespace

int main() {
  test_null_and_empty_names();
  test_bool();
  test_int();
  test_float();
  test_str();
  test_static_lambda_usage();

  if (g_failures != 0) {
    std::fprintf(stderr, "[FAILED] test_strata_env: %d/%d checks failed\n", g_failures, g_checks);
    return 1;
  }
  std::printf("[PASS] test_strata_env: %d checks passed (0 failures)\n", g_checks);
  return 0;
}
