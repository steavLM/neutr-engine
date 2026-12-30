// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once
// Zero-dependency C++20 implementation of Looped Transformer & Speculative
// Decoding algorithms for NeuTR Engine.
//
// Published formulations implemented in namespace neutr::loopspec:
//   1. U-Loop + EARS (arXiv:2612.41726):
//      - Non-uniform contracting/expanding suffix schedules with common terminal layer
//      - Anchored re-entry (Eq. 5-6) and averaged Coda input (Eq. 7)
//      - Exact convex temperature calibration + high-entropy masking EARS (Eq. 8-9, App. C.2)
//   2. LatentLoop (arXiv:2610.19975):
//      - Asymmetric loop-visit residual scaling (Eq. 1, Sec. 4.5)
//      - Causal sequence compression (mean & channel conv, Eq. 3 & 7) and calibrated
//        scaled-decoder writeback (Eq. 2, 4, App. B)
//      - 4-step matched-budget asymmetric MoE compute allocator (Sec. 2.2, 3.2, 3.4, App. A)
//        and power-law compute-optimal frontier (Eq. 5)
//   3. LoopKV (arXiv:2611.04137) + LoopVQ (arXiv:2611.05304):
//      - Exact multiple-choice knapsack DP over (loop, layer) cells assigning
//        {INT4, INT2, ShareFinalLoop} minimizing read bytes under storage & additive KL budgets
//      - Two-stage high-2-bit / selective-low-2-bit V-plane fetch simulator with
//        Proposition 1 error bound certification & multi-loop hot-set overlap telemetry
//      - Joint cross-loop channel vector quantization (LoopVQ) with k-means++ / Fisher-weighted
//        Lloyd + exact no-STE output-matching codebook fine-tuning (Eq. 4-6, App. A.2 Eq. 9)
//        and exact bit-packing at 0.5 bpe and 0.25 bpe
//   4. PASTree (arXiv:2612.38485):
//      - Pairwise conditional probability tree constructor via exact max-heap expansion
//        (Eq. 5-6, Algorithm 1) for DFlash-2 path selectors & DSpark Markov heads
//      - Tree-aware compact [N_tree x N_tree] attention ancestry masks (Sec. 4.2.1)
//      - Tree-aware GDN compact parent-pointer state-fork schedule + exact inverse-free
//        binary-factorized Neumann parallel solver (Eq. 7-11) & ReplaySSM accepted-path replay
//   5. DraftPort (arXiv:2612.39087):
//      - Proportional depth layer mapping (Eq. 4)
//      - Closed-form Cholesky ridge-regularized affine mapper with held-out lambda grid search
//        (Eq. 6-8) + Frobenius-scaled orthogonal Procrustes via exact Jacobi SVD
//      - Exact UTF-8 character & byte end-boundary cross-tokenizer alignment (Sec. 3.3, App. A),
//        lossless greedy one-hot rejection sampling (Sec. 3.4), and simplex probability projection
//   6. DSpine2 Dual-Path Memory, Token Spine & SpecDiag (arXiv:2612.42290):
//      - Closed-form compact-WY parallel GDN block continuation (App. A.1 Eq. 5-6, Prop. A.1)
//      - Sparse Token Spine native-embedding top-k expectation + causal ALiBi cross-attention (Eq. 2)
//        and Fused Readout one-hop SwiGLU rescoring (Eq. 3)
//      - SpecDiag L3 prefix retrieval distance + 7-rule attribution (Table 9) & 4-class hybrid
//        root-cause diagnosis {SWA_distant_prefix_miss, GDN_linear_state_miss,
//        local_entropy_branch, calibration_drift} with Balanced/Workflow MAL & TPOT speedup (Eq. 4)

#include <cstdio>
#include <iomanip>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <queue>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace neutr {
namespace loopspec {

// ============================================================================
// Common Numerical & Linear Algebra Primitives (Zero External Dependencies)
// ============================================================================

inline double round4(double v) { return std::isfinite(v) ? (std::round(v * 10000.0) / 10000.0) : 0.0; }
inline double round6(double v) { return std::isfinite(v) ? (std::round(v * 1000000.0) / 1000000.0) : 0.0; }

inline std::string json_escape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 2);
  out.push_back('"');
  for (unsigned char c : s) {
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
    }
  }
  out.push_back('"');
  return out;
}

inline std::string json_num(double v) {
  if (!std::isfinite(v)) return "0";
  std::ostringstream oss;
  oss << std::setprecision(10) << v;
  return oss.str();
}

inline double silu(double x) {
  if (x >= 0.0) {
    const double e = std::exp(-x);
    return x / (1.0 + e);
  }
  const double e = std::exp(x);
  return x * e / (1.0 + e);
}

inline double log_sum_exp(const std::vector<double>& v, double scale = 1.0) {
  if (v.empty()) return -std::numeric_limits<double>::infinity();
  double m = -std::numeric_limits<double>::infinity();
  for (double x : v) {
    const double sx = x * scale;
    if (sx > m) m = sx;
  }
  if (!std::isfinite(m)) return m;
  double sum = 0.0;
  for (double x : v) sum += std::exp(x * scale - m);
  return m + std::log(sum);
}

inline std::vector<double> softmax(const std::vector<double>& logits, double inv_temp = 1.0) {
  const size_t n = logits.size();
  std::vector<double> out(n, 0.0);
  if (n == 0) return out;
  double m = -std::numeric_limits<double>::infinity();
  for (double x : logits) {
    const double sx = x * inv_temp;
    if (sx > m) m = sx;
  }
  double sum = 0.0;
  for (size_t i = 0; i < n; ++i) {
    out[i] = std::exp(logits[i] * inv_temp - m);
    sum += out[i];
  }
  if (sum > 0.0) {
    const double inv = 1.0 / sum;
    for (double& p : out) p *= inv;
  }
  return out;
}

inline double shannon_entropy_from_probs(const std::vector<double>& probs) {
  double h = 0.0;
  for (double p : probs) {
    if (p > 1e-300) h -= p * std::log(p);
  }
  return std::max(0.0, h);
}

inline double shannon_entropy_from_logits(const std::vector<double>& logits, double inv_temp = 1.0) {
  return shannon_entropy_from_probs(softmax(logits, inv_temp));
}

inline double kl_divergence(const std::vector<double>& p, const std::vector<double>& q) {
  const size_t n = std::min(p.size(), q.size());
  double kl = 0.0;
  for (size_t i = 0; i < n; ++i) {
    if (p[i] > 1e-300) {
      const double qi = std::max(q[i], 1e-300);
      kl += p[i] * std::log(p[i] / qi);
    }
  }
  return std::max(0.0, kl);
}

inline double vec_dot(const double* a, const double* b, size_t n) {
  double s = 0.0;
  for (size_t i = 0; i < n; ++i) s += a[i] * b[i];
  return s;
}

inline double vec_dot(const std::vector<double>& a, const std::vector<double>& b) {
  return vec_dot(a.data(), b.data(), std::min(a.size(), b.size()));
}

inline double vec_norm2(const std::vector<double>& a) {
  return std::sqrt(vec_dot(a, a));
}

inline double vec_rms(const std::vector<double>& x, double eps = 1e-6) {
  if (x.empty()) return 0.0;
  const double sq = vec_dot(x, x);
  if (sq == 0.0) return 0.0;
  return std::sqrt(sq / static_cast<double>(x.size()) + eps);
}

// Exact RMSNorm mapping 0 -> 0 (DSpine2 App. A.1 & DraftPort Eq. 2/8)
inline std::vector<double> rms_norm(const std::vector<double>& x,
                                    const std::vector<double>& gamma = {},
                                    double eps = 1e-6) {
  const size_t n = x.size();
  std::vector<double> out(n, 0.0);
  if (n == 0) return out;
  const double sq = vec_dot(x, x);
  if (sq == 0.0) return out;
  const double inv_rms = 1.0 / std::sqrt(sq / static_cast<double>(n) + eps);
  const bool has_gamma = (gamma.size() == n);
  for (size_t i = 0; i < n; ++i) {
    out[i] = x[i] * inv_rms * (has_gamma ? gamma[i] : 1.0);
  }
  return out;
}

// Spearman rank correlation with exact average-rank tie handling
inline double spearman_rank_correlation(const std::vector<double>& x, const std::vector<double>& y) {
  const size_t n = std::min(x.size(), y.size());
  if (n < 2) return 0.0;
  auto compute_ranks = [](const std::vector<double>& v, size_t len) {
    std::vector<size_t> idx(len);
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return v[a] < v[b]; });
    std::vector<double> ranks(len, 0.0);
    size_t i = 0;
    while (i < len) {
      size_t j = i + 1;
      while (j < len && v[idx[j]] == v[idx[i]]) ++j;
      const double avg_rank = 0.5 * static_cast<double>(i + j - 1) + 1.0;
      for (size_t k = i; k < j; ++k) ranks[idx[k]] = avg_rank;
      i = j;
    }
    return ranks;
  };
  const auto rx = compute_ranks(x, n);
  const auto ry = compute_ranks(y, n);
  const double mx = std::accumulate(rx.begin(), rx.end(), 0.0) / static_cast<double>(n);
  const double my = std::accumulate(ry.begin(), ry.end(), 0.0) / static_cast<double>(n);
  double num = 0.0, dx2 = 0.0, dy2 = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double dx = rx[i] - mx;
    const double dy = ry[i] - my;
    num += dx * dy;
    dx2 += dx * dx;
    dy2 += dy * dy;
  }
  const double denom = std::sqrt(dx2 * dy2);
  return denom > 1e-18 ? (num / denom) : 0.0;
}

// Row-major dense matrix helper
struct Matrix {
  size_t rows = 0;
  size_t cols = 0;
  std::vector<double> data;

  Matrix() = default;
  Matrix(size_t r, size_t c, double init = 0.0) : rows(r), cols(c), data(r * c, init) {}

  double& operator()(size_t r, size_t c) { return data[r * cols + c]; }
  double operator()(size_t r, size_t c) const { return data[r * cols + c]; }

  static Matrix identity(size_t n) {
    Matrix I(n, n, 0.0);
    for (size_t i = 0; i < n; ++i) I(i, i) = 1.0;
    return I;
  }

  Matrix transpose() const {
    Matrix T(cols, rows, 0.0);
    for (size_t r = 0; r < rows; ++r) {
      for (size_t c = 0; c < cols; ++c) T(c, r) = (*this)(r, c);
    }
    return T;
  }

  double frobenius_norm_sq() const {
    double s = 0.0;
    for (double v : data) s += v * v;
    return s;
  }
  double frobenius_norm() const { return std::sqrt(frobenius_norm_sq()); }
};

inline Matrix matmul(const Matrix& A, const Matrix& B) {
  if (A.cols != B.rows) throw std::invalid_argument("matmul dimension mismatch");
  Matrix C(A.rows, B.cols, 0.0);
  for (size_t i = 0; i < A.rows; ++i) {
    for (size_t k = 0; k < A.cols; ++k) {
      const double aik = A(i, k);
      if (aik == 0.0) continue;
      const double* b_row = B.data.data() + k * B.cols;
      double* c_row = C.data.data() + i * C.cols;
      for (size_t j = 0; j < B.cols; ++j) c_row[j] += aik * b_row[j];
    }
  }
  return C;
}

// Exact Cholesky factorization A = L * L^T for SPD A (n x n)
inline bool cholesky_decompose(const Matrix& A, Matrix& L) {
  if (A.rows != A.cols) return false;
  const size_t n = A.rows;
  L = Matrix(n, n, 0.0);
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = 0; j <= i; ++j) {
      double sum = A(i, j);
      for (size_t k = 0; k < j; ++k) sum -= L(i, k) * L(j, k);
      if (i == j) {
        if (sum <= 0.0 || !std::isfinite(sum)) return false;
        L(i, j) = std::sqrt(sum);
      } else {
        L(i, j) = sum / L(j, j);
      }
    }
  }
  return true;
}

// Solves (L * L^T) * X = B where L is lower triangular (n x n) and B is (n x m)
inline Matrix cholesky_solve(const Matrix& L, const Matrix& B) {
  const size_t n = L.rows;
  const size_t m = B.cols;
  if (B.rows != n) throw std::invalid_argument("cholesky_solve dimension mismatch");
  Matrix Y(n, m, 0.0);
  // Forward substitution: L * Y = B
  for (size_t i = 0; i < n; ++i) {
    const double lii = L(i, i);
    for (size_t col = 0; col < m; ++col) {
      double s = B(i, col);
      for (size_t k = 0; k < i; ++k) s -= L(i, k) * Y(k, col);
      Y(i, col) = s / lii;
    }
  }
  // Backward substitution: L^T * X = Y
  Matrix X(n, m, 0.0);
  for (size_t ii = n; ii-- > 0;) {
    const double lii = L(ii, ii);
    for (size_t col = 0; col < m; ++col) {
      double s = Y(ii, col);
      for (size_t k = ii + 1; k < n; ++k) s -= L(k, ii) * X(k, col);
      X(ii, col) = s / lii;
    }
  }
  return X;
}

// Cyclic Jacobi eigendecomposition of symmetric matrix S (n x n): S = V * diag(evals) * V^T
// Eigenvalues are sorted in descending order. Tolerance is relative to ||S||_F.
inline void jacobi_symmetric_eigen(const Matrix& S, std::vector<double>& evals, Matrix& V,
                                   int max_sweeps = 100, double tol = 1e-13) {
  const size_t n = S.rows;
  if (n != S.cols) throw std::invalid_argument("jacobi_symmetric_eigen requires square matrix");
  Matrix A = S;
  // Symmetrize explicitly
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = i + 1; j < n; ++j) {
      const double avg = 0.5 * (A(i, j) + A(j, i));
      A(i, j) = avg;
      A(j, i) = avg;
    }
  }
  V = Matrix::identity(n);
  const double frob_scale = A.frobenius_norm();
  if (frob_scale > 1e-300) {
    const double eff_tol = std::max(0.0, tol) * frob_scale;
    const double inner_tol = 1e-18 * frob_scale;
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
      double max_off = 0.0;
      for (size_t p = 0; p < n; ++p) {
        for (size_t q = p + 1; q < n; ++q) {
          const double apq = std::abs(A(p, q));
          if (apq > max_off) max_off = apq;
        }
      }
      if (max_off <= eff_tol) break;
      for (size_t p = 0; p < n; ++p) {
        for (size_t q = p + 1; q < n; ++q) {
          const double apq = A(p, q);
          if (std::abs(apq) <= inner_tol) continue;
          const double app = A(p, p);
          const double aqq = A(q, q);
          const double tau = (aqq - app) / (2.0 * apq);
          const double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
          const double c = 1.0 / std::sqrt(1.0 + t * t);
          const double s = t * c;

          A(p, p) = app - t * apq;
          A(q, q) = aqq + t * apq;
          A(p, q) = 0.0;
          A(q, p) = 0.0;
          for (size_t r = 0; r < n; ++r) {
            if (r == p || r == q) continue;
            const double arp = A(r, p);
            const double arq = A(r, q);
            A(r, p) = c * arp - s * arq;
            A(p, r) = A(r, p);
            A(r, q) = s * arp + c * arq;
            A(q, r) = A(r, q);
          }
          for (size_t r = 0; r < n; ++r) {
            const double vrp = V(r, p);
            const double vrq = V(r, q);
            V(r, p) = c * vrp - s * vrq;
            V(r, q) = s * vrp + c * vrq;
          }
        }
      }
    }
  }
  evals.resize(n);
  std::vector<size_t> order(n);
  for (size_t i = 0; i < n; ++i) {
    evals[i] = A(i, i);
    order[i] = i;
  }
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return evals[a] > evals[b]; });
  std::vector<double> sorted_evals(n);
  Matrix sorted_V(n, n, 0.0);
  for (size_t j = 0; j < n; ++j) {
    sorted_evals[j] = evals[order[j]];
    for (size_t i = 0; i < n; ++i) sorted_V(i, j) = V(i, order[j]);
  }
  evals = std::move(sorted_evals);
  V = std::move(sorted_V);
}

// Direct one-sided Jacobi thin SVD: A = U * diag(S) * V^T for A (m x n), k = min(m, n).
// Avoids forming A^T A / A A^T (no kappa^2 conditioning loss), normalizes by ||A||_F for scale
// invariance down to tiny matrix norms, and performs matched-slot two-pass MGS2 nullspace
// completion without index desync or overwriting valid singular vectors.
inline void thin_svd(const Matrix& A, Matrix& U, std::vector<double>& S, Matrix& V) {
  const size_t m = A.rows;
  const size_t n = A.cols;
  const size_t k = std::min(m, n);
  S.assign(k, 0.0);
  U = Matrix(m, k, 0.0);
  V = Matrix(n, k, 0.0);
  if (k == 0) return;

  if (m < n) {
    Matrix Ut, Vt;
    thin_svd(A.transpose(), Ut, S, Vt);
    U = std::move(Vt);
    V = std::move(Ut);
    return;
  }

  // Max-scaled Frobenius norm for complete underflow/overflow immunity on tiny/huge matrices
  double max_a = 0.0;
  for (double x : A.data) max_a = std::max(max_a, std::abs(x));
  if (max_a <= 1e-300) {
    V = Matrix::identity(n);
    for (size_t j = 0; j < n; ++j) U(j, j) = 1.0;
    return;
  }
  double scaled_sq = 0.0;
  for (double x : A.data) {
    const double t = x / max_a;
    scaled_sq += t * t;
  }
  const double a_scale = max_a * std::sqrt(std::max(0.0, scaled_sq));
  const double inv_a_scale = 1.0 / a_scale;

  // Column-major normalized copy B (n columns of length m) and right orthogonal factor Vc (n x n)
  std::vector<std::vector<double>> B(n, std::vector<double>(m, 0.0));
  for (size_t j = 0; j < n; ++j) {
    for (size_t i = 0; i < m; ++i) B[j][i] = A(i, j) * inv_a_scale;
  }
  std::vector<std::vector<double>> Vc(n, std::vector<double>(n, 0.0));
  for (size_t j = 0; j < n; ++j) Vc[j][j] = 1.0;

  constexpr int kMaxSweeps = 100;
  for (int sweep = 0; sweep < kMaxSweeps; ++sweep) {
    double max_cos = 0.0;
    for (size_t p = 0; p < n; ++p) {
      for (size_t q = p + 1; q < n; ++q) {
        double app = 0.0, aqq = 0.0, apq = 0.0;
        for (size_t i = 0; i < m; ++i) {
          app += B[p][i] * B[p][i];
          aqq += B[q][i] * B[q][i];
          apq += B[p][i] * B[q][i];
        }
        const double denom = std::sqrt(app * aqq);
        if (denom <= 1e-300) continue;
        const double rel = std::abs(apq) / denom;
        if (rel > max_cos) max_cos = rel;
        if (rel <= 1e-15) continue;

        const double tau = (aqq - app) / (2.0 * apq);
        const double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                      : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;

        for (size_t i = 0; i < m; ++i) {
          const double bp = B[p][i];
          const double bq = B[q][i];
          B[p][i] = c * bp - s * bq;
          B[q][i] = s * bp + c * bq;
        }
        for (size_t i = 0; i < n; ++i) {
          const double vp = Vc[p][i];
          const double vq = Vc[q][i];
          Vc[p][i] = c * vp - s * vq;
          Vc[q][i] = s * vp + c * vq;
        }
      }
    }
    if (max_cos <= 1e-15) break;
  }

  std::vector<double> norms(n, 0.0);
  for (size_t j = 0; j < n; ++j) {
    double s2 = 0.0;
    for (size_t i = 0; i < m; ++i) s2 += B[j][i] * B[j][i];
    norms[j] = std::sqrt(std::max(0.0, s2));
  }
  std::vector<size_t> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return norms[a] > norms[b]; });

  const double max_norm = norms[order[0]];
  const double sv_tol = 1e-14 * max_norm;

  std::vector<size_t> filled_cols;
  std::vector<size_t> null_cols;
  filled_cols.reserve(n);
  null_cols.reserve(n);

  for (size_t j = 0; j < n; ++j) {
    const size_t idx = order[j];
    const double nrm_raw = norms[idx];
    S[j] = nrm_raw * a_scale;
    for (size_t i = 0; i < n; ++i) V(i, j) = Vc[idx][i];

    if (nrm_raw > sv_tol) {
      std::vector<double> u(m, 0.0);
      const double inv_n = 1.0 / nrm_raw;
      for (size_t i = 0; i < m; ++i) u[i] = B[idx][i] * inv_n;
      // Two-pass MGS2 orthogonalization strictly against already-filled valid columns
      for (int pass = 0; pass < 2; ++pass) {
        for (size_t prev : filled_cols) {
          double dot = 0.0;
          for (size_t i = 0; i < m; ++i) dot += U(i, prev) * u[i];
          for (size_t i = 0; i < m; ++i) u[i] -= dot * U(i, prev);
        }
      }
      const double unrm = vec_norm2(u);
      if (unrm > 1e-12) {
        const double inv_u = 1.0 / unrm;
        for (size_t i = 0; i < m; ++i) U(i, j) = u[i] * inv_u;
        filled_cols.push_back(j);
      } else {
        null_cols.push_back(j);
      }
    } else {
      null_cols.push_back(j);
    }
  }

  // Complete ONLY null_cols with orthonormal basis vectors orthogonal to all filled_cols
  for (size_t c : null_cols) {
    std::vector<double> best_vec(m, 0.0);
    double best_norm = -1.0;
    for (size_t e = 0; e < m; ++e) {
      std::vector<double> cand(m, 0.0);
      cand[e] = 1.0;
      for (int pass = 0; pass < 2; ++pass) {
        for (size_t prev : filled_cols) {
          double dot = 0.0;
          for (size_t r = 0; r < m; ++r) dot += U(r, prev) * cand[r];
          for (size_t r = 0; r < m; ++r) cand[r] -= dot * U(r, prev);
        }
      }
      const double nrm = vec_norm2(cand);
      if (nrm > best_norm) {
        best_norm = nrm;
        best_vec = std::move(cand);
        if (best_norm > 0.5) break;
      }
    }
    if (best_norm > 1e-15) {
      const double inv_b = 1.0 / best_norm;
      for (size_t r = 0; r < m; ++r) U(r, c) = best_vec[r] * inv_b;
      filled_cols.push_back(c);
    }
  }
}

// ============================================================================
// 1. U-Loop + EARS (arXiv:2612.41726)
// ============================================================================

enum class ULoopPattern {
  Backbone,
  Uniform,
  Contracting,
  Expanding,
  ContractThenExpand,
  ExpandThenContract,
  NonMonotonic
};

inline std::string to_string(ULoopPattern p) {
  switch (p) {
    case ULoopPattern::Backbone: return "backbone";
    case ULoopPattern::Uniform: return "uniform";
    case ULoopPattern::Contracting: return "contracting";
    case ULoopPattern::Expanding: return "expanding";
    case ULoopPattern::ContractThenExpand: return "contract_then_expand";
    case ULoopPattern::ExpandThenContract: return "expand_then_contract";
    case ULoopPattern::NonMonotonic: return "non_monotonic";
  }
  return "unknown";
}

struct ULoopConfig {
  int num_layers = 40;              // L (supports Qwen4-35B-A3B L=40 and arbitrary L)
  int core_start = 18;              // a (0-indexed inclusive)
  int core_end = 21;                // b (0-indexed inclusive; W = b - a + 1 = 4)
  int num_iterations = 3;           // K (initial pass + K-1 additional recurrent iterations)
  int max_extra_layer_calls = 8;    // B_max
  bool exact_budget_only = false;   // If true, restrict to B(pi) == B_max (e.g. K=4, B=9)
  double entropy_threshold = 0.5;   // tau = 0.5 nats (Sec. 3.3, Table 12)
  size_t min_masked_positions = 8;  // Fallback top-8 highest-entropy positions (App. C.2)

  int core_width() const { return core_end - core_start + 1; }
};

struct ULoopSchedule {
  int num_layers = 40;
  int core_start = 18;
  int core_end = 21;
  std::vector<int> widths;  // pi = (w_2, ..., w_K) in {1..W}^{K-1}; empty for backbone (K=1)

  int core_width() const { return core_end - core_start + 1; }
  int num_iterations() const { return 1 + static_cast<int>(widths.size()); }

  // Eq. (3): B(pi) = sum_{r=2}^K w_r
  int extra_layer_calls() const {
    int sum = 0;
    for (int w : widths) sum += w;
    return sum;
  }

  // Eq. (3): C(pi) = L + B(pi)
  int total_layer_calls() const { return num_layers + extra_layer_calls(); }

  // Eq. (2): active span I_r = [l_r, b], l_r = b - w_r + 1 for r in {1..K}
  // r_idx is 0-based iteration index: 0 => initial pass [a, b], r>=1 => [b - widths[r-1] + 1, b]
  std::pair<int, int> span_for_iteration(int r_idx) const {
    if (r_idx == 0) return {core_start, core_end};
    const int w = widths.at(static_cast<size_t>(r_idx - 1));
    return {core_end - w + 1, core_end};
  }

  // Eq. (10): N_layer(P, m; pi) = L * (P - 1) + m * C(pi)
  int64_t generation_layer_calls(int64_t prompt_len_P, int64_t gen_tokens_m) const {
    const int64_t p_prefill = std::max<int64_t>(0, prompt_len_P - 1);
    return static_cast<int64_t>(num_layers) * p_prefill +
           gen_tokens_m * static_cast<int64_t>(total_layer_calls());
  }

  // Relative additional layer-call savings vs uniform full-block repetition (K-1)*W
  double savings_vs_uniform() const {
    const int full_extra = static_cast<int>(widths.size()) * core_width();
    if (full_extra <= 0) return 0.0;
    return 1.0 - static_cast<double>(extra_layer_calls()) / static_cast<double>(full_extra);
  }

  ULoopPattern pattern() const {
    if (widths.empty()) return ULoopPattern::Backbone;
    const int cw = core_width();
    bool all_core = true;
    for (int w : widths) {
      if (w != cw) {
        all_core = false;
        break;
      }
    }
    if (all_core) return ULoopPattern::Uniform;
    if (widths.size() == 1) {
      return (widths[0] < cw) ? ULoopPattern::Contracting : ULoopPattern::Expanding;
    }
    bool all_eq = true;
    for (size_t i = 1; i < widths.size(); ++i) {
      if (widths[i] != widths[0]) {
        all_eq = false;
        break;
      }
    }
    if (all_eq) {
      return (widths[0] < cw) ? ULoopPattern::Contracting : ULoopPattern::Expanding;
    }
    bool non_inc = true, non_dec = true;
    for (size_t i = 1; i < widths.size(); ++i) {
      if (widths[i] > widths[i - 1]) non_inc = false;
      if (widths[i] < widths[i - 1]) non_dec = false;
    }
    if (non_inc) return ULoopPattern::Contracting;
    if (non_dec) return ULoopPattern::Expanding;
    // Check single valley (contract-then-expand) vs single peak (expand-then-contract)
    size_t min_idx = 0;
    for (size_t i = 1; i < widths.size(); ++i) {
      if (widths[i] < widths[min_idx]) min_idx = i;
    }
    bool valley = (min_idx > 0 && min_idx + 1 < widths.size());
    for (size_t i = 1; valley && i <= min_idx; ++i) {
      if (widths[i] > widths[i - 1]) valley = false;
    }
    for (size_t i = min_idx + 1; valley && i < widths.size(); ++i) {
      if (widths[i] < widths[i - 1]) valley = false;
    }
    if (valley) return ULoopPattern::ContractThenExpand;
    size_t max_idx = 0;
    for (size_t i = 1; i < widths.size(); ++i) {
      if (widths[i] > widths[max_idx]) max_idx = i;
    }
    bool peak = (max_idx > 0 && max_idx + 1 < widths.size());
    for (size_t i = 1; peak && i <= max_idx; ++i) {
      if (widths[i] < widths[i - 1]) peak = false;
    }
    for (size_t i = max_idx + 1; peak && i < widths.size(); ++i) {
      if (widths[i] > widths[i - 1]) peak = false;
    }
    if (peak) return ULoopPattern::ExpandThenContract;
    return ULoopPattern::NonMonotonic;
  }

  std::string label() const {
    std::ostringstream oss;
    oss << "W" << core_width() << "[";
    for (size_t i = 0; i < widths.size(); ++i) {
      if (i) oss << ",";
      oss << widths[i];
    }
    oss << "]";
    return oss.str();
  }

  bool operator==(const ULoopSchedule& o) const {
    return num_layers == o.num_layers && core_start == o.core_start &&
           core_end == o.core_end && widths == o.widths;
  }

  std::string to_json_string() const {
    std::ostringstream oss;
    oss << "{\"label\":" << json_escape(label())
        << ",\"pattern\":" << json_escape(to_string(pattern()))
        << ",\"num_layers\":" << num_layers
        << ",\"core_start\":" << core_start
        << ",\"core_end\":" << core_end
        << ",\"core_width\":" << core_width()
        << ",\"num_iterations\":" << num_iterations()
        << ",\"extra_layer_calls\":" << extra_layer_calls()
        << ",\"total_layer_calls\":" << total_layer_calls()
        << ",\"savings_vs_uniform\":" << json_num(round6(savings_vs_uniform()))
        << ",\"widths\":[";
    for (size_t i = 0; i < widths.size(); ++i) {
      if (i > 0) oss << ",";
      oss << widths[i];
    }
    oss << "],\"iteration_spans\":[";
    for (int r = 0; r < num_iterations(); ++r) {
      if (r > 0) oss << ",";
      auto [s, e] = span_for_iteration(r);
      oss << "{\"iteration\":" << (r + 1)
          << ",\"start_layer\":" << s
          << ",\"end_layer\":" << e
          << ",\"width\":" << (e - s + 1) << "}";
    }
    oss << "]}";
    return oss.str();
  }
};

// Enumerates all budget-feasible U-Loop schedules Pi_{B_max} = {pi in {1..W}^{K-1} : B(pi) <= B_max}
inline std::vector<ULoopSchedule> enumerate_uloop_schedules(const ULoopConfig& cfg) {
  if (cfg.num_layers <= 0 || cfg.core_start < 0 || cfg.core_end >= cfg.num_layers ||
      cfg.core_start > cfg.core_end || cfg.num_iterations < 1) {
    throw std::invalid_argument("Invalid ULoopConfig");
  }
  const int W = cfg.core_width();
  const int extra_iters = cfg.num_iterations - 1;
  std::vector<ULoopSchedule> out;
  if (extra_iters == 0) {
    if (!cfg.exact_budget_only || cfg.max_extra_layer_calls == 0) {
      out.push_back(ULoopSchedule{cfg.num_layers, cfg.core_start, cfg.core_end, {}});
    }
    return out;
  }

  std::vector<int> cur(static_cast<size_t>(extra_iters), 1);
  std::function<void(int, int)> dfs = [&](int depth, int used_budget) {
    if (depth == extra_iters) {
      if (!cfg.exact_budget_only || used_budget == cfg.max_extra_layer_calls) {
        out.push_back(ULoopSchedule{cfg.num_layers, cfg.core_start, cfg.core_end, cur});
      }
      return;
    }
    const int rem_iters = extra_iters - depth - 1;
    const int max_w = std::min(W, cfg.max_extra_layer_calls - used_budget - rem_iters);
    const int min_w = cfg.exact_budget_only
                          ? std::max(1, cfg.max_extra_layer_calls - used_budget - rem_iters * W)
                          : 1;
    for (int w = min_w; w <= max_w; ++w) {
      cur[static_cast<size_t>(depth)] = w;
      dfs(depth + 1, used_budget + w);
    }
  };
  dfs(0, 0);
  return out;
}

struct ULoopExecutionTrace {
  std::vector<double> final_hidden;
  std::vector<double> coda_input;
  std::vector<double> reentry_deviation_norms;  // Eq. (6): ||h^{(r)}_{l_r} - h^{(1)}_{l_r}||_2
  std::vector<double> expected_deviation_norms; // Eq. (6): eta * ||y_{r-1} - h^{(1)}_{l_r}||_2
  int executed_layer_calls = 0;
  int persistent_kv_layers = 0;  // Always equals L (only initial-pass KV persists)
};

// Executes U-Loop with exact anchored re-entry (Eq. 5-6) and Coda averaging (Eq. 7)
template <typename LayerFn>
inline ULoopExecutionTrace execute_uloop_forward(const ULoopSchedule& sched,
                                                 const std::vector<double>& input_hidden,
                                                 LayerFn&& layer_fn) {
  ULoopExecutionTrace tr;
  const int L = sched.num_layers;
  const int a = sched.core_start;
  const int b = sched.core_end;
  const int W = sched.core_width();
  const int K = sched.num_iterations();
  const size_t d = input_hidden.size();

  std::vector<double> h = input_hidden;
  // Prelude: layers 0 .. a-1 (executed once)
  for (int l = 0; l < a; ++l) {
    h = layer_fn(l, h);
    ++tr.executed_layer_calls;
  }

  // Initial Core pass (r = 1): cache depth-matched entry states h_l^{(1)} for l in [a, b]
  std::vector<std::vector<double>> initial_core_inputs(static_cast<size_t>(W));
  for (int l = a; l <= b; ++l) {
    initial_core_inputs[static_cast<size_t>(l - a)] = h;
    h = layer_fn(l, h);
    ++tr.executed_layer_calls;
  }
  const std::vector<double> y1 = h;
  std::vector<double> y_prev = y1;

  // Additional recurrent iterations r = 2 .. K (0-indexed: idx = 0 .. K-2)
  const double eta = 1.0 / static_cast<double>(K);
  for (int r = 1; r < K; ++r) {
    const auto [l_r, end_b] = sched.span_for_iteration(r);
    const auto& anchor = initial_core_inputs[static_cast<size_t>(l_r - a)];
    std::vector<double> h_reentry(d, 0.0);
    double dev_sq = 0.0;
    double raw_diff_sq = 0.0;
    for (size_t i = 0; i < d; ++i) {
      h_reentry[i] = (1.0 - eta) * anchor[i] + eta * y_prev[i];  // Eq. (5)
      const double d1 = h_reentry[i] - anchor[i];
      const double d2 = y_prev[i] - anchor[i];
      dev_sq += d1 * d1;
      raw_diff_sq += d2 * d2;
    }
    tr.reentry_deviation_norms.push_back(std::sqrt(dev_sq));
    tr.expected_deviation_norms.push_back(eta * std::sqrt(raw_diff_sq));  // Eq. (6)

    h = std::move(h_reentry);
    for (int l = l_r; l <= end_b; ++l) {
      h = layer_fn(l, h);
      ++tr.executed_layer_calls;
    }
    y_prev = h;
  }

  // Coda input (Eq. 7): h_Coda = 0.5 * y_1 + 0.5 * y_K
  tr.coda_input.resize(d);
  if (K == 1) {
    tr.coda_input = y1;
  } else {
    for (size_t i = 0; i < d; ++i) tr.coda_input[i] = 0.5 * y1[i] + 0.5 * y_prev[i];
  }

  // Coda: layers b+1 .. L-1 (executed once)
  h = tr.coda_input;
  for (int l = b + 1; l < L; ++l) {
    h = layer_fn(l, h);
    ++tr.executed_layer_calls;
  }
  tr.final_hidden = std::move(h);
  tr.persistent_kv_layers = L;  // Initial-pass KV only => constant persistent KV storage
  return tr;
}

// EARS Calibration & Selection Data Structures
struct EARSTokenPosition {
  int target_token = 0;
  std::vector<double> logits;
};

struct EARSTrajectory {
  std::vector<EARSTokenPosition> positions;
};

struct EARSCandidateData {
  ULoopSchedule schedule;
  std::vector<EARSTrajectory> cal_trajectories;
  std::vector<EARSTrajectory> sel_trajectories;
  std::vector<EARSTrajectory> held_trajectories;  // Optional held-out split for rho_{S,H}
};

struct EARSCandidateResult {
  ULoopSchedule schedule;
  double temperature = 1.0;       // T_pi fitted on D_cal
  double cal_nll = 0.0;           // Minimized trajectory-averaged NLL on D_cal
  double ears_gain_sel = 0.0;     // J(pi) on D_sel (Eq. 9)
  double ears_gain_held = 0.0;    // J(pi) on D_held (if provided)
  bool feasible = true;
};

struct EARSSelectionReceipt {
  ULoopConfig config;
  double backbone_temperature = 1.0;
  double backbone_cal_nll = 0.0;
  size_t total_sel_positions = 0;
  size_t masked_sel_positions = 0;
  size_t fallback_trajectories_triggered = 0;
  double cross_split_spearman_rho = 0.0;
  bool has_held_split = false;
  ULoopSchedule selected_schedule;
  double selected_ears_gain = 0.0;
  std::vector<EARSCandidateResult> ranking;  // Sorted descending by ears_gain_sel

  std::string to_json_string() const {
    std::ostringstream oss;
    oss << "{\"algorithm\":\"U-Loop+EARS (arXiv:2612.41726)\""
        << ",\"backbone_temperature\":" << json_num(round6(backbone_temperature))
        << ",\"backbone_cal_nll\":" << json_num(round6(backbone_cal_nll))
        << ",\"entropy_threshold_nats\":" << json_num(round6(config.entropy_threshold))
        << ",\"max_extra_layer_calls\":" << config.max_extra_layer_calls
        << ",\"total_sel_positions\":" << total_sel_positions
        << ",\"masked_sel_positions\":" << masked_sel_positions
        << ",\"fallback_trajectories_triggered\":" << fallback_trajectories_triggered
        << ",\"has_held_split\":" << (has_held_split ? "true" : "false")
        << ",\"cross_split_spearman_rho\":" << json_num(round6(cross_split_spearman_rho))
        << ",\"selected_schedule\":" << selected_schedule.to_json_string()
        << ",\"selected_ears_gain\":" << json_num(round6(selected_ears_gain))
        << ",\"ranking\":[";
    for (size_t i = 0; i < ranking.size(); ++i) {
      if (i > 0) oss << ",";
      const auto& c = ranking[i];
      oss << "{\"label\":" << json_escape(c.schedule.label())
          << ",\"pattern\":" << json_escape(to_string(c.schedule.pattern()))
          << ",\"extra_layer_calls\":" << c.schedule.extra_layer_calls()
          << ",\"total_layer_calls\":" << c.schedule.total_layer_calls()
          << ",\"temperature\":" << json_num(round6(c.temperature))
          << ",\"cal_nll\":" << json_num(round6(c.cal_nll))
          << ",\"ears_gain_sel\":" << json_num(round6(c.ears_gain_sel));
      if (has_held_split) oss << ",\"ears_gain_held\":" << json_num(round6(c.ears_gain_held));
      oss << ",\"feasible\":" << (c.feasible ? "true" : "false") << "}";
    }
    oss << "]}";
    return oss.str();
  }
};

// Fits scalar temperature T > 0 minimizing trajectory-averaged token NLL on D_cal.
// Since NLL(beta) with beta = 1/T > 0 is strictly convex in beta, damped Newton-Raphson
// converges quadratically to the exact global optimum.
inline std::pair<double, double> fit_ears_temperature(const std::vector<EARSTrajectory>& cal_trajs,
                                                      double min_temp = 0.05,
                                                      double max_temp = 20.0) {
  if (cal_trajs.empty()) return {1.0, 0.0};
  const double beta_min = 1.0 / max_temp;
  const double beta_max = 1.0 / min_temp;

  auto eval_nll_grad_hess = [&](double beta) -> std::tuple<double, double, double> {
    double total_loss = 0.0;
    double total_grad = 0.0;
    double total_hess = 0.0;
    size_t valid_trajs = 0;
    for (const auto& tr : cal_trajs) {
      if (tr.positions.empty()) continue;
      double t_loss = 0.0, t_grad = 0.0, t_hess = 0.0;
      size_t valid_pos = 0;
      for (const auto& pos : tr.positions) {
        const auto& z = pos.logits;
        const size_t V = z.size();
        if (V == 0) continue;
        const int tgt = pos.target_token;
        if (tgt < 0 || static_cast<size_t>(tgt) >= V) continue;

        // Shift logits by z_max before computing loss, gradient, and centered variance
        // to eliminate catastrophic cancellation when logits have large constant offsets.
        double z_max = z[0];
        for (size_t c = 1; c < V; ++c) z_max = std::max(z_max, z[c]);
        double max_bz = -std::numeric_limits<double>::infinity();
        for (size_t c = 0; c < V; ++c) max_bz = std::max(max_bz, beta * (z[c] - z_max));
        double sum_exp = 0.0;
        std::vector<double> probs(V, 0.0);
        for (size_t c = 0; c < V; ++c) {
          probs[c] = std::exp(beta * (z[c] - z_max) - max_bz);
          sum_exp += probs[c];
        }
        if (!(sum_exp > 0.0) || !std::isfinite(sum_exp)) continue;
        const double lse_shift = max_bz + std::log(sum_exp);
        const double inv_sum = 1.0 / sum_exp;
        double ez_shift = 0.0;
        for (size_t c = 0; c < V; ++c) {
          probs[c] *= inv_sum;
          ez_shift += probs[c] * (z[c] - z_max);
        }
        double var_z = 0.0;
        for (size_t c = 0; c < V; ++c) {
          const double dz = (z[c] - z_max) - ez_shift;
          var_z += probs[c] * dz * dz;
        }
        const double z_tgt_shift = z[static_cast<size_t>(tgt)] - z_max;
        t_loss += (lse_shift - beta * z_tgt_shift);
        t_grad += (ez_shift - z_tgt_shift);
        t_hess += var_z;
        ++valid_pos;
      }
      if (valid_pos == 0) continue;
      ++valid_trajs;
      const double inv_len = 1.0 / static_cast<double>(valid_pos);
      total_loss += t_loss * inv_len;
      total_grad += t_grad * inv_len;
      total_hess += t_hess * inv_len;
    }
    if (valid_trajs == 0) return {0.0, 0.0, 0.0};
    const double inv_tr = 1.0 / static_cast<double>(valid_trajs);
    return {total_loss * inv_tr, total_grad * inv_tr, total_hess * inv_tr};
  };

  double beta = 1.0;
  auto [loss, grad, hess] = eval_nll_grad_hess(beta);
  for (int iter = 0; iter < 50; ++iter) {
    if (std::abs(grad) < 1e-12) break;
    const double raw_step = (hess > 1e-12) ? (-grad / hess) : (-0.1 * grad);
    // Clamp to feasible box [beta_min, beta_max] BEFORE backtracking so halving searches interior points!
    const double cand_beta = std::clamp(beta + raw_step, beta_min, beta_max);
    const double step = cand_beta - beta;
    if (std::abs(step) < 1e-13) break;
    // Backtracking line search along [beta, cand_beta] ensuring strict decrease
    double alpha = 1.0;
    bool accepted = false;
    for (int ls = 0; ls < 25; ++ls) {
      const double trial_beta = std::clamp(beta + alpha * step, beta_min, beta_max);
      auto [tl, tg, th] = eval_nll_grad_hess(trial_beta);
      if (tl <= loss + 1e-15) {
        beta = trial_beta;
        loss = tl;
        grad = tg;
        hess = th;
        accepted = true;
        break;
      }
      alpha *= 0.5;
    }
    if (!accepted) break;
  }
  return {1.0 / beta, loss};
}

// Builds shared high-entropy masks M_i = {t : H_{i,t}^{pi_0} >= tau} with App. C.2 top-8 fallback
inline std::pair<std::vector<std::vector<size_t>>, size_t> build_ears_entropy_masks(
    const std::vector<EARSTrajectory>& backbone_trajs,
    double entropy_threshold,
    size_t min_positions_fallback = 8) {
  std::vector<std::vector<size_t>> masks;
  masks.reserve(backbone_trajs.size());
  size_t fallback_count = 0;
  for (const auto& tr : backbone_trajs) {
    const size_t T = tr.positions.size();
    std::vector<std::pair<double, size_t>> entropies;
    entropies.reserve(T);
    std::vector<size_t> selected;
    for (size_t t = 0; t < T; ++t) {
      const auto& pos = tr.positions[t];
      if (pos.logits.empty() || pos.target_token < 0 ||
          static_cast<size_t>(pos.target_token) >= pos.logits.size()) {
        continue;
      }
      const double H = shannon_entropy_from_logits(pos.logits, 1.0);
      entropies.push_back({H, t});
      if (H >= entropy_threshold) selected.push_back(t);
    }
    const size_t min_req = std::min(min_positions_fallback, entropies.size());
    if (selected.size() < min_req) {
      ++fallback_count;
      std::stable_sort(entropies.begin(), entropies.end(),
                       [](const auto& a, const auto& b) { return a.first > b.first; });
      selected.clear();
      selected.reserve(min_req);
      for (size_t k = 0; k < min_req; ++k) selected.push_back(entropies[k].second);
      std::sort(selected.begin(), selected.end());
    }
    masks.push_back(std::move(selected));
  }
  return {std::move(masks), fallback_count};
}

// Evaluates EARS Eq. (8)-(9) trajectory-averaged calibrated probability gain over backbone
inline double compute_ears_gain(const std::vector<EARSTrajectory>& cand_trajs,
                                double cand_temp,
                                const std::vector<EARSTrajectory>& backbone_trajs,
                                double backbone_temp,
                                const std::vector<std::vector<size_t>>& masks) {
  const size_t n_trajs = std::min({cand_trajs.size(), backbone_trajs.size(), masks.size()});
  if (n_trajs == 0) return 0.0;
  const double inv_t_cand = 1.0 / cand_temp;
  const double inv_t_base = 1.0 / backbone_temp;
  double total_gain = 0.0;
  size_t valid_trajs = 0;
  for (size_t i = 0; i < n_trajs; ++i) {
    const auto& mask = masks[i];
    if (mask.empty()) continue;
    double traj_sum = 0.0;
    size_t valid_pos = 0;
    for (size_t t : mask) {
      if (t >= cand_trajs[i].positions.size() || t >= backbone_trajs[i].positions.size()) continue;
      const auto& cp = cand_trajs[i].positions[t];
      const auto& bp = backbone_trajs[i].positions[t];
      const int v = bp.target_token;
      if (v < 0 || static_cast<size_t>(v) >= cp.logits.size() ||
          static_cast<size_t>(v) >= bp.logits.size()) {
        continue;
      }
      const double lse_c = log_sum_exp(cp.logits, inv_t_cand);
      const double lse_b = log_sum_exp(bp.logits, inv_t_base);
      const double p_cand = std::exp(cp.logits[static_cast<size_t>(v)] * inv_t_cand - lse_c);
      const double p_base = std::exp(bp.logits[static_cast<size_t>(v)] * inv_t_base - lse_b);
      traj_sum += (p_cand - p_base);
      ++valid_pos;
    }
    if (valid_pos == 0) continue;
    ++valid_trajs;
    total_gain += traj_sum / static_cast<double>(valid_pos);
  }
  return valid_trajs > 0 ? (total_gain / static_cast<double>(valid_trajs)) : 0.0;
}

inline EARSSelectionReceipt select_uloop_schedule_ears(
    const ULoopConfig& cfg,
    const EARSCandidateData& backbone,
    const std::vector<EARSCandidateData>& candidates) {
  EARSSelectionReceipt receipt;
  receipt.config = cfg;

  auto [t_base, nll_base] = fit_ears_temperature(backbone.cal_trajectories);
  receipt.backbone_temperature = t_base;
  receipt.backbone_cal_nll = nll_base;

  auto [sel_masks, sel_fallbacks] = build_ears_entropy_masks(
      backbone.sel_trajectories, cfg.entropy_threshold, cfg.min_masked_positions);
  receipt.fallback_trajectories_triggered = sel_fallbacks;
  for (const auto& tr : backbone.sel_trajectories) receipt.total_sel_positions += tr.positions.size();
  for (const auto& m : sel_masks) receipt.masked_sel_positions += m.size();

  const bool use_held = !backbone.held_trajectories.empty();
  receipt.has_held_split = use_held;
  std::vector<std::vector<size_t>> held_masks;
  if (use_held) {
    held_masks = build_ears_entropy_masks(
                     backbone.held_trajectories, cfg.entropy_threshold, cfg.min_masked_positions)
                     .first;
  }

  std::vector<double> sel_scores_all;
  std::vector<double> held_scores_all;
  for (const auto& cand : candidates) {
    EARSCandidateResult res;
    res.schedule = cand.schedule;
    const int B = cand.schedule.extra_layer_calls();
    res.feasible = cfg.exact_budget_only ? (B == cfg.max_extra_layer_calls)
                                         : (B <= cfg.max_extra_layer_calls);
    auto [t_c, nll_c] = fit_ears_temperature(cand.cal_trajectories);
    res.temperature = t_c;
    res.cal_nll = nll_c;
    res.ears_gain_sel = compute_ears_gain(cand.sel_trajectories, t_c,
                                          backbone.sel_trajectories, t_base, sel_masks);
    if (use_held && !cand.held_trajectories.empty()) {
      res.ears_gain_held = compute_ears_gain(cand.held_trajectories, t_c,
                                             backbone.held_trajectories, t_base, held_masks);
      sel_scores_all.push_back(res.ears_gain_sel);
      held_scores_all.push_back(res.ears_gain_held);
    }
    receipt.ranking.push_back(std::move(res));
  }

  if (use_held && sel_scores_all.size() >= 2) {
    receipt.cross_split_spearman_rho = spearman_rank_correlation(sel_scores_all, held_scores_all);
  }

  std::stable_sort(receipt.ranking.begin(), receipt.ranking.end(),
                   [](const EARSCandidateResult& a, const EARSCandidateResult& b) {
                     if (a.feasible != b.feasible) return a.feasible > b.feasible;
                     if (a.ears_gain_sel != b.ears_gain_sel) return a.ears_gain_sel > b.ears_gain_sel;
                     return a.schedule.extra_layer_calls() < b.schedule.extra_layer_calls();
                   });

  bool found = false;
  for (const auto& r : receipt.ranking) {
    if (r.feasible) {
      receipt.selected_schedule = r.schedule;
      receipt.selected_ears_gain = r.ears_gain_sel;
      found = true;
      break;
    }
  }
  if (!found) {
    receipt.selected_schedule = backbone.schedule;
    receipt.selected_ears_gain = 0.0;
  }
  return receipt;
}

// ============================================================================
// 2. LatentLoop Asymmetric Compute Allocator (arXiv:2610.19975)
// ============================================================================

enum class LatentLoopStrategy {
  SequenceCompression,     // Primary LatentLoop: compress visit-1 sequence by k, widen d
  ReducedActiveExperts,    // Visit-1 activates fewer experts (e.g., 4 vs 8)
  CompressedExpertWidth,   // Visit-1 uses nested submatrix expert width d_e1 < d_e2
  CompressedResidualWidth  // Visit-1 projects residual stream to d_1 < d_2
};

inline std::string to_string(LatentLoopStrategy s) {
  switch (s) {
    case LatentLoopStrategy::SequenceCompression: return "sequence_compression";
    case LatentLoopStrategy::ReducedActiveExperts: return "reduced_active_experts";
    case LatentLoopStrategy::CompressedExpertWidth: return "compressed_expert_width";
    case LatentLoopStrategy::CompressedResidualWidth: return "compressed_residual_width";
  }
  return "unknown";
}

// Returns strictly increasing asymmetric residual update scales alpha_1 < alpha_2 <= ... <= 1.0
// (Sec. 3.1: (0.25, 1.0) optimal 2-visit; Sec. 4.5: ~2.4x ratio for 3 visits, ~2.0x for 4 visits)
inline std::vector<double> latentloop_asymmetric_scales(int num_visits, double step_ratio = 0.0) {
  if (num_visits <= 1) return {1.0};
  if (num_visits == 2 && step_ratio <= 0.0) return {0.25, 1.0};
  const double r = (step_ratio > 1.0) ? step_ratio : (num_visits == 3 ? 2.4 : 2.0);
  std::vector<double> scales(static_cast<size_t>(num_visits), 1.0);
  for (int v = num_visits - 2; v >= 0; --v) {
    scales[static_cast<size_t>(v)] = scales[static_cast<size_t>(v + 1)] / r;
  }
  return scales;
}

// Causal LatentLoop sequence compression encoder (Eq. 3 mean & App. B Eq. 7 causal conv)
// H has shape [T x d], k >= 1 is integer compression factor, l = floor(T / k).
inline Matrix latentloop_encode_mean(const Matrix& H, int k = 2) {
  if (k <= 0) throw std::invalid_argument("compression factor k must be positive");
  const size_t T = H.rows;
  const size_t d = H.cols;
  const size_t l = T / static_cast<size_t>(k);
  Matrix Z(l, d, 0.0);
  const double inv_k = 1.0 / static_cast<double>(k);
  for (size_t j = 0; j < l; ++j) {
    const size_t base = j * static_cast<size_t>(k);
    for (int u = 0; u < k; ++u) {
      for (size_t c = 0; c < d; ++c) Z(j, c) += H(base + static_cast<size_t>(u), c) * inv_k;
    }
  }
  return Z;
}

// App. B Eq. (7): Enc(H)_j = sum_{r in R} a_r (*) H_{k*j - r} (1-indexed), zero-padded before start
// kernel_weights[r] has length d for offset r = 0..R-1 (r=0 is last token of group j).
inline Matrix latentloop_encode_causal_conv(const Matrix& H,
                                            int k,
                                            const std::vector<std::vector<double>>& kernel_weights) {
  if (k <= 0) throw std::invalid_argument("compression factor k must be positive");
  const size_t T = H.rows;
  const size_t d = H.cols;
  const size_t l = T / static_cast<size_t>(k);
  Matrix Z(l, d, 0.0);
  for (size_t j = 0; j < l; ++j) {
    // 0-indexed position of group j's last token (1-indexed k*(j+1))
    const int64_t end_pos = static_cast<int64_t>((j + 1) * static_cast<size_t>(k)) - 1;
    for (size_t r = 0; r < kernel_weights.size(); ++r) {
      const int64_t src_pos = end_pos - static_cast<int64_t>(r);
      if (src_pos < 0) continue;
      const auto& a_r = kernel_weights[r];
      for (size_t c = 0; c < d; ++c) {
        Z(j, c) += a_r[c] * H(static_cast<size_t>(src_pos), c);
      }
    }
  }
  return Z;
}

// Exact Scaled Decoder (SD) causal writeback (Eq. 4 & App. B):
// Parameterized as w_s = 1 + delta_s for s in [0, k).
// In 1-indexed notation: Dec(Delta)_{k*j + s} = w_s (*) Delta_j for j=1..l, 0<=s<k, k*j+s <= T.
// In 0-indexed notation: receiver pos = (j+1)*k - 1 + s, so positions 0..k-2 receive 0!
inline Matrix latentloop_decode_writeback(const Matrix& Delta,
                                          size_t full_seq_len_T,
                                          int k,
                                          const std::vector<std::vector<double>>& writeback_w) {
  if (k <= 0) throw std::invalid_argument("compression factor k must be positive");
  if (writeback_w.size() != static_cast<size_t>(k)) {
    throw std::invalid_argument("writeback_w must contain k receiver weight vectors");
  }
  const size_t l = Delta.rows;
  const size_t d = Delta.cols;
  Matrix out(full_seq_len_T, d, 0.0);
  for (size_t j = 0; j < l; ++j) {
    const size_t first_recv = (j + 1) * static_cast<size_t>(k) - 1;  // 0-indexed end of source group
    for (int s = 0; s < k; ++s) {
      const size_t recv = first_recv + static_cast<size_t>(s);
      if (recv >= full_seq_len_T) break;
      const auto& ws = writeback_w[static_cast<size_t>(s)];
      for (size_t c = 0; c < d; ++c) out(recv, c) = ws[c] * Delta(j, c);
    }
  }
  return out;
}

// Complete two-visit LatentLoop middle-block forward (Eq. 2):
//   Z = Enc(H), Delta = F1(Z) - Z, H_tilde = H + Dec(Delta), Y = F2(H_tilde)
template <typename Visit1Fn, typename Visit2Fn>
inline Matrix execute_latentloop_middle(const Matrix& H,
                                        int k,
                                        const std::vector<std::vector<double>>& writeback_w,
                                        Visit1Fn&& f1,
                                        Visit2Fn&& f2) {
  Matrix Z = latentloop_encode_mean(H, k);
  Matrix F1Z = f1(Z);
  Matrix Delta(Z.rows, Z.cols, 0.0);
  for (size_t i = 0; i < Delta.data.size(); ++i) Delta.data[i] = F1Z.data[i] - Z.data[i];
  Matrix dec = latentloop_decode_writeback(Delta, H.rows, k, writeback_w);
  Matrix H_tilde(H.rows, H.cols, 0.0);
  for (size_t i = 0; i < H_tilde.data.size(); ++i) H_tilde.data[i] = H.data[i] + dec.data[i];
  return f2(H_tilde);
}

struct MoEArchSpec {
  int num_layers = 16;             // L stored layers (entry L/4, middle L/2, exit L/4)
  int entry_layers = 4;            // L_entry
  int middle_layers = 8;           // L_middle (visited V times)
  int exit_layers = 4;             // L_exit
  int num_visits = 2;              // V visits to middle block (V=1 is MoE Base)
  int d_model = 1408;              // d
  int d_expert = 704;              // d_e (SwiGLU expert intermediate width)
  int d_head = 176;                // d_h
  int n_q_heads = 8;
  int n_kv_heads = 2;
  int stored_experts = 64;         // E
  int active_experts = 8;          // k_active
  int seq_len = 4096;              // T
  int vocab_size = 32000;
  bool untie_middle_attention = false;
  LatentLoopStrategy strategy = LatentLoopStrategy::SequenceCompression;
  int first_visit_seq_compression = 1;     // k (2 for LatentLoop)
  int first_visit_active_experts = 8;      // for ReducedActiveExperts
  int first_visit_d_expert = 704;          // for CompressedExpertWidth
  int first_visit_d_residual = 1408;       // for CompressedResidualWidth
  std::vector<double> visit_residual_scales;  // alpha_1 < alpha_2 <= ...
};

struct MoEResourceAccounting {
  double backbone_params = 0.0;
  double total_params = 0.0;
  double kv_bytes_per_seq = 0.0;       // BF16 K/V tensor storage per sequence
  double forward_flops_per_seq = 0.0;  // 2 FLOPs per MAC (App. A exact accounting)
  double train_flops_per_token = 0.0;  // 3 * forward_flops / seq_len
};

inline MoEResourceAccounting compute_moe_resources(const MoEArchSpec& m) {
  MoEResourceAccounting acc;
  const double d = static_cast<double>(m.d_model);
  const double de = static_cast<double>(m.d_expert);
  const double dh = static_cast<double>(m.d_head);
  const double hq = static_cast<double>(m.n_q_heads);
  const double hkv = static_cast<double>(m.n_kv_heads);
  const double E = static_cast<double>(m.stored_experts);
  const double T = static_cast<double>(m.seq_len);
  const double Vvocab = static_cast<double>(m.vocab_size);

  const double attn_params_per_layer =
      d * (hq * dh) + 2.0 * d * (hkv * dh) + (hq * dh) * d + 2.0 * dh;  // Q,K,V,O + QK norm
  const double moe_params_per_layer = 3.0 * d * de * E + d * E + 2.0 * d;  // SwiGLU + router + norms

  const int unique_attn_layers =
      m.entry_layers + m.exit_layers +
      m.middle_layers * (m.untie_middle_attention ? m.num_visits : 1);
  const int unique_moe_layers = m.entry_layers + m.middle_layers + m.exit_layers;

  double extra_params = d;  // final RMSNorm
  if (m.num_visits >= 2 && m.strategy == LatentLoopStrategy::SequenceCompression &&
      m.first_visit_seq_compression > 1) {
    extra_params += static_cast<double>(m.first_visit_seq_compression) * d;  // Scaled decoder k*d
  } else if (m.num_visits >= 2 && m.strategy == LatentLoopStrategy::CompressedResidualWidth &&
             m.first_visit_d_residual < m.d_model) {
    extra_params += 2.0 * d * static_cast<double>(m.first_visit_d_residual);  // Down/up projection
  }

  acc.backbone_params =
      static_cast<double>(unique_attn_layers) * attn_params_per_layer +
      static_cast<double>(unique_moe_layers) * moe_params_per_layer + extra_params;
  acc.total_params = acc.backbone_params + 2.0 * Vvocab * d;

  // Helper: forward FLOPs & KV bytes for one layer execution at (seq, d_eff, de_eff, k_act)
  auto layer_flops = [&](double seq_n, double d_eff, double de_eff, double k_act) -> double {
    // Attention projections: Q, K, V, O
    const double qkv_o = 2.0 * seq_n * (2.0 * d_eff * (hq * dh) + 2.0 * d_eff * (hkv * dh));
    // Valid causal QK^T and AV pairs: seq_n * (seq_n + 1) / 2 pairs per head, 2 MACs (QK & AV)
    const double causal_pairs = 0.5 * seq_n * (seq_n + 1.0);
    const double attn_core = 2.0 * 2.0 * hq * causal_pairs * dh;
    // Activated SwiGLU experts (gate, up, down) + router
    const double moe = 2.0 * seq_n * (3.0 * d_eff * de_eff * k_act + d_eff * E);
    return qkv_o + attn_core + moe;
  };
  auto layer_kv_bytes = [&](double seq_n) -> double {
    // BF16 = 2 bytes per element, K and V => 2 * 2 = 4 bytes * seq_n * hkv * dh
    return 4.0 * seq_n * hkv * dh;
  };

  double fwd_flops = 0.0;
  double kv_bytes = 0.0;

  // Entry and exit executed once at full resolution
  const int once_layers = m.entry_layers + m.exit_layers;
  fwd_flops += static_cast<double>(once_layers) * layer_flops(T, d, de, static_cast<double>(m.active_experts));
  kv_bytes += static_cast<double>(once_layers) * layer_kv_bytes(T);

  // Middle block executed V times
  for (int v = 0; v < m.num_visits; ++v) {
    const bool is_early = (m.num_visits >= 2 && v < m.num_visits - 1);
    double seq_v = T;
    double d_v = d;
    double de_v = de;
    double k_v = static_cast<double>(m.active_experts);
    if (is_early) {
      if (m.strategy == LatentLoopStrategy::SequenceCompression && m.first_visit_seq_compression > 1) {
        seq_v = T / static_cast<double>(m.first_visit_seq_compression);
      } else if (m.strategy == LatentLoopStrategy::ReducedActiveExperts) {
        k_v = static_cast<double>(m.first_visit_active_experts);
      } else if (m.strategy == LatentLoopStrategy::CompressedExpertWidth) {
        de_v = static_cast<double>(m.first_visit_d_expert);
      } else if (m.strategy == LatentLoopStrategy::CompressedResidualWidth) {
        d_v = static_cast<double>(m.first_visit_d_residual);
      }
    }
    fwd_flops += static_cast<double>(m.middle_layers) * layer_flops(seq_v, d_v, de_v, k_v);
    kv_bytes += static_cast<double>(m.middle_layers) * layer_kv_bytes(seq_v);
  }

  // Vocab projection + scaled decoder writeback
  fwd_flops += 2.0 * T * d * Vvocab;
  if (m.num_visits >= 2 && m.strategy == LatentLoopStrategy::SequenceCompression &&
      m.first_visit_seq_compression > 1) {
    fwd_flops += 2.0 * T * d;  // elementwise writeback multiply-add
  }

  acc.forward_flops_per_seq = fwd_flops;
  acc.kv_bytes_per_seq = kv_bytes;
  acc.train_flops_per_token = 3.0 * fwd_flops / T;
  return acc;
}

struct LatentLoopBudgetMatchResult {
  MoEArchSpec baseline;
  MoEArchSpec allocated;
  MoEResourceAccounting baseline_resources;
  MoEResourceAccounting allocated_resources;
  int64_t baseline_steps = 0;
  int64_t allocated_steps = 0;
  double delta_backbone_params_pct = 0.0;
  double delta_total_params_pct = 0.0;
  double delta_kv_bytes_pct = 0.0;
  double delta_step_flops_pct = 0.0;
  double delta_total_train_flops_pct = 0.0;

  std::string to_json_string() const {
    std::ostringstream oss;
    oss << "{\"algorithm\":\"LatentLoop (arXiv:2610.19975)\""
        << ",\"strategy\":" << json_escape(to_string(allocated.strategy))
        << ",\"untie_middle_attention\":" << (allocated.untie_middle_attention ? "true" : "false")
        << ",\"d_model\":" << allocated.d_model
        << ",\"d_expert\":" << allocated.d_expert
        << ",\"d_head\":" << allocated.d_head
        << ",\"stored_experts\":" << allocated.stored_experts
        << ",\"active_experts_final\":" << allocated.active_experts
        << ",\"active_experts_early\":" << allocated.first_visit_active_experts
        << ",\"first_visit_seq_compression\":" << allocated.first_visit_seq_compression
        << ",\"visit_residual_scales\":[";
    for (size_t i = 0; i < allocated.visit_residual_scales.size(); ++i) {
      if (i > 0) oss << ",";
      oss << json_num(round6(allocated.visit_residual_scales[i]));
    }
    oss << "],\"delta_backbone_params_pct\":" << json_num(round4(delta_backbone_params_pct))
        << ",\"delta_kv_bytes_pct\":" << json_num(round4(delta_kv_bytes_pct))
        << ",\"delta_step_flops_pct\":" << json_num(round4(delta_step_flops_pct))
        << ",\"delta_total_train_flops_pct\":" << json_num(round6(delta_total_train_flops_pct)) << "}";
    return oss.str();
  }
};

// Exact 4-step budget matching procedure (Sec. 2.2, Fig. 1, App. A):
//   Step 1: Adjust attention head dimension d_h (even, multiple of 2) to match KV cache
//   Step 2: Adjust model width d (multiple of 16, d_e = d/2) to match FLOPs per step
//   Step 3: Adjust stored expert count E to match backbone parameter budget (with refinement pass)
//   Step 4: Choose integer optimizer steps to match total training FLOPs
inline LatentLoopBudgetMatchResult allocate_latentloop_matched_budget(
    const MoEArchSpec& baseline,
    LatentLoopStrategy strategy = LatentLoopStrategy::SequenceCompression,
    int num_visits = 2,
    int compression_k = 2,
    bool untie_middle_attention = true,
    int64_t reference_steps = 40000) {
  LatentLoopBudgetMatchResult res;
  res.baseline = baseline;
  res.baseline_resources = compute_moe_resources(baseline);
  res.baseline_steps = reference_steps;

  MoEArchSpec cand = baseline;
  cand.num_visits = num_visits;
  cand.untie_middle_attention = untie_middle_attention;
  cand.strategy = strategy;
  cand.first_visit_seq_compression =
      (strategy == LatentLoopStrategy::SequenceCompression) ? compression_k : 1;
  cand.first_visit_active_experts =
      (strategy == LatentLoopStrategy::ReducedActiveExperts)
          ? std::max(1, baseline.active_experts / 2)
          : baseline.active_experts;
  cand.visit_residual_scales = latentloop_asymmetric_scales(num_visits);

  // Step 1: Match KV cache by scaling d_h (keep even for RoPE pairs)
  const double base_eff_kv_layers =
      static_cast<double>(baseline.entry_layers + baseline.exit_layers +
                          baseline.middle_layers * baseline.num_visits);
  const double early_kv_factor =
      (strategy == LatentLoopStrategy::SequenceCompression && compression_k > 1)
          ? (1.0 / static_cast<double>(compression_k))
          : 1.0;
  const double cand_eff_kv_layers =
      static_cast<double>(cand.entry_layers + cand.exit_layers + cand.middle_layers) +
      static_cast<double>(std::max(0, num_visits - 1) * cand.middle_layers) * early_kv_factor;
  const double ideal_dh = static_cast<double>(baseline.d_head) * base_eff_kv_layers / cand_eff_kv_layers;
  cand.d_head = std::max(2, static_cast<int>(std::llround(ideal_dh / 2.0) * 2));

  const double de_ratio = static_cast<double>(baseline.d_expert) / static_cast<double>(baseline.d_model);

  // Steps 2 & 3 (two alternating passes so router FLOPs from adjusted E are exact)
  for (int pass = 0; pass < 3; ++pass) {
    // Step 2: Search d (multiples of 16) minimizing |F_step - F_base|
    int best_d = cand.d_model;
    double best_f_err = std::numeric_limits<double>::infinity();
    const int d_lo = std::max(64, (baseline.d_model / 2 / 16) * 16);
    const int d_hi = ((baseline.d_model * 2) / 16) * 16;
    for (int d_try = d_lo; d_try <= d_hi; d_try += 16) {
      cand.d_model = d_try;
      cand.d_expert = std::max(16, static_cast<int>(std::llround(d_try * de_ratio / 8.0) * 8));
      cand.first_visit_d_expert =
          (strategy == LatentLoopStrategy::CompressedExpertWidth) ? std::max(16, cand.d_expert / 2)
                                                                  : cand.d_expert;
      cand.first_visit_d_residual =
          (strategy == LatentLoopStrategy::CompressedResidualWidth) ? std::max(32, cand.d_model / 2)
                                                                    : cand.d_model;
      const auto r = compute_moe_resources(cand);
      const double err = std::abs(r.forward_flops_per_seq - res.baseline_resources.forward_flops_per_seq);
      if (err < best_f_err) {
        best_f_err = err;
        best_d = d_try;
      }
    }
    cand.d_model = best_d;
    cand.d_expert = std::max(16, static_cast<int>(std::llround(best_d * de_ratio / 8.0) * 8));
    cand.first_visit_d_expert =
        (strategy == LatentLoopStrategy::CompressedExpertWidth) ? std::max(16, cand.d_expert / 2)
                                                                : cand.d_expert;
    cand.first_visit_d_residual =
        (strategy == LatentLoopStrategy::CompressedResidualWidth) ? std::max(32, cand.d_model / 2)
                                                                  : cand.d_model;

    // Step 3: Solve exact stored expert count E minimizing |P_b - P_b_base|
    int best_E = cand.stored_experts;
    double best_p_err = std::numeric_limits<double>::infinity();
    const int e_lo = std::max(cand.active_experts, baseline.stored_experts / 3);
    const int e_hi = baseline.stored_experts * 4;
    for (int e_try = e_lo; e_try <= e_hi; ++e_try) {
      cand.stored_experts = e_try;
      const auto r = compute_moe_resources(cand);
      const double err = std::abs(r.backbone_params - res.baseline_resources.backbone_params);
      if (err < best_p_err) {
        best_p_err = err;
        best_E = e_try;
      }
    }
    cand.stored_experts = best_E;
  }

  res.allocated = cand;
  res.allocated_resources = compute_moe_resources(cand);

  // Step 4: Match total training FLOPs via integer optimizer step count
  const double total_base_flops =
      static_cast<double>(reference_steps) * res.baseline_resources.forward_flops_per_seq;
  res.allocated_steps = std::max<int64_t>(
      1, static_cast<int64_t>(std::llround(total_base_flops / res.allocated_resources.forward_flops_per_seq)));
  const double total_cand_flops =
      static_cast<double>(res.allocated_steps) * res.allocated_resources.forward_flops_per_seq;

  // Eq. (6): signed percentage difference Delta X = 100 * (X / X_base - 1)
  auto pct = [](double x, double base) { return base > 0.0 ? 100.0 * (x / base - 1.0) : 0.0; };
  res.delta_backbone_params_pct =
      pct(res.allocated_resources.backbone_params, res.baseline_resources.backbone_params);
  res.delta_total_params_pct =
      pct(res.allocated_resources.total_params, res.baseline_resources.total_params);
  res.delta_kv_bytes_pct =
      pct(res.allocated_resources.kv_bytes_per_seq, res.baseline_resources.kv_bytes_per_seq);
  res.delta_step_flops_pct =
      pct(res.allocated_resources.forward_flops_per_seq, res.baseline_resources.forward_flops_per_seq);
  res.delta_total_train_flops_pct = pct(total_cand_flops, total_base_flops);
  return res;
}

// Power-law compute-optimal frontier (LatentLoop Sec. 4.2 Eq. 5):
//   L_hat(F, D) = E + A * (F / 1e9)^(-alpha) + K * (D / 1e10)^(-beta)
struct PowerLawScalingCurve {
  double E = 1.65;
  double A = 0.50;
  double alpha = 0.34;
  double K = 0.45;
  double beta = 0.28;

  double predict_nll(double F_flops_per_tok, double D_tokens) const {
    return E + A * std::pow(F_flops_per_tok / 1e9, -alpha) + K * std::pow(D_tokens / 1e10, -beta);
  }

  // Exact analytical minimizer of L_hat(F, C / F) for fixed total compute C = F * D
  std::tuple<double, double, double> compute_optimal_point(double C_total_flops) const {
    const double cA = A * std::pow(1e9, alpha);
    const double cK = K * std::pow(1e10, beta);
    // d/dF [cA F^{-alpha} + cK C^{-beta} F^{beta}] = 0 => F^{alpha+beta} = (alpha * cA)/(beta * cK) * C^beta
    const double F_opt = std::pow((alpha * cA) / (beta * cK) * std::pow(C_total_flops, beta),
                                  1.0 / (alpha + beta));
    const double D_opt = C_total_flops / F_opt;
    return {F_opt, D_opt, predict_nll(F_opt, D_opt)};
  }
};

// ============================================================================
// 3A. LoopKV: Exact Multiple-Choice Knapsack Planner & Two-Stage V Fetch
//     (arXiv:2611.04137)
// ============================================================================

enum class LoopKVMode : uint8_t {
  Int4 = 0,
  Int2 = 1,
  ShareFinalLoop = 2
};

inline std::string to_string(LoopKVMode m) {
  switch (m) {
    case LoopKVMode::Int4: return "INT4";
    case LoopKVMode::Int2: return "INT2";
    case LoopKVMode::ShareFinalLoop: return "SHARE_FINAL";
  }
  return "UNKNOWN";
}

struct LoopKVByteModel {
  int num_loops = 4;       // T (last loop index T-1 is fixed INT4 source)
  int num_layers = 24;     // L
  int n_kv_heads = 16;
  int head_dim = 128;
  int group_size = 32;     // KIVI group size (FP16 scale + FP16 zero = 32 bits / 32 elems = 1 bpe)

  // Exact bytes per token and cell (K + V combined)
  double bytes_per_cell_bf16() const {
    return 2.0 * static_cast<double>(n_kv_heads) * static_cast<double>(head_dim) * 2.0;
  }
  double bytes_per_cell_int4() const {
    const double elems = 2.0 * static_cast<double>(n_kv_heads) * static_cast<double>(head_dim);
    const double meta_bits_per_elem = 32.0 / static_cast<double>(group_size);
    return elems * (4.0 + meta_bits_per_elem) / 8.0;
  }
  double bytes_per_cell_int2() const {
    const double elems = 2.0 * static_cast<double>(n_kv_heads) * static_cast<double>(head_dim);
    const double meta_bits_per_elem = 32.0 / static_cast<double>(group_size);
    return elems * (2.0 + meta_bits_per_elem) / 8.0;
  }
  // Skipping 2-bit V lo-plane saves 2 bits * (n_kv_heads * head_dim) bytes per INT4 cell
  double v_lo_plane_bytes_per_cell() const {
    return static_cast<double>(n_kv_heads) * static_cast<double>(head_dim) * 2.0 / 8.0;
  }
  double uniform_kivi4_stored_kib() const {
    return static_cast<double>(num_loops * num_layers) * bytes_per_cell_int4() / 1024.0;
  }
};

struct LoopKVCellProfile {
  int loop_idx = 0;         // 0 .. T-1
  int layer_idx = 0;        // 0 .. L-1
  double damage_int4 = 0.0; // d_{c, INT4} (e.g., fp32 KL / KL_share)
  double damage_int2 = 0.0; // d_{c, INT2}
  double damage_share = 0.0;// d_{c, ShareFinalLoop}
};

struct LoopKVPlan {
  LoopKVByteModel model;
  bool feasible = false;
  std::vector<LoopKVMode> cell_modes;  // Indexed as [loop * num_layers + layer]
  double total_damage = 0.0;
  double total_stored_kib = 0.0;       // Per history token across all loops & layers
  double total_read_kib = 0.0;         // Without V-precision savings
  double kivi4_stored_kib = 0.0;
  double memory_savings_vs_kivi4 = 0.0;
  int count_int4 = 0;
  int count_int2 = 0;
  int count_share = 0;

  LoopKVMode mode_at(int loop_idx, int layer_idx) const {
    return cell_modes.at(static_cast<size_t>(loop_idx * model.num_layers + layer_idx));
  }

  std::string to_json_string() const {
    std::ostringstream oss;
    oss << "{\"algorithm\":\"LoopKV Exact MC-Knapsack DP (arXiv:2611.04137)\""
        << ",\"feasible\":" << (feasible ? "true" : "false")
        << ",\"num_loops\":" << model.num_loops
        << ",\"num_layers\":" << model.num_layers
        << ",\"total_damage\":" << json_num(round6(total_damage))
        << ",\"total_stored_kib_per_tok\":" << json_num(round4(total_stored_kib))
        << ",\"total_read_kib_per_tok\":" << json_num(round4(total_read_kib))
        << ",\"kivi4_stored_kib_per_tok\":" << json_num(round4(kivi4_stored_kib))
        << ",\"memory_savings_vs_kivi4\":" << json_num(round6(memory_savings_vs_kivi4))
        << ",\"count_int4\":" << count_int4
        << ",\"count_int2\":" << count_int2
        << ",\"count_share\":" << count_share << "}";
    return oss.str();
  }
};

// Exact multiple-choice knapsack DP (LoopKV Sec. 3.1 Eq. 2):
//   min sum_{c,o} x_{c,o} r_o
//   s.t. sum_{c,o} x_{c,o} d_{c,o} <= max_damage (D_max)
//        sum_{c,o} x_{c,o} s_o     <= max_stored_kib (M_max)
//
// Final loop (t = T-1) is fixed at INT4 (source pool read by shared cells).
// Because all free cells share exact per-option costs (s4, r4), (s2, r2), (0, r4),
// the counts (n_int2, n_share) are in 1-to-1 bijection with exact (stored_bytes, read_bytes),
// enabling an O(N^3) exact DP with ZERO discretization error on continuous KL damages!
inline LoopKVPlan solve_loopkv_knapsack_dp(const LoopKVByteModel& model,
                                           const std::vector<LoopKVCellProfile>& profiles,
                                           double max_damage,
                                           double max_stored_kib = std::numeric_limits<double>::infinity()) {
  LoopKVPlan plan;
  plan.model = model;
  plan.feasible = false;
  if (model.num_loops < 1 || model.num_layers < 1 ||
      model.n_kv_heads < 1 || model.head_dim < 1 || model.group_size < 1 ||
      !std::isfinite(max_damage) || max_damage < 0.0 ||
      std::isnan(max_stored_kib) || max_stored_kib < 0.0) {
    return plan;
  }
  plan.kivi4_stored_kib = model.uniform_kivi4_stored_kib();
  const int T = model.num_loops;
  const int L = model.num_layers;
  const size_t total_cells = static_cast<size_t>(T) * static_cast<size_t>(L);
  plan.cell_modes.assign(total_cells, LoopKVMode::Int4);

  // Organize profiles by (loop, layer)
  std::vector<LoopKVCellProfile> grid(total_cells);
  std::vector<bool> seen(total_cells, false);
  for (const auto& p : profiles) {
    if (p.loop_idx < 0 || p.loop_idx >= T || p.layer_idx < 0 || p.layer_idx >= L) {
      throw std::invalid_argument("LoopKV profile cell index out of range");
    }
    const size_t idx = static_cast<size_t>(p.loop_idx * L + p.layer_idx);
    grid[idx] = p;
    seen[idx] = true;
  }

  const double s4 = model.bytes_per_cell_int4() / 1024.0;
  const double s2 = model.bytes_per_cell_int2() / 1024.0;
  const double r4 = s4;
  const double r2 = s2;

  // Final loop (T-1) is always INT4 source
  double base_damage = 0.0;
  double base_stored = static_cast<double>(L) * s4;
  double base_read = static_cast<double>(L) * r4;
  for (int l = 0; l < L; ++l) {
    const size_t idx = static_cast<size_t>((T - 1) * L + l);
    if (seen[idx]) base_damage += grid[idx].damage_int4;
  }

  // Free cells: loops 0 .. T-2 across all L layers
  std::vector<size_t> free_cells;
  free_cells.reserve(static_cast<size_t>(std::max(0, T - 1) * L));
  for (int t = 0; t < T - 1; ++t) {
    for (int l = 0; l < L; ++l) {
      free_cells.push_back(static_cast<size_t>(t * L + l));
    }
  }

  const size_t N = free_cells.size();
  const size_t stride = N + 1;
  const double INF = std::numeric_limits<double>::infinity();

  // dp[n2 * stride + ns] = min cumulative damage among first `step` cells with n2 INT2 & ns SHARE
  std::vector<double> dp_cur(stride * stride, INF);
  std::vector<double> dp_nxt(stride * stride, INF);
  // Backpointers: choice[step][n2 * stride + ns] in {0=Int4, 1=Int2, 2=Share}
  std::vector<std::vector<uint8_t>> choice(N, std::vector<uint8_t>(stride * stride, 0));

  dp_cur[0] = 0.0;
  for (size_t step = 0; step < N; ++step) {
    const auto& cell = grid[free_cells[step]];
    const double d4 = cell.damage_int4;
    const double d2 = cell.damage_int2;
    const double ds = cell.damage_share;

    const size_t max_k = step + 1;
    // Clear reachable triangle in dp_nxt
    for (size_t n2 = 0; n2 <= max_k; ++n2) {
      for (size_t ns = 0; ns + n2 <= max_k; ++ns) {
        dp_nxt[n2 * stride + ns] = INF;
      }
    }

    for (size_t n2 = 0; n2 <= step; ++n2) {
      for (size_t ns = 0; ns + n2 <= step; ++ns) {
        const double cur = dp_cur[n2 * stride + ns];
        if (!std::isfinite(cur)) continue;

        // Option 0: INT4 => (n2, ns)
        {
          const size_t dst = n2 * stride + ns;
          const double cand = cur + d4;
          if (cand < dp_nxt[dst]) {
            dp_nxt[dst] = cand;
            choice[step][dst] = static_cast<uint8_t>(LoopKVMode::Int4);
          }
        }
        // Option 1: INT2 => (n2 + 1, ns)
        {
          const size_t dst = (n2 + 1) * stride + ns;
          const double cand = cur + d2;
          if (cand < dp_nxt[dst]) {
            dp_nxt[dst] = cand;
            choice[step][dst] = static_cast<uint8_t>(LoopKVMode::Int2);
          }
        }
        // Option 2: SHARE => (n2, ns + 1)
        {
          const size_t dst = n2 * stride + (ns + 1);
          const double cand = cur + ds;
          if (cand < dp_nxt[dst]) {
            dp_nxt[dst] = cand;
            choice[step][dst] = static_cast<uint8_t>(LoopKVMode::ShareFinalLoop);
          }
        }
      }
    }
    std::swap(dp_cur, dp_nxt);
  }

  // Select optimal feasible (n2, ns) minimizing total read bytes, tie-breaking by stored bytes then damage
  double best_read = INF;
  double best_stored = INF;
  double best_damage = INF;
  size_t best_n2 = 0, best_ns = 0;
  bool found = false;

  for (size_t n2 = 0; n2 <= N; ++n2) {
    for (size_t ns = 0; ns + n2 <= N; ++ns) {
      const double free_dmg = dp_cur[n2 * stride + ns];
      if (!std::isfinite(free_dmg)) continue;
      const double tot_dmg = base_damage + free_dmg;
      if (!(tot_dmg <= max_damage + 1e-12)) continue;
      const size_t n4 = N - n2 - ns;
      const double tot_stored = base_stored + static_cast<double>(n4) * s4 + static_cast<double>(n2) * s2;
      if (!(tot_stored <= max_stored_kib + 1e-9)) continue;
      const double tot_read = base_read + static_cast<double>(n4 + ns) * r4 + static_cast<double>(n2) * r2;

      const bool better =
          !found || (tot_read < best_read - 1e-9) ||
          (std::abs(tot_read - best_read) <= 1e-9 && tot_stored < best_stored - 1e-9) ||
          (std::abs(tot_read - best_read) <= 1e-9 && std::abs(tot_stored - best_stored) <= 1e-9 &&
           tot_dmg < best_damage);
      if (better) {
        found = true;
        best_read = tot_read;
        best_stored = tot_stored;
        best_damage = tot_dmg;
        best_n2 = n2;
        best_ns = ns;
      }
    }
  }

  if (!found) {
    plan.feasible = false;
    return plan;
  }

  // Backtrack exact optimal cell assignments
  size_t cur_n2 = best_n2;
  size_t cur_ns = best_ns;
  for (size_t step = N; step-- > 0;) {
    const uint8_t ch = choice[step][cur_n2 * stride + cur_ns];
    const auto mode = static_cast<LoopKVMode>(ch);
    plan.cell_modes[free_cells[step]] = mode;
    if (mode == LoopKVMode::Int2) --cur_n2;
    else if (mode == LoopKVMode::ShareFinalLoop) --cur_ns;
  }

  plan.feasible = true;
  plan.total_damage = best_damage;
  plan.total_stored_kib = best_stored;
  plan.total_read_kib = best_read;
  plan.memory_savings_vs_kivi4 =
      plan.kivi4_stored_kib > 0.0 ? (1.0 - plan.total_stored_kib / plan.kivi4_stored_kib) : 0.0;
  for (auto m : plan.cell_modes) {
    if (m == LoopKVMode::Int4) ++plan.count_int4;
    else if (m == LoopKVMode::Int2) ++plan.count_int2;
    else ++plan.count_share;
  }
  return plan;
}

// Two-Stage Bit-Plane INT4 Value Quantizer & Selective-Low-2-Bit Fetch Simulator (Sec. 3.3, Prop. 1, Alg. 1)
struct BitPlaneVPage {
  size_t num_tokens = 0;
  size_t head_dim = 0;
  size_t group_size = 32;
  // Packed 2-bit planes (4 codes per byte)
  std::vector<uint8_t> hi_plane;
  std::vector<uint8_t> lo_plane;
  std::vector<double> scales;      // [num_tokens * num_groups]
  std::vector<double> zero_points; // [num_tokens * num_groups]

  size_t num_groups() const { return (head_dim + group_size - 1) / group_size; }

  static BitPlaneVPage quantize(const Matrix& V, size_t group_size = 32) {
    BitPlaneVPage page;
    page.num_tokens = V.rows;
    page.head_dim = V.cols;
    page.group_size = std::max<size_t>(1, group_size);
    const size_t ng = page.num_groups();
    const size_t total_elems = V.rows * V.cols;
    const size_t packed_bytes = (total_elems + 3) / 4;
    page.hi_plane.assign(packed_bytes, 0);
    page.lo_plane.assign(packed_bytes, 0);
    page.scales.assign(V.rows * ng, 0.0);
    page.zero_points.assign(V.rows * ng, 0.0);

    for (size_t t = 0; t < V.rows; ++t) {
      for (size_t g = 0; g < ng; ++g) {
        const size_t c0 = g * page.group_size;
        const size_t c1 = std::min(V.cols, c0 + page.group_size);
        double vmin = V(t, c0), vmax = V(t, c0);
        for (size_t c = c0 + 1; c < c1; ++c) {
          vmin = std::min(vmin, V(t, c));
          vmax = std::max(vmax, V(t, c));
        }
        const double scale = (vmax > vmin) ? ((vmax - vmin) / 15.0) : 0.0;
        page.scales[t * ng + g] = scale;
        page.zero_points[t * ng + g] = vmin;
        for (size_t c = c0; c < c1; ++c) {
          uint8_t code = 0;
          if (scale > 0.0) {
            const double q = std::round((V(t, c) - vmin) / scale);
            code = static_cast<uint8_t>(std::clamp(q, 0.0, 15.0));
          }
          const uint8_t hi = static_cast<uint8_t>(code >> 2);    // floor(c / 4)
          const uint8_t lo = static_cast<uint8_t>(code & 0x03u); // c mod 4
          const size_t idx = t * V.cols + c;
          const size_t byte_idx = idx >> 2;
          const unsigned shift = static_cast<unsigned>((idx & 3u) * 2u);
          page.hi_plane[byte_idx] |= static_cast<uint8_t>(hi << shift);
          page.lo_plane[byte_idx] |= static_cast<uint8_t>(lo << shift);
        }
      }
    }
    return page;
  }

  uint8_t read_hi(size_t token, size_t col) const {
    const size_t idx = token * head_dim + col;
    return static_cast<uint8_t>((hi_plane[idx >> 2] >> ((idx & 3u) * 2u)) & 0x03u);
  }
  uint8_t read_lo(size_t token, size_t col) const {
    const size_t idx = token * head_dim + col;
    return static_cast<uint8_t>((lo_plane[idx >> 2] >> ((idx & 3u) * 2u)) & 0x03u);
  }
};

struct SelectiveVFetchResult {
  std::vector<double> output_full_int4;
  std::vector<double> output_selective;
  std::vector<bool> hot_mask;
  double max_abs_output_error = 0.0;       // ||Delta o||_inf
  double prop1_tight_bound = 0.0;          // 1.5 * sum_{j in C} a_j * sigma_j
  double prop1_loose_bound = 0.0;          // 1.5 * sigma_max * |C| * 2^{-tau} * a_max
  size_t hot_tokens = 0;
  size_t cold_tokens = 0;
  size_t full_int4_v_bytes_read = 0;
  size_t selective_v_bytes_read = 0;
  double v_read_savings_fraction = 0.0;
};

// Simulates LoopKV Algorithm 1 streaming attention-aware V precision with Proposition 1 verification.
// `scores[j]` are raw pre-softmax attention logits s_j = q . k_j / sqrt(d).
// `seed_m0` is the published sink maximum m_0 (or -inf if unseeded).
inline SelectiveVFetchResult simulate_loopkv_selective_v_fetch(
    const BitPlaneVPage& page,
    const std::vector<double>& scores,
    double tau = 14.0,
    double seed_m0 = -std::numeric_limits<double>::infinity()) {
  if (scores.size() != page.num_tokens) {
    throw std::invalid_argument("scores length must match page.num_tokens");
  }
  if (std::isnan(seed_m0)) {
    throw std::invalid_argument("seed_m0 must not be NaN");
  }
  const size_t N = page.num_tokens;
  const size_t D = page.head_dim;
  const size_t ng = page.num_groups();
  const double threshold_delta = tau * std::log(2.0);

  SelectiveVFetchResult res;
  res.output_full_int4.assign(D, 0.0);
  res.output_selective.assign(D, 0.0);
  res.hot_mask.assign(N, false);
  if (N == 0) return res;

  // Full-sequence softmax partition function: when seed_m0 is finite, include the sink
  // anchor mass exp(seed_m0 - global_max) in Z and a_max so Proposition 1's loose bound
  // a_j <= 2^{-tau} * a_max holds unconditionally even when seed_m0 > max(scores)!
  const bool has_sink = std::isfinite(seed_m0);
  double global_max = has_sink ? seed_m0 : -std::numeric_limits<double>::infinity();
  for (double s : scores) global_max = std::max(global_max, s);

  std::vector<double> attn_w(N, 0.0);
  double denom = has_sink ? std::exp(seed_m0 - global_max) : 0.0;
  for (size_t j = 0; j < N; ++j) {
    attn_w[j] = std::exp(scores[j] - global_max);
    denom += attn_w[j];
  }
  double a_max = 0.0;
  if (denom > 0.0) {
    const double inv_z = 1.0 / denom;
    if (has_sink) a_max = std::exp(seed_m0 - global_max) * inv_z;
    for (double& a : attn_w) {
      a *= inv_z;
      a_max = std::max(a_max, a);
    }
  }

  double running_max = seed_m0;
  double sigma_max = 0.0;
  double tight_sum = 0.0;

  for (size_t j = 0; j < N; ++j) {
    if (scores[j] > running_max) running_max = scores[j];
    const bool is_hot = (scores[j] >= running_max - threshold_delta);
    res.hot_mask[j] = is_hot;
    if (is_hot) ++res.hot_tokens;
    else ++res.cold_tokens;

    const double aj = attn_w[j];
    double tok_sigma_max = 0.0;
    for (size_t g = 0; g < ng; ++g) {
      const double sc = page.scales[j * ng + g];
      tok_sigma_max = std::max(tok_sigma_max, sc);
      sigma_max = std::max(sigma_max, sc);
    }
    if (!is_hot) tight_sum += aj * tok_sigma_max;

    for (size_t c = 0; c < D; ++c) {
      const size_t g = c / page.group_size;
      const double sc = page.scales[j * ng + g];
      const double zp = page.zero_points[j * ng + g];
      const double hi = static_cast<double>(page.read_hi(j, c));
      const double lo = static_cast<double>(page.read_lo(j, c));
      const double v_full = zp + sc * (4.0 * hi + lo);
      const double v_sel = zp + sc * (4.0 * hi + (is_hot ? lo : 1.5));  // Sec. 3.3 midpoint 1.5
      res.output_full_int4[c] += aj * v_full;
      res.output_selective[c] += aj * v_sel;
    }
  }

  for (size_t c = 0; c < D; ++c) {
    res.max_abs_output_error =
        std::max(res.max_abs_output_error, std::abs(res.output_selective[c] - res.output_full_int4[c]));
  }
  res.prop1_tight_bound = 1.5 * tight_sum;
  res.prop1_loose_bound = 1.5 * sigma_max * static_cast<double>(res.cold_tokens) *
                          std::pow(2.0, -tau) * a_max;

  const size_t plane_bytes_per_tok = (D * 2 + 7) / 8;
  res.full_int4_v_bytes_read = N * 2 * plane_bytes_per_tok;
  res.selective_v_bytes_read = N * plane_bytes_per_tok + res.hot_tokens * plane_bytes_per_tok;
  res.v_read_savings_fraction =
      res.full_int4_v_bytes_read > 0
          ? (1.0 - static_cast<double>(res.selective_v_bytes_read) /
                       static_cast<double>(res.full_int4_v_bytes_read))
          : 0.0;
  return res;
}

// ============================================================================
// 3B. LoopVQ: Sub 1-Bit Cross-Loop Vector Quantization (arXiv:2611.05304)
// ============================================================================

struct LoopVQConfig {
  int num_loops_coupled = 4;   // T_c (couples T_c consecutive loops)
  int subvec_dim = 16;         // G (16 => 0.5 bpe, 32 => 0.25 bpe with 8-bit codes)
  int codebook_bits = 8;       // b (K = 2^b entries, default 256)
  int head_dim = 128;          // D (must be divisible by c = G / T_c)
  int kmeans_iters = 25;
  uint64_t seed = 20261104ULL;

  int channels_per_loop() const { return subvec_dim / num_loops_coupled; }
  int num_codewords() const { return 1 << codebook_bits; }
  int num_groups() const { return head_dim / channels_per_loop(); }
  double bits_per_element() const {
    return static_cast<double>(codebook_bits) / static_cast<double>(subvec_dim);
  }
};

struct LoopVQPackedCache {
  LoopVQConfig cfg;
  size_t num_tokens = 0;
  std::vector<uint8_t> packed_bits;  // Exact bit-packed codebook indices

  double actual_bits_per_element() const {
    const size_t total_scalars =
        num_tokens * static_cast<size_t>(cfg.num_loops_coupled) * static_cast<size_t>(cfg.head_dim);
    if (total_scalars == 0) return 0.0;
    return static_cast<double>(packed_bits.size() * 8ULL) / static_cast<double>(total_scalars);
  }
};

struct LoopVQMetrics {
  double bits_per_element = 0.0;
  double mse = 0.0;
  double snr_db = 0.0;
  std::vector<double> per_loop_mse;
  std::vector<double> per_loop_snr_db;
};

class LoopVQCodec {
 public:
  LoopVQConfig cfg;
  // One codebook per channel group g in [0, D/c): codebooks[g] has shape [K x G]
  std::vector<Matrix> codebooks;

  LoopVQCodec() = default;
  explicit LoopVQCodec(const LoopVQConfig& c) : cfg(c) { validate_cfg(); }

  void validate_cfg() const {
    if (cfg.num_loops_coupled <= 0 || cfg.subvec_dim <= 0 ||
        cfg.subvec_dim % cfg.num_loops_coupled != 0) {
      throw std::invalid_argument("LoopVQ: subvec_dim G must be divisible by T_c");
    }
    const int c = cfg.channels_per_loop();
    if (cfg.head_dim <= 0 || cfg.head_dim % c != 0) {
      throw std::invalid_argument("LoopVQ: head_dim D must be divisible by c = G / T_c");
    }
    if (cfg.codebook_bits <= 0 || cfg.codebook_bits > 16) {
      throw std::invalid_argument("LoopVQ: codebook_bits must be in [1, 16]");
    }
  }

  // Input tensor layout: loop_kv[m] has shape [N_tokens x D] for m in 0..T_c-1
  // Forms coupled sub-vector z_j^{(g)} (Eq. 4): [z_j]_{i * T_c + m} = x^{(m)}_{j, g*c + i}
  std::vector<double> extract_coupled(const std::vector<Matrix>& loop_kv,
                                      size_t tok,
                                      int group_g) const {
    const int Tc = cfg.num_loops_coupled;
    const int c = cfg.channels_per_loop();
    std::vector<double> z(static_cast<size_t>(cfg.subvec_dim), 0.0);
    for (int i = 0; i < c; ++i) {
      const size_t ch = static_cast<size_t>(group_g * c + i);
      for (int m = 0; m < Tc; ++m) {
        z[static_cast<size_t>(i * Tc + m)] = loop_kv[static_cast<size_t>(m)](tok, ch);
      }
    }
    return z;
  }

  void validate_fitted(const char* caller) const {
    validate_cfg();
    const size_t n_groups = static_cast<size_t>(cfg.num_groups());
    const size_t K = static_cast<size_t>(cfg.num_codewords());
    const size_t G = static_cast<size_t>(cfg.subvec_dim);
    if (codebooks.size() != n_groups) {
      throw std::logic_error(std::string(caller) + ": codec must be fitted before use");
    }
    for (size_t g = 0; g < n_groups; ++g) {
      if (codebooks[g].rows != K || codebooks[g].cols != G) {
        throw std::logic_error(std::string(caller) + ": codebook shape mismatch with config");
      }
    }
  }

  void validate_loop_kv_shapes(const std::vector<Matrix>& loop_kv,
                               const char* caller,
                               bool allow_empty_tokens) const {
    validate_cfg();
    const int Tc = cfg.num_loops_coupled;
    if (static_cast<int>(loop_kv.size()) != Tc) {
      throw std::invalid_argument(std::string(caller) + ": expected T_c loop matrices");
    }
    const size_t N = loop_kv[0].rows;
    if (!allow_empty_tokens && N == 0) {
      throw std::invalid_argument(std::string(caller) + ": expected non-empty token matrices");
    }
    const size_t D = static_cast<size_t>(cfg.head_dim);
    for (int m = 0; m < Tc; ++m) {
      if (loop_kv[static_cast<size_t>(m)].rows != N || loop_kv[static_cast<size_t>(m)].cols != D) {
        throw std::invalid_argument(std::string(caller) + ": loop_kv[m] shape must be [N x head_dim]");
      }
    }
  }

  // Fits codebooks via deterministic k-means++ + Fisher-weighted Lloyd (Eq. 3).
  // Optional `fisher_weights[tok]` (length N_tokens) weights each token's sub-vectors by omega_n.
  void fit(const std::vector<Matrix>& calib_loop_kv,
           const std::vector<double>& fisher_weights = {}) {
    validate_loop_kv_shapes(calib_loop_kv, "LoopVQ::fit", false);
    const size_t N = calib_loop_kv[0].rows;
    const int G = cfg.subvec_dim;
    const int K = cfg.num_codewords();
    const int n_groups = cfg.num_groups();
    codebooks.assign(static_cast<size_t>(n_groups), Matrix(static_cast<size_t>(K), static_cast<size_t>(G), 0.0));

    std::mt19937_64 rng(cfg.seed);

    for (int g = 0; g < n_groups; ++g) {
      // Collect N coupled vectors of dimension G
      Matrix Z(N, static_cast<size_t>(G), 0.0);
      for (size_t j = 0; j < N; ++j) {
        const auto zj = extract_coupled(calib_loop_kv, j, g);
        for (int u = 0; u < G; ++u) Z(j, static_cast<size_t>(u)) = zj[static_cast<size_t>(u)];
      }
      Matrix& B = codebooks[static_cast<size_t>(g)];

      // k-means++ initialization
      const size_t k_init = std::min<size_t>(static_cast<size_t>(K), N);
      std::vector<double> min_dist2(N, std::numeric_limits<double>::infinity());
      size_t first = static_cast<size_t>(rng() % N);
      for (int u = 0; u < G; ++u) B(0, static_cast<size_t>(u)) = Z(first, static_cast<size_t>(u));
      for (size_t r = 1; r < k_init; ++r) {
        double sum_d2 = 0.0;
        for (size_t j = 0; j < N; ++j) {
          double d2 = 0.0;
          for (int u = 0; u < G; ++u) {
            const double diff = Z(j, static_cast<size_t>(u)) - B(r - 1, static_cast<size_t>(u));
            d2 += diff * diff;
          }
          if (d2 < min_dist2[j]) min_dist2[j] = d2;
          const double w = (j < fisher_weights.size() && fisher_weights[j] > 0.0) ? fisher_weights[j] : 1.0;
          sum_d2 += w * min_dist2[j];
        }
        size_t chosen = r % N;
        if (sum_d2 > 1e-18) {
          std::uniform_real_distribution<double> uni(0.0, sum_d2);
          double target = uni(rng);
          double acc = 0.0;
          for (size_t j = 0; j < N; ++j) {
            const double w = (j < fisher_weights.size() && fisher_weights[j] > 0.0) ? fisher_weights[j] : 1.0;
            acc += w * min_dist2[j];
            if (acc >= target) {
              chosen = j;
              break;
            }
          }
        }
        for (int u = 0; u < G; ++u) B(r, static_cast<size_t>(u)) = Z(chosen, static_cast<size_t>(u));
      }
      // If K > N, copy existing points with tiny deterministic jitter
      for (size_t r = k_init; r < static_cast<size_t>(K); ++r) {
        for (int u = 0; u < G; ++u) B(r, static_cast<size_t>(u)) = Z(r % N, static_cast<size_t>(u));
      }

      // Fisher-weighted Lloyd iterations (Eq. 3)
      std::vector<uint32_t> assign(N, 0);
      std::vector<double> pt_err(N, 0.0);
      std::vector<double> w_sum(static_cast<size_t>(K), 0.0);
      Matrix new_B(static_cast<size_t>(K), static_cast<size_t>(G), 0.0);

      for (int it = 0; it < cfg.kmeans_iters; ++it) {
        bool changed = false;
        std::fill(w_sum.begin(), w_sum.end(), 0.0);
        std::fill(new_B.data.begin(), new_B.data.end(), 0.0);

        for (size_t j = 0; j < N; ++j) {
          const double* zj = Z.data.data() + j * static_cast<size_t>(G);
          double best_d2 = std::numeric_limits<double>::infinity();
          uint32_t best_r = 0;
          for (int r = 0; r < K; ++r) {
            const double* er = B.data.data() + static_cast<size_t>(r * G);
            double d2 = 0.0;
            for (int u = 0; u < G; ++u) {
              const double diff = zj[u] - er[u];
              d2 += diff * diff;
            }
            if (d2 < best_d2) {
              best_d2 = d2;
              best_r = static_cast<uint32_t>(r);
            }
          }
          if (assign[j] != best_r) {
            assign[j] = best_r;
            changed = true;
          }
          const double w = (j < fisher_weights.size() && fisher_weights[j] > 0.0) ? fisher_weights[j] : 1.0;
          pt_err[j] = w * best_d2;
          w_sum[best_r] += w;
          double* dst = new_B.data.data() + static_cast<size_t>(best_r) * static_cast<size_t>(G);
          for (int u = 0; u < G; ++u) dst[u] += w * zj[u];
        }

        for (int r = 0; r < K; ++r) {
          if (w_sum[static_cast<size_t>(r)] > 0.0) {
            const double inv_w = 1.0 / w_sum[static_cast<size_t>(r)];
            for (int u = 0; u < G; ++u) {
              B(static_cast<size_t>(r), static_cast<size_t>(u)) =
                  new_B(static_cast<size_t>(r), static_cast<size_t>(u)) * inv_w;
            }
          } else if (r < static_cast<int>(N)) {
            // Re-seed empty cluster to worst-error point
            const size_t worst = static_cast<size_t>(
                std::max_element(pt_err.begin(), pt_err.end()) - pt_err.begin());
            for (int u = 0; u < G; ++u) {
              B(static_cast<size_t>(r), static_cast<size_t>(u)) = Z(worst, static_cast<size_t>(u));
            }
            pt_err[worst] = 0.0;
          }
        }
        if (!changed && it > 0) break;
      }
    }
  }

  // Exact Loop-Aware Output-Matching Codebook Fine-Tuning (Sec. 4.2 Eq. 6 & App. A.2 Eq. 9):
  // Given a differentiable loss callback:
  //   grad_fn(reconstructed_loop_kv) -> pair<loss_scalar, dLoss_dReconstructed_loop_kv>
  // computes the EXACT no-STE gradient (Eq. 9) accumulated over assigned tokens, updates all
  // codebooks with Adam, and recomputes nearest-entry assignments at every step.
  template <typename LossGradFn>
  std::vector<double> fine_tune_output_matching(const std::vector<Matrix>& calib_loop_kv,
                                                LossGradFn&& loss_grad_fn,
                                                int steps = 20,
                                                double lr = 1e-2) {
    validate_fitted("LoopVQ::fine_tune_output_matching");
    validate_loop_kv_shapes(calib_loop_kv, "LoopVQ::fine_tune_output_matching", false);
    const int Tc = cfg.num_loops_coupled;
    const int c = cfg.channels_per_loop();
    const int G = cfg.subvec_dim;
    const int K = cfg.num_codewords();
    const int n_groups = cfg.num_groups();
    const size_t N = calib_loop_kv[0].rows;

    // Adam moment buffers per group codebook
    std::vector<Matrix> m1(static_cast<size_t>(n_groups), Matrix(static_cast<size_t>(K), static_cast<size_t>(G), 0.0));
    std::vector<Matrix> m2(static_cast<size_t>(n_groups), Matrix(static_cast<size_t>(K), static_cast<size_t>(G), 0.0));
    constexpr double beta1 = 0.9, beta2 = 0.999, eps = 1e-8;

    std::vector<double> loss_history;
    loss_history.reserve(static_cast<size_t>(steps));

    for (int step = 1; step <= steps; ++step) {
      // Recompute exact nearest-entry assignments under current codebooks
      std::vector<std::vector<uint32_t>> assigns(static_cast<size_t>(n_groups), std::vector<uint32_t>(N, 0));
      std::vector<Matrix> recon(static_cast<size_t>(Tc), Matrix(N, static_cast<size_t>(cfg.head_dim), 0.0));
      for (int g = 0; g < n_groups; ++g) {
        const Matrix& B = codebooks[static_cast<size_t>(g)];
        for (size_t j = 0; j < N; ++j) {
          const auto zj = extract_coupled(calib_loop_kv, j, g);
          double best_d2 = std::numeric_limits<double>::infinity();
          uint32_t best_r = 0;
          for (int r = 0; r < K; ++r) {
            const double* er = B.data.data() + static_cast<size_t>(r * G);
            double d2 = 0.0;
            for (int u = 0; u < G; ++u) {
              const double diff = zj[static_cast<size_t>(u)] - er[u];
              d2 += diff * diff;
            }
            if (d2 < best_d2) {
              best_d2 = d2;
              best_r = static_cast<uint32_t>(r);
            }
          }
          assigns[static_cast<size_t>(g)][j] = best_r;
          for (int i = 0; i < c; ++i) {
            const size_t ch = static_cast<size_t>(g * c + i);
            for (int m = 0; m < Tc; ++m) {
              recon[static_cast<size_t>(m)](j, ch) = B(best_r, static_cast<size_t>(i * Tc + m));
            }
          }
        }
      }

      auto [loss, grad_recon] = loss_grad_fn(recon);
      loss_history.push_back(loss);

      // Exact App. A.2 Eq. (9): [dJ / d e_r]_{i*T_c + m} = sum_{j: a(z_j)=r} dJ / d x_hat^{(m)}_{j, gc+i}
      const double bc1 = 1.0 - std::pow(beta1, static_cast<double>(step));
      const double bc2 = 1.0 - std::pow(beta2, static_cast<double>(step));
      for (int g = 0; g < n_groups; ++g) {
        Matrix grad_B(static_cast<size_t>(K), static_cast<size_t>(G), 0.0);
        for (size_t j = 0; j < N; ++j) {
          const uint32_t r = assigns[static_cast<size_t>(g)][j];
          for (int i = 0; i < c; ++i) {
            const size_t ch = static_cast<size_t>(g * c + i);
            for (int m = 0; m < Tc; ++m) {
              grad_B(r, static_cast<size_t>(i * Tc + m)) += grad_recon[static_cast<size_t>(m)](j, ch);
            }
          }
        }
        Matrix& B = codebooks[static_cast<size_t>(g)];
        Matrix& M1 = m1[static_cast<size_t>(g)];
        Matrix& M2 = m2[static_cast<size_t>(g)];
        for (size_t idx = 0; idx < B.data.size(); ++idx) {
          const double gr = grad_B.data[idx];
          M1.data[idx] = beta1 * M1.data[idx] + (1.0 - beta1) * gr;
          M2.data[idx] = beta2 * M2.data[idx] + (1.0 - beta2) * gr * gr;
          const double m_hat = M1.data[idx] / bc1;
          const double v_hat = M2.data[idx] / bc2;
          B.data[idx] -= lr * m_hat / (std::sqrt(v_hat) + eps);
        }
      }
    }
    return loss_history;
  }

  // Packs T_c loop steps together into exact bit-packed index stream
  LoopVQPackedCache pack(const std::vector<Matrix>& loop_kv) const {
    validate_fitted("LoopVQ::pack");
    validate_loop_kv_shapes(loop_kv, "LoopVQ::pack", true);
    const int G = cfg.subvec_dim;
    const int K = cfg.num_codewords();
    const int n_groups = cfg.num_groups();
    const size_t N = loop_kv[0].rows;

    LoopVQPackedCache out;
    out.cfg = cfg;
    out.num_tokens = N;
    const size_t total_codes = N * static_cast<size_t>(n_groups);
    const size_t total_bits = total_codes * static_cast<size_t>(cfg.codebook_bits);
    out.packed_bits.assign((total_bits + 7) / 8, 0);

    size_t bit_pos = 0;
    for (size_t j = 0; j < N; ++j) {
      for (int g = 0; g < n_groups; ++g) {
        const auto zj = extract_coupled(loop_kv, j, g);
        const Matrix& B = codebooks[static_cast<size_t>(g)];
        double best_d2 = std::numeric_limits<double>::infinity();
        uint32_t best_r = 0;
        for (int r = 0; r < K; ++r) {
          const double* er = B.data.data() + static_cast<size_t>(r * G);
          double d2 = 0.0;
          for (int u = 0; u < G; ++u) {
            const double diff = zj[static_cast<size_t>(u)] - er[u];
            d2 += diff * diff;
          }
          if (d2 < best_d2) {
            best_d2 = d2;
            best_r = static_cast<uint32_t>(r);
          }
        }
        // Write cfg.codebook_bits LSB-first
        for (int b = 0; b < cfg.codebook_bits; ++b) {
          if ((best_r >> b) & 1u) {
            out.packed_bits[bit_pos >> 3] |= static_cast<uint8_t>(1u << (bit_pos & 7u));
          }
          ++bit_pos;
        }
      }
    }
    return out;
  }

  // Unpacks all T_c loop steps via per-loop codebook slice lookup (Eq. 5 & Algorithm 1)
  std::vector<Matrix> unpack(const LoopVQPackedCache& packed) const {
    validate_fitted("LoopVQ::unpack");
    if (packed.cfg.num_loops_coupled != cfg.num_loops_coupled ||
        packed.cfg.subvec_dim != cfg.subvec_dim ||
        packed.cfg.codebook_bits != cfg.codebook_bits ||
        packed.cfg.head_dim != cfg.head_dim) {
      throw std::invalid_argument("LoopVQ::unpack: packed cache config mismatch");
    }
    const int Tc = cfg.num_loops_coupled;
    const int c = cfg.channels_per_loop();
    const int n_groups = cfg.num_groups();
    const size_t N = packed.num_tokens;
    const size_t bits_per_tok = static_cast<size_t>(n_groups) * static_cast<size_t>(cfg.codebook_bits);
    if (bits_per_tok > 0 && N > (std::numeric_limits<size_t>::max() / bits_per_tok)) {
      throw std::invalid_argument("LoopVQ::unpack: bit length overflow");
    }
    const size_t required_bits = N * bits_per_tok;
    if (packed.packed_bits.size() > std::numeric_limits<size_t>::max() / 8 ||
        packed.packed_bits.size() * 8 < required_bits) {
      throw std::invalid_argument("LoopVQ::unpack: packed_bits buffer too small for num_tokens");
    }
    std::vector<Matrix> recon(static_cast<size_t>(Tc), Matrix(N, static_cast<size_t>(cfg.head_dim), 0.0));

    size_t bit_pos = 0;
    for (size_t j = 0; j < N; ++j) {
      for (int g = 0; g < n_groups; ++g) {
        uint32_t code = 0;
        for (int b = 0; b < cfg.codebook_bits; ++b) {
          const uint32_t bit = (packed.packed_bits[bit_pos >> 3] >> (bit_pos & 7u)) & 1u;
          code |= (bit << b);
          ++bit_pos;
        }
        const Matrix& B = codebooks[static_cast<size_t>(g)];
        for (int i = 0; i < c; ++i) {
          const size_t ch = static_cast<size_t>(g * c + i);
          for (int m = 0; m < Tc; ++m) {
            recon[static_cast<size_t>(m)](j, ch) = B(code, static_cast<size_t>(i * Tc + m));
          }
        }
      }
    }
    return recon;
  }

  LoopVQMetrics evaluate(const std::vector<Matrix>& orig_loop_kv) const {
    const auto packed = pack(orig_loop_kv);
    const auto recon = unpack(packed);
    LoopVQMetrics met;
    met.bits_per_element = packed.actual_bits_per_element();
    const size_t Tc = orig_loop_kv.size();
    met.per_loop_mse.assign(Tc, 0.0);
    met.per_loop_snr_db.assign(Tc, 0.0);
    double tot_sig = 0.0, tot_err = 0.0;
    size_t tot_elems = 0;
    for (size_t m = 0; m < Tc; ++m) {
      double sig = 0.0, err = 0.0;
      const size_t sz = orig_loop_kv[m].data.size();
      for (size_t i = 0; i < sz; ++i) {
        const double x = orig_loop_kv[m].data[i];
        const double d = x - recon[m].data[i];
        sig += x * x;
        err += d * d;
      }
      met.per_loop_mse[m] = sz > 0 ? (err / static_cast<double>(sz)) : 0.0;
      met.per_loop_snr_db[m] = (err > 1e-30) ? (10.0 * std::log10(sig / err)) : 120.0;
      tot_sig += sig;
      tot_err += err;
      tot_elems += sz;
    }
    met.mse = tot_elems > 0 ? (tot_err / static_cast<double>(tot_elems)) : 0.0;
    met.snr_db = (tot_err > 1e-30) ? (10.0 * std::log10(tot_sig / tot_err)) : 120.0;
    return met;
  }
};

// ============================================================================
// 4. PASTree: Pairwise-Scored Tree-Based Speculative Decoding (arXiv:2612.38485)
// ============================================================================

enum class PASTreeScoringMode {
  // Baseline DDTree marginal scoring:
  //   - When BlockDraftStepInput::marginal_logits_are_full_vocab_log_probs == false (default),
  //     normalizes marginal_logits over the K top candidates (exhibits PASTree Sec. 3.1 top-K
  //     tail-mass inflation when omitted vocabulary tail mass is large).
  //   - When marginal_logits_are_full_vocab_log_probs == true, uses exp(marginal_logits[c])
  //     directly as exact full-vocabulary marginal probabilities without top-K renormalization.
  MarginalDDTree,
  PairwisePASTree  // Eq. (6) bottom: softmax(S_t(T_{t-1}, .)) over top-K candidates
};

// Per-depth draft candidate block from a block-parallel drafter (DFlash-2 / DSpark)
// Position t in [0..D-1] predicts draft depth t+1 (depth 0 is verified root anchor).
struct BlockDraftStepInput {
  std::vector<int> candidate_token_ids;   // C_t, size K (e.g., K=16)
  std::vector<double> marginal_logits;    // U_t(T_t), size K (raw logits, or full-vocab log-probs if flag set)
  // Pair score matrix S_t[prev_cand_idx][cur_cand_idx]:
  //   - For t == 0 (depth 1): shape [1 x K] (single parent = verified root token)
  //   - For t >= 1 (depth t+1): shape [K_prev x K]
  Matrix pair_scores;
  bool marginal_logits_are_full_vocab_log_probs = false;  // If true, MarginalDDTree uses exp() without top-K re-softmax
};

// Exact DFlash-2 Path Selector score computation (Eq. 5):
//   S_t(T_{t-1}, T_t) = U_t(T_t) + < A(T_{t-1}) (*) H(h_t), B(T_t) >
inline Matrix compute_dflash2_pair_scores(const std::vector<double>& U_t,
                                          const Matrix& A_prev_emb,   // [K_prev x d_p]
                                          const std::vector<double>& H_ht, // [d_p]
                                          const Matrix& B_cur_emb) {  // [K_cur x d_p]
  const size_t Kp = A_prev_emb.rows;
  const size_t Kc = B_cur_emb.rows;
  const size_t dp = H_ht.size();
  Matrix S(Kp, Kc, 0.0);
  for (size_t p = 0; p < Kp; ++p) {
    for (size_t c = 0; c < Kc; ++c) {
      double dot = 0.0;
      for (size_t d = 0; d < dp; ++d) dot += (A_prev_emb(p, d) * H_ht[d]) * B_cur_emb(c, d);
      S(p, c) = U_t[c] + dot;
    }
  }
  return S;
}

struct PASTreeNode {
  int node_id = 0;
  int parent_id = -1;       // -1 for root
  int depth = 0;            // 0 for root, 1..D for draft nodes
  int token_id = 0;
  int cand_idx = 0;         // Index into C_{depth-1}
  int sibling_rank = 0;     // Rank among siblings under parent
  double step_prob = 1.0;   // s(parent, node)
  double path_score = 1.0;  // Cumulative product gamma along root->node path
};

// Compact Tree-Aware Attention Mask (Sec. 4.2.1): [N_tree x N_tree] only!
struct TreeAttentionMetadata {
  size_t num_tree_nodes = 0;
  int64_t history_len = 0;
  std::vector<int64_t> position_ids;             // history_len + depth[i]
  std::vector<std::vector<uint64_t>> mask_words; // Bit j set in row i iff j is ancestor of i or j==i
  std::vector<std::vector<int>> ancestor_paths;  // Exact root->i node index chain

  bool attends_to(size_t query_node, size_t key_node) const {
    return ((mask_words[query_node][key_node >> 6] >> (key_node & 63u)) & 1ULL) != 0ULL;
  }
};

// Compact Tree-Aware GDN Verification & Parent-Fork Schedule (Sec. 4.2.2)
struct GdnForkOp {
  int node_id = 0;
  int parent_id = -1;
  int depth = 0;
  int src_state_slot = 0;  // Parent state slot read
  int dst_state_slot = 0;  // Output state slot written (== src_state_slot iff in-place, zero copy!)
  bool forked_copy = false;
};

struct TreeGdnMetadata {
  size_t num_tree_nodes = 0;
  int tree_depth = 0;                   // d = max depth of tree
  int neumann_binary_steps = 0;         // M = ceil(log2(d + 1)) (Eq. 10)
  int peak_state_slots = 0;             // Optimal compact state slots (<= num_leaves)
  int total_fork_copies = 0;            // Exact minimal copies == num_leaves - 1
  std::vector<int> parent_ids;          // Compact parent-pointer table
  std::vector<int> depths;
  std::vector<std::vector<int>> level_buckets;  // Parallel-executable nodes per depth 0..d
  std::vector<GdnForkOp> fork_schedule;         // Topological parent-pointer state-fork schedule
};

struct PASTreeResult {
  PASTreeScoringMode mode = PASTreeScoringMode::PairwisePASTree;
  std::vector<PASTreeNode> nodes;
  TreeAttentionMetadata attn_meta;
  TreeGdnMetadata gdn_meta;

  std::string to_json_string() const {
    std::ostringstream oss;
    oss << "{\"algorithm\":\"PASTree (arXiv:2612.38485)\""
        << ",\"mode\":" << json_escape((mode == PASTreeScoringMode::PairwisePASTree) ? "pairwise_pastree" : "marginal_ddtree")
        << ",\"num_tree_nodes\":" << nodes.size()
        << ",\"tree_depth\":" << gdn_meta.tree_depth
        << ",\"neumann_binary_steps\":" << gdn_meta.neumann_binary_steps
        << ",\"peak_gdn_state_slots\":" << gdn_meta.peak_state_slots
        << ",\"total_gdn_fork_copies\":" << gdn_meta.total_fork_copies << "}";
    return oss.str();
  }
};

inline TreeAttentionMetadata build_tree_attention_metadata(const std::vector<PASTreeNode>& nodes,
                                                           int64_t history_len = 0) {
  TreeAttentionMetadata meta;
  const size_t N = nodes.size();
  meta.num_tree_nodes = N;
  meta.history_len = history_len;
  meta.position_ids.resize(N);
  const size_t n_words = (N + 63) / 64;
  meta.mask_words.assign(N, std::vector<uint64_t>(n_words, 0ULL));
  meta.ancestor_paths.resize(N);

  for (size_t i = 0; i < N; ++i) {
    meta.position_ids[i] = history_len + static_cast<int64_t>(nodes[i].depth);
    std::vector<int> path;
    int cur = static_cast<int>(i);
    std::vector<bool> visited(N, false);
    while (cur >= 0) {
      if (visited[static_cast<size_t>(cur)]) {
        throw std::runtime_error("PASTree cycle detected in parent pointers");
      }
      visited[static_cast<size_t>(cur)] = true;
      path.push_back(cur);
      meta.mask_words[i][static_cast<size_t>(cur) >> 6] |= (1ULL << (static_cast<size_t>(cur) & 63u));
      cur = nodes[static_cast<size_t>(cur)].parent_id;
    }
    std::reverse(path.begin(), path.end());
    meta.ancestor_paths[i] = std::move(path);
  }
  return meta;
}

inline TreeGdnMetadata build_tree_gdn_metadata(const std::vector<PASTreeNode>& nodes) {
  TreeGdnMetadata meta;
  const size_t N = nodes.size();
  meta.num_tree_nodes = N;
  meta.parent_ids.resize(N, -1);
  meta.depths.resize(N, 0);
  if (N == 0) return meta;

  std::vector<std::vector<int>> children(N);
  int max_d = 0;
  for (size_t i = 0; i < N; ++i) {
    const int p = nodes[i].parent_id;
    if (i == 0) {
      if (p != -1) {
        throw std::invalid_argument("build_tree_gdn_metadata: node 0 must be unique root (parent_id == -1)");
      }
    } else {
      if (p < 0 || static_cast<size_t>(p) >= i) {
        throw std::invalid_argument("build_tree_gdn_metadata: tree nodes must be topologically ordered (0 <= parent_id < i)");
      }
    }
    if (nodes[i].depth < 0) {
      throw std::invalid_argument("build_tree_gdn_metadata: node depth must be non-negative");
    }
    meta.parent_ids[i] = p;
    meta.depths[i] = nodes[i].depth;
    max_d = std::max(max_d, nodes[i].depth);
    if (p >= 0) {
      children[static_cast<size_t>(p)].push_back(static_cast<int>(i));
    }
  }
  meta.tree_depth = max_d;
  int M = 0;
  while ((1 << M) < (max_d + 1)) ++M;
  meta.neumann_binary_steps = M;

  meta.level_buckets.resize(static_cast<size_t>(max_d + 1));
  for (size_t i = 0; i < N; ++i) {
    meta.level_buckets[static_cast<size_t>(nodes[i].depth)].push_back(static_cast<int>(i));
  }

  // Optimal zero-redundant-copy parent-pointer state-fork schedule:
  // A parent's first child reuses the parent's state slot IN-PLACE (zero copy);
  // each additional sibling forks from parent's slot before the in-place child overwrites it!
  // We order non-in-place (forked) children BEFORE the in-place child so parent's slot is intact.
  std::vector<int> assigned_slot(N, -1);
  int next_slot = 0;
  assigned_slot[0] = next_slot++;
  meta.fork_schedule.push_back(GdnForkOp{0, -1, 0, 0, 0, false});

  for (int d = 0; d < max_d; ++d) {
    for (int u : meta.level_buckets[static_cast<size_t>(d)]) {
      const auto& ch = children[static_cast<size_t>(u)];
      if (ch.empty()) continue;
      const int p_slot = assigned_slot[static_cast<size_t>(u)];
      // First emit forked copies for children[1..k-1] while parent state in p_slot is untouched
      for (size_t ci = 1; ci < ch.size(); ++ci) {
        const int v = ch[ci];
        const int new_slot = next_slot++;
        assigned_slot[static_cast<size_t>(v)] = new_slot;
        meta.fork_schedule.push_back(GdnForkOp{v, u, d + 1, p_slot, new_slot, true});
        ++meta.total_fork_copies;
      }
      // Finally emit the in-place continuation for children[0] reusing p_slot (ZERO copy!)
      const int v0 = ch[0];
      assigned_slot[static_cast<size_t>(v0)] = p_slot;
      meta.fork_schedule.push_back(GdnForkOp{v0, u, d + 1, p_slot, p_slot, false});
    }
  }
  meta.peak_state_slots = next_slot;
  return meta;
}

// Exact Algorithm 1 (PASTree Sec. A.2): Max-Heap Expansion Tree Constructor
inline PASTreeResult build_pastree(int root_token_id,
                                   const std::vector<BlockDraftStepInput>& steps,
                                   size_t max_tree_nodes,
                                   PASTreeScoringMode mode = PASTreeScoringMode::PairwisePASTree,
                                   int64_t history_len = 0) {
  PASTreeResult res;
  res.mode = mode;
  const size_t D = steps.size();
  if (max_tree_nodes == 0) return res;

  // Precompute normalized conditional probabilities and sorted child rankings per (step, parent_cand)
  // ranked_children[t][p_idx] = vector of (prob, child_cand_idx) sorted descending
  std::vector<std::vector<std::vector<std::pair<double, int>>>> ranked_children(D);
  for (size_t t = 0; t < D; ++t) {
    const size_t Kc = steps[t].candidate_token_ids.size();
    const size_t Kp = (t == 0) ? 1 : steps[t - 1].candidate_token_ids.size();
    if (steps[t].marginal_logits.size() != Kc) {
      throw std::invalid_argument("build_pastree: marginal_logits length must match candidate_token_ids");
    }
    if (mode == PASTreeScoringMode::PairwisePASTree &&
        (steps[t].pair_scores.rows != Kp || steps[t].pair_scores.cols != Kc)) {
      throw std::invalid_argument("build_pastree: pair_scores shape mismatch");
    }
    ranked_children[t].resize(Kp);
    std::vector<double> marg_probs;
    if (steps[t].marginal_logits_are_full_vocab_log_probs) {
      marg_probs.resize(Kc, 0.0);
      for (size_t c = 0; c < Kc; ++c) {
        const double lp = steps[t].marginal_logits[c];
        if (!std::isfinite(lp) || lp > 1e-12) {
          throw std::invalid_argument("build_pastree: full-vocab log-probabilities must be finite and <= 0");
        }
        marg_probs[c] = std::clamp(std::exp(lp), 0.0, 1.0);
      }
    } else {
      marg_probs = softmax(steps[t].marginal_logits, 1.0);
    }
    for (size_t p = 0; p < Kp; ++p) {
      std::vector<double> probs;
      if (mode == PASTreeScoringMode::MarginalDDTree) {
        probs = marg_probs;
      } else {
        std::vector<double> row(Kc, 0.0);
        for (size_t c = 0; c < Kc; ++c) row[c] = steps[t].pair_scores(p, c);
        probs = softmax(row, 1.0);  // Eq. (6)
      }
      auto& list = ranked_children[t][p];
      list.reserve(Kc);
      for (size_t c = 0; c < Kc; ++c) list.push_back({probs[c], static_cast<int>(c)});
      std::stable_sort(list.begin(), list.end(),
                       [](const auto& a, const auto& b) { return a.first > b.first; });
    }
  }

  // Root node 0
  res.nodes.push_back(PASTreeNode{0, -1, 0, root_token_id, 0, 0, 1.0, 1.0});
  if (D == 0 || max_tree_nodes == 1) {
    res.attn_meta = build_tree_attention_metadata(res.nodes, history_len);
    res.gdn_meta = build_tree_gdn_metadata(res.nodes);
    return res;
  }

  struct HeapItem {
    double gamma = 0.0;        // Path cumulative score (heap key)
    double gamma_minus = 1.0;  // Parent path score
    int parent_node_id = 0;
    int parent_cand_idx = 0;
    int depth = 1;             // 1..D
    int sibling_rank = 0;
    int child_cand_idx = 0;
    double step_prob = 0.0;

    bool operator<(const HeapItem& o) const {
      if (gamma != o.gamma) return gamma < o.gamma;  // std::priority_queue is max-heap
      return depth > o.depth;                        // prefer shallower on exact tie
    }
  };

  std::priority_queue<HeapItem> heap;
  if (!ranked_children[0][0].empty()) {
    const auto [p0, c0] = ranked_children[0][0][0];
    heap.push(HeapItem{p0, 1.0, 0, 0, 1, 0, c0, p0});
  }

  while (res.nodes.size() < max_tree_nodes && !heap.empty()) {
    const HeapItem top = heap.top();
    heap.pop();

    const int new_id = static_cast<int>(res.nodes.size());
    const int tok_id =
        steps[static_cast<size_t>(top.depth - 1)].candidate_token_ids[static_cast<size_t>(top.child_cand_idx)];
    res.nodes.push_back(PASTreeNode{
        new_id, top.parent_node_id, top.depth, tok_id, top.child_cand_idx,
        top.sibling_rank, top.step_prob, top.gamma});

    // Depth expansion (Algorithm 1 lines 13-17)
    if (static_cast<size_t>(top.depth) < D) {
      const auto& next_kids =
          ranked_children[static_cast<size_t>(top.depth)][static_cast<size_t>(top.child_cand_idx)];
      if (!next_kids.empty()) {
        const auto [pc, cc] = next_kids[0];
        heap.push(HeapItem{top.gamma * pc, top.gamma, new_id, top.child_cand_idx,
                           top.depth + 1, 0, cc, pc});
      }
    }

    // Width expansion (Algorithm 1 lines 18-22)
    const auto& sibs =
        ranked_children[static_cast<size_t>(top.depth - 1)][static_cast<size_t>(top.parent_cand_idx)];
    if (static_cast<size_t>(top.sibling_rank + 1) < sibs.size()) {
      const auto [pu, cu] = sibs[static_cast<size_t>(top.sibling_rank + 1)];
      heap.push(HeapItem{top.gamma_minus * pu, top.gamma_minus, top.parent_node_id,
                         top.parent_cand_idx, top.depth, top.sibling_rank + 1, cu, pu});
    }
  }

  res.attn_meta = build_tree_attention_metadata(res.nodes, history_len);
  res.gdn_meta = build_tree_gdn_metadata(res.nodes);
  return res;
}

// Exact Inverse-Free Binary-Factorized Neumann Parallel Tree GDN Solver (PASTree Sec. 4.2.2 Eq. 7-11)
// Supports both ungated delta rule (g_i = 0, beta_i = 1, Eq. 1-4) and gated delta rule
// S_i = exp(g_i) * (I - beta_i k_i k_i^T) S_{parent(i)} + beta_i k_i v_i^T.
// Returns outputs O [N x d_v] where O_i = S_i^T q_i (scaled by q_scale).
inline Matrix verify_tree_gdn_inverse_free(const PASTreeResult& tree,
                                           const Matrix& S_init,     // [d_k x d_v]
                                           const Matrix& Q,          // [N x d_k]
                                           const Matrix& K,          // [N x d_k]
                                           const Matrix& V,          // [N x d_v]
                                           const std::vector<double>& log_decay_g, // [N], <= 0
                                           const std::vector<double>& beta_step,   // [N], in (0, 1]
                                           double q_scale = 1.0) {
  const size_t N = tree.nodes.size();
  const size_t dk = K.cols;
  const size_t dv = V.cols;
  if (N == 0) return Matrix(0, dv, 0.0);
  if (S_init.rows != dk || S_init.cols != dv ||
      Q.rows != N || Q.cols != dk || K.rows != N || V.rows != N ||
      log_decay_g.size() != N || beta_step.size() != N ||
      tree.attn_meta.num_tree_nodes != N) {
    throw std::invalid_argument("verify_tree_gdn_inverse_free: matrix/vector shape mismatch");
  }

  // Cumulative log-decay along each node's ancestor chain G_i = sum_{u in path(i)} g_u
  // Strictly enforce topological ordering (parent_id < i) so L is guaranteed strictly lower-triangular!
  std::vector<double> G(N, 0.0);
  for (size_t i = 0; i < N; ++i) {
    const int p = tree.nodes[i].parent_id;
    if (i == 0) {
      if (p != -1) {
        throw std::invalid_argument("verify_tree_gdn_inverse_free: root node 0 must have parent_id == -1");
      }
    } else {
      if (p < 0 || static_cast<size_t>(p) >= i) {
        throw std::invalid_argument("verify_tree_gdn_inverse_free: tree nodes must be topologically ordered (0 <= parent_id < i)");
      }
    }
    G[i] = (p >= 0 ? G[static_cast<size_t>(p)] : 0.0) + log_decay_g[i];
  }

  // Strictly lower-triangular ancestor adjacency matrix L (Eq. 4 + gating)
  Matrix L(N, N, 0.0);
  for (size_t i = 0; i < N; ++i) {
    for (size_t j = 0; j < i; ++j) {
      if (!tree.attn_meta.attends_to(i, j)) continue;  // j must be strict ancestor of i
      const double kk = vec_dot(K.data.data() + i * dk, K.data.data() + j * dk, dk);
      L(i, j) = beta_step[i] * kk * std::exp(G[i] - G[j]);
    }
  }

  // Residual RHS R_i = beta_i * (v_i - exp(G_i) * S_init^T k_i)
  Matrix R(N, dv, 0.0);
  for (size_t i = 0; i < N; ++i) {
    const double eGi = std::exp(G[i]);
    const double bi = beta_step[i];
    for (size_t c = 0; c < dv; ++c) {
      double sk = 0.0;
      for (size_t r = 0; r < dk; ++r) sk += S_init(r, c) * K(i, r);
      R(i, c) = bi * (V(i, c) - eGi * sk);
    }
  }

  // Binary-factorized exact finite Neumann series (Eq. 10-11):
  //   U = prod_{s=0}^{M-1} (I + N^{2^s}) R, where N = -L and M = ceil(log2(d + 1))
  Matrix U = R;
  Matrix X(N, N, 0.0);
  for (size_t idx = 0; idx < X.data.size(); ++idx) X.data[idx] = -L.data[idx];

  const int M = tree.gdn_meta.neumann_binary_steps;
  for (int s = 0; s < M; ++s) {
    Matrix IX = X;
    for (size_t i = 0; i < N; ++i) IX(i, i) += 1.0;
    U = matmul(IX, U);
    if (s + 1 < M) X = matmul(X, X);
  }

  // Parallel output readout: O_i = q_scale * (exp(G_i) S_init^T q_i + sum_{j in anc(i)} exp(G_i - G_j) (k_j^T q_i) U_j)
  Matrix O(N, dv, 0.0);
  for (size_t i = 0; i < N; ++i) {
    const double eGi = std::exp(G[i]);
    for (size_t c = 0; c < dv; ++c) {
      double sq = 0.0;
      for (size_t r = 0; r < dk; ++r) sq += S_init(r, c) * Q(i, r);
      double acc = eGi * sq;
      for (int anc : tree.attn_meta.ancestor_paths[i]) {
        const size_t j = static_cast<size_t>(anc);
        const double kq = vec_dot(K.data.data() + j * dk, Q.data.data() + i * dk, dk);
        acc += std::exp(G[i] - G[j]) * kq * U(j, c);
      }
      O(i, c) = q_scale * acc;
    }
  }
  return O;
}

// ReplaySSM accepted-path GDN state recovery (PASTree Sec. 2.3.2 & 4.2.2)
inline Matrix replay_accepted_gdn_state(const PASTreeResult& tree,
                                        int accepted_leaf_node_id,
                                        const Matrix& S_init,
                                        const Matrix& K,
                                        const Matrix& V,
                                        const std::vector<double>& log_decay_g,
                                        const std::vector<double>& beta_step) {
  Matrix S = S_init;
  const size_t dk = K.cols;
  const size_t dv = V.cols;
  for (int idx : tree.attn_meta.ancestor_paths.at(static_cast<size_t>(accepted_leaf_node_id))) {
    const size_t t = static_cast<size_t>(idx);
    const double eg = std::exp(log_decay_g[t]);
    const double bt = beta_step[t];
    // S_new = eg * S + bt * k_t (v_t - eg * S^T k_t)^T
    std::vector<double> stk(dv, 0.0);
    for (size_t c = 0; c < dv; ++c) {
      double sum = 0.0;
      for (size_t r = 0; r < dk; ++r) sum += S(r, c) * K(t, r);
      stk[c] = sum;
    }
    for (size_t r = 0; r < dk; ++r) {
      const double kr = K(t, r);
      for (size_t c = 0; c < dv; ++c) {
        S(r, c) = eg * S(r, c) + bt * kr * (V(t, c) - eg * stk[c]);
      }
    }
  }
  return S;
}

// Evaluates exact matched draft length (including root bonus = 1 + matched draft tokens)
// for a single ground-truth continuation sequence against a constructed draft tree.
inline int tree_greedy_accepted_length(const PASTreeResult& tree,
                                       const std::vector<int>& target_continuation) {
  int cur_node = 0;
  int matched = 0;
  for (int tgt_tok : target_continuation) {
    int next_node = -1;
    for (const auto& nd : tree.nodes) {
      if (nd.parent_id == cur_node && nd.token_id == tgt_tok) {
        next_node = nd.node_id;
        break;
      }
    }
    if (next_node < 0) break;
    cur_node = next_node;
    ++matched;
  }
  return 1 + matched;  // +1 bonus token from target verification
}

// Exact expected acceptance length E[1 + matched_draft_tokens] under a true generative
// conditional probability oracle `true_cond_prob(prefix_tokens, next_token) -> double`.
template <typename CondProbFn>
inline double compute_tree_expected_acceptance_length(const PASTreeResult& tree,
                                                      CondProbFn&& true_cond_prob) {
  // Expected accepted length = 1 + sum_{v in T \ {root}} P_true(path(root -> v))
  // because indicator events of reaching distinct nodes at depth d are mutually exclusive!
  const size_t N = tree.nodes.size();
  if (N == 0) return 0.0;
  std::vector<double> path_prob(N, 0.0);
  path_prob[0] = 1.0;
  double expected_len = 1.0;
  for (size_t i = 1; i < N; ++i) {
    const int p = tree.nodes[i].parent_id;
    std::vector<int> prefix;
    for (int anc : tree.attn_meta.ancestor_paths[static_cast<size_t>(p)]) {
      prefix.push_back(tree.nodes[static_cast<size_t>(anc)].token_id);
    }
    const double cp = true_cond_prob(prefix, tree.nodes[i].token_id);
    path_prob[i] = path_prob[static_cast<size_t>(p)] * cp;
    expected_len += path_prob[i];
  }
  return expected_len;
}

// ============================================================================
// 5. DraftPort: Cross-Model & Cross-Tokenizer Parallel Drafter Porting
//    (arXiv:2612.39087)
// ============================================================================

// Eq. (4): proportional layer mapping l'_k = max(1, round(l_k * L' / L)) (1-indexed layers)
inline std::vector<int> draftport_map_layers(const std::vector<int>& source_layers_1idx,
                                             int source_depth_L,
                                             int target_depth_L_prime) {
  std::vector<int> out;
  out.reserve(source_layers_1idx.size());
  for (int lk : source_layers_1idx) {
    const double scaled =
        static_cast<double>(lk) * static_cast<double>(target_depth_L_prime) /
        static_cast<double>(source_depth_L);
    const int mapped = std::clamp(static_cast<int>(std::llround(scaled)), 1, target_depth_L_prime);
    out.push_back(mapped);
  }
  return out;
}

enum class ProcrustesScaleMode {
  FrobeniusNormMatch,  // Default (Frobenius norm match): s = ||Z_c||_F / ||R X_c||_F (exact variance preservation)
  LeastSquaresTrace    // Exact rectangular LS minimizer: s = sum(sigma_i) / ||R X_c||_F^2
};

struct DraftPortAffineMapper {
  Matrix W;                  // [d_out x d_in]
  std::vector<double> b;     // [d_out]
  std::vector<double> rms_gamma; // Optional RMSNorm weight for Eq. (8)
  double selected_lambda = 0.0;
  double train_rel_frob_error = 0.0;
  double val_rel_frob_error = 0.0;
  double procrustes_scale = 1.0;       // Applied Procrustes scale (s_frob by default)
  double procrustes_scale_frob = 1.0;  // Exact Frobenius norm-matching scale ||Z_c||_F / ||R X_c||_F
  double procrustes_scale_ls = 1.0;    // Exact rectangular LS scale sum(sigma_i) / ||R X_c||_F^2
  bool is_procrustes = false;

  // Eq. (8): c'_t = RMSNorm(W x_t + b)
  std::vector<double> project_raw(const std::vector<double>& x) const {
    if (x.size() != W.cols) throw std::invalid_argument("DraftPort project_raw input dim mismatch");
    std::vector<double> y(W.rows, 0.0);
    for (size_t r = 0; r < W.rows; ++r) {
      y[r] = vec_dot(W.data.data() + r * W.cols, x.data(), W.cols) + b[r];
    }
    return y;
  }

  std::vector<double> project_context_feature(const std::vector<double>& x, double eps = 1e-6) const {
    return rms_norm(project_raw(x), rms_gamma, eps);
  }

  // Computes relative Frobenius error ||W X + b 1^T - Z||_F / ||Z||_F
  // X is [d_in x M], Z is [d_out x M]
  double relative_error(const Matrix& X, const Matrix& Z) const {
    const size_t M = X.cols;
    double err_sq = 0.0, ref_sq = 0.0;
    for (size_t c = 0; c < M; ++c) {
      for (size_t r = 0; r < W.rows; ++r) {
        double pred = b[r];
        for (size_t k = 0; k < W.cols; ++k) pred += W(r, k) * X(k, c);
        const double diff = pred - Z(r, c);
        err_sq += diff * diff;
        ref_sq += Z(r, c) * Z(r, c);
      }
    }
    return ref_sq > 1e-30 ? std::sqrt(err_sq / ref_sq) : std::sqrt(err_sq);
  }

  // Exact closed-form ridge regression (DraftPort Eq. 6-7) via Cholesky factorization
  // X: [d_in x M], Z: [d_out x M] (where Z = W_c * Y)
  static DraftPortAffineMapper fit_ridge_fixed(const Matrix& X, const Matrix& Z, double lambda) {
    if (X.cols != Z.cols || X.cols == 0) {
      throw std::invalid_argument("DraftPort fit_ridge_fixed: sample count mismatch");
    }
    if (!std::isfinite(lambda) || lambda < 0.0) {
      throw std::invalid_argument("DraftPort fit_ridge_fixed: lambda must be finite and >= 0");
    }
    for (double v : X.data) {
      if (!std::isfinite(v)) throw std::runtime_error("DraftPort fit_ridge_fixed: non-finite entry in X");
    }
    for (double v : Z.data) {
      if (!std::isfinite(v)) throw std::runtime_error("DraftPort fit_ridge_fixed: non-finite entry in Z");
    }
    const size_t din = X.rows;
    const size_t dout = Z.rows;
    const size_t M = X.cols;

    std::vector<double> mu_x(din, 0.0), mu_z(dout, 0.0);
    for (size_t c = 0; c < M; ++c) {
      for (size_t r = 0; r < din; ++r) mu_x[r] += X(r, c);
      for (size_t r = 0; r < dout; ++r) mu_z[r] += Z(r, c);
    }
    const double inv_M = 1.0 / static_cast<double>(M);
    for (double& v : mu_x) v *= inv_M;
    for (double& v : mu_z) v *= inv_M;

    Matrix Xc(din, M, 0.0), Zc(dout, M, 0.0);
    for (size_t c = 0; c < M; ++c) {
      for (size_t r = 0; r < din; ++r) Xc(r, c) = X(r, c) - mu_x[r];
      for (size_t r = 0; r < dout; ++r) Zc(r, c) = Z(r, c) - mu_z[r];
    }

    // G = Xc * Xc^T + eff_lambda * I (din x din, SPD for eff_lambda > 0)
    // Rebuild G from G_base on each bounded retry so selected_lambda matches the exact ridge added.
    Matrix G_base = matmul(Xc, Xc.transpose());
    for (double v : G_base.data) {
      if (!std::isfinite(v)) throw std::runtime_error("DraftPort fit_ridge_fixed: Gram matrix overflow/non-finite");
    }
    Matrix RHS = matmul(Xc, Zc.transpose());
    double eff_lambda = std::max(lambda, 1e-12);
    Matrix L;
    constexpr int kMaxCholeskyRetries = 32;
    bool cholesky_ok = false;
    for (int retry = 0; retry < kMaxCholeskyRetries; ++retry) {
      if (!std::isfinite(eff_lambda)) break;
      Matrix G = G_base;
      for (size_t i = 0; i < din; ++i) G(i, i) += eff_lambda;
      if (cholesky_decompose(G, L)) {
        cholesky_ok = true;
        break;
      }
      eff_lambda *= 10.0;
    }
    if (!cholesky_ok) {
      throw std::runtime_error("DraftPort fit_ridge_fixed: Cholesky failed after max ridge retries");
    }
    Matrix Wt = cholesky_solve(L, RHS);

    DraftPortAffineMapper mapper;
    mapper.W = Wt.transpose();  // [dout x din]
    mapper.b.assign(dout, 0.0);
    for (size_t r = 0; r < dout; ++r) {
      mapper.b[r] = mu_z[r] - vec_dot(mapper.W.data.data() + r * din, mu_x.data(), din);
    }
    mapper.selected_lambda = eff_lambda;
    mapper.train_rel_frob_error = mapper.relative_error(X, Z);
    mapper.val_rel_frob_error = mapper.train_rel_frob_error;
    mapper.is_procrustes = false;
    return mapper;
  }

  // Exact DraftPort Sec. 3.2 & App. C.3: selects lambda from {1e-6 .. 1e0} on held-out 20% split
  static DraftPortAffineMapper fit_ridge_cv(
      const Matrix& X,
      const Matrix& Z,
      const std::vector<double>& lambda_grid = {1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0},
      double val_fraction = 0.2) {
    if (lambda_grid.empty()) {
      return fit_ridge_fixed(X, Z, 1e-4);
    }
    const size_t M = X.cols;
    const size_t n_val = std::max<size_t>(1, static_cast<size_t>(std::llround(M * val_fraction)));
    if (M <= n_val + 1) return fit_ridge_fixed(X, Z, lambda_grid.front());
    const size_t n_tr = M - n_val;

    Matrix X_tr(X.rows, n_tr, 0.0), Z_tr(Z.rows, n_tr, 0.0);
    Matrix X_va(X.rows, n_val, 0.0), Z_va(Z.rows, n_val, 0.0);
    for (size_t c = 0; c < n_tr; ++c) {
      for (size_t r = 0; r < X.rows; ++r) X_tr(r, c) = X(r, c);
      for (size_t r = 0; r < Z.rows; ++r) Z_tr(r, c) = Z(r, c);
    }
    for (size_t c = 0; c < n_val; ++c) {
      for (size_t r = 0; r < X.rows; ++r) X_va(r, c) = X(r, n_tr + c);
      for (size_t r = 0; r < Z.rows; ++r) Z_va(r, c) = Z(r, n_tr + c);
    }

    double best_lam = lambda_grid.front();
    double best_val_err = std::numeric_limits<double>::infinity();
    for (double lam : lambda_grid) {
      auto m = fit_ridge_fixed(X_tr, Z_tr, lam);
      const double ve = m.relative_error(X_va, Z_va);
      if (ve < best_val_err) {
        best_val_err = ve;
        best_lam = lam;
      }
    }
    auto final_m = fit_ridge_fixed(X, Z, best_lam);
    final_m.val_rel_frob_error = best_val_err;
    return final_m;
  }

  // Exact Frobenius-scaled Orthogonal Procrustes ( valid for BOTH d_in <= d_out
  // AND rectangular d_in > d_out where R = U V^T projects X_c onto a d_out-dimensional subspace):
  //   C = Z_c * X_c^T = U Sigma V^T,   R = U V^T,
  //   s_frob = ||Z_c||_F / ||R X_c||_F   (preserves ||s R X_c||_F == ||Z_c||_F identically!),
  //   s_ls   = sum(sigma_i) / ||R X_c||_F^2   (exact LS minimizer for fixed R),
  //   W = s R,   b = mu_z - W mu_x.
  static DraftPortAffineMapper fit_procrustes(
      const Matrix& X,
      const Matrix& Z,
      ProcrustesScaleMode scale_mode = ProcrustesScaleMode::FrobeniusNormMatch) {
    if (X.cols != Z.cols || X.cols == 0) {
      throw std::invalid_argument("DraftPort fit_procrustes: sample count mismatch");
    }
    const size_t din = X.rows;
    const size_t dout = Z.rows;
    const size_t M = X.cols;

    std::vector<double> mu_x(din, 0.0), mu_z(dout, 0.0);
    for (size_t c = 0; c < M; ++c) {
      for (size_t r = 0; r < din; ++r) mu_x[r] += X(r, c);
      for (size_t r = 0; r < dout; ++r) mu_z[r] += Z(r, c);
    }
    const double inv_M = 1.0 / static_cast<double>(M);
    for (double& v : mu_x) v *= inv_M;
    for (double& v : mu_z) v *= inv_M;

    Matrix Xc(din, M, 0.0), Zc(dout, M, 0.0);
    for (size_t c = 0; c < M; ++c) {
      for (size_t r = 0; r < din; ++r) Xc(r, c) = X(r, c) - mu_x[r];
      for (size_t r = 0; r < dout; ++r) Zc(r, c) = Z(r, c) - mu_z[r];
    }

    Matrix C = matmul(Zc, Xc.transpose());  // [dout x din]
    Matrix U, V;
    std::vector<double> S;
    thin_svd(C, U, S, V);

    Matrix R = matmul(U, V.transpose());  // [dout x din], semi-orthogonal / orthogonal
    Matrix RXc = matmul(R, Xc);           // [dout x M]
    const double rx_frob = RXc.frobenius_norm();
    const double rx_frob2 = RXc.frobenius_norm_sq();
    const double z_frob = Zc.frobenius_norm();
    const double trace_sig = std::accumulate(S.begin(), S.end(), 0.0);

    const double s_frob = (rx_frob > 1e-15) ? (z_frob / rx_frob) : 1.0;
    const double s_ls = (rx_frob2 > 1e-30) ? (trace_sig / rx_frob2) : 1.0;
    const double scale =
        (scale_mode == ProcrustesScaleMode::FrobeniusNormMatch) ? s_frob : s_ls;

    DraftPortAffineMapper mapper;
    mapper.W = R;
    for (double& v : mapper.W.data) v *= scale;
    mapper.b.assign(dout, 0.0);
    for (size_t r = 0; r < dout; ++r) {
      mapper.b[r] = mu_z[r] - vec_dot(mapper.W.data.data() + r * din, mu_x.data(), din);
    }
    mapper.procrustes_scale = scale;
    mapper.procrustes_scale_frob = s_frob;
    mapper.procrustes_scale_ls = s_ls;
    mapper.is_procrustes = true;
    mapper.train_rel_frob_error = mapper.relative_error(X, Z);
    mapper.val_rel_frob_error = mapper.train_rel_frob_error;
    return mapper;
  }
};

// Exact UTF-8 codepoint counter (validates continuation bytes 0x80..0xBF; falls back to +1 on invalid bytes)
inline size_t utf8_codepoint_length(std::string_view s) {
  size_t count = 0;
  size_t i = 0;
  const size_t n = s.size();
  while (i < n) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) {
      i += 1;
    } else if ((c & 0xE0) == 0xC0 && i + 1 < n &&
               (static_cast<unsigned char>(s[i + 1]) & 0xC0) == 0x80) {
      i += 2;
    } else if ((c & 0xF0) == 0xE0 && i + 2 < n &&
               (static_cast<unsigned char>(s[i + 1]) & 0xC0) == 0x80 &&
               (static_cast<unsigned char>(s[i + 2]) & 0xC0) == 0x80) {
      i += 3;
    } else if ((c & 0xF8) == 0xF0 && i + 3 < n &&
               (static_cast<unsigned char>(s[i + 1]) & 0xC0) == 0x80 &&
               (static_cast<unsigned char>(s[i + 2]) & 0xC0) == 0x80 &&
               (static_cast<unsigned char>(s[i + 3]) & 0xC0) == 0x80) {
      i += 4;
    } else {
      i += 1;
    }
    ++count;
  }
  return count;
}

// Single-pass UTF-8 byte-to-codepoint boundary table over a full reconstructed document string.
// Continuation bytes (0x80..0xBF) inside valid multi-byte codepoints (or stray continuation bytes)
// have is_char_boundary[b] == false so mid-codepoint BPE splits never desync or falsely pair!
inline void build_utf8_boundary_table(std::string_view full,
                                      std::vector<size_t>& byte_to_char,
                                      std::vector<bool>& is_char_boundary) {
  const size_t n = full.size();
  byte_to_char.assign(n + 1, 0);
  is_char_boundary.assign(n + 1, false);
  size_t i = 0;
  size_t ch = 0;
  while (i < n) {
    const unsigned char c = static_cast<unsigned char>(full[i]);
    is_char_boundary[i] = ((c & 0xC0) != 0x80);
    byte_to_char[i] = ch;
    size_t step = 1;
    if (c < 0x80) {
      step = 1;
    } else if ((c & 0xE0) == 0xC0 && i + 1 < n &&
               (static_cast<unsigned char>(full[i + 1]) & 0xC0) == 0x80) {
      step = 2;
    } else if ((c & 0xF0) == 0xE0 && i + 2 < n &&
               (static_cast<unsigned char>(full[i + 1]) & 0xC0) == 0x80 &&
               (static_cast<unsigned char>(full[i + 2]) & 0xC0) == 0x80) {
      step = 3;
    } else if ((c & 0xF8) == 0xF0 && i + 3 < n &&
               (static_cast<unsigned char>(full[i + 1]) & 0xC0) == 0x80 &&
               (static_cast<unsigned char>(full[i + 2]) & 0xC0) == 0x80 &&
               (static_cast<unsigned char>(full[i + 3]) & 0xC0) == 0x80) {
      step = 4;
    } else {
      step = 1;
    }
    for (size_t k = 1; k < step; ++k) {
      is_char_boundary[i + k] = false;
      byte_to_char[i + k] = ch;
    }
    i += step;
    ++ch;
  }
  byte_to_char[n] = ch;
  is_char_boundary[n] = true;
}

struct TokenBoundarySpan {
  int token_id = 0;
  std::string text;
  size_t start_byte = 0;
  size_t end_byte = 0;
  size_t start_char = 0;
  size_t end_char = 0;
};

struct EndBoundaryPair {
  size_t src_pos = 0;
  size_t tgt_pos = 0;
  size_t end_char = 0;
  size_t end_byte = 0;
  bool exact_span_match = false;
  bool is_template_anchor = false;
};

struct CrossTokenizerAlignment {
  std::vector<TokenBoundarySpan> src_spans;
  std::vector<TokenBoundarySpan> tgt_spans;
  std::vector<EndBoundaryPair> pairs;
  std::vector<size_t> unpaired_src;
  std::vector<size_t> unpaired_tgt;
  std::string reconstructed_src_text;
  std::string reconstructed_tgt_text;
  bool exact_text_match = false;
  double src_pairing_rate = 0.0;
  double exact_span_rate = 0.0;
};

// Exact Character / Byte End-Boundary Token Pairing (DraftPort Sec. 3.3, Fig. 1)
// Reconstructs both full document strings first, fails closed if they differ, builds a single
// UTF-8 byte-to-codepoint boundary table over the document, and pairs tokens strictly at matching
// byte offsets that land on valid UTF-8 codepoint boundaries (never mid-codepoint!).
inline CrossTokenizerAlignment align_tokens_by_end_boundary(
    const std::vector<std::pair<int, std::string>>& src_tokens,
    const std::vector<std::pair<int, std::string>>& tgt_tokens) {
  CrossTokenizerAlignment out;

  for (const auto& [id, txt] : src_tokens) {
    (void)id;
    out.reconstructed_src_text += txt;
  }
  for (const auto& [id, txt] : tgt_tokens) {
    (void)id;
    out.reconstructed_tgt_text += txt;
  }

  std::vector<size_t> src_b2c, tgt_b2c;
  std::vector<bool> src_is_bnd, tgt_is_bnd;
  build_utf8_boundary_table(out.reconstructed_src_text, src_b2c, src_is_bnd);
  build_utf8_boundary_table(out.reconstructed_tgt_text, tgt_b2c, tgt_is_bnd);

  auto populate_spans = [](const std::vector<std::pair<int, std::string>>& toks,
                           const std::vector<size_t>& b2c,
                           std::vector<TokenBoundarySpan>& spans) {
    size_t b = 0;
    spans.reserve(toks.size());
    for (const auto& [id, txt] : toks) {
      const size_t nb = txt.size();
      const size_t eb = b + nb;
      spans.push_back(TokenBoundarySpan{id, txt, b, eb, b2c[b], b2c[eb]});
      b = eb;
    }
  };
  populate_spans(src_tokens, src_b2c, out.src_spans);
  populate_spans(tgt_tokens, tgt_b2c, out.tgt_spans);

  out.exact_text_match = (out.reconstructed_src_text == out.reconstructed_tgt_text);
  if (!out.exact_text_match) {
    // Fail-closed: never produce corrupted cross-tokenizer training pairs across different texts.
    out.unpaired_src.resize(out.src_spans.size());
    std::iota(out.unpaired_src.begin(), out.unpaired_src.end(), 0);
    out.unpaired_tgt.resize(out.tgt_spans.size());
    std::iota(out.unpaired_tgt.begin(), out.unpaired_tgt.end(), 0);
    return out;
  }

  // On identical documents, src_b2c == tgt_b2c and src_is_bnd == tgt_is_bnd.
  // Index only target token endpoints that land on a valid UTF-8 codepoint boundary.
  std::unordered_map<size_t, size_t> tgt_end_to_pos;
  tgt_end_to_pos.reserve(out.tgt_spans.size() * 2 + 1);
  for (size_t j = 0; j < out.tgt_spans.size(); ++j) {
    const auto& tsp = out.tgt_spans[j];
    if (tsp.end_byte > tsp.start_byte && tgt_is_bnd[tsp.end_byte]) {
      tgt_end_to_pos[tsp.end_byte] = j;
    }
  }

  std::vector<bool> tgt_matched(out.tgt_spans.size(), false);
  size_t exact_span_cnt = 0;
  for (size_t i = 0; i < out.src_spans.size(); ++i) {
    const auto& sp = out.src_spans[i];
    if (sp.end_byte > sp.start_byte && src_is_bnd[sp.end_byte]) {
      auto it = tgt_end_to_pos.find(sp.end_byte);
      if (it != tgt_end_to_pos.end()) {
        const size_t j = it->second;
        const bool exact_span = (out.tgt_spans[j].start_byte == sp.start_byte);
        if (exact_span) ++exact_span_cnt;
        out.pairs.push_back(EndBoundaryPair{i, j, sp.end_char, sp.end_byte, exact_span, false});
        tgt_matched[j] = true;
        continue;
      }
    }
    out.unpaired_src.push_back(i);
  }
  for (size_t j = 0; j < out.tgt_spans.size(); ++j) {
    if (!tgt_matched[j]) out.unpaired_tgt.push_back(j);
  }
  if (!out.src_spans.empty()) {
    out.src_pairing_rate = static_cast<double>(out.pairs.size()) / static_cast<double>(out.src_spans.size());
    out.exact_span_rate = static_cast<double>(exact_span_cnt) / static_cast<double>(out.src_spans.size());
  }
  return out;
}

// Section-aware Chat-Template + Message Token Alignment (DraftPort App. A, Fig. 5)
struct ChatSectionTokens {
  bool is_template = false;
  std::vector<std::pair<int, std::string>> src_tokens;
  std::vector<std::pair<int, std::string>> tgt_tokens;
};

inline std::vector<EndBoundaryPair> align_chat_sections(const std::vector<ChatSectionTokens>& sections) {
  std::vector<EndBoundaryPair> all_pairs;
  size_t src_off = 0, tgt_off = 0;
  for (const auto& sec : sections) {
    if (sec.is_template) {
      // App. A: pair ONLY the last token of corresponding template sections
      if (!sec.src_tokens.empty() && !sec.tgt_tokens.empty()) {
        all_pairs.push_back(EndBoundaryPair{
            src_off + sec.src_tokens.size() - 1,
            tgt_off + sec.tgt_tokens.size() - 1,
            0, 0, false, true});
      }
    } else {
      auto al = align_tokens_by_end_boundary(sec.src_tokens, sec.tgt_tokens);
      for (auto p : al.pairs) {
        p.src_pos += src_off;
        p.tgt_pos += tgt_off;
        all_pairs.push_back(p);
      }
    }
    src_off += sec.src_tokens.size();
    tgt_off += sec.tgt_tokens.size();
  }
  return all_pairs;
}

// Deterministic Longest-Match Vocabulary Tokenizer + Cross-Tokenizer Probability Projection
class SimpleVocabTokenizer {
 public:
  std::vector<std::string> id_to_piece;
  std::unordered_map<std::string, int> piece_to_id;
  size_t max_piece_len = 0;

  SimpleVocabTokenizer() = default;
  explicit SimpleVocabTokenizer(std::vector<std::string> vocab) : id_to_piece(std::move(vocab)) {
    for (size_t i = 0; i < id_to_piece.size(); ++i) {
      piece_to_id[id_to_piece[i]] = static_cast<int>(i);
      max_piece_len = std::max(max_piece_len, id_to_piece[i].size());
    }
  }

  // Ensures byte-fallback completeness (every single byte 0..255 is representable if desired)
  std::vector<std::pair<int, std::string>> encode(std::string_view text) const {
    std::vector<std::pair<int, std::string>> out;
    size_t pos = 0;
    const size_t n = text.size();
    while (pos < n) {
      const size_t try_max = std::min(max_piece_len, n - pos);
      bool matched = false;
      for (size_t len = try_max; len >= 1; --len) {
        std::string sub(text.substr(pos, len));
        auto it = piece_to_id.find(sub);
        if (it != piece_to_id.end()) {
          out.push_back({it->second, std::move(sub)});
          pos += len;
          matched = true;
          break;
        }
      }
      if (!matched) {
        throw std::runtime_error("SimpleVocabTokenizer: unencodable byte at offset " + std::to_string(pos));
      }
    }
    return out;
  }

  std::string decode(const std::vector<int>& ids) const {
    std::string out;
    for (int id : ids) out += id_to_piece.at(static_cast<size_t>(id));
    return out;
  }
};

// Static Vocabulary Alignment Table: maps each source vocab token to its target-vocab re-tokenization
// sequence + exact first-token / boundary-weighted probability mass projection matrix.
struct CrossVocabProjectionTable {
  size_t src_vocab_size = 0;
  size_t tgt_vocab_size = 0;
  // For each source token s: exact target token IDs encoding piece(s)
  std::vector<std::vector<int>> src_to_tgt_seq;
  // For each source token s: exact match in target vocab (-1 if split across multiple target tokens)
  std::vector<int> exact_src_to_tgt;

  static CrossVocabProjectionTable build(const SimpleVocabTokenizer& src_tok,
                                         const SimpleVocabTokenizer& tgt_tok) {
    CrossVocabProjectionTable tbl;
    tbl.src_vocab_size = src_tok.id_to_piece.size();
    tbl.tgt_vocab_size = tgt_tok.id_to_piece.size();
    tbl.src_to_tgt_seq.resize(tbl.src_vocab_size);
    tbl.exact_src_to_tgt.assign(tbl.src_vocab_size, -1);

    for (size_t s = 0; s < tbl.src_vocab_size; ++s) {
      const auto& piece = src_tok.id_to_piece[s];
      auto it = tgt_tok.piece_to_id.find(piece);
      if (it != tgt_tok.piece_to_id.end()) {
        tbl.exact_src_to_tgt[s] = it->second;
        tbl.src_to_tgt_seq[s] = {it->second};
      } else if (!piece.empty()) {
        const auto enc = tgt_tok.encode(piece);
        for (const auto& [tid, _] : enc) tbl.src_to_tgt_seq[s].push_back(tid);
      }
    }
    return tbl;
  }

  // Exact simplex-preserving probability mass projection q_src -> q_tgt for the next target token:
  // Every unit of probability mass q_src[s] maps to the leading target token u_0 of re-tokenized
  // piece(s) (exact marginal over next target token induced by piece-level translation!).
  std::vector<double> project_next_token_probs(const std::vector<double>& q_src) const {
    if (q_src.size() != src_vocab_size) {
      throw std::invalid_argument("CrossVocabProjectionTable: q_src size mismatch");
    }
    std::vector<double> q_tgt(tgt_vocab_size, 0.0);
    double assigned = 0.0;
    for (size_t s = 0; s < src_vocab_size; ++s) {
      if (q_src[s] <= 0.0) continue;
      if (!src_to_tgt_seq[s].empty()) {
        const int first_tgt = src_to_tgt_seq[s][0];
        q_tgt[static_cast<size_t>(first_tgt)] += q_src[s];
        assigned += q_src[s];
      }
    }
    if (assigned > 0.0 && std::abs(assigned - 1.0) > 1e-12) {
      const double inv = 1.0 / assigned;
      for (double& p : q_tgt) p *= inv;
    }
    return q_tgt;
  }
};

// Exact Lossless Cross-Tokenizer Greedy Rejection Sampling Step (DraftPort Sec. 3.4, Eq. 1)
// With deterministic greedy drafter -> one-hot q_i(u_i) = 1:
//   - Accept u_i with exact probability p_i(u_i)
//   - On reject, resample bonus token from p_bonus(x) = p_i(x) / (1 - p_i(u_i)) for x != u_i
// Preserves target distribution p_i(x) EXACTLY:
//   P(emit x) = [x == u_i]*p_i(u_i) + (1 - p_i(u_i)) * [x != u_i]*p_i(x)/(1 - p_i(u_i)) = p_i(x).
struct DraftPortRejectionStep {
  int proposed_target_token = 0;
  double accept_prob = 0.0;
  std::vector<double> residual_bonus_dist;
  std::vector<double> exact_marginal_emitted_dist;  // Certificate: must equal p_target identically
};

inline DraftPortRejectionStep draftport_lossless_verify_step(const std::vector<double>& p_target,
                                                             int proposed_u) {
  const size_t V = p_target.size();
  if (proposed_u < 0 || static_cast<size_t>(proposed_u) >= V) {
    throw std::invalid_argument("proposed_u out of target vocab range");
  }
  for (double p : p_target) {
    if (!std::isfinite(p)) throw std::invalid_argument("p_target contains non-finite probability");
  }
  DraftPortRejectionStep step;
  step.proposed_target_token = proposed_u;
  double pu = std::clamp(p_target[static_cast<size_t>(proposed_u)], 0.0, 1.0);
  step.residual_bonus_dist.assign(V, 0.0);
  step.exact_marginal_emitted_dist.assign(V, 0.0);

  double rem = 1.0 - pu;
  if (rem > 1e-15) {
    step.accept_prob = pu;
    for (size_t x = 0; x < V; ++x) {
      if (static_cast<int>(x) != proposed_u) {
        step.residual_bonus_dist[x] = std::max(0.0, p_target[x]) / rem;
      }
    }
    for (size_t x = 0; x < V; ++x) {
      if (static_cast<int>(x) == proposed_u) {
        step.exact_marginal_emitted_dist[x] = pu;
      } else {
        step.exact_marginal_emitted_dist[x] = rem * step.residual_bonus_dist[x];
      }
    }
  } else {
    // Degenerate 0 <= 1 - p_u <= 1e-15: clamp accept_prob = 1.0 so exact_marginal sums to 1.0
    // within <= 1e-15 of p_target, AND populate a normalized fallback distribution in residual_bonus_dist
    // so residual_bonus_dist is always a valid probability distribution summing to 1.0.
    step.accept_prob = 1.0;
    double other_sum = 0.0;
    for (size_t x = 0; x < V; ++x) {
      if (static_cast<int>(x) != proposed_u) other_sum += std::max(0.0, p_target[x]);
    }
    if (other_sum > 0.0) {
      for (size_t x = 0; x < V; ++x) {
        if (static_cast<int>(x) != proposed_u) {
          step.residual_bonus_dist[x] = std::max(0.0, p_target[x]) / other_sum;
        }
      }
    } else if (V > 1) {
      const double unif = 1.0 / static_cast<double>(V - 1);
      for (size_t x = 0; x < V; ++x) {
        if (static_cast<int>(x) != proposed_u) step.residual_bonus_dist[x] = unif;
      }
    } else {
      step.residual_bonus_dist[0] = 1.0;
    }
    step.exact_marginal_emitted_dist[static_cast<size_t>(proposed_u)] = 1.0;
  }
  return step;
}

// ============================================================================
// 6. DSpine2: Dual-Path Memory Compact-WY, Token Spine & SpecDiag
//    (arXiv:2612.42290)
// ============================================================================

// Closed-form Compact-WY Parallel Linear-State Continuation (DSpine2 App. A.1 Eq. 5-6, Prop. A.1)
// For B parallel draft slots (B=7 on Qwen4-35B-A3B, general B >= 1):
//   L_{ij} = beta_i * (k_i^T k_j) * exp(G_i - G_j) * 1[j < i],  G_i = sum_{u=0}^i g_u
//   r_i    = beta_i * (v_i - exp(G_i) * S_{a-1}^T k_i)
//   (I + L)^{-1} = prod_{s=0}^{M-1} (I + (-L)^{2^s})   [for B=7: (I - L)(I + L^2)(I + L^4)]
//   delta  = (I + L)^{-1} r
//   o_i    = d_h^{-1/2} * (exp(G_i) S_{a-1}^T q_i + sum_{j=0}^i exp(G_i - G_j) (k_j^T q_i) delta_j)
inline Matrix dspine2_compact_wy_linear_continuation(const Matrix& S_prev,        // [d_h x d_h]
                                                     const Matrix& Q_norm,        // [B x d_h]
                                                     const Matrix& K_norm,        // [B x d_h]
                                                     const Matrix& V_raw,         // [B x d_h]
                                                     const std::vector<double>& g_log_decay, // [B]
                                                     const std::vector<double>& beta_gate) { // [B]
  const size_t B = Q_norm.rows;
  const size_t dh = Q_norm.cols;
  if (S_prev.rows != dh || S_prev.cols != dh) {
    throw std::invalid_argument("dspine2_compact_wy_linear_continuation: S_prev must be [d_h x d_h]");
  }
  if (K_norm.rows != B || K_norm.cols != dh) {
    throw std::invalid_argument("dspine2_compact_wy_linear_continuation: K_norm shape must match Q_norm [B x d_h]");
  }
  if (V_raw.rows != B || V_raw.cols != dh) {
    throw std::invalid_argument("dspine2_compact_wy_linear_continuation: V_raw shape must match Q_norm [B x d_h]");
  }
  if (g_log_decay.size() != B || beta_gate.size() != B) {
    throw std::invalid_argument("dspine2_compact_wy_linear_continuation: g_log_decay and beta_gate must have length B");
  }
  if (B == 0) return Matrix(0, dh, 0.0);

  std::vector<double> G(B, 0.0);
  double g_acc = 0.0;
  for (size_t i = 0; i < B; ++i) {
    g_acc += g_log_decay[i];
    G[i] = g_acc;
  }

  Matrix L(B, B, 0.0);
  for (size_t i = 0; i < B; ++i) {
    for (size_t j = 0; j < i; ++j) {
      const double kk = vec_dot(K_norm.data.data() + i * dh, K_norm.data.data() + j * dh, dh);
      L(i, j) = beta_gate[i] * kk * std::exp(G[i] - G[j]);
    }
  }

  Matrix r(B, dh, 0.0);
  for (size_t i = 0; i < B; ++i) {
    const double eGi = std::exp(G[i]);
    const double bi = beta_gate[i];
    for (size_t c = 0; c < dh; ++c) {
      double sk = 0.0;
      for (size_t u = 0; u < dh; ++u) sk += S_prev(u, c) * K_norm(i, u);
      r(i, c) = bi * (V_raw(i, c) - eGi * sk);
    }
  }

  // Exact nilpotent binary factorization: M = ceil(log2(B))
  // For B=7: M=3 => (I - L)(I + L^2)(I + L^4) == (I + L)^{-1} since L^7 = L^8 = 0
  size_t M = 0;
  while ((size_t{1} << M) < B) ++M;
  Matrix delta = r;
  Matrix N(B, B, 0.0);
  for (size_t idx = 0; idx < N.data.size(); ++idx) N.data[idx] = -L.data[idx];
  for (size_t s = 0; s < M; ++s) {
    Matrix IN = N;
    for (size_t i = 0; i < B; ++i) IN(i, i) += 1.0;
    delta = matmul(IN, delta);
    if (s + 1 < M) N = matmul(N, N);
  }

  const double inv_sqrt_dh = 1.0 / std::sqrt(static_cast<double>(dh));
  Matrix O(B, dh, 0.0);
  for (size_t i = 0; i < B; ++i) {
    const double eGi = std::exp(G[i]);
    for (size_t c = 0; c < dh; ++c) {
      double sq = 0.0;
      for (size_t u = 0; u < dh; ++u) sq += S_prev(u, c) * Q_norm(i, u);
      double acc = eGi * sq;
      for (size_t j = 0; j <= i; ++j) {
        const double kq = vec_dot(K_norm.data.data() + j * dh, Q_norm.data.data() + i * dh, dh);
        acc += std::exp(G[i] - G[j]) * kq * delta(j, c);
      }
      O(i, c) = inv_sqrt_dh * acc;
    }
  }
  return O;
}

// Sparse Token Spine Native-Embedding Expectation Combiner (DSpine2 Sec. 2.3, Eq. 2)
struct TokenSpineOutput {
  Matrix shifted_soft_embeddings;                 // [B x d]: e_hat_0 = e(x_a), e_hat_{s+1} = sum_{TopK} p_tilde * e(v)
  Matrix pre_ffn_hidden;                          // [B x d]: Eq. (2) residual injection before SwiGLU FFN
  std::vector<std::vector<int>> topk_indices;     // [B-1][k] selected shortlist indices
  std::vector<std::vector<double>> topk_probs;    // [B-1][k] renormalized probabilities over top-k
};

// Implements exact DSpine2 Eq. (2):
//   e_hat_{s+1} = sum_{v in TopK_s} p_tilde_s(v) * E[v],  e_hat_0 = anchor_embedding
//   h_pre_ffn_i = h_i + alpha_hop * RMS(h_i) * W_sp * CausalALiBiAttn_{BxB}(RMSNorm(h_i), RMSNorm(e_hat_{0:i}))
inline TokenSpineOutput compute_dspine2_token_spine(
    const Matrix& H_post_attn,               // [B x d]
    const std::vector<double>& anchor_emb,   // [d]
    const Matrix& shortlist_logits,          // [(B-1) x |C_core|]
    const Matrix& E_shortlist,               // [|C_core| x d] frozen target embeddings
    const Matrix& W_sp,                      // [d x d] output projection (pass identity if omitted)
    double alpha_hop = 0.25,
    size_t top_k = 16,
    int num_heads = 8) {
  const size_t B = H_post_attn.rows;
  const size_t d = H_post_attn.cols;
  if (B == 0 || d == 0) return TokenSpineOutput{};
  if (num_heads <= 0 || d % static_cast<size_t>(num_heads) != 0) {
    throw std::invalid_argument("Token Spine: d must be divisible by positive num_heads");
  }
  if (anchor_emb.size() != d) {
    throw std::invalid_argument("Token Spine: anchor_emb length must equal d");
  }
  if (shortlist_logits.rows + 1 != B) {
    throw std::invalid_argument("Token Spine: shortlist_logits.rows must equal B - 1");
  }
  if (shortlist_logits.cols != E_shortlist.rows || E_shortlist.cols != d) {
    throw std::invalid_argument("Token Spine: shortlist_logits/E_shortlist dimension mismatch");
  }
  if (B > 1 && E_shortlist.rows == 0) {
    throw std::invalid_argument("Token Spine: E_shortlist must be non-empty when B > 1");
  }
  if (!(W_sp.rows == 0 && W_sp.cols == 0) && (W_sp.rows != d || W_sp.cols != d)) {
    throw std::invalid_argument("Token Spine: W_sp must be empty or [d x d]");
  }
  const size_t head_dim = d / static_cast<size_t>(num_heads);
  const size_t C_sz = E_shortlist.rows;
  const size_t k_eff = std::min(top_k, C_sz);

  TokenSpineOutput out;
  out.shifted_soft_embeddings = Matrix(B, d, 0.0);
  for (size_t c = 0; c < d; ++c) out.shifted_soft_embeddings(0, c) = anchor_emb[c];

  out.topk_indices.resize(B > 0 ? B - 1 : 0);
  out.topk_probs.resize(B > 0 ? B - 1 : 0);

  // Sparse Top-k gather & renormalization for sender rows s = 0 .. B-2 -> shifted slot s+1
  for (size_t s = 0; s + 1 < B; ++s) {
    std::vector<std::pair<double, int>> scored;
    scored.reserve(C_sz);
    for (size_t v = 0; v < C_sz; ++v) scored.push_back({shortlist_logits(s, v), static_cast<int>(v)});
    std::partial_sort(scored.begin(), scored.begin() + static_cast<std::ptrdiff_t>(k_eff),
                      scored.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<double> top_logits(k_eff, 0.0);
    out.topk_indices[s].resize(k_eff);
    for (size_t r = 0; r < k_eff; ++r) {
      top_logits[r] = scored[r].first;
      out.topk_indices[s][r] = scored[r].second;
    }
    const auto p_tilde = softmax(top_logits, 1.0);
    out.topk_probs[s] = p_tilde;

    for (size_t r = 0; r < k_eff; ++r) {
      const size_t vid = static_cast<size_t>(out.topk_indices[s][r]);
      const double pr = p_tilde[r];
      for (size_t c = 0; c < d; ++c) {
        out.shifted_soft_embeddings(s + 1, c) += pr * E_shortlist(vid, c);
      }
    }
  }

  // Normalized query h_bar and key/value e_bar
  std::vector<std::vector<double>> h_bar(B), e_bar(B);
  std::vector<double> h_rms(B, 0.0);
  for (size_t i = 0; i < B; ++i) {
    std::vector<double> hi(d), ei(d);
    for (size_t c = 0; c < d; ++c) {
      hi[c] = H_post_attn(i, c);
      ei[c] = out.shifted_soft_embeddings(i, c);
    }
    h_rms[i] = vec_rms(hi);
    h_bar[i] = rms_norm(hi);
    e_bar[i] = rms_norm(ei);
  }

  // Multi-head causal ALiBi cross-attention (B x B)
  Matrix attn_out(B, d, 0.0);
  const double inv_sqrt_hd = 1.0 / std::sqrt(static_cast<double>(head_dim));
  for (int h = 0; h < num_heads; ++h) {
    const double alibi_slope = std::pow(2.0, -8.0 * static_cast<double>(h + 1) / static_cast<double>(num_heads));
    const size_t c0 = static_cast<size_t>(h) * head_dim;
    for (size_t i = 0; i < B; ++i) {
      std::vector<double> logits(i + 1, 0.0);
      for (size_t j = 0; j <= i; ++j) {
        const double dot = vec_dot(h_bar[i].data() + c0, e_bar[j].data() + c0, head_dim);
        logits[j] = dot * inv_sqrt_hd - alibi_slope * static_cast<double>(i - j);
      }
      const auto w = softmax(logits, 1.0);
      for (size_t j = 0; j <= i; ++j) {
        for (size_t u = 0; u < head_dim; ++u) {
          attn_out(i, c0 + u) += w[j] * e_bar[j][c0 + u];
        }
      }
    }
  }

  // Residual injection: h_pre_ffn_i = h_i + alpha_hop * RMS(h_i) * (W_sp * attn_out_i)
  out.pre_ffn_hidden = H_post_attn;
  const bool has_wsp = (W_sp.rows == d && W_sp.cols == d);
  for (size_t i = 0; i < B; ++i) {
    const double scale = alpha_hop * h_rms[i];
    for (size_t r = 0; r < d; ++r) {
      double proj = 0.0;
      if (has_wsp) {
        proj = vec_dot(W_sp.data.data() + r * d, attn_out.data.data() + i * d, d);
      } else {
        proj = attn_out(i, r);
      }
      out.pre_ffn_hidden(i, r) += scale * proj;
    }
  }
  return out;
}

// Fused Readout One-Hop Local SwiGLU Refinement (DSpine2 Sec. 2.4, Eq. 3):
//   x_cat = [RMSNorm(h_raw_i); RMSNorm(e(y_i))]
//   h_tilde = h_raw_i + W_down ( SiLU(W_gate x_cat) (*) (W_up x_cat) )
//   logits_shortlist[c] = W_lm[shortlist[c]] . h_tilde
inline std::pair<std::vector<double>, std::vector<double>> dspine2_fused_readout_step(
    const std::vector<double>& h_raw_i,      // [d]
    const std::vector<double>& prev_tok_emb, // [d] frozen e(y_i)
    const Matrix& W_gate,                    // [d_ff x 2d]
    const Matrix& W_up,                      // [d_ff x 2d]
    const Matrix& W_down,                    // [d x d_ff]
    const Matrix& W_lm_shortlist) {          // [K_shortlist x d]
  const size_t d = h_raw_i.size();
  const size_t d_ff = W_gate.rows;
  if (prev_tok_emb.size() != d ||
      W_gate.cols != 2 * d ||
      W_up.rows != d_ff || W_up.cols != 2 * d ||
      W_down.rows != d || W_down.cols != d_ff ||
      W_lm_shortlist.cols != d) {
    throw std::invalid_argument("dspine2_fused_readout_step: shape mismatch");
  }
  auto h_norm = rms_norm(h_raw_i);
  auto e_norm = rms_norm(prev_tok_emb);
  std::vector<double> x_cat(2 * d, 0.0);
  for (size_t i = 0; i < d; ++i) {
    x_cat[i] = h_norm[i];
    x_cat[d + i] = e_norm[i];
  }
  std::vector<double> mid(d_ff, 0.0);
  for (size_t r = 0; r < d_ff; ++r) {
    const double g = vec_dot(W_gate.data.data() + r * (2 * d), x_cat.data(), 2 * d);
    const double u = vec_dot(W_up.data.data() + r * (2 * d), x_cat.data(), 2 * d);
    mid[r] = silu(g) * u;
  }
  std::vector<double> h_tilde = h_raw_i;
  for (size_t r = 0; r < d; ++r) {
    h_tilde[r] += vec_dot(W_down.data.data() + r * d_ff, mid.data(), d_ff);
  }
  std::vector<double> shortlist_logits(W_lm_shortlist.rows, 0.0);
  for (size_t c = 0; c < W_lm_shortlist.rows; ++c) {
    shortlist_logits[c] = vec_dot(W_lm_shortlist.data.data() + c * d, h_tilde.data(), d);
  }
  return {std::move(h_tilde), std::move(shortlist_logits)};
}

// SpecDiag Token-Level Diagnostic Framework (DSpine2 Sec. 4.3, App. B Table 9, Eq. 4)

enum class PrefixDistanceBand {
  Novel,
  D_Le_128,
  D_129_2K,
  D_2K_8K,
  D_8K_32K,
  D_32K_128K
};

inline std::string to_string(PrefixDistanceBand b) {
  switch (b) {
    case PrefixDistanceBand::Novel: return "novel";
    case PrefixDistanceBand::D_Le_128: return "d<=128";
    case PrefixDistanceBand::D_129_2K: return "129-2K";
    case PrefixDistanceBand::D_2K_8K: return "2K-8K";
    case PrefixDistanceBand::D_8K_32K: return "8K-32K";
    case PrefixDistanceBand::D_32K_128K: return "32K-128K";
  }
  return "unknown";
}

// Exact 7-rule priority-ordered L3 diagnostic table (DSpine2 Table 9)
enum class SpecDiagL3Category {
  HighEntropy,         // Priority 1: H_tgt >= 1.20 nats
  InWindowRetrieval,   // Priority 2: prefix match d <= W_swa (2048), H_tgt < 1.20
  Beyond2KRetrieval,   // Priority 3: prefix match d > W_swa (2048), H_tgt < 1.20
  ProtocolOrPath,      // Priority 4: protocol control or path-reference syntax token
  Slot0Easy,           // Priority 5: novel at j=0, H_tgt < 0.35
  Slot0MidEntropy,     // Priority 6: novel at j=0, 0.35 <= H_tgt < 1.20
  HorizonDrift         // Priority 7: remaining multi-slot rejection at j >= 1
};

inline std::string to_string(SpecDiagL3Category c) {
  switch (c) {
    case SpecDiagL3Category::HighEntropy: return "high_entropy";
    case SpecDiagL3Category::InWindowRetrieval: return "in_window_retrieval";
    case SpecDiagL3Category::Beyond2KRetrieval: return "beyond_2k_retrieval";
    case SpecDiagL3Category::ProtocolOrPath: return "protocol_or_path";
    case SpecDiagL3Category::Slot0Easy: return "slot0_easy";
    case SpecDiagL3Category::Slot0MidEntropy: return "slot0_mid_entropy";
    case SpecDiagL3Category::HorizonDrift: return "horizon_drift";
  }
  return "unknown";
}

// Hybrid GDN+SWA 4-class rejection root cause for hybrid decode telemetry
enum class SpecDiagRejectionCause {
  SWA_distant_prefix_miss,
  GDN_linear_state_miss,
  local_entropy_branch,
  calibration_drift
};

inline std::string to_string(SpecDiagRejectionCause c) {
  switch (c) {
    case SpecDiagRejectionCause::SWA_distant_prefix_miss: return "SWA_distant_prefix_miss";
    case SpecDiagRejectionCause::GDN_linear_state_miss: return "GDN_linear_state_miss";
    case SpecDiagRejectionCause::local_entropy_branch: return "local_entropy_branch";
    case SpecDiagRejectionCause::calibration_drift: return "calibration_drift";
  }
  return "unknown";
}

// Exact L3 prefix retrieval distance finder (DSpine2 App. B):
// Locates the MOST RECENT causal 4-token (falling back to 3-token) prefix match in `history`
// whose continuation token equals `target_token`. Returns distance d >= 1, or -1 if Novel.
inline int64_t find_prefix_retrieval_distance(const std::vector<int>& history, int target_token) {
  const size_t n = history.size();
  for (size_t ngram : {size_t{4}, size_t{3}}) {
    if (n <= ngram) continue;
    // Match the trailing `ngram` tokens history[n-ngram .. n-1] at earlier position pos
    // where continuation history[pos + ngram] == target_token
    for (size_t pos = n - ngram; pos-- > 0;) {
      if (pos + ngram >= n) continue;
      if (history[pos + ngram] != target_token) continue;
      bool eq = true;
      for (size_t k = 0; k < ngram; ++k) {
        if (history[pos + k] != history[n - ngram + k]) {
          eq = false;
          break;
        }
      }
      if (eq) {
        // Distance from the matching continuation position to the current prediction position n
        return static_cast<int64_t>(n - (pos + ngram));
      }
    }
  }
  return -1;  // Novel
}

inline PrefixDistanceBand classify_prefix_distance_band(int64_t d) {
  if (d < 1) return PrefixDistanceBand::Novel;
  if (d <= 128) return PrefixDistanceBand::D_Le_128;
  if (d <= 2048) return PrefixDistanceBand::D_129_2K;
  if (d <= 8192) return PrefixDistanceBand::D_2K_8K;
  if (d <= 32768) return PrefixDistanceBand::D_8K_32K;
  return PrefixDistanceBand::D_32K_128K;
}

struct SpecDiagConfig {
  int64_t swa_window_W = 2048;             // SWA truncation boundary W = 2,048 (Table 9)
  int64_t gdn_pre_anchor_window = 8;       // Localized pre-anchor GDN sensitivity window (Fig. 3b)
  double high_entropy_nats = 1.20;         // Table 9 Priority 1 threshold
  double easy_entropy_nats = 0.35;         // Table 9 Priority 5/6 boundary
  double gdn_state_logit_threshold = 0.50; // Counterfactual GDN state shift / deficit threshold (Sec. 2.2)
};

struct SpecDiagRoundEvent {
  int proposed_block_B = 7;          // Proposed draft tokens excluding anchor
  int accepted_draft_tokens = 0;     // 0 .. B (total tokens emitted this round = 1 + accepted_draft_tokens)
  bool had_rejection = true;         // false if all B draft tokens accepted
  int first_reject_slot = 0;         // j in {0 .. B-1}
  double target_entropy_nats = 0.0;  // H_tgt at first rejected slot
  int64_t prefix_retrieval_dist = -1;// d from find_prefix_retrieval_distance (-1 if Novel)
  bool is_protocol_or_path = false;  // Priority 4 syntax/delimiter flag
  // Optional GDN linear-state probe signals (Sec. 2.2 & 5.2):
  //   gdn_state_logit_deficit: logit margin gain lost when upper GDN state is stale/zeroed/mismatched
  //   pre_anchor_query_resolved: true when the answer was written into upper GDN during final pre-anchor query
  double gdn_state_logit_deficit = 0.0;
  bool pre_anchor_query_resolved = false;
  double draft_target_kl = 0.0;      // Optional draft vs target KL at rejected slot
};

struct SpecDiagClassifiedEvent {
  PrefixDistanceBand distance_band = PrefixDistanceBand::Novel;
  SpecDiagL3Category l3_category = SpecDiagL3Category::Slot0Easy;
  SpecDiagRejectionCause cause = SpecDiagRejectionCause::calibration_drift;
};

struct SpecDiagSummary {
  size_t total_rounds = 0;
  size_t total_emitted_tokens = 0;
  size_t total_rejections = 0;
  double mean_accepted_length = 0.0;       // MAL = total_emitted_tokens / total_rounds
  double tpot_speedup_estimate = 0.0;      // Eq. (4): T_AR * MAL / (T_verify + T_draft)
  std::vector<double> slot_conditional_ar; // AR_k for k = 1..B
  std::vector<double> slot_survival_rate;  // Cumulative survival for depth 1..B
  std::map<SpecDiagRejectionCause, size_t> cause_counts;
  std::map<SpecDiagRejectionCause, double> cause_per_1k_tokens;
  std::map<SpecDiagL3Category, size_t> l3_counts;
  std::map<PrefixDistanceBand, size_t> band_counts;

  std::string to_json_string() const {
    std::ostringstream oss;
    oss << "{\"algorithm\":\"DSpine2+SpecDiag (arXiv:2612.42290)\""
        << ",\"total_rounds\":" << total_rounds
        << ",\"total_emitted_tokens\":" << total_emitted_tokens
        << ",\"total_rejections\":" << total_rejections
        << ",\"mean_accepted_length\":" << json_num(round4(mean_accepted_length))
        << ",\"tpot_speedup_estimate\":" << json_num(round4(tpot_speedup_estimate))
        << ",\"rejection_cause_counts\":{";
    const SpecDiagRejectionCause all_causes[4] = {
        SpecDiagRejectionCause::SWA_distant_prefix_miss,
        SpecDiagRejectionCause::GDN_linear_state_miss,
        SpecDiagRejectionCause::local_entropy_branch,
        SpecDiagRejectionCause::calibration_drift};
    for (int i = 0; i < 4; ++i) {
      if (i > 0) oss << ",";
      auto it = cause_counts.find(all_causes[i]);
      oss << json_escape(to_string(all_causes[i])) << ":"
          << (it == cause_counts.end() ? 0 : it->second);
    }
    oss << "},\"rejection_cause_per_1k_tokens\":{";
    for (int i = 0; i < 4; ++i) {
      if (i > 0) oss << ",";
      auto it1k = cause_per_1k_tokens.find(all_causes[i]);
      oss << json_escape(to_string(all_causes[i])) << ":"
          << json_num(round4(it1k == cause_per_1k_tokens.end() ? 0.0 : it1k->second));
    }
    oss << "},\"l3_table9_counts\":{";
    bool first_l3 = true;
    for (const auto& [k, v] : l3_counts) {
      if (!first_l3) oss << ",";
      first_l3 = false;
      oss << json_escape(to_string(k)) << ":" << v;
    }
    oss << "},\"slot_survival_rate\":[";
    for (size_t i = 0; i < slot_survival_rate.size(); ++i) {
      if (i > 0) oss << ",";
      oss << json_num(round4(slot_survival_rate[i]));
    }
    oss << "]}";
    return oss.str();
  }
};

class SpecDiagAnalyzer {
 public:
  SpecDiagConfig cfg;

  SpecDiagAnalyzer() = default;
  explicit SpecDiagAnalyzer(const SpecDiagConfig& c) : cfg(c) {}

  // Priority-ordered Table 9 classification + hybrid Dual-Path root-cause diagnosis
  SpecDiagClassifiedEvent classify_rejection(const SpecDiagRoundEvent& ev) const {
    SpecDiagClassifiedEvent out;
    out.distance_band = classify_prefix_distance_band(ev.prefix_retrieval_dist);

    // Step 1: Exact 7-rule Table 9 L3 Attribution
    if (ev.target_entropy_nats >= cfg.high_entropy_nats) {
      out.l3_category = SpecDiagL3Category::HighEntropy;
    } else if (ev.prefix_retrieval_dist >= 1 && ev.prefix_retrieval_dist <= cfg.swa_window_W) {
      out.l3_category = SpecDiagL3Category::InWindowRetrieval;
    } else if (ev.prefix_retrieval_dist > cfg.swa_window_W) {
      out.l3_category = SpecDiagL3Category::Beyond2KRetrieval;
    } else if (ev.is_protocol_or_path) {
      out.l3_category = SpecDiagL3Category::ProtocolOrPath;
    } else if (ev.first_reject_slot == 0 && ev.target_entropy_nats < cfg.easy_entropy_nats) {
      out.l3_category = SpecDiagL3Category::Slot0Easy;
    } else if (ev.first_reject_slot == 0) {
      out.l3_category = SpecDiagL3Category::Slot0MidEntropy;
    } else {
      out.l3_category = SpecDiagL3Category::HorizonDrift;
    }

    // Step 2: Dual-Path Hybrid GDN+SWA 4-Class Root Cause
    // Reflects DSpine2 Sec. 2.2 double dissociation:
    //   - Beyond-W_SWA distant source lookup miss => SWA_distant_prefix_miss
    //   - Pre-anchor query-resolved / GDN linear-state deficit => GDN_linear_state_miss
    //   - High target entropy stochastic branch => local_entropy_branch
    //   - Shortlist / logit / protocol / horizon drift without memory-path deficit => calibration_drift
    const bool gdn_signal =
        ev.pre_anchor_query_resolved ||
        (ev.gdn_state_logit_deficit >= cfg.gdn_state_logit_threshold);

    if (out.l3_category == SpecDiagL3Category::HighEntropy) {
      out.cause = SpecDiagRejectionCause::local_entropy_branch;
    } else if (out.l3_category == SpecDiagL3Category::Beyond2KRetrieval) {
      // Distant prefix > W_SWA: if GDN query-resolved state was specifically disrupted and
      // dominates over distant QSA lookup, attribute to GDN; otherwise SWA_distant_prefix_miss.
      if (ev.pre_anchor_query_resolved && ev.gdn_state_logit_deficit >= 2.0 * cfg.gdn_state_logit_threshold) {
        out.cause = SpecDiagRejectionCause::GDN_linear_state_miss;
      } else {
        out.cause = SpecDiagRejectionCause::SWA_distant_prefix_miss;
      }
    } else if (gdn_signal ||
               (out.l3_category == SpecDiagL3Category::InWindowRetrieval &&
                ev.prefix_retrieval_dist <= cfg.gdn_pre_anchor_window)) {
      out.cause = SpecDiagRejectionCause::GDN_linear_state_miss;
    } else {
      out.cause = SpecDiagRejectionCause::calibration_drift;
    }
    return out;
  }

  // Exact DSpine2 Eq. (4): S_hat(c, L) = T_AR * MAL / (T_verify + T_draft)
  static double estimate_tpot_speedup(double mal, double t_ar_ms, double t_verify_ms, double t_draft_ms) {
    const double denom = t_verify_ms + t_draft_ms;
    return denom > 0.0 ? (t_ar_ms * mal / denom) : 0.0;
  }

  // Exact Balanced / Workflow-Weighted MAL (DSpine2 Sec. 4.2 & App. B):
  //   MAL = (sum_n w_n * N_n) / (sum_n w_n * R_n),  clipped stratum weight u_n = min(25, 1/max(pi_n, 1e-3))
  static double compute_weighted_mal(const std::vector<double>& traj_tokens_N,
                                     const std::vector<double>& traj_rounds_R,
                                     const std::vector<double>& stratum_probs_pi = {}) {
    const size_t n = std::min(traj_tokens_N.size(), traj_rounds_R.size());
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
      double w = 1.0;
      if (i < stratum_probs_pi.size()) {
        w = std::min(25.0, 1.0 / std::max(stratum_probs_pi[i], 1e-3));
      }
      num += w * traj_tokens_N[i];
      den += w * traj_rounds_R[i];
    }
    return den > 0.0 ? (num / den) : 0.0;
  }

  SpecDiagSummary summarize(const std::vector<SpecDiagRoundEvent>& events,
                            double t_ar_ms = 8.10,
                            double t_verify_ms = 9.45,
                            double t_draft_ms = 1.30) const {
    SpecDiagSummary sum;
    sum.total_rounds = events.size();
    if (events.empty()) return sum;

    int max_B = 0;
    for (const auto& ev : events) max_B = std::max(max_B, ev.proposed_block_B);
    std::vector<size_t> reached(static_cast<size_t>(max_B), 0);
    std::vector<size_t> accepted(static_cast<size_t>(max_B), 0);

    for (const auto& ev : events) {
      const int prop_B = std::max(0, ev.proposed_block_B);
      const int acc = std::clamp(ev.accepted_draft_tokens, 0, prop_B);
      sum.total_emitted_tokens += static_cast<size_t>(1 + acc);
      for (int s = 0; s < prop_B; ++s) {
        if (s <= acc) ++reached[static_cast<size_t>(s)];
        if (s < acc) ++accepted[static_cast<size_t>(s)];
      }
      if (ev.had_rejection && acc < prop_B) {
        ++sum.total_rejections;
        const auto cl = classify_rejection(ev);
        ++sum.cause_counts[cl.cause];
        ++sum.l3_counts[cl.l3_category];
        ++sum.band_counts[cl.distance_band];
      }
    }

    sum.mean_accepted_length =
        static_cast<double>(sum.total_emitted_tokens) / static_cast<double>(sum.total_rounds);
    sum.tpot_speedup_estimate =
        estimate_tpot_speedup(sum.mean_accepted_length, t_ar_ms, t_verify_ms, t_draft_ms);

    sum.slot_conditional_ar.resize(static_cast<size_t>(max_B), 0.0);
    sum.slot_survival_rate.resize(static_cast<size_t>(max_B), 0.0);
    for (int s = 0; s < max_B; ++s) {
      const size_t idx = static_cast<size_t>(s);
      sum.slot_conditional_ar[idx] =
          reached[idx] > 0 ? (static_cast<double>(accepted[idx]) / static_cast<double>(reached[idx])) : 0.0;
      sum.slot_survival_rate[idx] =
          static_cast<double>(accepted[idx]) / static_cast<double>(sum.total_rounds);
    }

    const double scale_1k =
        sum.total_emitted_tokens > 0 ? (1000.0 / static_cast<double>(sum.total_emitted_tokens)) : 0.0;
    for (const auto& [k, v] : sum.cause_counts) {
      sum.cause_per_1k_tokens[k] = static_cast<double>(v) * scale_1k;
    }
    return sum;
  }
};

}  // namespace loopspec
}  // namespace neutr
