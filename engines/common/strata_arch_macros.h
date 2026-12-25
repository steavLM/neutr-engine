// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// strata_arch_macros.h — Safe C/C++/CUDA/HIP Architecture Feature Predicates
// =============================================================================
// Always test these value-checked 0/1 predicates (e.g.
// `#if STRATA_HAS_BLACKWELL_FP4_ENABLED`) instead of bare `#if defined(...)`
// checks, which silently evaluate to TRUE when a macro is passed as `-DFLAG=0`.
//
// Desktop/workstation targets only:
//   - NVIDIA: sm_86 (RTX 3090), sm_89 (RTX 4090),
//             sm_120a (RTX 5090), sm_121a (DGX Spark GB10).
//   - AMD ROCm/HIP: gfx1151 (Strix Halo / RDNA 3.5).
// =============================================================================
#ifndef STRATA_COMMON_STRATA_ARCH_MACROS_H
#define STRATA_COMMON_STRATA_ARCH_MACROS_H

// Guard against the `-DSTRATA_HAS_BLACKWELL_FP4=0` footgun.
#if defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 == 0)
#  if defined(STRATA_STRICT_ARCH_MACROS) && (STRATA_STRICT_ARCH_MACROS != 0)
#    error "Never pass -DSTRATA_HAS_BLACKWELL_FP4=0; omit the flag and check STRATA_HAS_BLACKWELL_FP4_ENABLED."
#  else
#    warning "Never pass -DSTRATA_HAS_BLACKWELL_FP4=0; omit the flag and check STRATA_HAS_BLACKWELL_FP4_ENABLED."
#  endif
#endif

// Value-checked Blackwell FP4 feature predicate (0 or 1).
#if defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0)
#  define STRATA_HAS_BLACKWELL_FP4_ENABLED 1
#else
#  define STRATA_HAS_BLACKWELL_FP4_ENABLED 0
#endif

// Value-checked AMD ROCm/HIP predicate (0 or 1).
// If STRATA_HIP_AMD is explicitly defined, honor its numeric value; otherwise
// fall back to compiler-provided HIP platform macros.
#if defined(STRATA_HIP_AMD)
#  if (STRATA_HIP_AMD != 0)
#    define STRATA_IS_HIP_AMD_ENABLED 1
#  else
#    define STRATA_IS_HIP_AMD_ENABLED 0
#  endif
#elif defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#  define STRATA_IS_HIP_AMD_ENABLED 1
#else
#  define STRATA_IS_HIP_AMD_ENABLED 0
#endif

// Device-side CUDA compute-capability predicates (always 0 on host or HIP).
#if defined(__CUDA_ARCH__) && !STRATA_IS_HIP_AMD_ENABLED && (__CUDA_ARCH__ >= 860)
#  define STRATA_IS_SM86_OR_NEWER 1
#else
#  define STRATA_IS_SM86_OR_NEWER 0
#endif

#if defined(__CUDA_ARCH__) && !STRATA_IS_HIP_AMD_ENABLED && (__CUDA_ARCH__ >= 890)
#  define STRATA_IS_SM89_OR_NEWER 1
#else
#  define STRATA_IS_SM89_OR_NEWER 0
#endif

#if defined(__CUDA_ARCH__) && !STRATA_IS_HIP_AMD_ENABLED && (__CUDA_ARCH__ >= 1200)
#  define STRATA_IS_SM120_PLUS 1
#else
#  define STRATA_IS_SM120_PLUS 0
#endif

// Value-checked opt-in Qwen prototype feature predicates (0 or 1; default 0).
// Always test these *_ENABLED predicates instead of bare `#if defined(FLAG)`.
#if defined(STRATA_ENABLE_LOOPD) && (STRATA_ENABLE_LOOPD != 0)
#  define STRATA_ENABLE_LOOPD_ENABLED 1
#else
#  define STRATA_ENABLE_LOOPD_ENABLED 0
#endif

#if defined(STRATA_ENABLE_LOOP_SELF_SPEC) && (STRATA_ENABLE_LOOP_SELF_SPEC != 0)
#  define STRATA_ENABLE_LOOP_SELF_SPEC_ENABLED 1
#else
#  define STRATA_ENABLE_LOOP_SELF_SPEC_ENABLED 0
#endif

#if defined(STRATA_ENABLE_PHOTON) && (STRATA_ENABLE_PHOTON != 0)
#  define STRATA_ENABLE_PHOTON_ENABLED 1
#else
#  define STRATA_ENABLE_PHOTON_ENABLED 0
#endif

#if defined(STRATA_ENABLE_DENSE_INT8) && (STRATA_ENABLE_DENSE_INT8 != 0)
#  define STRATA_ENABLE_DENSE_INT8_ENABLED 1
#else
#  define STRATA_ENABLE_DENSE_INT8_ENABLED 0
#endif

#if defined(STRATA_ENABLE_GREEN_CTX) && (STRATA_ENABLE_GREEN_CTX != 0)
#  define STRATA_ENABLE_GREEN_CTX_ENABLED 1
#else
#  define STRATA_ENABLE_GREEN_CTX_ENABLED 0
#endif

#if defined(STRATA_ENABLE_C2C_ZEROCOPY) && (STRATA_ENABLE_C2C_ZEROCOPY != 0)
#  define STRATA_ENABLE_C2C_ZEROCOPY_ENABLED 1
#else
#  define STRATA_ENABLE_C2C_ZEROCOPY_ENABLED 0
#endif

// Value-checked opt-in Glimmer Superluminal (:8086) feature predicate (0 or 1; default 0).
// Always test STRATA_ENABLE_SUPERLUMINAL_ENABLED instead of bare `#if defined(FLAG)`.
#if defined(STRATA_ENABLE_SUPERLUMINAL) && (STRATA_ENABLE_SUPERLUMINAL != 0)
#  define STRATA_ENABLE_SUPERLUMINAL_ENABLED 1
#else
#  define STRATA_ENABLE_SUPERLUMINAL_ENABLED 0
#endif

#endif  // STRATA_COMMON_STRATA_ARCH_MACROS_H
