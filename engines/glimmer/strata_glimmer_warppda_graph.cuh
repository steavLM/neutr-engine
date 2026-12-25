#pragma once
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// strata_glimmer_warppda_graph.cuh
//
// Wave 9 Track 2 — Zero-Sync CUDA-Graphed WarpPDA + DFlash-2 Fusion Runner
// for Meta Muse Glimmer 1.5 (V = 202,048) on GB10 (sm_121a) & RTX 5090 (sm_120a).
//
// Eliminates ALL 3 Wave 8 (`dd03526`) constrained-decode bottlenecks:
//   1. Replaces eager per-layer `enqueue_base_layers` launches with a FIXED-SHAPE
//      M = 16 CUDA Graph replay (Unified Single-Graph on TP=1; Split-Graph wrapping
//      multi-GPU `rk.exec_verify` on TP=2 / TP=4!).
//   2. Eliminates 4 `cudaStreamSynchronize` calls/round -> EXACTLY 1 sync/round
//      with a single 128-byte pinned D2H `WarpPdaCommitPacket` readback!
//   3. Fuses DFlash-2 speculative drafts (Positional / AutoAlign / Packed) with
//      ForcedSplice structural chains into ONE M = 16 graphed verify block, with
//      device-side bonus-slot recovery (ZERO fallback to eager M = 1!) and
//      1-pass register-level class-mask verification (0B register spills!).
//
// Preserves ALL Wave 8 safety & quality contracts:
//   - 346,304 B `WarpPdaWirePayload` (`WarpPdaTable` + `token_trans_cls[202048]`)
//   - Strict fail-closed dead-state & desync guard (`kStatusDeadState` / `kStatusDesync`,
//     atomic `n_committed = 0` rollback so KV/SAM are NEVER mutated on error!)
//   - On-GPU EOS truncation (`eos_ids[0..15]`) + `max_out_tokens` / `rem_ctx` capping
//   - Zero-sync `GlimmerVerifyArgs` / `GlimmerCommitArgs` contract matching
//     `GlimmerBaseVerifyCallback`, `GlimmerBaseInjectCallback`, and `sam_pool`
//   - Mathematically exact 0.000000 KL for BOTH greedy (`T <= 0`) AND sampled
//     (`T > 0`, 64-bit FP64 Philox Exponential-Race + exact rejection sampling)!
// =============================================================================

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>

#include "strata_glimmer_warp_pda.cuh"

namespace glimmer_warppda_graph {

// Umbrella header preserving the single-include contract for all callers.
// Domain fragments live under engines/glimmer/warppda_graph/.
#include "warppda_graph/warppda_graph_types_plan.cuh"
#include "warppda_graph/warppda_graph_verify_commit.cuh"
#include "warppda_graph/warppda_graph_runner_oracle.cuh"

}  // namespace glimmer_warppda_graph
