/-
  SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

  NeuTRGlimmerCert.lean — "Proof of NeuTR" Lean 4 Formal Specification &
  Certification Module for Meta Muse Glimmer 1.5 (30B NVFP4 + DFlash-2 + Splines)

  Scope:
    - Verifies abstract mathematical and state-machine specifications governing
      Muse Glimmer 1.5 inference receipts (not verified CUDA compilation).
    - `SplineTableCertified` is an explicit assumption verified empirically/offline
      against the generated spline tables, not proved inside Lean for `.npz` binaries.

  Inspired by:
    - Anthropic FlashProve (machine-checked runtime proof certificates)
    - Stanford arXiv:2612.25280 (Zero Entropy & Monotone Zero Entropy Speculation)
    - NeuTR Certified Piecewise-Linear Spline Gate (`strata_glimmer_neutr_splines.cuh`)

  Properties:
    - Pure Lean 4.35.0 core stdlib (ZERO Mathlib dependency, < 2s compile time)
    - ZERO `sorry`s, ZERO custom axioms
    - Machine-checks 3 core theorems + unified master theorem directly governing
      Muse Glimmer 1.5 inference receipts, faithfully modeling:
        1. `neutr_audit_range` NaN/Inf (`Option Int`) + domain guard `[gLo, gHi]`
           paired with explicit offline spline-table certification `|f x - s x| ≤ epsCert`.
        2. Exact Zero Entropy (`ZE`) tree-block equivalence to sequential target rollout.
        3. Monotone Zero Entropy (`MZE`) counterfactual dominance explicitly type-scoped
           to sampled `SPEC_HYPERDRIVE_MZE` full-vocab or fallback-certified verification
           (explicitly excluding unverified shortlist truncation).
-/

namespace NeuTRGlimmerCert

-- ============================================================================
-- Section 0: Exact Arithmetic Helpers (Pure Lean 4 Core Init, Zero Mathlib)
-- ============================================================================

/-- Exact non-negative absolute difference `|a - b|` in fixed-point/dyadic units.
    Every finite IEEE-754 float (FP32/FP64) embeds order-isomorphically into `Int`
    at a common binary exponent `2^-k`, making `Int` exact for bounded finite traces. -/
def absDiff (a b : Int) : Int :=
  Int.ofNat (a - b).natAbs

theorem absDiff_nonneg (a b : Int) : 0 ≤ absDiff a b :=
  Int.natCast_nonneg (a - b).natAbs

theorem absDiff_self (a : Int) : absDiff a a = 0 := by
  unfold absDiff
  simp

theorem absDiff_comm (a b : Int) : absDiff a b = absDiff b a := by
  unfold absDiff
  have h : (a - b).natAbs = (b - a).natAbs := by omega
  simp [h]

theorem absDiff_eq_zero_iff (a b : Int) : absDiff a b = 0 ↔ a = b := by
  unfold absDiff
  constructor
  · intro h
    have h1 : (a - b).natAbs = 0 := Int.ofNat.inj h
    have h2 : a - b = 0 := Int.natAbs_eq_zero.mp h1
    omega
  · intro h
    subst h
    simp

-- ============================================================================
-- Section 1: NeuTR Certified Piecewise-Linear Spline Zero-Excess Soundness
--            (Models `strata_glimmer_neutr_splines.cuh::neutr_audit_range` +
--             offline certified Chebyshev spline tables)
-- ============================================================================

/-- Runtime spline evaluation sample observed by `neutr_audit_range` in
    `strata_glimmer_neutr_splines.cuh`:
    - `xOpt = none` models non-finite IEEE-754 input (`NaN`, `+Inf`, `-Inf`),
      where `neutr_audit_range` executes `if (!is_finite_f32(x)) { *ex_acc += 1.0f; }`.
    - `xOpt = some x` models a finite input `x` audited against `[gLo, gHi]`. -/
structure RuntimeSplineEval where
  xOpt : Option Int
  gLo  : Int
  gHi  : Int
  deriving Repr, DecidableEq

/-- Explicit assumption verified empirically/offline on the frozen NeuTR spline
    tables (not proved inside Lean for `.npz` binary weights): for every finite input
    `x ∈ [gLo, gHi]`, the Chebyshev piecewise-linear spline `s x` stays within
    the uniform error bound `epsCert` of the FP64 reference `f x`. -/
def SplineTableCertified (f s : Int → Int) (gLo gHi epsCert : Int) : Prop :=
  ∀ x : Int, gLo ≤ x → x ≤ gHi → absDiff (f x) (s x) ≤ epsCert

/-- Per-evaluation finite domain guard excess (`neutr_audit_range` finite branch):
    `max(0, gLo - x) + max(0, x - gHi)`. -/
def guardUnsafeExcess (x gLo gHi : Int) : Int :=
  max 0 (gLo - x) + max 0 (x - gHi)

/-- Exact runtime `neutr_audit_range` excess including non-finite `NaN`/`Inf` penalty:
    - `none` (NaN/Inf) contributes `+1` (`*ex_acc += 1.0f`)
    - `some x` contributes `max(0, gLo - x) + max(0, x - gHi)`. -/
def runtimeGuardExcess (xOpt : Option Int) (gLo gHi : Int) : Int :=
  match xOpt with
  | none   => 1
  | some x => guardUnsafeExcess x gLo gHi

/-- Accumulated runtime `unsafe_excess_total` over a spline evaluation trace. -/
def unsafeExcessTotal : List RuntimeSplineEval → Int
  | [] => 0
  | e :: rest => runtimeGuardExcess e.xOpt e.gLo e.gHi + unsafeExcessTotal rest

theorem guardUnsafeExcess_nonneg (x gLo gHi : Int) :
    0 ≤ guardUnsafeExcess x gLo gHi := by
  unfold guardUnsafeExcess
  omega

theorem runtimeGuardExcess_nonneg (xOpt : Option Int) (gLo gHi : Int) :
    0 ≤ runtimeGuardExcess xOpt gLo gHi := by
  cases xOpt with
  | none =>
      simp [runtimeGuardExcess]
  | some x =>
      exact guardUnsafeExcess_nonneg x gLo gHi

theorem unsafeExcessTotal_nonneg : ∀ (trace : List RuntimeSplineEval), 0 ≤ unsafeExcessTotal trace
  | [] => by simp [unsafeExcessTotal]
  | e :: rest => by
      simp only [unsafeExcessTotal]
      have h1 := runtimeGuardExcess_nonneg e.xOpt e.gLo e.gHi
      have h2 := unsafeExcessTotal_nonneg rest
      omega

theorem guardUnsafeExcess_eq_zero_iff (x gLo gHi : Int) :
    guardUnsafeExcess x gLo gHi = 0 ↔ (gLo ≤ x ∧ x ≤ gHi) := by
  unfold guardUnsafeExcess
  omega

theorem runtimeGuardExcess_eq_zero_iff (xOpt : Option Int) (gLo gHi : Int) :
    runtimeGuardExcess xOpt gLo gHi = 0 ↔ ∃ x, xOpt = some x ∧ gLo ≤ x ∧ x ≤ gHi := by
  cases xOpt with
  | none =>
      simp [runtimeGuardExcess]
  | some x =>
      simp only [runtimeGuardExcess, Option.some.injEq]
      constructor
      · intro h
        have hb := (guardUnsafeExcess_eq_zero_iff x gLo gHi).mp h
        exact ⟨x, rfl, hb.1, hb.2⟩
      · rintro ⟨x', hx', hlo, hhi⟩
        cases hx'
        exact (guardUnsafeExcess_eq_zero_iff x gLo gHi).mpr ⟨hlo, hhi⟩

/-- Runtime zero-excess implies every observed input in the trace was finite
    (non-NaN, non-Inf) and strictly inside its certified domain guard `[gLo, gHi]`. -/
theorem neutr_runtime_guard_zero_excess_finite_in_bounds :
    ∀ (trace : List RuntimeSplineEval),
      unsafeExcessTotal trace = 0 →
      ∀ e ∈ trace, ∃ x, e.xOpt = some x ∧ e.gLo ≤ x ∧ x ≤ e.gHi
  | [], _, _, hmem => by cases hmem
  | e :: rest, h_zero, elem, hmem => by
      simp only [unsafeExcessTotal] at h_zero
      have h_hd_nn := runtimeGuardExcess_nonneg e.xOpt e.gLo e.gHi
      have h_tl_nn := unsafeExcessTotal_nonneg rest
      have h_hd_z : runtimeGuardExcess e.xOpt e.gLo e.gHi = 0 := by omega
      have h_tl_z : unsafeExcessTotal rest = 0 := by omega
      cases hmem with
      | head _ =>
          exact (runtimeGuardExcess_eq_zero_iff e.xOpt e.gLo e.gHi).mp h_hd_z
      | tail _ htail =>
          exact neutr_runtime_guard_zero_excess_finite_in_bounds rest h_tl_z elem htail

/-- Converse: if every evaluation input is finite and inside `[e.gLo, e.gHi]`,
    then runtime `unsafe_excess_total = 0`. -/
theorem neutr_runtime_all_finite_in_bounds_implies_zero_excess :
    ∀ (trace : List RuntimeSplineEval),
      (∀ e ∈ trace, ∃ x, e.xOpt = some x ∧ e.gLo ≤ x ∧ x ≤ e.gHi) →
      unsafeExcessTotal trace = 0
  | [], _ => rfl
  | e :: rest, h_all => by
      simp only [unsafeExcessTotal]
      have h_hd := h_all e (List.Mem.head rest)
      have h_hd_z : runtimeGuardExcess e.xOpt e.gLo e.gHi = 0 :=
        (runtimeGuardExcess_eq_zero_iff e.xOpt e.gLo e.gHi).mpr h_hd
      have h_tl_z : unsafeExcessTotal rest = 0 :=
        neutr_runtime_all_finite_in_bounds_implies_zero_excess rest
          (fun elem helem => h_all elem (List.Mem.tail e helem))
      omega

/-- **Theorem 1 (`neutr_spline_zero_excess_sound`)**:
    Bridges runtime CUDA `neutr_audit_range` telemetry (`unsafe_excess_total == 0`)
    with offline spline-table certification (`∀ x ∈ [gLo, gHi], |f x - s x| ≤ epsCert`):
    if the spline table `(f, s)` is certified over `[gLo, gHi]` with bound `epsCert`,
    every trace entry uses guard `[gLo, gHi]`, and runtime `unsafe_excess_total = 0`,
    then EVERY single runtime evaluation in `trace` received a finite (non-NaN/Inf)
    input `x ∈ [gLo, gHi]` AND incurred spline approximation error `|f(x) - s(x)| ≤ epsCert`. -/
theorem neutr_spline_zero_excess_sound
    (f s : Int → Int)
    (gLo gHi epsCert : Int)
    (h_table : SplineTableCertified f s gLo gHi epsCert)
    (trace : List RuntimeSplineEval)
    (h_guards : ∀ e ∈ trace, e.gLo = gLo ∧ e.gHi = gHi)
    (h_zero : unsafeExcessTotal trace = 0) :
    ∀ e ∈ trace, ∃ x, e.xOpt = some x ∧ gLo ≤ x ∧ x ≤ gHi ∧ absDiff (f x) (s x) ≤ epsCert := by
  intro e he
  have hfin := neutr_runtime_guard_zero_excess_finite_in_bounds trace h_zero e he
  rcases hfin with ⟨x, hxOpt, hlo, hhi⟩
  rcases h_guards e he with ⟨hgLo, hgHi⟩
  rw [hgLo] at hlo
  rw [hgHi] at hhi
  exact ⟨x, hxOpt, hlo, hhi, h_table x hlo hhi⟩

/-- Explicit negative soundness lemma: a single NaN/Inf (`xOpt = none`) anywhere in the
    trace strictly forces `unsafeExcessTotal trace > 0`, making `unsafe_excess_total = 0`
    impossible on non-finite evaluations. -/
theorem neutr_spline_nan_forces_positive_excess :
    ∀ (trace : List RuntimeSplineEval),
      (∃ e ∈ trace, e.xOpt = none) →
      0 < unsafeExcessTotal trace
  | [], ⟨_, hmem, _⟩ => by cases hmem
  | e :: rest, ⟨elem, hmem, hnone⟩ => by
      simp only [unsafeExcessTotal]
      have h_hd_nn := runtimeGuardExcess_nonneg e.xOpt e.gLo e.gHi
      have h_tl_nn := unsafeExcessTotal_nonneg rest
      cases hmem with
      | head _ =>
          rw [hnone]
          simp only [runtimeGuardExcess]
          omega
      | tail _ htail =>
          have hrest_pos := neutr_spline_nan_forces_positive_excess rest ⟨elem, htail, hnone⟩
          omega

/-- Four-kind Muse Glimmer 1.5 telemetry aggregator (`SPLINE_COUNT = 4`: SiLU, Sigmoid,
    LogitSoftcap, Exp2). If the sum of runtime `unsafe_excess_total` across all 4 kinds is 0
    and each kind's frozen spline table is certified over its guard interval, then EVERY
    evaluation across all 4 spline kinds had a finite in-bounds input AND `|f(x) - s(x)| ≤ eps`. -/
theorem neutr_glimmer_four_kind_zero_excess
    (fSilu sSilu fSig sSig fCap sCap fExp2 sExp2 : Int → Int)
    (loSilu hiSilu epsSilu loSig hiSig epsSig loCap hiCap epsCap loExp2 hiExp2 epsExp2 : Int)
    (h_tab_silu : SplineTableCertified fSilu sSilu loSilu hiSilu epsSilu)
    (h_tab_sig  : SplineTableCertified fSig  sSig  loSig  hiSig  epsSig)
    (h_tab_cap  : SplineTableCertified fCap  sCap  loCap  hiCap  epsCap)
    (h_tab_exp2 : SplineTableCertified fExp2 sExp2 loExp2 hiExp2 epsExp2)
    (siluTrace sigTrace capTrace exp2Trace : List RuntimeSplineEval)
    (hg_silu : ∀ e ∈ siluTrace, e.gLo = loSilu ∧ e.gHi = hiSilu)
    (hg_sig  : ∀ e ∈ sigTrace,  e.gLo = loSig  ∧ e.gHi = hiSig)
    (hg_cap  : ∀ e ∈ capTrace,  e.gLo = loCap  ∧ e.gHi = hiCap)
    (hg_exp2 : ∀ e ∈ exp2Trace, e.gLo = loExp2 ∧ e.gHi = hiExp2)
    (h_total :
      unsafeExcessTotal siluTrace
      + unsafeExcessTotal sigTrace
      + unsafeExcessTotal capTrace
      + unsafeExcessTotal exp2Trace = 0) :
    (∀ e ∈ siluTrace, ∃ x, e.xOpt = some x ∧ loSilu ≤ x ∧ x ≤ hiSilu ∧ absDiff (fSilu x) (sSilu x) ≤ epsSilu) ∧
    (∀ e ∈ sigTrace,  ∃ x, e.xOpt = some x ∧ loSig  ≤ x ∧ x ≤ hiSig  ∧ absDiff (fSig  x) (sSig  x) ≤ epsSig) ∧
    (∀ e ∈ capTrace,  ∃ x, e.xOpt = some x ∧ loCap  ≤ x ∧ x ≤ hiCap  ∧ absDiff (fCap  x) (sCap  x) ≤ epsCap) ∧
    (∀ e ∈ exp2Trace, ∃ x, e.xOpt = some x ∧ loExp2 ≤ x ∧ x ≤ hiExp2 ∧ absDiff (fExp2 x) (sExp2 x) ≤ epsExp2) := by
  have h1 := unsafeExcessTotal_nonneg siluTrace
  have h2 := unsafeExcessTotal_nonneg sigTrace
  have h3 := unsafeExcessTotal_nonneg capTrace
  have h4 := unsafeExcessTotal_nonneg exp2Trace
  refine ⟨?_, ?_, ?_, ?_⟩
  · exact neutr_spline_zero_excess_sound fSilu sSilu loSilu hiSilu epsSilu h_tab_silu siluTrace hg_silu (by omega)
  · exact neutr_spline_zero_excess_sound fSig  sSig  loSig  hiSig  epsSig  h_tab_sig  sigTrace  hg_sig  (by omega)
  · exact neutr_spline_zero_excess_sound fCap  sCap  loCap  hiCap  epsCap  h_tab_cap  capTrace  hg_cap  (by omega)
  · exact neutr_spline_zero_excess_sound fExp2 sExp2 loExp2 hiExp2 epsExp2 h_tab_exp2 exp2Trace hg_exp2 (by omega)


-- ============================================================================
-- Section 2: Zero Entropy Speculation (`ZE`, arXiv:2612.25280)
--            Exact Equivalence to Sequential Target Sampling
--            (Models `strata_glimmer_okc_spec.cuh::k_verify_ze_tree16`)
-- ============================================================================

/-- Sequential exact autoregressive target sampling for `n` steps from initial `prompt`
    under fixed stateless random tape `u : Nat → Tape` (e.g., SplitMix64 Gumbel-Max
    indexed by `(req_seed, abs_pos, tok_id)`). At step `k`, absolute position is
    `prompt.length + k`. -/
def seqTargetRollout
    {Tok Tape : Type}
    (targetDraw : List Tok → Tape → Tok)
    (u : Nat → Tape)
    (prompt : List Tok) : Nat → List Tok
  | 0 => []
  | n + 1 =>
      let prev := seqTargetRollout targetDraw u prompt n
      prev ++ [targetDraw (prompt ++ prev) (u (prompt.length + n))]

theorem seqTargetRollout_length
    {Tok Tape : Type}
    (targetDraw : List Tok → Tape → Tok)
    (u : Nat → Tape)
    (prompt : List Tok) :
    ∀ n, (seqTargetRollout targetDraw u prompt n).length = n
  | 0 => rfl
  | n + 1 => by
      simp [seqTargetRollout, seqTargetRollout_length targetDraw u prompt n]

/-- Zero Entropy certificate `C_ZE` on an emitted token sequence `emitted`
    (arXiv:2612.25280): every committed token `emitted[k]` equals the deterministic
    fixed-randomness target draw `z_k = targetDraw(prompt ++ emitted.take k, u(prompt.length + k))`
    at its exact prefix. -/
def CertZE
    {Tok Tape : Type}
    (targetDraw : List Tok → Tape → Tok)
    (u : Nat → Tape)
    (prompt emitted : List Tok) : Prop :=
  ∀ (k : Nat) (hk : k < emitted.length),
    emitted[k]'hk = targetDraw (prompt ++ emitted.take k) (u (prompt.length + k))

/-- Prefix preservation: if `init ++ [last]` satisfies `CertZE`, then `init` satisfies `CertZE`. -/
theorem certZE_init
    {Tok Tape : Type}
    (targetDraw : List Tok → Tape → Tok)
    (u : Nat → Tape)
    (prompt init : List Tok) (last : Tok)
    (h_cert : CertZE targetDraw u prompt (init ++ [last])) :
    CertZE targetDraw u prompt init := by
  intro k hk
  have hk' : k < (init ++ [last]).length := by simp; omega
  have h := h_cert k hk'
  have h_get : (init ++ [last])[k]'hk' = init[k]'hk := List.getElem_append_left hk
  have h_take : (init ++ [last]).take k = init.take k := by
    rw [List.take_append_of_le_length (Nat.le_of_lt hk)]
  rw [h_get, h_take] at h
  exact h

/-- Structural snoc decomposition for non-empty lists (pure core Init). -/
theorem list_snoc_decomp {α : Type} :
    ∀ (l : List α), l ≠ [] → ∃ init last, l = init ++ [last]
  | [], h => absurd rfl h
  | [x], _ => ⟨[], x, rfl⟩
  | x :: y :: rest, _ =>
      let ⟨init, last, heq⟩ := list_snoc_decomp (y :: rest) (by simp)
      ⟨x :: init, last, by simp [heq]⟩

private theorem ze_certificate_exact_equivalence_aux
    {Tok Tape : Type}
    (targetDraw : List Tok → Tape → Tok)
    (u : Nat → Tape)
    (prompt : List Tok) :
    ∀ (n : Nat) (emitted : List Tok),
      emitted.length = n →
      CertZE targetDraw u prompt emitted →
      emitted = seqTargetRollout targetDraw u prompt n
  | 0, [], _, _ => rfl
  | 0, _ :: _, hlen, _ => by simp at hlen
  | n + 1, emitted, hlen, h_cert => by
      have hne : emitted ≠ [] := by
        intro h
        subst h
        simp at hlen
      rcases list_snoc_decomp emitted hne with ⟨init, last, heq⟩
      subst heq
      have h_init_len : init.length = n := by
        simp only [List.length_append, List.length_singleton] at hlen
        omega
      have h_init_cert : CertZE targetDraw u prompt init :=
        certZE_init targetDraw u prompt init last h_cert
      have h_init_eq : init = seqTargetRollout targetDraw u prompt n :=
        ze_certificate_exact_equivalence_aux targetDraw u prompt n init h_init_len h_init_cert
      have hk_last : init.length < (init ++ [last]).length := by simp
      have h_last := h_cert init.length hk_last
      have h_get_last : (init ++ [last])[init.length]'hk_last = last := by simp
      have h_take_last : (init ++ [last]).take init.length = init := by simp
      rw [h_get_last, h_take_last, h_init_len] at h_last
      simp only [seqTargetRollout]
      rw [← h_init_eq, ← h_last]

/-- **Theorem 2 (`ze_certificate_exact_equivalence`)**:
    Formal soundness of Zero Entropy Speculation (`ZE`, arXiv:2612.25280):
    if a draft-tree rollout `emitted` satisfies `C_ZE` (every committed token equals
    the fixed-randomness target draw `z_t = targetDraw(p_t, u_t)` at its prefix),
    then by structural induction the full emitted sequence is **identically equal**
    to sequential exact target sampling `seqTargetRollout` under the same random tape `u`! -/
theorem ze_certificate_exact_equivalence
    {Tok Tape : Type}
    (targetDraw : List Tok → Tape → Tok)
    (u : Nat → Tape)
    (prompt emitted : List Tok)
    (h_cert : CertZE targetDraw u prompt emitted) :
    emitted = seqTargetRollout targetDraw u prompt emitted.length :=
  ze_certificate_exact_equivalence_aux targetDraw u prompt emitted.length emitted rfl h_cert

/-- Concatenation closure of `CertZE`: appending a verified speculation block `blk`
    that satisfies `CertZE` starting from `prompt ++ prefixToks` preserves global `CertZE`. -/
theorem certZE_append
    {Tok Tape : Type}
    (targetDraw : List Tok → Tape → Tok)
    (u : Nat → Tape)
    (prompt prefixToks blk : List Tok)
    (h_pre : CertZE targetDraw u prompt prefixToks)
    (h_blk : CertZE targetDraw u (prompt ++ prefixToks) blk) :
    CertZE targetDraw u prompt (prefixToks ++ blk) := by
  intro k hk
  by_cases hlt : k < prefixToks.length
  · have h_get : (prefixToks ++ blk)[k]'hk = prefixToks[k]'hlt :=
      List.getElem_append_left hlt
    have h_take : (prefixToks ++ blk).take k = prefixToks.take k :=
      List.take_append_of_le_length (Nat.le_of_lt hlt)
    rw [h_get, h_take]
    exact h_pre k hlt
  · have hge : prefixToks.length ≤ k := Nat.le_of_not_lt hlt
    have hj : k - prefixToks.length < blk.length := by
      simp only [List.length_append] at hk
      omega
    have h_get : (prefixToks ++ blk)[k]'hk = blk[k - prefixToks.length]'hj :=
      List.getElem_append_right hge
    have h_take : (prefixToks ++ blk).take k = prefixToks ++ blk.take (k - prefixToks.length) := by
      rw [List.take_append]
      have h1 : prefixToks.take k = prefixToks := List.take_of_length_le hge
      rw [h1]
    have h_pos : (prompt ++ prefixToks).length + (k - prefixToks.length) = prompt.length + k := by
      simp only [List.length_append]
      omega
    rw [h_get, h_take, ← List.append_assoc, ← h_pos]
    exact h_blk (k - prefixToks.length) hj

/-- Single DFlash-2 M=16 ZE tree verification round (`k_verify_ze_tree16`):
    selected accepted tree path `pathToks` + bonus token `bonusTok` at leaf `v_end`. -/
structure SpecTreeBlock (Tok : Type) where
  pathToks : List Tok
  bonusTok : Tok
  deriving Repr, DecidableEq

def SpecTreeBlock.emitted {Tok : Type} (b : SpecTreeBlock Tok) : List Tok :=
  b.pathToks ++ [b.bonusTok]

/-- Per-round ZE tree verification certificate:
    every edge on the selected tree path equals `z_v = targetDraw(pfx, u_pos)` and
    the bonus token at `v_end` equals `z_{v_end}`. -/
def ZETreeBlockValid
    {Tok Tape : Type}
    (targetDraw : List Tok → Tape → Tok)
    (u : Nat → Tape)
    (pfx : List Tok)
    (blk : SpecTreeBlock Tok) : Prop :=
  (∀ (j : Nat) (hj : j < blk.pathToks.length),
      blk.pathToks[j]'hj = targetDraw (pfx ++ blk.pathToks.take j) (u (pfx.length + j))) ∧
  blk.bonusTok = targetDraw (pfx ++ blk.pathToks) (u (pfx.length + blk.pathToks.length))

theorem zeTreeBlockValid_implies_certZE
    {Tok Tape : Type}
    (targetDraw : List Tok → Tape → Tok)
    (u : Nat → Tape)
    (pfx : List Tok)
    (blk : SpecTreeBlock Tok)
    (h_val : ZETreeBlockValid targetDraw u pfx blk) :
    CertZE targetDraw u pfx blk.emitted := by
  rcases h_val with ⟨h_edges, h_bonus⟩
  unfold SpecTreeBlock.emitted
  intro k hk
  by_cases hlt : k < blk.pathToks.length
  · have h_get : (blk.pathToks ++ [blk.bonusTok])[k]'hk = blk.pathToks[k]'hlt :=
      List.getElem_append_left hlt
    have h_take : (blk.pathToks ++ [blk.bonusTok]).take k = blk.pathToks.take k :=
      List.take_append_of_le_length (Nat.le_of_lt hlt)
    rw [h_get, h_take]
    exact h_edges k hlt
  · have heq : k = blk.pathToks.length := by
      simp only [List.length_append, List.length_singleton] at hk
      omega
    subst heq
    simp [h_bonus]

/-- Inductive validity of a multi-round sequence of ZE tree blocks. -/
def ZETreeTraceValid
    {Tok Tape : Type}
    (targetDraw : List Tok → Tape → Tok)
    (u : Nat → Tape) : List Tok → List (SpecTreeBlock Tok) → Prop
  | _, [] => True
  | pfx, b :: rest =>
      ZETreeBlockValid targetDraw u pfx b ∧
      ZETreeTraceValid targetDraw u (pfx ++ b.emitted) rest

def emitBlocks {Tok : Type} : List (SpecTreeBlock Tok) → List Tok
  | [] => []
  | b :: rest => b.emitted ++ emitBlocks rest

theorem zeTreeTraceValid_implies_certZE
    {Tok Tape : Type}
    (targetDraw : List Tok → Tape → Tok)
    (u : Nat → Tape) :
    ∀ (pfx : List Tok) (blocks : List (SpecTreeBlock Tok)),
      ZETreeTraceValid targetDraw u pfx blocks →
      CertZE targetDraw u pfx (emitBlocks blocks)
  | _, [], _ => by
      intro k hk
      simp [emitBlocks] at hk
  | pfx, b :: rest, ⟨hb, hrest⟩ => by
      simp only [emitBlocks]
      exact certZE_append targetDraw u pfx b.emitted (emitBlocks rest)
        (zeTreeBlockValid_implies_certZE targetDraw u pfx b hb)
        (zeTreeTraceValid_implies_certZE targetDraw u (pfx ++ b.emitted) rest hrest)

/-- Multi-round DFlash-2 ZE tree rollout exact equivalence theorem:
    concatenating any number of verified ZE tree rounds yields a token sequence
    identically equal to sequential exact target sampling under tape `u`. -/
theorem ze_tree_blocks_exact_equivalence
    {Tok Tape : Type}
    (targetDraw : List Tok → Tape → Tok)
    (u : Nat → Tape)
    (prompt : List Tok)
    (blocks : List (SpecTreeBlock Tok))
    (h_trace : ZETreeTraceValid targetDraw u prompt blocks) :
    emitBlocks blocks = seqTargetRollout targetDraw u prompt (emitBlocks blocks).length :=
  ze_certificate_exact_equivalence targetDraw u prompt (emitBlocks blocks)
    (zeTreeTraceValid_implies_certZE targetDraw u prompt blocks h_trace)


-- ============================================================================
-- Section 3: Monotone Zero Entropy (`MZE`, `:8086` Hyperdrive, arXiv:2612.25280)
--            Counterfactual Probability Dominance Theorem
--            (Type-scoped strictly to sampled `SPEC_HYPERDRIVE_MZE` full-vocab
--             or fallback-certified verification — NOT unverified shortlist truncation!)
-- ============================================================================

/-- Target-vocabulary verification scope for `:8086` Hyperdrive MZE
    (`strata_glimmer_spec_devloop.cuh::SPEC_HYPERDRIVE_MZE` & `strata_glimmer_flash.cu`).
    MZE counterfactual dominance is ONLY certified under:
      - `fullVocab`: full 202,048-token NVFP4 LM-head target evaluation (`k_verify_mze_tree16`)
      - `fallbackCertified`: certified shortlist with exact full-vocab fallback verification
    Unverified shortlist truncation (`unverifiedShortlist`) is explicitly excluded so
    approximate truncated logits can never claim a machine-checked MZE dominance certificate. -/
inductive MZEVerificationScope where
  | fullVocab
  | fallbackCertified
  | unverifiedShortlist
  deriving Repr, DecidableEq

/-- Predicate selecting only certified target-distribution verification scopes. -/
def MZEVerificationScope.isCertified : MZEVerificationScope → Prop
  | .fullVocab           => True
  | .fallbackCertified   => True
  | .unverifiedShortlist => False

/-- Typed runtime configuration witness for sampled `SPEC_HYPERDRIVE_MZE` verification.
    `sampledMode = true` records `mode == SPEC_HYPERDRIVE_MZE` (T > 0 sampled rollout,
    distinct from greedy argmax shortlist paths). -/
structure HyperdriveMZESpec where
  sampledMZE : Bool
  scope      : MZEVerificationScope
  deriving Repr, DecidableEq

/-- Certification admissibility predicate for `SPEC_HYPERDRIVE_MZE`:
    requires BOTH sampled `SPEC_HYPERDRIVE_MZE` mode AND full-vocab / fallback-certified
    target verification. -/
def CertifiedHyperdriveMZE (spec : HyperdriveMZESpec) : Prop :=
  spec.sampledMZE = true ∧ spec.scope.isCertified

/-- Negative scope-safety lemma: unverified shortlist truncation is NEVER MZE-certified. -/
theorem unverifiedShortlist_not_mze_certified (sampled : Bool) :
    ¬ CertifiedHyperdriveMZE { sampledMZE := sampled, scope := .unverifiedShortlist } := by
  intro h
  exact h.2

/-- Counterfactual probability dominance for a full emitted sequence under a certified
    full-vocab / fallback-certified target distribution `targetProb`:
    at every step `k`, the emitted token `emitted[k]` has exact target probability
    `p_k(emitted[k]) >= p_k(z_k)` relative to the counterfactual fixed-randomness
    target draw `z_k = targetDraw(prompt ++ emitted.take k, u(prompt.length + k))`. -/
def CounterfactualDominant
    {Tok Tape : Type}
    (targetProb : List Tok → Tok → Int)
    (targetDraw : List Tok → Tape → Tok)
    (u : Nat → Tape)
    (prompt emitted : List Tok) : Prop :=
  ∀ (k : Nat) (hk : k < emitted.length),
    let pfx := prompt ++ emitted.take k
    let z_k := targetDraw pfx (u (prompt.length + k))
    targetProb pfx (emitted[k]'hk) ≥ targetProb pfx z_k

/-- Per-round MZE tree verification certificate (`k_verify_mze_tree16`) scoped to a
    certified `SPEC_HYPERDRIVE_MZE` configuration (`fullVocab` or `fallbackCertified`):
    1. `CertifiedHyperdriveMZE spec` holds (sampled MZE, no unverified shortlist truncation).
    2. Every edge `a` on the selected tree path satisfies `p_v(a) >= p_v(z_v)`
       (equivalently `logit_v(a) >= logit_v(z_v)` by strict monotonicity of softmax).
    3. The bonus token at leaf `v_end` is `z_{v_end} = targetDraw(pfx ++ pathToks, u_end)`. -/
def MZETreeBlockValid
    {Tok Tape : Type}
    (spec : HyperdriveMZESpec)
    (targetProb : List Tok → Tok → Int)
    (targetDraw : List Tok → Tape → Tok)
    (u : Nat → Tape)
    (pfx : List Tok)
    (blk : SpecTreeBlock Tok) : Prop :=
  CertifiedHyperdriveMZE spec ∧
  (∀ (j : Nat) (hj : j < blk.pathToks.length),
      let pfx_j := pfx ++ blk.pathToks.take j
      let z_j := targetDraw pfx_j (u (pfx.length + j))
      targetProb pfx_j (blk.pathToks[j]'hj) ≥ targetProb pfx_j z_j) ∧
  blk.bonusTok = targetDraw (pfx ++ blk.pathToks) (u (pfx.length + blk.pathToks.length))

/-- Inductive validity of a multi-round sequence of certified `SPEC_HYPERDRIVE_MZE` tree blocks. -/
def MZETreeTraceValid
    {Tok Tape : Type}
    (spec : HyperdriveMZESpec)
    (targetProb : List Tok → Tok → Int)
    (targetDraw : List Tok → Tape → Tok)
    (u : Nat → Tape) : List Tok → List (SpecTreeBlock Tok) → Prop
  | _, [] => CertifiedHyperdriveMZE spec
  | pfx, b :: rest =>
      MZETreeBlockValid spec targetProb targetDraw u pfx b ∧
      MZETreeTraceValid spec targetProb targetDraw u (pfx ++ b.emitted) rest

theorem counterfactualDominant_append
    {Tok Tape : Type}
    (targetProb : List Tok → Tok → Int)
    (targetDraw : List Tok → Tape → Tok)
    (u : Nat → Tape)
    (prompt prefixToks blk : List Tok)
    (h_pre : CounterfactualDominant targetProb targetDraw u prompt prefixToks)
    (h_blk : CounterfactualDominant targetProb targetDraw u (prompt ++ prefixToks) blk) :
    CounterfactualDominant targetProb targetDraw u prompt (prefixToks ++ blk) := by
  intro k hk
  dsimp only
  by_cases hlt : k < prefixToks.length
  · have h_get : (prefixToks ++ blk)[k]'hk = prefixToks[k]'hlt :=
      List.getElem_append_left hlt
    have h_take : (prefixToks ++ blk).take k = prefixToks.take k :=
      List.take_append_of_le_length (Nat.le_of_lt hlt)
    rw [h_get, h_take]
    exact h_pre k hlt
  · have hge : prefixToks.length ≤ k := Nat.le_of_not_lt hlt
    have hj : k - prefixToks.length < blk.length := by
      simp only [List.length_append] at hk
      omega
    have h_get : (prefixToks ++ blk)[k]'hk = blk[k - prefixToks.length]'hj :=
      List.getElem_append_right hge
    have h_take : (prefixToks ++ blk).take k = prefixToks ++ blk.take (k - prefixToks.length) := by
      rw [List.take_append]
      have h1 : prefixToks.take k = prefixToks := List.take_of_length_le hge
      rw [h1]
    have h_pos : (prompt ++ prefixToks).length + (k - prefixToks.length) = prompt.length + k := by
      simp only [List.length_append]
      omega
    rw [h_get, h_take, ← List.append_assoc, ← h_pos]
    exact h_blk (k - prefixToks.length) hj

/-- Single-block MZE counterfactual dominance: every token in `pathToks ++ [bonusTok]`
    verified under a certified `SPEC_HYPERDRIVE_MZE` scope has target probability `>=`
    the counterfactual target draw `z_t` at its prefix. -/
theorem mze_block_counterfactual_dominance
    {Tok Tape : Type}
    (spec : HyperdriveMZESpec)
    (targetProb : List Tok → Tok → Int)
    (targetDraw : List Tok → Tape → Tok)
    (u : Nat → Tape)
    (pfx : List Tok)
    (blk : SpecTreeBlock Tok)
    (h_val : MZETreeBlockValid spec targetProb targetDraw u pfx blk) :
    CounterfactualDominant targetProb targetDraw u pfx blk.emitted := by
  rcases h_val with ⟨_, h_edges, h_bonus⟩
  unfold SpecTreeBlock.emitted
  intro k hk
  dsimp only
  by_cases hlt : k < blk.pathToks.length
  · have h_get : (blk.pathToks ++ [blk.bonusTok])[k]'hk = blk.pathToks[k]'hlt :=
      List.getElem_append_left hlt
    have h_take : (blk.pathToks ++ [blk.bonusTok]).take k = blk.pathToks.take k :=
      List.take_append_of_le_length (Nat.le_of_lt hlt)
    rw [h_get, h_take]
    exact h_edges k hlt
  · have heq : k = blk.pathToks.length := by
      simp only [List.length_append, List.length_singleton] at hk
      omega
    subst heq
    have h_get : (blk.pathToks ++ [blk.bonusTok])[blk.pathToks.length]'hk = blk.bonusTok := by
      simp
    have h_take : (blk.pathToks ++ [blk.bonusTok]).take blk.pathToks.length = blk.pathToks := by
      simp
    rw [h_get, h_take, h_bonus]
    exact Int.le_refl _

/-- **Theorem 3 (`mze_certificate_counterfactual_dominance`)**:
    Formal soundness of sampled Monotone Zero Entropy (`SPEC_HYPERDRIVE_MZE`, `:8086` Hyperdrive)
    explicitly type-scoped to full-vocab or fallback-certified verification (`CertifiedHyperdriveMZE spec`):
    if every edge on every selected tree path satisfies `p_v(a) >= p_v(z_v)` and every round's
    bonus token is `z_{v_end}`, then EVERY single token in the full emitted sequence is guaranteed
    to have target probability `>=` the counterfactual target draw `z_t` at its exact prefix,
    AND the verification scope is certified (never unverified shortlist truncation). -/
theorem mze_certificate_counterfactual_dominance
    {Tok Tape : Type}
    (spec : HyperdriveMZESpec)
    (targetProb : List Tok → Tok → Int)
    (targetDraw : List Tok → Tape → Tok)
    (u : Nat → Tape) :
    ∀ (prompt : List Tok) (blocks : List (SpecTreeBlock Tok)),
      MZETreeTraceValid spec targetProb targetDraw u prompt blocks →
      CertifiedHyperdriveMZE spec ∧
      CounterfactualDominant targetProb targetDraw u prompt (emitBlocks blocks)
  | _, [], h_spec => by
      refine ⟨h_spec, ?_⟩
      intro k hk
      simp [emitBlocks] at hk
  | prompt, b :: rest, ⟨hb, hrest⟩ => by
      have ih := mze_certificate_counterfactual_dominance spec targetProb targetDraw u
        (prompt ++ b.emitted) rest hrest
      refine ⟨hb.1, ?_⟩
      simp only [emitBlocks]
      exact counterfactualDominant_append targetProb targetDraw u prompt b.emitted (emitBlocks rest)
        (mze_block_counterfactual_dominance spec targetProb targetDraw u prompt b hb)
        ih.2

/-- Hierarchy inclusion (`ZE ⊆ MZE`): every ZE-certified sequence automatically
    satisfies MZE counterfactual dominance with equality at every position. -/
theorem ze_implies_mze_dominance
    {Tok Tape : Type}
    (targetProb : List Tok → Tok → Int)
    (targetDraw : List Tok → Tape → Tok)
    (u : Nat → Tape)
    (prompt emitted : List Tok)
    (h_ze : CertZE targetDraw u prompt emitted) :
    CounterfactualDominant targetProb targetDraw u prompt emitted := by
  intro k hk
  dsimp only
  rw [h_ze k hk]
  exact Int.le_refl _



-- ============================================================================
-- Section 4: Unified "Proof of NeuTR" Master Certification Theorem
-- ============================================================================

/-- Unified Proof-of-NeuTR master theorem bundling all 3 machine-checked inference
    guarantees for a Muse Glimmer 1.5 certified inference receipt. -/
theorem proof_of_neutr_glimmer_master_cert
    {Tok Tape : Type}
    -- 1. NeuTR runtime spline trace + offline certified Chebyshev spline table
    (fSpline sSpline : Int → Int)
    (gLo gHi epsCert : Int)
    (h_table : SplineTableCertified fSpline sSpline gLo gHi epsCert)
    (splineTrace : List RuntimeSplineEval)
    (h_guards : ∀ e ∈ splineTrace, e.gLo = gLo ∧ e.gHi = gHi)
    (h_spline : unsafeExcessTotal splineTrace = 0)
    -- 2. ZE exact rollout
    (targetDraw : List Tok → Tape → Tok)
    (u : Nat → Tape)
    (prompt zeEmitted : List Tok)
    (h_ze : CertZE targetDraw u prompt zeEmitted)
    -- 3. MZE Hyperdrive rollout (type-scoped to certified sampled `SPEC_HYPERDRIVE_MZE`)
    (mzeSpec : HyperdriveMZESpec)
    (targetProb : List Tok → Tok → Int)
    (mzeBlocks : List (SpecTreeBlock Tok))
    (h_mze : MZETreeTraceValid mzeSpec targetProb targetDraw u prompt mzeBlocks) :
    (∀ e ∈ splineTrace, ∃ x, e.xOpt = some x ∧ gLo ≤ x ∧ x ≤ gHi ∧ absDiff (fSpline x) (sSpline x) ≤ epsCert) ∧
    (zeEmitted = seqTargetRollout targetDraw u prompt zeEmitted.length) ∧
    (CertifiedHyperdriveMZE mzeSpec ∧
     CounterfactualDominant targetProb targetDraw u prompt (emitBlocks mzeBlocks)) := by
  exact ⟨
    neutr_spline_zero_excess_sound fSpline sSpline gLo gHi epsCert h_table splineTrace h_guards h_spline,
    ze_certificate_exact_equivalence targetDraw u prompt zeEmitted h_ze,
    mze_certificate_counterfactual_dominance mzeSpec targetProb targetDraw u prompt mzeBlocks h_mze
  ⟩

end NeuTRGlimmerCert

-- ============================================================================
-- Section 5: Machine-Checked Axiom Audit (Confirm ZERO `sorryAx`, ZERO custom)
-- ============================================================================
#print axioms NeuTRGlimmerCert.neutr_spline_zero_excess_sound
#print axioms NeuTRGlimmerCert.ze_certificate_exact_equivalence
#print axioms NeuTRGlimmerCert.mze_certificate_counterfactual_dominance
#print axioms NeuTRGlimmerCert.proof_of_neutr_glimmer_master_cert
