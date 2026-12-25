/-
  SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

  NeuTRGlimmerWave5Cert.lean — Wave 5 Formal Specification & Certification Module
  for Meta Muse Glimmer 1.5 (Cascaded DFlash-2, RadixCoW, OrbitalQSA 4M, NoPeGist)

  Scope:
    - Verifies abstract mathematical and state-machine specifications for the
      4 Wave 5 pillars (not verified CUDA compilation or binary extraction).

  Properties:
    - Pure Lean 4.35.0 core stdlib (`Init` only; ZERO Mathlib dependency)
    - ZERO `sorry`s, ZERO custom axioms
    - Machine-checks all 4 Wave 5 algorithmic pillars plus a unified master theorem:
        1. Pillar 1 — Cascaded DFlash-2 (`Tree-16 / Tree-32 / SAM-Extend`):
           acyclic topology (`parent[i] < i`, depth <= 31), exact `0.0 KL` lossless
           autoregressive parity (`cascade_tree_verify_exact`), and 64-bit causal
           transitive ancestor bitmask (`cascade_mask_transitive_and_causal`).
        2. Pillar 2 — `RadixCoW` Prefix Tree:
           domain-separated tier-scoped rolling chain hash isolation between
           `:8085` Lossless and `:8086` Superluminal (`radix_tier_isolation`),
           refcount-guarded leaf eviction with zero use-after-free
           (`radix_cow_eviction_safety`), and SWA-2048 checkpoint exact resume
           (`swa_checkpoint_exact_resume`).
        3. Pillar 3 — `OrbitalQSA` 3-Level `4M` Context:
           clamped/deduplicated/capped L1 block bounds safety with `uint32_t`
           sufficiency for `131072` blocks (`qsa4m_orbital_union_bounds`),
           monotonic attention-mass recall (`qsa4m_orbital_union_monotonic_recall`),
           and fail-closed `:8085` lossless guard (`lossless_8085_qsa4m_disabled`).
        4. Pillar 4 — `NoPeGist` Exact Mass Conservation & Collinear Softmax:
           mass conservation across arbitrary pairwise merge sequences including
           `4,194,304` sequential absorptions (`nope_gist_mass_conservation`),
           and exact softmax numerator/denominator invariance under collinear
           NoPE key merging (`nope_gist_collinear_attention_exact`).
-/

namespace NeuTRGlimmerWave5Cert

-- ============================================================================
-- Section 0: Shared Helpers (Pure Lean 4.35.0 Core Init)
-- ============================================================================

/-- Structural snoc decomposition for non-empty lists. -/
theorem list_snoc_decomp {α : Type} :
    ∀ (l : List α), l ≠ [] → ∃ init last, l = init ++ [last]
  | [], h => absurd rfl h
  | [x], _ => ⟨[], x, rfl⟩
  | x :: y :: rest, _ =>
      let ⟨init, last, heq⟩ := list_snoc_decomp (y :: rest) (by simp)
      ⟨x :: init, last, by simp [heq]⟩

/-- Monotonicity of `2 ^ a ≤ 2 ^ b` for `a ≤ b`. -/
theorem two_pow_le_two_pow {a b : Nat} (h : a ≤ b) : 2 ^ a ≤ 2 ^ b :=
  Nat.pow_le_pow_right (by decide : 0 < 2) h

/-- Strict monotonicity of `2 ^ a < 2 ^ b` for `a < b`. -/
theorem two_pow_lt_two_pow {a b : Nat} (h : a < b) : 2 ^ a < 2 ^ b :=
  Nat.pow_lt_pow_right (by decide : 1 < 2) h

/-- Exact 64-bit bit test matching CUDA `(mask >> j) & 1ULL`. -/
def u64BitSet (m : UInt64) (j : Nat) : Bool :=
  ((m >>> j.toUInt64) &&& 1) == 1

theorem toUInt64_toNat_eq {n : Nat} (hn : n < 64) : n.toUInt64.toNat = n := by
  have hlt : n < 2 ^ 64 := Nat.lt_trans hn (by decide : 64 < 2 ^ 64)
  simp [Nat.toUInt64, Nat.mod_eq_of_lt hlt]

theorem u64BitSet_eq_testBit (m : UInt64) {j : Nat} (hj : j < 64) :
    u64BitSet m j = m.toNat.testBit j := by
  unfold u64BitSet
  have hmod : j.toUInt64.toNat % 64 = j := by
    rw [toUInt64_toNat_eq hj, Nat.mod_eq_of_lt hj]
  have hto : ((m >>> j.toUInt64) &&& 1).toNat = (m.toNat >>> j) % 2 := by
    rw [UInt64.toNat_and, UInt64.toNat_shiftRight, hmod]
    have h1 : (1 : UInt64).toNat = 1 := by decide
    rw [h1, Nat.and_one_is_mod]
  have htb : m.toNat.testBit j = decide ((m.toNat >>> j) % 2 = 1) := by
    rw [Nat.testBit, Nat.and_comm, Nat.and_one_is_mod]
    have hlt2 : (m.toNat >>> j) % 2 < 2 := Nat.mod_lt _ (by decide)
    cases h : (m.toNat >>> j) % 2 with
    | zero => rfl
    | succ k =>
        have hk : k = 0 := by omega
        subst hk
        rfl
  have hlt2 : (m.toNat >>> j) % 2 < 2 := Nat.mod_lt _ (by decide)
  rw [htb]
  cases h : (m.toNat >>> j) % 2 with
  | zero =>
      have hne : ((m >>> j.toUInt64) &&& 1) ≠ 1 := by
        intro heq
        have := congrArg UInt64.toNat heq
        rw [hto, h] at this
        have h1 : (1 : UInt64).toNat = 1 := by decide
        omega
      simp [hne]
  | succ k =>
      have hk : k = 0 := by omega
      subst hk
      have heq : ((m >>> j.toUInt64) &&& 1) = 1 := by
        apply UInt64.toNat_inj.mp
        rw [hto, h]
        decide
      simp [heq]


-- ============================================================================
-- Section 1: Pillar 1 — Cascaded DFlash-2 (`Tree-16 / Tree-32 / SAM-Extend`)
--            Exact `0.0 KL` Lossless Parity & 64-bit Causal Ancestor Mask
-- ============================================================================

/-- Confidence-gate / tree-construction mode for Wave 5 Cascaded DFlash-2. -/
inductive CascadeDraftMode where
  | M16              -- Standard 16-node DFlash-2 tree
  | M32_CASCADE_DF2  -- Two-stage cascaded 32-node DFlash-2 tree
  | M32_SAM_EXTEND   -- 32-node tree extended with Suffix Automaton (SAM) branches
  deriving Repr, DecidableEq

/-- Topologically ordered candidate speculation tree (`1 ≤ size ≤ 32`) produced by
    ANY confidence gate (`M16`, `M32_CASCADE_DF2`, `M32_SAM_EXTEND`).
    Node `0` is the anchor root; every non-root node satisfies `parent[i] < i`. -/
structure CascadeTree (Tok : Type) where
  size            : Nat
  h_nonempty      : 1 ≤ size
  h_max32         : size ≤ 32
  mode            : CascadeDraftMode
  gateThreshold   : Int
  tok             : Fin size → Tok
  parent          : Fin size → Nat
  h_root          : parent ⟨0, h_nonempty⟩ = 0
  h_strict_parent : ∀ (i : Fin size), 0 < i.val → parent i < i.val

/-- Reflexive-transitive ancestor relation induced by `T.parent`. -/
inductive IsAncestor {Tok : Type} (T : CascadeTree Tok) : Nat → Nat → Prop where
  | refl (i : Nat) : IsAncestor T i i
  | step {j i : Nat} (hi : i < T.size) (hpos : 0 < i)
      (hanc : IsAncestor T j (T.parent ⟨i, hi⟩)) : IsAncestor T j i

/-- Strict (irreflexive) ancestor relation: `j` is an ancestor of `T.parent i`. -/
def StrictAncestor {Tok : Type} (T : CascadeTree Tok) (j i : Nat) : Prop :=
  ∃ (hi : i < T.size), 0 < i ∧ IsAncestor T j (T.parent ⟨i, hi⟩)

theorem isAncestor_le {Tok : Type} (T : CascadeTree Tok) {j i : Nat}
    (h : IsAncestor T j i) : j ≤ i := by
  induction h with
  | refl => exact Nat.le_refl _
  | @step i' hi hpos _ ih =>
      have hp : T.parent ⟨i', hi⟩ < i' := T.h_strict_parent ⟨i', hi⟩ hpos
      omega

theorem isAncestor_trans {Tok : Type} (T : CascadeTree Tok) {k j i : Nat}
    (hkj : IsAncestor T k j) (hji : IsAncestor T j i) : IsAncestor T k i := by
  induction hji with
  | refl => exact hkj
  | @step _ hi hpos _ ih => exact IsAncestor.step hi hpos ih

theorem root_isAncestor {Tok : Type} (T : CascadeTree Tok) :
    ∀ (i : Nat) (_hi : i < T.size), IsAncestor T 0 i
  | 0, _ => IsAncestor.refl 0
  | i + 1, hi =>
      have hp : T.parent ⟨i + 1, hi⟩ < i + 1 :=
        T.h_strict_parent ⟨i + 1, hi⟩ (Nat.succ_pos i)
      IsAncestor.step hi (Nat.succ_pos i)
        (root_isAncestor T (T.parent ⟨i + 1, hi⟩) (Nat.lt_trans hp hi))
termination_by i => i

/-- **Acyclicity of `CascadeTree`**: every strict ancestor has a strictly smaller
    index (`j < i`), so no node can ever be a strict ancestor of itself. -/
theorem cascade_tree_acyclic {Tok : Type} (T : CascadeTree Tok) :
    (∀ j i, StrictAncestor T j i → j < i) ∧
    (∀ i, ¬ StrictAncestor T i i) := by
  have hlt : ∀ j i, StrictAncestor T j i → j < i := by
    intro j i ⟨hi, hpos, hanc⟩
    have hle : j ≤ T.parent ⟨i, hi⟩ := isAncestor_le T hanc
    have hp : T.parent ⟨i, hi⟩ < i := T.h_strict_parent ⟨i, hi⟩ hpos
    omega
  refine ⟨hlt, ?_⟩
  intro i hself
  have := hlt i i hself
  omega

/-- Exact tree depth of node `i` (root `0` has depth `0`). -/
def treeDepth {Tok : Type} (T : CascadeTree Tok) (i : Nat) (hi : i < T.size) : Nat :=
  if h0 : i = 0 then
    0
  else
    let p := T.parent ⟨i, hi⟩
    have hp : p < i := T.h_strict_parent ⟨i, hi⟩ (Nat.pos_of_ne_zero h0)
    treeDepth T p (Nat.lt_trans hp hi) + 1
termination_by i

theorem treeDepth_le_idx {Tok : Type} (T : CascadeTree Tok) (i : Nat) (hi : i < T.size) :
    treeDepth T i hi ≤ i := by
  unfold treeDepth
  split
  · omega
  · rename_i h0
    dsimp only
    have hp : T.parent ⟨i, hi⟩ < i := T.h_strict_parent ⟨i, hi⟩ (Nat.pos_of_ne_zero h0)
    have ih := treeDepth_le_idx T (T.parent ⟨i, hi⟩) (Nat.lt_trans hp hi)
    omega
termination_by i

/-- **Depth bound (`≤ 31`)**: every node in any Tree-16 / Tree-32 / SAM-Extend tree
    has depth at most `31`. -/
theorem cascade_tree_depth_le_31 {Tok : Type} (T : CascadeTree Tok)
    (i : Nat) (hi : i < T.size) :
    treeDepth T i hi ≤ i ∧ treeDepth T i hi ≤ 31 := by
  have h1 := treeDepth_le_idx T i hi
  have h32 := T.h_max32
  omega

/-- Sequential autoregressive target rollout under fixed stateless random tape `u`
    (reduces to deterministic greedy decoding when `targetDraw` ignores `u`). -/
def seqTargetRollout {Tok Tape : Type}
    (targetDraw : List Tok → Tape → Tok)
    (u : Nat → Tape)
    (prompt : List Tok) : Nat → List Tok
  | 0 => []
  | n + 1 =>
      let prev := seqTargetRollout targetDraw u prompt n
      prev ++ [targetDraw (prompt ++ prev) (u (prompt.length + n))]

theorem seqTargetRollout_length {Tok Tape : Type}
    (targetDraw : List Tok → Tape → Tok)
    (u : Nat → Tape)
    (prompt : List Tok) :
    ∀ n, (seqTargetRollout targetDraw u prompt n).length = n
  | 0 => rfl
  | n + 1 => by
      simp [seqTargetRollout, seqTargetRollout_length targetDraw u prompt n]

theorem seqTargetRollout_append {Tok Tape : Type}
    (targetDraw : List Tok → Tape → Tok)
    (u : Nat → Tape)
    (prompt : List Tok) (m : Nat) :
    ∀ n,
      seqTargetRollout targetDraw u prompt m ++
      seqTargetRollout targetDraw u (prompt ++ seqTargetRollout targetDraw u prompt m) n =
      seqTargetRollout targetDraw u prompt (m + n)
  | 0 => by simp [seqTargetRollout]
  | n + 1 => by
      have ih := seqTargetRollout_append targetDraw u prompt m n
      rw [Nat.add_succ]
      simp only [seqTargetRollout]
      rw [← List.append_assoc, ih]
      have hlen : (prompt ++ seqTargetRollout targetDraw u prompt m).length + n =
                  prompt.length + (m + n) := by
        simp [seqTargetRollout_length]
        omega
      rw [List.append_assoc prompt, ih, hlen]
      rfl

/-- Search the candidate tree for a direct child of `cur` matching `targetTok`.
    Because `parent[c] = cur` and `0 < c` imply `cur < c`, any matched child
    strictly advances the node index toward `T.size`. -/
def findMatchingChild {Tok : Type} [DecidableEq Tok]
    (T : CascadeTree Tok) (cur : Fin T.size) (targetTok : Tok) :
    Option { c : Fin T.size // cur.val < c.val ∧ T.parent c = cur.val ∧ T.tok c = targetTok } :=
  go (List.finRange T.size)
where
  go : List (Fin T.size) →
      Option { c : Fin T.size // cur.val < c.val ∧ T.parent c = cur.val ∧ T.tok c = targetTok }
    | [] => none
    | c :: rest =>
        if hpos : 0 < c.val then
          if hp : T.parent c = cur.val then
            if ht : T.tok c = targetTok then
              have hlt : cur.val < c.val := by
                have hsp := T.h_strict_parent c hpos
                omega
              some ⟨c, hlt, hp, ht⟩
            else go rest
          else go rest
        else go rest

/-- Exact autoregressive / stateless-tape tree verifier loop starting from node `cur`
    with already-accepted prefix `emitted`. Accepts matching draft children along
    the tree and emits the exact target bonus token on first mismatch/leaf. -/
def cascadeTreeVerifyAux {Tok Tape : Type} [DecidableEq Tok]
    (T : CascadeTree Tok)
    (targetDraw : List Tok → Tape → Tok)
    (u : Nat → Tape)
    (prompt : List Tok)
    (cur : Fin T.size)
    (emitted : List Tok) : List Tok :=
  let z := targetDraw (prompt ++ emitted) (u (prompt.length + emitted.length))
  match findMatchingChild T cur z with
  | some ⟨nextNode, hlt, _, _⟩ =>
      have _hdec : T.size - nextNode.val < T.size - cur.val := by
        have hlt_sz := nextNode.isLt
        omega
      cascadeTreeVerifyAux T targetDraw u prompt nextNode (emitted ++ [T.tok nextNode])
  | none =>
      emitted ++ [z]
termination_by T.size - cur.val

/-- Single verification round over any candidate tree `T` (`M16`, `M32_CASCADE_DF2`,
    or `M32_SAM_EXTEND`) starting at root node `0`. -/
def cascadeTreeVerify {Tok Tape : Type} [DecidableEq Tok]
    (T : CascadeTree Tok)
    (targetDraw : List Tok → Tape → Tok)
    (u : Nat → Tape)
    (prompt : List Tok) : List Tok :=
  cascadeTreeVerifyAux T targetDraw u prompt ⟨0, T.h_nonempty⟩ []

private theorem cascadeTreeVerifyAux_spec {Tok Tape : Type} [DecidableEq Tok]
    (T : CascadeTree Tok)
    (targetDraw : List Tok → Tape → Tok)
    (u : Nat → Tape)
    (prompt : List Tok)
    (cur : Fin T.size)
    (emitted : List Tok)
    (hlen : emitted.length ≤ cur.val)
    (heq : emitted = seqTargetRollout targetDraw u prompt emitted.length) :
    let out := cascadeTreeVerifyAux T targetDraw u prompt cur emitted
    emitted.length + 1 ≤ out.length ∧
    out.length ≤ T.size ∧
    out = seqTargetRollout targetDraw u prompt out.length := by
  unfold cascadeTreeVerifyAux
  dsimp only
  generalize hz : targetDraw (prompt ++ emitted) (u (prompt.length + emitted.length)) = z
  have hstep : emitted ++ [z] = seqTargetRollout targetDraw u prompt (emitted ++ [z]).length := by
    have hl : (emitted ++ [z]).length = emitted.length + 1 := by simp
    rw [hl]
    simp only [seqTargetRollout]
    rw [← heq, hz]
  cases hfind : findMatchingChild T cur z with
  | none =>
      dsimp only
      have hcur_lt : cur.val < T.size := cur.isLt
      refine ⟨by simp, by simp; omega, hstep⟩
  | some m =>
      rcases m with ⟨nextNode, hlt, _, htok⟩
      dsimp only
      have _hdec : T.size - nextNode.val < T.size - cur.val := by
        have hlt_sz := nextNode.isLt
        omega
      have hnext_len : (emitted ++ [T.tok nextNode]).length ≤ nextNode.val := by
        simp
        omega
      have hnext_eq : emitted ++ [T.tok nextNode] =
          seqTargetRollout targetDraw u prompt (emitted ++ [T.tok nextNode]).length := by
        rw [htok]
        exact hstep
      have ih := cascadeTreeVerifyAux_spec T targetDraw u prompt nextNode
        (emitted ++ [T.tok nextNode]) hnext_len hnext_eq
      dsimp only at ih
      refine ⟨?_, ih.2.1, ih.2.2⟩
      have h1 : (emitted ++ [T.tok nextNode]).length = emitted.length + 1 := by simp
      omega
termination_by T.size - cur.val

/-- **Pillar 1 Theorem 1 (`cascade_tree_verify_exact`)**:
    For ANY candidate tree `T` produced by ANY confidence gate (`M16`, `M32_CASCADE_DF2`,
    `M32_SAM_EXTEND`) with ANY gate threshold and ANY draft/SAM tokens, the accepted
    token sequence from tree verification equals the exact prefix of sequential
    autoregressive target decoding (`emitted = seqTargetRollout ...`).
    Zero KL divergence (`KL = 0`) follows immediately as a corollary of identical
    output distributions under shared randomness tape `u`. -/
theorem cascade_tree_verify_exact {Tok Tape : Type} [DecidableEq Tok]
    (T : CascadeTree Tok)
    (targetDraw : List Tok → Tape → Tok)
    (u : Nat → Tape)
    (prompt : List Tok) :
    let emitted := cascadeTreeVerify T targetDraw u prompt
    1 ≤ emitted.length ∧
    emitted.length ≤ T.size ∧
    emitted = seqTargetRollout targetDraw u prompt emitted.length := by
  have h := cascadeTreeVerifyAux_spec T targetDraw u prompt ⟨0, T.h_nonempty⟩ []
    (by simp) (by rfl)
  dsimp only [cascadeTreeVerify]
  exact ⟨h.1, h.2.1, h.2.2⟩

/-- Greedy autoregressive decoding specialization (`Tape = Unit`, stateless argmax). -/
theorem cascade_tree_verify_greedy_exact {Tok : Type} [DecidableEq Tok]
    (T : CascadeTree Tok)
    (greedyTarget : List Tok → Tok)
    (prompt : List Tok) :
    let emitted := cascadeTreeVerify T (fun ctx _ => greedyTarget ctx) (fun _ => ()) prompt
    emitted = seqTargetRollout (fun ctx _ => greedyTarget ctx) (fun _ => ()) prompt emitted.length := by
  have h := cascade_tree_verify_exact T (fun ctx _ => greedyTarget ctx) (fun _ => ()) prompt
  exact h.2.2

/-- Multi-round Cascaded DFlash-2 rollout executing an arbitrary sequence of trees
    (freely switching between `M16`, `M32_CASCADE_DF2`, `M32_SAM_EXTEND` per round). -/
def cascadeMultiRoundVerify {Tok Tape : Type} [DecidableEq Tok]
    (targetDraw : List Tok → Tape → Tok)
    (u : Nat → Tape)
    (prompt : List Tok) : List (CascadeTree Tok) → List Tok
  | [] => []
  | T :: rest =>
      let blk := cascadeTreeVerify T targetDraw u prompt
      blk ++ cascadeMultiRoundVerify targetDraw u (prompt ++ blk) rest

/-- Multi-round exact rollout sequence equivalence across arbitrary mixed cascade modes
    (`KL = 0` follows immediately as a corollary of identical output distributions). -/
theorem cascade_multi_round_exact {Tok Tape : Type} [DecidableEq Tok]
    (targetDraw : List Tok → Tape → Tok)
    (u : Nat → Tape) :
    ∀ (trees : List (CascadeTree Tok)) (prompt : List Tok),
      let emitted := cascadeMultiRoundVerify targetDraw u prompt trees
      emitted = seqTargetRollout targetDraw u prompt emitted.length
  | [], prompt => by
      simp [cascadeMultiRoundVerify, seqTargetRollout]
  | T :: rest, prompt => by
      dsimp only [cascadeMultiRoundVerify]
      have h1 := cascade_tree_verify_exact T targetDraw u prompt
      have hblk : cascadeTreeVerify T targetDraw u prompt =
          seqTargetRollout targetDraw u prompt (cascadeTreeVerify T targetDraw u prompt).length :=
        h1.2.2
      have htail : cascadeMultiRoundVerify targetDraw u (prompt ++ cascadeTreeVerify T targetDraw u prompt) rest =
          seqTargetRollout targetDraw u (prompt ++ cascadeTreeVerify T targetDraw u prompt)
            (cascadeMultiRoundVerify targetDraw u (prompt ++ cascadeTreeVerify T targetDraw u prompt) rest).length :=
        cascade_multi_round_exact targetDraw u rest
          (prompt ++ cascadeTreeVerify T targetDraw u prompt)
      let blk := cascadeTreeVerify T targetDraw u prompt
      let tail := cascadeMultiRoundVerify targetDraw u (prompt ++ blk) rest
      rw [List.length_append]
      have hstep1 : blk ++ tail =
          seqTargetRollout targetDraw u prompt blk.length ++
          seqTargetRollout targetDraw u (prompt ++ blk) tail.length :=
        (congrArg (fun x => x ++ tail) hblk).trans
          (congrArg (fun y => seqTargetRollout targetDraw u prompt blk.length ++ y) htail)
      have hstep2 :
          seqTargetRollout targetDraw u (prompt ++ blk) tail.length =
          seqTargetRollout targetDraw u (prompt ++ seqTargetRollout targetDraw u prompt blk.length) tail.length :=
        congrArg (fun x => seqTargetRollout targetDraw u (prompt ++ x) tail.length) hblk
      rw [hstep1, hstep2]
      exact seqTargetRollout_append targetDraw u prompt blk.length tail.length

/-- 64-bit ancestor bitmask construction (`mask[0] = 1`,
    `mask[i] = mask[parent[i]] ||| (1 <<< i)`). -/
def ancestorMask {Tok : Type} (T : CascadeTree Tok) (i : Nat) (hi : i < T.size) : UInt64 :=
  if h0 : i = 0 then
    1
  else
    let p := T.parent ⟨i, hi⟩
    have hp : p < i := T.h_strict_parent ⟨i, hi⟩ (Nat.pos_of_ne_zero h0)
    ancestorMask T p (Nat.lt_trans hp hi) ||| ((1 : UInt64) <<< i.toUInt64)
termination_by i

private theorem one_shiftLeft_u64_toNat {i : Nat} (hi : i < 64) :
    ((1 : UInt64) <<< i.toUInt64).toNat = 2 ^ i := by
  rw [UInt64.toNat_shiftLeft, toUInt64_toNat_eq hi, Nat.mod_eq_of_lt hi]
  have h1 : (1 : UInt64).toNat = 1 := by decide
  rw [h1, Nat.shiftLeft_eq, Nat.one_mul]
  exact Nat.mod_eq_of_lt (two_pow_lt_two_pow hi)

private theorem ancestorMask_lt_two_pow {Tok : Type} (T : CascadeTree Tok)
    (i : Nat) (hi : i < T.size) :
    (ancestorMask T i hi).toNat < 2 ^ (i + 1) := by
  unfold ancestorMask
  split
  · rename_i h0
    subst h0
    decide
  · rename_i h0
    dsimp only
    have hp : T.parent ⟨i, hi⟩ < i := T.h_strict_parent ⟨i, hi⟩ (Nat.pos_of_ne_zero h0)
    have ih := ancestorMask_lt_two_pow T (T.parent ⟨i, hi⟩) (Nat.lt_trans hp hi)
    have h_p_le : 2 ^ (T.parent ⟨i, hi⟩ + 1) ≤ 2 ^ (i + 1) := two_pow_le_two_pow (by omega)
    have h_left : (ancestorMask T (T.parent ⟨i, hi⟩) (Nat.lt_trans hp hi)).toNat < 2 ^ (i + 1) :=
      Nat.lt_of_lt_of_le ih h_p_le
    have hi64 : i < 64 := by have := T.h_max32; omega
    have h_right : ((1 : UInt64) <<< i.toUInt64).toNat < 2 ^ (i + 1) := by
      rw [one_shiftLeft_u64_toNat hi64]
      exact two_pow_lt_two_pow (Nat.lt_succ_self i)
    rw [UInt64.toNat_or]
    exact Nat.or_lt_two_pow h_left h_right
termination_by i

private theorem ancestorMask_testBit_iff {Tok : Type} (T : CascadeTree Tok)
    (i : Nat) (hi : i < T.size) :
    ∀ j, (ancestorMask T i hi).toNat.testBit j = true ↔
         (∃ (_hj : j < T.size), IsAncestor T j i) := by
  intro j
  unfold ancestorMask
  split
  · rename_i h0
    subst h0
    constructor
    · intro htb
      have h1 : (1 : UInt64).toNat = 1 := by decide
      rw [h1] at htb
      cases j with
      | zero => exact ⟨hi, IsAncestor.refl 0⟩
      | succ k =>
          have hlt : 1 < 2 ^ (k + 1) := by
            have := two_pow_le_two_pow (show 1 ≤ k + 1 by omega)
            omega
          rw [Nat.testBit_lt_two_pow hlt] at htb
          cases htb
    · rintro ⟨_, hanc⟩
      have hjle : j ≤ 0 := isAncestor_le T hanc
      have hj0 : j = 0 := by omega
      subst hj0
      decide
  · rename_i h0
    dsimp only
    have hp : T.parent ⟨i, hi⟩ < i := T.h_strict_parent ⟨i, hi⟩ (Nat.pos_of_ne_zero h0)
    have hpi : T.parent ⟨i, hi⟩ < T.size := Nat.lt_trans hp hi
    have hi64 : i < 64 := by have := T.h_max32; omega
    rw [UInt64.toNat_or, Nat.testBit_or, one_shiftLeft_u64_toNat hi64]
    have hpow : (2 ^ i).testBit j = decide (j = i) := by
      have hsh : (2 ^ i) = 1 <<< i := by rw [Nat.shiftLeft_eq, Nat.one_mul]
      rw [hsh, Nat.testBit_shiftLeft]
      by_cases hji : j = i
      · subst hji
        simp
      · by_cases hge : i ≤ j
        · have hpos : 0 < j - i := by omega
          have hlt : 1 < 2 ^ (j - i) := by
            have := two_pow_le_two_pow (show 1 ≤ j - i by omega)
            omega
          simp [hji, hge, Nat.testBit_lt_two_pow hlt]
        · simp [hji, hge]
    rw [hpow]
    have ih := ancestorMask_testBit_iff T (T.parent ⟨i, hi⟩) hpi j
    constructor
    · intro h
      rw [Bool.or_eq_true] at h
      rcases h with hparent | hself
      · rcases ih.mp hparent with ⟨hj, hanc⟩
        exact ⟨hj, IsAncestor.step hi (Nat.pos_of_ne_zero h0) hanc⟩
      · have hji : j = i := of_decide_eq_true hself
        subst hji
        exact ⟨hi, IsAncestor.refl j⟩
    · rintro ⟨hj, hanc⟩
      cases hanc with
      | refl =>
          simp
      | step _ _ hancp =>
          rw [Bool.or_eq_true]
          left
          exact ih.mpr ⟨hj, hancp⟩
termination_by i

/-- **Pillar 1 Theorem 2 (`cascade_mask_transitive_and_causal`)**:
    The 64-bit ancestor bitmask (`mask[0] = 1`, `mask[i] = mask[parent[i]] ||| (1 <<< i)`)
    satisfies:
    1. Self is always visible (`bit[i] = 1`).
    2. Root is always visible (`bit[0] = 1`).
    3. Strict causality: no future node `j > i` is visible (`bit[j] = 0`).
    4. Top 32 bits are always zero (`mask >>> 32 = 0`, `mask &&& 0xFFFFFFFF00000000 = 0`,
       and `bit[j] = 0` for all `32 ≤ j < 64`).
    5. Exact ancestor characterization & transitivity: `bit[j] = 1` iff `IsAncestor T j i`,
       and visibility is transitive (`i` sees `j` and `j` sees `k` implies `i` sees `k`). -/
theorem cascade_mask_transitive_and_causal {Tok : Type} (T : CascadeTree Tok)
    (i : Nat) (hi : i < T.size) :
    let m := ancestorMask T i hi
    u64BitSet m i = true ∧
    u64BitSet m 0 = true ∧
    (∀ j : Nat, i < j → j < 64 → u64BitSet m j = false) ∧
    ((m >>> 32) = 0 ∧
     (m &&& (0xFFFFFFFF00000000 : UInt64)) = 0 ∧
     (∀ j : Nat, 32 ≤ j → j < 64 → u64BitSet m j = false)) ∧
    (∀ j : Nat, j < 64 →
      (u64BitSet m j = true ↔ ∃ (_hj : j < T.size), IsAncestor T j i)) ∧
    (∀ (j : Nat) (hj : j < T.size) (k : Nat), k < 64 →
      u64BitSet m j = true →
      u64BitSet (ancestorMask T j hj) k = true →
      u64BitSet m k = true) := by
  dsimp only
  have hi32 : i < 32 := Nat.lt_of_lt_of_le hi T.h_max32
  have hi64 : i < 64 := by omega
  have hlt_pow : (ancestorMask T i hi).toNat < 2 ^ (i + 1) :=
    ancestorMask_lt_two_pow T i hi
  have hlt32 : (ancestorMask T i hi).toNat < 2 ^ 32 :=
    Nat.lt_of_lt_of_le hlt_pow (two_pow_le_two_pow (by omega))
  -- 1. Self visible
  have h_self : u64BitSet (ancestorMask T i hi) i = true := by
    rw [u64BitSet_eq_testBit _ hi64]
    exact (ancestorMask_testBit_iff T i hi i).mpr ⟨hi, IsAncestor.refl i⟩
  -- 2. Root visible
  have h_root : u64BitSet (ancestorMask T i hi) 0 = true := by
    rw [u64BitSet_eq_testBit _ (by decide : 0 < 64)]
    exact (ancestorMask_testBit_iff T i hi 0).mpr ⟨T.h_nonempty, root_isAncestor T i hi⟩
  -- 3. Strict causality
  have h_causal : ∀ j : Nat, i < j → j < 64 → u64BitSet (ancestorMask T i hi) j = false := by
    intro j hij hj64
    rw [u64BitSet_eq_testBit _ hj64]
    exact Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hlt_pow (two_pow_le_two_pow (by omega)))
  -- 4. Top 32 bits zero
  have h_shr32 : (ancestorMask T i hi >>> 32) = 0 := by
    apply UInt64.toNat_inj.mp
    rw [UInt64.toNat_shiftRight]
    have h32 : (32 : UInt64).toNat % 64 = 32 := by decide
    have h0 : (0 : UInt64).toNat = 0 := by decide
    rw [h32, h0, Nat.shiftRight_eq_div_pow]
    exact Nat.div_eq_of_lt hlt32
  have h_and_hi : (ancestorMask T i hi &&& (0xFFFFFFFF00000000 : UInt64)) = 0 := by
    apply UInt64.toNat_inj.mp
    rw [UInt64.toNat_and]
    have h0 : (0 : UInt64).toNat = 0 := by decide
    rw [h0]
    apply Nat.eq_of_testBit_eq
    intro b
    rw [Nat.testBit_and, Nat.zero_testBit]
    by_cases hb : b < 32
    · have hhi_zero : (0xFFFFFFFF00000000 : UInt64).toNat.testBit b = false := by
        have hval : (0xFFFFFFFF00000000 : UInt64).toNat = 0xFFFFFFFF * 2 ^ 32 := by decide
        rw [hval, ← Nat.shiftLeft_eq, Nat.testBit_shiftLeft]
        have hnotge : ¬ (b ≥ 32) := by omega
        simp [hnotge]
      rw [hhi_zero, Bool.and_false]
    · have hge : 32 ≤ b := by omega
      have hm_zero : (ancestorMask T i hi).toNat.testBit b = false :=
        Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hlt32 (two_pow_le_two_pow hge))
      rw [hm_zero, Bool.false_and]
  have h_top32_bits : ∀ j : Nat, 32 ≤ j → j < 64 → u64BitSet (ancestorMask T i hi) j = false := by
    intro j hj32 hj64
    exact h_causal j (by omega) hj64
  -- 5. Exact characterization
  have h_iff : ∀ j : Nat, j < 64 →
      (u64BitSet (ancestorMask T i hi) j = true ↔ ∃ (_hj : j < T.size), IsAncestor T j i) := by
    intro j hj64
    rw [u64BitSet_eq_testBit _ hj64]
    exact ancestorMask_testBit_iff T i hi j
  -- 6. Transitivity
  have h_trans : ∀ (j : Nat) (hj : j < T.size) (k : Nat), k < 64 →
      u64BitSet (ancestorMask T i hi) j = true →
      u64BitSet (ancestorMask T j hj) k = true →
      u64BitSet (ancestorMask T i hi) k = true := by
    intro j hj k hk64 hij hjk
    have hj64 : j < 64 := by have := T.h_max32; omega
    rcases (h_iff j hj64).mp hij with ⟨_, hji⟩
    rw [u64BitSet_eq_testBit _ hk64] at hjk
    rcases (ancestorMask_testBit_iff T j hj k).mp hjk with ⟨hk, hkj⟩
    exact (h_iff k hk64).mpr ⟨hk, isAncestor_trans T hkj hji⟩
  exact ⟨h_self, h_root, h_causal, ⟨h_shr32, h_and_hi, h_top32_bits⟩, h_iff, h_trans⟩


-- ============================================================================
-- Section 2: Pillar 2 — `RadixCoW` Prefix Tree Strict Tier Isolation,
--            Refcount Eviction Safety & SWA-2048 Checkpoint Exact Resume
-- ============================================================================

/-- Serving tier discriminator in Wave 5 RadixCoW prefix cache. -/
inductive ServiceTier where
  | Lossless8085     -- `:8085` strict 0.0 KL lossless tier
  | Superluminal8086 -- `:8086` OrbitalQSA + NoPeGist superluminal tier
  deriving Repr, DecidableEq

/-- Distinct 64-bit domain-separation tier IDs (`tier_id_lossless ≠ tier_id_superluminal`). -/
def TIER_ID_LOSSLESS : UInt64     := 0x0000000000008085
def TIER_ID_SUPERLUMINAL : UInt64 := 0x0000000000008086

def serviceTierId : ServiceTier → UInt64
  | .Lossless8085     => TIER_ID_LOSSLESS
  | .Superluminal8086 => TIER_ID_SUPERLUMINAL

theorem tier_ids_distinct : TIER_ID_LOSSLESS ≠ TIER_ID_SUPERLUMINAL := by decide

/-- Tier-scoped rolling chain hash: seeds from `seedFn tid` and chains every
    token/block across the prefix via `stepFn`. -/
def rollingChainHash {Tok Hash : Type}
    (seedFn : UInt64 → Hash)
    (stepFn : Hash → Tok → Hash)
    (tid : UInt64) (toks : List Tok) : Hash :=
  toks.foldl stepFn (seedFn tid)

theorem rollingChainHash_nil {Tok Hash : Type}
    (seedFn : UInt64 → Hash) (stepFn : Hash → Tok → Hash) (tid : UInt64) :
    rollingChainHash seedFn stepFn tid [] = seedFn tid := rfl

theorem rollingChainHash_snoc {Tok Hash : Type}
    (seedFn : UInt64 → Hash) (stepFn : Hash → Tok → Hash)
    (tid : UInt64) (init : List Tok) (last : Tok) :
    rollingChainHash seedFn stepFn tid (init ++ [last]) =
      stepFn (rollingChainHash seedFn stepFn tid init) last := by
  simp [rollingChainHash, List.foldl_append]

/-- Idealized collision-free / injective hash-oracle abstraction for the rolling
    chain hash. `stepInj` models an idealized injective transition function
    (abstracting cryptographic collision resistance of the runtime 64-bit hash —
    it does NOT claim that fixed-width 64-bit hashes are mathematically injective
    over unbounded token sequences). -/
structure DomainSeparatedHash (Tok Hash : Type)
    (seedFn : UInt64 → Hash) (stepFn : Hash → Tok → Hash) : Prop where
  seedInj          : ∀ t1 t2, seedFn t1 = seedFn t2 → t1 = t2
  stepInj          : ∀ h1 x1 h2 x2, stepFn h1 x1 = stepFn h2 x2 → h1 = h2 ∧ x1 = x2
  seedStepDisjoint : ∀ tid h x, seedFn tid ≠ stepFn h x

private theorem radix_chain_hash_injective_aux {Tok Hash : Type}
    (seedFn : UInt64 → Hash) (stepFn : Hash → Tok → Hash)
    (hdom : DomainSeparatedHash Tok Hash seedFn stepFn) :
    ∀ (n : Nat) (p1 p2 : List Tok) (t1 t2 : UInt64),
      p1.length = n →
      rollingChainHash seedFn stepFn t1 p1 = rollingChainHash seedFn stepFn t2 p2 →
      t1 = t2 ∧ p1 = p2
  | 0, [], p2, t1, t2, _, heq => by
      cases p2 with
      | nil =>
          simp only [rollingChainHash_nil] at heq
          exact ⟨hdom.seedInj t1 t2 heq, rfl⟩
      | cons y ys =>
          rcases list_snoc_decomp (y :: ys) (by simp) with ⟨init2, last2, hdecomp⟩
          rw [hdecomp, rollingChainHash_nil, rollingChainHash_snoc] at heq
          exact absurd heq (hdom.seedStepDisjoint t1 _ last2)
  | 0, _ :: _, _, _, _, hlen, _ => by simp at hlen
  | n + 1, p1, p2, t1, t2, hlen, heq => by
      have hne1 : p1 ≠ [] := by intro h; subst h; simp at hlen
      rcases list_snoc_decomp p1 hne1 with ⟨init1, last1, hdecomp1⟩
      subst hdecomp1
      have hlen1 : init1.length = n := by
        simp only [List.length_append, List.length_singleton] at hlen
        omega
      cases p2 with
      | nil =>
          rw [rollingChainHash_snoc, rollingChainHash_nil] at heq
          exact absurd heq.symm (hdom.seedStepDisjoint t2 _ last1)
      | cons y ys =>
          rcases list_snoc_decomp (y :: ys) (by simp) with ⟨init2, last2, hdecomp2⟩
          rw [hdecomp2, rollingChainHash_snoc, rollingChainHash_snoc] at heq
          rcases hdom.stepInj _ last1 _ last2 heq with ⟨hh, hl⟩
          rcases radix_chain_hash_injective_aux seedFn stepFn hdom n init1 init2 t1 t2 hlen1 hh with ⟨ht, hi⟩
          subst ht
          subst hi
          subst hl
          exact ⟨rfl, hdecomp2.symm⟩

/-- Full injectivity of domain-separated tier-scoped rolling chain hashes. -/
theorem radix_chain_hash_injective {Tok Hash : Type}
    (seedFn : UInt64 → Hash) (stepFn : Hash → Tok → Hash)
    (hdom : DomainSeparatedHash Tok Hash seedFn stepFn)
    (t1 t2 : UInt64) (p1 p2 : List Tok)
    (heq : rollingChainHash seedFn stepFn t1 p1 = rollingChainHash seedFn stepFn t2 p2) :
    t1 = t2 ∧ p1 = p2 :=
  radix_chain_hash_injective_aux seedFn stepFn hdom p1.length p1 p2 t1 t2 rfl heq

/-- Lookup a tier-scoped rolling hash key inside a RadixCoW entry table. -/
def radixLookup {Hash Val : Type} [DecidableEq Hash]
    (table : List (Hash × Val)) (key : Hash) : Option Val :=
  match table with
  | [] => none
  | (k, v) :: rest => if k = key then some v else radixLookup rest key

theorem radixLookup_none_of_all_ne {Hash Val : Type} [DecidableEq Hash]
    (table : List (Hash × Val)) (key : Hash)
    (h_ne : ∀ entry ∈ table, entry.1 ≠ key) :
    radixLookup table key = none := by
  induction table with
  | nil => rfl
  | cons hd tl ih =>
      rcases hd with ⟨k, v⟩
      have hkne : k ≠ key := h_ne (k, v) (List.Mem.head tl)
      simp only [radixLookup, hkne, ↓reduceIte]
      exact ih (fun e he => h_ne e (List.Mem.tail (k, v) he))

/-- **Pillar 2 Theorem 1 (`radix_tier_isolation`)**:
    Under the idealized collision-free/injective hash-oracle model (`DomainSeparatedHash`,
    abstracting cryptographic collision resistance of the runtime 64-bit hash) with
    distinct tier tags (`TIER_ID_LOSSLESS ≠ TIER_ID_SUPERLUMINAL`), NO `:8086`
    Superluminal prefix key equals a `:8085` Lossless prefix key, and looking up any
    `:8085` Lossless key in a table containing `:8086` Superluminal entries returns `none`. -/
theorem radix_tier_isolation {Tok Hash Val : Type} [DecidableEq Hash]
    (seedFn : UInt64 → Hash) (stepFn : Hash → Tok → Hash)
    (hdom : DomainSeparatedHash Tok Hash seedFn stepFn)
    (pLossless pSuper : List Tok)
    (superTable : List (Hash × Val))
    (h_super_only : ∀ e ∈ superTable, ∃ p, e.1 = rollingChainHash seedFn stepFn TIER_ID_SUPERLUMINAL p) :
    rollingChainHash seedFn stepFn TIER_ID_SUPERLUMINAL pSuper ≠
      rollingChainHash seedFn stepFn TIER_ID_LOSSLESS pLossless ∧
    radixLookup superTable (rollingChainHash seedFn stepFn TIER_ID_LOSSLESS pLossless) = none := by
  have hneq : ∀ pS pL,
      rollingChainHash seedFn stepFn TIER_ID_SUPERLUMINAL pS ≠
      rollingChainHash seedFn stepFn TIER_ID_LOSSLESS pL := by
    intro pS pL heq
    have ⟨ht, _⟩ := radix_chain_hash_injective seedFn stepFn hdom
      TIER_ID_SUPERLUMINAL TIER_ID_LOSSLESS pS pL heq
    exact tier_ids_distinct ht.symm
  refine ⟨hneq pSuper pLossless, ?_⟩
  apply radixLookup_none_of_all_ne
  intro e he
  rcases h_super_only e he with ⟨pS, hkey⟩
  rw [hkey]
  exact hneq pS pLossless

-- --- RadixCoW Refcount Eviction Safety (Zero Use-After-Free) ---

/-- Node in the RadixCoW prefix tree owning physical VMM KV block `physBlock`. -/
structure RadixNode where
  physBlock : Nat
  refCount  : Nat
  isLeaf    : Bool
  deriving Repr, DecidableEq

/-- RadixCoW prefix tree state tracking resident nodes and active pinned ancestor paths. -/
structure RadixCoWState where
  nodes       : Nat → Option RadixNode
  pinnedPaths : List (List Nat)

/-- Whether node `nid` belongs to at least one actively pinned session path. -/
def IsActivelyPinned (st : RadixCoWState) (nid : Nat) : Prop :=
  ∃ path ∈ st.pinnedPaths, nid ∈ path

/-- Whether physical VMM block `blk` is referenced by an actively pinned node. -/
def IsActivePhysBlock (st : RadixCoWState) (blk : Nat) : Prop :=
  ∃ nid node, IsActivelyPinned st nid ∧ st.nodes nid = some node ∧ node.physBlock = blk

/-- Core refcount invariant: every node along every actively pinned path is resident
    in the tree with `refCount ≥ 1`. -/
def RefCountInvariant (st : RadixCoWState) : Prop :=
  ∀ path ∈ st.pinnedPaths, ∀ nid ∈ path,
    ∃ node, st.nodes nid = some node ∧ 1 ≤ node.refCount

/-- Unique physical VMM block ownership across distinct resident RadixCoW nodes. -/
def UniquePhysBlocks (st : RadixCoWState) : Prop :=
  ∀ id1 id2 n1 n2,
    st.nodes id1 = some n1 →
    st.nodes id2 = some n2 →
    n1.physBlock = n2.physBlock →
    id1 = id2

/-- Increment `refCount` by 1 for every resident node along pinned ancestor path `path`. -/
def pinPathNodes (nodes : Nat → Option RadixNode) (path : List Nat) : Nat → Option RadixNode :=
  fun nid =>
    match nodes nid with
    | none => none
    | some nd =>
        if nid ∈ path then some { nd with refCount := nd.refCount + 1 }
        else some nd

/-- Pin an active session path `path` (all nodes along `path` resident in `st`). -/
def pinPath (st : RadixCoWState) (path : List Nat) : RadixCoWState :=
  { nodes := pinPathNodes st.nodes path
    pinnedPaths := path :: st.pinnedPaths }

/-- Pinning a resident ancestor path establishes `refCount ≥ 1` on every node in `path`
    while preserving `RefCountInvariant` and `UniquePhysBlocks` for all active sessions. -/
theorem pinPath_preserves_invariants (st : RadixCoWState) (path : List Nat)
    (h_res : ∀ nid ∈ path, ∃ nd, st.nodes nid = some nd)
    (h_ref : RefCountInvariant st)
    (h_uniq : UniquePhysBlocks st) :
    RefCountInvariant (pinPath st path) ∧ UniquePhysBlocks (pinPath st path) := by
  constructor
  · intro p hp nid hnid
    rcases List.mem_cons.mp hp with rfl | hp_old
    · rcases h_res nid hnid with ⟨nd, hnd⟩
      refine ⟨{ nd with refCount := nd.refCount + 1 }, ?_, Nat.succ_le_succ (Nat.zero_le _)⟩
      simp [pinPath, pinPathNodes, hnd, hnid]
    · rcases h_ref p hp_old nid hnid with ⟨nd, hnd, hrc⟩
      by_cases hmem : nid ∈ path
      · refine ⟨{ nd with refCount := nd.refCount + 1 }, ?_, Nat.succ_le_succ (Nat.zero_le _)⟩
        simp [pinPath, pinPathNodes, hnd, hmem]
      · refine ⟨nd, ?_, hrc⟩
        simp [pinPath, pinPathNodes, hnd, hmem]
  · intro id1 id2 n1 n2 h1 h2 hblk
    simp only [pinPath, pinPathNodes] at h1 h2
    cases hn1 : st.nodes id1 with
    | none => rw [hn1] at h1; cases h1
    | some orig1 =>
        cases hn2 : st.nodes id2 with
        | none => rw [hn2] at h2; cases h2
        | some orig2 =>
            rw [hn1] at h1
            rw [hn2] at h2
            have hp1 : n1.physBlock = orig1.physBlock := by
              by_cases hm1 : id1 ∈ path
              · simp only [hm1, ↓reduceIte] at h1
                cases h1
                rfl
              · simp only [hm1, ↓reduceIte] at h1
                cases h1
                rfl
            have hp2 : n2.physBlock = orig2.physBlock := by
              by_cases hm2 : id2 ∈ path
              · simp only [hm2, ↓reduceIte] at h2
                cases h2
                rfl
              · simp only [hm2, ↓reduceIte] at h2
                cases h2
                rfl
            exact h_uniq id1 id2 orig1 orig2 hn1 hn2 (by rw [← hp1, ← hp2, hblk])

/-- Eviction eligibility: only resident leaves with `refCount = 0` may be evicted. -/
def Evictable (st : RadixCoWState) (nid : Nat) : Prop :=
  ∃ node, st.nodes nid = some node ∧ node.isLeaf = true ∧ node.refCount = 0

/-- Evict node `evictId` from the RadixCoW node table (freeing its physical VMM block). -/
def evictLeaf (st : RadixCoWState) (evictId : Nat) : RadixCoWState :=
  { st with nodes := fun nid => if nid = evictId then none else st.nodes nid }

/-- **Pillar 2 Theorem 2 (`radix_cow_eviction_safety`)**:
    When every actively pinned path increments ancestor `refCount ≥ 1` and eviction
    only selects leaves with `refCount = 0`:
    1. No actively pinned node is ever evictable.
    2. For any valid evictable leaf `evictId` owning physical VMM block `freedBlk`,
       `freedBlk` is NOT actively pinned by any session (zero use-after-free!).
    3. After `evictLeaf st evictId`, every actively pinned node remains resident with
       its exact physical VMM block and `refCount ≥ 1` intact.
    4. Both `RefCountInvariant` and `UniquePhysBlocks` are inductively preserved. -/
theorem radix_cow_eviction_safety (st : RadixCoWState)
    (h_ref : RefCountInvariant st)
    (h_uniq : UniquePhysBlocks st)
    (evictId : Nat)
    (evictNode : RadixNode)
    (h_evict : st.nodes evictId = some evictNode ∧
               evictNode.isLeaf = true ∧
               evictNode.refCount = 0) :
    (∀ nid, IsActivelyPinned st nid → ¬ Evictable st nid) ∧
    ¬ IsActivePhysBlock st evictNode.physBlock ∧
    (∀ nid node, IsActivelyPinned st nid → st.nodes nid = some node →
      (evictLeaf st evictId).nodes nid = some node ∧ 1 ≤ node.refCount) ∧
    RefCountInvariant (evictLeaf st evictId) ∧
    UniquePhysBlocks (evictLeaf st evictId) := by
  have h_not_evict : ∀ nid, IsActivelyPinned st nid → ¬ Evictable st nid := by
    intro nid ⟨path, hpath, hmem⟩ ⟨nd, hnd, _, hrc0⟩
    rcases h_ref path hpath nid hmem with ⟨nd', hnd', hrc1⟩
    rw [hnd] at hnd'
    cases hnd'
    omega
  have h_evict_not_pinned : ¬ IsActivelyPinned st evictId := by
    intro hpin
    exact h_not_evict evictId hpin ⟨evictNode, h_evict⟩
  have h_blk_disjoint : ¬ IsActivePhysBlock st evictNode.physBlock := by
    rintro ⟨nid, nd, hpin, hnd, hblk⟩
    have hid : nid = evictId := h_uniq nid evictId nd evictNode hnd h_evict.1 hblk
    subst hid
    exact h_evict_not_pinned hpin
  have h_preserved : ∀ nid node, IsActivelyPinned st nid → st.nodes nid = some node →
      (evictLeaf st evictId).nodes nid = some node ∧ 1 ≤ node.refCount := by
    intro nid node hpin hnd
    have hne : nid ≠ evictId := by
      intro heq
      subst heq
      exact h_evict_not_pinned hpin
    rcases hpin with ⟨path, hpath, hmem⟩
    rcases h_ref path hpath nid hmem with ⟨nd', hnd', hrc1⟩
    rw [hnd] at hnd'
    cases hnd'
    exact ⟨by simp [evictLeaf, hne, hnd], hrc1⟩
  have h_ref_post : RefCountInvariant (evictLeaf st evictId) := by
    intro path hpath nid hmem
    rcases h_ref path hpath nid hmem with ⟨nd, hnd, hrc1⟩
    have hpres := h_preserved nid nd ⟨path, hpath, hmem⟩ hnd
    exact ⟨nd, hpres.1, hpres.2⟩
  have h_uniq_post : UniquePhysBlocks (evictLeaf st evictId) := by
    intro id1 id2 n1 n2 h1 h2 hblk
    simp only [evictLeaf] at h1 h2
    split at h1
    · cases h1
    · split at h2
      · cases h2
      · exact h_uniq id1 id2 n1 n2 h1 h2 hblk
  exact ⟨h_not_evict, h_blk_disjoint, h_preserved, h_ref_post, h_uniq_post⟩

-- --- SWA-2048 Checkpoint Exact Resume ---

/-- Sliding-Window Attention window size (`2048` tokens) in Muse Glimmer 1.5. -/
def SWA_WINDOW : Nat := 2048

/-- SWA-2048 ring buffer storing `(tokenPos, token)` at slot `tokenPos % 2048`. -/
abbrev SwaRing (Tok : Type) := Fin SWA_WINDOW → Option (Nat × Tok)

/-- Ring validity at checkpoint position `c`: every token in `[max(0, c - 2048), c)`
    is stored verbatim at slot `p % 2048`. -/
def SwaRingValid {Tok : Type} (toks : Nat → Tok) (c : Nat) (ring : SwaRing Tok) : Prop :=
  ∀ p : Nat, c - SWA_WINDOW ≤ p → p < c →
    ring ⟨p % SWA_WINDOW, Nat.mod_lt p (by decide)⟩ = some (p, toks p)

/-- Zero ring-slot collision inside any SWA-2048 window `[c - 2048, c)`. -/
theorem swa_ring_slot_injective {c p1 p2 : Nat}
    (h1lo : c - SWA_WINDOW ≤ p1) (h1hi : p1 < c)
    (h2lo : c - SWA_WINDOW ≤ p2) (h2hi : p2 < c)
    (hmod : p1 % SWA_WINDOW = p2 % SWA_WINDOW) :
    p1 = p2 := by
  unfold SWA_WINDOW at *
  have hd1 : 2048 * (p1 / 2048) + p1 % 2048 = p1 := Nat.div_add_mod p1 2048
  have hd2 : 2048 * (p2 / 2048) + p2 % 2048 = p2 := Nat.div_add_mod p2 2048
  omega

/-- Single-token push updating the SWA-2048 ring at position `t`. -/
def swaRingPush {Tok : Type} (ring : SwaRing Tok) (t : Nat) (tok : Tok) : SwaRing Tok :=
  fun slot =>
    if slot.val = t % SWA_WINDOW then some (t, tok) else ring slot

/-- Advancing the SWA-2048 ring by one token preserves exact window validity
    across arbitrarily long streams (0 to 4M+ tokens). -/
theorem swa_ring_push_preserves {Tok : Type} (toks : Nat → Tok) (t : Nat) (ring : SwaRing Tok)
    (hval : SwaRingValid toks t ring) :
    SwaRingValid toks (t + 1) (swaRingPush ring t (toks t)) := by
  intro p hlo hhi
  unfold swaRingPush
  by_cases hpt : p = t
  · subst hpt
    simp
  · have hplt : p < t := by omega
    have hplo : t - SWA_WINDOW ≤ p := by omega
    have hne : p % SWA_WINDOW ≠ t % SWA_WINDOW := by
      intro hmod
      unfold SWA_WINDOW at hlo hmod
      have hd1 : 2048 * (p / 2048) + p % 2048 = p := Nat.div_add_mod p 2048
      have hd2 : 2048 * (t / 2048) + t % 2048 = t := Nat.div_add_mod t 2048
      omega
    simp only [hne, ↓reduceIte]
    exact hval p hplo hplt

/-- Snap prefix hit `L` down to the nearest (greatest) saved SWA checkpoint `c ≤ L`. -/
def snapCheckpoint : List Nat → Nat → Nat
  | [], _ => 0
  | c :: rest, L =>
      let best := snapCheckpoint rest L
      if c ≤ L ∧ best ≤ c then c else best

theorem snapCheckpoint_le (ckpts : List Nat) (L : Nat) :
    snapCheckpoint ckpts L ≤ L := by
  induction ckpts with
  | nil => exact Nat.zero_le L
  | cons c rest ih =>
      unfold snapCheckpoint
      dsimp only
      split
      · rename_i h
        exact h.1
      · exact ih

theorem snapCheckpoint_greatest (ckpts : List Nat) (L : Nat) :
    ∀ c ∈ ckpts, c ≤ L → c ≤ snapCheckpoint ckpts L := by
  induction ckpts with
  | nil => intro c hc; cases hc
  | cons hd tl ih =>
      intro c hc hcL
      unfold snapCheckpoint
      dsimp only
      rcases List.mem_cons.mp hc with rfl | htl
      · split
        · exact Nat.le_refl c
        · rename_i hnot
          omega
      · have hbest := ih c htl hcL
        split
        · rename_i hcond
          omega
        · exact hbest

private theorem snapCheckpoint_eq_zero_of_none (ckpts : List Nat) (L : Nat)
    (h_none : ¬ ∃ c ∈ ckpts, c ≤ L) :
    snapCheckpoint ckpts L = 0 := by
  induction ckpts with
  | nil => rfl
  | cons x xs ih =>
      unfold snapCheckpoint
      dsimp only
      have hnx : ¬ (x ≤ L) := fun hx => h_none ⟨x, List.Mem.head xs, hx⟩
      have hxs : ¬ ∃ y ∈ xs, y ≤ L := fun ⟨y, hy, hyL⟩ => h_none ⟨y, List.Mem.tail x hy, hyL⟩
      simp [hnx, ih hxs]

theorem snapCheckpoint_mem (ckpts : List Nat) (L : Nat)
    (h_has : ∃ c ∈ ckpts, c ≤ L) :
    snapCheckpoint ckpts L ∈ ckpts := by
  induction ckpts with
  | nil =>
      rcases h_has with ⟨_, hc, _⟩
      cases hc
  | cons hd tl ih =>
      unfold snapCheckpoint
      dsimp only
      split
      · exact List.Mem.head tl
      · rename_i hnot
        by_cases htl : ∃ c ∈ tl, c ≤ L
        · exact List.Mem.tail hd (ih htl)
        · exfalso
          rcases h_has with ⟨c, hc, hcL⟩
          rcases List.mem_cons.mp hc with rfl | hct
          · have hzero : snapCheckpoint tl L = 0 := snapCheckpoint_eq_zero_of_none tl L htl
            omega
          · exact htl ⟨c, hct, hcL⟩

/-- **Pillar 2 Theorem 3 (`swa_checkpoint_exact_resume`)**:
    Snapping prefix hit `L` down to the nearest saved SWA-2048 checkpoint `L_ckpt ≤ L`
    (with at least one saved checkpoint `≤ L`, e.g., checkpoint `0`) guarantees:
    1. `L_ckpt ≤ L` and `L_ckpt` is the greatest saved checkpoint `≤ L`.
    2. Every token `p` in `[max(0, L_ckpt - 2048), L_ckpt)` (both in `Nat` and `Int`)
       is present verbatim in the restored SWA-2048 ring buffer at slot `p % 2048`. -/
theorem swa_checkpoint_exact_resume {Tok : Type}
    (toks : Nat → Tok)
    (ckpts : List Nat)
    (ckptRing : Nat → SwaRing Tok)
    (h_saved_valid : ∀ c ∈ ckpts, SwaRingValid toks c (ckptRing c))
    (L : Nat)
    (h_has_ckpt : ∃ c ∈ ckpts, c ≤ L) :
    let L_ckpt := snapCheckpoint ckpts L
    let restored := ckptRing L_ckpt
    L_ckpt ≤ L ∧
    L_ckpt ∈ ckpts ∧
    (∀ c ∈ ckpts, c ≤ L → c ≤ L_ckpt) ∧
    (∀ p : Nat,
      max (0 : Int) ((L_ckpt : Int) - (SWA_WINDOW : Int)) ≤ (p : Int) →
      (p : Int) < (L_ckpt : Int) →
      restored ⟨p % SWA_WINDOW, Nat.mod_lt p (by decide)⟩ = some (p, toks p)) := by
  dsimp only
  have hle : snapCheckpoint ckpts L ≤ L := snapCheckpoint_le ckpts L
  have hmem : snapCheckpoint ckpts L ∈ ckpts := snapCheckpoint_mem ckpts L h_has_ckpt
  have hgreat : ∀ c ∈ ckpts, c ≤ L → c ≤ snapCheckpoint ckpts L :=
    snapCheckpoint_greatest ckpts L
  refine ⟨hle, hmem, hgreat, ?_⟩
  intro p hlo hhi
  have hlo_nat : snapCheckpoint ckpts L - SWA_WINDOW ≤ p := by omega
  have hhi_nat : p < snapCheckpoint ckpts L := by omega
  exact h_saved_valid (snapCheckpoint ckpts L) hmem p hlo_nat hhi_nat


-- ============================================================================
-- Section 3: Pillar 3 — `OrbitalQSA` 3-Level `4M` Bounds Safety,
--            Monotonic Recall & `:8085` Fail-Closed Isolation
-- ============================================================================

/-- Exact Wave 5 OrbitalQSA constants matching `zig/src/glimmer_orbital_qsa.zig`. -/
def ORBITAL_TIER_MAGIC : UInt32 := 0x4F524253
def QSA_BLK_SIZE : Nat          := 32
def ORBITAL_MAX_FORCED : Nat    := 128
def MAX_4M_TOKENS : Nat         := 4194304
def MAX_4M_L1_BLOCKS : Nat      := 131072

/-- Clamp candidate L1 block indices into `[0, n_l1_blks)` (empty when `n_l1_blks = 0`). -/
def clampL1Blocks (bs : List Nat) (n_l1_blks : Nat) : List Nat :=
  match n_l1_blks with
  | 0 => []
  | k + 1 => bs.map (fun b => min b k)

theorem clampL1Blocks_lt (bs : List Nat) (n_l1_blks : Nat) :
    ∀ b ∈ clampL1Blocks bs n_l1_blks, b < n_l1_blks := by
  cases n_l1_blks with
  | zero =>
      intro b hb
      cases hb
  | succ k =>
      intro b hb
      simp only [clampL1Blocks, List.mem_map] at hb
      rcases hb with ⟨x, _, rfl⟩
      omega

theorem clampL1Blocks_id_of_lt (bs : List Nat) (n_l1_blks : Nat)
    (h_in : ∀ b ∈ bs, b < n_l1_blks) :
    clampL1Blocks bs n_l1_blks = bs := by
  cases n_l1_blks with
  | zero =>
      cases bs with
      | nil => rfl
      | cons x _ =>
          have := h_in x (List.Mem.head _)
          omega
  | succ k =>
      induction bs with
      | nil => rfl
      | cons x xs ih =>
          have hx : x < k + 1 := h_in x (List.Mem.head xs)
          have hmin : min x k = x := by omega
          simp only [clampL1Blocks, List.map_cons, hmin]
          congr 1
          exact ih (fun b hb => h_in b (List.Mem.tail x hb))

/-- Order-preserving deduplication keeping the first occurrence of each block index. -/
def dedupKeepFirstAux : List Nat → List Nat → List Nat
  | _, [] => []
  | seen, x :: xs =>
      if x ∈ seen then dedupKeepFirstAux seen xs
      else x :: dedupKeepFirstAux (x :: seen) xs

def dedupKeepFirst (l : List Nat) : List Nat :=
  dedupKeepFirstAux [] l

theorem mem_dedupKeepFirstAux (seen l : List Nat) (a : Nat) :
    a ∈ dedupKeepFirstAux seen l ↔ a ∈ l ∧ a ∉ seen := by
  induction l generalizing seen with
  | nil => simp [dedupKeepFirstAux]
  | cons x xs ih =>
      unfold dedupKeepFirstAux
      by_cases hxs : x ∈ seen
      · simp only [hxs, ↓reduceIte, ih seen]
        constructor
        · rintro ⟨ha, hna⟩
          exact ⟨List.Mem.tail x ha, hna⟩
        · rintro ⟨ha, hna⟩
          rcases List.mem_cons.mp ha with rfl | htl
          · exact absurd hxs hna
          · exact ⟨htl, hna⟩
      · simp only [hxs, ↓reduceIte, List.mem_cons, ih (x :: seen)]
        constructor
        · rintro (rfl | ⟨ha, hna⟩)
          · exact ⟨Or.inl rfl, hxs⟩
          · exact ⟨Or.inr ha, fun hs => hna (Or.inr hs)⟩
        · rintro ⟨rfl | htl, hna⟩
          · exact Or.inl rfl
          · by_cases hax : a = x
            · exact Or.inl hax
            · exact Or.inr ⟨htl, by simp [hax, hna]⟩

theorem nodup_dedupKeepFirstAux (seen l : List Nat) :
    (dedupKeepFirstAux seen l).Nodup := by
  induction l generalizing seen with
  | nil => exact List.nodup_nil
  | cons x xs ih =>
      unfold dedupKeepFirstAux
      by_cases hxs : x ∈ seen
      · simp only [hxs, ↓reduceIte]
        exact ih seen
      · simp only [hxs, ↓reduceIte]
        rw [List.nodup_cons]
        refine ⟨?_, ih (x :: seen)⟩
        intro hmem
        have h := (mem_dedupKeepFirstAux (x :: seen) xs x).mp hmem
        exact h.2 (List.Mem.head seen)

theorem dedupKeepFirstAux_append (seen l1 l2 : List Nat) :
    ∃ seen',
      (∀ x, x ∈ seen' ↔ x ∈ l1 ∨ x ∈ seen) ∧
      dedupKeepFirstAux seen (l1 ++ l2) =
        dedupKeepFirstAux seen l1 ++ dedupKeepFirstAux seen' l2 := by
  induction l1 generalizing seen with
  | nil =>
      exact ⟨seen, by simp, rfl⟩
  | cons x xs ih =>
      simp only [List.cons_append, dedupKeepFirstAux]
      by_cases hxs : x ∈ seen
      · simp only [hxs, ↓reduceIte]
        rcases ih seen with ⟨seen', hmem, heq⟩
        refine ⟨seen', ?_, heq⟩
        intro y
        rw [hmem]
        constructor
        · rintro (hy | hy)
          · exact Or.inl (List.Mem.tail x hy)
          · exact Or.inr hy
        · rintro (hy | hy)
          · rcases List.mem_cons.mp hy with rfl | htl
            · exact Or.inr hxs
            · exact Or.inl htl
          · exact Or.inr hy
      · simp only [hxs, ↓reduceIte]
        rcases ih (x :: seen) with ⟨seen', hmem, heq⟩
        refine ⟨seen', ?_, by simp [heq]⟩
        intro y
        rw [hmem, List.mem_cons, List.mem_cons]
        constructor
        · rintro (hy | (rfl | hy))
          · exact Or.inl (Or.inr hy)
          · exact Or.inl (Or.inl rfl)
          · exact Or.inr hy
        · rintro ((rfl | hy) | hy)
          · exact Or.inr (Or.inl rfl)
          · exact Or.inl hy
          · exact Or.inr (Or.inr hy)

theorem dedupKeepFirstAux_eq_self_of_nodup (seen l : List Nat)
    (hnd : l.Nodup) (hdisj : ∀ x ∈ l, x ∉ seen) :
    dedupKeepFirstAux seen l = l := by
  induction l generalizing seen with
  | nil => rfl
  | cons x xs ih =>
      rw [List.nodup_cons] at hnd
      have hx : x ∉ seen := hdisj x (List.Mem.head xs)
      simp only [dedupKeepFirstAux, hx, ↓reduceIte]
      congr 1
      apply ih (x :: seen) hnd.2
      intro y hy hmem
      rcases List.mem_cons.mp hmem with rfl | hs
      · exact hnd.1 hy
      · exact hdisj y (List.Mem.tail x hy) hs

theorem dedupKeepFirst_eq_self_of_nodup (l : List Nat) (hnd : l.Nodup) :
    dedupKeepFirst l = l :=
  dedupKeepFirstAux_eq_self_of_nodup [] l hnd (by simp)

/-- Full Wave 5 OrbitalQSA L1 block union pipeline:
    clamp both `qsa` and `forced` to `< n_l1_blks`, deduplicate preserving `qsa`
    first then newly injected `forced` blocks, and cap cardinality at `max_total_sel`. -/
def orbitalUnionClamped (qsa forced : List Nat) (n_l1_blks max_total_sel : Nat) : List Nat :=
  (dedupKeepFirst (clampL1Blocks qsa n_l1_blks ++ clampL1Blocks forced n_l1_blks)).take max_total_sel

/-- **Pillar 3 Theorem 1 (`qsa4m_orbital_union_bounds`)**:
    Clamping, deduplicating, and capping at `max_total_sel` yields an output list
    that is strictly in-bounds (`∀ b ∈ out, b < n_l1_blks`), duplicate-free
    (`out.Nodup`), and cardinality-bounded (`out.length ≤ max_total_sel`).
    Furthermore, the 4M-context L1 block count `131072 = 4194304 / 32` fits cleanly
    in `uint32_t` (`131072 < 2^32`) and strictly exceeds `uint16_t` (`2^16 ≤ 131072`). -/
theorem qsa4m_orbital_union_bounds (qsa forced : List Nat)
    (n_l1_blks max_total_sel : Nat) :
    let out := orbitalUnionClamped qsa forced n_l1_blks max_total_sel
    (∀ b ∈ out, b < n_l1_blks) ∧
    out.Nodup ∧
    out.length ≤ max_total_sel ∧
    (MAX_4M_TOKENS / QSA_BLK_SIZE = MAX_4M_L1_BLOCKS ∧
     MAX_4M_L1_BLOCKS < 2 ^ 32 ∧
     2 ^ 16 ≤ MAX_4M_L1_BLOCKS) := by
  dsimp only [orbitalUnionClamped]
  let raw := clampL1Blocks qsa n_l1_blks ++ clampL1Blocks forced n_l1_blks
  let deduped := dedupKeepFirst raw
  -- 1. Strictly in-bounds
  have h_bounds : ∀ b ∈ deduped.take max_total_sel, b < n_l1_blks := by
    intro b hb
    have hmem_d : b ∈ deduped := List.mem_of_mem_take hb
    have hmem_r : b ∈ raw := ((mem_dedupKeepFirstAux [] raw b).mp hmem_d).1
    rcases List.mem_append.mp hmem_r with hq | hf
    · exact clampL1Blocks_lt qsa n_l1_blks b hq
    · exact clampL1Blocks_lt forced n_l1_blks b hf
  -- 2. Duplicate-free
  have h_nodup : (deduped.take max_total_sel).Nodup :=
    List.Nodup.sublist (List.take_sublist max_total_sel deduped)
      (nodup_dedupKeepFirstAux [] raw)
  -- 3. Cardinality bounded
  have h_len : (deduped.take max_total_sel).length ≤ max_total_sel := by
    rw [List.length_take]
    exact Nat.min_le_left max_total_sel deduped.length
  -- 4. 4M uint32_t vs uint16_t arithmetic certificate
  have h_u32 : MAX_4M_TOKENS / QSA_BLK_SIZE = MAX_4M_L1_BLOCKS ∧
               MAX_4M_L1_BLOCKS < 2 ^ 32 ∧
               2 ^ 16 ≤ MAX_4M_L1_BLOCKS := by
    decide
  exact ⟨h_bounds, h_nodup, h_len, h_u32⟩

/-- Total captured attention mass over a list of L1 blocks under any non-negative
    per-block attention weight function `w : Nat → Nat`. -/
def attentionMass (w : Nat → Nat) : List Nat → Nat
  | [] => 0
  | b :: rest => w b + attentionMass w rest

theorem attentionMass_append (w : Nat → Nat) (l1 l2 : List Nat) :
    attentionMass w (l1 ++ l2) = attentionMass w l1 + attentionMass w l2 := by
  induction l1 with
  | nil => simp [attentionMass]
  | cons x xs ih =>
      simp only [List.cons_append, attentionMass, ih]
      omega

theorem attentionMass_pos_of_mem (w : Nat → Nat) {l : List Nat} {b : Nat}
    (hmem : b ∈ l) (hw : 0 < w b) :
    0 < attentionMass w l := by
  induction l with
  | nil => cases hmem
  | cons x xs ih =>
      simp only [attentionMass]
      rcases List.mem_cons.mp hmem with rfl | htl
      · omega
      · have := ih htl
        omega

/-- **Pillar 3 Theorem 2 (`qsa4m_orbital_union_monotonic_recall`)**:
    For any non-negative block attention-mass weight function `w : Nat → Nat`:
    1. Unioning `forced` into `qsa` monotonically preserves total captured
       attention mass (`mass(qsa ∪ forced) ≥ mass(qsa)`).
    2. Whenever `forced` introduces at least one novel block `b ∉ qsa` with
       `w b > 0`, captured attention mass **strictly** increases.
    3. Even under clamping and `max_total_sel` capping, whenever `qsa` is already
       in-bounds, duplicate-free, and within `max_total_sel`, the clamped capped
       output still satisfies `mass(out) ≥ mass(qsa)`. -/
theorem qsa4m_orbital_union_monotonic_recall (w : Nat → Nat) (qsa forced : List Nat) :
    attentionMass w (dedupKeepFirst qsa) ≤
      attentionMass w (dedupKeepFirst (qsa ++ forced)) ∧
    ((∃ b ∈ forced, b ∉ qsa ∧ 0 < w b) →
      attentionMass w (dedupKeepFirst qsa) <
      attentionMass w (dedupKeepFirst (qsa ++ forced))) := by
  rcases dedupKeepFirstAux_append [] qsa forced with ⟨seen', hseen', hsplit⟩
  have hdeq : dedupKeepFirst (qsa ++ forced) =
      dedupKeepFirst qsa ++ dedupKeepFirstAux seen' forced := hsplit
  rw [hdeq, attentionMass_append]
  constructor
  · omega
  · rintro ⟨b, hbf, hbnq, hwb⟩
    have hb_not_seen : b ∉ seen' := by
      intro hs
      rcases (hseen' b).mp hs with hq | hnil
      · exact hbnq hq
      · cases hnil
    have hb_tail : b ∈ dedupKeepFirstAux seen' forced :=
      (mem_dedupKeepFirstAux seen' forced b).mpr ⟨hbf, hb_not_seen⟩
    have hpos : 0 < attentionMass w (dedupKeepFirstAux seen' forced) :=
      attentionMass_pos_of_mem w hb_tail hwb
    omega

/-- Monotonic recall preserved under `orbitalUnionClamped` with bounds + cap. -/
theorem qsa4m_orbital_union_clamped_monotonic_recall
    (w : Nat → Nat) (qsa forced : List Nat) (n_l1_blks max_total_sel : Nat)
    (h_qsa_in : ∀ b ∈ qsa, b < n_l1_blks)
    (h_qsa_nd : qsa.Nodup)
    (h_qsa_len : qsa.length ≤ max_total_sel) :
    attentionMass w qsa ≤
      attentionMass w (orbitalUnionClamped qsa forced n_l1_blks max_total_sel) := by
  unfold orbitalUnionClamped
  rw [clampL1Blocks_id_of_lt qsa n_l1_blks h_qsa_in]
  rcases dedupKeepFirstAux_append [] qsa (clampL1Blocks forced n_l1_blks) with ⟨seen', _, hsplit⟩
  have hq : dedupKeepFirstAux [] qsa = qsa := dedupKeepFirst_eq_self_of_nodup qsa h_qsa_nd
  have heq : dedupKeepFirst (qsa ++ clampL1Blocks forced n_l1_blks) =
      qsa ++ dedupKeepFirstAux seen' (clampL1Blocks forced n_l1_blks) := by
    unfold dedupKeepFirst
    rw [hsplit, hq]
  rw [heq, List.take_append]
  have htake_qsa : qsa.take max_total_sel = qsa := List.take_of_length_le h_qsa_len
  rw [htake_qsa, attentionMass_append]
  omega

/-- Runtime GPU kernel activation guard for 3-level 4M OrbitalQSA. -/
def qsa4mOrbitalGuard (is_lossless : Bool) (seq_len threshold : Nat)
    (tier_magic : UInt32) : Bool :=
  (!is_lossless) && decide (seq_len ≥ threshold) && (tier_magic == ORBITAL_TIER_MAGIC)

/-- **Pillar 3 Theorem 3 (`lossless_8085_qsa4m_disabled`)**:
    When `is_lossless = true` (`:8085` strict 0.0 KL tier), the guard
    `(!is_lossless) && (seq_len >= threshold) && (tier_magic == 0x4F524253)`
    ALWAYS evaluates to `false` (fail-closed regardless of sequence length,
    threshold, or tier magic!). -/
theorem lossless_8085_qsa4m_disabled (seq_len threshold : Nat) (tier_magic : UInt32) :
    qsa4mOrbitalGuard true seq_len threshold tier_magic = false := by
  simp [qsa4mOrbitalGuard]

/-- Additional fail-closed checks: wrong tier magic or below-threshold length
    also unconditionally disable OrbitalQSA. -/
theorem qsa4m_fail_closed_magic_and_threshold
    (is_lossless : Bool) (seq_len threshold : Nat) (tier_magic : UInt32) :
    (tier_magic ≠ ORBITAL_TIER_MAGIC →
      qsa4mOrbitalGuard is_lossless seq_len threshold tier_magic = false) ∧
    (seq_len < threshold →
      qsa4mOrbitalGuard is_lossless seq_len threshold tier_magic = false) := by
  constructor
  · intro hne
    have hbeq : (tier_magic == ORBITAL_TIER_MAGIC) = false := beq_false_of_ne hne
    simp [qsa4mOrbitalGuard, hbeq]
  · intro hlt
    have hdec : decide (seq_len ≥ threshold) = false := by
      simp [Nat.not_le.mpr hlt]
    simp [qsa4mOrbitalGuard, hdec]


-- ============================================================================
-- Section 4: Pillar 4 — `NoPeGist` Exact Mass Conservation &
--            Collinear Softmax Attention Invariance
-- ============================================================================

/-- Self-contained exact rational fraction `num / den` (`den > 0`) in pure Lean 4
    core `Init` (every finite binary floating-point value embeds into `ExactRat`
    without rounding error). -/
structure ExactRat where
  num     : Int
  den     : Nat
  den_pos : 0 < den

namespace ExactRat

/-- Exact rational equivalence via cross-multiplication (`a/b = c/d ↔ a*d = c*b`). -/
def eqv (x y : ExactRat) : Prop :=
  x.num * (y.den : Int) = y.num * (x.den : Int)

def ofNat (n : Nat) : ExactRat :=
  ⟨(n : Int), 1, Nat.zero_lt_one⟩

def zero : ExactRat := ofNat 0

def add (x y : ExactRat) : ExactRat :=
  ⟨x.num * (y.den : Int) + y.num * (x.den : Int),
   x.den * y.den,
   Nat.mul_pos x.den_pos y.den_pos⟩

def mul (x y : ExactRat) : ExactRat :=
  ⟨x.num * y.num,
   x.den * y.den,
   Nat.mul_pos x.den_pos y.den_pos⟩

/-- Exact division by a positive natural mass `m > 0`. -/
def divByPosNat (x : ExactRat) (m : Nat) (hm : 0 < m) : ExactRat :=
  ⟨x.num, x.den * m, Nat.mul_pos x.den_pos hm⟩

/-- Exact division by a strictly positive rational denominator (`0 < y.num`). -/
def divPos (x y : ExactRat) (hy : 0 < y.num) : ExactRat :=
  ⟨x.num * (y.den : Int),
   x.den * y.num.natAbs,
   Nat.mul_pos x.den_pos (by omega)⟩

theorem eqv_refl (x : ExactRat) : eqv x x := rfl

theorem eqv_symm {x y : ExactRat} (h : eqv x y) : eqv y x := h.symm

theorem eqv_trans {x y z : ExactRat} (hxy : eqv x y) (hyz : eqv y z) : eqv x z := by
  unfold eqv at *
  have hyd : (y.den : Int) ≠ 0 := by
    have := y.den_pos
    omega
  have hmul : (x.num * (z.den : Int)) * (y.den : Int) =
              (z.num * (x.den : Int)) * (y.den : Int) := by
    calc (x.num * (z.den : Int)) * (y.den : Int)
        = (x.num * (y.den : Int)) * (z.den : Int) := by ac_rfl
      _ = (y.num * (x.den : Int)) * (z.den : Int) := by rw [hxy]
      _ = (y.num * (z.den : Int)) * (x.den : Int) := by ac_rfl
      _ = (z.num * (y.den : Int)) * (x.den : Int) := by rw [hyz]
      _ = (z.num * (x.den : Int)) * (y.den : Int) := by ac_rfl
  exact Int.eq_of_mul_eq_mul_right hyd hmul

theorem add_comm_eqv (x y : ExactRat) : eqv (add x y) (add y x) := by
  unfold eqv add
  simp only [Int.natCast_mul]
  rw [Int.add_mul, Int.add_mul, Int.add_comm (x.num * _ * _)]
  congr 1 <;> ac_rfl

theorem add_assoc_eqv (x y z : ExactRat) : eqv (add (add x y) z) (add x (add y z)) := by
  unfold eqv add
  simp only [Int.natCast_mul, Int.add_mul]
  rw [Int.add_assoc]
  congr 1
  · ac_rfl
  · congr 1 <;> ac_rfl

theorem add_zero_eqv (x : ExactRat) : eqv (add x zero) x := by
  unfold eqv add zero ofNat
  simp only [Int.natCast_mul, Int.ofNat_zero, Int.zero_mul, Int.add_zero]
  ac_rfl

theorem zero_add_eqv (x : ExactRat) : eqv (add zero x) x :=
  eqv_trans (add_comm_eqv zero x) (add_zero_eqv x)

theorem add_congr_eqv {x1 x2 y1 y2 : ExactRat}
    (hx : eqv x1 x2) (hy : eqv y1 y2) :
    eqv (add x1 y1) (add x2 y2) := by
  unfold eqv add at *
  simp only [Int.natCast_mul, Int.add_mul]
  congr 1
  · calc x1.num * (y1.den : Int) * ((x2.den : Int) * (y2.den : Int))
        = (x1.num * (x2.den : Int)) * ((y1.den : Int) * (y2.den : Int)) := by ac_rfl
      _ = (x2.num * (x1.den : Int)) * ((y1.den : Int) * (y2.den : Int)) := by rw [hx]
      _ = x2.num * (y2.den : Int) * ((x1.den : Int) * (y1.den : Int)) := by ac_rfl
  · calc y1.num * (x1.den : Int) * ((x2.den : Int) * (y2.den : Int))
        = (y1.num * (y2.den : Int)) * ((x1.den : Int) * (x2.den : Int)) := by ac_rfl
      _ = (y2.num * (y1.den : Int)) * ((x1.den : Int) * (x2.den : Int)) := by rw [hy]
      _ = y2.num * (x2.den : Int) * ((x1.den : Int) * (y1.den : Int)) := by ac_rfl

theorem divPos_congr_eqv {n1 n2 d1 d2 : ExactRat}
    (hd1 : 0 < d1.num) (hd2 : 0 < d2.num)
    (hn : eqv n1 n2) (hd : eqv d1 d2) :
    eqv (divPos n1 d1 hd1) (divPos n2 d2 hd2) := by
  unfold eqv divPos at *
  have ha1 : (d1.num.natAbs : Int) = d1.num := by omega
  have ha2 : (d2.num.natAbs : Int) = d2.num := by omega
  simp only [Int.natCast_mul, ha1, ha2]
  calc n1.num * (d1.den : Int) * ((n2.den : Int) * d2.num)
      = (n1.num * (n2.den : Int)) * (d2.num * (d1.den : Int)) := by ac_rfl
    _ = (n2.num * (n1.den : Int)) * (d1.num * (d2.den : Int)) := by rw [hn, ← hd]
    _ = n2.num * (d2.den : Int) * ((n1.den : Int) * d1.num) := by ac_rfl

theorem pos_num_of_eqv {x y : ExactRat} (h : eqv x y) (hx : 0 < x.num) : 0 < y.num := by
  unfold eqv at h
  have hxd : (0 : Int) < (x.den : Int) := by have := x.den_pos; omega
  have hyd : (0 : Int) < (y.den : Int) := by have := y.den_pos; omega
  have hprod : 0 < x.num * (y.den : Int) := Int.mul_pos hx hyd
  rw [h] at hprod
  by_cases hy : 0 < y.num
  · exact hy
  · exfalso
    have hy_le : y.num ≤ 0 := by omega
    have hprod_le : y.num * (x.den : Int) ≤ 0 :=
      Int.mul_nonpos_of_nonpos_of_nonneg hy_le (Int.le_of_lt hxd)
    omega

end ExactRat

/-- A NoPE Gist well in a Muse Glimmer 1.5 global attention layer (zero RoPE phase shift):
    stores a NoPE key `key`, mass-weighted value `val`, and positive integer mass `mass`. -/
structure NoPeGistWell (D : Nat) where
  key      : Fin D → ExactRat
  val      : Fin D → ExactRat
  mass     : Nat
  mass_pos : 0 < mass

/-- Pairwise NoPeGist merge: combines `(m1, v1)` and `(m2, v2)` into a single gist
    well with exact mass `m1 + m2` and mass-weighted value `(m1*v1 + m2*v2) / (m1 + m2)`. -/
def mergeWells {D : Nat} (w1 w2 : NoPeGistWell D) : NoPeGistWell D where
  key      := w1.key
  mass     := w1.mass + w2.mass
  mass_pos := Nat.add_pos_left w1.mass_pos w2.mass
  val      := fun d =>
    ExactRat.divByPosNat
      (ExactRat.add
        (ExactRat.mul (ExactRat.ofNat w1.mass) (w1.val d))
        (ExactRat.mul (ExactRat.ofNat w2.mass) (w2.val d)))
      (w1.mass + w2.mass)
      (Nat.add_pos_left w1.mass_pos w2.mass)

/-- Total token mass across an entire NoPeGist KV frame. -/
def frameMass {D : Nat} : List (NoPeGistWell D) → Nat
  | [] => 0
  | w :: ws => w.mass + frameMass ws

theorem frameMass_append {D : Nat} (f1 f2 : List (NoPeGistWell D)) :
    frameMass (f1 ++ f2) = frameMass f1 + frameMass f2 := by
  induction f1 with
  | nil => simp [frameMass]
  | cons w ws ih =>
      simp only [List.cons_append, frameMass, ih]
      omega

/-- Single pairwise merge step merging ANY two wells at arbitrary frame positions. -/
inductive PairwiseMergeStep {D : Nat} :
    List (NoPeGistWell D) → List (NoPeGistWell D) → Prop where
  | merge (pre mid post : List (NoPeGistWell D)) (w1 w2 : NoPeGistWell D) :
      PairwiseMergeStep
        (pre ++ [w1] ++ mid ++ [w2] ++ post)
        (pre ++ [mergeWells w1 w2] ++ mid ++ post)

/-- Reflexive-transitive sequence of arbitrary pairwise merges across a frame. -/
inductive MergeTrace {D : Nat} :
    List (NoPeGistWell D) → List (NoPeGistWell D) → Prop where
  | refl (f : List (NoPeGistWell D)) : MergeTrace f f
  | step {f1 f2 f3 : List (NoPeGistWell D)}
      (h12 : PairwiseMergeStep f1 f2) (h23 : MergeTrace f2 f3) : MergeTrace f1 f3

theorem pairwise_merge_conserves_mass {D : Nat} {f1 f2 : List (NoPeGistWell D)}
    (h : PairwiseMergeStep f1 f2) :
    frameMass f2 = frameMass f1 := by
  cases h with
  | merge pre mid post w1 w2 =>
      simp only [frameMass_append, frameMass, mergeWells]
      omega

/-- **Pillar 4 Theorem 1 (`nope_gist_mass_conservation`)**:
    Any sequence of pairwise merges `(m1, m2) -> (m1 + m2)` across arbitrary well
    positions strictly conserves the sum of masses across the entire frame
    (`frameMass fn = frameMass f0`). -/
theorem nope_gist_mass_conservation {D : Nat} {f0 fn : List (NoPeGistWell D)}
    (htrace : MergeTrace f0 fn) :
    frameMass fn = frameMass f0 := by
  induction htrace with
  | refl _ => rfl
  | step h12 _ ih =>
      rw [ih, pairwise_merge_conserves_mass h12]

/-- Online streaming NoPeGist absorption trace: tracks exact count `n` of incoming
    unit-mass (`mass = 1`) tokens interleaved with arbitrary pairwise merges. -/
inductive NoPeGistStreamTrace {D : Nat} : Nat → List (NoPeGistWell D) → Prop where
  | empty : NoPeGistStreamTrace 0 []
  | absorbToken {n : Nat} {f : List (NoPeGistWell D)}
      (h : NoPeGistStreamTrace n f)
      (k v : Fin D → ExactRat) :
      NoPeGistStreamTrace (n + 1) (f ++ [⟨k, v, 1, Nat.zero_lt_one⟩])
  | mergeStep {n : Nat} {f1 f2 : List (NoPeGistWell D)}
      (h : NoPeGistStreamTrace n f1)
      (hm : PairwiseMergeStep f1 f2) :
      NoPeGistStreamTrace n f2

/-- Mass conservation across `n` online token absorptions and arbitrary interleaved
    pairwise merges, explicitly instantiated at `4,194,304` (`4M`) tokens. -/
theorem nope_gist_stream_mass_conservation {D : Nat} {n : Nat}
    {f : List (NoPeGistWell D)} (h : NoPeGistStreamTrace n f) :
    frameMass f = n := by
  induction h with
  | empty => rfl
  | absorbToken _ _ _ ih =>
      rw [frameMass_append, ih]
      simp [frameMass]
  | mergeStep _ hm ih =>
      rw [pairwise_merge_conserves_mass hm, ih]

theorem nope_gist_mass_conservation_4m {D : Nat}
    {f : List (NoPeGistWell D)}
    (h_4m : NoPeGistStreamTrace MAX_4M_TOKENS f) :
    frameMass f = 4194304 := by
  have h := nope_gist_stream_mass_conservation h_4m
  exact h

/-- NoPE attention key weight is strictly position-invariant (zero RoPE phase shift
    in Glimmer 1.5 global attention layers): `k1 = k2` yields identical unnormalized
    attention weight `a` regardless of token positions `pos1, pos2`. -/
def nopeKeyWeight {D : Nat} (weightFn : (Fin D → ExactRat) → ExactRat)
    (k : Fin D → ExactRat) (_pos : Nat) : ExactRat :=
  weightFn k

theorem nope_key_position_invariant {D : Nat}
    (weightFn : (Fin D → ExactRat) → ExactRat)
    (k : Fin D → ExactRat) (pos1 pos2 : Nat) :
    nopeKeyWeight weightFn k pos1 = nopeKeyWeight weightFn k pos2 := rfl

/-- Exact softmax denominator across a NoPeGist KV frame, where each well of mass `m`
    carries effective attention weight `m * weightFn(k)` (= adding exact `+ ln(m)` to
    the pre-softmax logit). -/
def frameAttnDen {D : Nat} (weightFn : (Fin D → ExactRat) → ExactRat) :
    List (NoPeGistWell D) → ExactRat
  | [] => ExactRat.zero
  | w :: ws =>
      ExactRat.add
        (ExactRat.mul (ExactRat.ofNat w.mass) (weightFn w.key))
        (frameAttnDen weightFn ws)

/-- Exact softmax numerator at head dimension `d : Fin D` across a NoPeGist KV frame. -/
def frameAttnNum {D : Nat} (weightFn : (Fin D → ExactRat) → ExactRat)
    (f : List (NoPeGistWell D)) (d : Fin D) : ExactRat :=
  match f with
  | [] => ExactRat.zero
  | w :: ws =>
      ExactRat.add
        (ExactRat.mul (ExactRat.mul (ExactRat.ofNat w.mass) (weightFn w.key)) (w.val d))
        (frameAttnNum weightFn ws d)

theorem frameAttnDen_append {D : Nat} (weightFn : (Fin D → ExactRat) → ExactRat)
    (f1 f2 : List (NoPeGistWell D)) :
    ExactRat.eqv (frameAttnDen weightFn (f1 ++ f2))
      (ExactRat.add (frameAttnDen weightFn f1) (frameAttnDen weightFn f2)) := by
  induction f1 with
  | nil =>
      simp only [List.nil_append, frameAttnDen]
      exact ExactRat.eqv_symm (ExactRat.zero_add_eqv _)
  | cons w ws ih =>
      simp only [List.cons_append, frameAttnDen]
      exact ExactRat.eqv_trans
        (ExactRat.add_congr_eqv (ExactRat.eqv_refl _) ih)
        (ExactRat.eqv_symm (ExactRat.add_assoc_eqv _ _ _))

theorem frameAttnNum_append {D : Nat} (weightFn : (Fin D → ExactRat) → ExactRat)
    (f1 f2 : List (NoPeGistWell D)) (d : Fin D) :
    ExactRat.eqv (frameAttnNum weightFn (f1 ++ f2) d)
      (ExactRat.add (frameAttnNum weightFn f1 d) (frameAttnNum weightFn f2 d)) := by
  induction f1 with
  | nil =>
      simp only [List.nil_append, frameAttnNum]
      exact ExactRat.eqv_symm (ExactRat.zero_add_eqv _)
  | cons w ws ih =>
      simp only [List.cons_append, frameAttnNum]
      exact ExactRat.eqv_trans
        (ExactRat.add_congr_eqv (ExactRat.eqv_refl _) ih)
        (ExactRat.eqv_symm (ExactRat.add_assoc_eqv _ _ _))

/-- Core algebraic identity (denominator): `(m1 + m2) * a = m1 * a + m2 * a`. -/
theorem collinear_den_exact (a : ExactRat) (m1 m2 : Nat) :
    ExactRat.eqv
      (ExactRat.mul (ExactRat.ofNat (m1 + m2)) a)
      (ExactRat.add
        (ExactRat.mul (ExactRat.ofNat m1) a)
        (ExactRat.mul (ExactRat.ofNat m2) a)) := by
  unfold ExactRat.eqv ExactRat.mul ExactRat.add ExactRat.ofNat
  simp only [Int.natCast_add, Int.natCast_mul, Nat.one_mul, Int.add_mul]
  congr 1 <;> ac_rfl

/-- Core algebraic identity (numerator):
    `((m1 + m2) * a) * ((m1 * v1 + m2 * v2) / (m1 + m2)) = (m1 * a) * v1 + (m2 * a) * v2`
    exactly with ZERO approximation error when `m1 + m2 > 0`. -/
theorem collinear_num_exact (a v1 v2 : ExactRat) (m1 m2 : Nat) (hm : 0 < m1 + m2) :
    ExactRat.eqv
      (ExactRat.mul
        (ExactRat.mul (ExactRat.ofNat (m1 + m2)) a)
        (ExactRat.divByPosNat
          (ExactRat.add
            (ExactRat.mul (ExactRat.ofNat m1) v1)
            (ExactRat.mul (ExactRat.ofNat m2) v2))
          (m1 + m2) hm))
      (ExactRat.add
        (ExactRat.mul (ExactRat.mul (ExactRat.ofNat m1) a) v1)
        (ExactRat.mul (ExactRat.mul (ExactRat.ofNat m2) a) v2)) := by
  unfold ExactRat.eqv ExactRat.mul ExactRat.add ExactRat.divByPosNat ExactRat.ofNat
  simp only [Int.natCast_mul, Nat.one_mul, Int.mul_add, Int.add_mul]
  congr 1 <;> ac_rfl

/-- **Pillar 4 Theorem 2 (`nope_gist_collinear_attention_exact`)**:
    When two tokens share identical unnormalized attention weight `a` (from identical
    NoPE keys `k1 = k2 = k`, zero RoPE phase shift), replacing `(a, v1, m1)` and
    `(a, v2, m2)` with a single merged gist well of mass `m1 + m2` and mass-weighted
    value `(m1 * v1 + m2 * v2) / (m1 + m2)` with effective weight `(m1 + m2) * a`
    (= adding exact `ln(m1 + m2)` to the logit) produces the **exact identical**
    softmax numerator and denominator (and identical normalized softmax output when
    the denominator is positive). -/
theorem nope_gist_collinear_attention_exact {D : Nat}
    (a : ExactRat) (v1 v2 : Fin D → ExactRat)
    (m1 m2 : Nat) (hm1 : 0 < m1) (_hm2 : 0 < m2) :
    let hm : 0 < m1 + m2 := Nat.add_pos_left hm1 m2
    let vMerged : Fin D → ExactRat := fun d =>
      ExactRat.divByPosNat
        (ExactRat.add
          (ExactRat.mul (ExactRat.ofNat m1) (v1 d))
          (ExactRat.mul (ExactRat.ofNat m2) (v2 d)))
        (m1 + m2) hm
    let denMerged := ExactRat.mul (ExactRat.ofNat (m1 + m2)) a
    let denSplit  := ExactRat.add
      (ExactRat.mul (ExactRat.ofNat m1) a)
      (ExactRat.mul (ExactRat.ofNat m2) a)
    ExactRat.eqv denMerged denSplit ∧
    (∀ d : Fin D,
      ExactRat.eqv
        (ExactRat.mul denMerged (vMerged d))
        (ExactRat.add
          (ExactRat.mul (ExactRat.mul (ExactRat.ofNat m1) a) (v1 d))
          (ExactRat.mul (ExactRat.mul (ExactRat.ofNat m2) a) (v2 d)))) := by
  refine ⟨collinear_den_exact a m1 m2, ?_⟩
  intro d
  exact collinear_num_exact a (v1 d) (v2 d) m1 m2 (Nat.add_pos_left hm1 m2)

/-- Pairwise collinear merge step where the two merged wells share identical NoPE keys. -/
inductive CollinearMergeStep {D : Nat} :
    List (NoPeGistWell D) → List (NoPeGistWell D) → Prop where
  | merge (pre mid post : List (NoPeGistWell D)) (w1 w2 : NoPeGistWell D)
      (hkey : w1.key = w2.key) :
      CollinearMergeStep
        (pre ++ [w1] ++ mid ++ [w2] ++ post)
        (pre ++ [mergeWells w1 w2] ++ mid ++ post)

/-- Reflexive-transitive trace of arbitrary collinear NoPeGist merges across a frame. -/
inductive CollinearMergeTrace {D : Nat} :
    List (NoPeGistWell D) → List (NoPeGistWell D) → Prop where
  | refl (f : List (NoPeGistWell D)) : CollinearMergeTrace f f
  | step {f1 f2 f3 : List (NoPeGistWell D)}
      (h12 : CollinearMergeStep f1 f2) (h23 : CollinearMergeTrace f2 f3) :
      CollinearMergeTrace f1 f3

private theorem add4_rearrange (p a m b q : ExactRat) :
    ExactRat.eqv
      (ExactRat.add (ExactRat.add (ExactRat.add (ExactRat.add p a) m) b) q)
      (ExactRat.add (ExactRat.add (ExactRat.add p (ExactRat.add a b)) m) q) := by
  apply ExactRat.add_congr_eqv _ (ExactRat.eqv_refl q)
  have h1 : ExactRat.eqv
      (ExactRat.add (ExactRat.add (ExactRat.add p a) m) b)
      (ExactRat.add (ExactRat.add p a) (ExactRat.add m b)) :=
    ExactRat.add_assoc_eqv (ExactRat.add p a) m b
  have h2 : ExactRat.eqv
      (ExactRat.add (ExactRat.add p a) (ExactRat.add m b))
      (ExactRat.add (ExactRat.add p a) (ExactRat.add b m)) :=
    ExactRat.add_congr_eqv (ExactRat.eqv_refl _) (ExactRat.add_comm_eqv m b)
  have h3 : ExactRat.eqv
      (ExactRat.add (ExactRat.add p a) (ExactRat.add b m))
      (ExactRat.add (ExactRat.add (ExactRat.add p a) b) m) :=
    ExactRat.eqv_symm (ExactRat.add_assoc_eqv (ExactRat.add p a) b m)
  have h4 : ExactRat.eqv
      (ExactRat.add (ExactRat.add (ExactRat.add p a) b) m)
      (ExactRat.add (ExactRat.add p (ExactRat.add a b)) m) :=
    ExactRat.add_congr_eqv (ExactRat.add_assoc_eqv p a b) (ExactRat.eqv_refl m)
  exact ExactRat.eqv_trans h1 (ExactRat.eqv_trans h2 (ExactRat.eqv_trans h3 h4))

private theorem collinear_step_preserves_den_and_num {D : Nat}
    (weightFn : (Fin D → ExactRat) → ExactRat)
    {f1 f2 : List (NoPeGistWell D)}
    (hstep : CollinearMergeStep f1 f2) :
    ExactRat.eqv (frameAttnDen weightFn f2) (frameAttnDen weightFn f1) ∧
    (∀ d : Fin D, ExactRat.eqv (frameAttnNum weightFn f2 d) (frameAttnNum weightFn f1 d)) := by
  cases hstep with
  | merge pre mid post w1 w2 hkey =>
      have hw12 : weightFn w2.key = weightFn w1.key := by rw [hkey]
      constructor
      · have h_lhs1 : ExactRat.eqv
            (frameAttnDen weightFn (pre ++ [mergeWells w1 w2] ++ mid ++ post))
            (ExactRat.add
              (ExactRat.add
                (ExactRat.add (frameAttnDen weightFn pre)
                  (ExactRat.mul (ExactRat.ofNat (w1.mass + w2.mass)) (weightFn w1.key)))
                (frameAttnDen weightFn mid))
              (frameAttnDen weightFn post)) := by
          have ha := frameAttnDen_append weightFn (pre ++ [mergeWells w1 w2] ++ mid) post
          have hb := frameAttnDen_append weightFn (pre ++ [mergeWells w1 w2]) mid
          have hc := frameAttnDen_append weightFn pre [mergeWells w1 w2]
          have hs : ExactRat.eqv (frameAttnDen weightFn [mergeWells w1 w2])
              (ExactRat.mul (ExactRat.ofNat (w1.mass + w2.mass)) (weightFn w1.key)) :=
            ExactRat.add_zero_eqv _
          exact ExactRat.eqv_trans ha
            (ExactRat.add_congr_eqv
              (ExactRat.eqv_trans hb
                (ExactRat.add_congr_eqv
                  (ExactRat.eqv_trans hc (ExactRat.add_congr_eqv (ExactRat.eqv_refl _) hs))
                  (ExactRat.eqv_refl _)))
              (ExactRat.eqv_refl _))
        have h_rhs1 : ExactRat.eqv
            (frameAttnDen weightFn (pre ++ [w1] ++ mid ++ [w2] ++ post))
            (ExactRat.add
              (ExactRat.add
                (ExactRat.add
                  (ExactRat.add (frameAttnDen weightFn pre)
                    (ExactRat.mul (ExactRat.ofNat w1.mass) (weightFn w1.key)))
                  (frameAttnDen weightFn mid))
                (ExactRat.mul (ExactRat.ofNat w2.mass) (weightFn w1.key)))
              (frameAttnDen weightFn post)) := by
          have ha := frameAttnDen_append weightFn (pre ++ [w1] ++ mid ++ [w2]) post
          have hb := frameAttnDen_append weightFn (pre ++ [w1] ++ mid) [w2]
          have hc := frameAttnDen_append weightFn (pre ++ [w1]) mid
          have hd := frameAttnDen_append weightFn pre [w1]
          have hs1 : ExactRat.eqv (frameAttnDen weightFn [w1])
              (ExactRat.mul (ExactRat.ofNat w1.mass) (weightFn w1.key)) :=
            ExactRat.add_zero_eqv _
          have hs2 : ExactRat.eqv (frameAttnDen weightFn [w2])
              (ExactRat.mul (ExactRat.ofNat w2.mass) (weightFn w1.key)) := by
            simp only [frameAttnDen, hw12]
            exact ExactRat.add_zero_eqv _
          exact ExactRat.eqv_trans ha
            (ExactRat.add_congr_eqv
              (ExactRat.eqv_trans hb
                (ExactRat.add_congr_eqv
                  (ExactRat.eqv_trans hc
                    (ExactRat.add_congr_eqv
                      (ExactRat.eqv_trans hd (ExactRat.add_congr_eqv (ExactRat.eqv_refl _) hs1))
                      (ExactRat.eqv_refl _)))
                  hs2))
              (ExactRat.eqv_refl _))
        have h_mid : ExactRat.eqv
            (ExactRat.add
              (ExactRat.add
                (ExactRat.add (frameAttnDen weightFn pre)
                  (ExactRat.mul (ExactRat.ofNat (w1.mass + w2.mass)) (weightFn w1.key)))
                (frameAttnDen weightFn mid))
              (frameAttnDen weightFn post))
            (ExactRat.add
              (ExactRat.add
                (ExactRat.add (frameAttnDen weightFn pre)
                  (ExactRat.add
                    (ExactRat.mul (ExactRat.ofNat w1.mass) (weightFn w1.key))
                    (ExactRat.mul (ExactRat.ofNat w2.mass) (weightFn w1.key))))
                (frameAttnDen weightFn mid))
              (frameAttnDen weightFn post)) :=
          ExactRat.add_congr_eqv
            (ExactRat.add_congr_eqv
              (ExactRat.add_congr_eqv (ExactRat.eqv_refl _) (collinear_den_exact (weightFn w1.key) w1.mass w2.mass))
              (ExactRat.eqv_refl _))
            (ExactRat.eqv_refl _)
        exact ExactRat.eqv_trans h_lhs1
          (ExactRat.eqv_trans h_mid
            (ExactRat.eqv_trans (ExactRat.eqv_symm (add4_rearrange _ _ _ _ _))
              (ExactRat.eqv_symm h_rhs1)))
      · intro d
        have h_lhs1 : ExactRat.eqv
            (frameAttnNum weightFn (pre ++ [mergeWells w1 w2] ++ mid ++ post) d)
            (ExactRat.add
              (ExactRat.add
                (ExactRat.add (frameAttnNum weightFn pre d)
                  (ExactRat.mul
                    (ExactRat.mul (ExactRat.ofNat (w1.mass + w2.mass)) (weightFn w1.key))
                    ((mergeWells w1 w2).val d)))
                (frameAttnNum weightFn mid d))
              (frameAttnNum weightFn post d)) := by
          have ha := frameAttnNum_append weightFn (pre ++ [mergeWells w1 w2] ++ mid) post d
          have hb := frameAttnNum_append weightFn (pre ++ [mergeWells w1 w2]) mid d
          have hc := frameAttnNum_append weightFn pre [mergeWells w1 w2] d
          have hs : ExactRat.eqv (frameAttnNum weightFn [mergeWells w1 w2] d)
              (ExactRat.mul
                (ExactRat.mul (ExactRat.ofNat (w1.mass + w2.mass)) (weightFn w1.key))
                ((mergeWells w1 w2).val d)) :=
            ExactRat.add_zero_eqv _
          exact ExactRat.eqv_trans ha
            (ExactRat.add_congr_eqv
              (ExactRat.eqv_trans hb
                (ExactRat.add_congr_eqv
                  (ExactRat.eqv_trans hc (ExactRat.add_congr_eqv (ExactRat.eqv_refl _) hs))
                  (ExactRat.eqv_refl _)))
              (ExactRat.eqv_refl _))
        have h_rhs1 : ExactRat.eqv
            (frameAttnNum weightFn (pre ++ [w1] ++ mid ++ [w2] ++ post) d)
            (ExactRat.add
              (ExactRat.add
                (ExactRat.add
                  (ExactRat.add (frameAttnNum weightFn pre d)
                    (ExactRat.mul (ExactRat.mul (ExactRat.ofNat w1.mass) (weightFn w1.key)) (w1.val d)))
                  (frameAttnNum weightFn mid d))
                (ExactRat.mul (ExactRat.mul (ExactRat.ofNat w2.mass) (weightFn w1.key)) (w2.val d)))
              (frameAttnNum weightFn post d)) := by
          have ha := frameAttnNum_append weightFn (pre ++ [w1] ++ mid ++ [w2]) post d
          have hb := frameAttnNum_append weightFn (pre ++ [w1] ++ mid) [w2] d
          have hc := frameAttnNum_append weightFn (pre ++ [w1]) mid d
          have hd := frameAttnNum_append weightFn pre [w1] d
          have hs1 : ExactRat.eqv (frameAttnNum weightFn [w1] d)
              (ExactRat.mul (ExactRat.mul (ExactRat.ofNat w1.mass) (weightFn w1.key)) (w1.val d)) :=
            ExactRat.add_zero_eqv _
          have hs2 : ExactRat.eqv (frameAttnNum weightFn [w2] d)
              (ExactRat.mul (ExactRat.mul (ExactRat.ofNat w2.mass) (weightFn w1.key)) (w2.val d)) := by
            simp only [frameAttnNum, hw12]
            exact ExactRat.add_zero_eqv _
          exact ExactRat.eqv_trans ha
            (ExactRat.add_congr_eqv
              (ExactRat.eqv_trans hb
                (ExactRat.add_congr_eqv
                  (ExactRat.eqv_trans hc
                    (ExactRat.add_congr_eqv
                      (ExactRat.eqv_trans hd (ExactRat.add_congr_eqv (ExactRat.eqv_refl _) hs1))
                      (ExactRat.eqv_refl _)))
                  hs2))
              (ExactRat.eqv_refl _))
        have h_mid : ExactRat.eqv
            (ExactRat.add
              (ExactRat.add
                (ExactRat.add (frameAttnNum weightFn pre d)
                  (ExactRat.mul
                    (ExactRat.mul (ExactRat.ofNat (w1.mass + w2.mass)) (weightFn w1.key))
                    ((mergeWells w1 w2).val d)))
                (frameAttnNum weightFn mid d))
              (frameAttnNum weightFn post d))
            (ExactRat.add
              (ExactRat.add
                (ExactRat.add (frameAttnNum weightFn pre d)
                  (ExactRat.add
                    (ExactRat.mul (ExactRat.mul (ExactRat.ofNat w1.mass) (weightFn w1.key)) (w1.val d))
                    (ExactRat.mul (ExactRat.mul (ExactRat.ofNat w2.mass) (weightFn w1.key)) (w2.val d))))
                (frameAttnNum weightFn mid d))
              (frameAttnNum weightFn post d)) :=
          ExactRat.add_congr_eqv
            (ExactRat.add_congr_eqv
              (ExactRat.add_congr_eqv (ExactRat.eqv_refl _)
                (collinear_num_exact (weightFn w1.key) (w1.val d) (w2.val d)
                  w1.mass w2.mass (Nat.add_pos_left w1.mass_pos w2.mass)))
              (ExactRat.eqv_refl _))
            (ExactRat.eqv_refl _)
        exact ExactRat.eqv_trans h_lhs1
          (ExactRat.eqv_trans h_mid
            (ExactRat.eqv_trans (ExactRat.eqv_symm (add4_rearrange _ _ _ _ _))
              (ExactRat.eqv_symm h_rhs1)))

private theorem collinear_trace_preserves_den_and_num {D : Nat}
    (weightFn : (Fin D → ExactRat) → ExactRat)
    {f0 fn : List (NoPeGistWell D)}
    (htrace : CollinearMergeTrace f0 fn) :
    ExactRat.eqv (frameAttnDen weightFn fn) (frameAttnDen weightFn f0) ∧
    (∀ d : Fin D, ExactRat.eqv (frameAttnNum weightFn fn d) (frameAttnNum weightFn f0 d)) := by
  induction htrace with
  | refl _ =>
      exact ⟨ExactRat.eqv_refl _, fun _ => ExactRat.eqv_refl _⟩
  | step h12 _ ih =>
      have hs := collinear_step_preserves_den_and_num weightFn h12
      exact ⟨ExactRat.eqv_trans ih.1 hs.1,
             fun d => ExactRat.eqv_trans (ih.2 d) (hs.2 d)⟩

/-- Full-frame multi-merge trace invariance: ANY sequence of collinear NoPeGist
    merges across arbitrary frame positions preserves the exact softmax denominator,
    exact softmax numerator, and exact normalized softmax attention output vector! -/
theorem nope_gist_collinear_trace_exact {D : Nat}
    (weightFn : (Fin D → ExactRat) → ExactRat)
    {f0 fn : List (NoPeGistWell D)}
    (htrace : CollinearMergeTrace f0 fn)
    (hden_pos : 0 < (frameAttnDen weightFn f0).num) :
    ExactRat.eqv (frameAttnDen weightFn fn) (frameAttnDen weightFn f0) ∧
    (∀ d : Fin D, ExactRat.eqv (frameAttnNum weightFn fn d) (frameAttnNum weightFn f0 d)) ∧
    ∃ (hden_fn_pos : 0 < (frameAttnDen weightFn fn).num),
      ∀ d : Fin D,
        ExactRat.eqv
          (ExactRat.divPos (frameAttnNum weightFn fn d) (frameAttnDen weightFn fn) hden_fn_pos)
          (ExactRat.divPos (frameAttnNum weightFn f0 d) (frameAttnDen weightFn f0) hden_pos) := by
  have hdn := collinear_trace_preserves_den_and_num weightFn htrace
  have hpos_fn : 0 < (frameAttnDen weightFn fn).num :=
    ExactRat.pos_num_of_eqv (ExactRat.eqv_symm hdn.1) hden_pos
  refine ⟨hdn.1, hdn.2, hpos_fn, ?_⟩
  intro d
  exact ExactRat.divPos_congr_eqv hpos_fn hden_pos (hdn.2 d) hdn.1


-- ============================================================================
-- Section 5: Unified Wave 5 Muse Glimmer 1.5 Master Certification Theorem
-- ============================================================================

/-- Unified Wave 5 Master Certification Theorem bundling all 4 pillars:
    1. Cascaded DFlash-2 exact `0.0 KL` parity + causal transitive 64-bit bitmask.
    2. RadixCoW strict `:8085`/`:8086` tier isolation + zero-UAF eviction + SWA-2048 resume.
    3. OrbitalQSA 3-level `4M` bounds safety + monotonic recall + `:8085` fail-closed guard.
    4. NoPeGist exact mass conservation (`4M` stream) + exact collinear softmax invariance. -/
theorem wave5_muse_glimmer_master_cert
    {Tok Tape Hash Val : Type} [DecidableEq Tok] [DecidableEq Hash] {D : Nat}
    -- Pillar 1 inputs
    (T : CascadeTree Tok)
    (targetDraw : List Tok → Tape → Tok)
    (u : Nat → Tape)
    (prompt : List Tok)
    (nodeIdx : Nat) (hnode : nodeIdx < T.size)
    -- Pillar 2 inputs
    (seedFn : UInt64 → Hash) (stepFn : Hash → Tok → Hash)
    (hdom : DomainSeparatedHash Tok Hash seedFn stepFn)
    (pLossless pSuper : List Tok)
    (superTable : List (Hash × Val))
    (h_super_only : ∀ e ∈ superTable, ∃ p, e.1 = rollingChainHash seedFn stepFn TIER_ID_SUPERLUMINAL p)
    (cowState : RadixCoWState)
    (h_ref : RefCountInvariant cowState)
    (h_uniq : UniquePhysBlocks cowState)
    (evictId : Nat) (evictNode : RadixNode)
    (h_evict : cowState.nodes evictId = some evictNode ∧
               evictNode.isLeaf = true ∧ evictNode.refCount = 0)
    (streamToks : Nat → Tok) (ckpts : List Nat) (ckptRing : Nat → SwaRing Tok)
    (h_saved_valid : ∀ c ∈ ckpts, SwaRingValid streamToks c (ckptRing c))
    (hitLen : Nat) (h_has_ckpt : ∃ c ∈ ckpts, c ≤ hitLen)
    -- Pillar 3 inputs
    (qsa forced : List Nat) (n_l1_blks max_total_sel : Nat)
    (attnW : Nat → Nat)
    (seq_len threshold : Nat) (tier_magic : UInt32)
    -- Pillar 4 inputs
    (gistStream4m : List (NoPeGistWell D))
    (h_4m_stream : NoPeGistStreamTrace MAX_4M_TOKENS gistStream4m)
    (weightFn : (Fin D → ExactRat) → ExactRat)
    (f0 fn : List (NoPeGistWell D))
    (h_collinear : CollinearMergeTrace f0 fn)
    (h_den_pos : 0 < (frameAttnDen weightFn f0).num) :
    -- Pillar 1 guarantees (exact rollout equivalence => KL=0 corollary)
    (cascadeTreeVerify T targetDraw u prompt =
       seqTargetRollout targetDraw u prompt (cascadeTreeVerify T targetDraw u prompt).length ∧
     u64BitSet (ancestorMask T nodeIdx hnode) nodeIdx = true ∧
     (ancestorMask T nodeIdx hnode >>> 32) = 0) ∧
    -- Pillar 2 guarantees
    (radixLookup superTable (rollingChainHash seedFn stepFn TIER_ID_LOSSLESS pLossless) = none ∧
     ¬ IsActivePhysBlock cowState evictNode.physBlock ∧
     snapCheckpoint ckpts hitLen ≤ hitLen) ∧
    -- Pillar 3 guarantees
    ((∀ b ∈ orbitalUnionClamped qsa forced n_l1_blks max_total_sel, b < n_l1_blks) ∧
     (orbitalUnionClamped qsa forced n_l1_blks max_total_sel).Nodup ∧
     (orbitalUnionClamped qsa forced n_l1_blks max_total_sel).length ≤ max_total_sel ∧
     attentionMass attnW (dedupKeepFirst qsa) ≤
       attentionMass attnW (dedupKeepFirst (qsa ++ forced)) ∧
     qsa4mOrbitalGuard true seq_len threshold tier_magic = false) ∧
    -- Pillar 4 guarantees
    (frameMass gistStream4m = 4194304 ∧
     ExactRat.eqv (frameAttnDen weightFn fn) (frameAttnDen weightFn f0) ∧
     (∀ d : Fin D, ExactRat.eqv (frameAttnNum weightFn fn d) (frameAttnNum weightFn f0 d))) := by
  have p1a := cascade_tree_verify_exact T targetDraw u prompt
  have p1b := cascade_mask_transitive_and_causal T nodeIdx hnode
  have p2a := radix_tier_isolation seedFn stepFn hdom pLossless pSuper superTable h_super_only
  have p2b := radix_cow_eviction_safety cowState h_ref h_uniq evictId evictNode h_evict
  have p2c := swa_checkpoint_exact_resume streamToks ckpts ckptRing h_saved_valid hitLen h_has_ckpt
  have p3a := qsa4m_orbital_union_bounds qsa forced n_l1_blks max_total_sel
  have p3b := qsa4m_orbital_union_monotonic_recall attnW qsa forced
  have p3c := lossless_8085_qsa4m_disabled seq_len threshold tier_magic
  have p4a := nope_gist_mass_conservation_4m h_4m_stream
  have p4b := nope_gist_collinear_trace_exact weightFn h_collinear h_den_pos
  exact ⟨
    ⟨p1a.2.2, p1b.1, p1b.2.2.2.1.1⟩,
    ⟨p2a.2, p2b.2.1, p2c.1⟩,
    ⟨p3a.1, p3a.2.1, p3a.2.2.1, p3b.1, p3c⟩,
    ⟨p4a, p4b.1, p4b.2.1⟩
  ⟩

end NeuTRGlimmerWave5Cert

-- ============================================================================
-- Section 6: Machine-Checked Axiom Audit (Confirm ZERO `sorryAx`, ZERO custom)
-- ============================================================================
#print axioms NeuTRGlimmerWave5Cert.cascade_tree_acyclic
#print axioms NeuTRGlimmerWave5Cert.cascade_tree_depth_le_31
#print axioms NeuTRGlimmerWave5Cert.cascade_tree_verify_exact
#print axioms NeuTRGlimmerWave5Cert.cascade_tree_verify_greedy_exact
#print axioms NeuTRGlimmerWave5Cert.cascade_multi_round_exact
#print axioms NeuTRGlimmerWave5Cert.cascade_mask_transitive_and_causal
#print axioms NeuTRGlimmerWave5Cert.radix_tier_isolation
#print axioms NeuTRGlimmerWave5Cert.radix_cow_eviction_safety
#print axioms NeuTRGlimmerWave5Cert.swa_checkpoint_exact_resume
#print axioms NeuTRGlimmerWave5Cert.qsa4m_orbital_union_bounds
#print axioms NeuTRGlimmerWave5Cert.qsa4m_orbital_union_monotonic_recall
#print axioms NeuTRGlimmerWave5Cert.qsa4m_orbital_union_clamped_monotonic_recall
#print axioms NeuTRGlimmerWave5Cert.lossless_8085_qsa4m_disabled
#print axioms NeuTRGlimmerWave5Cert.nope_gist_mass_conservation
#print axioms NeuTRGlimmerWave5Cert.nope_gist_mass_conservation_4m
#print axioms NeuTRGlimmerWave5Cert.nope_gist_collinear_attention_exact
#print axioms NeuTRGlimmerWave5Cert.nope_gist_collinear_trace_exact
#print axioms NeuTRGlimmerWave5Cert.wave5_muse_glimmer_master_cert
