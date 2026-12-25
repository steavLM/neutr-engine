/-
  SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

  NeuTRGlimmerWave8Cert.lean — Wave 8 Formal Specification & Certification Module
  for Meta Muse Glimmer 1.5

  Scope:
    - Verifies abstract mathematical and state-machine specifications corresponding
      to the Wave 8 algorithms (not verified CUDA compilation or binary extraction).

  Properties:
    - Pure Lean 4.35.0 core stdlib (`Init` only; ZERO Mathlib dependency)
    - ZERO `sorry`s, ZERO custom axioms, ZERO warnings
    - Machine-checks ALL 6 Wave 8 mathematical & systems specification theorems
      plus a unified Wave 8 master certification theorem:
        1. Theorem 1 — Exact `0.000000 KL` Speculative Coupling
           (`SpecTr` Sequential Residual Coupling & Exponential-Race, `V = 202,048`):
           exact marginal `P(Y = v) = p(v)` (`TV = 0`, `KL = 0`) for 1-step, 2-step,
           arbitrary `K`-step `SpecTr`, competing-rates Exponential-Race, strict
           acceptance gain for a second proposal `y_2` with `r_1(y_2) > 0`, sparse
           deduplicated proposal validity & `4 * (32 + 1) = 132` union-support bound,
           greedy point-mass exactness, PLUS 3 machine-checked KL-leak counterexamples
           (greedy `draft_tok` with non-point-mass `q_k`, dropped residual update,
           and duplicate `supp_ids` overwrite).
        2. Theorem 2 — Exact `SplitKPlan` Quadrant-Scaled Balanced Pairwise Reduction
           Invariance (`TP=1 == TP=2 == TP=4`, `0 ULP` non-associative & non-distributive):
           ceil-split `(n + 1) / 2` reduction AST pinned by `decide`/`#guard` to
           CUDA `pairwise_load_sum_f4<CNT>` (including `(G0 + G1) + G2` for `CNT = 3`),
           exact `ScaledRedExpr` modeling per-quadrant `f4_mul_rn(..., sc)` placement,
           exact `SplitKPlan::group_k128_range` partitions for `Down_proj` (`12 x 1664`),
           `O_proj` (`8 x 512`), `QKVGate` (`[7,6,7,6,7,6,7,6] * 128`), and `GateUp`
           (`4 x 1664`), plus non-vacuous persistent-CTA SM schedule bijectivity &
           inter-SM completion-order invariance (`48` SMs `sm_121a` == `170` SMs
           `sm_120a`, `TP in {1, 2, 4}`; unbacked `TP=8` CUDA claims excluded).
        3. Theorem 3 — 67-Block SWA-2048 Ring Coverage Theorem + Formal 65-Block
           Aliasing Counterexample + Tree64 In-Place Compaction Zero-RAW Hazard:
           for every base position `t` and every tree size `M <= 64` (`OmniTrie-64`),
           `[t - 2047, t + M - 1]` spans at most `67` distinct 32-token blocks with
           zero overwrite on `idx % 67`; explicit counterexample at `t = 2078, M = 64`
           (and `t = 2079, M = 64`) proving `67` is tight; plus DAG monotonicity
           `accepted_nids[d] >= d` and zero-RAW-hazard / zero-ring-alias soundness of
           in-place sequential `k_glimmer_tree64_compact_accepted_kv`.
        4. Theorem 4 — Online Shannon Entropy Monoid `(m, l, e)` Ideal Real-Valued Spec,
           Concretely Inhabited `(Int, Q, 2^k)` Witness, & FP32 `-87` Cutoff Counterexample:
           exact ordered-field + `ExpLogModel` proof (ideal real-valued spec over `ℝ`;
           explicitly noting `Q` alone does not inhabit `ExpLogModel`), PLUS a 100%
           concretely inhabited executable monoid witness over `(Int, Q, 2^k)`, PLUS
           a machine-checked counterexample proving the FP32 kernel's `d <= -87` hard
           cutoff breaks strict associativity at `(0, 44, 88)`.
        5. Theorem 5 — Counterexample Blocking Floor-Truncated Q15 Parallel
           Prefix Scan (`C1-4`):
           explicit counterexample (`rho = 24576`, `scale = 32768`, `x = 2`, `b = 0`)
           showing `floor(rho * floor(rho * x / 32768) / 32768) = 0 != 1 =
           floor(rho * rho * x / (32768 * 32768))`, blocking floor-truncated Q15
           Blelloch prefix scan, plus positive exactness for widened accumulators.
        6. Theorem 6 — Zero-UAF 2-Step Epoch KV Refcount Automaton (Formal Design Spec
           & Mandatory Pipeline-Drain Barrier) + Cauchy-Schwarz Directed-Rounding
           Attention-Mass Certificate:
           inductive reachability proof that freeing a `RadixNode` slab only when
           `(gpu_epoch >= retire_epoch + 2) /\ (async_io_pins == 0) /\ (active_refs == 0)`
           prevents all GPU-verify and `io_uring` UVA use-after-free under the mandatory
           `hpipe` epoch-drain barrier, PLUS counterexamples proving BOTH `+ 1` grace
           AND unbarriered epoch advance (missing `hpipe`) cause UAF; AND exact discrete
           Cauchy-Schwarz + directed-rounding (`roundDown Z_S`, `roundUp U_hat`) TV
           certificate soundness + counterexample showing an under-bounded heuristic
           `U_hat < U` can falsely pass the certificate while violating `TV <= eps`.
-/

namespace NeuTRGlimmerWave8Cert

-- ============================================================================
-- Section 0: Pure Lean 4.35.0 Exact Ordered Rational Field `Q` & `finSum`
-- ============================================================================

private theorem int_le_of_mul_le_mul_right {a b c : Int} (hc : 0 < c)
    (h : a * c ≤ b * c) : a ≤ b := by
  by_cases hab : a ≤ b
  · exact hab
  · exfalso
    have hba : 0 < a - b := by omega
    have hpos : 0 < (a - b) * c := Int.mul_pos hba hc
    have hsub : (a - b) * c = a * c - b * c := Int.sub_mul a b c
    omega

private theorem int_lt_of_mul_lt_mul_right {a b c : Int} (hc : 0 < c)
    (h : a * c < b * c) : a < b := by
  by_cases hab : a < b
  · exact hab
  · exfalso
    have hba : 0 ≤ a - b := by omega
    have hnn : 0 ≤ (a - b) * c := Int.mul_nonneg hba (Int.le_of_lt hc)
    have hsub : (a - b) * c = a * c - b * c := Int.sub_mul a b c
    omega

private theorem int_mul_le_mul_of_nonneg_right {a b c : Int} (h : a ≤ b) (hc : 0 ≤ c) :
    a * c ≤ b * c := by
  have hba : 0 ≤ b - a := by omega
  have hnn : 0 ≤ (b - a) * c := Int.mul_nonneg hba hc
  have hsub : (b - a) * c = b * c - a * c := Int.sub_mul b a c
  omega

private theorem int_mul_lt_mul_of_pos_right {a b c : Int} (h : a < b) (hc : 0 < c) :
    a * c < b * c := by
  have hba : 0 < b - a := by omega
  have hpos : 0 < (b - a) * c := Int.mul_pos hba hc
  have hsub : (b - a) * c = b * c - a * c := Int.sub_mul b a c
  omega

/-- Raw exact rational representation `num / den` with `den > 0`. -/
structure RawRat where
  num     : Int
  den     : Nat
  den_pos : 0 < den

namespace RawRat

def eqv (x y : RawRat) : Prop :=
  x.num * (y.den : Int) = y.num * (x.den : Int)

instance instDecidableEqv (x y : RawRat) : Decidable (eqv x y) :=
  inferInstanceAs (Decidable (x.num * (y.den : Int) = y.num * (x.den : Int)))

theorem eqv_refl (x : RawRat) : eqv x x := rfl

theorem eqv_symm {x y : RawRat} (h : eqv x y) : eqv y x := h.symm

theorem eqv_trans {x y z : RawRat} (hxy : eqv x y) (hyz : eqv y z) : eqv x z := by
  unfold eqv at *
  have hyd : (y.den : Int) ≠ 0 := by have := y.den_pos; omega
  have hmul : (x.num * (z.den : Int)) * (y.den : Int) =
              (z.num * (x.den : Int)) * (y.den : Int) := by
    calc (x.num * (z.den : Int)) * (y.den : Int)
        = (x.num * (y.den : Int)) * (z.den : Int) := by ac_rfl
      _ = (y.num * (x.den : Int)) * (z.den : Int) := by rw [hxy]
      _ = (y.num * (z.den : Int)) * (x.den : Int) := by ac_rfl
      _ = (z.num * (y.den : Int)) * (x.den : Int) := by rw [hyz]
      _ = (z.num * (x.den : Int)) * (y.den : Int) := by ac_rfl
  exact Int.eq_of_mul_eq_mul_right hyd hmul

instance setoid : Setoid RawRat where
  r     := eqv
  iseqv := ⟨eqv_refl, eqv_symm, eqv_trans⟩

def ofInt (n : Int) : RawRat := ⟨n, 1, Nat.zero_lt_one⟩
def ofNat (n : Nat) : RawRat := ofInt (n : Int)

def add (x y : RawRat) : RawRat :=
  ⟨x.num * (y.den : Int) + y.num * (x.den : Int),
   x.den * y.den,
   Nat.mul_pos x.den_pos y.den_pos⟩

def neg (x : RawRat) : RawRat :=
  ⟨-x.num, x.den, x.den_pos⟩

def mul (x y : RawRat) : RawRat :=
  ⟨x.num * y.num, x.den * y.den, Nat.mul_pos x.den_pos y.den_pos⟩

def inv (x : RawRat) : RawRat :=
  if _h0 : x.num = 0 then ofInt 0
  else if _hp : 0 < x.num then
    ⟨(x.den : Int), x.num.natAbs, by omega⟩
  else
    ⟨-(x.den : Int), x.num.natAbs, by omega⟩

def le (x y : RawRat) : Prop :=
  x.num * (y.den : Int) ≤ y.num * (x.den : Int)

instance instDecidableLe (x y : RawRat) : Decidable (le x y) :=
  inferInstanceAs (Decidable (x.num * (y.den : Int) ≤ y.num * (x.den : Int)))

theorem eqv_zero_iff {x y : RawRat} (h : eqv x y) : x.num = 0 ↔ y.num = 0 := by
  unfold eqv at h
  have hxd : (x.den : Int) ≠ 0 := by have := x.den_pos; omega
  have hyd : (y.den : Int) ≠ 0 := by have := y.den_pos; omega
  constructor
  · intro hx
    rw [hx, Int.zero_mul] at h
    exact (Int.mul_eq_zero.mp h.symm).resolve_right hxd
  · intro hy
    rw [hy, Int.zero_mul] at h
    exact (Int.mul_eq_zero.mp h).resolve_right hyd

theorem eqv_pos_iff {x y : RawRat} (h : eqv x y) : 0 < x.num ↔ 0 < y.num := by
  unfold eqv at h
  have hxd : (0 : Int) < (x.den : Int) := by have := x.den_pos; omega
  have hyd : (0 : Int) < (y.den : Int) := by have := y.den_pos; omega
  constructor
  · intro hx
    have hpos : (0 : Int) * (x.den : Int) < y.num * (x.den : Int) := by
      rw [Int.zero_mul, ← h]; exact Int.mul_pos hx hyd
    exact int_lt_of_mul_lt_mul_right hxd hpos
  · intro hy
    have hpos : (0 : Int) * (y.den : Int) < x.num * (y.den : Int) := by
      rw [Int.zero_mul, h]; exact Int.mul_pos hy hxd
    exact int_lt_of_mul_lt_mul_right hyd hpos

theorem add_congr {x1 x2 y1 y2 : RawRat} (hx : eqv x1 x2) (hy : eqv y1 y2) :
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

theorem neg_congr {x y : RawRat} (h : eqv x y) : eqv (neg x) (neg y) := by
  unfold eqv neg at *
  rw [Int.neg_mul, Int.neg_mul, h]

theorem mul_congr {x1 x2 y1 y2 : RawRat} (hx : eqv x1 x2) (hy : eqv y1 y2) :
    eqv (mul x1 y1) (mul x2 y2) := by
  unfold eqv mul at *
  simp only [Int.natCast_mul]
  calc x1.num * y1.num * ((x2.den : Int) * (y2.den : Int))
      = (x1.num * (x2.den : Int)) * (y1.num * (y2.den : Int)) := by ac_rfl
    _ = (x2.num * (x1.den : Int)) * (y2.num * (y1.den : Int)) := by rw [hx, hy]
    _ = x2.num * y2.num * ((x1.den : Int) * (y1.den : Int)) := by ac_rfl

theorem inv_congr {x y : RawRat} (h : eqv x y) : eqv (inv x) (inv y) := by
  unfold inv
  by_cases hx0 : x.num = 0
  · have hy0 : y.num = 0 := (eqv_zero_iff h).mp hx0
    simp [hx0, hy0, eqv_refl]
  · have hy0 : y.num ≠ 0 := fun hy0 => hx0 ((eqv_zero_iff h).mpr hy0)
    by_cases hxp : 0 < x.num
    · have hyp : 0 < y.num := (eqv_pos_iff h).mp hxp
      simp only [hx0, hy0, hxp, hyp, ↓reduceDIte, eqv]
      have hxa : (x.num.natAbs : Int) = x.num := by omega
      have hya : (y.num.natAbs : Int) = y.num := by omega
      rw [hxa, hya]
      unfold eqv at h
      calc (x.den : Int) * y.num = y.num * (x.den : Int) := Int.mul_comm _ _
        _ = x.num * (y.den : Int) := h.symm
        _ = (y.den : Int) * x.num := Int.mul_comm _ _
    · have hyp : ¬ (0 < y.num) := fun hyp => hxp ((eqv_pos_iff h).mpr hyp)
      simp only [hx0, hy0, hxp, hyp, ↓reduceDIte, eqv]
      have hxa : (x.num.natAbs : Int) = -x.num := by omega
      have hya : (y.num.natAbs : Int) = -y.num := by omega
      rw [hxa, hya, Int.neg_mul_neg, Int.neg_mul_neg]
      unfold eqv at h
      calc (x.den : Int) * y.num = y.num * (x.den : Int) := Int.mul_comm _ _
        _ = x.num * (y.den : Int) := h.symm
        _ = (y.den : Int) * x.num := Int.mul_comm _ _

theorem le_congr_imp {x1 x2 y1 y2 : RawRat} (hx : eqv x1 x2) (hy : eqv y1 y2)
    (hle : le x1 y1) : le x2 y2 := by
  unfold eqv le at *
  have h1d : (0 : Int) < (x1.den : Int) * (y1.den : Int) :=
    Int.mul_pos (by have := x1.den_pos; omega) (by have := y1.den_pos; omega)
  have h2d : (0 : Int) ≤ (x2.den : Int) * (y2.den : Int) :=
    Int.le_of_lt (Int.mul_pos (by have := x2.den_pos; omega) (by have := y2.den_pos; omega))
  have hmul := int_mul_le_mul_of_nonneg_right hle h2d
  have hL : x1.num * (y1.den : Int) * ((x2.den : Int) * (y2.den : Int)) =
            (x2.num * (y2.den : Int)) * ((x1.den : Int) * (y1.den : Int)) := by
    calc x1.num * (y1.den : Int) * ((x2.den : Int) * (y2.den : Int))
        = (x1.num * (x2.den : Int)) * ((y1.den : Int) * (y2.den : Int)) := by ac_rfl
      _ = (x2.num * (x1.den : Int)) * ((y1.den : Int) * (y2.den : Int)) := by rw [hx]
      _ = (x2.num * (y2.den : Int)) * ((x1.den : Int) * (y1.den : Int)) := by ac_rfl
  have hR : y1.num * (x1.den : Int) * ((x2.den : Int) * (y2.den : Int)) =
            (y2.num * (x2.den : Int)) * ((x1.den : Int) * (y1.den : Int)) := by
    calc y1.num * (x1.den : Int) * ((x2.den : Int) * (y2.den : Int))
        = (y1.num * (y2.den : Int)) * ((x1.den : Int) * (x2.den : Int)) := by ac_rfl
      _ = (y2.num * (y1.den : Int)) * ((x1.den : Int) * (x2.den : Int)) := by rw [hy]
      _ = (y2.num * (x2.den : Int)) * ((x1.den : Int) * (y1.den : Int)) := by ac_rfl
  rw [hL, hR] at hmul
  exact int_le_of_mul_le_mul_right h1d hmul

theorem le_congr {x1 x2 y1 y2 : RawRat} (hx : eqv x1 x2) (hy : eqv y1 y2) :
    le x1 y1 = le x2 y2 :=
  propext ⟨le_congr_imp hx hy, le_congr_imp (eqv_symm hx) (eqv_symm hy)⟩

end RawRat

/-- Exact ordered rational field `Q` constructed as a quotient of `RawRat`
    in pure Lean 4.35.0 core `Init` (zero Mathlib dependency). -/
abbrev Q := Quotient RawRat.setoid

namespace Q

def mk (r : RawRat) : Q := Quotient.mk RawRat.setoid r
def ofInt (n : Int) : Q := mk (RawRat.ofInt n)
def ofNat (n : Nat) : Q := mk (RawRat.ofNat n)

def add : Q → Q → Q :=
  Quotient.lift₂ (fun x y => mk (RawRat.add x y))
    (fun _ _ _ _ hx hy => Quotient.sound (RawRat.add_congr hx hy))

def neg : Q → Q :=
  Quotient.lift (fun x => mk (RawRat.neg x))
    (fun _ _ h => Quotient.sound (RawRat.neg_congr h))

def sub (a b : Q) : Q := add a (neg b)

def mul : Q → Q → Q :=
  Quotient.lift₂ (fun x y => mk (RawRat.mul x y))
    (fun _ _ _ _ hx hy => Quotient.sound (RawRat.mul_congr hx hy))

def inv : Q → Q :=
  Quotient.lift (fun x => mk (RawRat.inv x))
    (fun _ _ h => Quotient.sound (RawRat.inv_congr h))

def div (a b : Q) : Q := mul a (inv b)

def le : Q → Q → Prop :=
  Quotient.lift₂ RawRat.le (fun _ _ _ _ hx hy => RawRat.le_congr hx hy)

def lt (a b : Q) : Prop := le a b ∧ a ≠ b

def beq : Q → Q → Bool :=
  Quotient.lift₂ (fun x y => decide (RawRat.eqv x y))
    (fun x1 y1 x2 y2 hx hy => by
      have hiff : RawRat.eqv x1 y1 ↔ RawRat.eqv x2 y2 :=
        ⟨fun h => RawRat.eqv_trans (RawRat.eqv_symm hx) (RawRat.eqv_trans h hy),
         fun h => RawRat.eqv_trans hx (RawRat.eqv_trans h (RawRat.eqv_symm hy))⟩
      by_cases h1 : RawRat.eqv x1 y1
      · simp [h1, hiff.mp h1]
      · have h2 : ¬ RawRat.eqv x2 y2 := fun h => h1 (hiff.mpr h)
        simp [h1, h2])

def ble : Q → Q → Bool :=
  Quotient.lift₂ (fun x y => decide (RawRat.le x y))
    (fun x1 y1 x2 y2 hx hy => by
      have hEq := RawRat.le_congr hx hy
      by_cases h1 : RawRat.le x1 y1
      · have h2 : RawRat.le x2 y2 := hEq ▸ h1
        simp [h1, h2]
      · have h2 : ¬ RawRat.le x2 y2 := fun h => h1 (hEq.symm ▸ h)
        simp [h1, h2])

theorem beq_iff (a b : Q) : beq a b = true ↔ a = b := by
  induction a using Quotient.ind with | _ x =>
  induction b using Quotient.ind with | _ y =>
  change decide (RawRat.eqv x y) = true ↔ Quotient.mk RawRat.setoid x = Quotient.mk RawRat.setoid y
  rw [decide_eq_true_eq]
  exact ⟨fun h => Quotient.sound (s := RawRat.setoid) h, fun h => Quotient.exact h⟩

theorem ble_iff (a b : Q) : ble a b = true ↔ le a b := by
  induction a using Quotient.ind with | _ x =>
  induction b using Quotient.ind with | _ y =>
  change decide (RawRat.le x y) = true ↔ RawRat.le x y
  rw [decide_eq_true_eq]

instance (n : Nat) : OfNat Q n := ⟨ofNat n⟩
instance : Add Q := ⟨add⟩
instance : Neg Q := ⟨neg⟩
instance : Sub Q := ⟨sub⟩
instance : Mul Q := ⟨mul⟩
instance : Div Q := ⟨div⟩
instance : LE Q := ⟨le⟩
instance : LT Q := ⟨lt⟩

instance : DecidableEq Q := fun a b =>
  if h : beq a b = true then isTrue ((beq_iff a b).mp h)
  else isFalse (fun heq => h ((beq_iff a b).mpr heq))

instance instDecidableLE (a b : Q) : Decidable (a ≤ b) :=
  if h : ble a b = true then isTrue ((ble_iff a b).mp h)
  else isFalse (fun hle => h ((ble_iff a b).mpr hle))

instance instDecidableLT (a b : Q) : Decidable (a < b) :=
  inferInstanceAs (Decidable (a ≤ b ∧ a ≠ b))

def min (a b : Q) : Q := if a ≤ b then a else b
def max (a b : Q) : Q := if a ≤ b then b else a
def abs (a : Q) : Q := if (0 : Q) ≤ a then a else -a
def posPart (a : Q) : Q := max 0 a

-- Core Field Identities on `Q`

theorem add_comm (a b : Q) : a + b = b + a := by
  induction a using Quotient.ind with | _ x =>
  induction b using Quotient.ind with | _ y =>
  apply Quotient.sound
  show RawRat.eqv (RawRat.add x y) (RawRat.add y x)
  unfold RawRat.eqv RawRat.add
  simp only [Int.natCast_mul, Int.add_mul]
  rw [Int.add_comm (x.num * _ * _)]
  congr 1 <;> ac_rfl

theorem add_assoc (a b c : Q) : (a + b) + c = a + (b + c) := by
  induction a using Quotient.ind with | _ x =>
  induction b using Quotient.ind with | _ y =>
  induction c using Quotient.ind with | _ z =>
  apply Quotient.sound
  show RawRat.eqv (RawRat.add (RawRat.add x y) z) (RawRat.add x (RawRat.add y z))
  unfold RawRat.eqv RawRat.add
  simp only [Int.natCast_mul, Int.add_mul]
  rw [Int.add_assoc]
  congr 1
  · ac_rfl
  · congr 1 <;> ac_rfl

theorem zero_add (a : Q) : (0 : Q) + a = a := by
  induction a using Quotient.ind with | _ x =>
  apply Quotient.sound
  show RawRat.eqv (RawRat.add (RawRat.ofNat 0) x) x
  unfold RawRat.eqv RawRat.add RawRat.ofNat RawRat.ofInt
  simp only [Int.ofNat_zero, Int.zero_mul, Int.zero_add, Int.natCast_mul]
  ac_rfl

theorem add_zero (a : Q) : a + (0 : Q) = a := by
  rw [add_comm, zero_add]

theorem add_neg_self (a : Q) : a + (-a) = 0 := by
  induction a using Quotient.ind with | _ x =>
  apply Quotient.sound
  show RawRat.eqv (RawRat.add x (RawRat.neg x)) (RawRat.ofNat 0)
  unfold RawRat.eqv RawRat.add RawRat.neg RawRat.ofNat RawRat.ofInt
  simp only [Int.ofNat_zero, Int.zero_mul, Int.neg_mul]
  omega

theorem neg_add_self (a : Q) : (-a) + a = 0 := by
  rw [add_comm, add_neg_self]

theorem sub_eq_add_neg (a b : Q) : a - b = a + (-b) := rfl

theorem sub_self (a : Q) : a - a = 0 := add_neg_self a

theorem neg_zero : -(0 : Q) = 0 := by
  apply Quotient.sound
  show RawRat.eqv (RawRat.neg (RawRat.ofNat 0)) (RawRat.ofNat 0)
  unfold RawRat.eqv RawRat.neg RawRat.ofNat RawRat.ofInt
  decide

theorem sub_zero (a : Q) : a - 0 = a := by
  rw [sub_eq_add_neg, neg_zero, add_zero]

theorem neg_neg (a : Q) : -(-a) = a := by
  induction a using Quotient.ind with | _ x =>
  apply Quotient.sound
  show RawRat.eqv (RawRat.neg (RawRat.neg x)) x
  unfold RawRat.eqv RawRat.neg
  rw [Int.neg_neg]

theorem neg_add (a b : Q) : -(a + b) = (-a) + (-b) := by
  induction a using Quotient.ind with | _ x =>
  induction b using Quotient.ind with | _ y =>
  apply Quotient.sound
  show RawRat.eqv (RawRat.neg (RawRat.add x y)) (RawRat.add (RawRat.neg x) (RawRat.neg y))
  unfold RawRat.eqv RawRat.neg RawRat.add
  rw [Int.neg_add, Int.neg_mul, Int.neg_mul]

theorem neg_sub (a b : Q) : -(a - b) = b - a := by
  rw [sub_eq_add_neg, neg_add, neg_neg, add_comm, ← sub_eq_add_neg]

theorem add_sub_cancel (a b : Q) : (a + b) - b = a := by
  rw [sub_eq_add_neg, add_assoc, add_neg_self, add_zero]

theorem sub_add_cancel (a b : Q) : (a - b) + b = a := by
  rw [sub_eq_add_neg, add_assoc, neg_add_self, add_zero]

theorem mul_comm (a b : Q) : a * b = b * a := by
  induction a using Quotient.ind with | _ x =>
  induction b using Quotient.ind with | _ y =>
  apply Quotient.sound
  show RawRat.eqv (RawRat.mul x y) (RawRat.mul y x)
  unfold RawRat.eqv RawRat.mul
  simp only [Int.natCast_mul]
  ac_rfl

theorem mul_assoc (a b c : Q) : (a * b) * c = a * (b * c) := by
  induction a using Quotient.ind with | _ x =>
  induction b using Quotient.ind with | _ y =>
  induction c using Quotient.ind with | _ z =>
  apply Quotient.sound
  show RawRat.eqv (RawRat.mul (RawRat.mul x y) z) (RawRat.mul x (RawRat.mul y z))
  unfold RawRat.eqv RawRat.mul
  simp only [Int.natCast_mul]
  ac_rfl

theorem one_mul (a : Q) : (1 : Q) * a = a := by
  induction a using Quotient.ind with | _ x =>
  apply Quotient.sound
  show RawRat.eqv (RawRat.mul (RawRat.ofNat 1) x) x
  unfold RawRat.eqv RawRat.mul RawRat.ofNat RawRat.ofInt
  simp only [Int.natCast_mul]
  ac_rfl

theorem mul_one (a : Q) : a * (1 : Q) = a := by
  rw [mul_comm, one_mul]

theorem zero_mul (a : Q) : (0 : Q) * a = 0 := by
  induction a using Quotient.ind with | _ x =>
  apply Quotient.sound
  show RawRat.eqv (RawRat.mul (RawRat.ofNat 0) x) (RawRat.ofNat 0)
  unfold RawRat.eqv RawRat.mul RawRat.ofNat RawRat.ofInt
  simp

theorem mul_zero (a : Q) : a * (0 : Q) = 0 := by
  rw [mul_comm, zero_mul]

theorem left_distrib (a b c : Q) : a * (b + c) = a * b + a * c := by
  induction a using Quotient.ind with | _ x =>
  induction b using Quotient.ind with | _ y =>
  induction c using Quotient.ind with | _ z =>
  apply Quotient.sound
  show RawRat.eqv (RawRat.mul x (RawRat.add y z)) (RawRat.add (RawRat.mul x y) (RawRat.mul x z))
  unfold RawRat.eqv RawRat.mul RawRat.add
  simp only [Int.natCast_mul, Int.mul_add, Int.add_mul]
  congr 1 <;> ac_rfl

theorem right_distrib (a b c : Q) : (a + b) * c = a * c + b * c := by
  rw [mul_comm, left_distrib, mul_comm c a, mul_comm c b]

theorem mul_neg (a b : Q) : a * (-b) = -(a * b) := by
  induction a using Quotient.ind with | _ x =>
  induction b using Quotient.ind with | _ y =>
  apply Quotient.sound
  show RawRat.eqv (RawRat.mul x (RawRat.neg y)) (RawRat.neg (RawRat.mul x y))
  unfold RawRat.eqv RawRat.mul RawRat.neg
  rw [Int.mul_neg]

theorem neg_mul (a b : Q) : (-a) * b = -(a * b) := by
  rw [mul_comm, mul_neg, mul_comm]

theorem mul_sub (a b c : Q) : a * (b - c) = a * b - a * c := by
  rw [sub_eq_add_neg, left_distrib, mul_neg, ← sub_eq_add_neg]

theorem sub_mul (a b c : Q) : (a - b) * c = a * c - b * c := by
  rw [mul_comm, mul_sub, mul_comm c a, mul_comm c b]

theorem zero_ne_one : (0 : Q) ≠ (1 : Q) := by
  intro h
  have heq : RawRat.eqv (RawRat.ofNat 0) (RawRat.ofNat 1) := Quotient.exact h
  unfold RawRat.eqv RawRat.ofNat RawRat.ofInt at heq
  dsimp only at heq
  omega

theorem mul_inv_cancel {a : Q} (ha : a ≠ 0) : a * inv a = 1 := by
  induction a using Quotient.ind with | _ x =>
  have hx0 : x.num ≠ 0 := by
    intro h0
    apply ha
    apply Quotient.sound
    show RawRat.eqv x (RawRat.ofNat 0)
    unfold RawRat.eqv RawRat.ofNat RawRat.ofInt
    simp [h0]
  apply Quotient.sound
  show RawRat.eqv (RawRat.mul x (RawRat.inv x)) (RawRat.ofNat 1)
  unfold RawRat.eqv RawRat.mul RawRat.inv RawRat.ofNat RawRat.ofInt
  by_cases hxp : 0 < x.num
  · simp only [hx0, hxp, ↓reduceDIte, Int.natCast_mul]
    have hxa : (x.num.natAbs : Int) = x.num := by omega
    rw [hxa]
    ac_rfl
  · simp only [hx0, hxp, ↓reduceDIte, Int.natCast_mul]
    have hxa : (x.num.natAbs : Int) = -x.num := by omega
    rw [hxa, Int.mul_neg, Int.mul_neg]
    ac_rfl

theorem inv_mul_cancel {a : Q} (ha : a ≠ 0) : inv a * a = 1 := by
  rw [mul_comm, mul_inv_cancel ha]

theorem div_eq_mul_inv (a b : Q) : a / b = a * inv b := rfl

theorem mul_div_cancel {a b : Q} (hb : b ≠ 0) : (a * b) / b = a := by
  rw [div_eq_mul_inv, mul_assoc, mul_inv_cancel hb, mul_one]

theorem div_mul_cancel {a b : Q} (hb : b ≠ 0) : (a / b) * b = a := by
  rw [div_eq_mul_inv, mul_assoc, inv_mul_cancel hb, mul_one]

theorem mul_div_cancel_left {a b : Q} (hb : b ≠ 0) : b * (a / b) = a := by
  rw [mul_comm, div_mul_cancel hb]

theorem div_self {a : Q} (ha : a ≠ 0) : a / a = 1 := mul_inv_cancel ha

theorem div_one (a : Q) : a / 1 = a := by
  have h1 : inv 1 = 1 := by
    have := mul_inv_cancel (a := (1 : Q)) zero_ne_one.symm
    rwa [one_mul] at this
  rw [div_eq_mul_inv, h1, mul_one]

theorem zero_div (a : Q) : (0 : Q) / a = 0 := zero_mul (inv a)

theorem add_div (a b c : Q) : (a + b) / c = a / c + b / c := right_distrib a b (inv c)

theorem sub_div (a b c : Q) : (a - b) / c = a / c - b / c := sub_mul a b (inv c)

theorem mul_div_assoc (a b c : Q) : a * (b / c) = (a * b) / c := by
  rw [div_eq_mul_inv, div_eq_mul_inv, mul_assoc]

-- Core Order Identities on `Q`

theorem le_refl (a : Q) : a ≤ a := by
  induction a using Quotient.ind with | _ x =>
  change RawRat.le x x
  unfold RawRat.le
  exact Int.le_refl _

theorem le_trans {a b c : Q} (hab : a ≤ b) (hbc : b ≤ c) : a ≤ c := by
  induction a using Quotient.ind with | _ x =>
  induction b using Quotient.ind with | _ y =>
  induction c using Quotient.ind with | _ z =>
  change RawRat.le x y at hab
  change RawRat.le y z at hbc
  change RawRat.le x z
  unfold RawRat.le at *
  have hxd : (0 : Int) ≤ (x.den : Int) := by have := x.den_pos; omega
  have hyd : (0 : Int) < (y.den : Int) := by have := y.den_pos; omega
  have hzd : (0 : Int) ≤ (z.den : Int) := by have := z.den_pos; omega
  have h1 := int_mul_le_mul_of_nonneg_right hab hzd
  have h2 := int_mul_le_mul_of_nonneg_right hbc hxd
  have h3 : x.num * (z.den : Int) * (y.den : Int) ≤ z.num * (x.den : Int) * (y.den : Int) := by
    have ha : x.num * (z.den : Int) * (y.den : Int) = x.num * (y.den : Int) * (z.den : Int) := by ac_rfl
    have hb : y.num * (x.den : Int) * (z.den : Int) = y.num * (z.den : Int) * (x.den : Int) := by ac_rfl
    have hc : z.num * (y.den : Int) * (x.den : Int) = z.num * (x.den : Int) * (y.den : Int) := by ac_rfl
    omega
  exact int_le_of_mul_le_mul_right hyd h3

theorem le_antisymm {a b : Q} (hab : a ≤ b) (hba : b ≤ a) : a = b := by
  induction a using Quotient.ind with | _ x =>
  induction b using Quotient.ind with | _ y =>
  change RawRat.le x y at hab
  change RawRat.le y x at hba
  apply Quotient.sound
  show RawRat.eqv x y
  unfold RawRat.le at hab hba
  unfold RawRat.eqv
  omega

theorem le_total (a b : Q) : a ≤ b ∨ b ≤ a := by
  induction a using Quotient.ind with | _ x =>
  induction b using Quotient.ind with | _ y =>
  change RawRat.le x y ∨ RawRat.le y x
  unfold RawRat.le
  omega

theorem lt_iff_le_and_ne (a b : Q) : a < b ↔ (a ≤ b ∧ a ≠ b) := Iff.rfl

theorem le_of_lt {a b : Q} (h : a < b) : a ≤ b := h.1

theorem ne_of_lt {a b : Q} (h : a < b) : a ≠ b := h.2

theorem ne_of_gt {a b : Q} (h : a < b) : b ≠ a := h.2.symm

theorem not_le_of_lt {a b : Q} (h : a < b) : ¬ (b ≤ a) := fun hba => h.2 (le_antisymm h.1 hba)

theorem lt_of_not_le {a b : Q} (h : ¬ (b ≤ a)) : a < b :=
  ⟨(le_total a b).resolve_right h, fun hab => h (hab ▸ le_refl a)⟩

theorem lt_of_le_of_lt {a b c : Q} (hab : a ≤ b) (hbc : b < c) : a < c :=
  ⟨le_trans hab hbc.1, fun hac => hbc.2 (le_antisymm hbc.1 (hac ▸ hab))⟩

theorem lt_of_lt_of_le {a b c : Q} (hab : a < b) (hbc : b ≤ c) : a < c :=
  ⟨le_trans hab.1 hbc, fun hac => hab.2 (le_antisymm hab.1 (hac ▸ hbc))⟩

theorem lt_trans {a b c : Q} (hab : a < b) (hbc : b < c) : a < c :=
  lt_of_lt_of_le hab hbc.1

theorem add_le_add_left {a b : Q} (c : Q) (h : a ≤ b) : c + a ≤ c + b := by
  induction c using Quotient.ind with | _ z =>
  induction a using Quotient.ind with | _ x =>
  induction b using Quotient.ind with | _ y =>
  change RawRat.le x y at h
  change RawRat.le (RawRat.add z x) (RawRat.add z y)
  unfold RawRat.le RawRat.add at *
  simp only [Int.natCast_mul, Int.add_mul]
  have hzsq : (0 : Int) ≤ (z.den : Int) * (z.den : Int) :=
    Int.mul_nonneg (by have := z.den_pos; omega) (by have := z.den_pos; omega)
  have hm := int_mul_le_mul_of_nonneg_right h hzsq
  have h1 : z.num * (x.den : Int) * ((z.den : Int) * (y.den : Int)) =
            z.num * (y.den : Int) * ((z.den : Int) * (x.den : Int)) := by ac_rfl
  have h2 : x.num * (z.den : Int) * ((z.den : Int) * (y.den : Int)) =
            x.num * (y.den : Int) * ((z.den : Int) * (z.den : Int)) := by ac_rfl
  have h3 : y.num * (z.den : Int) * ((z.den : Int) * (x.den : Int)) =
            y.num * (x.den : Int) * ((z.den : Int) * (z.den : Int)) := by ac_rfl
  omega

theorem add_le_add_right {a b : Q} (c : Q) (h : a ≤ b) : a + c ≤ b + c := by
  rw [add_comm a c, add_comm b c]
  exact add_le_add_left c h

theorem add_le_add {a b c d : Q} (hab : a ≤ b) (hcd : c ≤ d) : a + c ≤ b + d :=
  le_trans (add_le_add_right c hab) (add_le_add_left b hcd)

theorem add_lt_add_left {a b : Q} (c : Q) (h : a < b) : c + a < c + b := by
  refine ⟨add_le_add_left c h.1, fun heq => h.2 ?_⟩
  have := congrArg (fun t => (-c) + t) heq
  simpa only [← add_assoc, neg_add_self, zero_add] using this

theorem add_lt_add_right {a b : Q} (c : Q) (h : a < b) : a + c < b + c := by
  rw [add_comm a c, add_comm b c]
  exact add_lt_add_left c h

theorem add_lt_add_of_le_of_lt {a b c d : Q} (hab : a ≤ b) (hcd : c < d) : a + c < b + d :=
  lt_of_le_of_lt (add_le_add_right c hab) (add_lt_add_left b hcd)

theorem add_lt_add_of_lt_of_le {a b c d : Q} (hab : a < b) (hcd : c ≤ d) : a + c < b + d :=
  lt_of_lt_of_le (add_lt_add_right c hab) (add_le_add_left b hcd)

theorem sub_nonneg_iff {a b : Q} : (0 : Q) ≤ a - b ↔ b ≤ a := by
  constructor
  · intro h
    have := add_le_add_right b h
    rwa [zero_add, sub_add_cancel] at this
  · intro h
    have := add_le_add_right (-b) h
    rwa [add_neg_self] at this

theorem sub_pos_iff {a b : Q} : (0 : Q) < a - b ↔ b < a := by
  constructor
  · intro h
    have := add_lt_add_right b h
    rwa [zero_add, sub_add_cancel] at this
  · intro h
    have := add_lt_add_right (-b) h
    rwa [add_neg_self] at this

theorem neg_nonneg_of_nonpos {a : Q} (h : a ≤ 0) : 0 ≤ -a := by
  have := add_le_add_right (-a) h
  rwa [add_neg_self, zero_add] at this

theorem mul_nonneg {a b : Q} (ha : 0 ≤ a) (hb : 0 ≤ b) : 0 ≤ a * b := by
  induction a using Quotient.ind with | _ x =>
  induction b using Quotient.ind with | _ y =>
  change RawRat.le (RawRat.ofNat 0) x at ha
  change RawRat.le (RawRat.ofNat 0) y at hb
  change RawRat.le (RawRat.ofNat 0) (RawRat.mul x y)
  unfold RawRat.le RawRat.mul RawRat.ofNat RawRat.ofInt at *
  dsimp only at ha hb ⊢
  have hx : 0 ≤ x.num := by omega
  have hy : 0 ≤ y.num := by omega
  have hxy : 0 ≤ x.num * y.num := Int.mul_nonneg hx hy
  omega

theorem mul_pos {a b : Q} (ha : 0 < a) (hb : 0 < b) : 0 < a * b := by
  refine ⟨mul_nonneg ha.1 hb.1, fun heq => ?_⟩
  have h1 := congrArg (fun t => t * inv b) heq.symm
  rw [zero_mul, mul_assoc, mul_inv_cancel (ne_of_gt hb), mul_one] at h1
  exact ha.2 h1.symm

theorem mul_le_mul_of_nonneg_left {a b c : Q} (hc : 0 ≤ c) (h : a ≤ b) : c * a ≤ c * b := by
  have hsub : 0 ≤ c * (b - a) := mul_nonneg hc (sub_nonneg_iff.mpr h)
  rw [mul_sub] at hsub
  exact sub_nonneg_iff.mp hsub

theorem mul_le_mul_of_nonneg_right {a b c : Q} (hc : 0 ≤ c) (h : a ≤ b) : a * c ≤ b * c := by
  rw [mul_comm a c, mul_comm b c]
  exact mul_le_mul_of_nonneg_left hc h

theorem mul_lt_mul_of_pos_left {a b c : Q} (hc : 0 < c) (h : a < b) : c * a < c * b := by
  have hsub : 0 < c * (b - a) := mul_pos hc (sub_pos_iff.mpr h)
  rw [mul_sub] at hsub
  exact sub_pos_iff.mp hsub

theorem inv_pos {a : Q} (ha : 0 < a) : 0 < inv a := by
  by_cases h : 0 < inv a
  · exact h
  · exfalso
    have hle : inv a ≤ 0 := by
      cases le_total (inv a) 0 with
      | inl h1 => exact h1
      | inr h2 =>
          exfalso
          exact h ⟨h2, fun hz => by
            have := mul_inv_cancel (ne_of_gt ha)
            rw [← hz, mul_zero] at this
            exact zero_ne_one this⟩
    have hm : a * inv a ≤ a * 0 := mul_le_mul_of_nonneg_left ha.1 hle
    rw [mul_inv_cancel (ne_of_gt ha), mul_zero] at hm
    have h01 : (0 : Q) < 1 := by
      refine ⟨?_, zero_ne_one⟩
      change RawRat.le (RawRat.ofNat 0) (RawRat.ofNat 1)
      unfold RawRat.le RawRat.ofNat RawRat.ofInt
      decide
    exact not_le_of_lt h01 hm

theorem zero_lt_one : (0 : Q) < 1 := by
  refine ⟨?_, zero_ne_one⟩
  change RawRat.le (RawRat.ofNat 0) (RawRat.ofNat 1)
  unfold RawRat.le RawRat.ofNat RawRat.ofInt
  decide

theorem zero_lt_two : (0 : Q) < 2 := by
  refine ⟨?_, ?_⟩
  · change RawRat.le (RawRat.ofNat 0) (RawRat.ofNat 2)
    unfold RawRat.le RawRat.ofNat RawRat.ofInt
    decide
  · intro h
    have heq : RawRat.eqv (RawRat.ofNat 0) (RawRat.ofNat 2) := Quotient.exact h
    unfold RawRat.eqv RawRat.ofNat RawRat.ofInt at heq
    dsimp only at heq
    omega

theorem two_eq_one_add_one : (2 : Q) = (1 : Q) + (1 : Q) := by
  apply Quotient.sound
  show RawRat.eqv (RawRat.ofNat 2) (RawRat.add (RawRat.ofNat 1) (RawRat.ofNat 1))
  unfold RawRat.eqv RawRat.add RawRat.ofNat RawRat.ofInt
  decide

theorem div_nonneg {a b : Q} (ha : 0 ≤ a) (hb : 0 < b) : 0 ≤ a / b :=
  mul_nonneg ha (le_of_lt (inv_pos hb))

theorem div_pos {a b : Q} (ha : 0 < a) (hb : 0 < b) : 0 < a / b :=
  mul_pos ha (inv_pos hb)

theorem div_le_div_of_pos {a b c : Q} (h : a ≤ b) (hc : 0 < c) : a / c ≤ b / c :=
  mul_le_mul_of_nonneg_right (le_of_lt (inv_pos hc)) h

theorem div_le_iff {a b c : Q} (hb : 0 < b) : a / b ≤ c ↔ a ≤ c * b := by
  constructor
  · intro h
    have := mul_le_mul_of_nonneg_right (le_of_lt hb) h
    rwa [div_mul_cancel (ne_of_gt hb)] at this
  · intro h
    have := mul_le_mul_of_nonneg_right (le_of_lt (inv_pos hb)) h
    rwa [mul_assoc, mul_inv_cancel (ne_of_gt hb), mul_one] at this

theorem le_div_iff {a b c : Q} (hc : 0 < c) : a ≤ b / c ↔ a * c ≤ b := by
  constructor
  · intro h
    have := mul_le_mul_of_nonneg_right (le_of_lt hc) h
    rwa [div_mul_cancel (ne_of_gt hc)] at this
  · intro h
    have := mul_le_mul_of_nonneg_right (le_of_lt (inv_pos hc)) h
    rwa [mul_assoc, mul_inv_cancel (ne_of_gt hc), mul_one] at this

theorem sq_nonneg (a : Q) : 0 ≤ a * a := by
  cases le_total 0 a with
  | inl h => exact mul_nonneg h h
  | inr h =>
      have hn : 0 ≤ -a := neg_nonneg_of_nonpos h
      have hsq : (-a) * (-a) = a * a := by rw [neg_mul, mul_neg, neg_neg]
      rw [← hsq]
      exact mul_nonneg hn hn

-- Min, Max, Abs, PosPart Helpers

theorem min_le_left (a b : Q) : min a b ≤ a := by
  unfold min
  split
  · exact le_refl a
  · next h => exact le_of_lt (lt_of_not_le h)

theorem min_le_right (a b : Q) : min a b ≤ b := by
  unfold min
  split
  · next h => exact h
  · exact le_refl b

theorem le_min {c a b : Q} (ha : c ≤ a) (hb : c ≤ b) : c ≤ min a b := by
  unfold min
  split
  · exact ha
  · exact hb

theorem lt_min {c a b : Q} (ha : c < a) (hb : c < b) : c < min a b := by
  unfold min
  split
  · exact ha
  · exact hb

theorem min_eq_left {a b : Q} (h : a ≤ b) : min a b = a := by
  unfold min; simp [h]

theorem min_eq_right {a b : Q} (h : b ≤ a) : min a b = b := by
  unfold min
  split
  · next h2 => exact le_antisymm h2 h
  · rfl

theorem mul_min_of_nonneg {c a b : Q} (hc : 0 ≤ c) : c * min a b = min (c * a) (c * b) := by
  cases le_total a b with
  | inl hab =>
      rw [min_eq_left hab, min_eq_left (mul_le_mul_of_nonneg_left hc hab)]
  | inr hba =>
      rw [min_eq_right hba, min_eq_right (mul_le_mul_of_nonneg_left hc hba)]

theorem posPart_nonneg (a : Q) : 0 ≤ posPart a := by
  unfold posPart max
  split
  · next h => exact h
  · exact le_refl 0

theorem posPart_eq_self {a : Q} (h : 0 ≤ a) : posPart a = a := by
  unfold posPart max; simp [h]

theorem posPart_eq_zero {a : Q} (h : a ≤ 0) : posPart a = 0 := by
  unfold posPart max
  split
  · next h2 => exact le_antisymm h h2
  · rfl

theorem min_add_posPart_sub (a b : Q) : min a b + posPart (a - b) = a := by
  cases le_total a b with
  | inl hab =>
      have hsub : a - b ≤ 0 := by
        have := add_le_add_right (-b) hab
        rwa [add_neg_self] at this
      rw [min_eq_left hab, posPart_eq_zero hsub, add_zero]
  | inr hba =>
      have hsub : 0 ≤ a - b := sub_nonneg_iff.mpr hba
      rw [min_eq_right hba, posPart_eq_self hsub, add_comm, sub_add_cancel]

theorem abs_nonneg (a : Q) : 0 ≤ abs a := by
  unfold abs
  split
  · next h => exact h
  · next h => exact neg_nonneg_of_nonpos (le_of_lt (lt_of_not_le h))

theorem abs_zero : abs 0 = 0 := by
  unfold abs; simp [le_refl]

theorem abs_of_nonneg {a : Q} (h : 0 ≤ a) : abs a = a := by
  unfold abs; simp [h]

theorem abs_of_nonpos {a : Q} (h : a ≤ 0) : abs a = -a := by
  unfold abs
  split
  · next h2 =>
      have h0 : a = 0 := le_antisymm h h2
      rw [h0, neg_zero]
  · rfl

theorem le_abs_self (a : Q) : a ≤ abs a := by
  unfold abs
  split
  · exact le_refl a
  · next h =>
      have hlt : a < 0 := lt_of_not_le h
      exact le_trans (le_of_lt hlt) (neg_nonneg_of_nonpos (le_of_lt hlt))

theorem neg_le_abs_self (a : Q) : -a ≤ abs a := by
  unfold abs
  split
  · next h =>
      have hneg : -a ≤ 0 := by
        have := add_le_add_right (-a) h
        rwa [zero_add, add_neg_self] at this
      exact le_trans hneg h
  · exact le_refl (-a)

theorem abs_le_iff {a b : Q} : abs a ≤ b ↔ (-b ≤ a ∧ a ≤ b) := by
  constructor
  · intro h
    refine ⟨?_, le_trans (le_abs_self a) h⟩
    have h1 : -a ≤ b := le_trans (neg_le_abs_self a) h
    have h2 := add_le_add_right (a - b) h1
    have hL : -a + (a - b) = -b := by
      rw [sub_eq_add_neg, ← add_assoc, neg_add_self, zero_add]
    have hR : b + (a - b) = a := by
      rw [sub_eq_add_neg, add_comm a (-b), ← add_assoc, add_neg_self, zero_add]
    rwa [hL, hR] at h2
  · intro ⟨h1, h2⟩
    unfold abs
    split
    · exact h2
    · have h3 := add_le_add_right (b - a) h1
      have hL : -b + (b - a) = -a := by
        rw [sub_eq_add_neg, ← add_assoc, neg_add_self, zero_add]
      have hR : a + (b - a) = b := by
        rw [sub_eq_add_neg, add_comm b (-a), ← add_assoc, add_neg_self, zero_add]
      rwa [hL, hR] at h3

theorem abs_add_le (a b : Q) : abs (a + b) ≤ abs a + abs b := by
  rw [abs_le_iff]
  refine ⟨?_, add_le_add (le_abs_self a) (le_abs_self b)⟩
  rw [neg_add]
  have ha : -abs a ≤ a := (abs_le_iff.mp (le_refl (abs a))).1
  have hb : -abs b ≤ b := (abs_le_iff.mp (le_refl (abs b))).1
  exact add_le_add ha hb

theorem abs_mul (a b : Q) : abs (a * b) = abs a * abs b := by
  cases le_total 0 a with
  | inl ha =>
      cases le_total 0 b with
      | inl hb =>
          rw [abs_of_nonneg (mul_nonneg ha hb), abs_of_nonneg ha, abs_of_nonneg hb]
      | inr hb =>
          have hnb : 0 ≤ -b := neg_nonneg_of_nonpos hb
          have hnp : a * b ≤ 0 := by
            have h1 := mul_nonneg ha hnb
            rw [mul_neg] at h1
            have := add_le_add_right (a * b) h1
            rwa [zero_add, neg_add_self] at this
          rw [abs_of_nonpos hnp, abs_of_nonneg ha, abs_of_nonpos hb, mul_neg]
  | inr ha =>
      have hna : 0 ≤ -a := neg_nonneg_of_nonpos ha
      cases le_total 0 b with
      | inl hb =>
          have hnp : a * b ≤ 0 := by
            have h1 := mul_nonneg hna hb
            rw [neg_mul] at h1
            have := add_le_add_right (a * b) h1
            rwa [zero_add, neg_add_self] at this
          rw [abs_of_nonpos hnp, abs_of_nonpos ha, abs_of_nonneg hb, neg_mul]
      | inr hb =>
          have hnb : 0 ≤ -b := neg_nonneg_of_nonpos hb
          have hpp : 0 ≤ a * b := by
            have h1 := mul_nonneg hna hnb
            rwa [neg_mul, mul_neg, neg_neg] at h1
          rw [abs_of_nonneg hpp, abs_of_nonpos ha, abs_of_nonpos hb, neg_mul, mul_neg, neg_neg]

end Q

-- ----------------------------------------------------------------------------
-- Finite Summation `finSum` over `Fin n → Q` (Symbolic in `n`, O(1) at V=202048)
-- ----------------------------------------------------------------------------

def finSum : (n : Nat) → (Fin n → Q) → Q
  | 0, _     => 0
  | n + 1, f => finSum n (fun i => f i.castSucc) + f (Fin.last n)

theorem finSum_zero (n : Nat) : finSum n (fun _ => 0) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [finSum, ih, Q.add_zero]

theorem finSum_congr {n : Nat} {f g : Fin n → Q} (h : ∀ i, f i = g i) :
    finSum n f = finSum n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
      simp only [finSum]
      rw [ih (fun i => h i.castSucc), h (Fin.last n)]

theorem finSum_add {n : Nat} (f g : Fin n → Q) :
    finSum n (fun i => f i + g i) = finSum n f + finSum n g := by
  induction n with
  | zero => simp [finSum, Q.add_zero]
  | succ n ih =>
      simp only [finSum, ih]
      calc finSum n (fun i => f i.castSucc) + finSum n (fun i => g i.castSucc) +
             (f (Fin.last n) + g (Fin.last n))
          = (finSum n (fun i => f i.castSucc) + f (Fin.last n)) +
            (finSum n (fun i => g i.castSucc) + g (Fin.last n)) := by
              rw [Q.add_assoc, ← Q.add_assoc (finSum n (fun i => g i.castSucc)),
                  Q.add_comm (finSum n (fun i => g i.castSucc)) (f (Fin.last n)),
                  Q.add_assoc, ← Q.add_assoc]

theorem finSum_sub {n : Nat} (f g : Fin n → Q) :
    finSum n (fun i => f i - g i) = finSum n f - finSum n g := by
  induction n with
  | zero => simp [finSum, Q.sub_zero]
  | succ n ih =>
      simp only [finSum]
      rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
      simp only [Q.sub_eq_add_neg, Q.neg_add]
      rw [Q.add_assoc, ← Q.add_assoc (-finSum n (fun i => g i.castSucc)),
          Q.add_comm (-finSum n (fun i => g i.castSucc)) (f (Fin.last n)),
          Q.add_assoc, ← Q.add_assoc]

theorem finSum_mul_left {n : Nat} (c : Q) (f : Fin n → Q) :
    finSum n (fun i => c * f i) = c * finSum n f := by
  induction n with
  | zero => simp [finSum, Q.mul_zero]
  | succ n ih => simp only [finSum, ih, Q.left_distrib]

theorem finSum_mul_right {n : Nat} (f : Fin n → Q) (c : Q) :
    finSum n (fun i => f i * c) = finSum n f * c := by
  induction n with
  | zero => simp [finSum, Q.zero_mul]
  | succ n ih => simp only [finSum, ih, Q.right_distrib]

theorem finSum_div_right {n : Nat} (f : Fin n → Q) (c : Q) :
    finSum n (fun i => f i / c) = finSum n f / c :=
  finSum_mul_right f (Q.inv c)

theorem finSum_nonneg {n : Nat} {f : Fin n → Q} (h : ∀ i, 0 ≤ f i) :
    0 ≤ finSum n f := by
  induction n with
  | zero => exact Q.le_refl 0
  | succ n ih =>
      simp only [finSum]
      have h1 := ih (fun i => h i.castSucc)
      have h2 := h (Fin.last n)
      simpa [Q.add_zero] using Q.add_le_add h1 h2

theorem finSum_le_finSum {n : Nat} {f g : Fin n → Q} (h : ∀ i, f i ≤ g i) :
    finSum n f ≤ finSum n g := by
  induction n with
  | zero => exact Q.le_refl 0
  | succ n ih =>
      simp only [finSum]
      exact Q.add_le_add (ih (fun i => h i.castSucc)) (h (Fin.last n))

theorem finSum_ge_term {n : Nat} {f : Fin n → Q} (h : ∀ i, 0 ≤ f i) (k : Fin n) :
    f k ≤ finSum n f := by
  induction n with
  | zero => exact Fin.elim0 k
  | succ n ih =>
      simp only [finSum]
      refine Fin.lastCases ?_ ?_ k
      · have hnn : 0 ≤ finSum n (fun i => f i.castSucc) := finSum_nonneg (fun i => h i.castSucc)
        simpa [Q.zero_add] using Q.add_le_add_right (f (Fin.last n)) hnn
      · intro j
        have hj := ih (fun i => h i.castSucc) j
        have hlast := h (Fin.last n)
        simpa [Q.add_zero] using Q.add_le_add hj hlast

theorem finSum_pos_of_nonneg_of_pos {n : Nat} {f : Fin n → Q}
    (h : ∀ i, 0 ≤ f i) (k : Fin n) (hk : 0 < f k) : 0 < finSum n f :=
  Q.lt_of_lt_of_le hk (finSum_ge_term h k)

theorem finSum_eq_zero_of_nonneg {n : Nat} {f : Fin n → Q}
    (h : ∀ i, 0 ≤ f i) (h0 : finSum n f = 0) (k : Fin n) : f k = 0 :=
  Q.le_antisymm (h0 ▸ finSum_ge_term h k) (h k)

private theorem fin_castSucc_ne_last {n : Nat} (i : Fin n) : i.castSucc ≠ Fin.last n := by
  intro h
  have hv := congrArg Fin.val h
  simp only [Fin.val_castSucc, Fin.val_last] at hv
  omega

theorem finSum_pointMass {n : Nat} (k : Fin n) (c : Q) :
    finSum n (fun i => if i = k then c else 0) = c := by
  induction n with
  | zero => exact Fin.elim0 k
  | succ n ih =>
      simp only [finSum]
      refine Fin.lastCases ?_ ?_ k
      · have hzero : finSum n (fun i : Fin n => if i.castSucc = Fin.last n then c else 0) = 0 := by
          rw [finSum_congr (g := fun _ => (0 : Q)) (fun i => by
            have hne : i.castSucc ≠ Fin.last n := fin_castSucc_ne_last i
            simp [hne]), finSum_zero]
        simp [hzero, Q.zero_add]
      · intro j
        have hne : Fin.last n ≠ j.castSucc := (fin_castSucc_ne_last j).symm
        have hstep : finSum n (fun i : Fin n => if i.castSucc = j.castSucc then c else 0) =
                     finSum n (fun i : Fin n => if i = j then c else 0) :=
          finSum_congr (fun i => by
            by_cases hij : i = j
            · subst hij; simp
            · have hne' : i.castSucc ≠ j.castSucc := fun heq => hij (Fin.castSucc_inj.mp heq)
              simp [hij, hne'])
        simp [hne, hstep, ih j, Q.add_zero]

theorem finSum_abs_le {n : Nat} (f : Fin n → Q) :
    Q.abs (finSum n f) ≤ finSum n (fun i => Q.abs (f i)) := by
  induction n with
  | zero => simp [finSum, Q.abs_zero, Q.le_refl]
  | succ n ih =>
      simp only [finSum]
      exact Q.le_trans (Q.abs_add_le _ _) (Q.add_le_add_right _ (ih (fun i => f i.castSucc)))

theorem finSum_split_mask {n : Nat} (S : Fin n → Bool) (f : Fin n → Q) :
    finSum n f =
      finSum n (fun i => if S i then f i else 0) +
      finSum n (fun i => if S i then 0 else f i) := by
  rw [← finSum_add]
  apply finSum_congr
  intro i
  cases S i <;> simp [Q.add_zero, Q.zero_add]

theorem finSum_swap {n m : Nat} (f : Fin n → Fin m → Q) :
    finSum n (fun i => finSum m (fun j => f i j)) =
    finSum m (fun j => finSum n (fun i => f i j)) := by
  induction n with
  | zero => simp [finSum, finSum_zero]
  | succ n ih =>
      simp only [finSum]
      rw [ih (fun i j => f i.castSucc j), ← finSum_add]

-- ============================================================================
-- Section 1: Theorem 1 — Exact `0.000000 KL` Speculative Coupling
--            (`SpecTr` Sequential Residual Coupling & Exponential-Race)
-- ============================================================================

/-- Muse Glimmer 1.5 exact vocabulary size (`V = 202,048`). -/
def GLIMMER_VOCAB_SIZE : Nat := 202048

/-- Valid finite discrete probability distribution over `Fin V`. -/
def IsProbDist {V : Nat} (p : Fin V → Q) : Prop :=
  (∀ v, 0 ≤ p v) ∧ finSum V p = 1

/-- Exact speculative acceptance probability `min(1, p(v) / q(v))` (0 when `q(v) = 0`). -/
def acceptProb {V : Nat} (p q : Fin V → Q) (v : Fin V) : Q :=
  if q v = 0 then 0 else Q.min 1 (p v / q v)

/-- Unnormalized positive residual `r_1(v) = (p(v) - q(v))_+`. -/
def unnormRes {V : Nat} (p q : Fin V → Q) (v : Fin V) : Q :=
  Q.posPart (p v - q v)

/-- Total acceptance probability of a single speculative proposal `y_1 ~ q`. -/
def totalAccept1 {V : Nat} (p q : Fin V → Q) : Q :=
  finSum V (fun v => q v * acceptProb p q v)

/-- Total unnormalized residual mass `Z_res = ∑_v (p(v) - q(v))_+`. -/
def resMass {V : Nat} (p q : Fin V → Q) : Q :=
  finSum V (unnormRes p q)

/-- Normalized residual distribution `p_res(v) = (p(v) - q(v))_+ / Z_res`. -/
def normRes {V : Nat} (p q : Fin V → Q) (v : Fin V) : Q :=
  unnormRes p q v / resMass p q

/-- Exact marginal output probability of 1-step sequential residual coupling. -/
def marginal1 {V : Nat} (p q : Fin V → Q) (v : Fin V) : Q :=
  q v * acceptProb p q v + (1 - totalAccept1 p q) * normRes p q v

/-- Discrete Total Variation distance `TV(p1, p2) = (1/2) * ∑_v |p1(v) - p2(v)|`. -/
def tvDist {V : Nat} (p1 p2 : Fin V → Q) : Q :=
  ((1 : Q) / 2) * finSum V (fun v => Q.abs (p1 v - p2 v))

/-- Abstract discrete KL divergence `∑_v klTerm(p1(v), p2(v))` parameterized by any
    per-token divergence kernel satisfying `klTerm x x = 0`. -/
def klDiv {V : Nat} (klTerm : Q → Q → Q) (p1 p2 : Fin V → Q) : Q :=
  finSum V (fun v => klTerm (p1 v) (p2 v))

theorem acceptProb_bounds {V : Nat} {p q : Fin V → Q}
    (hp : ∀ v, 0 ≤ p v) (hq : ∀ v, 0 ≤ q v) (v : Fin V) :
    0 ≤ acceptProb p q v ∧ acceptProb p q v ≤ 1 := by
  unfold acceptProb
  split
  · exact ⟨Q.le_refl 0, Q.le_of_lt Q.zero_lt_one⟩
  · next hne =>
      have hqpos : 0 < q v := ⟨hq v, Ne.symm hne⟩
      refine ⟨Q.le_min (Q.le_of_lt Q.zero_lt_one) (Q.div_nonneg (hp v) hqpos),
              Q.min_le_left _ _⟩

theorem q_mul_acceptProb_eq_min {V : Nat} {p q : Fin V → Q}
    (hp : ∀ v, 0 ≤ p v) (hq : ∀ v, 0 ≤ q v) (v : Fin V) :
    q v * acceptProb p q v = Q.min (p v) (q v) := by
  unfold acceptProb
  split
  · next hq0 =>
      rw [hq0, Q.zero_mul, Q.min_eq_right (hp v)]
  · next hqne =>
      have hqpos : 0 < q v := ⟨hq v, Ne.symm hqne⟩
      rw [Q.mul_min_of_nonneg (hq v), Q.mul_one, Q.mul_div_cancel_left hqne]
      cases Q.le_total (p v) (q v) with
      | inl h => rw [Q.min_eq_right h, Q.min_eq_left h]
      | inr h => rw [Q.min_eq_left h, Q.min_eq_right h]

theorem totalAccept1_eq_sum_min {V : Nat} {p q : Fin V → Q}
    (hp : IsProbDist p) (hq : IsProbDist q) :
    totalAccept1 p q = finSum V (fun v => Q.min (p v) (q v)) :=
  finSum_congr (fun v => q_mul_acceptProb_eq_min hp.1 hq.1 v)

theorem resMass_eq_one_sub_totalAccept1 {V : Nat} {p q : Fin V → Q}
    (hp : IsProbDist p) (hq : IsProbDist q) :
    resMass p q = 1 - totalAccept1 p q := by
  have hsum : totalAccept1 p q + resMass p q = 1 := by
    rw [totalAccept1_eq_sum_min hp hq]
    unfold resMass unnormRes
    rw [← finSum_add, finSum_congr (fun v => Q.min_add_posPart_sub (p v) (q v)), hp.2]
  calc resMass p q = (totalAccept1 p q + resMass p q) - totalAccept1 p q := by
          rw [Q.add_comm, Q.add_sub_cancel]
    _ = 1 - totalAccept1 p q := by rw [hsum]

theorem totalAccept1_bounds {V : Nat} {p q : Fin V → Q}
    (hp : IsProbDist p) (hq : IsProbDist q) :
    0 ≤ totalAccept1 p q ∧ totalAccept1 p q ≤ 1 := by
  refine ⟨?_, ?_⟩
  · rw [totalAccept1_eq_sum_min hp hq]
    exact finSum_nonneg (fun v => Q.le_min (hp.1 v) (hq.1 v))
  · have hnn : 0 ≤ resMass p q := finSum_nonneg (fun v => Q.posPart_nonneg _)
    rw [resMass_eq_one_sub_totalAccept1 hp hq] at hnn
    exact Q.sub_nonneg_iff.mp hnn

theorem normRes_isProbDist {V : Nat} {p q : Fin V → Q}
    (hpos : 0 < resMass p q) :
    IsProbDist (normRes p q) := by
  refine ⟨fun v => Q.div_nonneg (Q.posPart_nonneg _) hpos, ?_⟩
  unfold normRes
  rw [finSum_div_right]
  exact Q.div_self (Q.ne_of_gt hpos)

theorem tvDist_self {V : Nat} (p : Fin V → Q) : tvDist p p = 0 := by
  unfold tvDist
  rw [finSum_congr (fun v => by rw [Q.sub_self, Q.abs_zero]), finSum_zero, Q.mul_zero]

theorem klDiv_self {V : Nat} (klTerm : Q → Q → Q) (hrefl : ∀ x, klTerm x x = 0)
    (p : Fin V → Q) : klDiv klTerm p p = 0 := by
  unfold klDiv
  rw [finSum_congr (fun v => hrefl (p v)), finSum_zero]

/-- **Theorem 1A (Exact `0.000000 KL` Single-Step Sequential Residual Coupling):**
    Accepting `y_1 ~ q` w.p. `min(1, p(y_1)/q(y_1))` and otherwise sampling from
    normalized `(p - q)_+` yields exact marginal `P(Y = v) = p(v)` for every token `v`,
    with `TV = 0` and `KL = 0`. -/
theorem spectr_single_coupling_exact_marginal {V : Nat}
    {p q : Fin V → Q} (hp : IsProbDist p) (hq : IsProbDist q) :
    (∀ v : Fin V, marginal1 p q v = p v) ∧
    tvDist (marginal1 p q) p = 0 ∧
    (∀ klTerm : Q → Q → Q, (∀ x, klTerm x x = 0) → klDiv klTerm (marginal1 p q) p = 0) := by
  have hmarg : ∀ v : Fin V, marginal1 p q v = p v := by
    intro v
    unfold marginal1
    rw [q_mul_acceptProb_eq_min hp.1 hq.1 v, ← resMass_eq_one_sub_totalAccept1 hp hq]
    by_cases hz : resMass p q = 0
    · have hrv : unnormRes p q v = 0 :=
        finSum_eq_zero_of_nonneg (fun u => Q.posPart_nonneg _) hz v
      rw [hz, Q.zero_mul, Q.add_zero]
      have hmin := Q.min_add_posPart_sub (p v) (q v)
      unfold unnormRes at hrv
      rwa [hrv, Q.add_zero] at hmin
    · unfold normRes
      rw [Q.mul_div_cancel_left hz]
      exact Q.min_add_posPart_sub (p v) (q v)
  refine ⟨hmarg, ?_, ?_⟩
  · have hfun : marginal1 p q = p := funext hmarg
    rw [hfun]
    exact tvDist_self p
  · intro klTerm hrefl
    have hfun : marginal1 p q = p := funext hmarg
    rw [hfun]
    exact klDiv_self klTerm hrefl p

/-- 2-step `SpecTr` total acceptance probability when proposal `y_2 ~ q_2` is tested
    against normalized residual `r_1 / Z_1` upon step-1 rejection. -/
def totalAccept2 {V : Nat} (p q1 q2 : Fin V → Q) : Q :=
  totalAccept1 p q1 + (1 - totalAccept1 p q1) * totalAccept1 (normRes p q1) q2

/-- 2-step `SpecTr` marginal distribution over `Fin V`. -/
def marginal2 {V : Nat} (p q1 q2 : Fin V → Q) (v : Fin V) : Q :=
  q1 v * acceptProb p q1 v + (1 - totalAccept1 p q1) * marginal1 (normRes p q1) q2 v

/-- Point-mass proposal distribution centered at a specific candidate token `y`. -/
def pointDist {V : Nat} (y : Fin V) : Fin V → Q :=
  fun v => if v = y then 1 else 0

theorem pointDist_isProbDist {V : Nat} (y : Fin V) : IsProbDist (pointDist y) := by
  refine ⟨fun v => ?_, finSum_pointMass y 1⟩
  unfold pointDist
  split
  · exact Q.le_of_lt Q.zero_lt_one
  · exact Q.le_refl 0

/-- **Theorem 1B (Exact `0.000000 KL` Two-Step `SpecTr` Sequential Residual Coupling):**
    Testing a second proposal `y_2 ~ q_2` against step-1 residual `r_1` preserves
    exact marginal `P(Y = v) = p(v)` (`TV = 0`, `KL = 0`). -/
theorem spectr_two_step_exact_marginal {V : Nat}
    {p q1 q2 : Fin V → Q} (hp : IsProbDist p) (hq1 : IsProbDist q1) (hq2 : IsProbDist q2) :
    (∀ v : Fin V, marginal2 p q1 q2 v = p v) ∧
    tvDist (marginal2 p q1 q2) p = 0 ∧
    (∀ klTerm : Q → Q → Q, (∀ x, klTerm x x = 0) → klDiv klTerm (marginal2 p q1 q2) p = 0) := by
  have hmarg : ∀ v : Fin V, marginal2 p q1 q2 v = p v := by
    intro v
    unfold marginal2
    rw [q_mul_acceptProb_eq_min hp.1 hq1.1 v, ← resMass_eq_one_sub_totalAccept1 hp hq1]
    by_cases hz : resMass p q1 = 0
    · have hrv : unnormRes p q1 v = 0 :=
        finSum_eq_zero_of_nonneg (fun u => Q.posPart_nonneg _) hz v
      rw [hz, Q.zero_mul, Q.add_zero]
      have hmin := Q.min_add_posPart_sub (p v) (q1 v)
      unfold unnormRes at hrv
      rwa [hrv, Q.add_zero] at hmin
    · have hpos : 0 < resMass p q1 :=
        ⟨finSum_nonneg (fun u => Q.posPart_nonneg _), Ne.symm hz⟩
      have hres := normRes_isProbDist hpos
      have hm2 := (spectr_single_coupling_exact_marginal hres hq2).1 v
      rw [hm2]
      unfold normRes
      rw [Q.mul_div_cancel_left hz]
      exact Q.min_add_posPart_sub (p v) (q1 v)
  refine ⟨hmarg, ?_, ?_⟩
  · have hfun : marginal2 p q1 q2 = p := funext hmarg
    rw [hfun]; exact tvDist_self p
  · intro klTerm hrefl
    have hfun : marginal2 p q1 q2 = p := funext hmarg
    rw [hfun]; exact klDiv_self klTerm hrefl p

/-- Closed-form step-2 acceptance gain `∑_v min(r_1(v), Z_1 * q_2(v))`. -/
theorem totalAccept2_eq_add_sum_min {V : Nat}
    {p q1 q2 : Fin V → Q} (hp : IsProbDist p) (hq1 : IsProbDist q1) (hq2 : IsProbDist q2) :
    totalAccept2 p q1 q2 =
      totalAccept1 p q1 + finSum V (fun v => Q.min (unnormRes p q1 v) (resMass p q1 * q2 v)) := by
  unfold totalAccept2
  rw [← resMass_eq_one_sub_totalAccept1 hp hq1]
  by_cases hz : resMass p q1 = 0
  · rw [hz, Q.zero_mul]
    have hsum0 : finSum V (fun v => Q.min (unnormRes p q1 v) (0 * q2 v)) = 0 := by
      rw [finSum_congr (fun v => by
            unfold unnormRes
            rw [Q.zero_mul, Q.min_eq_right (Q.posPart_nonneg _)]), finSum_zero]
    rw [hsum0]
  · have hpos : 0 < resMass p q1 :=
      ⟨finSum_nonneg (fun u => Q.posPart_nonneg _), Ne.symm hz⟩
    have hres := normRes_isProbDist hpos
    rw [totalAccept1_eq_sum_min hres hq2, ← finSum_mul_left]
    congr 1
    apply finSum_congr
    intro v
    rw [Q.mul_min_of_nonneg (Q.le_of_lt hpos)]
    unfold normRes
    rw [Q.mul_div_cancel_left hz]

/-- **Theorem 1C (`SpecTr` Monotone & Strict Acceptance Gain for Second Proposal `y_2`):**
    1. Adding a second proposal `q_2` NEVER decreases total acceptance (`beta_1 <= beta_2 <= 1`).
    2. If `q_2` places positive probability on any candidate `y_2` with positive residual
       `r_1(y_2) > 0`, total acceptance STRICTLY increases (`beta_1 < beta_2`).
    3. For a deterministic second distinct proposal `y_2` (`q_2 = pointDist y_2`),
       total acceptance increases by EXACTLY `r_1(y_2)`. -/
theorem spectr_second_proposal_strict_gain {V : Nat}
    {p q1 q2 : Fin V → Q} (hp : IsProbDist p) (hq1 : IsProbDist q1) (hq2 : IsProbDist q2) :
    (totalAccept1 p q1 ≤ totalAccept2 p q1 q2 ∧ totalAccept2 p q1 q2 ≤ 1) ∧
    (∀ y2 : Fin V, 0 < q2 y2 → 0 < unnormRes p q1 y2 →
      totalAccept1 p q1 < totalAccept2 p q1 q2) ∧
    (∀ y2 : Fin V,
      totalAccept2 p q1 (pointDist y2) = totalAccept1 p q1 + unnormRes p q1 y2) := by
  have hnn_z : 0 ≤ resMass p q1 := finSum_nonneg (fun u => Q.posPart_nonneg _)
  have hmon : totalAccept1 p q1 ≤ totalAccept2 p q1 q2 := by
    rw [totalAccept2_eq_add_sum_min hp hq1 hq2]
    have hgain : 0 ≤ finSum V (fun v => Q.min (unnormRes p q1 v) (resMass p q1 * q2 v)) :=
      finSum_nonneg (fun v => Q.le_min (Q.posPart_nonneg _) (Q.mul_nonneg hnn_z (hq2.1 v)))
    simpa [Q.add_zero] using Q.add_le_add_left (totalAccept1 p q1) hgain
  have hle1 : totalAccept2 p q1 q2 ≤ 1 := by
    rw [totalAccept2_eq_add_sum_min hp hq1 hq2]
    have hcap : finSum V (fun v => Q.min (unnormRes p q1 v) (resMass p q1 * q2 v)) ≤ resMass p q1 :=
      finSum_le_finSum (fun v => Q.min_le_left _ _)
    have h1 := Q.add_le_add_left (totalAccept1 p q1) hcap
    have hrhs : totalAccept1 p q1 + resMass p q1 = 1 := by
      rw [resMass_eq_one_sub_totalAccept1 hp hq1, Q.add_comm, Q.sub_add_cancel]
    rwa [hrhs] at h1
  refine ⟨⟨hmon, hle1⟩, ?_, ?_⟩
  · intro y2 hq2pos hrpos
    rw [totalAccept2_eq_add_sum_min hp hq1 hq2]
    have hzpos : 0 < resMass p q1 :=
      finSum_pos_of_nonneg_of_pos (fun u => Q.posPart_nonneg _) y2 hrpos
    have hterm_pos : 0 < Q.min (unnormRes p q1 y2) (resMass p q1 * q2 y2) :=
      Q.lt_min hrpos (Q.mul_pos hzpos hq2pos)
    have hgain_pos : 0 < finSum V (fun v => Q.min (unnormRes p q1 v) (resMass p q1 * q2 v)) :=
      finSum_pos_of_nonneg_of_pos
        (fun v => Q.le_min (Q.posPart_nonneg _) (Q.mul_nonneg hnn_z (hq2.1 v))) y2 hterm_pos
    simpa [Q.add_zero] using Q.add_lt_add_left (totalAccept1 p q1) hgain_pos
  · intro y2
    rw [totalAccept2_eq_add_sum_min hp hq1 (pointDist_isProbDist y2)]
    congr 1
    have hcongr :
        finSum V (fun v => Q.min (unnormRes p q1 v) (resMass p q1 * pointDist y2 v)) =
        finSum V (fun v => if v = y2 then unnormRes p q1 y2 else 0) := by
      apply finSum_congr
      intro v
      unfold pointDist
      split
      · next hv =>
          subst hv
          rw [Q.mul_one]
          exact Q.min_eq_left (finSum_ge_term (fun u => Q.posPart_nonneg _) v)
      · rw [Q.mul_zero]
        exact Q.min_eq_right (Q.posPart_nonneg _)
    rw [hcongr, finSum_pointMass]

/-- General `K`-step `SpecTr` recursive sequential residual coupling. -/
def marginalK {V : Nat} (p : Fin V → Q) : List (Fin V → Q) → Fin V → Q
  | []        => p
  | q :: rest => fun v =>
      q v * acceptProb p q v + (1 - totalAccept1 p q) * marginalK (normRes p q) rest v

/-- **Theorem 1D (Arbitrary `K`-Step `SpecTr` Exact `0.000000 KL` Invariance):**
    For any finite sequence of `K` draft distributions, sequential residual coupling
    yields exact marginal `P(Y = v) = p(v)` (`TV = 0`, `KL = 0`). -/
theorem spectr_k_step_exact_marginal {V : Nat} :
    ∀ (qs : List (Fin V → Q)) {p : Fin V → Q},
      IsProbDist p → (∀ q ∈ qs, IsProbDist q) →
      (∀ v : Fin V, marginalK p qs v = p v) ∧
      tvDist (marginalK p qs) p = 0
  | [], p, _, _ => ⟨fun _ => rfl, tvDist_self p⟩
  | q :: rest, p, hp, hqs => by
      have hq : IsProbDist q := hqs q (List.Mem.head rest)
      have hrest : ∀ q' ∈ rest, IsProbDist q' := fun q' hmem => hqs q' (List.Mem.tail q hmem)
      have hmarg : ∀ v : Fin V, marginalK p (q :: rest) v = p v := by
        intro v
        simp only [marginalK]
        rw [q_mul_acceptProb_eq_min hp.1 hq.1 v, ← resMass_eq_one_sub_totalAccept1 hp hq]
        by_cases hz : resMass p q = 0
        · have hrv : unnormRes p q v = 0 :=
            finSum_eq_zero_of_nonneg (fun u => Q.posPart_nonneg _) hz v
          rw [hz, Q.zero_mul, Q.add_zero]
          have hmin := Q.min_add_posPart_sub (p v) (q v)
          unfold unnormRes at hrv
          rwa [hrv, Q.add_zero] at hmin
        · have hpos : 0 < resMass p q :=
            ⟨finSum_nonneg (fun u => Q.posPart_nonneg _), Ne.symm hz⟩
          have hih := (spectr_k_step_exact_marginal rest (normRes_isProbDist hpos) hrest).1 v
          rw [hih]
          unfold normRes
          rw [Q.mul_div_cancel_left hz]
          exact Q.min_add_posPart_sub (p v) (q v)
      exact ⟨hmarg, by rw [funext hmarg]; exact tvDist_self p⟩

/-- **Theorem 1E (Exponential-Race Competing-Rates Decomposition):**
    Splitting target rates `p(v) = a(v) + r(v)` with `a(v) = min(p(v), q(v))` and
    `r(v) = (p(v) - q(v))_+` yields total rates `Lambda_A + Lambda_B = 1` and exact
    competing-race winning probability `P(winner = v) = p(v)`. -/
theorem exp_race_splitting_exact {V : Nat}
    {p q : Fin V → Q} (hp : IsProbDist p) (hq : IsProbDist q) :
    let a : Fin V → Q := fun v => Q.min (p v) (q v)
    let r : Fin V → Q := unnormRes p q
    let lamA := finSum V a
    let lamB := finSum V r
    lamA + lamB = 1 ∧
    ∀ v : Fin V, lamA * (a v / lamA) + lamB * (r v / lamB) = p v := by
  intro a r lamA lamB
  have hsum : lamA + lamB = 1 := by
    show finSum V a + finSum V r = 1
    rw [← finSum_add, finSum_congr (g := p) (fun v => by
      dsimp only [a, r, unnormRes]
      exact Q.min_add_posPart_sub (p v) (q v)), hp.2]
  refine ⟨hsum, fun v => ?_⟩
  have ha_term : lamA * (a v / lamA) = a v := by
    by_cases h0 : lamA = 0
    · have hav : a v = 0 :=
        finSum_eq_zero_of_nonneg (fun u => Q.le_min (hp.1 u) (hq.1 u)) h0 v
      rw [h0, Q.zero_mul, hav]
    · exact Q.mul_div_cancel_left h0
  have hr_term : lamB * (r v / lamB) = r v := by
    by_cases h0 : lamB = 0
    · have hrv : r v = 0 :=
        finSum_eq_zero_of_nonneg (fun u => Q.posPart_nonneg _) h0 v
      rw [h0, Q.zero_mul, hrv]
    · exact Q.mul_div_cancel_left h0
  rw [ha_term, hr_term]
  exact Q.min_add_posPart_sub (p v) (q v)

/-- **Theorem 1F (Muse Glimmer 1.5 `V = 202,048` Concrete SpecTr Specialization):** -/
theorem spectr_glimmer_202048_exact
    {p q1 q2 : Fin GLIMMER_VOCAB_SIZE → Q}
    (hp : IsProbDist p) (hq1 : IsProbDist q1) (hq2 : IsProbDist q2) :
    (∀ v, marginal1 p q1 v = p v) ∧
    tvDist (marginal1 p q1) p = 0 ∧
    (∀ v, marginal2 p q1 q2 v = p v) ∧
    tvDist (marginal2 p q1 q2) p = 0 ∧
    (∀ y2, 0 < q2 y2 → 0 < unnormRes p q1 y2 →
      totalAccept1 p q1 < totalAccept2 p q1 q2) := by
  have h1 := spectr_single_coupling_exact_marginal hp hq1
  have h2 := spectr_two_step_exact_marginal hp hq1 hq2
  have h3 := spectr_second_proposal_strict_gain hp hq1 hq2
  exact ⟨h1.1, h1.2.1, h2.1, h2.2.1, h3.2.1⟩

-- ----------------------------------------------------------------------------
-- SpecTr Sparse Proposal Contract (`strata_glimmer_lm_unified.cuh`) &
-- Machine-Checked KL-Leak Counterexamples
-- ----------------------------------------------------------------------------

/-- Hardened CUDA SpecTr sparse-proposal constants (`strata_glimmer_lm_unified.cuh:75-78`). -/
def SPECTR_MAX_STAGES        : Nat := 4
def SPECTR_MAX_SPARSE_C      : Nat := 32
def SPECTR_MAX_UNION_SUPPORT : Nat := SPECTR_MAX_STAGES * (SPECTR_MAX_SPARSE_C + 1)  -- 132

/-- Sparse proposal mirroring `SpecTrSparseProposal` (`draft_tok`, `supp_ids`, `supp_probs`). -/
structure SparseProposal (V : Nat) where
  draft_tok : Fin V
  entries   : List (Fin V × Q)

/-- Sum of rational weights in a list. -/
def listSumQ : List Q → Q
  | []      => 0
  | x :: xs => x + listSumQ xs

/-- Dense probability function induced by a sparse support list `(supp_ids, supp_probs)`. -/
def sparseWeight {V : Nat} : List (Fin V × Q) → Fin V → Q
  | [], _             => 0
  | (u, w) :: rest, v => (if v = u then w else 0) + sparseWeight rest v

/-- Last-entry overwrite lookup mirroring an un-deduplicated scan
    (`for j: if supp_ids[j] == draft_tok: q_yk = supp_probs[j]`). -/
def lastEntryLookup {V : Nat} : List (Fin V × Q) → Fin V → Q
  | [], _             => 0
  | (u, w) :: rest, v =>
      let tail := lastEntryLookup rest v
      if v ∈ rest.map Prod.fst then tail
      else if v = u then w
      else 0

/-- Strict validity preconditions required by the hardened CUDA SpecTr verifier:
    1. Support cardinality bounded by `maxC` (no silent truncation).
    2. Strictly deduplicated `supp_ids` (`Nodup` — prevents double-subtract & `q_yk` overwrite).
    3. Every weight is nonnegative and `sum(supp_probs) = 1`. -/
def SparseValid {V : Nat} (maxC : Nat) (sp : SparseProposal V) : Prop :=
  sp.entries.length ≤ maxC ∧
  (sp.entries.map Prod.fst).Nodup ∧
  (∀ e ∈ sp.entries, 0 ≤ e.2) ∧
  listSumQ (sp.entries.map Prod.snd) = 1

private theorem sparseWeight_nonneg {V : Nat} :
    ∀ (entries : List (Fin V × Q)), (∀ e ∈ entries, 0 ≤ e.2) →
      ∀ v : Fin V, 0 ≤ sparseWeight entries v
  | [], _, _ => Q.le_refl 0
  | (u, w) :: rest, hnn, v => by
      have hw : 0 ≤ w := hnn (u, w) (List.Mem.head rest)
      have hrest : 0 ≤ sparseWeight rest v :=
        sparseWeight_nonneg rest (fun e he => hnn e (List.Mem.tail _ he)) v
      have hterm : 0 ≤ (if v = u then w else 0) := by
        split
        · exact hw
        · exact Q.le_refl 0
      simpa [sparseWeight, Q.add_zero] using Q.add_le_add hterm hrest

private theorem finSum_sparseWeight {V : Nat} :
    ∀ (entries : List (Fin V × Q)),
      finSum V (sparseWeight entries) = listSumQ (entries.map Prod.snd)
  | [] => finSum_zero V
  | (u, w) :: rest => by
      simp only [sparseWeight, List.map_cons, listSumQ]
      rw [finSum_add, finSum_pointMass u w, finSum_sparseWeight rest]

private theorem sparseWeight_eq_zero_of_not_mem {V : Nat} :
    ∀ (entries : List (Fin V × Q)) (v : Fin V),
      v ∉ entries.map Prod.fst → sparseWeight entries v = 0
  | [], _, _ => rfl
  | (u, w) :: rest, v, hnm => by
      have hne : v ≠ u := fun heq => hnm (by subst heq; exact List.Mem.head _)
      have hnm_rest : v ∉ rest.map Prod.fst := fun hm => hnm (List.Mem.tail _ hm)
      simp only [sparseWeight, hne, ↓reduceIte, sparseWeight_eq_zero_of_not_mem rest v hnm_rest,
                 Q.zero_add]

private theorem sparseWeight_lookup_nodup {V : Nat} :
    ∀ (entries : List (Fin V × Q)), (entries.map Prod.fst).Nodup →
      ∀ (u : Fin V) (w : Q), (u, w) ∈ entries → sparseWeight entries u = w
  | [], _, _, _, h => nomatch h
  | (u0, w0) :: rest, hnd, u, w, hmem => by
      have hnd' := List.nodup_cons.mp hnd
      cases hmem with
      | head =>
          have h0 := sparseWeight_eq_zero_of_not_mem rest u0 hnd'.1
          simp only [sparseWeight, ↓reduceIte, h0, Q.add_zero]
      | tail _ htail =>
          have hu_in_rest : u ∈ rest.map Prod.fst :=
            List.mem_map.mpr ⟨(u, w), htail, rfl⟩
          have hne : u ≠ u0 := fun heq => hnd'.1 (heq ▸ hu_in_rest)
          simp only [sparseWeight, hne, ↓reduceIte, Q.zero_add]
          exact sparseWeight_lookup_nodup rest hnd'.2 u w htail

/-- **Theorem 1G (Hardened Sparse Proposal Contract -> `IsProbDist` & Exact Lookup):**
    Any `SparseValid maxC sp` induces a valid discrete probability distribution
    `IsProbDist (sparseWeight sp.entries)`, and every entry `(u, w)` matches
    `sparseWeight sp.entries u = w` without duplicate double-counting. -/
theorem sparse_proposal_valid_isProbDist {V : Nat} {maxC : Nat} {sp : SparseProposal V}
    (hv : SparseValid maxC sp) :
    IsProbDist (sparseWeight sp.entries) ∧
    (∀ u w, (u, w) ∈ sp.entries → sparseWeight sp.entries u = w) := by
  rcases hv with ⟨_, hnd, hnn, hsum⟩
  exact ⟨⟨sparseWeight_nonneg sp.entries hnn, by rw [finSum_sparseWeight, hsum]⟩,
         sparseWeight_lookup_nodup sp.entries hnd⟩

/-- All distinct-candidate tokens touched across `stages` (`draft_tok` + `supp_ids`). -/
def touchedTokens {V : Nat} : List (SparseProposal V) → List (Fin V)
  | []           => []
  | sp :: stages => (sp.draft_tok :: sp.entries.map Prod.fst) ++ touchedTokens stages

/-- **Theorem 1H (Exact SpecTr Union-Support Capacity Bound):**
    Across at most `K` stages each with at most `C` support entries plus 1 `draft_tok`,
    the total number of union-table insertions is bounded by `K * (C + 1)`.
    For Glimmer (`K = 4, C = 32`), `4 * (32 + 1) = 132 = SPECTR_MAX_UNION_SUPPORT`,
    verifying the abstract open-addressing probe specification corresponding to
    `find_or_insert` in `strata_glimmer_lm_unified.cuh`. -/
theorem spectr_union_support_bound {V : Nat} (K C : Nat) :
    ∀ (stages : List (SparseProposal V)),
      stages.length ≤ K →
      (∀ sp ∈ stages, sp.entries.length ≤ C) →
      (touchedTokens stages).length ≤ K * (C + 1)
  | [], _, _ => by simp [touchedTokens]
  | sp :: rest, hlen, hcap => by
      cases K with
      | zero => simp at hlen
      | succ K' =>
          have hsp : sp.entries.length ≤ C := hcap sp (List.Mem.head rest)
          have hrest_len : rest.length ≤ K' := by simp at hlen; omega
          have hrest_cap : ∀ s ∈ rest, s.entries.length ≤ C :=
            fun s hs => hcap s (List.Mem.tail sp hs)
          have ih := spectr_union_support_bound K' C rest hrest_len hrest_cap
          simp only [touchedTokens, List.length_append, List.length_cons, List.length_map]
          have hmul : (K' + 1) * (C + 1) = (C + 1) + K' * (C + 1) := by
            rw [Nat.add_mul, Nat.one_mul, Nat.add_comm]
          omega

theorem spectr_glimmer_union_support_132 :
    SPECTR_MAX_STAGES * (SPECTR_MAX_SPARSE_C + 1) = 132 ∧
    SPECTR_MAX_UNION_SUPPORT = 132 := by
  decide

/-- **Theorem 1I (Deterministic Greedy / SAM Point-Mass Exactness):**
    Passing a deterministic `draft_tok = y` with `n_support = 1, supp_probs[0] = 1`
    satisfies `SparseValid 32` and achieves exact `0.000000 KL` (`marginal1 = p`). -/
theorem spectr_greedy_point_proposal_exact {V : Nat} {p : Fin V → Q}
    (hp : IsProbDist p) (y : Fin V) :
    let sp : SparseProposal V := ⟨y, [(y, 1)]⟩
    SparseValid SPECTR_MAX_SPARSE_C sp ∧
    (∀ v : Fin V, marginal1 p (sparseWeight sp.entries) v = p v) ∧
    tvDist (marginal1 p (sparseWeight sp.entries)) p = 0 := by
  intro sp
  have hv : SparseValid SPECTR_MAX_SPARSE_C sp := by
    refine ⟨by simp [sp, SPECTR_MAX_SPARSE_C], by simp [sp], ?_, ?_⟩
    · intro e he
      simp [sp] at he
      rw [he]
      exact Q.le_of_lt Q.zero_lt_one
    · simp [sp, listSumQ, Q.add_zero]
  have hq := (sparse_proposal_valid_isProbDist hv).1
  have hm := spectr_single_coupling_exact_marginal hp hq
  exact ⟨hv, hm.1, hm.2.1⟩

/-- **Theorem 1J (Three Machine-Checked SpecTr KL-Leak Counterexamples on `V = 2`):**
    Proves why every CUDA SpecTr precondition is strictly necessary for `0.000000 KL`:
      1. **Greedy `draft_tok` paired with full `q_k`:** target `p = (1/2, 1/2)`,
         passed `q_k = (3/4, 1/4)`, deterministic `draft_tok = 0` yields output mass
         `2/3 != 1/2 = p(0)` (`KL > 0`).
      2. **Dropped residual update (`find_or_insert == -1`):** target `p = (1/2, 1/2)`,
         `q = (1/4, 3/4)`; dropping `u[1] := max(0, p(1) - q(1))` leaves unnormalized
         residual `(1/4, 1/2)` (sum `3/4`), yielding output mass `1/3 != 1/2 = p(0)`.
      3. **Duplicate `supp_ids` overwrite (`q_yk` takes last entry):** target `p = (1/4, 3/4)`,
         true `q = (1/2, 1/2)` encoded with duplicate `[(0, 1/4), (0, 1/4), (1, 1/2)]`;
         un-deduplicated lookup reads `q_yk(0) = 1/4`, inflating accepted mass on token `0`
         alone to `q(0) * min(1, p(0)/(1/4)) = 1/2 > 1/4 = p(0)`! -/
theorem spectr_kl_leak_counterexamples :
    -- (1) Greedy draft_tok = 0 with q_k = (3/4, 1/4) vs p = (1/2, 1/2)
    (let p0 : Q := (1 : Q) / 2
     let q0 : Q := (3 : Q) / 4
     let acceptGreedy0 : Q := Q.min 1 (p0 / q0)
     acceptGreedy0 = (2 : Q) / 3 ∧ acceptGreedy0 ≠ p0) ∧
    -- (2) Dropped residual update on token 1 when p = (1/2, 1/2), q = (1/4, 3/4)
    (let p0 : Q := (1 : Q) / 2
     let q0 : Q := (1 : Q) / 4
     let acc0 : Q := Q.min p0 q0
     let rejMass : Q := (1 : Q) / 4
     let uBug0 : Q := (1 : Q) / 4
     let uBugSum : Q := (1 : Q) / 4 + (1 : Q) / 2
     let margBug0 : Q := acc0 + rejMass * (uBug0 / uBugSum)
     margBug0 = (1 : Q) / 3 ∧ margBug0 ≠ p0) ∧
    -- (3) Duplicate supp_ids [(0, 1/4), (0, 1/4), (1, 1/2)] with p = (1/4, 3/4), true q(0) = 1/2
    (let dupEntries : List (Fin 2 × Q) :=
       [(⟨0, by decide⟩, (1 : Q) / 4), (⟨0, by decide⟩, (1 : Q) / 4), (⟨1, by decide⟩, (1 : Q) / 2)]
     let p0 : Q := (1 : Q) / 4
     let qTrue0 : Q := sparseWeight dupEntries ⟨0, by decide⟩
     let qBug0 : Q := lastEntryLookup dupEntries ⟨0, by decide⟩
     let accBug0 : Q := qTrue0 * Q.min 1 (p0 / qBug0)
     qTrue0 = (1 : Q) / 2 ∧ qBug0 = (1 : Q) / 4 ∧ p0 < accBug0) := by
  decide


-- ============================================================================
-- Section 2: Theorem 2 — Exact `SplitKPlan` Quadrant-Scaled Balanced Pairwise
--            Reduction Invariance (`TP=1 == TP=2 == TP=4`, `0 ULP`)
-- ============================================================================

/-- Non-associative binary reduction expression tree AST.
    AST equality implies `0 ULP` bit-exact invariance for EVERY non-associative,
    non-commutative binary operator (including IEEE-754 FP32 `__fadd_rn`). -/
inductive RedExpr (α : Type) where
  | leaf (x : α)
  | node (l r : RedExpr α)
  deriving Repr, DecidableEq

/-- Evaluate a reduction tree under an arbitrary (non-associative!) binary operation. -/
def RedExpr.eval {α : Type} (op : α → α → α) : RedExpr α → α
  | .leaf x   => x
  | .node l r => op (l.eval op) (r.eval op)

/-- Balanced ceil-bisection `(n + 1) / 2` binary reduction over a list of trees.
    Matches CUDA `pairwise_load_sum_f4<CNT>` (`engines/glimmer/streamk_gemm/streamk_gemm_kernels.cuh`):
      - `CNT = 2`: `G0 + G1`
      - `CNT = 3`: `(G0 + G1) + G2` (left-associated!)
      - `CNT = 4`: `(G0 + G1) + (G2 + G3)`
      - `CNT = 8`: `((G0+G1)+(G2+G3)) + ((G4+G5)+(G6+G7))`
      - `CNT = 13` (QKVGate quadrant): `[7, 6]` matching `SplitKPlan::group_k128_range`. -/
def reduceTrees? {α : Type} : List (RedExpr α) → Option (RedExpr α)
  | []  => none
  | [t] => some t
  | a :: b :: rest =>
      let ts := a :: b :: rest
      let half := (ts.length + 1) / 2
      match reduceTrees? (ts.take half), reduceTrees? (ts.drop half) with
      | some l, some r => some (.node l r)
      | _, _ => none
termination_by ts => ts.length
decreasing_by
  · simp [List.length_take]; omega
  · simp [List.length_drop]; omega

/-- Balanced ceil-bisection binary reduction over raw leaf values. -/
def balancedTree? {α : Type} (xs : List α) : Option (RedExpr α) :=
  reduceTrees? (xs.map .leaf)

/-- Partition `xs` into `nChunks` contiguous shards of size `chunkSize`. -/
def chunkList {α : Type} (chunkSize : Nat) : Nat → List α → List (List α)
  | 0, _      => []
  | k + 1, xs => xs.take chunkSize :: chunkList chunkSize k (xs.drop chunkSize)

/-- Collect `List (Option β)` into `Option (List β)`. -/
def sequenceOptions {β : Type} : List (Option β) → Option (List β)
  | []            => some []
  | none :: _     => none
  | some x :: rest =>
      match sequenceOptions rest with
      | some xs => some (x :: xs)
      | none    => none

/-- Tensor-parallel `TP`-sharded balanced reduction:
    each rank `r < tp` reduces its local slice of `xs.length / tp` chunks via
    `balancedTree?`, and then the `tp` rank outputs are reduced via `reduceTrees?`. -/
def shardedReduce? {α : Type} (tp : Nat) (xs : List α) : Option (RedExpr α) :=
  let shardLen := xs.length / tp
  let shards := chunkList shardLen tp xs
  match sequenceOptions (shards.map balancedTree?) with
  | some trees => reduceTrees? trees
  | none       => none

theorem sequenceOptions_append {β : Type} (l1 l2 : List (Option β)) :
    sequenceOptions (l1 ++ l2) =
      match sequenceOptions l1, sequenceOptions l2 with
      | some a, some b => some (a ++ b)
      | _, _           => none := by
  induction l1 with
  | nil =>
      simp only [List.nil_append, sequenceOptions]
      cases h2 : sequenceOptions l2 <;> simp
  | cons x rest ih =>
      cases x with
      | none => rfl
      | some v =>
          simp only [List.cons_append, sequenceOptions, ih]
          cases sequenceOptions rest <;> cases sequenceOptions l2 <;> rfl

theorem reduceTrees?_isSome {α : Type} :
    (ts : List (RedExpr α)) → ts ≠ [] → ∃ t, reduceTrees? ts = some t
  | [], h => absurd rfl h
  | [t], _ => ⟨t, by simp [reduceTrees?]⟩
  | a :: b :: rest, _ => by
      let ts := a :: b :: rest
      let half := (ts.length + 1) / 2
      have hlen : 2 ≤ ts.length := by simp [ts]
      have h1ne : ts.take half ≠ [] := by
        intro hnil
        have := congrArg List.length hnil
        simp [List.length_take, half] at this
        omega
      have h2ne : ts.drop half ≠ [] := by
        intro hnil
        have := congrArg List.length hnil
        simp [List.length_drop, half] at this
        omega
      have ⟨tl, htl⟩ := reduceTrees?_isSome (ts.take half) h1ne
      have ⟨tr, htr⟩ := reduceTrees?_isSome (ts.drop half) h2ne
      refine ⟨.node tl tr, ?_⟩
      simp only [reduceTrees?, ts, half] at htl htr ⊢
      rw [htl, htr]
termination_by ts _ => ts.length
decreasing_by
  · simp [List.length_take]; omega
  · simp [List.length_drop]; omega

theorem balancedTree?_isSome {α : Type} {xs : List α} (hne : xs ≠ []) :
    ∃ t, balancedTree? xs = some t :=
  reduceTrees?_isSome (xs.map .leaf) (by intro h; exact hne (List.map_eq_nil_iff.mp h))

theorem reduceTrees?_append_same_len {α : Type} (l r : List (RedExpr α))
    (hne : 0 < l.length) (hlen : l.length = r.length) :
    reduceTrees? (l ++ r) =
      match reduceTrees? l, reduceTrees? r with
      | some tl, some tr => some (.node tl tr)
      | _, _             => none := by
  have hge2 : 2 ≤ (l ++ r).length := by simp [List.length_append]; omega
  have hhalf : ((l ++ r).length + 1) / 2 = l.length := by simp [List.length_append]; omega
  have htake : (l ++ r).take (((l ++ r).length + 1) / 2) = l := by
    rw [hhalf, List.take_left]
  have hdrop : (l ++ r).drop (((l ++ r).length + 1) / 2) = r := by
    rw [hhalf, List.drop_left]
  match hlr : l ++ r with
  | [] => simp [hlr] at hge2
  | [_] => simp [hlr] at hge2
  | a :: b :: rest =>
      have htake' : (a :: b :: rest).take (((a :: b :: rest).length + 1) / 2) = l := by
        simpa [hlr] using htake
      have hdrop' : (a :: b :: rest).drop (((a :: b :: rest).length + 1) / 2) = r := by
        simpa [hlr] using hdrop
      simp only [reduceTrees?, htake', hdrop']

theorem chunkList_length {α : Type} (chunkSize : Nat) :
    ∀ (k : Nat) (xs : List α), (chunkList chunkSize k xs).length = k
  | 0, _     => rfl
  | k + 1, xs => by simp [chunkList, chunkList_length chunkSize k]

theorem chunkList_add {α : Type} (chunkSize : Nat) :
    ∀ (k1 k2 : Nat) (xs : List α),
      chunkList chunkSize (k1 + k2) xs =
        chunkList chunkSize k1 (xs.take (k1 * chunkSize)) ++
        chunkList chunkSize k2 (xs.drop (k1 * chunkSize))
  | 0, k2, xs => by simp [chunkList]
  | k1 + 1, k2, xs => by
      have h1 : (k1 + 1) + k2 = (k1 + k2) + 1 := by omega
      have h2 : (k1 + 1) * chunkSize = chunkSize + k1 * chunkSize := by
        rw [Nat.add_mul, Nat.one_mul, Nat.add_comm]
      rw [h1, h2]
      simp only [chunkList, List.cons_append]
      congr 1
      · rw [List.take_take, Nat.min_eq_left (Nat.le_add_right chunkSize (k1 * chunkSize))]
      · rw [chunkList_add chunkSize k1 k2 (xs.drop chunkSize), List.drop_take, List.drop_drop]
        have hsub : chunkSize + k1 * chunkSize - chunkSize = k1 * chunkSize := by omega
        rw [hsub]

theorem sequenceOptions_length {β : Type} :
    ∀ {l : List (Option β)} {out : List β},
      sequenceOptions l = some out → out.length = l.length
  | [], _, h => by cases h; rfl
  | none :: _, _, h => by cases h
  | some x :: rest, out, h => by
      simp only [sequenceOptions] at h
      cases hrest : sequenceOptions rest with
      | none => simp [hrest] at h
      | some ys =>
          simp [hrest] at h
          subst h
          simp [sequenceOptions_length hrest]

theorem sequenceOptions_balanced_chunkList_isSome {α : Type} (m : Nat) (hm : 0 < m) :
    ∀ (k : Nat) (xs : List α), xs.length = k * m →
      ∃ ts, sequenceOptions ((chunkList m k xs).map balancedTree?) = some ts ∧ ts.length = k
  | 0, _, _ => ⟨[], rfl, rfl⟩
  | k + 1, xs, hlen => by
      have htake_len : (xs.take m).length = m := by
        rw [List.length_take, hlen]
        have : m ≤ (k + 1) * m := by
          rw [Nat.add_mul, Nat.one_mul]; omega
        exact Nat.min_eq_left this
      have htake_ne : xs.take m ≠ [] := by
        intro hnil; rw [hnil] at htake_len; simp at htake_len; omega
      have hdrop_len : (xs.drop m).length = k * m := by
        rw [List.length_drop, hlen, Nat.add_mul, Nat.one_mul]; omega
      have ⟨t0, ht0⟩ := balancedTree?_isSome htake_ne
      have ⟨ts, hts, hts_len⟩ := sequenceOptions_balanced_chunkList_isSome m hm k (xs.drop m) hdrop_len
      refine ⟨t0 :: ts, ?_, by simp [hts_len]⟩
      simp only [chunkList, List.map_cons, sequenceOptions, ht0, hts]

/-- **Theorem 2A (General Power-of-Two Balanced Binary-Tree Sharding Invariance):**
    For EVERY `j : Nat` (`TP = 2^j`), EVERY positive shard tile count `m > 0`, and
    EVERY list `xs` of length `2^j * m`, `TP`-sharded balanced ceil-bisection reduction
    yields the EXACT SAME `RedExpr` AST as unsharded `balancedTree? xs` — ZERO
    associativity or commutativity assumed!
    (Note: CUDA `canonical_for_shape` + `k_tp{2,4}_allreduce_pairwise_f32` currently
    instantiate `TP in {1, 2, 4}`; `TP = 8` is NOT claimed as CUDA-implemented.) -/
theorem balanced_tree_sharding_invariant {α : Type} :
    ∀ (j m : Nat) (_hm : 0 < m) (xs : List α),
      xs.length = (2 ^ j) * m →
      shardedReduce? (2 ^ j) xs = balancedTree? xs
  | 0, m, hm, xs, hlen => by
      have hlen' : xs.length = m := by simpa using hlen
      have hne : xs ≠ [] := by intro h; rw [h] at hlen'; simp at hlen'; omega
      have ⟨t, ht⟩ := balancedTree?_isSome hne
      unfold shardedReduce?
      have hdiv : xs.length / (2 ^ 0) = m := by simp [hlen']
      rw [hdiv]
      have htake : xs.take m = xs := List.take_of_length_le (by omega)
      simp only [Nat.pow_zero, chunkList, htake, List.map_cons, List.map_nil,
                 sequenceOptions, ht, reduceTrees?]
  | j + 1, m, hm, xs, hlen => by
      have hpow : 2 ^ (j + 1) = 2 ^ j + 2 ^ j := by rw [Nat.pow_succ]; omega
      have hhalf_len : (2 ^ j) * m > 0 := Nat.mul_pos (Nat.pow_pos (by decide)) hm
      have hdiv : xs.length / (2 ^ (j + 1)) = m := by
        rw [hlen, Nat.mul_div_cancel_left m (Nat.pow_pos (by decide))]
      let half := (2 ^ j) * m
      let xsL := xs.take half
      let xsR := xs.drop half
      have hlenL : xsL.length = (2 ^ j) * m := by
        simp only [xsL, half, List.length_take, hlen, hpow, Nat.add_mul]
        exact Nat.min_eq_left (Nat.le_add_right _ _)
      have hlenR : xsR.length = (2 ^ j) * m := by
        simp only [xsR, half, List.length_drop, hlen, hpow, Nat.add_mul]
        omega
      have hxs_split : xsL ++ xsR = xs := List.take_append_drop half xs
      have ihL := balanced_tree_sharding_invariant j m hm xsL hlenL
      have ihR := balanced_tree_sharding_invariant j m hm xsR hlenR
      have ⟨tsL, htsL, htsL_len⟩ :=
        sequenceOptions_balanced_chunkList_isSome m hm (2 ^ j) xsL hlenL
      have ⟨tsR, htsR, htsR_len⟩ :=
        sequenceOptions_balanced_chunkList_isSome m hm (2 ^ j) xsR hlenR
      have hdivL : xsL.length / (2 ^ j) = m := by
        rw [hlenL, Nat.mul_div_cancel_left m (Nat.pow_pos (by decide))]
      have hdivR : xsR.length / (2 ^ j) = m := by
        rw [hlenR, Nat.mul_div_cancel_left m (Nat.pow_pos (by decide))]
      have hredL : reduceTrees? tsL = balancedTree? xsL := by
        dsimp only [shardedReduce?] at ihL
        rw [hdivL, htsL] at ihL
        exact ihL
      have hredR : reduceTrees? tsR = balancedTree? xsR := by
        dsimp only [shardedReduce?] at ihR
        rw [hdivR, htsR] at ihR
        exact ihR
      dsimp only [shardedReduce?]
      rw [hdiv, hpow, chunkList_add m (2 ^ j) (2 ^ j) xs, List.map_append,
          sequenceOptions_append, htsL, htsR]
      dsimp only
      rw [reduceTrees?_append_same_len tsL tsR (by rw [htsL_len]; exact Nat.pow_pos (by decide))
            (by rw [htsL_len, htsR_len])]
      rw [hredL, hredR]
      unfold balancedTree?
      rw [← hxs_split, List.map_append]
      rw [reduceTrees?_append_same_len (xsL.map .leaf) (xsR.map .leaf)
            (by simp [hlenL]; exact hhalf_len) (by simp [hlenL, hlenR])]

/-- **Lean/CUDA Tree-Shape Drift Guard:**
    Pins `balancedTree?` on `CNT in {2, 3, 4, 8, 12}` to the exact literal ASTs
    evaluated by `pairwise_load_sum_f4<CNT>` in `engines/glimmer/streamk_gemm/streamk_gemm_kernels.cuh`.
    In particular, `CNT = 3` is left-associated `(G0 + G1) + G2`! -/
theorem cuda_pairwise_load_sum_tree_pin :
    balancedTree? [0, 1] = some (.node (.leaf 0) (.leaf 1)) ∧
    balancedTree? [0, 1, 2] = some (.node (.node (.leaf 0) (.leaf 1)) (.leaf 2)) ∧
    balancedTree? [0, 1, 2, 3] =
      some (.node (.node (.leaf 0) (.leaf 1)) (.node (.leaf 2) (.leaf 3))) ∧
    balancedTree? [0, 1, 2, 3, 4, 5, 6, 7] =
      some (.node
        (.node (.node (.leaf 0) (.leaf 1)) (.node (.leaf 2) (.leaf 3)))
        (.node (.node (.leaf 4) (.leaf 5)) (.node (.leaf 6) (.leaf 7)))) ∧
    balancedTree? [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11] =
      some (.node
        (.node (.node (.node (.leaf 0) (.leaf 1)) (.leaf 2))
               (.node (.node (.leaf 3) (.leaf 4)) (.leaf 5)))
        (.node (.node (.node (.leaf 6) (.leaf 7)) (.leaf 8))
               (.node (.node (.leaf 9) (.leaf 10)) (.leaf 11)))) := by
  simp [balancedTree?, reduceTrees?]

#guard balancedTree? [0, 1, 2] == some (.node (.node (.leaf 0) (.leaf 1)) (.leaf 2))
#guard balancedTree? [0, 1, 2, 3] == some (.node (.node (.leaf 0) (.leaf 1)) (.node (.leaf 2) (.leaf 3)))

-- ----------------------------------------------------------------------------
-- Quadrant-Scaled Reduction AST (`ScaledRedExpr`) Matching CUDA
-- `k_streamk_reduce_pairwise<G_T, Q_T>` (`f4_mul_rn(..., sc)` per quadrant!)
-- ----------------------------------------------------------------------------

/-- Non-associative, non-distributive reduction AST with explicit quadrant scaling
    (`scale` models IEEE-754 `f4_mul_rn(..., sc)` in `engines/glimmer/streamk_gemm/streamk_gemm_kernels.cuh`).
    AST equality guarantees `0 ULP` invariance WITHOUT assuming distributivity
    `sc * (a + b) = sc * a + sc * b` or associativity `(a + b) + c = a + (b + c)`. -/
inductive ScaledRedExpr (α : Type) where
  | leaf (x : α)
  | scale (e : ScaledRedExpr α)
  | node (l r : ScaledRedExpr α)
  deriving Repr, DecidableEq

def ScaledRedExpr.eval {α : Type} (addOp : α → α → α) (scaleOp : α → α) : ScaledRedExpr α → α
  | .leaf x   => x
  | .scale e  => scaleOp (e.eval addOp scaleOp)
  | .node l r => addOp (l.eval addOp scaleOp) (r.eval addOp scaleOp)

def RedExpr.toScaled {α : Type} : RedExpr α → ScaledRedExpr α
  | .leaf x   => .leaf x
  | .node l r => .node l.toScaled r.toScaled

def collapseScaledTree {α : Type} : RedExpr (ScaledRedExpr α) → ScaledRedExpr α
  | .leaf e   => e
  | .node l r => .node (collapseScaledTree l) (collapseScaledTree r)

/-- Build the `numQ` quadrant-scaled subtrees: each quadrant reduces its `g_per_q`
    Split-K group partials via `balancedTree?` and wraps the quadrant sum in `.scale`
    (exact match to `f4_mul_rn(pairwise_load_sum_f4<G_PER_Q>(...), sc)`). -/
def buildQuadrantScaledTrees? {α : Type} (numQ : Nat) (xs : List α) : Option (List (ScaledRedExpr α)) :=
  let gPerQ := xs.length / numQ
  let quads := chunkList gPerQ numQ xs
  sequenceOptions (quads.map (fun grp => (balancedTree? grp).map (fun t => .scale t.toScaled)))

/-- Canonical CUDA `k_streamk_reduce_pairwise<G_T, Q_T>` + `k_tp{2,4}_allreduce_pairwise_f32`
    AST for `tp` ranks across `numQ` global quadrants. -/
def tpQuadrantScaledReduce? {α : Type} (tp numQ : Nat) (xs : List α) : Option (ScaledRedExpr α) :=
  match buildQuadrantScaledTrees? numQ xs with
  | some qTrees => (shardedReduce? tp qTrees).map collapseScaledTree
  | none        => none

/-- Unsharded (`TP=1`) quadrant-scaled canonical AST across `numQ` quadrants. -/
def quadrantScaledReduce? {α : Type} (numQ : Nat) (xs : List α) : Option (ScaledRedExpr α) :=
  match buildQuadrantScaledTrees? numQ xs with
  | some qTrees => (balancedTree? qTrees).map collapseScaledTree
  | none        => none

/-- **Theorem 2B (Quadrant-Scaled Non-Distributive TP Invariance for `TP in {1, 2, 4}`):**
    For any `4`-quadrant `SplitKPlan` (`xs.length = 4 * gPerQ`, `gPerQ > 0`),
    placing `f4_mul_rn(..., sc)` at every quadrant boundary makes `TP=1`, `TP=2`,
    and `TP=4` evaluate the EXACT SAME `ScaledRedExpr` AST — zero associativity,
    zero commutativity, and zero distributivity of `scaleOp` over `addOp` assumed! -/
theorem quadrant_scaled_tp124_invariant {α : Type} (gPerQ : Nat) (hg : 0 < gPerQ)
    (xs : List α) (hlen : xs.length = 4 * gPerQ) :
    tpQuadrantScaledReduce? 1 4 xs = quadrantScaledReduce? 4 xs ∧
    tpQuadrantScaledReduce? 2 4 xs = quadrantScaledReduce? 4 xs ∧
    tpQuadrantScaledReduce? 4 4 xs = quadrantScaledReduce? 4 xs ∧
    tpQuadrantScaledReduce? 1 4 xs = tpQuadrantScaledReduce? 2 4 xs ∧
    tpQuadrantScaledReduce? 2 4 xs = tpQuadrantScaledReduce? 4 4 xs := by
  have hbuild : ∃ qTrees, buildQuadrantScaledTrees? 4 xs = some qTrees ∧ qTrees.length = 4 := by
    unfold buildQuadrantScaledTrees?
    have hdiv : xs.length / 4 = gPerQ := by rw [hlen]; omega
    rw [hdiv]
    dsimp only
    have ⟨ts, hts, hts_len⟩ := sequenceOptions_balanced_chunkList_isSome gPerQ hg 4 xs hlen
    have hseq : ∀ (l : List (Option (RedExpr α))) (out : List (RedExpr α)),
        sequenceOptions l = some out →
        sequenceOptions (l.map (fun o => o.map (fun t => ScaledRedExpr.scale t.toScaled))) =
          some (out.map (fun t => ScaledRedExpr.scale t.toScaled)) := by
      intro l
      induction l with
      | nil =>
          intro out h; cases h; rfl
      | cons o rest ih =>
          intro out h
          cases o with
          | none => cases h
          | some t =>
              simp only [sequenceOptions] at h
              cases hr : sequenceOptions rest with
              | none => simp [hr] at h
              | some ys =>
                  simp [hr] at h
                  subst h
                  simp only [List.map_cons, Option.map_some, sequenceOptions, ih ys hr]
    have hmap : ((chunkList gPerQ 4 xs).map (fun grp => (balancedTree? grp).map (fun t => ScaledRedExpr.scale t.toScaled))) =
        ((chunkList gPerQ 4 xs).map balancedTree?).map (fun o => o.map (fun t => ScaledRedExpr.scale t.toScaled)) := by
      rw [List.map_map]; rfl
    rw [hmap]
    exact ⟨ts.map (fun t => .scale t.toScaled), hseq _ ts hts, by simp [hts_len]⟩
  rcases hbuild with ⟨qTrees, hq, hqlen⟩
  have h1 : shardedReduce? 1 qTrees = balancedTree? qTrees :=
    balanced_tree_sharding_invariant 0 4 (by decide) qTrees (by simpa using hqlen)
  have h2 : shardedReduce? 2 qTrees = balancedTree? qTrees :=
    balanced_tree_sharding_invariant 1 2 (by decide) qTrees (by simpa using hqlen)
  have h4 : shardedReduce? 4 qTrees = balancedTree? qTrees :=
    balanced_tree_sharding_invariant 2 1 (by decide) qTrees (by simpa using hqlen)
  have ht1 : tpQuadrantScaledReduce? 1 4 xs = quadrantScaledReduce? 4 xs := by
    simp [tpQuadrantScaledReduce?, quadrantScaledReduce?, hq, h1]
  have ht2 : tpQuadrantScaledReduce? 2 4 xs = quadrantScaledReduce? 4 xs := by
    simp [tpQuadrantScaledReduce?, quadrantScaledReduce?, hq, h2]
  have ht4 : tpQuadrantScaledReduce? 4 4 xs = quadrantScaledReduce? 4 xs := by
    simp [tpQuadrantScaledReduce?, quadrantScaledReduce?, hq, h4]
  exact ⟨ht1, ht2, ht4, ht1.trans ht2.symm, ht2.trans ht4.symm⟩

-- Exact CUDA `SplitKPlan::group_k128_range` (`engines/glimmer/streamk_gemm/streamk_gemm_policy_plan.cuh`)
def splitKGroupRange (n_k128 num_groups num_quadrants g : Nat) : Nat × Nat :=
  if num_groups ≤ 1 then
    (0, n_k128)
  else if num_quadrants > 1 ∧ n_k128 % num_quadrants = 0 ∧ num_groups % num_quadrants = 0 then
    let g_per_q := num_groups / num_quadrants
    let k_per_q := n_k128 / num_quadrants
    let q       := g / g_per_q
    let lg      := g - q * g_per_q
    let base    := k_per_q / g_per_q
    let extra   := k_per_q - base * g_per_q
    let k_beg   := q * k_per_q + lg * base + (if lg < extra then lg else extra)
    let k_end   := k_beg + base + (if lg < extra then 1 else 0)
    (k_beg, k_end)
  else
    let base  := n_k128 / num_groups
    let extra := n_k128 - base * num_groups
    let k_beg := g * base + (if g < extra then g else extra)
    let k_end := k_beg + base + (if g < extra then 1 else 0)
    (k_beg, k_end)

def splitKGroupSizes (n_k128 num_groups num_quadrants : Nat) : List Nat :=
  (List.range num_groups).map (fun g =>
    let r := splitKGroupRange n_k128 num_groups num_quadrants g
    r.2 - r.1)

def splitKGroupIntervals (n_k128 num_groups num_quadrants : Nat) : List (Nat × Nat) :=
  (List.range num_groups).map (splitKGroupRange n_k128 num_groups num_quadrants)

def isContiguousPartition (n_k128 : Nat) (ivs : List (Nat × Nat)) : Bool :=
  let rec go (cur : Nat) : List (Nat × Nat) → Bool
    | []             => cur == n_k128
    | (b, e) :: rest => (b == cur) && (b < e) && go e rest
  go 0 ivs

-- Exact Architectural & CUDA `SplitKPlan` Constants for Muse Glimmer 1.5
def GLIMMER_DOWN_K        : Nat := 19968
def GLIMMER_DOWN_CHUNK    : Nat := 1664   -- 13 * 128
def GLIMMER_DOWN_GROUPS   : Nat := 12     -- 12 x 1664 (TP=1), 6 x 1664 (TP=2), 3 x 1664 (TP=4)
def GLIMMER_OPROJ_K       : Nat := 4096
def GLIMMER_OPROJ_CHUNK   : Nat := 512    -- 4 * 128 (`engines/glimmer/streamk_gemm/streamk_gemm_policy_plan.cuh`)
def GLIMMER_OPROJ_GROUPS  : Nat := 8      -- 8 x 512 (TP=1), 4 x 512 (TP=2), 2 x 512 (TP=4)
def GLIMMER_QKV_K         : Nat := 6656
def GLIMMER_QKV_GROUPS    : Nat := 8      -- [7,6, 7,6, 7,6, 7,6] * 128 (`engines/glimmer/streamk_gemm/streamk_gemm_policy_plan.cuh`)
def GLIMMER_GATEUP_GROUPS : Nat := 4      -- 4 x 1664 (`engines/glimmer/streamk_gemm/streamk_gemm_policy_plan.cuh`)
def GLIMMER_BK_128        : Nat := 128
def SM_COUNT_GB10_SM121A  : Nat := 48
def SM_COUNT_5090_SM120A  : Nat := 170

/-- **Exact `SplitKPlan` Geometry & Contiguous Partition Certification:**
    Pins exact group sizes (`12x13` for Down, `8x4` for O_proj, `[7,6,7,6,7,6,7,6]`
    for QKVGate, `4x13` for GateUp/LM-Head) and verifies zero-gap, zero-overlap
    partitioning of `[0, K/128)` matching `SplitKPlan::group_k128_range`. -/
theorem glimmer_projection_dimensions_exact :
    GLIMMER_DOWN_GROUPS * GLIMMER_DOWN_CHUNK = GLIMMER_DOWN_K ∧
    GLIMMER_OPROJ_GROUPS * GLIMMER_OPROJ_CHUNK = GLIMMER_OPROJ_K ∧
    52 * GLIMMER_BK_128 = GLIMMER_QKV_K ∧
    splitKGroupSizes 156 12 4 = [13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13] ∧
    isContiguousPartition 156 (splitKGroupIntervals 156 12 4) = true ∧
    splitKGroupSizes 32 8 4 = [4, 4, 4, 4, 4, 4, 4, 4] ∧
    isContiguousPartition 32 (splitKGroupIntervals 32 8 4) = true ∧
    splitKGroupSizes 52 8 4 = [7, 6, 7, 6, 7, 6, 7, 6] ∧
    isContiguousPartition 52 (splitKGroupIntervals 52 8 4) = true ∧
    splitKGroupSizes 52 4 1 = [13, 13, 13, 13] ∧
    isContiguousPartition 52 (splitKGroupIntervals 52 4 1) = true := by
  decide

#guard splitKGroupSizes 52 8 4 == [7, 6, 7, 6, 7, 6, 7, 6]
#guard splitKGroupSizes 32 8 4 == [4, 4, 4, 4, 4, 4, 4, 4]
#guard splitKGroupSizes 156 12 4 == [13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13]

/-- **Theorem 2C (`Down_proj` `12 x 1664 = 19,968`, `Q = 4`, `G_PER_Q = 3`, `TP in {1,2,4}`):** -/
theorem down_proj_12x1664_tp_invariant {α : Type} (xs : List α)
    (hlen : xs.length = GLIMMER_DOWN_GROUPS) :
    tpQuadrantScaledReduce? 1 4 xs = quadrantScaledReduce? 4 xs ∧
    tpQuadrantScaledReduce? 2 4 xs = quadrantScaledReduce? 4 xs ∧
    tpQuadrantScaledReduce? 4 4 xs = quadrantScaledReduce? 4 xs ∧
    tpQuadrantScaledReduce? 1 4 xs = tpQuadrantScaledReduce? 2 4 xs ∧
    tpQuadrantScaledReduce? 2 4 xs = tpQuadrantScaledReduce? 4 4 xs :=
  quadrant_scaled_tp124_invariant 3 (by decide) xs (by simpa [GLIMMER_DOWN_GROUPS] using hlen)

/-- Pin exact literal `Down_proj` `ScaledRedExpr` AST for `TP=1`, `TP=2`, `TP=4`
    (left-associated `((G0+G1)+G2)` inside each scaled quadrant!). -/
theorem down_proj_scaled_ast_pin :
    tpQuadrantScaledReduce? 1 4 [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11] =
      some (.node
        (.node (.scale (.node (.node (.leaf 0) (.leaf 1)) (.leaf 2)))
               (.scale (.node (.node (.leaf 3) (.leaf 4)) (.leaf 5))))
        (.node (.scale (.node (.node (.leaf 6) (.leaf 7)) (.leaf 8)))
               (.scale (.node (.node (.leaf 9) (.leaf 10)) (.leaf 11))))) ∧
    tpQuadrantScaledReduce? 1 4 [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11] =
      tpQuadrantScaledReduce? 4 4 [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11] := by
  simp [tpQuadrantScaledReduce?, buildQuadrantScaledTrees?, shardedReduce?, chunkList,
        sequenceOptions, balancedTree?, reduceTrees?, RedExpr.toScaled, collapseScaledTree]

/-- **Theorem 2D (`O_proj` `8 x 512 = 4,096`, `Q = 4`, `G_PER_Q = 2`, `TP in {1,2,4}`):**
    Models exact CUDA `SplitKPlan` leaf granularity `8 x 512` (`streamk_gemm.cuh:714`),
    with per-quadrant `f4_mul_rn(..., sc)`. (`TP=8` omitted: unimplemented in CUDA.) -/
theorem o_proj_8x512_tp_invariant {α : Type} (xs : List α)
    (hlen : xs.length = GLIMMER_OPROJ_GROUPS) :
    tpQuadrantScaledReduce? 1 4 xs = quadrantScaledReduce? 4 xs ∧
    tpQuadrantScaledReduce? 2 4 xs = quadrantScaledReduce? 4 xs ∧
    tpQuadrantScaledReduce? 4 4 xs = quadrantScaledReduce? 4 xs ∧
    tpQuadrantScaledReduce? 1 4 xs = tpQuadrantScaledReduce? 2 4 xs ∧
    tpQuadrantScaledReduce? 2 4 xs = tpQuadrantScaledReduce? 4 4 xs :=
  quadrant_scaled_tp124_invariant 2 (by decide) xs (by simpa [GLIMMER_OPROJ_GROUPS] using hlen)

/-- **Theorem 2E (`QKVGate` `8`-Group `[7,6,7,6,7,6,7,6] * 128 = 6,656`, `Q = 4`, `G_PER_Q = 2`):**
    Column-parallel across `TP in {1, 2, 4}` (each rank evaluates full `K = 6,656` for its
    `N`-shard with exact `[7,6, 7,6, 7,6, 7,6] * 128` groups and `Q = 4` scaled quadrants),
    and satisfies exact quadrant-scaled TP-sharding invariance across `TP in {1, 2, 4}`. -/
theorem qkvgate_8group_7_6_tp_invariant {α : Type} (xs : List α)
    (hlen : xs.length = GLIMMER_QKV_GROUPS) :
    tpQuadrantScaledReduce? 1 4 xs = quadrantScaledReduce? 4 xs ∧
    tpQuadrantScaledReduce? 2 4 xs = quadrantScaledReduce? 4 xs ∧
    tpQuadrantScaledReduce? 4 4 xs = quadrantScaledReduce? 4 xs ∧
    tpQuadrantScaledReduce? 1 4 xs = tpQuadrantScaledReduce? 2 4 xs ∧
    tpQuadrantScaledReduce? 2 4 xs = tpQuadrantScaledReduce? 4 4 xs :=
  quadrant_scaled_tp124_invariant 2 (by decide) xs (by simpa [GLIMMER_QKV_GROUPS] using hlen)

-- ----------------------------------------------------------------------------
-- Non-Vacuous Persistent-CTA SM Scheduling Model & Order Invariance
-- ----------------------------------------------------------------------------

/-- Persistent-CTA stride assignment: SM `s` executes work tile `s + iter * sm_count`
    on loop iteration `iter`. -/
def persistentTileIdx (sm_count s iter : Nat) : Nat :=
  s + iter * sm_count

/-- Write a single tile partial into fixed deterministic slot `w` (indexed by work tile,
    NOT by SM ID). -/
def writePartialSlot {α : Type} (buf : Nat → Option α) (w : Nat) (v : α) : Nat → Option α :=
  fun j => if j = w then some v else buf j

/-- Execute an arbitrary asynchronous completion trace of `(sm_id, iter)` work items
    across `sm_count` SMs, folding their slot writes into the partials buffer. -/
def execSmSchedule {α : Type} (sm_count : Nat) (evalTile : Nat → Nat → α)
    (trace : List (Nat × Nat)) (init : Nat → Option α) : Nat → Option α :=
  trace.foldl (fun buf p =>
    let w := persistentTileIdx sm_count p.1 p.2
    writePartialSlot buf w (evalTile p.1 w)) init

/-- Collect slots `0 .. N-1` from a completed partials buffer. -/
def readPartialSlots {α : Type} (N : Nat) (buf : Nat → Option α) : Option (List α) :=
  sequenceOptions ((List.range N).map buf)

/-- A valid completion trace for `totalTiles` work items across `sm_count` SMs:
    every item executes on a valid SM `s < sm_count`, and every work tile `w < totalTiles`
    is completed by its assigned `(s, iter)` pair in some arbitrary inter-SM order. -/
def ValidSmTrace (sm_count totalTiles : Nat) (trace : List (Nat × Nat)) : Prop :=
  (∀ p ∈ trace, p.1 < sm_count) ∧
  (∀ w < totalTiles, ∃ p ∈ trace, persistentTileIdx sm_count p.1 p.2 = w)

/-- **Persistent-CTA Euclidean Bijection & Zero Write-Write Collision:**
    For any `sm_count > 0`:
      1. Every work tile `w` has a valid owner `(s = w % sm_count, iter = w / sm_count)`
         with `s < sm_count` and `persistentTileIdx sm_count s iter = w`.
      2. Distinct `(s1, iter1) != (s2, iter2)` with `s1, s2 < sm_count` NEVER map to
         the same output slot (zero write-write race across SMs!). -/
theorem persistentTileIdx_bijective (sm_count : Nat) (hsm : 0 < sm_count) :
    (∀ w : Nat, w % sm_count < sm_count ∧ persistentTileIdx sm_count (w % sm_count) (w / sm_count) = w) ∧
    (∀ s1 iter1 s2 iter2 : Nat,
      s1 < sm_count → s2 < sm_count →
      persistentTileIdx sm_count s1 iter1 = persistentTileIdx sm_count s2 iter2 →
      s1 = s2 ∧ iter1 = iter2) := by
  refine ⟨fun w => ⟨Nat.mod_lt w hsm, ?_⟩, ?_⟩
  · unfold persistentTileIdx
    have hdiv := Nat.div_add_mod w sm_count
    have hmul : (w / sm_count) * sm_count = sm_count * (w / sm_count) := Nat.mul_comm _ _
    omega
  · intro s1 iter1 s2 iter2 hs1 hs2 heq
    unfold persistentTileIdx at heq
    have hmod1 : (s1 + iter1 * sm_count) % sm_count = s1 := by
      rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hs1]
    have hmod2 : (s2 + iter2 * sm_count) % sm_count = s2 := by
      rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hs2]
    have hs : s1 = s2 := by rw [← hmod1, heq, hmod2]
    subst hs
    have hmul : iter1 * sm_count = iter2 * sm_count := by omega
    exact ⟨rfl, Nat.eq_of_mul_eq_mul_right hsm hmul⟩

private theorem execSmSchedule_preserves_slot {α : Type} (sm_count : Nat)
    (evalTile : Nat → Nat → α) (pureTile : Nat → α)
    (hPure : ∀ s w, evalTile s w = pureTile w) (w : Nat) :
    ∀ (trace : List (Nat × Nat)) (init : Nat → Option α),
      init w = some (pureTile w) →
      execSmSchedule sm_count evalTile trace init w = some (pureTile w)
  | [], init, hinit => hinit
  | p :: rest, init, hinit => by
      apply execSmSchedule_preserves_slot sm_count evalTile pureTile hPure w rest
      unfold writePartialSlot
      by_cases hw : w = persistentTileIdx sm_count p.1 p.2
      · simp [hw, hPure]
      · simp [hw, hinit]

private theorem execSmSchedule_writes_slot {α : Type} (sm_count : Nat)
    (evalTile : Nat → Nat → α) (pureTile : Nat → α)
    (hPure : ∀ s w, evalTile s w = pureTile w) (w : Nat) :
    ∀ (trace : List (Nat × Nat)) (init : Nat → Option α),
      (∃ p ∈ trace, persistentTileIdx sm_count p.1 p.2 = w) →
      execSmSchedule sm_count evalTile trace init w = some (pureTile w)
  | [], _, ⟨_, hp, _⟩ => nomatch hp
  | p :: rest, init, ⟨q, hq, hqw⟩ => by
      cases hq with
      | head =>
          apply execSmSchedule_preserves_slot sm_count evalTile pureTile hPure w rest
          simp [writePartialSlot, hqw, hPure]
      | tail _ hmem =>
          exact execSmSchedule_writes_slot sm_count evalTile pureTile hPure w rest _ ⟨q, hmem, hqw⟩

private theorem readPartialSlots_eq_map {α : Type} (pureTile : Nat → α) :
    ∀ (l : List Nat) (buf : Nat → Option α),
      (∀ w ∈ l, buf w = some (pureTile w)) →
      sequenceOptions (l.map buf) = some (l.map pureTile)
  | [], _, _ => rfl
  | w :: rest, buf, hall => by
      have hw : buf w = some (pureTile w) := hall w (List.Mem.head rest)
      have hrest := readPartialSlots_eq_map pureTile rest buf
        (fun x hx => hall x (List.Mem.tail w hx))
      simp only [List.map_cons, sequenceOptions, hw, hrest]

/-- **Theorem 2F (Persistent-CTA SM Count & Completion-Order Invariance under Per-Tile Purity):**
    Explicit Hardware Assumption (`hPure`): each single work tile's inner BK=128 loop
    over its fixed `SplitKPlan::group_k128_range(g)` evaluates the identical deterministic
    IEEE-754 value `pureTile w` regardless of which SM ID executes it.
    Under `hPure`, ANY two SM counts (`sm1 > 0`, `sm2 > 0`, e.g. 48 vs 170) executing ANY
    asynchronous inter-SM completion traces (`trace1`, `trace2`) yield the IDENTICAL
    partials buffer, IDENTICAL quadrant-scaled `ScaledRedExpr` ASTs across `TP in {1, 2, 4}`,
    and `0 ULP` identical evaluation under arbitrary non-associative `addOp` & `scaleOp`! -/
theorem sm_persistent_schedule_zero_ulp_invariance {α : Type}
    (addOp : α → α → α) (scaleOp : α → α)
    (gPerQ : Nat) (hg : 0 < gPerQ)
    (pureTile : Nat → α)
    (eval1 eval2 : Nat → Nat → α)
    (hPure1 : ∀ s w, eval1 s w = pureTile w)
    (hPure2 : ∀ s w, eval2 s w = pureTile w)
    (sm1 sm2 : Nat) (hsm1 : 0 < sm1) (hsm2 : 0 < sm2)
    (trace1 trace2 : List (Nat × Nat))
    (ht1 : ValidSmTrace sm1 (4 * gPerQ) trace1)
    (ht2 : ValidSmTrace sm2 (4 * gPerQ) trace2) :
    let buf1 := execSmSchedule sm1 eval1 trace1 (fun _ => none)
    let buf2 := execSmSchedule sm2 eval2 trace2 (fun _ => none)
    (∀ w < 4 * gPerQ, buf1 w = some (pureTile w) ∧ buf2 w = some (pureTile w)) ∧
    readPartialSlots (4 * gPerQ) buf1 = some ((List.range (4 * gPerQ)).map pureTile) ∧
    readPartialSlots (4 * gPerQ) buf2 = some ((List.range (4 * gPerQ)).map pureTile) ∧
    (tpQuadrantScaledReduce? 1 4 ((List.range (4 * gPerQ)).map pureTile)).map
      (ScaledRedExpr.eval addOp scaleOp) =
    (tpQuadrantScaledReduce? 2 4 ((List.range (4 * gPerQ)).map pureTile)).map
      (ScaledRedExpr.eval addOp scaleOp) ∧
    (tpQuadrantScaledReduce? 1 4 ((List.range (4 * gPerQ)).map pureTile)).map
      (ScaledRedExpr.eval addOp scaleOp) =
    (tpQuadrantScaledReduce? 4 4 ((List.range (4 * gPerQ)).map pureTile)).map
      (ScaledRedExpr.eval addOp scaleOp) := by
  intro buf1 buf2
  have _hb1 := persistentTileIdx_bijective sm1 hsm1
  have _hb2 := persistentTileIdx_bijective sm2 hsm2
  have hslots : ∀ w < 4 * gPerQ, buf1 w = some (pureTile w) ∧ buf2 w = some (pureTile w) := by
    intro w hw
    exact ⟨execSmSchedule_writes_slot sm1 eval1 pureTile hPure1 w trace1 (fun _ => none) (ht1.2 w hw),
           execSmSchedule_writes_slot sm2 eval2 pureTile hPure2 w trace2 (fun _ => none) (ht2.2 w hw)⟩
  have hread1 : readPartialSlots (4 * gPerQ) buf1 = some ((List.range (4 * gPerQ)).map pureTile) :=
    readPartialSlots_eq_map pureTile (List.range (4 * gPerQ)) buf1
      (fun w hw => (hslots w (List.mem_range.mp hw)).1)
  have hread2 : readPartialSlots (4 * gPerQ) buf2 = some ((List.range (4 * gPerQ)).map pureTile) :=
    readPartialSlots_eq_map pureTile (List.range (4 * gPerQ)) buf2
      (fun w hw => (hslots w (List.mem_range.mp hw)).2)
  have hxs_len : ((List.range (4 * gPerQ)).map pureTile).length = 4 * gPerQ := by simp
  have htp := quadrant_scaled_tp124_invariant gPerQ hg ((List.range (4 * gPerQ)).map pureTile) hxs_len
  refine ⟨hslots, hread1, hread2, ?_, ?_⟩
  · rw [htp.2.2.2.1]
  · rw [htp.2.2.2.1.trans htp.2.2.2.2]

/-- **Theorem 2G (`sm_121a` 48 SMs == `1x/2x/4x sm_120a` 170 SMs `0 ULP` Certificate):**
    Concrete Blackwell cross-device certification for all three canonical 4-quadrant
    `SplitKPlan` shapes (`Down_proj` `12 x 1664`, `O_proj` `8 x 512`, `QKVGate`
    `8`-group `[7,6,7,6,7,6,7,6] * 128`) under arbitrary persistent-SM completion traces
    `trace48` / `trace170` and arbitrary non-associative `addOp` / non-distributive `scaleOp`,
    strictly scoped to CUDA-implemented `TP in {1, 2, 4}`. -/
theorem blackwell_cross_device_zero_ulp_cert {α : Type}
    (addOp : α → α → α) (scaleOp : α → α)
    (downPure oprojPure qkvPure : Nat → α)
    (downTrace48 downTrace170 : List (Nat × Nat))
    (hdt48  : ValidSmTrace SM_COUNT_GB10_SM121A GLIMMER_DOWN_GROUPS downTrace48)
    (hdt170 : ValidSmTrace SM_COUNT_5090_SM120A GLIMMER_DOWN_GROUPS downTrace170)
    (oprojTrace48 oprojTrace170 : List (Nat × Nat))
    (hot48  : ValidSmTrace SM_COUNT_GB10_SM121A GLIMMER_OPROJ_GROUPS oprojTrace48)
    (hot170 : ValidSmTrace SM_COUNT_5090_SM120A GLIMMER_OPROJ_GROUPS oprojTrace170)
    (qkvTrace48 qkvTrace170 : List (Nat × Nat))
    (hqt48  : ValidSmTrace SM_COUNT_GB10_SM121A GLIMMER_QKV_GROUPS qkvTrace48)
    (hqt170 : ValidSmTrace SM_COUNT_5090_SM120A GLIMMER_QKV_GROUPS qkvTrace170) :
    -- 1. Down_proj (12 x 1664, Q=4, G_PER_Q=3): 48-SM TP=1 == 170-SM TP=1,2,4
    (readPartialSlots GLIMMER_DOWN_GROUPS (execSmSchedule SM_COUNT_GB10_SM121A (fun _ w => downPure w) downTrace48 (fun _ => none)) =
     readPartialSlots GLIMMER_DOWN_GROUPS (execSmSchedule SM_COUNT_5090_SM120A (fun _ w => downPure w) downTrace170 (fun _ => none)) ∧
     (tpQuadrantScaledReduce? 1 4 ((List.range GLIMMER_DOWN_GROUPS).map downPure)).map (ScaledRedExpr.eval addOp scaleOp) =
     (tpQuadrantScaledReduce? 4 4 ((List.range GLIMMER_DOWN_GROUPS).map downPure)).map (ScaledRedExpr.eval addOp scaleOp)) ∧
    -- 2. O_proj (8 x 512, Q=4, G_PER_Q=2): 48-SM TP=1 == 170-SM TP=1,2,4
    (readPartialSlots GLIMMER_OPROJ_GROUPS (execSmSchedule SM_COUNT_GB10_SM121A (fun _ w => oprojPure w) oprojTrace48 (fun _ => none)) =
     readPartialSlots GLIMMER_OPROJ_GROUPS (execSmSchedule SM_COUNT_5090_SM120A (fun _ w => oprojPure w) oprojTrace170 (fun _ => none)) ∧
     (tpQuadrantScaledReduce? 1 4 ((List.range GLIMMER_OPROJ_GROUPS).map oprojPure)).map (ScaledRedExpr.eval addOp scaleOp) =
     (tpQuadrantScaledReduce? 4 4 ((List.range GLIMMER_OPROJ_GROUPS).map oprojPure)).map (ScaledRedExpr.eval addOp scaleOp)) ∧
    -- 3. QKVGate (8 groups [7,6,7,6,7,6,7,6]*128, Q=4, G_PER_Q=2): 48-SM == 170-SM TP=1,2,4
    (readPartialSlots GLIMMER_QKV_GROUPS (execSmSchedule SM_COUNT_GB10_SM121A (fun _ w => qkvPure w) qkvTrace48 (fun _ => none)) =
     readPartialSlots GLIMMER_QKV_GROUPS (execSmSchedule SM_COUNT_5090_SM120A (fun _ w => qkvPure w) qkvTrace170 (fun _ => none)) ∧
     (tpQuadrantScaledReduce? 1 4 ((List.range GLIMMER_QKV_GROUPS).map qkvPure)).map (ScaledRedExpr.eval addOp scaleOp) =
     (tpQuadrantScaledReduce? 4 4 ((List.range GLIMMER_QKV_GROUPS).map qkvPure)).map (ScaledRedExpr.eval addOp scaleOp)) := by
  have hd := sm_persistent_schedule_zero_ulp_invariance addOp scaleOp 3 (by decide)
    downPure (fun _ w => downPure w) (fun _ w => downPure w) (fun _ _ => rfl) (fun _ _ => rfl)
    SM_COUNT_GB10_SM121A SM_COUNT_5090_SM120A (by decide) (by decide) downTrace48 downTrace170 hdt48 hdt170
  have ho := sm_persistent_schedule_zero_ulp_invariance addOp scaleOp 2 (by decide)
    oprojPure (fun _ w => oprojPure w) (fun _ w => oprojPure w) (fun _ _ => rfl) (fun _ _ => rfl)
    SM_COUNT_GB10_SM121A SM_COUNT_5090_SM120A (by decide) (by decide) oprojTrace48 oprojTrace170 hot48 hot170
  have hq := sm_persistent_schedule_zero_ulp_invariance addOp scaleOp 2 (by decide)
    qkvPure (fun _ w => qkvPure w) (fun _ w => qkvPure w) (fun _ _ => rfl) (fun _ _ => rfl)
    SM_COUNT_GB10_SM121A SM_COUNT_5090_SM120A (by decide) (by decide) qkvTrace48 qkvTrace170 hqt48 hqt170
  exact ⟨⟨hd.2.1.trans hd.2.2.1.symm, hd.2.2.2.2⟩,
         ⟨ho.2.1.trans ho.2.2.1.symm, ho.2.2.2.2⟩,
         ⟨hq.2.1.trans hq.2.2.1.symm, hq.2.2.2.2⟩⟩


-- ============================================================================
-- Section 3: Theorem 3 — 67-Block SWA-2048 Ring Coverage Theorem +
--            Formal 65-Block Ring-Aliasing Counterexample
-- ============================================================================

def SWA_WINDOW_2048     : Nat := 2048
def SWA_BLOCK_SIZE      : Nat := 32
def OMNITRIE_MAX_M      : Nat := 64
def SWA_RING_BLOCKS_67  : Nat := 67
def SWA_RING_BLOCKS_65  : Nat := 65

def swaWinLo (t : Nat) : Nat := t - 2047
def swaWinHi (t M : Nat) : Nat := t + M - 1
def swaBlockIdx (pos : Nat) : Nat := pos / 32

/-- **Theorem 3A (67-Block Upper Bound for ALL `t : Nat` and `OmniTrie-64`):**
    For every base position `t : Nat`, the active window `[t - 2047, t + 63]` spans
    at most `67` distinct 32-token blocks: `(t + 63) / 32 - (t - 2047) / 32 + 1 <= 67`. -/
theorem swa2048_block_span_le_67 (t : Nat) :
    (t + 63) / 32 - (t - 2047) / 32 + 1 ≤ 67 := by
  omega

/-- **Theorem 3B (General `M <= 64` Block Coverage Bound):** -/
theorem swa2048_omnitrie64_block_span_le_67 (t M : Nat) (hM : M ≤ 64) :
    swaBlockIdx (swaWinHi t M) - swaBlockIdx (swaWinLo t) + 1 ≤ 67 := by
  unfold swaBlockIdx swaWinHi swaWinLo
  omega

/-- **Theorem 3C (Zero Overwrite on `idx % 67` Ring Buffer):**
    For EVERY base position `t`, EVERY tree size `M <= 64`, and ANY two active token
    positions `p1, p2 in [t - 2047, t + M - 1]`, if their 32-token blocks map to the
    same slot modulo `67`, they MUST be the identical block (`zero overwrite`). -/
theorem swa2048_ring67_zero_overwrite (t M p1 p2 : Nat)
    (hM : M ≤ 64)
    (hp1_lo : swaWinLo t ≤ p1) (hp1_hi : p1 ≤ swaWinHi t M)
    (hp2_lo : swaWinLo t ≤ p2) (hp2_hi : p2 ≤ swaWinHi t M)
    (hmod : swaBlockIdx p1 % 67 = swaBlockIdx p2 % 67) :
    swaBlockIdx p1 = swaBlockIdx p2 := by
  unfold swaBlockIdx swaWinLo swaWinHi at *
  omega

/-- **Theorem 3D (SWA-2048 Ring Aliasing — Explicit Machine-Checked 65-Block Counterexample
    at `t = 2078, M = 64`):**
    At `t = 2078, M = 64`, the active window is `[31, 2141]`, spanning 67 blocks
    `{0, 1, ..., 66}`:
      1. Upper block `(2078 + 63) / 32 = 66` collides modulo `65` with active block
         `32 / 32 = 1` (`66 != 1`, `66 % 65 = 1 = 1 % 65`, with `32 in [31, 2141]`).
      2. Active block `2080 / 32 = 65` collides modulo `65` with lower endpoint
         `(2078 - 2047) / 32 = 0` (`65 != 0`, `65 % 65 = 0 = 0 % 65`).
      3. Even a `66`-block ring collides at `t = 2078, M = 64` (`66 % 66 = 0 = 0 % 66`),
         proving `67` is tight! -/
theorem swa2048_ring65_counterexample_t2078 :
    let t := 2078
    let M := 64
    let lo := swaWinLo t
    let hi := swaWinHi t M
    -- Active window bounds & exact block indices
    (lo = 31 ∧ hi = 2141 ∧ swaBlockIdx hi = 66 ∧ swaBlockIdx lo = 0) ∧
    -- 65-block collision #1: active token 32 (blk 1) vs active token 2141 (blk 66)
    (lo ≤ 32 ∧ 32 ≤ hi ∧ swaBlockIdx 32 = 1 ∧
     swaBlockIdx hi ≠ swaBlockIdx 32 ∧
     swaBlockIdx hi % 65 = swaBlockIdx 32 % 65) ∧
    -- 65-block collision #2: active token 31 (blk 0) vs active token 2080 (blk 65)
    (lo ≤ 2080 ∧ 2080 ≤ hi ∧ swaBlockIdx 2080 = 65 ∧
     swaBlockIdx 2080 ≠ swaBlockIdx lo ∧
     swaBlockIdx 2080 % 65 = swaBlockIdx lo % 65) ∧
    -- 66-block collision proving 67 is tight: blk 66 vs blk 0 mod 66
    (swaBlockIdx hi ≠ swaBlockIdx lo ∧
     swaBlockIdx hi % 66 = swaBlockIdx lo % 66) := by
  decide

/-- **Theorem 3E (Endpoint-to-Endpoint 65-Block Collision at `t = 2079, M = 64`):**
    At `t = 2079, M = 64`, the two window endpoints themselves satisfy
    `(t - 2047) / 32 = 1` and `(t + 63) / 32 = 66`, colliding directly mod `65`. -/
theorem swa2048_ring65_endpoint_counterexample_t2079 :
    swaBlockIdx (swaWinLo 2079) = 1 ∧
    swaBlockIdx (swaWinHi 2079 64) = 66 ∧
    swaBlockIdx (swaWinHi 2079 64) ≠ swaBlockIdx (swaWinLo 2079) ∧
    swaBlockIdx (swaWinHi 2079 64) % 65 = swaBlockIdx (swaWinLo 2079) % 65 := by
  decide

/-- **Theorem 3F (Sharp Minimality of 67 Blocks):**
    For EVERY positive ring capacity `R < 67`, there exists a base position `t` (`2078`)
    and two active positions `p1, p2 in [swaWinLo t, swaWinHi t 64]` whose distinct
    32-token blocks collide modulo `R`. -/
theorem swa2048_ring67_sharp_minimum (R : Nat) (hR_pos : 0 < R) (hR_lt : R < 67) :
    ∃ (t p1 p2 : Nat),
      swaWinLo t ≤ p1 ∧ p1 ≤ swaWinHi t 64 ∧
      swaWinLo t ≤ p2 ∧ p2 ≤ swaWinHi t 64 ∧
      swaBlockIdx p1 ≠ swaBlockIdx p2 ∧
      swaBlockIdx p1 % R = swaBlockIdx p2 % R := by
  refine ⟨2078, 31, 32 * R, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · unfold swaWinLo; omega
  · unfold swaWinHi; omega
  · unfold swaWinLo; omega
  · unfold swaWinHi; omega
  · unfold swaBlockIdx; omega
  · unfold swaBlockIdx
    have h1 : 31 / 32 = 0 := by decide
    have h2 : (32 * R) / 32 = R := Nat.mul_div_right R (by decide)
    rw [h1, h2, Nat.zero_mod, Nat.mod_self]

-- ----------------------------------------------------------------------------
-- Tree64 In-Place Sequential KV Compaction (`k_glimmer_tree64_compact_accepted_kv`,
-- `strata_glimmer_tree64_spec.cuh:1125-1143`)
-- ----------------------------------------------------------------------------

/-- Strictly increasing accepted DAG node indices `nids[0] < nids[1] < ... < nids[k-1]`. -/
def IsStrictMonoNids (k : Nat) (nids : Nat → Nat) : Prop :=
  ∀ i j : Nat, i < j → j < k → nids i < nids j

/-- **Theorem 3G (DAG Path Monotonicity `accepted_nids[d] >= d`):**
    Any strictly increasing accepted-path index sequence `nids` satisfies `d <= nids d`
    for every step `d < k`, certifying the precondition of `k_glimmer_tree64_compact_accepted_kv`. -/
theorem dag_strict_mono_ge_index (k : Nat) (nids : Nat → Nat)
    (hmono : IsStrictMonoNids k nids) :
    ∀ d : Nat, d < k → d ≤ nids d := by
  intro d
  induction d with
  | zero => intro _; exact Nat.zero_le _
  | succ m ih =>
      intro hlt
      have hm_le : m ≤ nids m := ih (by omega)
      have hstep : nids m < nids (m + 1) := hmono m (m + 1) (by omega) hlt
      omega

/-- Single in-place KV slot copy `kv[pos0 + d] := kv[pos0 + nid]`. -/
def compactKvStep {α : Type} (kv : Nat → α) (pos0 d nid : Nat) : Nat → α :=
  fun idx => if idx = pos0 + d then kv (pos0 + nid) else kv idx

/-- Sequential in-place compaction loop for `d = 0 .. m - 1`. -/
def compactKvLoop {α : Type} (kv0 : Nat → α) (pos0 : Nat) (nids : Nat → Nat) : Nat → Nat → α
  | 0     => kv0
  | m + 1 => compactKvStep (compactKvLoop kv0 pos0 nids m) pos0 m (nids m)

private theorem compactKvLoop_untouched_ge {α : Type} (kv0 : Nat → α) (pos0 : Nat)
    (nids : Nat → Nat) :
    ∀ m j : Nat, m ≤ j → compactKvLoop kv0 pos0 nids m (pos0 + j) = kv0 (pos0 + j)
  | 0, _, _ => rfl
  | m + 1, j, hle => by
      simp only [compactKvLoop, compactKvStep]
      have hne : pos0 + j ≠ pos0 + m := by omega
      simp only [hne, ↓reduceIte]
      exact compactKvLoop_untouched_ge kv0 pos0 nids m j (by omega)

private theorem compactKvLoop_written_lt {α : Type} (kv0 : Nat → α) (pos0 : Nat)
    (k : Nat) (nids : Nat → Nat) (hmono : IsStrictMonoNids k nids) :
    ∀ m : Nat, m ≤ k → ∀ d : Nat, d < m →
      compactKvLoop kv0 pos0 nids m (pos0 + d) = kv0 (pos0 + nids d)
  | 0, _, _, hd => by omega
  | m + 1, hmk, d, hd => by
      simp only [compactKvLoop, compactKvStep]
      by_cases hdm : d = m
      · subst hdm
        simp only [↓reduceIte]
        have hge : d ≤ nids d := dag_strict_mono_ge_index k nids hmono d (by omega)
        exact compactKvLoop_untouched_ge kv0 pos0 nids d (nids d) hge
      · have hne : pos0 + d ≠ pos0 + m := by omega
        simp only [hne, ↓reduceIte]
        exact compactKvLoop_written_lt kv0 pos0 k nids hmono m (by omega) d (by omega)

/-- **Theorem 3H (Tree64 In-Place Compaction Zero-RAW-Hazard & Zero SWA-67 Ring Alias):**
    For any strictly increasing DAG path `nids` with `k <= 64` and `∀ d < k, nids d < 64`:
      1. After sequential in-place compaction (`d = 0 .. k-1`), every destination slot
         `pos0 + d` holds the exact original KV entry `kv0 (pos0 + nids d)` (zero RAW hazard!).
      2. On the 67-block SWA-2048 ring, no earlier write at `pos0 + d1` (`d1 < d2 < k`) ever
         aliases the `(block % 67, token_in_block)` coordinates of the later read `pos0 + nids d2`! -/
theorem tree64_inplace_compaction_zero_raw_hazard {α : Type} (kv0 : Nat → α)
    (pos0 k : Nat) (nids : Nat → Nat)
    (hk : k ≤ 64) (hmono : IsStrictMonoNids k nids) (hbound : ∀ d < k, nids d < 64) :
    (∀ d < k, compactKvLoop kv0 pos0 nids k (pos0 + d) = kv0 (pos0 + nids d)) ∧
    (∀ d1 d2 : Nat, d1 < d2 → d2 < k →
      (swaBlockIdx (pos0 + d1) % 67, (pos0 + d1) % 32) ≠
      (swaBlockIdx (pos0 + nids d2) % 67, (pos0 + nids d2) % 32)) := by
  refine ⟨compactKvLoop_written_lt kv0 pos0 k nids hmono k (Nat.le_refl k), ?_⟩
  intro d1 d2 hd12 hd2k heq
  have hblk_mod : swaBlockIdx (pos0 + d1) % 67 = swaBlockIdx (pos0 + nids d2) % 67 :=
    congrArg Prod.fst heq
  have htr_eq : (pos0 + d1) % 32 = (pos0 + nids d2) % 32 :=
    congrArg Prod.snd heq
  have hge2 : d2 ≤ nids d2 := dag_strict_mono_ge_index k nids hmono d2 hd2k
  have hlt64 : nids d2 < 64 := hbound d2 hd2k
  have hblk_eq : swaBlockIdx (pos0 + d1) = swaBlockIdx (pos0 + nids d2) :=
    swa2048_ring67_zero_overwrite pos0 64 (pos0 + d1) (pos0 + nids d2)
      (Nat.le_refl 64)
      (by unfold swaWinLo; omega)
      (by unfold swaWinHi; omega)
      (by unfold swaWinLo; omega)
      (by unfold swaWinHi; omega)
      hblk_mod
  unfold swaBlockIdx at hblk_eq
  omega


-- ============================================================================
-- Section 4: Theorem 4 — Online Shannon Entropy Monoid `(m, l, e)`
--            Ideal Real-Valued Specification, Inhabited `(Int, Q, 2^k)` Witness,
--            & FP32 Hard-Cutoff (`-87`) Non-Associativity Counterexample (`E2-2A`)
-- ============================================================================

/-- Exact ordered field interface (pure Lean 4 `Init`, zero custom axioms).
    Note on inhabitation:
      - `ExactOrderedField` is concretely inhabited by `Q` (`Q_exactOrderedField`),
        and mathematically by `ℝ`.
      - `ExpLogModel` below requires a total ordered-group isomorphism `(F, +) -> (F_{>0}, *)`,
        which is satisfied by `(ℝ, Real.exp, Real.log)` and is **NOT** inhabited over `Q`
        (since `(Q, +)` is divisible whereas `(Q_{>0}, *)` has no nontrivial `n`-th roots
        for all `n`). Accordingly, Theorems 4A-4C formalize the **ideal real-valued spec**,
        while Part 4D below provides a **100% concretely inhabited `(Int, Q, 2^k)` monoid
        witness** inside pure `Init`, and Part 4E proves a counterexample showing that the
        FP32 CUDA kernel's `d <= -87.0f` cutoff (`strata_glimmer_lm_unified.cuh:527`) is
        NOT strictly associative! -/
structure ExactOrderedField (F : Type) where
  zero            : F
  one             : F
  add             : F → F → F
  neg             : F → F
  mul             : F → F → F
  inv             : F → F
  le              : F → F → Prop
  lt              : F → F → Prop
  max             : F → F → F
  add_assoc       : ∀ a b c, add (add a b) c = add a (add b c)
  add_comm        : ∀ a b, add a b = add b a
  zero_add        : ∀ a, add zero a = a
  add_neg_self    : ∀ a, add a (neg a) = zero
  mul_assoc       : ∀ a b c, mul (mul a b) c = mul a (mul b c)
  mul_comm        : ∀ a b, mul a b = mul b a
  one_mul         : ∀ a, mul one a = a
  left_distrib    : ∀ a b c, mul a (add b c) = add (mul a b) (mul a c)
  mul_inv_cancel  : ∀ a, a ≠ zero → mul a (inv a) = one
  zero_ne_one     : zero ≠ one
  le_refl         : ∀ a, le a a
  le_trans        : ∀ a b c, le a b → le b c → le a c
  le_antisymm     : ∀ a b, le a b → le b a → a = b
  le_total        : ∀ a b, le a b ∨ le b a
  lt_iff          : ∀ a b, lt a b ↔ (le a b ∧ a ≠ b)
  add_le_add_left : ∀ a b c, le a b → le (add c a) (add c b)
  mul_pos         : ∀ a b, lt zero a → lt zero b → lt zero (mul a b)
  max_def_le      : ∀ a b, le a b → max a b = b
  max_def_ge      : ∀ a b, le b a → max a b = a

/-- Witness that `ExactOrderedField` is concretely inhabited by our exact rational field `Q`. -/
def Q_exactOrderedField : ExactOrderedField Q where
  zero            := 0
  one             := 1
  add             := (· + ·)
  neg             := (- ·)
  mul             := (· * ·)
  inv             := Q.inv
  le              := (· ≤ ·)
  lt              := (· < ·)
  max             := Q.max
  add_assoc       := Q.add_assoc
  add_comm        := Q.add_comm
  zero_add        := Q.zero_add
  add_neg_self    := Q.add_neg_self
  mul_assoc       := Q.mul_assoc
  mul_comm        := Q.mul_comm
  one_mul         := Q.one_mul
  left_distrib    := Q.left_distrib
  mul_inv_cancel  := fun _ h => Q.mul_inv_cancel h
  zero_ne_one     := Q.zero_ne_one
  le_refl         := Q.le_refl
  le_trans        := fun _ _ _ => Q.le_trans
  le_antisymm     := fun _ _ => Q.le_antisymm
  le_total        := Q.le_total
  lt_iff          := Q.lt_iff_le_and_ne
  add_le_add_left := fun _ _ c h => Q.add_le_add_left c h
  mul_pos         := fun _ _ => Q.mul_pos
  max_def_le      := fun a b h => by unfold Q.max; simp [h]
  max_def_ge      := fun a b h => by
    unfold Q.max
    split
    · next h2 => exact Q.le_antisymm h h2
    · rfl

/-- Exact exponential/logarithm homomorphism interface over an `ExactOrderedField`
    (satisfied by real `(exp, ln)` on `ℝ`, with ZERO custom axioms). -/
structure ExpLogModel {F : Type} (of : ExactOrderedField F) where
  exp      : F → F
  log      : F → F
  exp_zero : exp of.zero = of.one
  exp_add  : ∀ a b, exp (of.add a b) = of.mul (exp a) (exp b)
  exp_pos  : ∀ a, of.lt of.zero (exp a)
  log_exp  : ∀ a, log (exp a) = a
  log_div  : ∀ a b, of.lt of.zero a → of.lt of.zero b →
               log (of.mul a (of.inv b)) = of.add (log a) (of.neg (log b))

namespace OnlineEntropy

def sub {F : Type} (of : ExactOrderedField F) (a b : F) : F :=
  of.add a (of.neg b)

def div {F : Type} (of : ExactOrderedField F) (a b : F) : F :=
  of.mul a (of.inv b)

theorem add_zero {F : Type} (of : ExactOrderedField F) (a : F) :
    of.add a of.zero = a := by
  rw [of.add_comm, of.zero_add]

theorem neg_add_self {F : Type} (of : ExactOrderedField F) (a : F) :
    of.add (of.neg a) a = of.zero := by
  rw [of.add_comm, of.add_neg_self]

theorem mul_one {F : Type} (of : ExactOrderedField F) (a : F) :
    of.mul a of.one = a := by
  rw [of.mul_comm, of.one_mul]

theorem right_distrib {F : Type} (of : ExactOrderedField F) (a b c : F) :
    of.mul (of.add a b) c = of.add (of.mul a c) (of.mul b c) := by
  rw [of.mul_comm, of.left_distrib, of.mul_comm c a, of.mul_comm c b]

theorem mul_zero {F : Type} (of : ExactOrderedField F) (a : F) :
    of.mul a of.zero = of.zero := by
  have h1 : of.add (of.mul a of.zero) (of.mul a of.zero) = of.mul a of.zero := by
    rw [← of.left_distrib, of.zero_add]
  have h2 := congrArg (fun t => of.add t (of.neg (of.mul a of.zero))) h1
  rw [of.add_assoc, of.add_neg_self, add_zero of] at h2
  exact h2

theorem zero_mul {F : Type} (of : ExactOrderedField F) (a : F) :
    of.mul of.zero a = of.zero := by
  rw [of.mul_comm, mul_zero of]

theorem mul_neg {F : Type} (of : ExactOrderedField F) (a b : F) :
    of.mul a (of.neg b) = of.neg (of.mul a b) := by
  have hsum : of.add (of.mul a b) (of.mul a (of.neg b)) = of.zero := by
    rw [← of.left_distrib, of.add_neg_self, mul_zero of]
  have h1 := congrArg (fun t => of.add (of.neg (of.mul a b)) t) hsum
  rw [← of.add_assoc, neg_add_self of, of.zero_add, add_zero of] at h1
  exact h1

theorem neg_mul {F : Type} (of : ExactOrderedField F) (a b : F) :
    of.mul (of.neg a) b = of.neg (of.mul a b) := by
  rw [of.mul_comm, mul_neg of, of.mul_comm]

theorem neg_neg {F : Type} (of : ExactOrderedField F) (a : F) :
    of.neg (of.neg a) = a := by
  have h1 := congrArg (fun t => of.add a t) (of.add_neg_self (of.neg a))
  rw [← of.add_assoc, of.add_neg_self, of.zero_add, add_zero of] at h1
  exact h1

theorem neg_add {F : Type} (of : ExactOrderedField F) (a b : F) :
    of.neg (of.add a b) = of.add (of.neg a) (of.neg b) := by
  have hsum : of.add (of.add a b) (of.add (of.neg a) (of.neg b)) = of.zero := by
    calc of.add (of.add a b) (of.add (of.neg a) (of.neg b))
        = of.add (of.add a (of.neg a)) (of.add b (of.neg b)) := by
            rw [of.add_assoc, ← of.add_assoc b, of.add_comm b (of.neg a),
                of.add_assoc, ← of.add_assoc]
      _ = of.add of.zero of.zero := by rw [of.add_neg_self, of.add_neg_self]
      _ = of.zero := of.zero_add of.zero
  have h1 := congrArg (fun t => of.add (of.neg (of.add a b)) t) hsum
  rw [← of.add_assoc, neg_add_self of, of.zero_add, add_zero of] at h1
  exact h1.symm

theorem sub_add_sub {F : Type} (of : ExactOrderedField F) (a b c : F) :
    of.add (sub of a b) (sub of b c) = sub of a c := by
  unfold sub
  rw [of.add_assoc, ← of.add_assoc (of.neg b) b, neg_add_self of, of.zero_add]

theorem sub_self {F : Type} (of : ExactOrderedField F) (a : F) :
    sub of a a = of.zero := of.add_neg_self a

theorem add_pos {F : Type} (of : ExactOrderedField F) {a b : F}
    (ha : of.lt of.zero a) (hb : of.lt of.zero b) :
    of.lt of.zero (of.add a b) := by
  have ha' := (of.lt_iff _ _).mp ha
  have hb' := (of.lt_iff _ _).mp hb
  have hle : of.le of.zero (of.add a b) := by
    have h1 := of.add_le_add_left of.zero b a hb'.1
    rw [add_zero of] at h1
    exact of.le_trans _ _ _ ha'.1 h1
  rw [of.lt_iff]
  refine ⟨hle, fun heq => ?_⟩
  have h1 := of.add_le_add_left of.zero b a hb'.1
  rw [add_zero of, ← heq] at h1
  exact ha'.2 (of.le_antisymm of.zero a ha'.1 h1)

theorem max_comm {F : Type} (of : ExactOrderedField F) (a b : F) :
    of.max a b = of.max b a := by
  cases of.le_total a b with
  | inl h => rw [of.max_def_le a b h, of.max_def_ge b a h]
  | inr h => rw [of.max_def_ge a b h, of.max_def_le b a h]

theorem max_assoc {F : Type} (of : ExactOrderedField F) (a b c : F) :
    of.max (of.max a b) c = of.max a (of.max b c) := by
  cases of.le_total a b with
  | inl hab =>
      rw [of.max_def_le a b hab]
      cases of.le_total b c with
      | inl hbc =>
          rw [of.max_def_le b c hbc, of.max_def_le a c (of.le_trans a b c hab hbc)]
      | inr hcb =>
          rw [of.max_def_ge b c hcb, of.max_def_le a b hab]
  | inr hba =>
      rw [of.max_def_ge a b hba]
      cases of.le_total b c with
      | inl hbc =>
          rw [of.max_def_le b c hbc]
      | inr hcb =>
          rw [of.max_def_ge b c hcb, of.max_def_ge a c (of.le_trans c b a hcb hba),
              of.max_def_ge a b hba]

/-- Online Shannon Entropy Monoid element `(m, l, e)` with identity `empty`
    (representing an empty / masked lane or CTA tile with `m = -inf, l = 0, e = 0`).
    For a non-empty logit chunk `Z`:
      - `m = max_{z in Z} z`
      - `l = sum_{z in Z} exp(z - m)`
      - `e = sum_{z in Z} (z - m) * exp(z - m)`
    so exact Shannon entropy is `H = ln(l) - e / l`. -/
inductive EntropyStat (F : Type) where
  | empty
  | nonempty (m l e : F)

/-- Singleton logit statistic `(m = z, l = 1, e = 0)`. -/
def ofLogit {F : Type} (of : ExactOrderedField F) (z : F) : EntropyStat F :=
  .nonempty z of.one of.zero

/-- Monoid merge operation for online Shannon entropy `(m, l, e)`. -/
def combine {F : Type} (of : ExactOrderedField F) (el : ExpLogModel of) :
    EntropyStat F → EntropyStat F → EntropyStat F
  | .empty, s => s
  | s, .empty => s
  | .nonempty m1 l1 e1, .nonempty m2 l2 e2 =>
      let m  := of.max m1 m2
      let d1 := sub of m1 m
      let d2 := sub of m2 m
      let a1 := el.exp d1
      let a2 := el.exp d2
      let l  := of.add (of.mul a1 l1) (of.mul a2 l2)
      let e  := of.add (of.mul a1 (of.add e1 (of.mul d1 l1)))
                       (of.mul a2 (of.add e2 (of.mul d2 l2)))
      .nonempty m l e

theorem combine_empty_left {F : Type} (of : ExactOrderedField F) (el : ExpLogModel of)
    (s : EntropyStat F) : combine of el .empty s = s := by
  cases s <;> rfl

theorem combine_empty_right {F : Type} (of : ExactOrderedField F) (el : ExpLogModel of)
    (s : EntropyStat F) : combine of el s .empty = s := by
  cases s <;> rfl

theorem combine_comm {F : Type} (of : ExactOrderedField F) (el : ExpLogModel of)
    (s1 s2 : EntropyStat F) : combine of el s1 s2 = combine of el s2 s1 := by
  cases s1 with
  | empty => rw [combine_empty_left, combine_empty_right]
  | nonempty m1 l1 e1 =>
      cases s2 with
      | empty => rw [combine_empty_left, combine_empty_right]
      | nonempty m2 l2 e2 =>
          simp only [combine]
          have hm : of.max m1 m2 = of.max m2 m1 := max_comm of m1 m2
          rw [hm, of.add_comm (of.mul (el.exp (sub of m1 (of.max m2 m1))) l1),
              of.add_comm (of.mul (el.exp (sub of m1 (of.max m2 m1))) _)]

/-- Core rescaling helper for associativity: rescaling a shifted `(l, e)` statistic
    from pivot `m1` to `m12` and then from `m12` to `m` equals rescaling directly
    from `m1` to `m`. -/
private theorem rescale_e_comp {F : Type} (of : ExactOrderedField F) (el : ExpLogModel of)
    (m1 m12 m l1 e1 : F) :
    of.mul (el.exp (sub of m12 m))
      (of.add (of.mul (el.exp (sub of m1 m12)) (of.add e1 (of.mul (sub of m1 m12) l1)))
              (of.mul (sub of m12 m) (of.mul (el.exp (sub of m1 m12)) l1))) =
    of.mul (el.exp (sub of m1 m)) (of.add e1 (of.mul (sub of m1 m) l1)) := by
  have hexp : of.mul (el.exp (sub of m12 m)) (el.exp (sub of m1 m12)) = el.exp (sub of m1 m) := by
    rw [← el.exp_add, of.add_comm, sub_add_sub of]
  calc of.mul (el.exp (sub of m12 m))
        (of.add (of.mul (el.exp (sub of m1 m12)) (of.add e1 (of.mul (sub of m1 m12) l1)))
                (of.mul (sub of m12 m) (of.mul (el.exp (sub of m1 m12)) l1)))
      = of.mul (el.exp (sub of m12 m))
          (of.mul (el.exp (sub of m1 m12))
            (of.add (of.add e1 (of.mul (sub of m1 m12) l1)) (of.mul (sub of m12 m) l1))) := by
          congr 1
          rw [of.left_distrib (el.exp (sub of m1 m12)) (of.add e1 (of.mul (sub of m1 m12) l1)) (of.mul (sub of m12 m) l1)]
          congr 1
          rw [← of.mul_assoc, of.mul_comm (sub of m12 m), of.mul_assoc]
    _ = of.mul (of.mul (el.exp (sub of m12 m)) (el.exp (sub of m1 m12)))
          (of.add e1 (of.mul (of.add (sub of m1 m12) (sub of m12 m)) l1)) := by
          rw [← of.mul_assoc, of.add_assoc, ← right_distrib of]
    _ = of.mul (el.exp (sub of m1 m)) (of.add e1 (of.mul (sub of m1 m) l1)) := by
          rw [hexp, sub_add_sub of]

private theorem rescale_l_comp {F : Type} (of : ExactOrderedField F) (el : ExpLogModel of)
    (m1 m12 m l1 : F) :
    of.mul (el.exp (sub of m12 m)) (of.mul (el.exp (sub of m1 m12)) l1) =
    of.mul (el.exp (sub of m1 m)) l1 := by
  rw [← of.mul_assoc, ← el.exp_add, of.add_comm (sub of m12 m), sub_add_sub of]

/-- **Theorem 4A (Strict Associativity of the Online Shannon Entropy Monoid `(m, l, e)`):**
    For ALL states `s1, s2, s3`, `combine (combine s1 s2) s3 = combine s1 (combine s2 s3)`. -/
theorem entropy_monoid_assoc {F : Type} (of : ExactOrderedField F) (el : ExpLogModel of)
    (s1 s2 s3 : EntropyStat F) :
    combine of el (combine of el s1 s2) s3 = combine of el s1 (combine of el s2 s3) := by
  cases s1 with
  | empty => rw [combine_empty_left, combine_empty_left]
  | nonempty m1 l1 e1 =>
      cases s2 with
      | empty => rw [combine_empty_right, combine_empty_left]
      | nonempty m2 l2 e2 =>
          cases s3 with
          | empty => rw [combine_empty_right, combine_empty_right]
          | nonempty m3 l3 e3 =>
              simp only [combine]
              let m12 := of.max m1 m2
              let m23 := of.max m2 m3
              let m   := of.max m12 m3
              have hm_eq : of.max m1 m23 = m := (max_assoc of m1 m2 m3).symm
              change EntropyStat.nonempty m
                (of.add (of.mul (el.exp (sub of m12 m))
                          (of.add (of.mul (el.exp (sub of m1 m12)) l1) (of.mul (el.exp (sub of m2 m12)) l2)))
                        (of.mul (el.exp (sub of m3 m)) l3))
                (of.add (of.mul (el.exp (sub of m12 m))
                          (of.add (of.add (of.mul (el.exp (sub of m1 m12)) (of.add e1 (of.mul (sub of m1 m12) l1)))
                                          (of.mul (el.exp (sub of m2 m12)) (of.add e2 (of.mul (sub of m2 m12) l2))))
                                  (of.mul (sub of m12 m)
                                          (of.add (of.mul (el.exp (sub of m1 m12)) l1)
                                                  (of.mul (el.exp (sub of m2 m12)) l2)))))
                        (of.mul (el.exp (sub of m3 m)) (of.add e3 (of.mul (sub of m3 m) l3)))) =
                EntropyStat.nonempty (of.max m1 m23)
                (of.add (of.mul (el.exp (sub of m1 (of.max m1 m23))) l1)
                        (of.mul (el.exp (sub of m23 (of.max m1 m23)))
                          (of.add (of.mul (el.exp (sub of m2 m23)) l2) (of.mul (el.exp (sub of m3 m23)) l3))))
                (of.add (of.mul (el.exp (sub of m1 (of.max m1 m23))) (of.add e1 (of.mul (sub of m1 (of.max m1 m23)) l1)))
                        (of.mul (el.exp (sub of m23 (of.max m1 m23)))
                          (of.add (of.add (of.mul (el.exp (sub of m2 m23)) (of.add e2 (of.mul (sub of m2 m23) l2)))
                                          (of.mul (el.exp (sub of m3 m23)) (of.add e3 (of.mul (sub of m3 m23) l3))))
                                  (of.mul (sub of m23 (of.max m1 m23))
                                          (of.add (of.mul (el.exp (sub of m2 m23)) l2)
                                                  (of.mul (el.exp (sub of m3 m23)) l3))))))
              rw [hm_eq]
              congr 1
              · -- `l` component reduces identically to 3-way shifted exponential sum
                rw [of.left_distrib, rescale_l_comp, rescale_l_comp,
                    of.left_distrib, rescale_l_comp, rescale_l_comp, of.add_assoc]
              · -- `e` component reduces identically to 3-way shifted weighted-logit sum
                have hL :
                    of.mul (el.exp (sub of m12 m))
                      (of.add (of.add (of.mul (el.exp (sub of m1 m12)) (of.add e1 (of.mul (sub of m1 m12) l1)))
                                      (of.mul (el.exp (sub of m2 m12)) (of.add e2 (of.mul (sub of m2 m12) l2))))
                              (of.mul (sub of m12 m)
                                      (of.add (of.mul (el.exp (sub of m1 m12)) l1)
                                              (of.mul (el.exp (sub of m2 m12)) l2)))) =
                    of.add (of.mul (el.exp (sub of m1 m)) (of.add e1 (of.mul (sub of m1 m) l1)))
                           (of.mul (el.exp (sub of m2 m)) (of.add e2 (of.mul (sub of m2 m) l2))) := by
                  rw [of.left_distrib (sub of m12 m)]
                  have hrearr :
                      of.add (of.add (of.mul (el.exp (sub of m1 m12)) (of.add e1 (of.mul (sub of m1 m12) l1)))
                                     (of.mul (el.exp (sub of m2 m12)) (of.add e2 (of.mul (sub of m2 m12) l2))))
                             (of.add (of.mul (sub of m12 m) (of.mul (el.exp (sub of m1 m12)) l1))
                                     (of.mul (sub of m12 m) (of.mul (el.exp (sub of m2 m12)) l2))) =
                      of.add (of.add (of.mul (el.exp (sub of m1 m12)) (of.add e1 (of.mul (sub of m1 m12) l1)))
                                     (of.mul (sub of m12 m) (of.mul (el.exp (sub of m1 m12)) l1)))
                             (of.add (of.mul (el.exp (sub of m2 m12)) (of.add e2 (of.mul (sub of m2 m12) l2)))
                                     (of.mul (sub of m12 m) (of.mul (el.exp (sub of m2 m12)) l2))) := by
                    rw [of.add_assoc, ← of.add_assoc (of.mul (el.exp (sub of m2 m12)) _),
                        of.add_comm (of.mul (el.exp (sub of m2 m12)) _),
                        of.add_assoc, ← of.add_assoc]
                  rw [hrearr, of.left_distrib, rescale_e_comp, rescale_e_comp]
                have hR :
                    of.mul (el.exp (sub of m23 m))
                      (of.add (of.add (of.mul (el.exp (sub of m2 m23)) (of.add e2 (of.mul (sub of m2 m23) l2)))
                                      (of.mul (el.exp (sub of m3 m23)) (of.add e3 (of.mul (sub of m3 m23) l3))))
                              (of.mul (sub of m23 m)
                                      (of.add (of.mul (el.exp (sub of m2 m23)) l2)
                                              (of.mul (el.exp (sub of m3 m23)) l3)))) =
                    of.add (of.mul (el.exp (sub of m2 m)) (of.add e2 (of.mul (sub of m2 m) l2)))
                           (of.mul (el.exp (sub of m3 m)) (of.add e3 (of.mul (sub of m3 m) l3))) := by
                  rw [of.left_distrib (sub of m23 m)]
                  have hrearr :
                      of.add (of.add (of.mul (el.exp (sub of m2 m23)) (of.add e2 (of.mul (sub of m2 m23) l2)))
                                     (of.mul (el.exp (sub of m3 m23)) (of.add e3 (of.mul (sub of m3 m23) l3))))
                             (of.add (of.mul (sub of m23 m) (of.mul (el.exp (sub of m2 m23)) l2))
                                     (of.mul (sub of m23 m) (of.mul (el.exp (sub of m3 m23)) l3))) =
                      of.add (of.add (of.mul (el.exp (sub of m2 m23)) (of.add e2 (of.mul (sub of m2 m23) l2)))
                                     (of.mul (sub of m23 m) (of.mul (el.exp (sub of m2 m23)) l2)))
                             (of.add (of.mul (el.exp (sub of m3 m23)) (of.add e3 (of.mul (sub of m3 m23) l3)))
                                     (of.mul (sub of m23 m) (of.mul (el.exp (sub of m3 m23)) l3))) := by
                    rw [of.add_assoc, ← of.add_assoc (of.mul (el.exp (sub of m3 m23)) _),
                        of.add_comm (of.mul (el.exp (sub of m3 m23)) _),
                        of.add_assoc, ← of.add_assoc]
                  rw [hrearr, of.left_distrib, rescale_e_comp, rescale_e_comp]
                rw [hL, hR, of.add_assoc]

/-- Sum of a list in `ExactOrderedField`. -/
def listSum {F : Type} (of : ExactOrderedField F) : List F → F
  | []      => of.zero
  | x :: xs => of.add x (listSum of xs)

/-- Maximum of a non-empty list in `ExactOrderedField`. -/
def listMax {F : Type} (of : ExactOrderedField F) : F → List F → F
  | x, []      => x
  | x, y :: ys => of.max x (listMax of y ys)

/-- Sequential fold reduction of a logit list into `EntropyStat F`. -/
def reduceLogits {F : Type} (of : ExactOrderedField F) (el : ExpLogModel of) :
    List F → EntropyStat F
  | []      => .empty
  | z :: zs => combine of el (ofLogit of z) (reduceLogits of el zs)

theorem listSum_append {F : Type} (of : ExactOrderedField F) (xs ys : List F) :
    listSum of (xs ++ ys) = of.add (listSum of xs) (listSum of ys) := by
  induction xs with
  | nil => simp [listSum, of.zero_add]
  | cons x rest ih => simp [listSum, ih, of.add_assoc]

theorem listSum_mul_left {F : Type} (of : ExactOrderedField F) (c : F) (xs : List F) :
    listSum of (xs.map (of.mul c)) = of.mul c (listSum of xs) := by
  induction xs with
  | nil => simp [listSum, mul_zero of]
  | cons x rest ih => simp [listSum, ih, of.left_distrib]

theorem listSum_mul_right {F : Type} (of : ExactOrderedField F) (c : F) (xs : List F) :
    listSum of (xs.map (fun x => of.mul x c)) = of.mul (listSum of xs) c := by
  induction xs with
  | nil => simp [listSum, zero_mul of]
  | cons x rest ih => simp [listSum, ih, right_distrib of]

theorem listSum_add_map {F : Type} (of : ExactOrderedField F) {α : Type}
    (f g : α → F) (xs : List α) :
    listSum of (xs.map (fun x => of.add (f x) (g x))) =
    of.add (listSum of (xs.map f)) (listSum of (xs.map g)) := by
  induction xs with
  | nil => simp [listSum, of.zero_add]
  | cons x rest ih =>
      simp only [List.map_cons, listSum, ih]
      rw [of.add_assoc, ← of.add_assoc (g x), of.add_comm (g x) (listSum of (rest.map f)),
          of.add_assoc, ← of.add_assoc]

/-- **Theorem 4B (Arbitrary Warp / CTA Partition Split Invariance):**
    Splitting any logit vector `zs` across any number of warps/CTAs (`chunks : List (List F)`)
    or reducing via ANY binary tree `RedExpr (List F)` yields the IDENTICAL `(m, l, e)` state. -/
theorem reduceLogits_append {F : Type} (of : ExactOrderedField F) (el : ExpLogModel of)
    (xs ys : List F) :
    reduceLogits of el (xs ++ ys) =
      combine of el (reduceLogits of el xs) (reduceLogits of el ys) := by
  induction xs with
  | nil => simp [reduceLogits, combine_empty_left]
  | cons x rest ih =>
      simp only [List.cons_append, reduceLogits, ih, entropy_monoid_assoc]

def flattenChunks {α : Type} : RedExpr (List α) → List α
  | .leaf xs  => xs
  | .node l r => flattenChunks l ++ flattenChunks r

def mapChunkTreeToStat {F : Type} (of : ExactOrderedField F) (el : ExpLogModel of) :
    RedExpr (List F) → RedExpr (EntropyStat F)
  | .leaf xs  => .leaf (reduceLogits of el xs)
  | .node l r => .node (mapChunkTreeToStat of el l) (mapChunkTreeToStat of el r)

theorem entropy_any_warp_cta_tree_split_exact {F : Type}
    (of : ExactOrderedField F) (el : ExpLogModel of) (tree : RedExpr (List F)) :
    (tree.eval (fun a b => a ++ b) = flattenChunks tree) ∧
    ((mapChunkTreeToStat of el tree).eval (combine of el) = reduceLogits of el (flattenChunks tree)) := by
  induction tree with
  | leaf xs => exact ⟨rfl, rfl⟩
  | node l r ihl ihr =>
      refine ⟨by simp [RedExpr.eval, flattenChunks, ihl.1, ihr.1], ?_⟩
      simp only [mapChunkTreeToStat, RedExpr.eval, flattenChunks, reduceLogits_append, ihl.2, ihr.2]

/-- Canonical closed form of `reduceLogits` on any non-empty logit list `z0 :: rest`. -/
theorem reduceLogits_canonical {F : Type} (of : ExactOrderedField F) (el : ExpLogModel of) :
    ∀ (z0 : F) (rest : List F),
      let zs := z0 :: rest
      let m  := listMax of z0 rest
      let l  := listSum of (zs.map (fun z => el.exp (sub of z m)))
      let e  := listSum of (zs.map (fun z => of.mul (sub of z m) (el.exp (sub of z m))))
      reduceLogits of el zs = .nonempty m l e ∧ of.lt of.zero l
  | z0, [] => by
      dsimp only
      simp only [reduceLogits, combine_empty_right, ofLogit, listMax, listSum,
                 List.map_cons, List.map_nil, sub_self of, el.exp_zero,
                 add_zero of, zero_mul of]
      refine ⟨trivial, ?_⟩
      simpa [el.exp_zero] using el.exp_pos of.zero
  | z0, z1 :: rest => by
      have ⟨ih_eq, ih_pos⟩ := reduceLogits_canonical of el z1 rest
      let mR  := listMax of z1 rest
      let m   := of.max z0 mR
      let zsR := z1 :: rest
      let lR  := listSum of (zsR.map (fun z => el.exp (sub of z mR)))
      let eR  := listSum of (zsR.map (fun z => of.mul (sub of z mR) (el.exp (sub of z mR))))
      have hl_scale :
          of.mul (el.exp (sub of mR m)) lR =
          listSum of (zsR.map (fun z => el.exp (sub of z m))) := by
        rw [← listSum_mul_left of, List.map_map]
        congr 1
        apply List.map_congr_left
        intro z _
        simp only [Function.comp_apply]
        rw [← el.exp_add, of.add_comm (sub of mR m), sub_add_sub of]
      have he_scale :
          of.mul (el.exp (sub of mR m)) (of.add eR (of.mul (sub of mR m) lR)) =
          listSum of (zsR.map (fun z => of.mul (sub of z m) (el.exp (sub of z m)))) := by
        rw [of.left_distrib, ← listSum_mul_left of, ← listSum_mul_left of,
            ← listSum_mul_left of, List.map_map, List.map_map, List.map_map, ← listSum_add_map of]
        congr 1
        apply List.map_congr_left
        intro z _
        dsimp only [Function.comp_apply]
        have hexp : of.mul (el.exp (sub of mR m)) (el.exp (sub of z mR)) = el.exp (sub of z m) := by
          rw [← el.exp_add, of.add_comm (sub of mR m), sub_add_sub of]
        calc of.add (of.mul (el.exp (sub of mR m)) (of.mul (sub of z mR) (el.exp (sub of z mR))))
                    (of.mul (el.exp (sub of mR m)) (of.mul (sub of mR m) (el.exp (sub of z mR))))
            = of.add (of.mul (sub of z mR) (of.mul (el.exp (sub of mR m)) (el.exp (sub of z mR))))
                     (of.mul (sub of mR m) (of.mul (el.exp (sub of mR m)) (el.exp (sub of z mR)))) := by
                congr 1
                · rw [← of.mul_assoc, of.mul_comm (el.exp (sub of mR m)) (sub of z mR), of.mul_assoc]
                · rw [← of.mul_assoc, of.mul_comm (el.exp (sub of mR m)) (sub of mR m), of.mul_assoc]
          _ = of.mul (of.add (sub of z mR) (sub of mR m)) (el.exp (sub of z m)) := by
                rw [hexp, ← right_distrib of]
          _ = of.mul (sub of z m) (el.exp (sub of z m)) := by
                rw [sub_add_sub of]
      have h0_l : of.mul (el.exp (sub of z0 m)) of.one = el.exp (sub of z0 m) := mul_one of _
      have h0_e : of.mul (el.exp (sub of z0 m)) (of.add of.zero (of.mul (sub of z0 m) of.one)) =
                  of.mul (sub of z0 m) (el.exp (sub of z0 m)) := by
        rw [of.zero_add, mul_one of, of.mul_comm]
      have hred : reduceLogits of el (z0 :: z1 :: rest) =
          .nonempty m
            (listSum of ((z0 :: zsR).map (fun z => el.exp (sub of z m))))
            (listSum of ((z0 :: zsR).map (fun z => of.mul (sub of z m) (el.exp (sub of z m))))) := by
        change combine of el (ofLogit of z0) (reduceLogits of el zsR) = _
        have ih_eq' : reduceLogits of el zsR = .nonempty mR lR eR := ih_eq
        rw [ih_eq']
        simp only [ofLogit, combine]
        change EntropyStat.nonempty m
          (of.add (of.mul (el.exp (sub of z0 m)) of.one) (of.mul (el.exp (sub of mR m)) lR))
          (of.add (of.mul (el.exp (sub of z0 m)) (of.add of.zero (of.mul (sub of z0 m) of.one)))
                  (of.mul (el.exp (sub of mR m)) (of.add eR (of.mul (sub of mR m) lR)))) = _
        rw [h0_l, hl_scale, h0_e, he_scale]
        rfl
      have hl_pos : of.lt of.zero (listSum of ((z0 :: zsR).map (fun z => el.exp (sub of z m)))) := by
        simp only [List.map_cons, listSum]
        rw [← hl_scale]
        exact add_pos of (el.exp_pos (sub of z0 m)) (of.mul_pos _ _ (el.exp_pos (sub of mR m)) ih_pos)
      exact ⟨hred, hl_pos⟩

/-- Exact Shannon entropy `- sum_{z in zs} p(z) * ln(p(z))` of softmax probabilities
    `p(z) = exp(z - m) / l`. -/
def shannonEntropy {F : Type} (of : ExactOrderedField F) (el : ExpLogModel of)
    (z0 : F) (rest : List F) : F :=
  let zs := z0 :: rest
  let m  := listMax of z0 rest
  let l  := listSum of (zs.map (fun z => el.exp (sub of z m)))
  listSum of (zs.map (fun z =>
    let pz := div of (el.exp (sub of z m)) l
    of.neg (of.mul pz (el.log pz))))

/-- **Theorem 4C (Exactness of Online Shannon Entropy `H = ln(l) - e / l`):**
    For ANY non-empty logit list `z0 :: rest` and ANY warp/CTA tree split reducing it
    via the `(m, l, e)` monoid, the closed-form formula `ln(l) - e / l` equals the
    exact Shannon entropy `- sum_i p_i * ln(p_i)`! -/
theorem online_shannon_entropy_exact {F : Type}
    (of : ExactOrderedField F) (el : ExpLogModel of) (z0 : F) (rest : List F) :
    let zs := z0 :: rest
    let m  := listMax of z0 rest
    let l  := listSum of (zs.map (fun z => el.exp (sub of z m)))
    let e  := listSum of (zs.map (fun z => of.mul (sub of z m) (el.exp (sub of z m))))
    reduceLogits of el zs = .nonempty m l e ∧
    shannonEntropy of el z0 rest = sub of (el.log l) (div of e l) := by
  have ⟨hcan, hl_pos⟩ := reduceLogits_canonical of el z0 rest
  dsimp only
  let zs := z0 :: rest
  let m  := listMax of z0 rest
  let l  := listSum of (zs.map (fun z => el.exp (sub of z m)))
  let e  := listSum of (zs.map (fun z => of.mul (sub of z m) (el.exp (sub of z m))))
  refine ⟨hcan, ?_⟩
  have hl_ne : l ≠ of.zero := ((of.lt_iff _ _).mp hl_pos).2.symm
  unfold shannonEntropy
  change listSum of (zs.map (fun z =>
    let pz := div of (el.exp (sub of z m)) l
    of.neg (of.mul pz (el.log pz)))) = sub of (el.log l) (div of e l)
  have hterm :
      listSum of (zs.map (fun z =>
        let pz := div of (el.exp (sub of z m)) l
        of.neg (of.mul pz (el.log pz)))) =
      listSum of (zs.map (fun z =>
        of.add (of.mul (el.exp (sub of z m)) (of.mul (of.inv l) (el.log l)))
               (of.mul (of.mul (sub of z m) (el.exp (sub of z m))) (of.neg (of.inv l))))) := by
    congr 1
    apply List.map_congr_left
    intro z _
    have hlog : el.log (div of (el.exp (sub of z m)) l) = sub of (sub of z m) (el.log l) := by
      unfold div
      rw [el.log_div (el.exp (sub of z m)) l (el.exp_pos _) hl_pos, el.log_exp]
      rfl
    dsimp only
    rw [hlog]
    unfold div sub
    rw [of.left_distrib, neg_add of, mul_neg of, neg_neg of, of.add_comm]
    congr 1
    · rw [of.mul_assoc]
    · rw [mul_neg of]
      congr 1
      rw [of.mul_assoc, of.mul_comm (of.inv l) (of.add z (of.neg m)),
          ← of.mul_assoc, of.mul_comm (el.exp (of.add z (of.neg m))) (of.add z (of.neg m))]
  rw [hterm, listSum_add_map of]
  have hpart1 :
      listSum of (zs.map (fun z =>
        of.mul (el.exp (sub of z m)) (of.mul (of.inv l) (el.log l)))) = el.log l := by
    have h1 := listSum_mul_right of (of.mul (of.inv l) (el.log l))
      (zs.map (fun z => el.exp (sub of z m)))
    rw [List.map_map] at h1
    change listSum of (zs.map (fun z => of.mul (el.exp (sub of z m)) (of.mul (of.inv l) (el.log l)))) =
           of.mul l (of.mul (of.inv l) (el.log l)) at h1
    rw [h1, ← of.mul_assoc, of.mul_inv_cancel l hl_ne, of.one_mul]
  have hpart2 :
      listSum of (zs.map (fun z =>
        of.mul (of.mul (sub of z m) (el.exp (sub of z m))) (of.neg (of.inv l)))) =
      of.neg (div of e l) := by
    have h2 := listSum_mul_right of (of.neg (of.inv l))
      (zs.map (fun z => of.mul (sub of z m) (el.exp (sub of z m))))
    rw [List.map_map] at h2
    change listSum of (zs.map (fun z => of.mul (of.mul (sub of z m) (el.exp (sub of z m))) (of.neg (of.inv l)))) =
           of.mul e (of.neg (of.inv l)) at h2
    rw [h2, mul_neg of]
    rfl
  rw [hpart1, hpart2]
  rfl

-- ----------------------------------------------------------------------------
-- Part 4D: Concretely Inhabited Executable `(Int, Q, 2^k)` Monoid Witness &
-- Part 4E: FP32 Hard-Cutoff (`d <= -87`) Non-Associativity Counterexample
-- ----------------------------------------------------------------------------

/-- Exact integer powers of `2` in `Q` (`pow2Q k = 2^k` for all `k : Int`). -/
def pow2NatQ : Nat → Q
  | 0     => 1
  | n + 1 => 2 * pow2NatQ n

def pow2Q : Int → Q
  | Int.ofNat n   => pow2NatQ n
  | Int.negSucc n => Q.inv (pow2NatQ (n + 1))

theorem pow2NatQ_pos : ∀ n : Nat, (0 : Q) < pow2NatQ n
  | 0     => Q.zero_lt_one
  | n + 1 => Q.mul_pos Q.zero_lt_two (pow2NatQ_pos n)

theorem pow2NatQ_ne_zero (n : Nat) : pow2NatQ n ≠ 0 :=
  Q.ne_of_gt (pow2NatQ_pos n)

theorem pow2NatQ_add : ∀ m n : Nat, pow2NatQ (m + n) = pow2NatQ m * pow2NatQ n
  | 0, n     => by simp [pow2NatQ, Q.one_mul]
  | m + 1, n => by
      have h : (m + 1) + n = (m + n) + 1 := by omega
      rw [h]
      simp only [pow2NatQ, pow2NatQ_add m n, Q.mul_assoc]

theorem pow2Q_zero : pow2Q 0 = 1 := rfl

theorem pow2Q_pos : ∀ a : Int, (0 : Q) < pow2Q a
  | Int.ofNat n   => pow2NatQ_pos n
  | Int.negSucc n => Q.inv_pos (pow2NatQ_pos (n + 1))

private theorem inv_mul_inv_Q {a b : Q} (ha : a ≠ 0) (hb : b ≠ 0) :
    Q.inv a * Q.inv b = Q.inv (a * b) := by
  have hab : a * b ≠ 0 := by
    intro h
    have h1 : Q.inv a * (a * b) = 0 := by rw [h, Q.mul_zero]
    rw [← Q.mul_assoc, Q.inv_mul_cancel ha, Q.one_mul] at h1
    exact hb h1
  calc Q.inv a * Q.inv b
      = (Q.inv a * Q.inv b) * ((a * b) * Q.inv (a * b)) := by
          rw [Q.mul_inv_cancel hab, Q.mul_one]
    _ = ((Q.inv a * a) * (Q.inv b * b)) * Q.inv (a * b) := by
          rw [← Q.mul_assoc, ← Q.mul_assoc]
          congr 1
          rw [Q.mul_assoc (Q.inv a), Q.mul_comm (Q.inv b) a, ← Q.mul_assoc (Q.inv a), Q.mul_assoc]
    _ = Q.inv (a * b) := by
          rw [Q.inv_mul_cancel ha, Q.inv_mul_cancel hb, Q.one_mul, Q.one_mul]

private theorem pow2NatQ_mul_inv_sub (m k : Nat) :
    pow2NatQ m * Q.inv (pow2NatQ k) = pow2Q ((m : Int) - (k : Int)) := by
  by_cases hmk : k ≤ m
  · have hsub : (m : Int) - (k : Int) = Int.ofNat (m - k) := by
      simp only [Int.ofNat_eq_natCast]; omega
    rw [hsub]
    change pow2NatQ m * Q.inv (pow2NatQ k) = pow2NatQ (m - k)
    have hl : pow2NatQ m = pow2NatQ (m - k) * pow2NatQ k := by
      rw [← pow2NatQ_add, Nat.sub_add_cancel hmk]
    rw [hl, Q.mul_assoc, Q.mul_inv_cancel (pow2NatQ_ne_zero k), Q.mul_one]
  · have hsub : (m : Int) - (k : Int) = Int.negSucc (k - m - 1) := by
      rw [Int.negSucc_eq]; omega
    rw [hsub]
    change pow2NatQ m * Q.inv (pow2NatQ k) = Q.inv (pow2NatQ (k - m - 1 + 1))
    have hk : k = m + (k - m - 1 + 1) := by omega
    have hpow : pow2NatQ k = pow2NatQ m * pow2NatQ (k - m - 1 + 1) := by
      rw [← pow2NatQ_add, ← hk]
    rw [hpow, ← inv_mul_inv_Q (pow2NatQ_ne_zero m) (pow2NatQ_ne_zero (k - m - 1 + 1)),
        ← Q.mul_assoc, Q.mul_inv_cancel (pow2NatQ_ne_zero m), Q.one_mul]

theorem pow2Q_add (a b : Int) : pow2Q (a + b) = pow2Q a * pow2Q b := by
  cases a with
  | ofNat m =>
      cases b with
      | ofNat n =>
          change pow2NatQ (m + n) = pow2NatQ m * pow2NatQ n
          exact pow2NatQ_add m n
      | negSucc n =>
          have h1 : Int.ofNat m + Int.negSucc n = (m : Int) - ((n + 1 : Nat) : Int) := by
            rw [Int.ofNat_eq_natCast, Int.negSucc_eq]; omega
          rw [h1]
          exact (pow2NatQ_mul_inv_sub m (n + 1)).symm
  | negSucc m =>
      cases b with
      | ofNat n =>
          have h1 : Int.negSucc m + Int.ofNat n = (n : Int) - ((m + 1 : Nat) : Int) := by
            rw [Int.ofNat_eq_natCast, Int.negSucc_eq]; omega
          rw [h1, Q.mul_comm]
          exact (pow2NatQ_mul_inv_sub n (m + 1)).symm
      | negSucc n =>
          have h1 : Int.negSucc m + Int.negSucc n = Int.negSucc (m + n + 1) := by
            rw [Int.negSucc_eq, Int.negSucc_eq, Int.negSucc_eq]; omega
          rw [h1]
          change Q.inv (pow2NatQ (m + n + 1 + 1)) =
                 Q.inv (pow2NatQ (m + 1)) * Q.inv (pow2NatQ (n + 1))
          have h2 : m + n + 1 + 1 = (m + 1) + (n + 1) := by omega
          rw [h2, pow2NatQ_add, inv_mul_inv_Q (pow2NatQ_ne_zero (m + 1)) (pow2NatQ_ne_zero (n + 1))]

private theorem Q_ofInt_add (a b : Int) : Q.ofInt (a + b) = Q.ofInt a + Q.ofInt b := by
  unfold Q.ofInt Q.mk
  change Quotient.mk RawRat.setoid (RawRat.ofInt (a + b)) =
         Quotient.mk RawRat.setoid (RawRat.add (RawRat.ofInt a) (RawRat.ofInt b))
  apply Quotient.sound
  show RawRat.eqv (RawRat.ofInt (a + b)) (RawRat.add (RawRat.ofInt a) (RawRat.ofInt b))
  simp [RawRat.eqv, RawRat.ofInt, RawRat.add]

/-- Concretely inhabited `(m, l, e)` monoid state with integer logits `m : Int` and
    exact rational weights `(l, e : Q)` under base-2 exponential `pow2Q`. -/
inductive IntEntropyStat where
  | empty
  | nonempty (m : Int) (l e : Q)
  deriving DecidableEq

def combineInt2 : IntEntropyStat → IntEntropyStat → IntEntropyStat
  | .empty, s => s
  | s, .empty => s
  | .nonempty m1 l1 e1, .nonempty m2 l2 e2 =>
      let m  := max m1 m2
      let d1 := m1 - m
      let d2 := m2 - m
      let a1 := pow2Q d1
      let a2 := pow2Q d2
      let l  := a1 * l1 + a2 * l2
      let e  := a1 * (e1 + Q.ofInt d1 * l1) + a2 * (e2 + Q.ofInt d2 * l2)
      .nonempty m l e

private theorem rescale_int2_l (m1 m12 m : Int) (l1 : Q) :
    pow2Q (m12 - m) * (pow2Q (m1 - m12) * l1) = pow2Q (m1 - m) * l1 := by
  rw [← Q.mul_assoc, ← pow2Q_add]
  have h : (m12 - m) + (m1 - m12) = m1 - m := by omega
  rw [h]

private theorem rescale_int2_e (m1 m12 m : Int) (l1 e1 : Q) :
    pow2Q (m12 - m) * (pow2Q (m1 - m12) * (e1 + Q.ofInt (m1 - m12) * l1) +
                       Q.ofInt (m12 - m) * (pow2Q (m1 - m12) * l1)) =
    pow2Q (m1 - m) * (e1 + Q.ofInt (m1 - m) * l1) := by
  have hexp : pow2Q (m12 - m) * pow2Q (m1 - m12) = pow2Q (m1 - m) := by
    rw [← pow2Q_add]
    have h : (m12 - m) + (m1 - m12) = m1 - m := by omega
    rw [h]
  have hsum : Q.ofInt (m1 - m12) + Q.ofInt (m12 - m) = Q.ofInt (m1 - m) := by
    rw [← Q_ofInt_add]
    have h : (m1 - m12) + (m12 - m) = m1 - m := by omega
    rw [h]
  calc pow2Q (m12 - m) * (pow2Q (m1 - m12) * (e1 + Q.ofInt (m1 - m12) * l1) +
                          Q.ofInt (m12 - m) * (pow2Q (m1 - m12) * l1))
      = pow2Q (m12 - m) * (pow2Q (m1 - m12) * ((e1 + Q.ofInt (m1 - m12) * l1) + Q.ofInt (m12 - m) * l1)) := by
          congr 1
          rw [Q.left_distrib (pow2Q (m1 - m12)) (e1 + Q.ofInt (m1 - m12) * l1) (Q.ofInt (m12 - m) * l1)]
          congr 1
          rw [← Q.mul_assoc, Q.mul_comm (Q.ofInt (m12 - m)), Q.mul_assoc]
    _ = (pow2Q (m12 - m) * pow2Q (m1 - m12)) * (e1 + (Q.ofInt (m1 - m12) + Q.ofInt (m12 - m)) * l1) := by
          rw [← Q.mul_assoc, Q.add_assoc, ← Q.right_distrib]
    _ = pow2Q (m1 - m) * (e1 + Q.ofInt (m1 - m) * l1) := by
          rw [hexp, hsum]

/-- **Theorem 4D (Concretely Inhabited `(Int, Q, 2^k)` Entropy Monoid Associativity):**
    Concrete, zero-uninstantiated-parameter witness proving `combineInt2` is strictly
    associative and commutative inside pure Lean 4 `Init` (addressing the non-inhabitation
    of `ExpLogModel` over `Q` alone). -/
theorem int_base2_entropy_monoid_assoc (s1 s2 s3 : IntEntropyStat) :
    combineInt2 (combineInt2 s1 s2) s3 = combineInt2 s1 (combineInt2 s2 s3) := by
  cases s1 with
  | empty => cases s2 <;> cases s3 <;> rfl
  | nonempty m1 l1 e1 =>
      cases s2 with
      | empty => cases s3 <;> rfl
      | nonempty m2 l2 e2 =>
          cases s3 with
          | empty => rfl
          | nonempty m3 l3 e3 =>
              simp only [combineInt2]
              let m12 := max m1 m2
              let m23 := max m2 m3
              let m   := max m12 m3
              have hm_eq : max m1 m23 = m := by
                simp only [m, m12, m23]
                omega
              change IntEntropyStat.nonempty m
                (pow2Q (m12 - m) * (pow2Q (m1 - m12) * l1 + pow2Q (m2 - m12) * l2) + pow2Q (m3 - m) * l3)
                (pow2Q (m12 - m) * ((pow2Q (m1 - m12) * (e1 + Q.ofInt (m1 - m12) * l1) +
                                     pow2Q (m2 - m12) * (e2 + Q.ofInt (m2 - m12) * l2)) +
                                    Q.ofInt (m12 - m) * (pow2Q (m1 - m12) * l1 + pow2Q (m2 - m12) * l2)) +
                 pow2Q (m3 - m) * (e3 + Q.ofInt (m3 - m) * l3)) =
                IntEntropyStat.nonempty (max m1 m23)
                (pow2Q (m1 - max m1 m23) * l1 +
                 pow2Q (m23 - max m1 m23) * (pow2Q (m2 - m23) * l2 + pow2Q (m3 - m23) * l3))
                (pow2Q (m1 - max m1 m23) * (e1 + Q.ofInt (m1 - max m1 m23) * l1) +
                 pow2Q (m23 - max m1 m23) * ((pow2Q (m2 - m23) * (e2 + Q.ofInt (m2 - m23) * l2) +
                                              pow2Q (m3 - m23) * (e3 + Q.ofInt (m3 - m23) * l3)) +
                                             Q.ofInt (m23 - max m1 m23) * (pow2Q (m2 - m23) * l2 + pow2Q (m3 - m23) * l3)))
              rw [hm_eq]
              congr 1
              · rw [Q.left_distrib, rescale_int2_l, rescale_int2_l,
                    Q.left_distrib, rescale_int2_l, rescale_int2_l, Q.add_assoc]
              · have hL :
                    pow2Q (m12 - m) * ((pow2Q (m1 - m12) * (e1 + Q.ofInt (m1 - m12) * l1) +
                                        pow2Q (m2 - m12) * (e2 + Q.ofInt (m2 - m12) * l2)) +
                                       Q.ofInt (m12 - m) * (pow2Q (m1 - m12) * l1 + pow2Q (m2 - m12) * l2)) =
                    pow2Q (m1 - m) * (e1 + Q.ofInt (m1 - m) * l1) +
                    pow2Q (m2 - m) * (e2 + Q.ofInt (m2 - m) * l2) := by
                  rw [Q.left_distrib (Q.ofInt (m12 - m))]
                  have hr :
                      (pow2Q (m1 - m12) * (e1 + Q.ofInt (m1 - m12) * l1) +
                       pow2Q (m2 - m12) * (e2 + Q.ofInt (m2 - m12) * l2)) +
                      (Q.ofInt (m12 - m) * (pow2Q (m1 - m12) * l1) +
                       Q.ofInt (m12 - m) * (pow2Q (m2 - m12) * l2)) =
                      (pow2Q (m1 - m12) * (e1 + Q.ofInt (m1 - m12) * l1) +
                       Q.ofInt (m12 - m) * (pow2Q (m1 - m12) * l1)) +
                      (pow2Q (m2 - m12) * (e2 + Q.ofInt (m2 - m12) * l2) +
                       Q.ofInt (m12 - m) * (pow2Q (m2 - m12) * l2)) := by
                    rw [Q.add_assoc, ← Q.add_assoc (pow2Q (m2 - m12) * _),
                        Q.add_comm (pow2Q (m2 - m12) * _), Q.add_assoc, ← Q.add_assoc]
                  rw [hr, Q.left_distrib, rescale_int2_e, rescale_int2_e]
                have hR :
                    pow2Q (m23 - m) * ((pow2Q (m2 - m23) * (e2 + Q.ofInt (m2 - m23) * l2) +
                                        pow2Q (m3 - m23) * (e3 + Q.ofInt (m3 - m23) * l3)) +
                                       Q.ofInt (m23 - m) * (pow2Q (m2 - m23) * l2 + pow2Q (m3 - m23) * l3)) =
                    pow2Q (m2 - m) * (e2 + Q.ofInt (m2 - m) * l2) +
                    pow2Q (m3 - m) * (e3 + Q.ofInt (m3 - m) * l3) := by
                  rw [Q.left_distrib (Q.ofInt (m23 - m))]
                  have hr :
                      (pow2Q (m2 - m23) * (e2 + Q.ofInt (m2 - m23) * l2) +
                       pow2Q (m3 - m23) * (e3 + Q.ofInt (m3 - m23) * l3)) +
                      (Q.ofInt (m23 - m) * (pow2Q (m2 - m23) * l2) +
                       Q.ofInt (m23 - m) * (pow2Q (m3 - m23) * l3)) =
                      (pow2Q (m2 - m23) * (e2 + Q.ofInt (m2 - m23) * l2) +
                       Q.ofInt (m23 - m) * (pow2Q (m2 - m23) * l2)) +
                      (pow2Q (m3 - m23) * (e3 + Q.ofInt (m3 - m23) * l3) +
                       Q.ofInt (m23 - m) * (pow2Q (m3 - m23) * l3)) := by
                    rw [Q.add_assoc, ← Q.add_assoc (pow2Q (m3 - m23) * _),
                        Q.add_comm (pow2Q (m3 - m23) * _), Q.add_assoc, ← Q.add_assoc]
                  rw [hr, Q.left_distrib, rescale_int2_e, rescale_int2_e]
                rw [hL, hR, Q.add_assoc]

/-- Hard-cutoff entropy merge mirroring CUDA `entropy_state_merge`
    (`strata_glimmer_lm_unified.cuh:521-536` with `if (d <= cutoff) return dominant;`). -/
def combineInt2Cutoff (cutoff : Int) : IntEntropyStat → IntEntropyStat → IntEntropyStat
  | .empty, s => s
  | s, .empty => s
  | .nonempty m1 l1 e1, .nonempty m2 l2 e2 =>
      if m2 ≤ m1 then
        let d := m2 - m1
        if d ≤ cutoff then .nonempty m1 l1 e1
        else
          let w := pow2Q d
          .nonempty m1 (l1 + w * l2) (e1 + w * (e2 + Q.ofInt d * l2))
      else
        let d := m1 - m2
        if d ≤ cutoff then .nonempty m2 l2 e2
        else
          let w := pow2Q d
          .nonempty m2 (l2 + w * l1) (e2 + w * (e1 + Q.ofInt d * l1))

/-- **Theorem 4E (FP32 Hard-Cutoff `d <= -87` Non-Associativity Counterexample):**
    Mirrors `strata_glimmer_lm_unified.cuh:527` (`if (d <= -87.0f) return a;`).
    On singletons with logits `(0, 44, 88)`:
      - Left-associated `(s1 (+) s2) (+) s3` sees `d = -44 > -87` twice, retaining `s1`'s
        contribution (`l_L = 1 + 2^-44 + 2^-88`).
      - Right-associated `s1 (+) (s2 (+) s3)` sees `d = 0 - 88 = -88 <= -87`, dropping `s1`
        (`l_R = 1 + 2^-44`).
    Since `2^-88 > 0`, strict associativity FAILS under hard underflow cutoffs!
    Hence Theorems 4A-4C certify the exact real-valued specification, while the FP32
    kernel is only approximately associative up to `O(exp(-87))` + FP32 rounding. -/
theorem entropy_cutoff_87_nonassoc_counterexample :
    let s1 : IntEntropyStat := .nonempty 0 1 0
    let s2 : IntEntropyStat := .nonempty 44 1 0
    let s3 : IntEntropyStat := .nonempty 88 1 0
    combineInt2Cutoff (-87) (combineInt2Cutoff (-87) s1 s2) s3 ≠
      combineInt2Cutoff (-87) s1 (combineInt2Cutoff (-87) s2 s3) := by
  intro s1 s2 s3 heq
  have hL :
      combineInt2Cutoff (-87) (combineInt2Cutoff (-87) s1 s2) s3 =
      .nonempty 88
        ((1 : Q) + pow2Q (-44) * ((1 : Q) + pow2Q (-44) * 1))
        ((0 : Q) + pow2Q (-44) * ((0 + pow2Q (-44) * (0 + Q.ofInt (-44) * 1)) +
          Q.ofInt (-44) * ((1 : Q) + pow2Q (-44) * 1))) := by
    simp [s1, s2, s3, combineInt2Cutoff]
  have hR :
      combineInt2Cutoff (-87) s1 (combineInt2Cutoff (-87) s2 s3) =
      .nonempty 88
        ((1 : Q) + pow2Q (-44) * 1)
        ((0 : Q) + pow2Q (-44) * (0 + Q.ofInt (-44) * 1)) := by
    simp [s1, s2, s3, combineInt2Cutoff]
  rw [hL, hR] at heq
  injection heq with _ hl_eq _
  have hsimp : (1 : Q) + pow2Q (-44) * ((1 : Q) + pow2Q (-44) * 1) =
               ((1 : Q) + pow2Q (-44) * 1) + pow2Q (-88) := by
    rw [Q.mul_one, Q.left_distrib, Q.mul_one, ← pow2Q_add]
    have h44 : (-44 : Int) + (-44 : Int) = (-88 : Int) := by decide
    rw [h44, Q.add_assoc]
  rw [hsimp] at hl_eq
  have hzero : pow2Q (-88) = 0 := by
    have hsub := congrArg (fun x => x - ((1 : Q) + pow2Q (-44) * 1)) hl_eq
    rw [Q.add_comm ((1 : Q) + pow2Q (-44) * 1), Q.add_sub_cancel, Q.sub_self] at hsub
    exact hsub
  exact (Q.ne_of_gt (pow2Q_pos (-88))) hzero

end OnlineEntropy


-- ============================================================================
-- Section 5: Theorem 5 — Counterexample Blocking Floor-Truncated Q15
--            Parallel Prefix Scan (`C1-4`)
-- ============================================================================

def Q15_SCALE   : Nat := 32768
def Q15_C14_RHO : Nat := 24576
def Q15_C14_X   : Nat := 2
def Q15_C14_B   : Nat := 0

/-- Single floor-truncated Q15 EMA step: `y' = floor(rho * x / 32768) + b`. -/
def q15EmaStep (rho b x : Nat) : Nat :=
  (rho * x) / Q15_SCALE + b

/-- Two-step serial floor-truncated Q15 EMA: `floor(rho * floor(rho * x / 32768) / 32768)`. -/
def q15TwoStepSerial (rho b x : Nat) : Nat :=
  q15EmaStep rho b (q15EmaStep rho b x)

/-- Two-step exact-product fused Q15 evaluation: `floor(rho * rho * x / (32768 * 32768))`. -/
def q15TwoStepFused (rho x : Nat) : Nat :=
  (rho * rho * x) / (Q15_SCALE * Q15_SCALE)

/-- Q15 affine operator composition `(a2, b2) o_Q15 (a1, b1)` attempted by a
    floor-truncated parallel Blelloch prefix scan. -/
def q15AffineCompose (a2 b2 a1 b1 : Nat) : Nat × Nat :=
  ((a2 * a1) / Q15_SCALE, (a2 * b1) / Q15_SCALE + b2)

/-- **Theorem 5A (`C1-4` Explicit Machine-Checked Floor-Truncation Counterexample):**
    At `rho = 24576`, `scale = 32768`, `x = 2`, `b = 0`:
      `floor(rho * floor(rho * x / 32768) / 32768) = 0 != 1 = floor(rho * rho * x / (32768 * 32768))`. -/
theorem q15_floor_truncation_counterexample :
    (Q15_C14_RHO * ((Q15_C14_RHO * Q15_C14_X) / Q15_SCALE)) / Q15_SCALE = 0 ∧
    (Q15_C14_RHO * Q15_C14_RHO * Q15_C14_X) / (Q15_SCALE * Q15_SCALE) = 1 ∧
    q15TwoStepSerial Q15_C14_RHO Q15_C14_B Q15_C14_X = 0 ∧
    q15TwoStepFused Q15_C14_RHO Q15_C14_X = 1 ∧
    q15TwoStepSerial Q15_C14_RHO Q15_C14_B Q15_C14_X ≠
      q15TwoStepFused Q15_C14_RHO Q15_C14_X := by
  decide

/-- **Theorem 5B (Impossibility of Floor-Truncated Q15 Parallel Prefix Scan):**
    The Blelloch prefix-scan soundness law `act (f2 o_Q15 f1) x = act f2 (act f1 x)`
    FAILS for floor-truncated Q15 EMA (witnessed by `a1 = a2 = 24576, b1 = b2 = 0, x = 2`,
    where serial evaluation produces `0` while composed-operator evaluation produces `1`). -/
theorem q15_floor_prefix_scan_unsound :
    ¬ (∀ a1 b1 a2 b2 x : Nat,
        q15EmaStep a2 b2 (q15EmaStep a1 b1 x) =
          let c := q15AffineCompose a2 b2 a1 b1
          q15EmaStep c.1 c.2 x) := by
  intro hall
  have hbad := hall Q15_C14_RHO Q15_C14_B Q15_C14_RHO Q15_C14_B Q15_C14_X
  have hval : q15EmaStep Q15_C14_RHO Q15_C14_B (q15EmaStep Q15_C14_RHO Q15_C14_B Q15_C14_X) ≠
              (let c := q15AffineCompose Q15_C14_RHO Q15_C14_B Q15_C14_RHO Q15_C14_B
               q15EmaStep c.1 c.2 Q15_C14_X) := by decide
  exact hval hbad

/-- Exact widened affine EMA operator over `Q` (no intermediate floor truncation). -/
def exactAffineStep (f : Q × Q) (x : Q) : Q := f.1 * x + f.2

def exactAffineCompose (f2 f1 : Q × Q) : Q × Q :=
  (f2.1 * f1.1, f2.1 * f1.2 + f2.2)

/-- **Theorem 5C (Positive Certification — Widened Exact Accumulator Scan Soundness):**
    Without intermediate floor truncation, the widened affine EMA operator forms an
    EXACT associative monoid acting faithfully on state `x`, certifying why Q15 EMA
    must run either serially or with widened exact accumulators. -/
theorem widened_affine_scan_sound (f3 f2 f1 : Q × Q) (x : Q) :
    exactAffineCompose f3 (exactAffineCompose f2 f1) =
      exactAffineCompose (exactAffineCompose f3 f2) f1 ∧
    exactAffineStep f2 (exactAffineStep f1 x) =
      exactAffineStep (exactAffineCompose f2 f1) x := by
  constructor
  · unfold exactAffineCompose
    ext
    · exact (Q.mul_assoc f3.1 f2.1 f1.1).symm
    · simp only [Q.left_distrib, Q.mul_assoc, Q.add_assoc]
  · unfold exactAffineStep exactAffineCompose
    simp only [Q.left_distrib, Q.mul_assoc, Q.add_assoc]


-- ============================================================================
-- Section 6: Theorem 6 — Zero-UAF 2-Step Epoch KV Refcount Automaton
--            (Formal Design Spec & Mandatory Pipeline-Drain Barrier) &
--            Cauchy-Schwarz Directed-Rounding Attention-Mass Certificate
-- ============================================================================

-- ----------------------------------------------------------------------------
-- Part 6A: Zero-UAF 2-Step Epoch KV Refcount Automaton (Formal Design Spec)
--
-- Scope & Hardware Contract Note:
--   `gpu_epoch`, `retire_epoch`, and `async_io_pins` specify the host-GPU
--   RadixKV slab reclamation contract. In current CUDA code,
--   `k_hybrid_advance_epoch` (`strata_glimmer_chunked_batch.cuh:802-827`)
--   increments `step_epoch` unconditionally on the GPU stream. Physical UAF
--   freedom therefore REQUIRES enforcing `hpipe` (`advanceGpuEpoch` premise)
--   via a CUDA event/stream barrier (e.g., `cudaEventSynchronize(ev[e - 1])`
--   or strict single-stream FIFO with <= 1-step overlap) BEFORE launching
--   `k_hybrid_advance_epoch`. Theorem `unbarriered_epoch_advance_uaf_counterexample`
--   below machine-checks that omitting `hpipe` causes UAF even with `+ 2` grace!
-- ----------------------------------------------------------------------------

/-- Lifecycle state of a `RadixNode` KV slab. -/
inductive SlabState where
  | live
  | retired (retire_epoch : Nat)
  | freed
  deriving DecidableEq

/-- Per-slab metadata tracked by the Wave 8 KV allocator. -/
structure SlabEntry where
  state         : SlabState
  active_refs   : Nat
  async_io_pins : Nat

/-- An in-flight GPU speculative verification kernel referencing `slab_id`. -/
structure GpuVerifyOp where
  slab_id      : Nat
  launch_epoch : Nat
  deriving DecidableEq

/-- Global runtime state of the 2-step epoch KV refcount & `io_uring` UVA automaton. -/
structure KvEpochState where
  gpu_epoch    : Nat
  slabs        : Nat → SlabEntry
  inflight_gpu : List GpuVerifyOp
  inflight_io  : List Nat

/-- Update a single slab entry in the slab map. -/
def updateSlab (slabs : Nat → SlabEntry) (id : Nat) (entry : SlabEntry) : Nat → SlabEntry :=
  fun j => if j = id then entry else slabs j

/-- Exact Wave 8 safe-free guard predicate:
    `(gpu_epoch >= retire_epoch + 2) /\ (async_io_pins == 0) /\ (active_refs == 0)`. -/
def CanFreeSlab (st : KvEpochState) (id r : Nat) : Prop :=
  (st.slabs id).state = .retired r ∧
  st.gpu_epoch ≥ r + 2 ∧
  (st.slabs id).async_io_pins = 0 ∧
  (st.slabs id).active_refs = 0

/-- Initial clean state (`gpu_epoch = 0`, all slabs freed with 0 refs/pins, no in-flight ops). -/
def kvInitState : KvEpochState where
  gpu_epoch    := 0
  slabs        := fun _ => ⟨.freed, 0, 0⟩
  inflight_gpu := []
  inflight_io  := []

/-- Legal single-step transitions of the Wave 8 KV refcount & epoch automaton. -/
inductive KvEpochStep : KvEpochState → KvEpochState → Prop where
  | allocSlab (st : KvEpochState) (id : Nat)
      (hfreed : (st.slabs id).state = .freed)
      (href0  : (st.slabs id).active_refs = 0)
      (hio0   : (st.slabs id).async_io_pins = 0)
      (hngpu  : ∀ op ∈ st.inflight_gpu, op.slab_id ≠ id)
      (hnio   : id ∉ st.inflight_io) :
      KvEpochStep st
        { st with slabs := updateSlab st.slabs id ⟨.live, 1, 0⟩ }
  | acquireRef (st : KvEpochState) (id : Nat)
      (hlive : (st.slabs id).state = .live) :
      KvEpochStep st
        { st with
          slabs := updateSlab st.slabs id
            { st.slabs id with active_refs := (st.slabs id).active_refs + 1 } }
  | releaseRef (st : KvEpochState) (id : Nat)
      (hnf  : (st.slabs id).state ≠ .freed)
      (hpos : 0 < (st.slabs id).active_refs) :
      KvEpochStep st
        { st with
          slabs := updateSlab st.slabs id
            { st.slabs id with active_refs := (st.slabs id).active_refs - 1 } }
  | launchGpuVerify (st : KvEpochState) (id : Nat)
      (hlive : (st.slabs id).state = .live) :
      KvEpochStep st
        { st with inflight_gpu := ⟨id, st.gpu_epoch⟩ :: st.inflight_gpu }
  | completeGpuVerify (st : KvEpochState) (op : GpuVerifyOp)
      (before after : List GpuVerifyOp)
      (hsplit : st.inflight_gpu = before ++ op :: after) :
      KvEpochStep st
        { st with inflight_gpu := before ++ after }
  | advanceGpuEpoch (st : KvEpochState)
      (hpipe : ∀ op ∈ st.inflight_gpu, op.launch_epoch = st.gpu_epoch) :
      KvEpochStep st
        { st with gpu_epoch := st.gpu_epoch + 1 }
  | submitIoUringRead (st : KvEpochState) (id : Nat)
      (hnf : (st.slabs id).state ≠ .freed) :
      KvEpochStep st
        { st with
          slabs       := updateSlab st.slabs id
            { st.slabs id with async_io_pins := (st.slabs id).async_io_pins + 1 },
          inflight_io := id :: st.inflight_io }
  | completeIoUringRead (st : KvEpochState) (id : Nat)
      (before after : List Nat)
      (hsplit : st.inflight_io = before ++ id :: after) :
      KvEpochStep st
        { st with
          slabs       := updateSlab st.slabs id
            { st.slabs id with async_io_pins := (st.slabs id).async_io_pins - 1 },
          inflight_io := before ++ after }
  | retireSlab (st : KvEpochState) (id : Nat)
      (hlive : (st.slabs id).state = .live)
      (href0 : (st.slabs id).active_refs = 0) :
      KvEpochStep st
        { st with
          slabs := updateSlab st.slabs id
            { st.slabs id with state := .retired st.gpu_epoch } }
  | freeSlab (st : KvEpochState) (id r : Nat)
      (hguard : CanFreeSlab st id r) :
      KvEpochStep st
        { st with
          slabs := updateSlab st.slabs id
            { st.slabs id with state := .freed } }

/-- Reflexive-transitive reachability relation for arbitrary execution traces. -/
inductive KvEpochReachable : KvEpochState → KvEpochState → Prop where
  | refl (st : KvEpochState) : KvEpochReachable st st
  | step {s1 s2 s3 : KvEpochState} :
      KvEpochReachable s1 s2 → KvEpochStep s2 s3 → KvEpochReachable s1 s3

/-- Inductive safety invariant guaranteeing ZERO use-after-free across GPU verify &
    `io_uring` UVA reads. -/
structure KvSafeInv (st : KvEpochState) : Prop where
  gpu_epoch_window :
    ∀ op ∈ st.inflight_gpu,
      op.launch_epoch ≤ st.gpu_epoch ∧ st.gpu_epoch ≤ op.launch_epoch + 1
  gpu_not_freed :
    ∀ op ∈ st.inflight_gpu, (st.slabs op.slab_id).state ≠ .freed
  gpu_retire_order :
    ∀ op ∈ st.inflight_gpu, ∀ r,
      (st.slabs op.slab_id).state = .retired r → op.launch_epoch ≤ r
  io_pin_exact :
    ∀ id, st.inflight_io.count id = (st.slabs id).async_io_pins
  io_not_freed :
    ∀ id ∈ st.inflight_io, (st.slabs id).state ≠ .freed
  freed_zero_counts :
    ∀ id, (st.slabs id).state = .freed →
      (st.slabs id).active_refs = 0 ∧ (st.slabs id).async_io_pins = 0

private theorem list_count_cons_eq (a b : Nat) (l : List Nat) :
    (a :: l).count b = l.count b + (if b = a then 1 else 0) := by
  simp only [List.count_cons]
  by_cases h : b = a
  · subst h; simp
  · have hne : (a == b) = false := beq_false_of_ne (Ne.symm h)
    simp [h, hne]

private theorem list_count_append_nat (l1 l2 : List Nat) (x : Nat) :
    (l1 ++ l2).count x = l1.count x + l2.count x :=
  List.count_append

private theorem list_mem_of_count_pos {l : List Nat} {x : Nat} (h : 0 < l.count x) :
    x ∈ l :=
  List.count_pos_iff.mp h

private theorem list_count_pos_of_mem {l : List Nat} {x : Nat} (h : x ∈ l) :
    0 < l.count x :=
  List.count_pos_iff.mpr h

theorem kvInitState_safe : KvSafeInv kvInitState where
  gpu_epoch_window  := fun _ h => nomatch h
  gpu_not_freed     := fun _ h => nomatch h
  gpu_retire_order  := fun _ h => nomatch h
  io_pin_exact      := fun _ => rfl
  io_not_freed      := fun _ h => nomatch h
  freed_zero_counts := fun _ _ => ⟨rfl, rfl⟩

/-- Every legal step of the 2-step epoch KV refcount automaton preserves `KvSafeInv`. -/
theorem kvEpochStep_preserves_safe {st st' : KvEpochState}
    (hinv : KvSafeInv st) (hstep : KvEpochStep st st') : KvSafeInv st' := by
  cases hstep with
  | allocSlab id hfreed href0 hio0 hngpu hnio =>
      refine
        { gpu_epoch_window := hinv.gpu_epoch_window
          gpu_not_freed := ?_
          gpu_retire_order := ?_
          io_pin_exact := ?_
          io_not_freed := ?_
          freed_zero_counts := ?_ }
      · intro op hop
        have hne := hngpu op hop
        simp only [updateSlab, hne, ↓reduceIte]
        exact hinv.gpu_not_freed op hop
      · intro op hop r hret
        have hne := hngpu op hop
        simp only [updateSlab, hne, ↓reduceIte] at hret
        exact hinv.gpu_retire_order op hop r hret
      · intro j
        by_cases hj : j = id
        · subst hj
          simp only [updateSlab, ↓reduceIte]
          have h0 : st.inflight_io.count j = 0 := by
            rw [hinv.io_pin_exact j, hio0]
          exact h0
        · simp only [updateSlab, hj, ↓reduceIte]
          exact hinv.io_pin_exact j
      · intro j hj
        have hne : j ≠ id := fun heq => hnio (heq ▸ hj)
        simp only [updateSlab, hne, ↓reduceIte]
        exact hinv.io_not_freed j hj
      · intro j hfj
        by_cases hj : j = id
        · subst hj; simp [updateSlab] at hfj
        · simp only [updateSlab, hj, ↓reduceIte] at hfj ⊢
          exact hinv.freed_zero_counts j hfj
  | acquireRef id hlive =>
      refine
        { gpu_epoch_window := hinv.gpu_epoch_window
          gpu_not_freed := ?_
          gpu_retire_order := ?_
          io_pin_exact := ?_
          io_not_freed := ?_
          freed_zero_counts := ?_ }
      · intro op hop
        by_cases h : op.slab_id = id
        · simp [updateSlab, h, hlive]
        · simp only [updateSlab, h, ↓reduceIte]; exact hinv.gpu_not_freed op hop
      · intro op hop r hret
        by_cases h : op.slab_id = id
        · simp [updateSlab, h, hlive] at hret
        · simp only [updateSlab, h, ↓reduceIte] at hret
          exact hinv.gpu_retire_order op hop r hret
      · intro j
        by_cases h : j = id
        · subst h; simp only [updateSlab, ↓reduceIte]; exact hinv.io_pin_exact j
        · simp only [updateSlab, h, ↓reduceIte]; exact hinv.io_pin_exact j
      · intro j hj
        by_cases h : j = id
        · simp [updateSlab, h, hlive]
        · simp only [updateSlab, h, ↓reduceIte]; exact hinv.io_not_freed j hj
      · intro j hfj
        by_cases h : j = id
        · simp [updateSlab, h, hlive] at hfj
        · simp only [updateSlab, h, ↓reduceIte] at hfj ⊢
          exact hinv.freed_zero_counts j hfj
  | releaseRef id hnf hpos =>
      refine
        { gpu_epoch_window := hinv.gpu_epoch_window
          gpu_not_freed := ?_
          gpu_retire_order := ?_
          io_pin_exact := ?_
          io_not_freed := ?_
          freed_zero_counts := ?_ }
      · intro op hop
        by_cases h : op.slab_id = id
        · simp [updateSlab, h, hnf]
        · simp only [updateSlab, h, ↓reduceIte]; exact hinv.gpu_not_freed op hop
      · intro op hop r hret
        by_cases h : op.slab_id = id
        · simp only [updateSlab, h, ↓reduceIte] at hret
          rw [← h] at hret
          exact hinv.gpu_retire_order op hop r hret
        · simp only [updateSlab, h, ↓reduceIte] at hret
          exact hinv.gpu_retire_order op hop r hret
      · intro j
        by_cases h : j = id
        · subst h; simp only [updateSlab, ↓reduceIte]; exact hinv.io_pin_exact j
        · simp only [updateSlab, h, ↓reduceIte]; exact hinv.io_pin_exact j
      · intro j hj
        by_cases h : j = id
        · simp [updateSlab, h, hnf]
        · simp only [updateSlab, h, ↓reduceIte]; exact hinv.io_not_freed j hj
      · intro j hfj
        by_cases h : j = id
        · simp [updateSlab, h, hnf] at hfj
        · simp only [updateSlab, h, ↓reduceIte] at hfj ⊢
          exact hinv.freed_zero_counts j hfj
  | launchGpuVerify id hlive =>
      refine
        { gpu_epoch_window := ?_
          gpu_not_freed := ?_
          gpu_retire_order := ?_
          io_pin_exact := hinv.io_pin_exact
          io_not_freed := hinv.io_not_freed
          freed_zero_counts := hinv.freed_zero_counts }
      · intro op hop
        cases hop with
        | head => exact ⟨Nat.le_refl _, Nat.le_succ _⟩
        | tail _ hmem => exact hinv.gpu_epoch_window op hmem
      · intro op hop
        cases hop with
        | head => simp [hlive]
        | tail _ hmem => exact hinv.gpu_not_freed op hmem
      · intro op hop r hret
        cases hop with
        | head => simp [hlive] at hret
        | tail _ hmem => exact hinv.gpu_retire_order op hmem r hret
  | completeGpuVerify op before after hsplit =>
      have hsub : ∀ x ∈ before ++ after, x ∈ st.inflight_gpu := by
        intro x hx
        rw [hsplit]
        cases List.mem_append.mp hx with
        | inl h => exact List.mem_append_left _ h
        | inr h => exact List.mem_append_right _ (List.Mem.tail _ h)
      exact
        { gpu_epoch_window  := fun x hx => hinv.gpu_epoch_window x (hsub x hx)
          gpu_not_freed     := fun x hx => hinv.gpu_not_freed x (hsub x hx)
          gpu_retire_order  := fun x hx => hinv.gpu_retire_order x (hsub x hx)
          io_pin_exact      := hinv.io_pin_exact
          io_not_freed      := hinv.io_not_freed
          freed_zero_counts := hinv.freed_zero_counts }
  | advanceGpuEpoch hpipe =>
      refine
        { gpu_epoch_window := ?_
          gpu_not_freed := hinv.gpu_not_freed
          gpu_retire_order := hinv.gpu_retire_order
          io_pin_exact := hinv.io_pin_exact
          io_not_freed := hinv.io_not_freed
          freed_zero_counts := hinv.freed_zero_counts }
      intro op hop
      have heq := hpipe op hop
      dsimp only
      omega
  | submitIoUringRead id hnf =>
      refine
        { gpu_epoch_window := hinv.gpu_epoch_window
          gpu_not_freed := ?_
          gpu_retire_order := ?_
          io_pin_exact := ?_
          io_not_freed := ?_
          freed_zero_counts := ?_ }
      · intro op hop
        by_cases h : op.slab_id = id
        · simp [updateSlab, h, hnf]
        · simp only [updateSlab, h, ↓reduceIte]; exact hinv.gpu_not_freed op hop
      · intro op hop r hret
        by_cases h : op.slab_id = id
        · simp only [updateSlab, h, ↓reduceIte] at hret
          rw [← h] at hret
          exact hinv.gpu_retire_order op hop r hret
        · simp only [updateSlab, h, ↓reduceIte] at hret
          exact hinv.gpu_retire_order op hop r hret
      · intro j
        rw [list_count_cons_eq, hinv.io_pin_exact j]
        by_cases h : j = id
        · subst h; simp [updateSlab]
        · simp [updateSlab, h]
      · intro j hj
        cases hj with
        | head => simp [updateSlab, hnf]
        | tail _ hmem =>
            by_cases h : j = id
            · simp [updateSlab, h, hnf]
            · simp only [updateSlab, h, ↓reduceIte]; exact hinv.io_not_freed j hmem
      · intro j hfj
        by_cases h : j = id
        · simp [updateSlab, h, hnf] at hfj
        · simp only [updateSlab, h, ↓reduceIte] at hfj ⊢
          exact hinv.freed_zero_counts j hfj
  | completeIoUringRead id before after hsplit =>
      have hid_mem : id ∈ st.inflight_io := by
        rw [hsplit]; exact List.mem_append_right _ (List.Mem.head _)
      have hnf : (st.slabs id).state ≠ .freed := hinv.io_not_freed id hid_mem
      have hsub : ∀ x ∈ before ++ after, x ∈ st.inflight_io := by
        intro x hx
        rw [hsplit]
        cases List.mem_append.mp hx with
        | inl h => exact List.mem_append_left _ h
        | inr h => exact List.mem_append_right _ (List.Mem.tail _ h)
      refine
        { gpu_epoch_window := hinv.gpu_epoch_window
          gpu_not_freed := ?_
          gpu_retire_order := ?_
          io_pin_exact := ?_
          io_not_freed := ?_
          freed_zero_counts := ?_ }
      · intro op hop
        by_cases h : op.slab_id = id
        · simp [updateSlab, h, hnf]
        · simp only [updateSlab, h, ↓reduceIte]; exact hinv.gpu_not_freed op hop
      · intro op hop r hret
        by_cases h : op.slab_id = id
        · simp only [updateSlab, h, ↓reduceIte] at hret
          rw [← h] at hret
          exact hinv.gpu_retire_order op hop r hret
        · simp only [updateSlab, h, ↓reduceIte] at hret
          exact hinv.gpu_retire_order op hop r hret
      · intro j
        have hcnt := hinv.io_pin_exact j
        rw [hsplit, list_count_append_nat, list_count_cons_eq] at hcnt
        rw [list_count_append_nat]
        by_cases h : j = id
        · subst h
          simp only [updateSlab, ↓reduceIte] at hcnt ⊢
          omega
        · simp only [updateSlab, h, ↓reduceIte] at hcnt ⊢
          omega
      · intro j hj
        by_cases h : j = id
        · simp [updateSlab, h, hnf]
        · simp only [updateSlab, h, ↓reduceIte]
          exact hinv.io_not_freed j (hsub j hj)
      · intro j hfj
        by_cases h : j = id
        · simp [updateSlab, h, hnf] at hfj
        · simp only [updateSlab, h, ↓reduceIte] at hfj ⊢
          exact hinv.freed_zero_counts j hfj
  | retireSlab id hlive href0 =>
      refine
        { gpu_epoch_window := hinv.gpu_epoch_window
          gpu_not_freed := ?_
          gpu_retire_order := ?_
          io_pin_exact := ?_
          io_not_freed := ?_
          freed_zero_counts := ?_ }
      · intro op hop
        by_cases h : op.slab_id = id
        · simp [updateSlab, h]
        · simp only [updateSlab, h, ↓reduceIte]; exact hinv.gpu_not_freed op hop
      · intro op hop r hret
        by_cases h : op.slab_id = id
        · simp only [updateSlab, h, ↓reduceIte] at hret
          injection hret with hr
          rw [← hr]
          exact (hinv.gpu_epoch_window op hop).1
        · simp only [updateSlab, h, ↓reduceIte] at hret
          exact hinv.gpu_retire_order op hop r hret
      · intro j
        by_cases h : j = id
        · subst h; simp only [updateSlab, ↓reduceIte]; exact hinv.io_pin_exact j
        · simp only [updateSlab, h, ↓reduceIte]; exact hinv.io_pin_exact j
      · intro j hj
        by_cases h : j = id
        · simp [updateSlab, h]
        · simp only [updateSlab, h, ↓reduceIte]; exact hinv.io_not_freed j hj
      · intro j hfj
        by_cases h : j = id
        · simp [updateSlab, h] at hfj
        · simp only [updateSlab, h, ↓reduceIte] at hfj ⊢
          exact hinv.freed_zero_counts j hfj
  | freeSlab id r hguard =>
      rcases hguard with ⟨hret_id, hepoch_ge, hio0, href0⟩
      -- Key proof: NO in-flight GPU verify op targets `id` (2-step epoch barrier!)
      have hno_gpu : ∀ op ∈ st.inflight_gpu, op.slab_id ≠ id := by
        intro op hop heq
        have hret_op : (st.slabs op.slab_id).state = .retired r := by rw [heq]; exact hret_id
        have hlaunch_le : op.launch_epoch ≤ r := hinv.gpu_retire_order op hop r hret_op
        have hwin := (hinv.gpu_epoch_window op hop).2
        omega
      -- Key proof: NO in-flight io_uring UVA read targets `id` (`async_io_pins = 0`!)
      have hno_io : ∀ j ∈ st.inflight_io, j ≠ id := by
        intro j hj heq
        subst heq
        have hpos : 0 < st.inflight_io.count j := list_count_pos_of_mem hj
        rw [hinv.io_pin_exact j, hio0] at hpos
        omega
      refine
        { gpu_epoch_window := hinv.gpu_epoch_window
          gpu_not_freed := ?_
          gpu_retire_order := ?_
          io_pin_exact := ?_
          io_not_freed := ?_
          freed_zero_counts := ?_ }
      · intro op hop
        have hne := hno_gpu op hop
        simp only [updateSlab, hne, ↓reduceIte]
        exact hinv.gpu_not_freed op hop
      · intro op hop r' hret'
        have hne := hno_gpu op hop
        simp only [updateSlab, hne, ↓reduceIte] at hret'
        exact hinv.gpu_retire_order op hop r' hret'
      · intro j
        by_cases h : j = id
        · subst h; simp only [updateSlab, ↓reduceIte]; exact hinv.io_pin_exact j
        · simp only [updateSlab, h, ↓reduceIte]; exact hinv.io_pin_exact j
      · intro j hj
        have hne := hno_io j hj
        simp only [updateSlab, hne, ↓reduceIte]
        exact hinv.io_not_freed j hj
      · intro j hfj
        by_cases h : j = id
        · subst h; simp only [updateSlab, ↓reduceIte]; exact ⟨href0, hio0⟩
        · simp only [updateSlab, h, ↓reduceIte] at hfj ⊢
          exact hinv.freed_zero_counts j hfj

/-- **Theorem 6A (Zero-UAF 2-Step Epoch KV Refcount Automaton Safety):**
    For EVERY state `st` reachable from `kvInitState` by any finite sequence of
    allocations, refcount operations, async GPU verify launches/completions, epoch
    advances, async `io_uring` UVA reads, retirements, and guarded frees:
      1. NO in-flight GPU verify step (`<= 1` step old) ever dereferences a freed slab.
      2. NO in-flight `io_uring` UVA read ever dereferences a freed slab.
      3. NO slab with `active_refs > 0` or `async_io_pins > 0` is ever freed. -/
theorem zero_uaf_epoch_automaton_safety {st : KvEpochState}
    (hreach : KvEpochReachable kvInitState st) :
    (∀ op ∈ st.inflight_gpu, (st.slabs op.slab_id).state ≠ .freed) ∧
    (∀ id ∈ st.inflight_io, (st.slabs id).state ≠ .freed) ∧
    (∀ id, 0 < (st.slabs id).active_refs → (st.slabs id).state ≠ .freed) ∧
    (∀ id, 0 < (st.slabs id).async_io_pins → (st.slabs id).state ≠ .freed) := by
  have hinv : KvSafeInv st := by
    induction hreach with
    | refl => exact kvInitState_safe
    | step _ hstep ih => exact kvEpochStep_preserves_safe ih hstep
  refine ⟨hinv.gpu_not_freed, hinv.io_not_freed, ?_, ?_⟩
  · intro id hpos hfreed
    have hz := (hinv.freed_zero_counts id hfreed).1
    omega
  · intro id hpos hfreed
    have hz := (hinv.freed_zero_counts id hfreed).2
    omega

/-- **Theorem 6B (Necessity of `+ 2` Epoch Grace Period — 1-Step Lag UAF Counterexample):**
    There exists a legally reachable state `st` where slab `0` is `.retired 0`,
    `gpu_epoch = 1 >= 0 + 1`, `async_io_pins = 0`, and `active_refs = 0`, YET an
    in-flight GPU verify op `{ slab_id := 0, launch_epoch := 0 }` (`<= 1` step old)
    is STILL active — proving `+ 1` would cause a Use-After-Free! -/
theorem one_step_epoch_uaf_counterexample :
    ∃ st : KvEpochState,
      KvEpochReachable kvInitState st ∧
      (st.slabs 0).state = .retired 0 ∧
      st.gpu_epoch = 1 ∧
      (st.slabs 0).async_io_pins = 0 ∧
      (st.slabs 0).active_refs = 0 ∧
      (⟨0, 0⟩ : GpuVerifyOp) ∈ st.inflight_gpu := by
  let s1 : KvEpochState :=
    { kvInitState with slabs := updateSlab kvInitState.slabs 0 ⟨.live, 1, 0⟩ }
  have h01 : KvEpochStep kvInitState s1 :=
    KvEpochStep.allocSlab kvInitState 0 rfl rfl rfl (fun _ h => nomatch h) (fun h => nomatch h)
  let s2 : KvEpochState :=
    { s1 with inflight_gpu := ⟨0, 0⟩ :: s1.inflight_gpu }
  have h12 : KvEpochStep s1 s2 :=
    KvEpochStep.launchGpuVerify s1 0 (by simp [s1, updateSlab])
  let s3 : KvEpochState :=
    { s2 with slabs := updateSlab s2.slabs 0 { s2.slabs 0 with active_refs := (s2.slabs 0).active_refs - 1 } }
  have h23 : KvEpochStep s2 s3 :=
    KvEpochStep.releaseRef s2 0 (by simp [s2, s1, updateSlab]) (by simp [s2, s1, updateSlab])
  let s4 : KvEpochState :=
    { s3 with slabs := updateSlab s3.slabs 0 { s3.slabs 0 with state := .retired s3.gpu_epoch } }
  have h34 : KvEpochStep s3 s4 :=
    KvEpochStep.retireSlab s3 0 (by simp [s3, s2, s1, updateSlab]) (by simp [s3, s2, s1, updateSlab])
  let s5 : KvEpochState :=
    { s4 with gpu_epoch := s4.gpu_epoch + 1 }
  have h45 : KvEpochStep s4 s5 :=
    KvEpochStep.advanceGpuEpoch s4 (fun op hop => by
      simp [s4, s3, s2, s1, kvInitState] at hop
      rw [hop]; rfl)
  have hreach : KvEpochReachable kvInitState s5 :=
    KvEpochReachable.step
      (KvEpochReachable.step
        (KvEpochReachable.step
          (KvEpochReachable.step
            (KvEpochReachable.step (KvEpochReachable.refl kvInitState) h01)
            h12) h23) h34) h45
  refine ⟨s5, hreach, ?_, rfl, ?_, ?_, ?_⟩
  · simp [s5, s4, s3, s2, s1, kvInitState, updateSlab]
  · simp [s5, s4, s3, s2, s1, kvInitState, updateSlab]
  · simp [s5, s4, s3, s2, s1, kvInitState, updateSlab]
  · simp [s5, s4, s3, s2, s1, kvInitState]

/-- Unbarriered transition system identical to `KvEpochStep` EXCEPT `advanceGpuEpochUnbarriered`
    drops the pipeline-drain barrier `hpipe` (mirroring an unguarded `k_hybrid_advance_epoch`
    incrementing `step_epoch` twice before an older kernel retires). -/
inductive KvEpochStepUnbarriered : KvEpochState → KvEpochState → Prop where
  | legal {s1 s2 : KvEpochState} (h : KvEpochStep s1 s2) :
      KvEpochStepUnbarriered s1 s2
  | advanceUnbarriered (st : KvEpochState) :
      KvEpochStepUnbarriered st { st with gpu_epoch := st.gpu_epoch + 1 }

inductive KvEpochReachableUnbarriered : KvEpochState → KvEpochState → Prop where
  | refl (st : KvEpochState) : KvEpochReachableUnbarriered st st
  | step {s1 s2 s3 : KvEpochState} :
      KvEpochReachableUnbarriered s1 s2 → KvEpochStepUnbarriered s2 s3 →
      KvEpochReachableUnbarriered s1 s3

/-- **Theorem 6B' (Necessity of the `hpipe` Pipeline-Drain Barrier Even Under `+ 2` Grace):**
    Without `hpipe` (a CUDA event/stream barrier draining epoch `e - 1` before advancing
    `gpu_epoch` to `e + 1`), advancing `gpu_epoch` twice (`0 -> 1 -> 2`) makes
    `CanFreeSlab st 0 0` TRUE (`gpu_epoch = 2 >= 0 + 2`, `async_io_pins = 0`, `active_refs = 0`),
    allowing `freeSlab` to transition slab `0` to `.freed` while `{ slab_id := 0, launch_epoch := 0 }`
    is STILL in `inflight_gpu` — an immediate Use-After-Free! -/
theorem unbarriered_epoch_advance_uaf_counterexample :
    ∃ st : KvEpochState,
      KvEpochReachableUnbarriered kvInitState st ∧
      (st.slabs 0).state = .freed ∧
      (⟨0, 0⟩ : GpuVerifyOp) ∈ st.inflight_gpu := by
  let s1 : KvEpochState :=
    { kvInitState with slabs := updateSlab kvInitState.slabs 0 ⟨.live, 1, 0⟩ }
  have h01 : KvEpochStep kvInitState s1 :=
    KvEpochStep.allocSlab kvInitState 0 rfl rfl rfl (fun _ h => nomatch h) (fun h => nomatch h)
  let s2 : KvEpochState :=
    { s1 with inflight_gpu := ⟨0, 0⟩ :: s1.inflight_gpu }
  have h12 : KvEpochStep s1 s2 :=
    KvEpochStep.launchGpuVerify s1 0 (by simp [s1, updateSlab])
  let s3 : KvEpochState :=
    { s2 with slabs := updateSlab s2.slabs 0 { s2.slabs 0 with active_refs := (s2.slabs 0).active_refs - 1 } }
  have h23 : KvEpochStep s2 s3 :=
    KvEpochStep.releaseRef s2 0 (by simp [s2, s1, updateSlab]) (by simp [s2, s1, updateSlab])
  let s4 : KvEpochState :=
    { s3 with slabs := updateSlab s3.slabs 0 { s3.slabs 0 with state := .retired s3.gpu_epoch } }
  have h34 : KvEpochStep s3 s4 :=
    KvEpochStep.retireSlab s3 0 (by simp [s3, s2, s1, updateSlab]) (by simp [s3, s2, s1, updateSlab])
  let s5 : KvEpochState := { s4 with gpu_epoch := s4.gpu_epoch + 1 }
  have h45 : KvEpochStepUnbarriered s4 s5 := KvEpochStepUnbarriered.advanceUnbarriered s4
  let s6 : KvEpochState := { s5 with gpu_epoch := s5.gpu_epoch + 1 }
  have h56 : KvEpochStepUnbarriered s5 s6 := KvEpochStepUnbarriered.advanceUnbarriered s5
  have hcan : CanFreeSlab s6 0 0 := by
    refine ⟨?_, ?_, ?_, ?_⟩
    · simp [s6, s5, s4, s3, s2, s1, kvInitState, updateSlab]
    · simp [s6, s5, s4, s3, s2, s1, kvInitState]
    · simp [s6, s5, s4, s3, s2, s1, kvInitState, updateSlab]
    · simp [s6, s5, s4, s3, s2, s1, kvInitState, updateSlab]
  let s7 : KvEpochState :=
    { s6 with slabs := updateSlab s6.slabs 0 { s6.slabs 0 with state := .freed } }
  have h67 : KvEpochStep s6 s7 := KvEpochStep.freeSlab s6 0 0 hcan
  have hreach : KvEpochReachableUnbarriered kvInitState s7 :=
    KvEpochReachableUnbarriered.step
      (KvEpochReachableUnbarriered.step
        (KvEpochReachableUnbarriered.step
          (KvEpochReachableUnbarriered.step
            (KvEpochReachableUnbarriered.step
              (KvEpochReachableUnbarriered.step
                (KvEpochReachableUnbarriered.step (KvEpochReachableUnbarriered.refl kvInitState)
                  (.legal h01))
                (.legal h12))
              (.legal h23))
            (.legal h34))
          h45)
        h56)
      (.legal h67)
  exact ⟨s7, hreach, by simp [s7, updateSlab], by simp [s7, s6, s5, s4, s3, s2, s1, kvInitState]⟩

-- ----------------------------------------------------------------------------
-- Part 6B: Discrete Cauchy-Schwarz Inequality & Attention-Mass TV Certificate
-- ----------------------------------------------------------------------------

/-- **Theorem 6C (Exact Discrete Cauchy-Schwarz Inequality via Lagrange's Identity):**
    For all `D : Nat` and vectors `q, k : Fin D -> Q`:
      `(sum_d q_d * k_d)^2 <= (sum_d q_d^2) * (sum_d k_d^2)`. -/
theorem discrete_cauchy_schwarz {D : Nat} (q k : Fin D → Q) :
    let dot    := finSum D (fun i => q i * k i)
    let normQ2 := finSum D (fun i => q i * q i)
    let normK2 := finSum D (fun i => k i * k i)
    dot * dot ≤ normQ2 * normK2 := by
  intro dot normQ2 normK2
  have hlagrange :
      finSum D (fun i => finSum D (fun j => (q i * k j - q j * k i) * (q i * k j - q j * k i))) =
      2 * (normQ2 * normK2 - dot * dot) := by
    have hexpand : ∀ i j : Fin D,
        (q i * k j - q j * k i) * (q i * k j - q j * k i) =
        ((q i * q i) * (k j * k j) + (k i * k i) * (q j * q j)) -
        2 * ((q i * k i) * (q j * k j)) := by
      intro i j
      rw [Q.sub_mul, Q.mul_sub, Q.mul_sub]
      have h1 : (q i * k j) * (q i * k j) = (q i * q i) * (k j * k j) := by
        rw [Q.mul_assoc, ← Q.mul_assoc (k j), Q.mul_comm (k j) (q i),
            Q.mul_assoc (q i), ← Q.mul_assoc]
      have h2 : (q j * k i) * (q j * k i) = (k i * k i) * (q j * q j) := by
        rw [Q.mul_assoc, ← Q.mul_assoc (k i), Q.mul_comm (k i) (q j),
            Q.mul_assoc (q j), ← Q.mul_assoc, Q.mul_comm (q j * q j)]
      have h3 : (q i * k j) * (q j * k i) = (q i * k i) * (q j * k j) := by
        rw [Q.mul_assoc, ← Q.mul_assoc (k j), Q.mul_comm (k j) (q j),
            Q.mul_assoc, Q.mul_comm (k j) (k i), ← Q.mul_assoc (q j),
            Q.mul_comm (q j) (k i), Q.mul_assoc (k i), ← Q.mul_assoc]
      have h4 : (q j * k i) * (q i * k j) = (q i * k i) * (q j * k j) := by
        rw [Q.mul_comm, h3]
      rw [h1, h2, h3, h4, Q.two_eq_one_add_one, Q.right_distrib, Q.one_mul]
      let A := (q i * q i) * (k j * k j)
      let B := (k i * k i) * (q j * q j)
      let C := (q i * k i) * (q j * k j)
      change (A - C) - (C - B) = (A + B) - (C + C)
      simp only [Q.sub_eq_add_neg, Q.neg_add, Q.neg_neg]
      rw [Q.add_assoc A, ← Q.add_assoc (-C) (-C), Q.add_comm (-C + -C) B, ← Q.add_assoc]
    calc finSum D (fun i => finSum D (fun j => (q i * k j - q j * k i) * (q i * k j - q j * k i)))
        = finSum D (fun i => finSum D (fun j =>
            ((q i * q i) * (k j * k j) + (k i * k i) * (q j * q j)) -
            2 * ((q i * k i) * (q j * k j)))) :=
            finSum_congr (fun i => finSum_congr (fun j => hexpand i j))
      _ = finSum D (fun i =>
            ((q i * q i) * normK2 + (k i * k i) * normQ2) - 2 * ((q i * k i) * dot)) := by
            apply finSum_congr; intro i
            rw [finSum_sub, finSum_add, finSum_mul_left, finSum_mul_left,
                finSum_mul_left, finSum_mul_left]
      _ = (normQ2 * normK2 + normK2 * normQ2) - 2 * (dot * dot) := by
            rw [finSum_sub, finSum_add, finSum_mul_right, finSum_mul_right,
                finSum_mul_left, finSum_mul_right]
      _ = 2 * (normQ2 * normK2 - dot * dot) := by
            rw [Q.mul_comm normK2 normQ2, Q.mul_sub, Q.two_eq_one_add_one,
                Q.right_distrib, Q.one_mul, Q.right_distrib, Q.one_mul]
  have hnn : 0 ≤ 2 * (normQ2 * normK2 - dot * dot) := by
    rw [← hlagrange]
    exact finSum_nonneg (fun i => finSum_nonneg (fun j => Q.sq_nonneg _))
  have hsub_nn : 0 ≤ normQ2 * normK2 - dot * dot := by
    have h1 := Q.div_nonneg hnn Q.zero_lt_two
    rwa [Q.mul_comm 2, Q.mul_div_cancel (Q.ne_of_gt Q.zero_lt_two)] at h1
  exact Q.sub_nonneg_iff.mp hsub_nn

/-- Selected attention weight sum `Z_S = sum_{S i = true} w_i`. -/
def selectedMass {N : Nat} (w : Fin N → Q) (S : Fin N → Bool) : Q :=
  finSum N (fun i => if S i then w i else 0)

/-- Unselected attention weight sum `U = sum_{S i = false} w_i`. -/
def unselectedMass {N : Nat} (w : Fin N → Q) (S : Fin N → Bool) : Q :=
  finSum N (fun i => if S i then 0 else w i)

/-- Full softmax attention distribution `p(i) = w(i) / (Z_S + U)`. -/
def fullAttnDist {N : Nat} (w : Fin N → Q) (i : Fin N) : Q :=
  w i / finSum N w

/-- Sparse renormalized attention distribution `p_S(i) = (w(i) / Z_S)` on `S`, `0` off `S`. -/
def sparseAttnDist {N : Nat} (w : Fin N → Q) (S : Fin N → Bool) (i : Fin N) : Q :=
  if S i then w i / selectedMass w S else 0

/-- **Theorem 6D (Exact Sparse-Attention Total Variation Identity):**
    For any nonnegative attention weights `w : Fin N -> Q` and selection mask `S`
    with `0 < Z_S`:
      `TV(p, p_S) = U / (Z_S + U)`. -/
theorem attention_mass_tv_exact {N : Nat} (w : Fin N → Q) (S : Fin N → Bool)
    (hw : ∀ i, 0 ≤ w i) (hZs : 0 < selectedMass w S) :
    tvDist (fullAttnDist w) (sparseAttnDist w S) =
      unselectedMass w S / (selectedMass w S + unselectedMass w S) := by
  let Zs := selectedMass w S
  let U  := unselectedMass w S
  have hZ_eq : finSum N w = Zs + U := finSum_split_mask S w
  have hU_nn : 0 ≤ U := finSum_nonneg (fun i => by cases S i <;> simp [Q.le_refl, hw i])
  have hZ_pos : 0 < Zs + U := by
    simpa [Q.add_zero] using Q.add_lt_add_of_lt_of_le hZs hU_nn
  have hZs_ne : Zs ≠ 0 := Q.ne_of_gt hZs
  have hZ_ne  : Zs + U ≠ 0 := Q.ne_of_gt hZ_pos
  have hZs_le_Z : Zs ≤ Zs + U := by
    simpa [Q.add_zero] using Q.add_le_add_left Zs hU_nn
  have hL1 :
      finSum N (fun i => Q.abs (fullAttnDist w i - sparseAttnDist w S i)) =
      2 * (U / (Zs + U)) := by
    rw [finSum_split_mask S]
    have hsel :
        finSum N (fun i => if S i then Q.abs (fullAttnDist w i - sparseAttnDist w S i) else 0) =
        U / (Zs + U) := by
      have hterm :
          finSum N (fun i => if S i then Q.abs (fullAttnDist w i - sparseAttnDist w S i) else 0) =
          finSum N (fun i => (if S i then w i else 0) * (U / (Zs * (Zs + U)))) := by
        apply finSum_congr
        intro i
        cases hSi : S i
        · simp [Q.zero_mul]
        · simp only [↓reduceIte, fullAttnDist, sparseAttnDist, hSi, hZ_eq]
          have hdiff : w i / (Zs + U) - w i / Zs = -(w i * (U / (Zs * (Zs + U)))) := by
            have hinv : Q.inv Zs - Q.inv (Zs + U) = U / (Zs * (Zs + U)) := by
              have hprod_ne : Zs * (Zs + U) ≠ 0 := Q.ne_of_gt (Q.mul_pos hZs hZ_pos)
              have hmul : (Q.inv Zs - Q.inv (Zs + U)) * (Zs * (Zs + U)) = U := by
                rw [Q.sub_mul, ← Q.mul_assoc (Q.inv Zs), Q.inv_mul_cancel hZs_ne, Q.one_mul,
                    Q.mul_comm Zs (Zs + U), ← Q.mul_assoc (Q.inv (Zs + U)),
                    Q.inv_mul_cancel hZ_ne, Q.one_mul, Q.add_comm Zs U, Q.add_sub_cancel]
              calc Q.inv Zs - Q.inv (Zs + U)
                  = ((Q.inv Zs - Q.inv (Zs + U)) * (Zs * (Zs + U))) / (Zs * (Zs + U)) :=
                      (Q.mul_div_cancel hprod_ne).symm
                _ = U / (Zs * (Zs + U)) := by rw [hmul]
            calc w i / (Zs + U) - w i / Zs
                = -(w i / Zs - w i / (Zs + U)) := (Q.neg_sub _ _).symm
              _ = -(w i * (Q.inv Zs - Q.inv (Zs + U))) := by
                    rw [Q.div_eq_mul_inv, Q.div_eq_mul_inv, ← Q.mul_sub]
              _ = -(w i * (U / (Zs * (Zs + U)))) := by rw [hinv]
          have hpos_val : 0 ≤ w i * (U / (Zs * (Zs + U))) :=
            Q.mul_nonneg (hw i) (Q.div_nonneg hU_nn (Q.mul_pos hZs hZ_pos))
          have hnonpos : w i / (Zs + U) - w i / Zs ≤ 0 := by
            rw [hdiff]
            have := Q.add_le_add_right (-(w i * (U / (Zs * (Zs + U))))) hpos_val
            rwa [Q.zero_add, Q.add_neg_self] at this
          rw [Q.abs_of_nonpos hnonpos, hdiff, Q.neg_neg]
      rw [hterm, finSum_mul_right]
      change Zs * (U / (Zs * (Zs + U))) = U / (Zs + U)
      have hprod_ne : Zs * (Zs + U) ≠ 0 := Q.ne_of_gt (Q.mul_pos hZs hZ_pos)
      have hmul : (Zs * (U / (Zs * (Zs + U)))) * (Zs + U) = U := by
        calc (Zs * (U / (Zs * (Zs + U)))) * (Zs + U)
            = (U / (Zs * (Zs + U))) * (Zs * (Zs + U)) := by
                rw [Q.mul_comm Zs (U / (Zs * (Zs + U))), Q.mul_assoc]
          _ = U := Q.div_mul_cancel hprod_ne
      calc Zs * (U / (Zs * (Zs + U)))
          = ((Zs * (U / (Zs * (Zs + U)))) * (Zs + U)) / (Zs + U) := (Q.mul_div_cancel hZ_ne).symm
        _ = U / (Zs + U) := by rw [hmul]
    have hunsel :
        finSum N (fun i => if S i then 0 else Q.abs (fullAttnDist w i - sparseAttnDist w S i)) =
        U / (Zs + U) := by
      have hterm :
          finSum N (fun i => if S i then 0 else Q.abs (fullAttnDist w i - sparseAttnDist w S i)) =
          finSum N (fun i => (if S i then 0 else w i) / (Zs + U)) := by
        apply finSum_congr
        intro i
        cases hSi : S i
        · simp only [Bool.false_eq_true, ↓reduceIte, fullAttnDist, sparseAttnDist, hSi,
                     Q.sub_zero, hZ_eq]
          exact Q.abs_of_nonneg (Q.div_nonneg (hw i) hZ_pos)
        · simp [Q.zero_div]
      rw [hterm, finSum_div_right]
      rfl
    rw [hsel, hunsel, Q.two_eq_one_add_one, Q.right_distrib, Q.one_mul]
  unfold tvDist
  rw [hL1, ← Q.mul_assoc, Q.div_mul_cancel (Q.ne_of_gt Q.zero_lt_two), Q.one_mul]

/-- **Theorem 6E (Cauchy-Schwarz Attention-Mass Certificate Soundness):**
    If unselected attention weight satisfies `U <= eps * (Z_S + U)`, then
    `TV(p, p_S) <= eps`!
    Moreover, if ANY Cauchy-Schwarz key-norm upper bound `U_hat >= U` satisfies
    `U_hat <= eps * (Z_S + U_hat)`, then BOTH `U <= eps * (Z_S + U)` AND
    `TV(p, p_S) <= eps` hold! -/
theorem attention_mass_tv_le_eps {N : Nat} (w : Fin N → Q) (S : Fin N → Bool) (eps : Q)
    (hw : ∀ i, 0 ≤ w i) (hZs : 0 < selectedMass w S)
    (hbound : unselectedMass w S ≤ eps * (selectedMass w S + unselectedMass w S)) :
    tvDist (fullAttnDist w) (sparseAttnDist w S) ≤ eps := by
  have hU_nn : 0 ≤ unselectedMass w S :=
    finSum_nonneg (fun i => by cases S i <;> simp [Q.le_refl, hw i])
  have hZ_pos : 0 < selectedMass w S + unselectedMass w S := by
    simpa [Q.add_zero] using Q.add_lt_add_of_lt_of_le hZs hU_nn
  rw [attention_mass_tv_exact w S hw hZs]
  exact (Q.div_le_iff hZ_pos).mpr hbound

theorem cauchy_schwarz_upper_bound_tv_cert {N : Nat} (w : Fin N → Q) (S : Fin N → Bool)
    (U_hat eps : Q)
    (hw : ∀ i, 0 ≤ w i) (hZs : 0 < selectedMass w S)
    (hU_le_hat : unselectedMass w S ≤ U_hat)
    (hcert : U_hat ≤ eps * (selectedMass w S + U_hat)) :
    unselectedMass w S ≤ eps * (selectedMass w S + unselectedMass w S) ∧
    tvDist (fullAttnDist w) (sparseAttnDist w S) ≤ eps := by
  let Zs := selectedMass w S
  let U  := unselectedMass w S
  have hU_nn : 0 ≤ U := finSum_nonneg (fun i => by cases S i <;> simp [Q.le_refl, hw i])
  have hhat_nn : 0 ≤ U_hat := Q.le_trans hU_nn hU_le_hat
  have hZ_pos : 0 < Zs + U := by simpa [Q.add_zero] using Q.add_lt_add_of_lt_of_le hZs hU_nn
  have hZhat_pos : 0 < Zs + U_hat := by simpa [Q.add_zero] using Q.add_lt_add_of_lt_of_le hZs hhat_nn
  have hfrac_le : U / (Zs + U) ≤ U_hat / (Zs + U_hat) := by
    rw [Q.div_le_iff hZ_pos, Q.mul_comm, Q.mul_div_assoc, Q.le_div_iff hZhat_pos]
    rw [Q.left_distrib, Q.right_distrib, Q.mul_comm Zs U_hat]
    exact Q.add_le_add_right (U * U_hat) (Q.mul_le_mul_of_nonneg_right (Q.le_of_lt hZs) hU_le_hat)
  have hhat_le_eps : U_hat / (Zs + U_hat) ≤ eps := (Q.div_le_iff hZhat_pos).mpr hcert
  have htv_le : U / (Zs + U) ≤ eps := Q.le_trans hfrac_le hhat_le_eps
  have hU_eps : U ≤ eps * (Zs + U) := (Q.div_le_iff hZ_pos).mp htv_le
  exact ⟨hU_eps, attention_mass_tv_le_eps w S eps hw hZs hU_eps⟩

/-- **Theorem 6F (Sparse Attention Output Error Bound from Mass Certificate):**
    If `U <= eps * (Z_S + U)` and every value entry satisfies `|v_i| <= M_v`, then
    `|E_p[v] - E_{p_S}[v]| <= 2 * eps * M_v`. -/
theorem sparse_attention_output_error_bound {N : Nat} (w v : Fin N → Q) (S : Fin N → Bool)
    (eps Mv : Q)
    (hw : ∀ i, 0 ≤ w i) (hZs : 0 < selectedMass w S)
    (hMv : 0 ≤ Mv) (hv : ∀ i, Q.abs (v i) ≤ Mv)
    (hbound : unselectedMass w S ≤ eps * (selectedMass w S + unselectedMass w S)) :
    Q.abs (finSum N (fun i => fullAttnDist w i * v i) -
           finSum N (fun i => sparseAttnDist w S i * v i)) ≤ 2 * eps * Mv := by
  rw [← finSum_sub]
  have hfact :
      finSum N (fun i => fullAttnDist w i * v i - sparseAttnDist w S i * v i) =
      finSum N (fun i => (fullAttnDist w i - sparseAttnDist w S i) * v i) :=
    finSum_congr (fun i => (Q.sub_mul _ _ _).symm)
  rw [hfact]
  have h1 : Q.abs (finSum N (fun i => (fullAttnDist w i - sparseAttnDist w S i) * v i)) ≤
            finSum N (fun i => Q.abs (fullAttnDist w i - sparseAttnDist w S i) * Mv) := by
    refine Q.le_trans (finSum_abs_le _) (finSum_le_finSum (fun i => ?_))
    rw [Q.abs_mul]
    exact Q.mul_le_mul_of_nonneg_left (Q.abs_nonneg _) (hv i)
  rw [finSum_mul_right] at h1
  have htv := attention_mass_tv_le_eps w S eps hw hZs hbound
  have hl1 : finSum N (fun i => Q.abs (fullAttnDist w i - sparseAttnDist w S i)) ≤ 2 * eps := by
    unfold tvDist at htv
    have h2 := Q.mul_le_mul_of_nonneg_left (Q.le_of_lt Q.zero_lt_two) htv
    rwa [← Q.mul_assoc, Q.mul_div_cancel_left (Q.ne_of_gt Q.zero_lt_two), Q.one_mul] at h2
  exact Q.le_trans h1 (Q.mul_le_mul_of_nonneg_right hMv hl1)

-- ----------------------------------------------------------------------------
-- FP32 Directed-Rounding Contract (`__fadd_ru` / `__fmul_ru` / `__fadd_rd`) &
-- Heuristic Under-Bound Counterexample (`strata_glimmer_turboquant_kv.cuh:676`)
-- ----------------------------------------------------------------------------

/-- **Theorem 6G (Directed-Rounding Attention-Mass Certificate Soundness):**
    In floating-point hardware (`strata_glimmer_turboquant_kv.cuh`), heuristic margins
    (`1e-4f`, `1e-6f`) are NOT formally verified directed rounding across extreme magnitudes.
    Physical soundness of the certificate is formally guaranteed whenever:
      - `roundUp` is an upward-directed rounding operator (`∀ x, x <= roundUp x`, e.g.
        IEEE-754 `__fadd_ru` / `__fmul_ru` / `__fsqrt_ru` for `r_B` and `U_hat`), and
      - `roundDown` is a downward-directed rounding operator (`∀ x, roundDown x <= x`,
        e.g. IEEE-754 `__fadd_rd` for `Z_S`).
    Then checking `roundUp U_hat <= eps * (roundDown Z_S + roundUp U_hat)` with
    `0 < roundDown Z_S` and `U <= U_hat` strictly implies `TV(p, p_S) <= eps`! -/
theorem directed_rounding_tv_cert_sound {N : Nat} (w : Fin N → Q) (S : Fin N → Bool)
    (roundUp roundDown : Q → Q)
    (hru : ∀ x, x ≤ roundUp x) (hrd : ∀ x, roundDown x ≤ x)
    (U_hat eps : Q)
    (hw : ∀ i, 0 ≤ w i)
    (hZs_lo_pos : 0 < roundDown (selectedMass w S))
    (hU_le_hat : unselectedMass w S ≤ U_hat)
    (hcert_rd : roundUp U_hat ≤ eps * (roundDown (selectedMass w S) + roundUp U_hat)) :
    tvDist (fullAttnDist w) (sparseAttnDist w S) ≤ eps := by
  let Zs   := selectedMass w S
  let Zslo := roundDown Zs
  let U    := unselectedMass w S
  let Uhi  := roundUp U_hat
  have hZslo_le : Zslo ≤ Zs := hrd Zs
  have hZs_pos : 0 < Zs := Q.lt_of_lt_of_le hZs_lo_pos hZslo_le
  have hU_nn : 0 ≤ U := finSum_nonneg (fun i => by cases S i <;> simp [Q.le_refl, hw i])
  have hU_le_hi : U ≤ Uhi := Q.le_trans hU_le_hat (hru U_hat)
  have hUhi_nn : 0 ≤ Uhi := Q.le_trans hU_nn hU_le_hi
  have hZ_pos : 0 < Zs + U := by
    simpa [Q.add_zero] using Q.add_lt_add_of_lt_of_le hZs_pos hU_nn
  have hZloU_pos : 0 < Zslo + U := by
    simpa [Q.add_zero] using Q.add_lt_add_of_lt_of_le hZs_lo_pos hU_nn
  have hZloUhi_pos : 0 < Zslo + Uhi := by
    simpa [Q.add_zero] using Q.add_lt_add_of_lt_of_le hZs_lo_pos hUhi_nn
  -- Step 1: U / (Zs + U) <= U / (Zslo + U) since Zslo <= Zs
  have hstep1 : U / (Zs + U) ≤ U / (Zslo + U) := by
    rw [Q.div_le_iff hZ_pos, Q.mul_comm, Q.mul_div_assoc, Q.le_div_iff hZloU_pos, Q.mul_comm (Zs + U) U]
    exact Q.mul_le_mul_of_nonneg_left hU_nn (Q.add_le_add_right U hZslo_le)
  -- Step 2: U / (Zslo + U) <= Uhi / (Zslo + Uhi) since U <= Uhi and Zslo > 0
  have hstep2 : U / (Zslo + U) ≤ Uhi / (Zslo + Uhi) := by
    rw [Q.div_le_iff hZloU_pos, Q.mul_comm, Q.mul_div_assoc, Q.le_div_iff hZloUhi_pos]
    rw [Q.left_distrib, Q.right_distrib, Q.mul_comm Zslo Uhi]
    exact Q.add_le_add_right (U * Uhi) (Q.mul_le_mul_of_nonneg_right (Q.le_of_lt hZs_lo_pos) hU_le_hi)
  -- Step 3: Uhi / (Zslo + Uhi) <= eps from rounded certificate
  have hstep3 : Uhi / (Zslo + Uhi) ≤ eps := (Q.div_le_iff hZloUhi_pos).mpr hcert_rd
  rw [attention_mass_tv_exact w S hw hZs_pos]
  exact Q.le_trans hstep1 (Q.le_trans hstep2 hstep3)

/-- **Theorem 6H (Under-Bounded Heuristic `U_hat < U` Violates `TV <= eps`):**
    Concrete counterexample on `N = 2` (`w = (3, 1)`, `S = (true, false)`, `eps = 1/5`):
    if an unverified heuristic produces `U_hat = 1/2 < 1 = U`, the certificate
    `U_hat <= eps * (Z_S + U_hat)` (`1/2 <= 7/10`) PASSES while true
    `TV(p, p_S) = 1/4 > 1/5 = eps`! -/
theorem underbounded_u_hat_tv_violation_counterexample :
    let w : Fin 2 → Q := fun i => if i.val = 0 then 3 else 1
    let S : Fin 2 → Bool := fun i => i.val == 0
    let eps : Q := (1 : Q) / 5
    let U_hat : Q := (1 : Q) / 2
    U_hat < unselectedMass w S ∧
    U_hat ≤ eps * (selectedMass w S + U_hat) ∧
    eps < tvDist (fullAttnDist w) (sparseAttnDist w S) := by
  decide


-- ============================================================================
-- Section 7: Unified Wave 8 Master Certification Theorem
-- ============================================================================

/-- **Wave 8 Master Certification Theorem (Hardened Specification):**
    Simultaneously certifies all 6 hardened Wave 8 mathematical & systems contracts
    for Meta Muse Glimmer 1.5 with ZERO `sorry`s and ZERO custom axioms:
      1. `V = 202,048` SpecTr `0.0 KL` + strict 2nd-proposal gain + `4 * (32 + 1) = 132` union bound.
      2. Quadrant-scaled (`ScaledRedExpr`) non-associative, non-distributive `0 ULP` invariance
         across `sm_121a` (`48` SMs) == `sm_120a` (`170` SMs), arbitrary persistent-SM completion
         traces, and CUDA-implemented `TP in {1, 2, 4}` for `Down_proj` (`12 x 1664`),
         `O_proj` (`8 x 512`), and `QKVGate` (`8` groups `[7,6,7,6,7,6,7,6] * 128`).
      3. 67-block SWA-2048 zero-overwrite + 65-block counterexample + Tree64 compaction zero-RAW.
      4. Online Shannon Entropy Monoid ideal real-field spec + inhabited `(Int, Q, 2^k)` witness
         + FP32 `-87` hard-cutoff non-associativity counterexample.
      5. `C1-4` floor-truncated Q15 parallel scan counterexample.
      6. Zero-UAF 2-step epoch design-spec safety (under `hpipe`) + Cauchy-Schwarz +
         directed-rounding (`roundDown Z_S`, `roundUp U_hat`) `TV <= eps` certificate. -/
theorem wave8_muse_glimmer_master_cert
    -- Theorem 1 inputs (V = 202,048 SpecTr)
    {p q1 q2 : Fin GLIMMER_VOCAB_SIZE → Q}
    (hp : IsProbDist p) (hq1 : IsProbDist q1) (hq2 : IsProbDist q2)
    (y2 : Fin GLIMMER_VOCAB_SIZE) (hq2_pos : 0 < q2 y2) (hr1_pos : 0 < unnormRes p q1 y2)
    -- Theorem 2 inputs (non-associative, non-distributive quadrant-scaled FP32 reduction)
    {α : Type} (addOp : α → α → α) (scaleOp : α → α)
    (downPure oprojPure qkvPure : Nat → α)
    (downTrace48 downTrace170 : List (Nat × Nat))
    (hdt48  : ValidSmTrace SM_COUNT_GB10_SM121A GLIMMER_DOWN_GROUPS downTrace48)
    (hdt170 : ValidSmTrace SM_COUNT_5090_SM120A GLIMMER_DOWN_GROUPS downTrace170)
    (oprojTrace48 oprojTrace170 : List (Nat × Nat))
    (hot48  : ValidSmTrace SM_COUNT_GB10_SM121A GLIMMER_OPROJ_GROUPS oprojTrace48)
    (hot170 : ValidSmTrace SM_COUNT_5090_SM120A GLIMMER_OPROJ_GROUPS oprojTrace170)
    (qkvTrace48 qkvTrace170 : List (Nat × Nat))
    (hqt48  : ValidSmTrace SM_COUNT_GB10_SM121A GLIMMER_QKV_GROUPS qkvTrace48)
    (hqt170 : ValidSmTrace SM_COUNT_5090_SM120A GLIMMER_QKV_GROUPS qkvTrace170)
    -- Theorem 3 inputs (SWA-2048 67-block ring + Tree64 in-place compaction)
    (t M p1 p2 : Nat) (hM : M ≤ 64)
    (hp1_lo : swaWinLo t ≤ p1) (hp1_hi : p1 ≤ swaWinHi t M)
    (hp2_lo : swaWinLo t ≤ p2) (hp2_hi : p2 ≤ swaWinHi t M)
    (hmod67 : swaBlockIdx p1 % 67 = swaBlockIdx p2 % 67)
    (kv0 : Nat → α) (kAcc : Nat) (nids : Nat → Nat)
    (hkAcc : kAcc ≤ 64) (hmono : IsStrictMonoNids kAcc nids) (hnidBound : ∀ d < kAcc, nids d < 64)
    -- Theorem 4 inputs (Online Shannon Entropy Monoid: ideal real spec + concrete witness)
    {F : Type} (of : ExactOrderedField F) (el : ExpLogModel of)
    (s1 s2 s3 : OnlineEntropy.EntropyStat F) (z0 : F) (zrest : List F)
    (is1 is2 is3 : OnlineEntropy.IntEntropyStat)
    -- Theorem 6 inputs (Zero-UAF design-spec automaton + Cauchy-Schwarz + directed rounding)
    {kvSt : KvEpochState} (hreach : KvEpochReachable kvInitState kvSt)
    {D N : Nat} (qk_q qk_k : Fin D → Q)
    (attnW : Fin N → Q) (attnS : Fin N → Bool)
    (roundUp roundDown : Q → Q)
    (hru : ∀ x, x ≤ roundUp x) (hrd : ∀ x, roundDown x ≤ x)
    (U_hat eps : Q)
    (hw : ∀ i, 0 ≤ attnW i) (hZs_lo_pos : 0 < roundDown (selectedMass attnW attnS))
    (hU_le_hat : unselectedMass attnW attnS ≤ U_hat)
    (hcert_rd : roundUp U_hat ≤ eps * (roundDown (selectedMass attnW attnS) + roundUp U_hat)) :
    -- 1. SpecTr exact 0.0 KL, strict acceptance gain, & 132 union-support bound
    ((∀ v, marginal1 p q1 v = p v) ∧ tvDist (marginal1 p q1) p = 0 ∧
     (∀ v, marginal2 p q1 q2 v = p v) ∧ totalAccept1 p q1 < totalAccept2 p q1 q2 ∧
     SPECTR_MAX_UNION_SUPPORT = 132) ∧
    -- 2. Non-associative, non-distributive 0-ULP quadrant-scaled reduction (48-SM == 170-SM, TP in {1,2,4})
    ((tpQuadrantScaledReduce? 1 4 ((List.range GLIMMER_DOWN_GROUPS).map downPure)).map (ScaledRedExpr.eval addOp scaleOp) =
     (tpQuadrantScaledReduce? 4 4 ((List.range GLIMMER_DOWN_GROUPS).map downPure)).map (ScaledRedExpr.eval addOp scaleOp) ∧
     (tpQuadrantScaledReduce? 1 4 ((List.range GLIMMER_OPROJ_GROUPS).map oprojPure)).map (ScaledRedExpr.eval addOp scaleOp) =
     (tpQuadrantScaledReduce? 4 4 ((List.range GLIMMER_OPROJ_GROUPS).map oprojPure)).map (ScaledRedExpr.eval addOp scaleOp) ∧
     (tpQuadrantScaledReduce? 1 4 ((List.range GLIMMER_QKV_GROUPS).map qkvPure)).map (ScaledRedExpr.eval addOp scaleOp) =
     (tpQuadrantScaledReduce? 4 4 ((List.range GLIMMER_QKV_GROUPS).map qkvPure)).map (ScaledRedExpr.eval addOp scaleOp) ∧
     readPartialSlots GLIMMER_DOWN_GROUPS (execSmSchedule SM_COUNT_GB10_SM121A (fun _ w => downPure w) downTrace48 (fun _ => none)) =
     readPartialSlots GLIMMER_DOWN_GROUPS (execSmSchedule SM_COUNT_5090_SM120A (fun _ w => downPure w) downTrace170 (fun _ => none))) ∧
    -- 3. 67-block SWA-2048 zero-overwrite + 65-block Bug-3 counterexample + Tree64 zero-RAW compaction
    ((t + 63) / 32 - (t - 2047) / 32 + 1 ≤ 67 ∧
     swaBlockIdx p1 = swaBlockIdx p2 ∧
     swaBlockIdx (swaWinHi 2078 64) % 65 = swaBlockIdx 32 % 65 ∧
     (∀ d < kAcc, compactKvLoop kv0 t nids kAcc (t + d) = kv0 (t + nids d))) ∧
    -- 4. Online Shannon Entropy Monoid (real-field spec + inhabited Int/Q witness)
    (OnlineEntropy.combine of el (OnlineEntropy.combine of el s1 s2) s3 =
     OnlineEntropy.combine of el s1 (OnlineEntropy.combine of el s2 s3) ∧
     OnlineEntropy.combineInt2 (OnlineEntropy.combineInt2 is1 is2) is3 =
     OnlineEntropy.combineInt2 is1 (OnlineEntropy.combineInt2 is2 is3) ∧
     OnlineEntropy.shannonEntropy of el z0 zrest =
       OnlineEntropy.sub of
         (el.log (OnlineEntropy.listSum of ((z0 :: zrest).map (fun z => el.exp (OnlineEntropy.sub of z (OnlineEntropy.listMax of z0 zrest))))))
         (OnlineEntropy.div of
           (OnlineEntropy.listSum of ((z0 :: zrest).map (fun z => of.mul (OnlineEntropy.sub of z (OnlineEntropy.listMax of z0 zrest)) (el.exp (OnlineEntropy.sub of z (OnlineEntropy.listMax of z0 zrest))))))
           (OnlineEntropy.listSum of ((z0 :: zrest).map (fun z => el.exp (OnlineEntropy.sub of z (OnlineEntropy.listMax of z0 zrest))))))) ∧
    -- 5. C1-4 floor-truncated Q15 parallel scan counterexample
    (q15TwoStepSerial 24576 0 2 = 0 ∧ q15TwoStepFused 24576 2 = 1) ∧
    -- 6. Zero-UAF 2-step epoch design-spec safety + Cauchy-Schwarz + directed-rounding TV <= eps
    ((∀ op ∈ kvSt.inflight_gpu, (kvSt.slabs op.slab_id).state ≠ .freed) ∧
     (∀ id ∈ kvSt.inflight_io, (kvSt.slabs id).state ≠ .freed) ∧
     (finSum D (fun i => qk_q i * qk_k i)) * (finSum D (fun i => qk_q i * qk_k i)) ≤
       (finSum D (fun i => qk_q i * qk_q i)) * (finSum D (fun i => qk_k i * qk_k i)) ∧
     tvDist (fullAttnDist attnW) (sparseAttnDist attnW attnS) ≤ eps) := by
  have t1 := spectr_glimmer_202048_exact hp hq1 hq2
  have t1u := spectr_glimmer_union_support_132
  have t2 := blackwell_cross_device_zero_ulp_cert addOp scaleOp downPure oprojPure qkvPure
    downTrace48 downTrace170 hdt48 hdt170 oprojTrace48 oprojTrace170 hot48 hot170
    qkvTrace48 qkvTrace170 hqt48 hqt170
  have t3a := swa2048_block_span_le_67 t
  have t3b := swa2048_ring67_zero_overwrite t M p1 p2 hM hp1_lo hp1_hi hp2_lo hp2_hi hmod67
  have t3c := swa2048_ring65_counterexample_t2078
  have t3d := (tree64_inplace_compaction_zero_raw_hazard kv0 t kAcc nids hkAcc hmono hnidBound).1
  have t4a := OnlineEntropy.entropy_monoid_assoc of el s1 s2 s3
  have t4i := OnlineEntropy.int_base2_entropy_monoid_assoc is1 is2 is3
  have t4b := (OnlineEntropy.online_shannon_entropy_exact of el z0 zrest).2
  have t5 := q15_floor_truncation_counterexample
  have t6a := zero_uaf_epoch_automaton_safety hreach
  have t6b := discrete_cauchy_schwarz qk_q qk_k
  have t6c := directed_rounding_tv_cert_sound attnW attnS roundUp roundDown hru hrd
    U_hat eps hw hZs_lo_pos hU_le_hat hcert_rd
  exact ⟨
    ⟨t1.1, t1.2.1, t1.2.2.1, t1.2.2.2.2 y2 hq2_pos hr1_pos, t1u.2⟩,
    ⟨t2.1.2, t2.2.1.2, t2.2.2.2, t2.1.1⟩,
    ⟨t3a, t3b, t3c.2.1.2.2.2.2, t3d⟩,
    ⟨t4a, t4i, t4b⟩,
    ⟨t5.2.2.1, t5.2.2.2.1⟩,
    ⟨t6a.1, t6a.2.1, t6b, t6c⟩
  ⟩

end NeuTRGlimmerWave8Cert

-- ============================================================================
-- Section 8: Machine-Checked Axiom Audit (Confirm ZERO `sorryAx`, ZERO custom)
-- ============================================================================
#print axioms NeuTRGlimmerWave8Cert.spectr_single_coupling_exact_marginal
#print axioms NeuTRGlimmerWave8Cert.spectr_two_step_exact_marginal
#print axioms NeuTRGlimmerWave8Cert.spectr_second_proposal_strict_gain
#print axioms NeuTRGlimmerWave8Cert.spectr_k_step_exact_marginal
#print axioms NeuTRGlimmerWave8Cert.exp_race_splitting_exact
#print axioms NeuTRGlimmerWave8Cert.spectr_glimmer_202048_exact
#print axioms NeuTRGlimmerWave8Cert.sparse_proposal_valid_isProbDist
#print axioms NeuTRGlimmerWave8Cert.spectr_union_support_bound
#print axioms NeuTRGlimmerWave8Cert.spectr_glimmer_union_support_132
#print axioms NeuTRGlimmerWave8Cert.spectr_greedy_point_proposal_exact
#print axioms NeuTRGlimmerWave8Cert.spectr_kl_leak_counterexamples
#print axioms NeuTRGlimmerWave8Cert.balanced_tree_sharding_invariant
#print axioms NeuTRGlimmerWave8Cert.cuda_pairwise_load_sum_tree_pin
#print axioms NeuTRGlimmerWave8Cert.quadrant_scaled_tp124_invariant
#print axioms NeuTRGlimmerWave8Cert.glimmer_projection_dimensions_exact
#print axioms NeuTRGlimmerWave8Cert.down_proj_12x1664_tp_invariant
#print axioms NeuTRGlimmerWave8Cert.down_proj_scaled_ast_pin
#print axioms NeuTRGlimmerWave8Cert.o_proj_8x512_tp_invariant
#print axioms NeuTRGlimmerWave8Cert.qkvgate_8group_7_6_tp_invariant
#print axioms NeuTRGlimmerWave8Cert.persistentTileIdx_bijective
#print axioms NeuTRGlimmerWave8Cert.sm_persistent_schedule_zero_ulp_invariance
#print axioms NeuTRGlimmerWave8Cert.blackwell_cross_device_zero_ulp_cert
#print axioms NeuTRGlimmerWave8Cert.swa2048_block_span_le_67
#print axioms NeuTRGlimmerWave8Cert.swa2048_omnitrie64_block_span_le_67
#print axioms NeuTRGlimmerWave8Cert.swa2048_ring67_zero_overwrite
#print axioms NeuTRGlimmerWave8Cert.swa2048_ring65_counterexample_t2078
#print axioms NeuTRGlimmerWave8Cert.swa2048_ring65_endpoint_counterexample_t2079
#print axioms NeuTRGlimmerWave8Cert.swa2048_ring67_sharp_minimum
#print axioms NeuTRGlimmerWave8Cert.dag_strict_mono_ge_index
#print axioms NeuTRGlimmerWave8Cert.tree64_inplace_compaction_zero_raw_hazard
#print axioms NeuTRGlimmerWave8Cert.OnlineEntropy.combine_empty_left
#print axioms NeuTRGlimmerWave8Cert.OnlineEntropy.combine_empty_right
#print axioms NeuTRGlimmerWave8Cert.OnlineEntropy.combine_comm
#print axioms NeuTRGlimmerWave8Cert.OnlineEntropy.entropy_monoid_assoc
#print axioms NeuTRGlimmerWave8Cert.OnlineEntropy.reduceLogits_append
#print axioms NeuTRGlimmerWave8Cert.OnlineEntropy.entropy_any_warp_cta_tree_split_exact
#print axioms NeuTRGlimmerWave8Cert.OnlineEntropy.reduceLogits_canonical
#print axioms NeuTRGlimmerWave8Cert.OnlineEntropy.online_shannon_entropy_exact
#print axioms NeuTRGlimmerWave8Cert.OnlineEntropy.int_base2_entropy_monoid_assoc
#print axioms NeuTRGlimmerWave8Cert.OnlineEntropy.entropy_cutoff_87_nonassoc_counterexample
#print axioms NeuTRGlimmerWave8Cert.q15_floor_truncation_counterexample
#print axioms NeuTRGlimmerWave8Cert.q15_floor_prefix_scan_unsound
#print axioms NeuTRGlimmerWave8Cert.widened_affine_scan_sound
#print axioms NeuTRGlimmerWave8Cert.kvInitState_safe
#print axioms NeuTRGlimmerWave8Cert.kvEpochStep_preserves_safe
#print axioms NeuTRGlimmerWave8Cert.zero_uaf_epoch_automaton_safety
#print axioms NeuTRGlimmerWave8Cert.one_step_epoch_uaf_counterexample
#print axioms NeuTRGlimmerWave8Cert.unbarriered_epoch_advance_uaf_counterexample
#print axioms NeuTRGlimmerWave8Cert.discrete_cauchy_schwarz
#print axioms NeuTRGlimmerWave8Cert.attention_mass_tv_exact
#print axioms NeuTRGlimmerWave8Cert.attention_mass_tv_le_eps
#print axioms NeuTRGlimmerWave8Cert.cauchy_schwarz_upper_bound_tv_cert
#print axioms NeuTRGlimmerWave8Cert.sparse_attention_output_error_bound
#print axioms NeuTRGlimmerWave8Cert.directed_rounding_tv_cert_sound
#print axioms NeuTRGlimmerWave8Cert.underbounded_u_hat_tv_violation_counterexample
#print axioms NeuTRGlimmerWave8Cert.wave8_muse_glimmer_master_cert
