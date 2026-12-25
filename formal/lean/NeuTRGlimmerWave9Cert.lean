/-
  SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

  NeuTRGlimmerWave9Cert.lean -- Wave 9 Formal Specification & Certification Module
  for Meta Muse Glimmer 1.5

  Scope:
    - Verifies abstract mathematical and state-machine specifications corresponding
      to Wave 9 algorithms (not verified CUDA compilation or binary extraction).

  Properties:
    - Pure Lean 4.35.0 core stdlib (`Init` only; ZERO Mathlib dependency)
    - ZERO `sorry`s, ZERO custom axioms, ZERO warnings (`-DwarningAsError=true`)
    - Machine-checks ALL 4 Wave 9 formal theorems plus a unified Wave 9 master
      certification theorem:
        1. Theorem 1 -- `OmniTrie64` Exact `0.000000 KL` Speculative Equivalence
           & `M = 16 -> M = 64` Expected-Prefix Dominance:
           64-node acyclic DAG tree verifier (`Fin 64`, strict topological acyclicity
           `parent i < i`, hardware `Bitmask64` ancestor bitmask equivalence and lower-
           triangular zero-causal-leak proof), exact greedy & exact multi-step coupling
           sequence equivalence to autoregressive decoding (`TV = 0`, `0.000000 KL`),
           and monotone (and strict, when new nodes have positive reach probability)
           expected accepted prefix dominance `E[acc(T_64)] >= E[acc(T_16)]` for any
           `T_16 <= T_64` (plus pointwise greedy dominance on tries).
        2. Theorem 2 -- `GraphedWarpPda-DFlashFusion` Constrained Soundness &
           `0.000000 KL` Conditional Parity:
           deterministic bounded-stack PDA verifier (`DetPda`), forced-splice theorem
           proving that whenever `|Valid(s)| == 1` (`Valid(s) = {t*}`), splicing `t*`
           without sampling produces the exact conditional distribution
           `P(x | x in L(PDA))` (`TV = 0`, `0.000000 KL`) matching full masked target
           decoding; exact coupling parity + strict grammar soundness of masked DFlash
           drafts; multi-step mixed `[forced + grammar-validated DFlash]` conditional
           parity, per-token validity `t_m in Valid(s_m)`, and fail-closed halt on
           `Valid(s_m) == empty`; plus a counterexample proving `|Valid(s)| >= 2`
           splicing breaks `0.000000 KL`.
        3. Theorem 3 -- `B = 64` Preemptive `512`-Tok Chunked-Prefill Bounded TTFT &
           Starvation-Freedom:
           64-slot (`Fin 64`) hybrid chunked-prefill / decode scheduler capping every
           tick at `<= C` (`512`) prefill tokens, prioritizing short interactive
           arrivals (`len <= C`) with aging bound `A >= 1` and round-robin background
           fairness; machine-checks BOTH (a) interactive TTFT upper bound
           (`<= 1` background chunk + `1` decode tick) completely independent of
           background long-prefill length `L` (e.g., `L = 128K = 131,072`), AND
           (b) strict starvation-freedom under arbitrary adversarial short arrivals
           (every long prefill completes in `<= ceil(L / C)` chunks and bounded ticks
           `<= 64 * (A + 1) * ceil(L / C)`), plus an unaged starvation counterexample.
        4. Theorem 4 -- Bijective `22-bit` (`2.875 bpw`) `E_8` Spherical Shell
           Injectivity & `:8085` Isolation Firewall:
           exact bitrate `22/8 + 16/128 = 23/8 = 2.875 bpw`, exact Conway-Sloane `E_8`
           theta-series shell count (`3,721,681 <= 2^22` for `||y||^2 <= 30`, tight
           against `4,845,121 > 2^22` at `||y||^2 <= 32`), general `22-bit` rank-
           bijective codec zero round-trip error (`decode (encode x) = some x`), strict
           injectivity, multi-vector `22-bit` bitstream pack/unpack invertibility,
           constructive `List.Nodup` shell codec inhabitation, AND fail-closed `:8085`
           tier firewall rejecting ANY checkpoint with `lossless_zero_kl_eligible = false`
           or `tier = superluminal_only` (even under spoofed port allowlists).
-/

namespace NeuTRGlimmerWave9Cert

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


/-- Point-mass distribution centered at token `y`. -/
def pointDist {V : Nat} (y : Fin V) : Fin V → Q :=
  fun v => if v = y then 1 else 0

theorem pointDist_isProbDist {V : Nat} (y : Fin V) : IsProbDist (pointDist y) := by
  refine ⟨fun v => ?_, finSum_pointMass y 1⟩
  unfold pointDist
  split
  · exact Q.le_of_lt Q.zero_lt_one
  · exact Q.le_refl 0

/-- Exact rational sum over a `List`. -/
def listSumQ {α : Type} (f : α → Q) : List α → Q
  | []      => 0
  | x :: xs => f x + listSumQ f xs

theorem listSumQ_nil {α : Type} (f : α → Q) : listSumQ f [] = 0 := rfl

theorem listSumQ_cons {α : Type} (f : α → Q) (x : α) (xs : List α) :
    listSumQ f (x :: xs) = f x + listSumQ f xs := rfl

theorem listSumQ_append {α : Type} (f : α → Q) (xs ys : List α) :
    listSumQ f (xs ++ ys) = listSumQ f xs + listSumQ f ys := by
  induction xs with
  | nil => simp [listSumQ, Q.zero_add]
  | cons x rest ih =>
      simp only [List.cons_append, listSumQ, ih, Q.add_assoc]

theorem listSumQ_congr {α : Type} {f g : α → Q} :
    ∀ {xs : List α}, (∀ x ∈ xs, f x = g x) → listSumQ f xs = listSumQ g xs
  | [], _ => rfl
  | x :: xs, h => by
      simp only [listSumQ]
      rw [h x (List.Mem.head xs), listSumQ_congr (fun y hy => h y (List.Mem.tail x hy))]

theorem listSumQ_zero {α : Type} (xs : List α) : listSumQ (fun _ : α => (0 : Q)) xs = 0 := by
  induction xs with
  | nil => rfl
  | cons _ rest ih => simp [listSumQ, ih, Q.zero_add]

theorem listSumQ_add {α : Type} (f g : α → Q) (xs : List α) :
    listSumQ (fun x => f x + g x) xs = listSumQ f xs + listSumQ g xs := by
  induction xs with
  | nil => simp [listSumQ, Q.add_zero]
  | cons x rest ih =>
      simp only [listSumQ, ih]
      calc f x + g x + (listSumQ f rest + listSumQ g rest)
          = (f x + listSumQ f rest) + (g x + listSumQ g rest) := by
              rw [Q.add_assoc, ← Q.add_assoc (g x), Q.add_comm (g x) (listSumQ f rest),
                  Q.add_assoc, ← Q.add_assoc]

theorem listSumQ_mul_left {α : Type} (c : Q) (f : α → Q) (xs : List α) :
    listSumQ (fun x => c * f x) xs = c * listSumQ f xs := by
  induction xs with
  | nil => simp [listSumQ, Q.mul_zero]
  | cons x rest ih => simp only [listSumQ, ih, Q.left_distrib]

theorem listSumQ_mul_right {α : Type} (f : α → Q) (c : Q) (xs : List α) :
    listSumQ (fun x => f x * c) xs = listSumQ f xs * c := by
  induction xs with
  | nil => simp [listSumQ, Q.zero_mul]
  | cons x rest ih => simp only [listSumQ, ih, Q.right_distrib]

theorem listSumQ_nonneg {α : Type} {f : α → Q} {xs : List α}
    (h : ∀ x ∈ xs, 0 ≤ f x) : 0 ≤ listSumQ f xs := by
  induction xs with
  | nil => exact Q.le_refl 0
  | cons x rest ih =>
      simp only [listSumQ]
      have h1 := h x (List.Mem.head rest)
      have h2 := ih (fun y hy => h y (List.Mem.tail x hy))
      simpa [Q.add_zero] using Q.add_le_add h1 h2

theorem finSum_eq_listSumQ_finRange {n : Nat} (f : Fin n → Q) :
    finSum n f = listSumQ f (List.finRange n) := by
  induction n with
  | zero => rfl
  | succ n ih =>
      -- We prove via `finList` helper if needed; keep clean direct induction!
      rw [List.finRange_succ_last, listSumQ_append, listSumQ_cons, listSumQ_nil, Q.add_zero]
      simp only [finSum]
      congr 1
      rw [ih (fun i => f i.castSucc)]
      have hmap : ∀ (l : List (Fin n)), listSumQ f (l.map Fin.castSucc) = listSumQ (fun i => f i.castSucc) l := by
        intro l
        induction l with
        | nil => rfl
        | cons a as ihl => simp [listSumQ, ihl]
      rw [hmap]

theorem finSum_le_of_mask_imp {n : Nat} {m1 m2 : Fin n → Bool} {f : Fin n → Q}
    (hnn : ∀ i, 0 ≤ f i)
    (hsub : ∀ i, m1 i = true → m2 i = true) :
    finSum n (fun i => if m1 i then f i else 0) ≤
    finSum n (fun i => if m2 i then f i else 0) := by
  apply finSum_le_finSum
  intro i
  cases h1 : m1 i with
  | false =>
      cases h2 : m2 i with
      | false => exact Q.le_refl 0
      | true => exact hnn i
  | true =>
      have h2 := hsub i h1
      simp [h2, Q.le_refl]

theorem finSum_lt_of_mask_strict {n : Nat} {m1 m2 : Fin n → Bool} {f : Fin n → Q}
    (hnn : ∀ i, 0 ≤ f i)
    (hsub : ∀ i, m1 i = true → m2 i = true)
    (k : Fin n) (hk1 : m1 k = false) (hk2 : m2 k = true) (hfk : 0 < f k) :
    finSum n (fun i => if m1 i then f i else 0) <
    finSum n (fun i => if m2 i then f i else 0) := by
  have hdiff :
      finSum n (fun i => if m2 i then f i else 0) -
      finSum n (fun i => if m1 i then f i else 0) =
      finSum n (fun i => if m2 i = true && m1 i = false then f i else 0) := by
    rw [← finSum_sub]
    apply finSum_congr
    intro i
    cases h1 : m1 i with
    | false =>
        cases h2 : m2 i with
        | false => simp [Q.sub_self]
        | true => simp [Q.sub_zero]
    | true =>
        have h2 := hsub i h1
        simp [h2, Q.sub_self]
  have hpos_diff : 0 < finSum n (fun i => if m2 i = true && m1 i = false then f i else 0) := by
    refine finSum_pos_of_nonneg_of_pos (fun i => ?_) k ?_
    · split
      · exact hnn i
      · exact Q.le_refl 0
    · simp [hk1, hk2, hfk]
  rw [← hdiff] at hpos_diff
  exact Q.sub_pos_iff.mp hpos_diff

theorem natStrongInd (P : Nat → Prop) (hstep : ∀ n, (∀ m, m < n → P m) → P n) : ∀ n, P n := by
  have hall : ∀ n m, m < n → P m := by
    intro n
    induction n with
    | zero => intro _ hm; omega
    | succ k ih =>
        intro m hm
        by_cases hlt : m < k
        · exact ih m hlt
        · have heq : m = k := by omega
          subst heq
          exact hstep m (fun j hj => ih j hj)
  intro n
  exact hall (n + 1) n (Nat.lt_succ_self n)

theorem Q_ofNat_div_eq (a b c d : Nat) (hb : b ≠ 0) (hd : d ≠ 0)
    (h : a * d = c * b) : (Q.ofNat a) / (Q.ofNat b) = (Q.ofNat c) / (Q.ofNat d) := by
  have hb_ne : Q.ofNat b ≠ 0 := by
    intro h0
    have hraw : RawRat.eqv (RawRat.ofNat b) (RawRat.ofNat 0) := Quotient.exact h0
    simp only [RawRat.eqv, RawRat.ofNat, RawRat.ofInt] at hraw
    omega
  have hd_ne : Q.ofNat d ≠ 0 := by
    intro h0
    have hraw : RawRat.eqv (RawRat.ofNat d) (RawRat.ofNat 0) := Quotient.exact h0
    simp only [RawRat.eqv, RawRat.ofNat, RawRat.ofInt] at hraw
    omega
  have hbd : Q.ofNat a * Q.ofNat d = Q.ofNat c * Q.ofNat b := by
    apply Quotient.sound
    show RawRat.eqv (RawRat.mul (RawRat.ofNat a) (RawRat.ofNat d))
                    (RawRat.mul (RawRat.ofNat c) (RawRat.ofNat b))
    simp only [RawRat.eqv, RawRat.mul, RawRat.ofNat, RawRat.ofInt]
    have hcast : ((a * d : Nat) : Int) = ((c * b : Nat) : Int) := congrArg Int.ofNat h
    simpa [Int.natCast_mul] using hcast
  calc (Q.ofNat a) / (Q.ofNat b)
      = ((Q.ofNat a) / (Q.ofNat b)) * (Q.ofNat d / Q.ofNat d) := by
          rw [Q.div_self hd_ne, Q.mul_one]
    _ = ((Q.ofNat a * Q.ofNat d) / Q.ofNat b) / Q.ofNat d := by
          simp only [Q.div_eq_mul_inv]
          rw [Q.mul_assoc, ← Q.mul_assoc (Q.inv (Q.ofNat b)) (Q.ofNat d),
              Q.mul_comm (Q.inv (Q.ofNat b)) (Q.ofNat d),
              Q.mul_assoc, ← Q.mul_assoc (Q.ofNat a), ← Q.mul_assoc]
    _ = ((Q.ofNat c * Q.ofNat b) / Q.ofNat b) / Q.ofNat d := by rw [hbd]
    _ = Q.ofNat c / Q.ofNat d := by rw [Q.mul_div_cancel hb_ne]

attribute [irreducible] Q.le
-- ============================================================================
-- Section 1: Theorem 1 -- `OmniTrie64` Exact `0.000000 KL` Speculative
--            Equivalence & `M = 16 -> M = 64` Expected-Prefix Dominance
-- ============================================================================

/-- Maximum tree verification width for `OmniTrie-64`. -/
def OMNITRIE_MAX_NODES : Nat := 64

/-- Baseline Wave 5-7 speculative tree width (`M = 16`). -/
def TREE16_MAX_NODES : Nat := 16

/-- Canonical root index (`0`) of a 64-node speculative tree. -/
def root64 : Fin 64 := ⟨0, by decide⟩

/-- Hardware 64-bit ancestor bitmask (`uint64_t ancestor_mask[64]` in SMEM). -/
abbrev Bitmask64 := UInt64

/-- Hardware bit test `((mask >>> j) &&& 1ULL) == 1ULL`. -/
def bitmaskHas (m : Bitmask64) (j : Fin 64) : Bool :=
  ((m >>> j.val.toUInt64) &&& (1 : UInt64)) == (1 : UInt64)

theorem bitmaskHas_eq_getLsbD (m : Bitmask64) (j : Fin 64) :
    bitmaskHas m j = m.toBitVec.getLsbD j.val := by
  unfold bitmaskHas
  have h1 : ((m >>> j.val.toUInt64) &&& (1 : UInt64)).toBitVec =
            (m.toBitVec >>> j.val) &&& (1 : BitVec 64) := by
    rw [UInt64.toBitVec_and, UInt64.toBitVec_shiftRight]
    have hmod : (j.val.toUInt64.toBitVec % 64).toNat = j.val := by
      simp [Nat.toUInt64, BitVec.toNat_umod, BitVec.toNat_ofNat]
    have hsh : m.toBitVec >>> (j.val.toUInt64.toBitVec % 64) = m.toBitVec >>> j.val := by
      rw [BitVec.ushiftRight_eq', hmod]
    rw [hsh]; rfl
  cases hb : m.toBitVec.getLsbD j.val with
  | true =>
      simp only [beq_iff_eq]
      apply UInt64.eq_of_toBitVec_eq
      rw [h1]
      apply BitVec.eq_of_getLsbD_eq
      intro k _
      rw [BitVec.getLsbD_and, BitVec.getLsbD_ushiftRight]
      cases k with
      | zero => simp [hb]
      | succ k' => simp
  | false =>
      simp only [beq_eq_false_iff_ne]
      intro heq
      have hbv := congrArg UInt64.toBitVec heq
      rw [h1] at hbv
      have h0 := congrArg (fun x => x.getLsbD 0) hbv
      rw [BitVec.getLsbD_and, BitVec.getLsbD_ushiftRight] at h0
      rw [Nat.add_zero, hb] at h0
      simp at h0

theorem bitmaskHas_or (a b : Bitmask64) (j : Fin 64) :
    bitmaskHas (a ||| b) j = (bitmaskHas a j || bitmaskHas b j) := by
  rw [bitmaskHas_eq_getLsbD, bitmaskHas_eq_getLsbD, bitmaskHas_eq_getLsbD,
      UInt64.toBitVec_or, BitVec.getLsbD_or]

theorem bitmaskHas_single (i j : Fin 64) :
    bitmaskHas ((1 : UInt64) <<< i.val.toUInt64) j = decide (i = j) := by
  rw [bitmaskHas_eq_getLsbD, UInt64.toBitVec_shiftLeft]
  have hi64 : i.val < 64 := i.isLt
  have hj64 : j.val < 64 := j.isLt
  have hmod : (i.val.toUInt64.toBitVec % 64).toNat = i.val := by
    simp [Nat.toUInt64, BitVec.toNat_umod, BitVec.toNat_ofNat]
  have hsh : (1 : UInt64).toBitVec <<< (i.val.toUInt64.toBitVec % 64) = (1 : BitVec 64) <<< i.val := by
    rw [BitVec.shiftLeft_eq', hmod]; rfl
  rw [hsh, BitVec.getLsbD_shiftLeft]
  by_cases hij : i = j
  · subst hij; simp [hi64]
  · have hne : i.val ≠ j.val := fun h => hij (Fin.ext h)
    by_cases hlt : j.val < i.val
    · simp [hj64, hlt, hij]
    · have hpos : j.val - i.val ≠ 0 := by omega
      simp [hj64, hlt, hij, hpos]

/-- Acyclic `<= 64`-node `OmniTrie64` speculative verification tree over vocabulary `Fin V`.
    Root `0` is the anchor (last committed token); every non-root node `i` has strict
    topological acyclicity `(parent i).val < i.val`, and active nodes are prefix-closed. -/
structure OmniTrie64 (V : Nat) where
  active        : Fin 64 → Bool
  root_active   : active root64 = true
  parent        : Fin 64 → Fin 64
  parent_root   : parent root64 = root64
  parent_lt     : ∀ i : Fin 64, i.val ≠ 0 → (parent i).val < i.val
  parent_active : ∀ i : Fin 64, active i = true → active (parent i) = true
  tok           : Fin 64 → Fin V

/-- Number of active nodes in an `OmniTrie64` tree (always `<= 64`). -/
def activeCount {V : Nat} (T : OmniTrie64 V) : Nat :=
  ((List.finRange 64).filter T.active).length

theorem activeCount_le_64 {V : Nat} (T : OmniTrie64 V) : activeCount T ≤ 64 := by
  unfold activeCount
  have h1 := List.length_filter_le T.active (List.finRange 64)
  simpa [List.length_finRange] using h1

/-- Reflexive-transitive ancestor relation induced by `parent` pointers:
    `IsAncestor parent i j` means `j` is an ancestor of `i` (possibly `j = i`). -/
inductive IsAncestor (parent : Fin 64 → Fin 64) : Fin 64 → Fin 64 → Prop where
  | refl (i : Fin 64) : IsAncestor parent i i
  | step {i j : Fin 64} : i.val ≠ 0 → IsAncestor parent (parent i) j → IsAncestor parent i j

/-- Recursive construction of `uint64_t ancestor_mask[i]` in `OmniTrie-64`. -/
def ancestorMask {V : Nat} (T : OmniTrie64 V) (i : Fin 64) : Bitmask64 :=
  if h : i.val = 0 then
    (1 : UInt64) <<< (0 : UInt64)
  else
    have _hlt : (T.parent i).val < i.val := T.parent_lt i h
    ((1 : UInt64) <<< i.val.toUInt64) ||| ancestorMask T (T.parent i)
termination_by i.val

/-- **Theorem 1A (`Bitmask64` Hardware Ancestor Equivalence):**
    The 64-bit hardware SMEM bitmask test `(ancestor_mask[i] >>> j) & 1 == 1` holds
    if and only if `j` is an ancestor of `i` in the acyclic `OmniTrie64` tree. -/
theorem omnitrie64_bitmask64_iff_isAncestor {V : Nat} (T : OmniTrie64 V) :
    ∀ (i j : Fin 64), bitmaskHas (ancestorMask T i) j = true ↔ IsAncestor T.parent i j := by
  have hall : ∀ n (i : Fin 64), i.val = n →
      ∀ j : Fin 64, bitmaskHas (ancestorMask T i) j = true ↔ IsAncestor T.parent i j := by
    apply natStrongInd
    intro n ih i hnat j
    unfold ancestorMask
    by_cases h0 : i.val = 0
    · have hi_root : i = root64 := Fin.ext h0
      simp only [h0, ↓reduceDIte]
      have hsingle : bitmaskHas ((1 : UInt64) <<< (0 : UInt64)) j = decide (root64 = j) := by
        simpa [root64] using bitmaskHas_single root64 j
      rw [hsingle, decide_eq_true_eq]
      constructor
      · intro heq
        rw [hi_root, heq]
        exact IsAncestor.refl j
      · intro hanc
        cases hanc with
        | refl => exact hi_root.symm
        | step hne _ => exact absurd h0 hne
    · simp only [h0, ↓reduceDIte]
      rw [bitmaskHas_or, Bool.or_eq_true, bitmaskHas_single, decide_eq_true_eq]
      have hlt : (T.parent i).val < n := hnat ▸ T.parent_lt i h0
      rw [ih (T.parent i).val hlt (T.parent i) rfl j]
      constructor
      · intro hor
        cases hor with
        | inl heq => rw [heq]; exact IsAncestor.refl j
        | inr hanc => exact IsAncestor.step h0 hanc
      · intro hanc
        cases hanc with
        | refl => exact Or.inl rfl
        | step _ hanc' => exact Or.inr hanc'
  intro i j
  exact hall i.val i rfl j

theorem isAncestor_le {V : Nat} (T : OmniTrie64 V) {i j : Fin 64}
    (h : IsAncestor T.parent i j) : j.val ≤ i.val := by
  induction h with
  | refl => exact Nat.le_refl _
  | step hne _ ih =>
      have hlt := T.parent_lt _ hne
      omega

theorem isAncestor_trans {V : Nat} (T : OmniTrie64 V) {i j k : Fin 64}
    (hij : IsAncestor T.parent i j) (hjk : IsAncestor T.parent j k) :
    IsAncestor T.parent i k := by
  induction hij with
  | refl => exact hjk
  | step hne _ ih => exact IsAncestor.step hne (ih hjk)

theorem isAncestor_antisymm {V : Nat} (T : OmniTrie64 V) {i j : Fin 64}
    (hij : IsAncestor T.parent i j) (hji : IsAncestor T.parent j i) : i = j :=
  Fin.ext (Nat.le_antisymm (isAncestor_le T hji) (isAncestor_le T hij))

theorem isAncestor_root {V : Nat} (T : OmniTrie64 V) :
    ∀ i : Fin 64, IsAncestor T.parent i root64 := by
  have hall : ∀ n (i : Fin 64), i.val = n → IsAncestor T.parent i root64 := by
    apply natStrongInd
    intro n ih i hnat
    by_cases h0 : i.val = 0
    · have : i = root64 := Fin.ext h0
      rw [this]
      exact IsAncestor.refl root64
    · have hlt : (T.parent i).val < n := hnat ▸ T.parent_lt i h0
      exact IsAncestor.step h0 (ih (T.parent i).val hlt (T.parent i) rfl)
  intro i
  exact hall i.val i rfl

/-- **Theorem 1B (`Bitmask64` Strictly Lower-Triangular Zero-Causal-Leak Invariant):**
    Every node attends to itself and to root `0`, and NEVER attends to any future node
    `j > i` (`bitmaskHas (ancestorMask T i) j = true -> j.val <= i.val`). -/
theorem omnitrie64_bitmask64_lower_triangular {V : Nat} (T : OmniTrie64 V) (i : Fin 64) :
    (∀ j : Fin 64, bitmaskHas (ancestorMask T i) j = true → j.val ≤ i.val) ∧
    bitmaskHas (ancestorMask T i) i = true ∧
    bitmaskHas (ancestorMask T i) root64 = true := by
  refine ⟨fun j hj => isAncestor_le T ((omnitrie64_bitmask64_iff_isAncestor T i j).mp hj),
          (omnitrie64_bitmask64_iff_isAncestor T i i).mpr (IsAncestor.refl i),
          (omnitrie64_bitmask64_iff_isAncestor T i root64).mpr (isAncestor_root T i)⟩

/-- Exact sequence of drafted tokens along the unique root-to-`i` path in `T`
    (root `0` is the anchor token already in `ctx`, so `pathTokens T root64 = []`). -/
def pathTokens {V : Nat} (T : OmniTrie64 V) (i : Fin 64) : List (Fin V) :=
  if h : i.val = 0 then
    []
  else
    have _hlt : (T.parent i).val < i.val := T.parent_lt i h
    pathTokens T (T.parent i) ++ [T.tok i]
termination_by i.val

theorem pathTokens_root {V : Nat} (T : OmniTrie64 V) : pathTokens T root64 = [] := by
  unfold pathTokens; simp [root64]

theorem pathTokens_nonroot {V : Nat} (T : OmniTrie64 V) (i : Fin 64) (h : i.val ≠ 0) :
    pathTokens T i = pathTokens T (T.parent i) ++ [T.tok i] := by
  conv => lhs; unfold pathTokens
  simp [h]

theorem pathTokens_length_le {V : Nat} (T : OmniTrie64 V) :
    ∀ i : Fin 64, (pathTokens T i).length ≤ i.val ∧ (pathTokens T i).length < 64 := by
  have hall : ∀ n (i : Fin 64), i.val = n →
      (pathTokens T i).length ≤ i.val ∧ (pathTokens T i).length < 64 := by
    apply natStrongInd
    intro n ih i hnat
    by_cases h0 : i.val = 0
    · have hi : i = root64 := Fin.ext h0
      rw [hi, pathTokens_root]
      simp [root64]
    · rw [pathTokens_nonroot T i h0, List.length_append]
      have hlt : (T.parent i).val < n := hnat ▸ T.parent_lt i h0
      have hrec := (ih (T.parent i).val hlt (T.parent i) rfl).1
      have hi64 : i.val < 64 := i.isLt
      simp only [List.length_singleton]
      omega
  intro i
  exact hall i.val i rfl

/-- Ordered list of active children of node `u` in `T`. -/
def childrenOf {V : Nat} (T : OmniTrie64 V) (u : Fin 64) : List (Fin 64) :=
  (List.finRange 64).filter (fun c => decide (c.val ≠ 0) && T.active c && decide (T.parent c = u))

theorem mem_childrenOf_iff {V : Nat} (T : OmniTrie64 V) (u c : Fin 64) :
    c ∈ childrenOf T u ↔ (c.val ≠ 0 ∧ T.active c = true ∧ T.parent c = u) := by
  unfold childrenOf
  rw [List.mem_filter]
  simp only [List.mem_finRange, true_and, Bool.and_eq_true, decide_eq_true_eq, and_assoc]

theorem childrenOf_gt {V : Nat} (T : OmniTrie64 V) {u c : Fin 64}
    (hc : c ∈ childrenOf T u) : u.val < c.val := by
  have ⟨hne, _, hpar⟩ := (mem_childrenOf_iff T u c).mp hc
  have hlt := T.parent_lt c hne
  rwa [hpar] at hlt

theorem childrenOf_nodup {V : Nat} (T : OmniTrie64 V) (u : Fin 64) :
    (childrenOf T u).Nodup :=
  (List.nodup_finRange 64).filter _

-- ----------------------------------------------------------------------------
-- 1.2 Exact Greedy Tree Verification Equivalence (`0.000000 KL`)
-- ----------------------------------------------------------------------------

/-- Reference autoregressive greedy decoder emitting `n` tokens from `ctx`. -/
def arGreedy {V : Nat} (greedyNext : List (Fin V) → Fin V) (ctx : List (Fin V)) :
    Nat → List (Fin V)
  | 0     => []
  | n + 1 =>
      let t := greedyNext ctx
      t :: arGreedy greedyNext (ctx ++ [t]) n

theorem arGreedy_length {V : Nat} (greedyNext : List (Fin V) → Fin V) (ctx : List (Fin V))
    (n : Nat) : (arGreedy greedyNext ctx n).length = n := by
  induction n generalizing ctx with
  | zero => rfl
  | succ n ih => simp [arGreedy, ih]

theorem arGreedy_add {V : Nat} (greedyNext : List (Fin V) → Fin V) (ctx : List (Fin V))
    (m n : Nat) :
    arGreedy greedyNext ctx (m + n) =
      arGreedy greedyNext ctx m ++ arGreedy greedyNext (ctx ++ arGreedy greedyNext ctx m) n := by
  induction m generalizing ctx with
  | zero => simp [arGreedy]
  | succ m ih =>
      simp only [Nat.succ_add, arGreedy, List.cons_append]
      congr 1
      rw [ih (ctx ++ [greedyNext ctx]), List.append_assoc]
      rfl

/-- Locate an active child of `u` matching target greedy token `t`. -/
def findMatchingChild {V : Nat} (T : OmniTrie64 V) (u : Fin 64) (t : Fin V) : Option (Fin 64) :=
  (childrenOf T u).find? (fun c => decide (T.tok c = t))

theorem findMatchingChild_some {V : Nat} (T : OmniTrie64 V) (u : Fin 64) (t : Fin V) (c : Fin 64)
    (h : findMatchingChild T u t = some c) :
    c ∈ childrenOf T u ∧ T.tok c = t := by
  unfold findMatchingChild at h
  have hmem := List.mem_of_find?_eq_some h
  have hpred := List.find?_some h
  simp only [decide_eq_true_eq] at hpred
  exact ⟨hmem, hpred⟩

theorem findMatchingChild_none_iff {V : Nat} (T : OmniTrie64 V) (u : Fin 64) (t : Fin V) :
    findMatchingChild T u t = none ↔ ∀ c ∈ childrenOf T u, T.tok c ≠ t := by
  unfold findMatchingChild
  rw [List.find?_eq_none]
  constructor
  · intro h c hc heq
    exact h c hc (by simp [heq])
  · intro h c hc
    simp [h c hc]

/-- `OmniTrie64` greedy tree verification starting from node `u` with base context `ctx`.
    Follows matching active children down the tree and emits a final bonus token upon
    first mismatch (or leaf), matching `strata_glimmer_tree64_spec.cuh`. -/
def omnitrie64GreedyVerifyFrom {V : Nat} (T : OmniTrie64 V)
    (greedyNext : List (Fin V) → Fin V) (ctx : List (Fin V)) (u : Fin 64) : List (Fin V) :=
  let t := greedyNext (ctx ++ pathTokens T u)
  match h : findMatchingChild T u t with
  | none => [t]
  | some c =>
      have _hlt : u.val < c.val := childrenOf_gt T (findMatchingChild_some T u t c h).1
      t :: omnitrie64GreedyVerifyFrom T greedyNext ctx c
termination_by 64 - u.val
decreasing_by omega

theorem omnitrie64GreedyVerifyFrom_unfold {V : Nat} (T : OmniTrie64 V)
    (greedyNext : List (Fin V) → Fin V) (ctx : List (Fin V)) (u : Fin 64) :
    omnitrie64GreedyVerifyFrom T greedyNext ctx u =
      let t := greedyNext (ctx ++ pathTokens T u)
      match findMatchingChild T u t with
      | none => [t]
      | some c => t :: omnitrie64GreedyVerifyFrom T greedyNext ctx c := by
  conv => lhs; unfold omnitrie64GreedyVerifyFrom
  dsimp only
  split <;> simp [*]

/-- Single round of `OmniTrie64` greedy verification starting from `root64`. -/
def omnitrie64GreedyVerify {V : Nat} (T : OmniTrie64 V)
    (greedyNext : List (Fin V) → Fin V) (ctx : List (Fin V)) : List (Fin V) :=
  omnitrie64GreedyVerifyFrom T greedyNext ctx root64

theorem omnitrie64GreedyVerifyFrom_eq_arGreedy {V : Nat} (T : OmniTrie64 V)
    (greedyNext : List (Fin V) → Fin V) (ctx : List (Fin V)) :
    ∀ u : Fin 64,
      omnitrie64GreedyVerifyFrom T greedyNext ctx u =
        arGreedy greedyNext (ctx ++ pathTokens T u)
          (omnitrie64GreedyVerifyFrom T greedyNext ctx u).length ∧
      1 ≤ (omnitrie64GreedyVerifyFrom T greedyNext ctx u).length := by
  have hall : ∀ d (u : Fin 64), 64 - u.val = d →
      omnitrie64GreedyVerifyFrom T greedyNext ctx u =
        arGreedy greedyNext (ctx ++ pathTokens T u)
          (omnitrie64GreedyVerifyFrom T greedyNext ctx u).length ∧
      1 ≤ (omnitrie64GreedyVerifyFrom T greedyNext ctx u).length := by
    apply natStrongInd
    intro d ih u hrem
    unfold omnitrie64GreedyVerifyFrom
    dsimp only
    match hmatch : findMatchingChild T u (greedyNext (ctx ++ pathTokens T u)) with
    | none =>
        simp only [List.length_singleton, arGreedy]
        exact ⟨trivial, Nat.le_refl 1⟩
    | some c =>
        have ⟨hc_mem, hc_tok⟩ := findMatchingChild_some T u _ c hmatch
        have ⟨hc_ne, _, hc_par⟩ := (mem_childrenOf_iff T u c).mp hc_mem
        have hgt : u.val < c.val := childrenOf_gt T hc_mem
        have hlt_rem : 64 - c.val < d := by have := c.isLt; omega
        have hrec := (ih (64 - c.val) hlt_rem c rfl).1
        have hpath : ctx ++ pathTokens T c =
            (ctx ++ pathTokens T u) ++ [greedyNext (ctx ++ pathTokens T u)] := by
          rw [pathTokens_nonroot T c hc_ne, hc_par, hc_tok, List.append_assoc]
        simp only [List.length_cons, arGreedy]
        refine ⟨?_, Nat.succ_le_succ (Nat.zero_le _)⟩
        congr 1
        rw [← hpath]
        exact hrec
  intro u
  exact hall (64 - u.val) u rfl

/-- **Theorem 1C (`OmniTrie64` Exact Greedy Autoregressive Equivalence):**
    Greedy verification over ANY acyclic `<= 64`-node `OmniTrie64` tree produces the
    EXACT same token sequence as autoregressive greedy decoding (`>= 1` token per round,
    `TV = 0`, `0.000000 KL`). -/
theorem omnitrie64_greedy_verify_exact_ar_equiv {V : Nat} (T : OmniTrie64 V)
    (greedyNext : List (Fin V) → Fin V) (ctx : List (Fin V)) :
    let out := omnitrie64GreedyVerify T greedyNext ctx
    out = arGreedy greedyNext ctx out.length ∧ 1 ≤ out.length := by
  have h := omnitrie64GreedyVerifyFrom_eq_arGreedy T greedyNext ctx root64
  simpa [omnitrie64GreedyVerify, pathTokens_root] using h

/-- Multi-round `OmniTrie64` greedy decoding across `R` speculative rounds with
    potentially different adaptive `<= 64`-node trees `treeAt r`. -/
def omnitrie64GreedyRounds {V : Nat} (treeAt : Nat → OmniTrie64 V)
    (greedyNext : List (Fin V) → Fin V) (ctx : List (Fin V)) : Nat → List (Fin V)
  | 0     => []
  | r + 1 =>
      let prev := omnitrie64GreedyRounds treeAt greedyNext ctx r
      prev ++ omnitrie64GreedyVerify (treeAt r) greedyNext (ctx ++ prev)

/-- **Theorem 1D (Multi-Round `OmniTrie64` Greedy Stream Identity):**
    Iterating `R` adaptive `OmniTrie64` rounds emits the EXACT same token stream as
    autoregressive greedy decoding for the total emitted length. -/
theorem omnitrie64_multi_round_greedy_exact_ar_equiv {V : Nat}
    (treeAt : Nat → OmniTrie64 V) (greedyNext : List (Fin V) → Fin V)
    (ctx : List (Fin V)) (R : Nat) :
    let out := omnitrie64GreedyRounds treeAt greedyNext ctx R
    out = arGreedy greedyNext ctx out.length ∧ R ≤ out.length := by
  induction R with
  | zero => simp [omnitrie64GreedyRounds, arGreedy]
  | succ r ih =>
      simp only [omnitrie64GreedyRounds]
      have hprev : omnitrie64GreedyRounds treeAt greedyNext ctx r =
          arGreedy greedyNext ctx (omnitrie64GreedyRounds treeAt greedyNext ctx r).length := ih.1
      have hlen_prev : r ≤ (omnitrie64GreedyRounds treeAt greedyNext ctx r).length := ih.2
      have hstep := omnitrie64_greedy_verify_exact_ar_equiv (treeAt r) greedyNext
        (ctx ++ omnitrie64GreedyRounds treeAt greedyNext ctx r)
      refine ⟨?_, ?_⟩
      · rw [List.length_append, arGreedy_add, ← hprev, ← hstep.1]
      · rw [List.length_append]
        have hstep_len := hstep.2
        omega

-- ----------------------------------------------------------------------------
-- 1.3 Exact Stochastic Coupling Tree Verification (`0.000000 KL` Joint Sequence!)
-- ----------------------------------------------------------------------------

/-- Exact autoregressive joint probability of token sequence `seq` from context `ctx`. -/
def arSeqProb {V : Nat} (target : List (Fin V) → Fin V → Q) (ctx : List (Fin V)) :
    List (Fin V) → Q
  | []      => 1
  | v :: vs => target ctx v * arSeqProb target (ctx ++ [v]) vs

theorem arSeqProb_nonneg {V : Nat} {target : List (Fin V) → Fin V → Q}
    (ht : ∀ pref v, 0 ≤ target pref v) (ctx seq : List (Fin V)) :
    0 ≤ arSeqProb target ctx seq := by
  induction seq generalizing ctx with
  | nil => exact Q.le_of_lt Q.zero_lt_one
  | cons v vs ih =>
      simp only [arSeqProb]
      exact Q.mul_nonneg (ht ctx v) (ih (ctx ++ [v]))

theorem arSeqProb_append {V : Nat} (target : List (Fin V) → Fin V → Q)
    (ctx xs ys : List (Fin V)) :
    arSeqProb target ctx (xs ++ ys) =
      arSeqProb target ctx xs * arSeqProb target (ctx ++ xs) ys := by
  induction xs generalizing ctx with
  | nil => simp [arSeqProb, Q.one_mul]
  | cons v vs ih =>
      simp only [List.cons_append, arSeqProb, ih (ctx ++ [v]), Q.mul_assoc]
      have hctx : (ctx ++ [v]) ++ vs = ctx ++ (v :: vs) := by
        rw [List.append_assoc]; rfl
      rw [hctx]

/-- Constructive multi-child sequential residual coupling (`SpecTr` / SpecInfer) at a tree node:
    given target distribution `p`, per-child proposal distributions `qDraft`, and active children
    `cs`, returns `(childAcceptMasses, residualBonusMass)`. -/
def specTrNodeSplit {V : Nat} (p : Fin V → Q) (qDraft : Fin 64 → Fin V → Q) :
    List (Fin 64) → List (Fin 64 × (Fin V → Q)) × (Fin V → Q)
  | [] => ([], p)
  | c :: rest =>
      let q := qDraft c
      let acc_c : Fin V → Q := fun v => q v * acceptProb p q v
      let z := 1 - totalAccept1 p q
      let sub := specTrNodeSplit (normRes p q) qDraft rest
      let scaledSub := sub.1.map (fun pair => (pair.1, fun v => z * pair.2 v))
      let scaledBonus : Fin V → Q := fun v => z * sub.2 v
      ((c, acc_c) :: scaledSub, scaledBonus)

theorem specTrNodeSplit_fst_mem {V : Nat} (qDraft : Fin 64 → Fin V → Q) :
    ∀ (cs : List (Fin 64)) (p : Fin V → Q) (pair : Fin 64 × (Fin V → Q)),
      pair ∈ (specTrNodeSplit p qDraft cs).1 → pair.1 ∈ cs
  | [], _, _, h => by simp [specTrNodeSplit] at h
  | c :: rest, p, pair, h => by
      simp only [specTrNodeSplit, List.mem_cons, List.mem_map] at h
      cases h with
      | inl heq =>
          rw [heq]; exact List.Mem.head rest
      | inr hex =>
          rcases hex with ⟨inner, hmem, hpair⟩
          have h1 : pair.1 = inner.1 := by rw [← hpair]
          rw [h1]
          exact List.Mem.tail c (specTrNodeSplit_fst_mem qDraft rest (normRes p (qDraft c)) inner hmem)

/-- **Theorem 1E (Exact Multi-Child Node Coupling Conservation):**
    For any list of sibling draft proposals `cs` at a tree node with valid target `p` and
    valid draft distributions `qDraft c`, the per-child acceptance masses plus the residual
    bonus mass sum EXACTLY to `p(v)` for every token `v : Fin V`. -/
theorem specTrNodeSplit_exact_sum {V : Nat} (qDraft : Fin 64 → Fin V → Q) :
    ∀ (cs : List (Fin 64)) {p : Fin V → Q},
      IsProbDist p → (∀ c ∈ cs, IsProbDist (qDraft c)) →
      ∀ v : Fin V,
        listSumQ (fun pair : Fin 64 × (Fin V → Q) => pair.2 v) (specTrNodeSplit p qDraft cs).1 +
        (specTrNodeSplit p qDraft cs).2 v = p v
  | [], p, _, _, v => by simp [specTrNodeSplit, listSumQ, Q.zero_add]
  | c :: rest, p, hp, hqs, v => by
      have hqc : IsProbDist (qDraft c) := hqs c (List.Mem.head rest)
      have hrest : ∀ c' ∈ rest, IsProbDist (qDraft c') :=
        fun c' hm => hqs c' (List.Mem.tail c hm)
      simp only [specTrNodeSplit, listSumQ]
      have hmap_sum : ∀ (l : List (Fin 64 × (Fin V → Q))) (z : Q),
          listSumQ (fun pair : Fin 64 × (Fin V → Q) => pair.2 v)
            (l.map (fun pair => (pair.1, fun w => z * pair.2 w))) =
          z * listSumQ (fun pair : Fin 64 × (Fin V → Q) => pair.2 v) l := by
        intro l z
        induction l with
        | nil => simp [listSumQ, Q.mul_zero]
        | cons a as ihl => simp [listSumQ, ihl, Q.left_distrib]
      rw [hmap_sum, Q.add_assoc, ← Q.left_distrib]
      rw [q_mul_acceptProb_eq_min hp.1 hqc.1 v, ← resMass_eq_one_sub_totalAccept1 hp hqc]
      by_cases hz : resMass p (qDraft c) = 0
      · have hrv : unnormRes p (qDraft c) v = 0 :=
          finSum_eq_zero_of_nonneg (fun u => Q.posPart_nonneg _) hz v
        rw [hz, Q.zero_mul, Q.add_zero]
        have hmin := Q.min_add_posPart_sub (p v) (qDraft c v)
        unfold unnormRes at hrv
        rwa [hrv, Q.add_zero] at hmin
      · have hpos : 0 < resMass p (qDraft c) :=
          ⟨finSum_nonneg (fun u => Q.posPart_nonneg _), Ne.symm hz⟩
        have hih := specTrNodeSplit_exact_sum qDraft rest (normRes_isProbDist hpos) hrest v
        rw [hih]
        unfold normRes
        rw [Q.mul_div_cancel_left hz]
        exact Q.min_add_posPart_sub (p v) (qDraft c v)

/-- Exact multi-step joint sequence probability produced by `OmniTrie64` stochastic
    coupling starting at tree node `u` (advancing inside `T` on child acceptance, exiting
    to exact autoregressive continuation on residual bonus emission). -/
def omnitrie64CoupledSeqProb {V : Nat} (T : OmniTrie64 V)
    (target : List (Fin V) → Fin V → Q)
    (qDraft : Fin 64 → Fin V → Q)
    (u : Fin 64) (ctx : List (Fin V)) (seq : List (Fin V)) : Q :=
  match seq with
  | [] => 1
  | v :: vs =>
      let split := specTrNodeSplit (target ctx) qDraft (childrenOf T u)
      listSumQ (fun pair : Fin 64 × (Fin V → Q) =>
        if _hlt : u.val < pair.1.val then
          pair.2 v * omnitrie64CoupledSeqProb T target qDraft pair.1 (ctx ++ [v]) vs
        else 0) split.1
      + split.2 v * arSeqProb target (ctx ++ [v]) vs
termination_by 64 - u.val
decreasing_by
  have := pair.1.isLt
  omega

/-- **Theorem 1F (`OmniTrie64` Exact `0.000000 KL` Multi-Step Stochastic Coupling Equivalence):**
    For ANY acyclic `<= 64`-node `OmniTrie64` tree `T`, ANY valid autoregressive target model,
    and ANY valid per-node draft distributions:
    1. Every finite-horizon joint token sequence `seq` has EXACTLY the same probability as
       autoregressive decoding (`omnitrie64CoupledSeqProb = arSeqProb`).
    2. In particular, the 1-step marginal distribution equals `target ctx` with `TV = 0` and
       `KL = 0` (`0.000000 KL`) for every reflexive divergence kernel `klTerm`. -/
theorem omnitrie64_exact_coupling_seq_equiv {V : Nat} (T : OmniTrie64 V)
    (target : List (Fin V) → Fin V → Q)
    (qDraft : Fin 64 → Fin V → Q)
    (ht : ∀ pref, IsProbDist (target pref))
    (hq : ∀ i : Fin 64, IsProbDist (qDraft i)) :
    (∀ (u : Fin 64) (ctx seq : List (Fin V)),
      omnitrie64CoupledSeqProb T target qDraft u ctx seq = arSeqProb target ctx seq) ∧
    (∀ ctx : List (Fin V),
      tvDist (fun v => omnitrie64CoupledSeqProb T target qDraft root64 ctx [v]) (target ctx) = 0) ∧
    (∀ (ctx : List (Fin V)) (klTerm : Q → Q → Q), (∀ x, klTerm x x = 0) →
      klDiv klTerm (fun v => omnitrie64CoupledSeqProb T target qDraft root64 ctx [v]) (target ctx) = 0) := by
  have hall : ∀ d (u : Fin 64), 64 - u.val = d → ∀ (ctx seq : List (Fin V)),
      omnitrie64CoupledSeqProb T target qDraft u ctx seq = arSeqProb target ctx seq := by
    apply natStrongInd
    intro d ih u hrem ctx seq
    cases seq with
    | nil =>
        unfold omnitrie64CoupledSeqProb arSeqProb
        rfl
    | cons v vs =>
        unfold omnitrie64CoupledSeqProb
        dsimp only
        have hcongr :
            listSumQ (fun pair : Fin 64 × (Fin V → Q) =>
              if _hlt : u.val < pair.1.val then
                pair.2 v * omnitrie64CoupledSeqProb T target qDraft pair.1 (ctx ++ [v]) vs
              else 0) (specTrNodeSplit (target ctx) qDraft (childrenOf T u)).1 =
            listSumQ (fun pair : Fin 64 × (Fin V → Q) =>
              pair.2 v * arSeqProb target (ctx ++ [v]) vs)
              (specTrNodeSplit (target ctx) qDraft (childrenOf T u)).1 := by
          apply listSumQ_congr
          intro pair hpair
          have hmem : pair.1 ∈ childrenOf T u :=
            specTrNodeSplit_fst_mem qDraft (childrenOf T u) (target ctx) pair hpair
          have hgt : u.val < pair.1.val := childrenOf_gt T hmem
          have hlt_rem : 64 - pair.1.val < d := by have := pair.1.isLt; omega
          simp only [hgt, ↓reduceDIte]
          rw [ih (64 - pair.1.val) hlt_rem pair.1 rfl (ctx ++ [v]) vs]
        rw [hcongr, listSumQ_mul_right, ← Q.right_distrib]
        have hsum := specTrNodeSplit_exact_sum qDraft (childrenOf T u) (ht ctx)
          (fun c _ => hq c) v
        rw [hsum]
        rfl
  have hmain : ∀ (u : Fin 64) (ctx seq : List (Fin V)),
      omnitrie64CoupledSeqProb T target qDraft u ctx seq = arSeqProb target ctx seq :=
    fun u ctx seq => hall (64 - u.val) u rfl ctx seq
  refine ⟨hmain, ?_, ?_⟩
  · intro ctx
    have heq : (fun v => omnitrie64CoupledSeqProb T target qDraft root64 ctx [v]) = target ctx := by
      funext v
      rw [hmain root64 ctx [v]]
      simp [arSeqProb, Q.mul_one]
    rw [heq]
    exact tvDist_self (target ctx)
  · intro ctx klTerm hrefl
    have heq : (fun v => omnitrie64CoupledSeqProb T target qDraft root64 ctx [v]) = target ctx := by
      funext v
      rw [hmain root64 ctx [v]]
      simp [arSeqProb, Q.mul_one]
    rw [heq]
    exact klDiv_self klTerm hrefl (target ctx)

-- ----------------------------------------------------------------------------
-- 1.4 Widening `M = 16 -> M = 64` Monotone & Strict Expected-Prefix Dominance
-- ----------------------------------------------------------------------------

/-- Tree inclusion `T1 <= T2` (`T_16 <= T_64`): every active node in `T1` is active in
    `T2` with identical parent pointer and drafted token. -/
structure SubTree {V : Nat} (T1 T2 : OmniTrie64 V) : Prop where
  active_sub : ∀ i : Fin 64, T1.active i = true → T2.active i = true
  parent_eq  : ∀ i : Fin 64, T1.active i = true → T1.parent i = T2.parent i
  tok_eq     : ∀ i : Fin 64, T1.active i = true → T1.tok i = T2.tok i

theorem SubTree.pathTokens_eq {V : Nat} {T1 T2 : OmniTrie64 V} (hsub : SubTree T1 T2) :
    ∀ i : Fin 64, T1.active i = true → pathTokens T1 i = pathTokens T2 i := by
  have hall : ∀ n (i : Fin 64), i.val = n → T1.active i = true →
      pathTokens T1 i = pathTokens T2 i := by
    apply natStrongInd
    intro n ih i hnat hact
    by_cases h0 : i.val = 0
    · have hi : i = root64 := Fin.ext h0
      rw [hi, pathTokens_root, pathTokens_root]
    · rw [pathTokens_nonroot T1 i h0, pathTokens_nonroot T2 i h0]
      have hpar_eq := hsub.parent_eq i hact
      have htok_eq := hsub.tok_eq i hact
      have hpar_act := T1.parent_active i hact
      have hlt : (T1.parent i).val < n := hnat ▸ T1.parent_lt i h0
      rw [ih (T1.parent i).val hlt (T1.parent i) rfl hpar_act, hpar_eq, htok_eq]
  intro i hact
  exact hall i.val i rfl hact

/-- Exact reach probability of node `i` under target model `target` from `ctx`:
    `P_AR(pathTokens T i | ctx)`. -/
def nodeReachProb {V : Nat} (T : OmniTrie64 V) (target : List (Fin V) → Fin V → Q)
    (ctx : List (Fin V)) (i : Fin 64) : Q :=
  arSeqProb target ctx (pathTokens T i)

theorem nodeReachProb_root {V : Nat} (T : OmniTrie64 V) (target : List (Fin V) → Fin V → Q)
    (ctx : List (Fin V)) : nodeReachProb T target ctx root64 = 1 := by
  simp [nodeReachProb, pathTokens_root, arSeqProb]

theorem nodeReachProb_nonneg {V : Nat} (T : OmniTrie64 V) {target : List (Fin V) → Fin V → Q}
    (ht : ∀ pref v, 0 ≤ target pref v) (ctx : List (Fin V)) (i : Fin 64) :
    0 ≤ nodeReachProb T target ctx i :=
  arSeqProb_nonneg ht ctx (pathTokens T i)

theorem nodeReachProb_child {V : Nat} (T : OmniTrie64 V) (target : List (Fin V) → Fin V → Q)
    (ctx : List (Fin V)) {u c : Fin 64} (hc : c ∈ childrenOf T u) :
    nodeReachProb T target ctx c =
      nodeReachProb T target ctx u * target (ctx ++ pathTokens T u) (T.tok c) := by
  have ⟨hc_ne, _, hc_par⟩ := (mem_childrenOf_iff T u c).mp hc
  unfold nodeReachProb
  rw [pathTokens_nonroot T c hc_ne, hc_par, arSeqProb_append]
  simp [arSeqProb, Q.mul_one]

/-- Closed-form expected accepted draft prefix length `E[acc(T)] = sum_{i != 0, active} P(path(i))`. -/
def expectedAccLen {V : Nat} (T : OmniTrie64 V) (target : List (Fin V) → Fin V → Q)
    (ctx : List (Fin V)) : Q :=
  finSum 64 (fun i => if decide (i.val ≠ 0) && T.active i then nodeReachProb T target ctx i else 0)

/-- Recursive expected accepted draft length from tree node `u`. -/
def treeExpAccFrom {V : Nat} (T : OmniTrie64 V) (target : List (Fin V) → Fin V → Q)
    (ctx : List (Fin V)) (u : Fin 64) : Q :=
  listSumQ (fun c =>
    if _hlt : u.val < c.val then
      target (ctx ++ pathTokens T u) (T.tok c) * (1 + treeExpAccFrom T target ctx c)
    else 0) (childrenOf T u)
termination_by 64 - u.val
decreasing_by
  have := c.isLt
  omega

/-- Decidable check whether `u` is a strict ancestor of active node `i` via `Bitmask64`. -/
def isStrictDescBool {V : Nat} (T : OmniTrie64 V) (u i : Fin 64) : Bool :=
  decide (i ≠ u) && T.active i && bitmaskHas (ancestorMask T i) u

/-- Any two ancestors of `i` are comparable along `i`'s unique root path. -/
private theorem isAncestor_comparable {V : Nat} (T : OmniTrie64 V) {i a b : Fin 64}
    (ha : IsAncestor T.parent i a) :
    IsAncestor T.parent i b →
    IsAncestor T.parent a b ∨ IsAncestor T.parent b a := by
  induction ha with
  | refl => intro hb; exact Or.inl hb
  | step hx_ne hpx ih =>
      intro hb
      cases hb with
      | refl => exact Or.inr (IsAncestor.step hx_ne hpx)
      | step _ hpb => exact ih hpb

/-- Unique child `c` of `u` on the path from any active strict descendant `i` of `u`. -/
private theorem exists_unique_child_on_path {V : Nat} (T : OmniTrie64 V) {u i : Fin 64}
    (hne : i ≠ u) (hact : T.active i = true) (hanc : IsAncestor T.parent i u) :
    ∃ c : Fin 64, c ∈ childrenOf T u ∧ IsAncestor T.parent i c ∧
      ∀ c' ∈ childrenOf T u, IsAncestor T.parent i c' → c' = c := by
  have hex : ∀ {x y : Fin 64}, IsAncestor T.parent x y →
      x ≠ y → T.active x = true →
      ∃ c : Fin 64, c ∈ childrenOf T y ∧ IsAncestor T.parent x c := by
    intro x y hxy
    induction hxy with
    | refl => intro hne'; exact absurd rfl hne'
    | @step x' y' hx_ne hpar_anc ih =>
        intro _ hx_act
        by_cases hpu : T.parent x' = y'
        · exact ⟨x', (mem_childrenOf_iff T y' x').mpr ⟨hx_ne, hx_act, hpu⟩, IsAncestor.refl x'⟩
        · have ⟨c, hc_mem, hc_anc⟩ := ih hpu (T.parent_active x' hx_act)
          exact ⟨c, hc_mem, IsAncestor.step hx_ne hc_anc⟩
  rcases hex hanc hne hact with ⟨c, hc_mem, hc_anc⟩
  refine ⟨c, hc_mem, hc_anc, ?_⟩
  intro c' hc'_mem hc'_anc
  have ⟨_, _, hc_par⟩ := (mem_childrenOf_iff T u c).mp hc_mem
  have ⟨_, _, hc'_par⟩ := (mem_childrenOf_iff T u c').mp hc'_mem
  cases isAncestor_comparable T hc'_anc hc_anc with
  | inl h1 =>
      cases h1 with
      | refl => rfl
      | step _ hpar_anc =>
          have hle1 : c.val ≤ (T.parent c').val := isAncestor_le T hpar_anc
          rw [hc'_par] at hle1
          have hlt2 : u.val < c.val := childrenOf_gt T hc_mem
          omega
  | inr h2 =>
      cases h2 with
      | refl => rfl
      | step _ hpar_anc =>
          have hle1 : c'.val ≤ (T.parent c).val := isAncestor_le T hpar_anc
          rw [hc_par] at hle1
          have hlt2 : u.val < c'.val := childrenOf_gt T hc'_mem
          omega

private theorem listSumQ_finSum_swap {α : Type} {n : Nat} (xs : List α) (f : α → Fin n → Q) :
    listSumQ (fun x => finSum n (f x)) xs = finSum n (fun i => listSumQ (fun x => f x i) xs) := by
  induction xs with
  | nil => simp [listSumQ, finSum_zero]
  | cons x rest ih =>
      simp only [listSumQ, ih, ← finSum_add]

private theorem listSumQ_indicator_unique {α : Type} [DecidableEq α]
    (xs : List α) (hnodup : xs.Nodup) (p : α → Bool) (val : Q)
    (huniq : ∀ a ∈ xs, ∀ b ∈ xs, p a = true → p b = true → a = b) :
    listSumQ (fun x => if p x then val else 0) xs =
      if (∃ a ∈ xs, p a = true) then val else 0 := by
  induction xs with
  | nil => simp [listSumQ]
  | cons x rest ih =>
      have hnodup_rest : rest.Nodup := (List.nodup_cons.mp hnodup).2
      have hx_not_mem : x ∉ rest := (List.nodup_cons.mp hnodup).1
      have huniq_rest : ∀ a ∈ rest, ∀ b ∈ rest, p a = true → p b = true → a = b :=
        fun a ha b hb => huniq a (List.Mem.tail x ha) b (List.Mem.tail x hb)
      simp only [listSumQ]
      rw [ih hnodup_rest huniq_rest]
      cases hpx : p x with
      | true =>
          have hno_rest : ¬ ∃ a ∈ rest, p a = true := by
            rintro ⟨a, ha, hpa⟩
            have heq := huniq x (List.Mem.head rest) a (List.Mem.tail x ha) hpx hpa
            exact hx_not_mem (heq ▸ ha)
          have hex : ∃ a ∈ x :: rest, p a = true := ⟨x, List.Mem.head rest, hpx⟩
          simp only [hno_rest, hex, ↓reduceIte, Q.add_zero]
      | false =>
          simp only [Bool.false_eq_true, ↓reduceIte, Q.zero_add]
          by_cases hrest : ∃ a ∈ rest, p a = true
          · rcases hrest with ⟨a, ha, hpa⟩
            have hex : ∃ b ∈ x :: rest, p b = true := ⟨a, List.Mem.tail x ha, hpa⟩
            have hrest' : ∃ a ∈ rest, p a = true := ⟨a, ha, hpa⟩
            simp only [hrest', hex, ↓reduceIte]
          · have hno : ¬ ∃ b ∈ x :: rest, p b = true := by
              rintro ⟨b, hb, hpb⟩
              cases hb with
              | head => rw [hpx] at hpb; cases hpb
              | tail _ hb' => exact hrest ⟨b, hb', hpb⟩
            simp only [hrest, hno, ↓reduceIte]

/-- **Theorem 1G (Exact Identity Between Recursive Tree Expectation and Sum of Reach Probabilities):**
    For any `OmniTrie64` tree `T` and target model `target`, the recursive expected accepted
    prefix length from `root64` equals `sum_{i != 0, active(i)} P_AR(path(i) | ctx)`. -/
theorem omnitrie64_treeExpAcc_eq_sum_reachProb {V : Nat} (T : OmniTrie64 V)
    (target : List (Fin V) → Fin V → Q) (ctx : List (Fin V)) :
    treeExpAccFrom T target ctx root64 = expectedAccLen T target ctx := by
  have hall : ∀ d (u : Fin 64), 64 - u.val = d →
      nodeReachProb T target ctx u * treeExpAccFrom T target ctx u =
      finSum 64 (fun i => if isStrictDescBool T u i then nodeReachProb T target ctx i else 0) := by
    apply natStrongInd
    intro d ih u hrem
    unfold treeExpAccFrom
    rw [← listSumQ_mul_left]
    have hstep :
        listSumQ (fun c =>
          nodeReachProb T target ctx u *
            if _hlt : u.val < c.val then
              target (ctx ++ pathTokens T u) (T.tok c) * (1 + treeExpAccFrom T target ctx c)
            else 0) (childrenOf T u) =
        listSumQ (fun c =>
          finSum 64 (fun i =>
            if T.active i && bitmaskHas (ancestorMask T i) c then
              nodeReachProb T target ctx i
            else 0)) (childrenOf T u) := by
      apply listSumQ_congr
      intro c hc
      have hgt : u.val < c.val := childrenOf_gt T hc
      have hlt_rem : 64 - c.val < d := by have := c.isLt; omega
      simp only [hgt, ↓reduceDIte]
      rw [← Q.mul_assoc, ← nodeReachProb_child T target ctx hc, Q.left_distrib, Q.mul_one]
      rw [ih (64 - c.val) hlt_rem c rfl]
      have hpt : nodeReachProb T target ctx c =
          finSum 64 (fun i => if i = c then nodeReachProb T target ctx i else 0) := by
        have := finSum_pointMass c (nodeReachProb T target ctx c)
        rw [← this]
        apply finSum_congr
        intro i
        by_cases hic : i = c
        · subst hic; simp
        · simp [hic]
      rw [hpt, ← finSum_add]
      apply finSum_congr
      intro i
      have ⟨_, hc_act, _⟩ := (mem_childrenOf_iff T u c).mp hc
      by_cases hic : i = c
      · subst hic
        have hself := (omnitrie64_bitmask64_lower_triangular T i).2.1
        simp [isStrictDescBool, hc_act, hself, Q.add_zero]
      · simp [isStrictDescBool, hic, Q.zero_add]
    rw [hstep, listSumQ_finSum_swap]
    apply finSum_congr
    intro i
    have huniq : ∀ a ∈ childrenOf T u, ∀ b ∈ childrenOf T u,
        (T.active i && bitmaskHas (ancestorMask T i) a) = true →
        (T.active i && bitmaskHas (ancestorMask T i) b) = true → a = b := by
      intro a ha b hb hpa hpb
      simp only [Bool.and_eq_true] at hpa hpb
      have hanc_a := (omnitrie64_bitmask64_iff_isAncestor T i a).mp hpa.2
      have hanc_b := (omnitrie64_bitmask64_iff_isAncestor T i b).mp hpb.2
      have ha_gt := childrenOf_gt T ha
      have hi_ge : a.val ≤ i.val := isAncestor_le T hanc_a
      have hne_iu : i ≠ u := fun heq => by rw [heq] at hi_ge; omega
      have ⟨ha_ne, _, hpar_a⟩ := (mem_childrenOf_iff T u a).mp ha
      have hanc_u : IsAncestor T.parent i u :=
        isAncestor_trans T hanc_a (IsAncestor.step ha_ne (by rw [hpar_a]; exact IsAncestor.refl u))
      have ⟨_, _, _, hc0_uniq⟩ := exists_unique_child_on_path T hne_iu hpa.1 hanc_u
      rw [hc0_uniq a ha hanc_a, hc0_uniq b hb hanc_b]
    rw [listSumQ_indicator_unique (childrenOf T u) (childrenOf_nodup T u)
          (fun c => T.active i && bitmaskHas (ancestorMask T i) c)
          (nodeReachProb T target ctx i) huniq]
    by_cases hdesc : isStrictDescBool T u i = true
    · simp only [hdesc, ↓reduceIte]
      unfold isStrictDescBool at hdesc
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hdesc
      have ⟨⟨hne, hact⟩, hbm⟩ := hdesc
      have hanc := (omnitrie64_bitmask64_iff_isAncestor T i u).mp hbm
      have ⟨c0, hc0_mem, hc0_anc, _⟩ := exists_unique_child_on_path T hne hact hanc
      have hex : ∃ a ∈ childrenOf T u, (T.active i && bitmaskHas (ancestorMask T i) a) = true :=
        ⟨c0, hc0_mem, by simp [hact, (omnitrie64_bitmask64_iff_isAncestor T i c0).mpr hc0_anc]⟩
      simp only [hex, ↓reduceIte]
    · have hno : ¬ ∃ a ∈ childrenOf T u, (T.active i && bitmaskHas (ancestorMask T i) a) = true := by
        rintro ⟨a, ha, hpa⟩
        simp only [Bool.and_eq_true] at hpa
        have hanc_a := (omnitrie64_bitmask64_iff_isAncestor T i a).mp hpa.2
        have ha_gt := childrenOf_gt T ha
        have hi_ge : a.val ≤ i.val := isAncestor_le T hanc_a
        have hne_iu : i ≠ u := fun heq => by rw [heq] at hi_ge; omega
        have ⟨ha_ne, _, ha_par⟩ := (mem_childrenOf_iff T u a).mp ha
        have hanc_u : IsAncestor T.parent i u :=
          isAncestor_trans T hanc_a (IsAncestor.step ha_ne (by rw [ha_par]; exact IsAncestor.refl u))
        have hbm_u := (omnitrie64_bitmask64_iff_isAncestor T i u).mpr hanc_u
        have : isStrictDescBool T u i = true := by
          unfold isStrictDescBool
          simp [hne_iu, hpa.1, hbm_u]
        exact hdesc this
      simp only [hdesc, hno, Bool.false_eq_true, ↓reduceIte]
  have hroot := hall (64 - root64.val) root64 rfl
  rw [nodeReachProb_root, Q.one_mul] at hroot
  rw [hroot]
  unfold expectedAccLen
  apply finSum_congr
  intro i
  have hbm_root := (omnitrie64_bitmask64_lower_triangular T i).2.2
  by_cases h0 : i.val = 0
  · have hi : i = root64 := Fin.ext h0
    subst hi
    simp [isStrictDescBool, root64]
  · have hne : i ≠ root64 := fun heq => h0 (by rw [heq]; rfl)
    simp [isStrictDescBool, hne, h0, hbm_root]

/-- Trie uniqueness invariant: distinct active children of any parent carry distinct tokens. -/
def IsTrie {V : Nat} (T : OmniTrie64 V) : Prop :=
  ∀ c1 c2 : Fin 64,
    c1.val ≠ 0 → c2.val ≠ 0 →
    T.active c1 = true → T.active c2 = true →
    T.parent c1 = T.parent c2 → T.tok c1 = T.tok c2 → c1 = c2

/-- **Theorem 1H (Widening `M = 16 -> M = 64` Monotone & Strict Expected-Prefix Dominance):**
    Whenever `T_16 <= T_64` (`SubTree T_16 T_64`):
    1. `E[acc(T_64)] >= E[acc(T_16)]` (both closed-form `expectedAccLen` and recursive `treeExpAccFrom`),
    2. Strict gain `E[acc(T_64)] > E[acc(T_16)]` whenever `T_64` adds any active non-root node
       `k` with `P_AR(path(k) | ctx) > 0`, and
    3. Pointwise greedy dominance on any trie `T_64`:
       `(omnitrie64GreedyVerify T_16 greedyNext ctx).length <= (omnitrie64GreedyVerify T_64 greedyNext ctx).length`. -/
theorem omnitrie64_widening_16_to_64_dominance {V : Nat}
    {T16 T64 : OmniTrie64 V} (hsub : SubTree T16 T64)
    (target : List (Fin V) → Fin V → Q) (ht : ∀ pref v, 0 ≤ target pref v)
    (ctx : List (Fin V)) :
    (expectedAccLen T16 target ctx ≤ expectedAccLen T64 target ctx ∧
     treeExpAccFrom T16 target ctx root64 ≤ treeExpAccFrom T64 target ctx root64) ∧
    (∀ k : Fin 64, k.val ≠ 0 → T16.active k = false → T64.active k = true →
      0 < nodeReachProb T64 target ctx k →
      expectedAccLen T16 target ctx < expectedAccLen T64 target ctx) ∧
    (IsTrie T64 → ∀ greedyNext : List (Fin V) → Fin V,
      (omnitrie64GreedyVerify T16 greedyNext ctx).length ≤
      (omnitrie64GreedyVerify T64 greedyNext ctx).length) := by
  have hrewrite : expectedAccLen T16 target ctx =
      finSum 64 (fun i => if decide (i.val ≠ 0) && T16.active i then nodeReachProb T64 target ctx i else 0) := by
    unfold expectedAccLen
    apply finSum_congr
    intro i
    cases hact : T16.active i with
    | false => simp
    | true =>
        by_cases h0 : i.val = 0
        · simp [h0]
        · have hcond : (decide (i.val ≠ 0) && true) = true := by simp [h0]
          simp only [hcond, ↓reduceIte]
          unfold nodeReachProb
          rw [hsub.pathTokens_eq i hact]
  have hmask_imp : ∀ i : Fin 64,
      (decide (i.val ≠ 0) && T16.active i) = true →
      (decide (i.val ≠ 0) && T64.active i) = true := by
    intro i hi
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hi ⊢
    exact ⟨hi.1, hsub.active_sub i hi.2⟩
  have hle : expectedAccLen T16 target ctx ≤ expectedAccLen T64 target ctx := by
    rw [hrewrite]
    unfold expectedAccLen
    apply finSum_le_finSum
    intro i
    cases h1 : (decide (i.val ≠ 0) && T16.active i) with
    | false =>
        cases h2 : (decide (i.val ≠ 0) && T64.active i) with
        | false => exact Q.le_refl 0
        | true => exact nodeReachProb_nonneg T64 ht ctx i
    | true =>
        have h2 := hmask_imp i h1
        simp only [h2, ↓reduceIte]
        exact Q.le_refl _
  refine ⟨⟨hle, ?_⟩, ?_, ?_⟩
  · rw [omnitrie64_treeExpAcc_eq_sum_reachProb T16 target ctx,
        omnitrie64_treeExpAcc_eq_sum_reachProb T64 target ctx]
    exact hle
  · intro k hk0 hk16 hk64 hkpos
    rw [hrewrite]
    unfold expectedAccLen
    exact finSum_lt_of_mask_strict (n := 64)
      (m1 := fun i => decide (i.val ≠ 0) && T16.active i)
      (m2 := fun i => decide (i.val ≠ 0) && T64.active i)
      (f := nodeReachProb T64 target ctx)
      (nodeReachProb_nonneg T64 ht ctx) hmask_imp k
      (by simp [hk16]) (by simp [hk0, hk64]) hkpos
  · intro htrie greedyNext
    have hall : ∀ d (u : Fin 64), 64 - u.val = d → T16.active u = true →
        (omnitrie64GreedyVerifyFrom T16 greedyNext ctx u).length ≤
        (omnitrie64GreedyVerifyFrom T64 greedyNext ctx u).length := by
      apply natStrongInd
      intro d ih u hrem hu_act
      rw [omnitrie64GreedyVerifyFrom_unfold T16, omnitrie64GreedyVerifyFrom_unfold T64]
      dsimp only
      have hpath_eq := hsub.pathTokens_eq u hu_act
      rw [hpath_eq]
      cases h1 : findMatchingChild T16 u (greedyNext (ctx ++ pathTokens T64 u)) with
      | none =>
          simp only [List.length_singleton]
          cases h2 : findMatchingChild T64 u (greedyNext (ctx ++ pathTokens T64 u)) with
          | none => exact Nat.le_refl 1
          | some _ =>
              simp only [List.length_cons]
              exact Nat.succ_le_succ (Nat.zero_le _)
      | some c1 =>
          have ⟨hc1_mem, hc1_tok⟩ := findMatchingChild_some T16 u _ c1 h1
          have ⟨hc1_ne, hc1_act, hc1_par⟩ := (mem_childrenOf_iff T16 u c1).mp hc1_mem
          have hc1_mem64 : c1 ∈ childrenOf T64 u :=
            (mem_childrenOf_iff T64 u c1).mpr
              ⟨hc1_ne, hsub.active_sub c1 hc1_act, (hsub.parent_eq c1 hc1_act).symm.trans hc1_par⟩
          have hc1_tok64 : T64.tok c1 = greedyNext (ctx ++ pathTokens T64 u) :=
            (hsub.tok_eq c1 hc1_act).symm.trans hc1_tok
          cases h2 : findMatchingChild T64 u (greedyNext (ctx ++ pathTokens T64 u)) with
          | none =>
              exfalso
              exact (findMatchingChild_none_iff T64 u _).mp h2 c1 hc1_mem64 hc1_tok64
          | some c2 =>
              have ⟨hc2_mem, hc2_tok⟩ := findMatchingChild_some T64 u _ c2 h2
              have ⟨hc2_ne, hc2_act, hc2_par⟩ := (mem_childrenOf_iff T64 u c2).mp hc2_mem
              have hc12 : c1 = c2 :=
                htrie c1 c2 hc1_ne hc2_ne (hsub.active_sub c1 hc1_act) hc2_act
                  (((hsub.parent_eq c1 hc1_act).symm.trans hc1_par).trans hc2_par.symm)
                  (hc1_tok64.trans hc2_tok.symm)
              subst hc12
              have hgt : u.val < c1.val := childrenOf_gt T16 hc1_mem
              have hlt_rem : 64 - c1.val < d := by have := c1.isLt; omega
              simp only [List.length_cons]
              exact Nat.succ_le_succ (ih (64 - c1.val) hlt_rem c1 rfl hc1_act)
    exact hall (64 - root64.val) root64 rfl T16.root_active
-- ============================================================================
-- Section 2: Theorem 2 -- `GraphedWarpPda-DFlashFusion` Constrained Soundness
--            & `0.000000 KL` Conditional Parity
-- ============================================================================

/-- Maximum PDA stack depth in `strata_glimmer_warp_pda.cuh` (8 x 8-bit register stack). -/
def WARP_PDA_MAX_STACK_DEPTH : Nat := 8

/-- Maximum fused splice + DFlash verification budget (`M <= 54`). -/
def WARP_PDA_MAX_SPLICE_M : Nat := 54

/-- Configuration `(state, stack)` of a deterministic pushdown automaton. -/
structure PdaConfig (S Γ : Type) where
  state : S
  stack : List Γ

/-- Deterministic bounded-stack PDA over vocabulary `Fin V`.
    `step cfg t = some cfg'` iff token `t` is grammar-admissible from `cfg`
    and preserves the bounded stack invariant `stack.length <= maxStackDepth`. -/
structure DetPda (V : Nat) (S Γ : Type) where
  maxStackDepth : Nat
  step          : PdaConfig S Γ → Fin V → Option (PdaConfig S Γ)
  stack_bounded : ∀ cfg t cfg',
    cfg.stack.length ≤ maxStackDepth →
    step cfg t = some cfg' →
    cfg'.stack.length ≤ maxStackDepth

/-- Decidable token admissibility `t in Valid(cfg)`. -/
def pdaValid {V : Nat} {S Γ : Type} (pda : DetPda V S Γ)
    (cfg : PdaConfig S Γ) (t : Fin V) : Bool :=
  (pda.step cfg t).isSome

/-- Exact list of all grammar-admissible tokens `Valid(cfg)` over `Fin V`. -/
def pdaValidList {V : Nat} {S Γ : Type} (pda : DetPda V S Γ)
    (cfg : PdaConfig S Γ) : List (Fin V) :=
  (List.finRange V).filter (pdaValid pda cfg)

/-- Exact cardinality `|Valid(cfg)|`. -/
def pdaValidCount {V : Nat} {S Γ : Type} (pda : DetPda V S Γ)
    (cfg : PdaConfig S Γ) : Nat :=
  (pdaValidList pda cfg).length

/-- Dead-end configuration predicate `Valid(cfg) == empty`. -/
def IsEmptyValid {V : Nat} {S Γ : Type} (pda : DetPda V S Γ)
    (cfg : PdaConfig S Γ) : Prop :=
  ∀ t : Fin V, pdaValid pda cfg t = false

/-- Forced-splice predicate `Valid(cfg) == {t*}` (`|Valid(cfg)| == 1`). -/
def IsForcedUnique {V : Nat} {S Γ : Type} (pda : DetPda V S Γ)
    (cfg : PdaConfig S Γ) (tStar : Fin V) : Prop :=
  pdaValid pda cfg tStar = true ∧ ∀ t : Fin V, pdaValid pda cfg t = true → t = tStar

/-- Executable forced-token detector returning `some t*` iff `Valid(cfg) == {t*}`. -/
def pdaForcedToken? {V : Nat} {S Γ : Type} (pda : DetPda V S Γ)
    (cfg : PdaConfig S Γ) : Option (Fin V) :=
  match pdaValidList pda cfg with
  | [t] => some t
  | _   => none

theorem mem_pdaValidList_iff {V : Nat} {S Γ : Type} (pda : DetPda V S Γ)
    (cfg : PdaConfig S Γ) (t : Fin V) :
    t ∈ pdaValidList pda cfg ↔ pdaValid pda cfg t = true := by
  unfold pdaValidList
  rw [List.mem_filter]
  simp [List.mem_finRange]

theorem pdaValidList_nodup {V : Nat} {S Γ : Type} (pda : DetPda V S Γ)
    (cfg : PdaConfig S Γ) : (pdaValidList pda cfg).Nodup :=
  (List.nodup_finRange V).filter _

/-- **Theorem 2A (Exact Cardinality & Executable Forced-Token Characterization):**
    1. `|Valid(cfg)| = 0 <-> Valid(cfg) == empty`.
    2. `t* in Valid(cfg) /\ |Valid(cfg)| = 1 <-> Valid(cfg) == {t*}`.
    3. `pdaForcedToken? pda cfg = some t* <-> Valid(cfg) == {t*}`. -/
theorem pda_validCount_characterization {V : Nat} {S Γ : Type} (pda : DetPda V S Γ)
    (cfg : PdaConfig S Γ) :
    (pdaValidCount pda cfg = 0 ↔ IsEmptyValid pda cfg) ∧
    (∀ tStar : Fin V, (pdaValid pda cfg tStar = true ∧ pdaValidCount pda cfg = 1) ↔
      IsForcedUnique pda cfg tStar) ∧
    (∀ tStar : Fin V, pdaForcedToken? pda cfg = some tStar ↔ IsForcedUnique pda cfg tStar) := by
  have hempty : pdaValidCount pda cfg = 0 ↔ IsEmptyValid pda cfg := by
    unfold pdaValidCount IsEmptyValid
    rw [List.length_eq_zero_iff]
    constructor
    · intro hnil t
      cases hv : pdaValid pda cfg t with
      | false => rfl
      | true =>
          have hmem : t ∈ pdaValidList pda cfg := (mem_pdaValidList_iff pda cfg t).mpr hv
          rw [hnil] at hmem
          cases hmem
    · intro hall
      cases hlist : pdaValidList pda cfg with
      | nil => rfl
      | cons a as =>
          have hmem : a ∈ pdaValidList pda cfg := by rw [hlist]; exact List.Mem.head as
          have hv := (mem_pdaValidList_iff pda cfg a).mp hmem
          rw [hall a] at hv
          cases hv
  have hsingle : ∀ tStar : Fin V,
      pdaValidList pda cfg = [tStar] ↔ IsForcedUnique pda cfg tStar := by
    intro tStar
    constructor
    · intro heq
      refine ⟨(mem_pdaValidList_iff pda cfg tStar).mp (by rw [heq]; exact List.Mem.head []), ?_⟩
      intro t ht
      have hmem : t ∈ pdaValidList pda cfg := (mem_pdaValidList_iff pda cfg t).mpr ht
      rw [heq, List.mem_singleton] at hmem
      exact hmem
    · intro ⟨hvalid, huniq⟩
      have hnodup := pdaValidList_nodup pda cfg
      have hmemStar : tStar ∈ pdaValidList pda cfg := (mem_pdaValidList_iff pda cfg tStar).mpr hvalid
      cases hlist : pdaValidList pda cfg with
      | nil => rw [hlist] at hmemStar; cases hmemStar
      | cons a as =>
          have ha_mem : a ∈ pdaValidList pda cfg := by rw [hlist]; exact List.Mem.head as
          have ha_eq : a = tStar := huniq a ((mem_pdaValidList_iff pda cfg a).mp ha_mem)
          subst ha_eq
          cases as with
          | nil => rfl
          | cons b bs =>
              have hb_mem : b ∈ pdaValidList pda cfg := by
                rw [hlist]; exact List.Mem.tail a (List.Mem.head bs)
              have hb_eq : b = a := huniq b ((mem_pdaValidList_iff pda cfg b).mp hb_mem)
              rw [hlist] at hnodup
              have hnot := (List.nodup_cons.mp hnodup).1
              exact absurd (hb_eq ▸ List.Mem.head bs) hnot
  refine ⟨hempty, ?_, ?_⟩
  · intro tStar
    constructor
    · intro ⟨hv, hcnt⟩
      unfold pdaValidCount at hcnt
      cases hlist : pdaValidList pda cfg with
      | nil => rw [hlist] at hcnt; simp at hcnt
      | cons a as =>
          cases as with
          | nil =>
              have hmemStar : tStar ∈ pdaValidList pda cfg := (mem_pdaValidList_iff pda cfg tStar).mpr hv
              rw [hlist, List.mem_singleton] at hmemStar
              subst hmemStar
              exact (hsingle tStar).mp hlist
          | cons b bs =>
              rw [hlist] at hcnt; simp at hcnt
    · intro huniq
      have hlist := (hsingle tStar).mpr huniq
      exact ⟨huniq.1, by unfold pdaValidCount; rw [hlist]; rfl⟩
  · intro tStar
    unfold pdaForcedToken?
    rw [← hsingle tStar]
    cases hlist : pdaValidList pda cfg with
    | nil => simp
    | cons a as =>
        cases as with
        | nil => simp
        | cons b bs => simp

/-- Multi-step execution of a deterministic PDA over token sequence `seq`. -/
def runPda {V : Nat} {S Γ : Type} (pda : DetPda V S Γ)
    (cfg : PdaConfig S Γ) : List (Fin V) → Option (PdaConfig S Γ)
  | []      => some cfg
  | t :: ts =>
      match pda.step cfg t with
      | none      => none
      | some cfg' => runPda pda cfg' ts

/-- Prefix language membership `seq in L_prefix(pda, cfg)`. -/
def inPdaLang {V : Nat} {S Γ : Type} (pda : DetPda V S Γ)
    (cfg : PdaConfig S Γ) (seq : List (Fin V)) : Bool :=
  (runPda pda cfg seq).isSome

theorem runPda_stack_bounded {V : Nat} {S Γ : Type} (pda : DetPda V S Γ) :
    ∀ (seq : List (Fin V)) (cfg cfg' : PdaConfig S Γ),
      cfg.stack.length ≤ pda.maxStackDepth →
      runPda pda cfg seq = some cfg' →
      cfg'.stack.length ≤ pda.maxStackDepth
  | [], cfg, cfg', hlen, hrun => by
      simp only [runPda, Option.some.injEq] at hrun
      exact hrun ▸ hlen
  | t :: ts, cfg, cfg', hlen, hrun => by
      simp only [runPda] at hrun
      cases hstep : pda.step cfg t with
      | none => rw [hstep] at hrun; cases hrun
      | some cfg1 =>
          rw [hstep] at hrun
          exact runPda_stack_bounded pda ts cfg1 cfg'
            (pda.stack_bounded cfg t cfg1 hlen hstep) hrun

theorem runPda_append {V : Nat} {S Γ : Type} (pda : DetPda V S Γ)
    (cfg : PdaConfig S Γ) (xs ys : List (Fin V)) :
    runPda pda cfg (xs ++ ys) =
      match runPda pda cfg xs with
      | none      => none
      | some cfg1 => runPda pda cfg1 ys := by
  induction xs generalizing cfg with
  | nil => simp [runPda]
  | cons t ts ih =>
      simp only [List.cons_append, runPda]
      cases pda.step cfg t with
      | none => rfl
      | some cfg1 => exact ih cfg1

-- ----------------------------------------------------------------------------
-- 2.2 Masked Target Distribution & Forced-Splice `0.000000 KL` Conditional Parity
-- ----------------------------------------------------------------------------

/-- Total target probability mass over admissible tokens `Z_valid = sum_{t in Valid(cfg)} p(t)`. -/
def validMass {V : Nat} {S Γ : Type} (pda : DetPda V S Γ)
    (cfg : PdaConfig S Γ) (p : Fin V → Q) : Q :=
  finSum V (fun t => if pdaValid pda cfg t then p t else 0)

/-- Full masked target conditional distribution `P(t | t in Valid(cfg))`. -/
def maskedTargetDist {V : Nat} {S Γ : Type} (pda : DetPda V S Γ)
    (cfg : PdaConfig S Γ) (p : Fin V → Q) (t : Fin V) : Q :=
  if pdaValid pda cfg t then p t / validMass pda cfg p else 0

/-- **Theorem 2B (Masked Target Conditional Distribution Validity & Support):**
    Whenever `0 < validMass pda cfg p`, `maskedTargetDist pda cfg p` is a valid probability
    distribution supported strictly on `Valid(cfg)`. -/
theorem maskedTargetDist_isProbDist_and_support {V : Nat} {S Γ : Type}
    (pda : DetPda V S Γ) (cfg : PdaConfig S Γ) {p : Fin V → Q}
    (hp : IsProbDist p) (hpos : 0 < validMass pda cfg p) :
    IsProbDist (maskedTargetDist pda cfg p) ∧
    (∀ t : Fin V, pdaValid pda cfg t = false → maskedTargetDist pda cfg p t = 0) := by
  refine ⟨⟨fun t => ?_, ?_⟩, fun t ht => by unfold maskedTargetDist; simp [ht]⟩
  · unfold maskedTargetDist
    split
    · exact Q.div_nonneg (hp.1 t) hpos
    · exact Q.le_refl 0
  · unfold maskedTargetDist
    have hcongr :
        finSum V (fun t => if pdaValid pda cfg t = true then p t / validMass pda cfg p else 0) =
        finSum V (fun t => (if pdaValid pda cfg t = true then p t else 0) / validMass pda cfg p) := by
      apply finSum_congr
      intro t
      cases pdaValid pda cfg t <;> simp [Q.zero_div]
    rw [hcongr, finSum_div_right]
    exact Q.div_self (Q.ne_of_gt hpos)

/-- **Theorem 2C (Forced-Splice Exact `0.000000 KL` Single-Step Conditional Parity):**
    Whenever `Valid(cfg) == {t*}` (`|Valid(cfg)| == 1`) and `0 < p t*`, deterministically
    splicing `t*` without sampling yields the EXACT same conditional distribution as full
    masked target decoding (`pointDist t* = maskedTargetDist pda cfg p`, `TV = 0`, `KL = 0`). -/
theorem pda_forced_splice_exact_zero_kl_parity {V : Nat} {S Γ : Type}
    (pda : DetPda V S Γ) (cfg : PdaConfig S Γ) {p : Fin V → Q} {tStar : Fin V}
    (huniq : IsForcedUnique pda cfg tStar) (hpPos : 0 < p tStar) :
    validMass pda cfg p = p tStar ∧
    (∀ t : Fin V, pointDist tStar t = maskedTargetDist pda cfg p t) ∧
    tvDist (pointDist tStar) (maskedTargetDist pda cfg p) = 0 ∧
    (∀ klTerm : Q → Q → Q, (∀ x, klTerm x x = 0) →
      klDiv klTerm (pointDist tStar) (maskedTargetDist pda cfg p) = 0) := by
  have hmass : validMass pda cfg p = p tStar := by
    unfold validMass
    have hcongr :
        finSum V (fun t => if pdaValid pda cfg t = true then p t else 0) =
        finSum V (fun t => if t = tStar then p tStar else 0) := by
      apply finSum_congr
      intro t
      by_cases ht : t = tStar
      · subst ht; simp [huniq.1]
      · have hinv : pdaValid pda cfg t = false := by
          cases hv : pdaValid pda cfg t with
          | false => rfl
          | true => exact absurd (huniq.2 t hv) ht
        simp [ht, hinv]
    rw [hcongr, finSum_pointMass]
  have hpt : ∀ t : Fin V, pointDist tStar t = maskedTargetDist pda cfg p t := by
    intro t
    unfold pointDist maskedTargetDist
    by_cases ht : t = tStar
    · subst ht
      simp only [↓reduceIte, huniq.1, hmass]
      exact (Q.div_self (Q.ne_of_gt hpPos)).symm
    · have hinv : pdaValid pda cfg t = false := by
        cases hv : pdaValid pda cfg t with
        | false => rfl
        | true => exact absurd (huniq.2 t hv) ht
      simp [ht, hinv]
  have hfun : pointDist tStar = maskedTargetDist pda cfg p := funext hpt
  refine ⟨hmass, hpt, ?_, ?_⟩
  · rw [hfun]; exact tvDist_self _
  · intro klTerm hrefl; rw [hfun]; exact klDiv_self klTerm hrefl _

/-- **Theorem 2D (Grammar-Validated DFlash Masked Coupling Exactness & Zero-Invalid Leakage):**
    Verifying ANY draft distribution `q` (`IsProbDist q`, masked or unmasked) via exact residual
    coupling against `maskedTargetDist pda cfg p` yields:
    1. Exact conditional marginal `marginal1 = maskedTargetDist` (`TV = 0`, `0.000000 KL`).
    2. Strict zero mass on EVERY invalid token `t notin Valid(cfg)`:
       `acceptProb = 0`, `normRes = 0`, and `marginal1 = 0`. -/
theorem pda_dflash_masked_coupling_exact_and_sound {V : Nat} {S Γ : Type}
    (pda : DetPda V S Γ) (cfg : PdaConfig S Γ) {p q : Fin V → Q}
    (hp : IsProbDist p) (hq : IsProbDist q) (hpos : 0 < validMass pda cfg p) :
    let pm := maskedTargetDist pda cfg p
    (∀ t : Fin V, marginal1 pm q t = pm t) ∧
    tvDist (marginal1 pm q) pm = 0 ∧
    (∀ klTerm : Q → Q → Q, (∀ x, klTerm x x = 0) → klDiv klTerm (marginal1 pm q) pm = 0) ∧
    (∀ t : Fin V, pdaValid pda cfg t = false →
      acceptProb pm q t = 0 ∧ normRes pm q t = 0 ∧ marginal1 pm q t = 0) := by
  have ⟨hpm_dist, hpm_supp⟩ := maskedTargetDist_isProbDist_and_support pda cfg hp hpos
  have hcoup := spectr_single_coupling_exact_marginal hpm_dist hq
  refine ⟨hcoup.1, hcoup.2.1, hcoup.2.2, ?_⟩
  intro t ht
  have hpm0 : maskedTargetDist pda cfg p t = 0 := hpm_supp t ht
  have hacc0 : acceptProb (maskedTargetDist pda cfg p) q t = 0 := by
    unfold acceptProb
    split
    · rfl
    · rw [hpm0, Q.zero_div, Q.min_eq_right (Q.le_of_lt Q.zero_lt_one)]
  have hres0 : normRes (maskedTargetDist pda cfg p) q t = 0 := by
    unfold normRes unnormRes
    have hle : (0 : Q) - q t ≤ 0 := by
      have hneg := Q.add_le_add_right (-q t) (hq.1 t)
      rw [Q.add_neg_self] at hneg
      simpa [Q.sub_eq_add_neg, Q.zero_add] using hneg
    rw [hpm0, Q.posPart_eq_zero hle, Q.zero_div]
  have hmarg0 : marginal1 (maskedTargetDist pda cfg p) q t = 0 := by
    rw [hcoup.1 t, hpm0]
  exact ⟨hacc0, hres0, hmarg0⟩

-- ----------------------------------------------------------------------------
-- 2.3 Global Conditional Distribution `P(x | x in L(PDA))` & Multi-Step Fusion
-- ----------------------------------------------------------------------------

/-- Global Bayes conditional distribution `P(x | x in L)` over a finite sequence universe `Omega`. -/
def globalCondLangDist {V : Nat} (Omega : List (List (Fin V)))
    (inLang : List (Fin V) → Bool) (pSeq : List (Fin V) → Q) (x : List (Fin V)) : Q :=
  if inLang x then
    pSeq x / listSumQ (fun y => if inLang y then pSeq y else 0) Omega
  else 0

/-- **Theorem 2E (Global Conditional `P(x | x in L(PDA))` Exact Forced-Splice Invariance):**
    Consider ANY finite suffix universe `Suffixes` and full sequence universe
    `Omega = { (t :: s) | t : Fin V, s in Suffixes }` (or any list `Omega` of non-empty
    sequences whose `t*`-prefixed slice is `S_star`).
    When `Valid(cfg0) == {t*}` (`pda.step cfg0 t* = some cfg1`) and `0 < target ctx t*`:
    1. Every sequence starting with `t != t*` has conditional probability `0`.
    2. For every sequence `t* :: rest`, the target factor `target ctx t*` cancels identically
       between numerator and normalizing partition function, so
       `P(t* :: rest | x in L(pda, cfg0)) = P(rest | rest in L(pda, cfg1), ctx ++ [t*])`
       (`0.000000 KL` exact equivalence to full global conditional decoding!). -/
theorem pda_global_conditional_forced_splice_zero_kl {V : Nat} {S Γ : Type}
    (pda : DetPda V S Γ) (target : List (Fin V) → Fin V → Q)
    (cfg0 cfg1 : PdaConfig S Γ) (ctx : List (Fin V)) (tStar : Fin V)
    (huniq : IsForcedUnique pda cfg0 tStar)
    (hstep : pda.step cfg0 tStar = some cfg1)
    (hpPos : 0 < target ctx tStar)
    (Suffixes : List (List (Fin V))) :
    let Omega := (List.finRange V).flatMap (fun t => Suffixes.map (fun s => t :: s))
    (∀ (t : Fin V) (rest : List (Fin V)), t ≠ tStar →
      globalCondLangDist Omega (inPdaLang pda cfg0) (arSeqProb target ctx) (t :: rest) = 0) ∧
    (∀ rest : List (Fin V),
      globalCondLangDist Omega (inPdaLang pda cfg0) (arSeqProb target ctx) (tStar :: rest) =
      globalCondLangDist Suffixes (inPdaLang pda cfg1) (arSeqProb target (ctx ++ [tStar])) rest) := by
  intro Omega
  have hlang_ne : ∀ (t : Fin V) (rest : List (Fin V)), t ≠ tStar →
      inPdaLang pda cfg0 (t :: rest) = false := by
    intro t rest hne
    unfold inPdaLang runPda
    cases hs : pda.step cfg0 t with
    | none => rfl
    | some cfg' =>
        have hv : pdaValid pda cfg0 t = true := by unfold pdaValid; simp [hs]
        exact absurd (huniq.2 t hv) hne
  have hlang_star : ∀ rest : List (Fin V),
      inPdaLang pda cfg0 (tStar :: rest) = inPdaLang pda cfg1 rest := by
    intro rest
    unfold inPdaLang
    simp only [runPda, hstep]
  have hmap_cons : ∀ (t : Fin V) (l : List (List (Fin V))) (f : List (Fin V) → Q),
      listSumQ f (l.map (fun s => t :: s)) = listSumQ (fun s => f (t :: s)) l := by
    intro t l f
    induction l with
    | nil => rfl
    | cons s ss ihs => simp [listSumQ, ihs]
  have hflat : ∀ (ts : List (Fin V)) (f : List (Fin V) → Q),
      listSumQ f (ts.flatMap (fun t => Suffixes.map (fun s => t :: s))) =
      listSumQ (fun t => listSumQ (fun s => f (t :: s)) Suffixes) ts := by
    intro ts f
    induction ts with
    | nil => rfl
    | cons t rest ih =>
        simp only [List.flatMap_cons, listSumQ_append, listSumQ, ih, hmap_cons]
  have hZ :
      listSumQ (fun y => if inPdaLang pda cfg0 y then arSeqProb target ctx y else 0) Omega =
      target ctx tStar *
        listSumQ (fun s => if inPdaLang pda cfg1 s then arSeqProb target (ctx ++ [tStar]) s else 0) Suffixes := by
    show listSumQ _ ((List.finRange V).flatMap (fun t => Suffixes.map (fun s => t :: s))) = _
    rw [hflat, ← finSum_eq_listSumQ_finRange]
    have hcongr :
        finSum V (fun t => listSumQ (fun s => if inPdaLang pda cfg0 (t :: s) then arSeqProb target ctx (t :: s) else 0) Suffixes) =
        finSum V (fun t => if t = tStar then
          target ctx tStar *
            listSumQ (fun s => if inPdaLang pda cfg1 s then arSeqProb target (ctx ++ [tStar]) s else 0) Suffixes
          else 0) := by
      apply finSum_congr
      intro t
      by_cases ht : t = tStar
      · subst ht
        simp only [↓reduceIte, ← listSumQ_mul_left]
        apply listSumQ_congr
        intro s _
        rw [hlang_star s]
        cases inPdaLang pda cfg1 s <;> simp [arSeqProb, Q.mul_zero]
      · simp only [ht, ↓reduceIte]
        rw [listSumQ_congr (g := fun _ => (0 : Q)) (fun s _ => by simp [hlang_ne t s ht]),
            listSumQ_zero]
    rw [hcongr, finSum_pointMass]
  refine ⟨fun t rest hne => by unfold globalCondLangDist; simp [hlang_ne t rest hne], ?_⟩
  intro rest
  unfold globalCondLangDist
  rw [hlang_star rest, hZ]
  cases inPdaLang pda cfg1 rest with
  | false => rfl
  | true =>
      simp only [↓reduceIte, arSeqProb]
      let Z1 := listSumQ (fun s => if inPdaLang pda cfg1 s then arSeqProb target (ctx ++ [tStar]) s else 0) Suffixes
      show (target ctx tStar * arSeqProb target (ctx ++ [tStar]) rest) / (target ctx tStar * Z1) =
           arSeqProb target (ctx ++ [tStar]) rest / Z1
      have hpne : target ctx tStar ≠ 0 := Q.ne_of_gt hpPos
      by_cases hz1 : Z1 = 0
      · rw [hz1, Q.mul_zero]
        simp only [Q.div_eq_mul_inv]
        have hinv0 : Q.inv (0 : Q) = 0 := by
          apply Quotient.sound
          show RawRat.eqv (RawRat.inv (RawRat.ofNat 0)) (RawRat.ofNat 0)
          simp [RawRat.inv, RawRat.eqv, RawRat.ofNat, RawRat.ofInt]
        rw [hinv0, Q.mul_zero, Q.mul_zero]
      · -- (a * b) / (a * c) = b / c for a != 0, c != 0
        have hmul_ne : target ctx tStar * Z1 ≠ 0 := by
          intro h0
          have h1 := congrArg (fun x => Q.inv (target ctx tStar) * x) h0
          rw [← Q.mul_assoc, Q.inv_mul_cancel hpne, Q.one_mul, Q.mul_zero] at h1
          exact hz1 h1
        have hcancel :
            (target ctx tStar * arSeqProb target (ctx ++ [tStar]) rest) / (target ctx tStar * Z1) * Z1 =
            arSeqProb target (ctx ++ [tStar]) rest := by
          have hleft :
              target ctx tStar *
                (((target ctx tStar * arSeqProb target (ctx ++ [tStar]) rest) /
                  (target ctx tStar * Z1)) * Z1) =
              target ctx tStar * arSeqProb target (ctx ++ [tStar]) rest := by
            calc target ctx tStar *
                    (((target ctx tStar * arSeqProb target (ctx ++ [tStar]) rest) /
                      (target ctx tStar * Z1)) * Z1)
                = ((target ctx tStar * arSeqProb target (ctx ++ [tStar]) rest) /
                    (target ctx tStar * Z1)) * (target ctx tStar * Z1) := by
                    rw [Q.mul_comm (target ctx tStar), Q.mul_assoc, Q.mul_comm Z1 (target ctx tStar)]
              _ = target ctx tStar * arSeqProb target (ctx ++ [tStar]) rest :=
                    Q.div_mul_cancel hmul_ne
          have hinv := congrArg (fun x => Q.inv (target ctx tStar) * x) hleft
          rw [← Q.mul_assoc, Q.inv_mul_cancel hpne, Q.one_mul,
              ← Q.mul_assoc, Q.inv_mul_cancel hpne, Q.one_mul] at hinv
          exact hinv
        calc (target ctx tStar * arSeqProb target (ctx ++ [tStar]) rest) / (target ctx tStar * Z1)
            = (((target ctx tStar * arSeqProb target (ctx ++ [tStar]) rest) /
                (target ctx tStar * Z1)) * Z1) / Z1 := (Q.mul_div_cancel hz1).symm
          _ = arSeqProb target (ctx ++ [tStar]) rest / Z1 := by rw [hcancel]

/-- Step kind in a mixed `GraphedWarpPda-DFlashFusion` schedule. -/
inductive FusionPlanStep (V : Nat) where
  | forcedSplice
  | dflashDraft (q : Fin V → Q)

/-- Full masked autoregressive sequence probability `P_masked(seq | cfg, ctx)`. -/
def maskedArSeqProb {V : Nat} {S Γ : Type} (pda : DetPda V S Γ)
    (target : List (Fin V) → Fin V → Q)
    (cfg : PdaConfig S Γ) (ctx : List (Fin V)) : List (Fin V) → Q
  | []      => 1
  | t :: ts =>
      match pda.step cfg t with
      | none      => 0
      | some cfg' =>
          maskedTargetDist pda cfg (target ctx) t *
          maskedArSeqProb pda target cfg' (ctx ++ [t]) ts

/-- Per-step distribution of `GraphedWarpPda-DFlashFusion`:
    - On `.forcedSplice`: if `pdaForcedToken? pda cfg = some t*`, splices `pointDist t*`
      without sampling; otherwise falls back to `maskedTargetDist`.
    - On `.dflashDraft q`: runs exact residual coupling `marginal1 (maskedTargetDist ...) q`. -/
def fusedStepDist {V : Nat} {S Γ : Type} (pda : DetPda V S Γ)
    (cfg : PdaConfig S Γ) (p : Fin V → Q) : FusionPlanStep V → Fin V → Q
  | .forcedSplice =>
      match pdaForcedToken? pda cfg with
      | some tStar => pointDist tStar
      | none       => maskedTargetDist pda cfg p
  | .dflashDraft q =>
      marginal1 (maskedTargetDist pda cfg p) q

/-- Multi-step joint sequence probability of `GraphedWarpPda-DFlashFusion` across an
    arbitrary mixed `[forced + grammar-validated DFlash]` schedule. -/
def fusedPdaSeqProb {V : Nat} {S Γ : Type} (pda : DetPda V S Γ)
    (target : List (Fin V) → Fin V → Q)
    (cfg : PdaConfig S Γ) (ctx : List (Fin V)) :
    List (FusionPlanStep V) → List (Fin V) → Q
  | _, [] => 1
  | [], t :: ts => maskedArSeqProb pda target cfg ctx (t :: ts)
  | st :: planRest, t :: ts =>
      match pda.step cfg t with
      | none      => 0
      | some cfg' =>
          fusedStepDist pda cfg (target ctx) st t *
          fusedPdaSeqProb pda target cfg' (ctx ++ [t]) planRest ts

/-- **Theorem 2F (`GraphedWarpPda-DFlashFusion` Multi-Step `0.000000 KL` Conditional Parity):**
    Over ANY mixed `[forced + grammar-validated DFlash]` schedule `plan`, every token step and
    every finite-horizon sequence `seq` has the EXACT same probability as full masked
    autoregressive decoding (`fusedPdaSeqProb = maskedArSeqProb`, `TV = 0`, `0.000000 KL`). -/
theorem graphed_warp_pda_dflash_fusion_multistep_zero_kl {V : Nat} {S Γ : Type}
    (pda : DetPda V S Γ) (target : List (Fin V) → Fin V → Q)
    (ht : ∀ pref, IsProbDist (target pref))
    (hposMass : ∀ pref cfg, ¬ IsEmptyValid pda cfg → 0 < validMass pda cfg (target pref)) :
    ∀ (plan : List (FusionPlanStep V)),
      (∀ q, FusionPlanStep.dflashDraft q ∈ plan → IsProbDist q) →
      ∀ (cfg : PdaConfig S Γ) (ctx seq : List (Fin V)),
        fusedPdaSeqProb pda target cfg ctx plan seq =
        maskedArSeqProb pda target cfg ctx seq := by
  intro plan
  induction plan with
  | nil =>
      intro _ cfg ctx seq
      cases seq <;> rfl
  | cons st rest ih =>
      intro hq cfg ctx seq
      cases seq with
      | nil => rfl
      | cons t ts =>
          simp only [fusedPdaSeqProb, maskedArSeqProb]
          cases hstep : pda.step cfg t with
          | none => rfl
          | some cfg' =>
              have hnotEmpty : ¬ IsEmptyValid pda cfg := by
                intro hemp
                have hv : pdaValid pda cfg t = true := by unfold pdaValid; simp [hstep]
                rw [hemp t] at hv
                cases hv
              have hvmPos : 0 < validMass pda cfg (target ctx) := hposMass ctx cfg hnotEmpty
              have hstep_eq : fusedStepDist pda cfg (target ctx) st t =
                  maskedTargetDist pda cfg (target ctx) t := by
                cases st with
                | forcedSplice =>
                    simp only [fusedStepDist]
                    cases hf : pdaForcedToken? pda cfg with
                    | none => rfl
                    | some tStar =>
                        have huniq := (pda_validCount_characterization pda cfg).2.2 tStar |>.mp hf
                        have hmass_eq : validMass pda cfg (target ctx) = target ctx tStar := by
                          unfold validMass
                          have hcongr :
                              finSum V (fun u => if pdaValid pda cfg u = true then target ctx u else 0) =
                              finSum V (fun u => if u = tStar then target ctx tStar else 0) := by
                            apply finSum_congr
                            intro u
                            by_cases hu : u = tStar
                            · subst hu; simp [huniq.1]
                            · have hinv : pdaValid pda cfg u = false := by
                                cases hv : pdaValid pda cfg u with
                                | false => rfl
                                | true => exact absurd (huniq.2 u hv) hu
                              simp [hu, hinv]
                          rw [hcongr, finSum_pointMass]
                        have htPos : 0 < target ctx tStar := hmass_eq ▸ hvmPos
                        exact (pda_forced_splice_exact_zero_kl_parity pda cfg huniq htPos).2.1 t
                | dflashDraft q =>
                    simp only [fusedStepDist]
                    have hq_dist : IsProbDist q := hq q (List.Mem.head rest)
                    exact (pda_dflash_masked_coupling_exact_and_sound pda cfg (ht ctx) hq_dist hvmPos).1 t
              have hrest_q : ∀ q, FusionPlanStep.dflashDraft q ∈ rest → IsProbDist q :=
                fun q hm => hq q (List.Mem.tail st hm)
              dsimp only
              rw [hstep_eq, ih hrest_q cfg' (ctx ++ [t]) ts]

-- ----------------------------------------------------------------------------
-- 2.4 Executable Mixed `[Forced + Grammar-Validated DFlash]` Committer &
--     Fail-Closed Soundness on `Valid(s_m) == empty`
-- ----------------------------------------------------------------------------

/-- Concrete mixed proposal stream for one `GraphedWarpPda-DFlashFusion` round:
    either a forced-splice candidate token or a DFlash draft token paired with a
    target-masked residual fallback token. -/
inductive MixedProposal (V : Nat) where
  | forced (t : Fin V)
  | dflash (draftTok : Fin V) (fallbackTok : Fin V)

/-- Execution trace returned by the mixed PDA-DFlash verifier. -/
structure CommitTrace (V : Nat) (S Γ : Type) where
  committed        : List (Fin V)
  finalCfg         : PdaConfig S Γ
  haltedFailClosed : Bool

/-- Executable mixed `[forced + grammar-validated DFlash]` committer with strict
    fail-closed halt on `Valid(s_m) == empty` (`pdaValidCount == 0`) or any inadmissible step. -/
def execFusedPdaCommit {V : Nat} {S Γ : Type} (pda : DetPda V S Γ)
    (cfg : PdaConfig S Γ) : List (MixedProposal V) → CommitTrace V S Γ
  | [] =>
      if pdaValidCount pda cfg = 0 then
        ⟨[], cfg, true⟩
      else
        ⟨[], cfg, false⟩
  | prop :: rest =>
      if pdaValidCount pda cfg = 0 then
        ⟨[], cfg, true⟩
      else
        match prop with
        | .forced t =>
            match pdaForcedToken? pda cfg with
            | some tStar =>
                if t = tStar then
                  match pda.step cfg tStar with
                  | none      => ⟨[], cfg, true⟩
                  | some cfg' =>
                      let sub := execFusedPdaCommit pda cfg' rest
                      ⟨tStar :: sub.committed, sub.finalCfg, sub.haltedFailClosed⟩
                else
                  ⟨[], cfg, true⟩
            | none => ⟨[], cfg, true⟩
        | .dflash draftTok fallbackTok =>
            match pda.step cfg draftTok with
            | some cfg' =>
                let sub := execFusedPdaCommit pda cfg' rest
                ⟨draftTok :: sub.committed, sub.finalCfg, sub.haltedFailClosed⟩
            | none =>
                -- Draft rejected by grammar mask -> commit validated masked fallback and end round
                match pda.step cfg fallbackTok with
                | some cfg' => ⟨[fallbackTok], cfg', false⟩
                | none      => ⟨[], cfg, true⟩

/-- **Theorem 2G (`GraphedWarpPda-DFlashFusion` Strict Per-Token Validity & Fail-Closed Halt):**
    For ANY deterministic bounded-stack PDA `pda`, ANY well-formed initial configuration `cfg0`,
    and ANY (even adversarial) mixed `[forced + DFlash]` proposal batch `props`:
    1. Every committed token `t_m` at step `m` belongs strictly to `Valid(s_m)` where `s_m` is
       the running PDA configuration after the first `m` tokens (`s_m.stack.length <= maxStackDepth`).
    2. The entire committed prefix is accepted by `pda`: `runPda pda cfg0 tr.committed = some tr.finalCfg`
       and `tr.finalCfg.stack.length <= maxStackDepth`.
    3. Fail-closed halt on `Valid(s) == empty`: whenever `IsEmptyValid pda cfg0`, the verifier
       halts immediately (`haltedFailClosed = true`) and commits `0` tokens (`committed = []`). -/
theorem graphed_warp_pda_dflash_committed_sound_and_fail_closed {V : Nat} {S Γ : Type}
    (pda : DetPda V S Γ) :
    (∀ (props : List (MixedProposal V)) (cfg0 : PdaConfig S Γ),
      cfg0.stack.length ≤ pda.maxStackDepth →
      let tr := execFusedPdaCommit pda cfg0 props
      runPda pda cfg0 tr.committed = some tr.finalCfg ∧
      tr.finalCfg.stack.length ≤ pda.maxStackDepth ∧
      ∀ (m : Nat) (hm : m < tr.committed.length),
        ∃ sm : PdaConfig S Γ,
          runPda pda cfg0 (tr.committed.take m) = some sm ∧
          pdaValid pda sm (tr.committed[m]'hm) = true ∧
          sm.stack.length ≤ pda.maxStackDepth) ∧
    (∀ (props : List (MixedProposal V)) (cfg0 : PdaConfig S Γ),
      IsEmptyValid pda cfg0 →
      (execFusedPdaCommit pda cfg0 props).committed = [] ∧
      (execFusedPdaCommit pda cfg0 props).haltedFailClosed = true) := by
  have hrun_all : ∀ (props : List (MixedProposal V)) (cfg0 : PdaConfig S Γ),
      runPda pda cfg0 (execFusedPdaCommit pda cfg0 props).committed =
        some (execFusedPdaCommit pda cfg0 props).finalCfg := by
    intro props
    induction props with
    | nil =>
        intro cfg0
        unfold execFusedPdaCommit
        split <;> rfl
    | cons prop rest ih =>
        intro cfg0
        unfold execFusedPdaCommit
        split
        · rfl
        · cases prop with
          | forced t =>
              dsimp only
              cases hf : pdaForcedToken? pda cfg0 with
              | none => simp [runPda]
              | some tStar =>
                  dsimp only
                  by_cases heq : t = tStar
                  · simp only [heq, ↓reduceIte]
                    cases hs : pda.step cfg0 tStar with
                    | none => simp [runPda]
                    | some cfg' =>
                        simp only [runPda, hs]
                        exact ih cfg'
                  · simp only [heq, ↓reduceIte, runPda]
          | dflash draftTok fallbackTok =>
              dsimp only
              cases hs1 : pda.step cfg0 draftTok with
              | some cfg' =>
                  simp only [runPda, hs1]
                  exact ih cfg'
              | none =>
                  dsimp only
                  cases hs2 : pda.step cfg0 fallbackTok with
                  | some cfg' => simp [runPda, hs2]
                  | none => simp [runPda]
  -- General lemma: if `runPda pda cfg0 xs = some cfgFinal`, then EVERY index `m < xs.length` is strictly valid!
  have hvalid_of_run : ∀ (xs : List (Fin V)) (cfg0 cfgFinal : PdaConfig S Γ),
      cfg0.stack.length ≤ pda.maxStackDepth →
      runPda pda cfg0 xs = some cfgFinal →
      ∀ (m : Nat) (hm : m < xs.length),
        ∃ sm : PdaConfig S Γ,
          runPda pda cfg0 (xs.take m) = some sm ∧
          pdaValid pda sm (xs[m]'hm) = true ∧
          sm.stack.length ≤ pda.maxStackDepth := by
    intro xs
    induction xs with
    | nil => intro _ _ _ _ m hm; simp at hm
    | cons t ts ih =>
        intro cfg0 cfgFinal hlen hrun m hm
        simp only [runPda] at hrun
        cases hs : pda.step cfg0 t with
        | none => rw [hs] at hrun; cases hrun
        | some cfg1 =>
            rw [hs] at hrun
            cases m with
            | zero =>
                refine ⟨cfg0, rfl, ?_, hlen⟩
                unfold pdaValid
                simp [hs]
            | succ m' =>
                have hm' : m' < ts.length := Nat.lt_of_succ_lt_succ hm
                have hlen1 : cfg1.stack.length ≤ pda.maxStackDepth :=
                  pda.stack_bounded cfg0 t cfg1 hlen hs
                rcases ih cfg1 cfgFinal hlen1 hrun m' hm' with ⟨sm, hsm_run, hsm_val, hsm_len⟩
                refine ⟨sm, ?_, hsm_val, hsm_len⟩
                simp only [List.take_succ_cons, runPda, hs]
                exact hsm_run
  refine ⟨?_, ?_⟩
  · intro props cfg0 hlen
    have hrun := hrun_all props cfg0
    have hfin_len := runPda_stack_bounded pda _ cfg0 _ hlen hrun
    exact ⟨hrun, hfin_len, hvalid_of_run _ cfg0 _ hlen hrun⟩
  · intro props cfg0 hemp
    have hcnt0 : pdaValidCount pda cfg0 = 0 :=
      (pda_validCount_characterization pda cfg0).1.mpr hemp
    cases props with
    | nil => simp [execFusedPdaCommit, hcnt0]
    | cons prop rest => simp [execFusedPdaCommit, hcnt0]

-- ----------------------------------------------------------------------------
-- 2.5 Tightness Counterexample: Splicing with `|Valid(cfg)| >= 2` Breaks 0 KL
-- ----------------------------------------------------------------------------

/-- Concrete 2-token PDA where both tokens `{0, 1}` are admissible from state `0`. -/
def twoValidPda : DetPda 2 Unit Unit where
  maxStackDepth := 0
  step := fun cfg _ => some cfg
  stack_bounded := fun _ _ _ h hstep => by
    simp only [Option.some.injEq] at hstep
    exact hstep ▸ h

/-- **Theorem 2H (Tightness Counterexample -- Non-Unique Splicing Causes `TV = 1/2 > 0` KL Leak):**
    When `|Valid(cfg)| = 2` (two admissible tokens `{0, 1}` with uniform target `1/2, 1/2`),
    splicing token `0` produces `TV(pointDist 0, maskedTargetDist) = 1/2 > 0`, proving that
    `|Valid(cfg)| == 1` is mathematically necessary for `0.000000 KL` splicing. -/
theorem pda_nonunique_splice_kl_leak_counterexample :
    let cfg0 : PdaConfig Unit Unit := ⟨(), []⟩
    let p : Fin 2 → Q := fun _ => (1 : Q) / 2
    pdaValidCount twoValidPda cfg0 = 2 ∧
    0 < tvDist (pointDist ⟨0, by decide⟩) (maskedTargetDist twoValidPda cfg0 p) := by
  let cfg0 : PdaConfig Unit Unit := ⟨(), []⟩
  let p : Fin 2 → Q := fun _ => (1 : Q) / 2
  have hcnt : pdaValidCount twoValidPda cfg0 = 2 := by decide
  have hhalf : (1 : Q) / 2 + (1 : Q) / 2 = 1 := by
    rw [← Q.add_div, ← Q.two_eq_one_add_one]
    exact Q.div_self (Q.ne_of_gt Q.zero_lt_two)
  have hvm : validMass twoValidPda cfg0 p = 1 := by
    unfold validMass
    simp only [finSum, pdaValid, twoValidPda, Option.isSome_some, ↓reduceIte, Q.zero_add, p]
    exact hhalf
  have htv : tvDist (pointDist ⟨0, by decide⟩) (maskedTargetDist twoValidPda cfg0 p) = (1 : Q) / 2 := by
    unfold tvDist
    have hsum :
        finSum 2 (fun v => Q.abs (pointDist ⟨0, by decide⟩ v - maskedTargetDist twoValidPda cfg0 p v)) = 1 := by
      simp only [finSum, pointDist, maskedTargetDist, Q.zero_add, hvm, Q.div_one]
      have hv0 : pdaValid twoValidPda cfg0 ⟨0, by decide⟩ = true := rfl
      have hv1 : pdaValid twoValidPda cfg0 (Fin.last 1) = true := rfl
      have h0_eq : (Fin.last 0).castSucc = (⟨0, by decide⟩ : Fin 2) := rfl
      have h1_ne : (Fin.last 1 : Fin 2) ≠ ⟨0, by decide⟩ := by decide
      simp only [hv0, hv1, h0_eq, h1_ne, ↓reduceIte, p]
      have h1sub : (1 : Q) - (1 : Q) / 2 = (1 : Q) / 2 := by
        calc (1 : Q) - (1 : Q) / 2 = ((1 : Q) / 2 + (1 : Q) / 2) - (1 : Q) / 2 := by rw [hhalf]
          _ = (1 : Q) / 2 := Q.add_sub_cancel _ _
      have h0sub : (0 : Q) - (1 : Q) / 2 = -((1 : Q) / 2) := by
        rw [Q.sub_eq_add_neg, Q.zero_add]
      have hhalf_pos : (0 : Q) < (1 : Q) / 2 := Q.div_pos Q.zero_lt_one Q.zero_lt_two
      have hhalf_nn : (0 : Q) ≤ (1 : Q) / 2 := Q.le_of_lt hhalf_pos
      have hneg_np : -((1 : Q) / 2) ≤ 0 := by
        have := Q.add_le_add_right (-((1 : Q) / 2)) hhalf_nn
        rwa [Q.zero_add, Q.add_neg_self] at this
      rw [h1sub, h0sub, Q.abs_of_nonneg hhalf_nn, Q.abs_of_nonpos hneg_np, Q.neg_neg, hhalf]
    rw [hsum, Q.mul_one]
  exact ⟨hcnt, by rw [htv]; exact Q.div_pos Q.zero_lt_one Q.zero_lt_two⟩
-- ============================================================================
-- Section 3: Theorem 3 -- `B = 64` Preemptive `512`-Tok Chunked-Prefill
--            Bounded TTFT & Starvation-Freedom
-- ============================================================================

/-- Maximum concurrent batch slots (`B = 64`). -/
def SCHED_BATCH_SLOTS : Nat := 64

/-- Default chunked-prefill token cap per tick (`C = 512`). -/
def CHUNK_CAP_512 : Nat := 512

/-- Canonical long-context background prefill length (`L = 128K = 131,072` tokens). -/
def LONG_PREFILL_128K : Nat := 131072

/-- Exact integer ceiling division `ceil(L / C)`. -/
def ceilDiv (L C : Nat) : Nat := (L + C - 1) / C

theorem ceilDiv_zero {C : Nat} (hC : 0 < C) : ceilDiv 0 C = 0 := by
  unfold ceilDiv
  have : 0 + C - 1 < C := by omega
  exact Nat.div_eq_of_lt this

theorem ceilDiv_pos {L C : Nat} (hL : 0 < L) (hC : 0 < C) : 1 ≤ ceilDiv L C := by
  unfold ceilDiv
  have hge : C ≤ L + C - 1 := by omega
  have h1 : C / C ≤ (L + C - 1) / C := Nat.div_le_div_right hge
  rwa [Nat.div_self hC] at h1

theorem ceilDiv_of_le {L C : Nat} (hL : 0 < L) (hle : L ≤ C) : ceilDiv L C = 1 := by
  unfold ceilDiv
  have hC : 0 < C := by omega
  have hge : 1 ≤ (L + C - 1) / C := by
    have : C ≤ L + C - 1 := by omega
    have h1 := Nat.div_le_div_right (c := C) this
    rwa [Nat.div_self hC] at h1
  have hlt : L + C - 1 < 2 * C := by omega
  have hlt2 : (L + C - 1) / C < 2 := by
    rw [Nat.div_lt_iff_lt_mul hC]
    omega
  omega

theorem ceilDiv_sub_step {L C : Nat} (hC : 0 < C) (hgt : C < L) :
    ceilDiv (L - C) C + 1 = ceilDiv L C := by
  unfold ceilDiv
  have hrew : L + C - 1 = (L - C + C - 1) + C := by omega
  rw [hrew, Nat.add_div_right _ hC]

theorem ceilDiv_128k_512 : ceilDiv LONG_PREFILL_128K CHUNK_CAP_512 = 256 := by decide

-- ----------------------------------------------------------------------------
-- 3.1 64-Slot Hybrid Scheduler State, Cyclic Round-Robin & Well-Formedness
-- ----------------------------------------------------------------------------

/-- Per-slot lifecycle state in the `B = 64` hybrid chunked-prefill / decode scheduler. -/
inductive SlotState where
  | idle
  | prefill (rem : Nat) (isShort : Bool)
  | decoding (emitted : Nat)
  deriving DecidableEq

def SlotState.isShortPrefill : SlotState → Bool
  | .prefill _ true => true
  | _               => false

def SlotState.isBgPrefill : SlotState → Bool
  | .prefill _ false => true
  | _                => false

def SlotState.prefillRem : SlotState → Nat
  | .prefill rem _ => rem
  | _              => 0

def SlotState.isDecoding : SlotState → Bool
  | .decoding _ => true
  | _           => false

/-- Global state of the `B = 64` preemptive chunked-prefill scheduler. -/
structure SchedState where
  slots    : Fin 64 → SlotState
  bgAge    : Nat
  rrCursor : Fin 64
  tick     : Nat

/-- Well-formedness invariant: `bgAge <= A`, every short interactive prefill has
    `0 < rem <= C`, and every background long prefill has `0 < rem`. -/
structure SchedWF (C A : Nat) (st : SchedState) : Prop where
  age_le      : st.bgAge ≤ A
  short_bound : ∀ (i : Fin 64) (rem : Nat),
    st.slots i = .prefill rem true → 0 < rem ∧ rem ≤ C
  bg_pos      : ∀ (i : Fin 64) (rem : Nat),
    st.slots i = .prefill rem false → 0 < rem

/-- Cyclic slot addition modulo `64`. -/
def fin64Add (base : Fin 64) (k : Nat) : Fin 64 :=
  ⟨(base.val + k) % 64, Nat.mod_lt _ (by decide)⟩

/-- Cyclic round-robin distance from `cur` to slot `j` in `[0..63]`. -/
def cyclicDist (cur j : Fin 64) : Nat :=
  (j.val + 64 - cur.val) % 64

theorem cyclicDist_lt (cur j : Fin 64) : cyclicDist cur j < 64 :=
  Nat.mod_lt _ (by decide)

theorem fin64Add_cyclicDist (cur j : Fin 64) : fin64Add cur (cyclicDist cur j) = j := by
  apply Fin.ext
  unfold fin64Add cyclicDist
  have hc := cur.isLt
  have hj := j.isLt
  dsimp only
  omega

theorem cyclicDist_fin64Add (cur : Fin 64) {k : Nat} (hk : k < 64) :
    cyclicDist cur (fin64Add cur k) = k := by
  unfold fin64Add cyclicDist
  have hc := cur.isLt
  dsimp only
  omega

theorem cyclicDist_advance_strict (cur j : Fin 64) {k : Nat} (hk : k < cyclicDist cur j) :
    cyclicDist (fin64Add (fin64Add cur k) 1) j + 1 ≤ cyclicDist cur j := by
  have hlt64 := cyclicDist_lt cur j
  have hk64 : k < 64 := by omega
  unfold fin64Add cyclicDist at *
  have hc := cur.isLt
  have hj := j.isLt
  dsimp only at *
  omega

/-- Scan `k = 0..63` for the first short interactive prefill slot. -/
def findShortFrom (slots : Fin 64 → SlotState) (k : Nat) : Option (Fin 64) :=
  if h : k < 64 then
    let idx : Fin 64 := ⟨k, h⟩
    if (slots idx).isShortPrefill then some idx
    else findShortFrom slots (k + 1)
  else none
termination_by 64 - k

def findShortSlot (slots : Fin 64 → SlotState) : Option (Fin 64) :=
  findShortFrom slots 0

theorem findShortFrom_some (slots : Fin 64 → SlotState) :
    ∀ k s, findShortFrom slots k = some s →
      (slots s).isShortPrefill = true ∧ k ≤ s.val := by
  have hall : ∀ d k, 64 - k = d → ∀ s, findShortFrom slots k = some s →
      (slots s).isShortPrefill = true ∧ k ≤ s.val := by
    apply natStrongInd
    intro d ih k hrem s hfind
    unfold findShortFrom at hfind
    split at hfind
    · next hlt =>
        dsimp only at hfind
        split at hfind
        · next hshort =>
            simp only [Option.some.injEq] at hfind
            subst hfind
            exact ⟨hshort, Nat.le_refl k⟩
        · have ⟨hs, hle⟩ := ih (64 - (k + 1)) (by omega) (k + 1) rfl s hfind
          exact ⟨hs, by omega⟩
    · cases hfind
  intro k s hfind
  exact hall (64 - k) k rfl s hfind

theorem findShortSlot_some (slots : Fin 64 → SlotState) {s : Fin 64}
    (h : findShortSlot slots = some s) : (slots s).isShortPrefill = true :=
  (findShortFrom_some slots 0 s h).1

theorem findShortFrom_none (slots : Fin 64 → SlotState) :
    ∀ k, findShortFrom slots k = none →
      ∀ j : Fin 64, k ≤ j.val → (slots j).isShortPrefill = false := by
  have hall : ∀ d k, 64 - k = d → findShortFrom slots k = none →
      ∀ j : Fin 64, k ≤ j.val → (slots j).isShortPrefill = false := by
    apply natStrongInd
    intro d ih k hrem hnone j hkj
    unfold findShortFrom at hnone
    split at hnone
    · next hlt =>
        dsimp only at hnone
        split at hnone
        · cases hnone
        · next hnot =>
            by_cases heq : j.val = k
            · have hj : j = ⟨k, hlt⟩ := Fin.ext heq
              rw [hj]
              cases hb : (slots ⟨k, hlt⟩).isShortPrefill with
              | false => rfl
              | true => exact absurd hb hnot
            · exact ih (64 - (k + 1)) (by omega) (k + 1) rfl hnone j (by omega)
    · have := j.isLt; omega
  intro k hnone j hkj
  exact hall (64 - k) k rfl hnone j hkj

theorem findShortSlot_none (slots : Fin 64 → SlotState)
    (h : findShortSlot slots = none) (j : Fin 64) : (slots j).isShortPrefill = false :=
  findShortFrom_none slots 0 h j (Nat.zero_le _)

/-- Scan cyclic offsets `k = 0..63` from `cur` for the nearest waiting background prefill slot. -/
def findBgOffsetFrom (slots : Fin 64 → SlotState) (cur : Fin 64) (k : Nat) : Option Nat :=
  if k < 64 then
    if (slots (fin64Add cur k)).isBgPrefill then some k
    else findBgOffsetFrom slots cur (k + 1)
  else none
termination_by 64 - k

def findBgOffset (slots : Fin 64 → SlotState) (cur : Fin 64) : Option Nat :=
  findBgOffsetFrom slots cur 0

theorem findBgOffsetFrom_some (slots : Fin 64 → SlotState) (cur : Fin 64) :
    ∀ k r, findBgOffsetFrom slots cur k = some r →
      k ≤ r ∧ r < 64 ∧ (slots (fin64Add cur r)).isBgPrefill = true ∧
      ∀ m, k ≤ m → m < r → (slots (fin64Add cur m)).isBgPrefill = false := by
  have hall : ∀ d k, 64 - k = d → ∀ r, findBgOffsetFrom slots cur k = some r →
      k ≤ r ∧ r < 64 ∧ (slots (fin64Add cur r)).isBgPrefill = true ∧
      ∀ m, k ≤ m → m < r → (slots (fin64Add cur m)).isBgPrefill = false := by
    apply natStrongInd
    intro d ih k hrem r hfind
    unfold findBgOffsetFrom at hfind
    split at hfind
    · next hlt =>
        split at hfind
        · next hbg =>
            simp only [Option.some.injEq] at hfind
            subst hfind
            exact ⟨Nat.le_refl k, hlt, hbg, fun m hm1 hm2 => by omega⟩
        · next hnot =>
            have ⟨h1, h2, h3, h4⟩ := ih (64 - (k + 1)) (by omega) (k + 1) rfl r hfind
            refine ⟨by omega, h2, h3, fun m hm1 hm2 => ?_⟩
            by_cases hmk : m = k
            · subst hmk
              cases hb : (slots (fin64Add cur m)).isBgPrefill with
              | false => rfl
              | true => exact absurd hb hnot
            · exact h4 m (by omega) hm2
    · cases hfind
  intro k r hfind
  exact hall (64 - k) k rfl r hfind

theorem findBgOffset_some_minimal (slots : Fin 64 → SlotState) (cur : Fin 64) {r : Nat}
    (h : findBgOffset slots cur = some r) :
    r < 64 ∧ (slots (fin64Add cur r)).isBgPrefill = true ∧
    ∀ j : Fin 64, (slots j).isBgPrefill = true → r ≤ cyclicDist cur j := by
  have ⟨_, hr64, hbg, hmin⟩ := findBgOffsetFrom_some slots cur 0 r h
  refine ⟨hr64, hbg, fun j hj => ?_⟩
  by_cases hle : r ≤ cyclicDist cur j
  · exact hle
  · exfalso
    have hlt : cyclicDist cur j < r := by omega
    have hfalse := hmin (cyclicDist cur j) (Nat.zero_le _) hlt
    rw [fin64Add_cyclicDist] at hfalse
    rw [hj] at hfalse
    cases hfalse

theorem findBgOffsetFrom_none (slots : Fin 64 → SlotState) (cur : Fin 64) :
    ∀ k, findBgOffsetFrom slots cur k = none →
      ∀ m, k ≤ m → m < 64 → (slots (fin64Add cur m)).isBgPrefill = false := by
  have hall : ∀ d k, 64 - k = d → findBgOffsetFrom slots cur k = none →
      ∀ m, k ≤ m → m < 64 → (slots (fin64Add cur m)).isBgPrefill = false := by
    apply natStrongInd
    intro d ih k hrem hnone m hkm hm64
    unfold findBgOffsetFrom at hnone
    split at hnone
    · next hlt =>
        split at hnone
        · cases hnone
        · next hnot =>
            by_cases hmk : m = k
            · subst hmk
              cases hb : (slots (fin64Add cur m)).isBgPrefill with
              | false => rfl
              | true => exact absurd hb hnot
            · exact ih (64 - (k + 1)) (by omega) (k + 1) rfl hnone m (by omega) hm64
    · omega
  intro k hnone m hkm hm64
  exact hall (64 - k) k rfl hnone m hkm hm64

theorem findBgOffset_none_iff (slots : Fin 64 → SlotState) (cur : Fin 64)
    (h : findBgOffset slots cur = none) (j : Fin 64) : (slots j).isBgPrefill = false := by
  have h1 := findBgOffsetFrom_none slots cur 0 h (cyclicDist cur j) (Nat.zero_le _) (cyclicDist_lt cur j)
  rwa [fin64Add_cyclicDist] at h1

-- ----------------------------------------------------------------------------
-- 3.2 Single-Tick Hybrid Chunked-Prefill + Decode Transition (`<= C` tokens)
-- ----------------------------------------------------------------------------

/-- Result of executing one hybrid scheduler tick. -/
structure TickResult where
  next          : SchedState
  prefillTokens : Nat
  servedSlot    : Option (Fin 64)
  ranBgChunk    : Bool

/-- Advance one prefill slot `s` by `min(rem, C)` tokens and simultaneously advance
    all active `.decoding` slots (plus `s` if it completes prefill) by 1 decode token. -/
def applyHybridTick (C : Nat) (slots : Fin 64 → SlotState)
    (chosen : Option (Fin 64)) (i : Fin 64) : SlotState :=
  match chosen with
  | some s =>
      if i = s then
        match slots i with
        | .prefill rem isShort =>
            if rem ≤ C then .decoding 1
            else .prefill (rem - C) isShort
        | .decoding n => .decoding (n + 1)
        | .idle => .idle
      else
        match slots i with
        | .decoding n => .decoding (n + 1)
        | other => other
  | none =>
      match slots i with
      | .decoding n => .decoding (n + 1)
      | other => other

/-- One tick of the `B = 64` preemptive `C`-token chunked-prefill scheduler with
    aging bound `A` and round-robin background fairness over `Fin 64`. -/
def schedStep (C A : Nat) (st : SchedState) : TickResult :=
  match findShortSlot st.slots, findBgOffset st.slots st.rrCursor with
  | some s, some k =>
      if st.bgAge < A then
        -- Preemptive short interactive priority (ages background wait by +1)
        let toks := Nat.min (st.slots s).prefillRem C
        ⟨⟨applyHybridTick C st.slots (some s), st.bgAge + 1, st.rrCursor, st.tick + 1⟩,
          toks, some s, false⟩
      else
        -- Aging bound reached (`bgAge >= A`): grant 1 guaranteed background chunk & reset age
        let b := fin64Add st.rrCursor k
        let toks := Nat.min (st.slots b).prefillRem C
        ⟨⟨applyHybridTick C st.slots (some b), 0, fin64Add b 1, st.tick + 1⟩,
          toks, some b, true⟩
  | some s, none =>
      let toks := Nat.min (st.slots s).prefillRem C
      ⟨⟨applyHybridTick C st.slots (some s), 0, st.rrCursor, st.tick + 1⟩,
        toks, some s, false⟩
  | none, some k =>
      let b := fin64Add st.rrCursor k
      let toks := Nat.min (st.slots b).prefillRem C
      ⟨⟨applyHybridTick C st.slots (some b), 0, fin64Add b 1, st.tick + 1⟩,
        toks, some b, true⟩
  | none, none =>
      ⟨⟨applyHybridTick C st.slots none, 0, st.rrCursor, st.tick + 1⟩,
        0, none, false⟩

/-- **Theorem 3A (Per-Tick `<= C` Prefill Cap, Decode Interleaving, & Invariant Preservation):**
    Every tick of `schedStep C A`:
    1. Executes at most `C` (`512`) prefill tokens (`res.prefillTokens <= C`),
    2. Preserves `SchedWF C A`, and
    3. Advances every active `.decoding n` slot to `.decoding (n + 1)` (zero decode stall!). -/
theorem schedStep_budget_and_wf {C A : Nat} {st : SchedState} (hwf : SchedWF C A st) :
    let res := schedStep C A st
    res.prefillTokens ≤ C ∧
    SchedWF C A res.next ∧
    ∀ i n, st.slots i = .decoding n → res.next.slots i = .decoding (n + 1) := by
  have hwf_apply : ∀ (chosen : Option (Fin 64)) (newAge : Nat) (newCur : Fin 64),
      newAge ≤ A →
      SchedWF C A ⟨applyHybridTick C st.slots chosen, newAge, newCur, st.tick + 1⟩ := by
    intro chosen newAge newCur hage
    refine ⟨hage, ?_, ?_⟩
    · intro i rem hi
      dsimp only at hi
      unfold applyHybridTick at hi
      cases chosen with
      | none =>
          dsimp only at hi
          cases hslot : st.slots i with
          | idle => rw [hslot] at hi; cases hi
          | decoding _ => rw [hslot] at hi; cases hi
          | prefill r b =>
              rw [hslot] at hi
              simp only [SlotState.prefill.injEq] at hi
              rw [hi.1, hi.2] at hslot
              exact hwf.short_bound i rem hslot
      | some s =>
          dsimp only at hi
          by_cases his : i = s
          · simp only [his, ↓reduceIte] at hi
            cases hslot : st.slots s with
            | idle => rw [hslot] at hi; cases hi
            | decoding _ => rw [hslot] at hi; cases hi
            | prefill r b =>
                rw [hslot] at hi
                by_cases hle : r ≤ C
                · simp only [hle, ↓reduceIte] at hi; cases hi
                · simp only [hle, ↓reduceIte, SlotState.prefill.injEq] at hi
                  have hsb := hwf.short_bound s r (by rw [hi.2] at hslot; exact hslot)
                  omega
          · simp only [his, ↓reduceIte] at hi
            cases hslot : st.slots i with
            | idle => rw [hslot] at hi; cases hi
            | decoding _ => rw [hslot] at hi; cases hi
            | prefill r b =>
                rw [hslot] at hi
                simp only [SlotState.prefill.injEq] at hi
                rw [hi.1, hi.2] at hslot
                exact hwf.short_bound i rem hslot
    · intro i rem hi
      dsimp only at hi
      unfold applyHybridTick at hi
      cases chosen with
      | none =>
          dsimp only at hi
          cases hslot : st.slots i with
          | idle => rw [hslot] at hi; cases hi
          | decoding _ => rw [hslot] at hi; cases hi
          | prefill r b =>
              rw [hslot] at hi
              simp only [SlotState.prefill.injEq] at hi
              rw [hi.1, hi.2] at hslot
              exact hwf.bg_pos i rem hslot
      | some s =>
          dsimp only at hi
          by_cases his : i = s
          · simp only [his, ↓reduceIte] at hi
            cases hslot : st.slots s with
            | idle => rw [hslot] at hi; cases hi
            | decoding _ => rw [hslot] at hi; cases hi
            | prefill r b =>
                rw [hslot] at hi
                by_cases hle : r ≤ C
                · simp only [hle, ↓reduceIte] at hi; cases hi
                · simp only [hle, ↓reduceIte, SlotState.prefill.injEq] at hi
                  omega
          · simp only [his, ↓reduceIte] at hi
            cases hslot : st.slots i with
            | idle => rw [hslot] at hi; cases hi
            | decoding _ => rw [hslot] at hi; cases hi
            | prefill r b =>
                rw [hslot] at hi
                simp only [SlotState.prefill.injEq] at hi
                rw [hi.1, hi.2] at hslot
                exact hwf.bg_pos i rem hslot
  have hdec_apply : ∀ (chosen : Option (Fin 64)) (i : Fin 64) (n : Nat),
      st.slots i = .decoding n → applyHybridTick C st.slots chosen i = .decoding (n + 1) := by
    intro chosen i n hdec
    unfold applyHybridTick
    cases chosen with
    | none => simp [hdec]
    | some s =>
        by_cases his : i = s
        · subst his; simp [hdec]
        · simp [his, hdec]
  unfold schedStep
  cases hs : findShortSlot st.slots with
  | none =>
      cases hb : findBgOffset st.slots st.rrCursor with
      | none =>
          dsimp only
          exact ⟨Nat.zero_le C, hwf_apply none 0 st.rrCursor (Nat.zero_le A),
                 fun i n h => hdec_apply none i n h⟩
      | some k =>
          dsimp only
          exact ⟨Nat.min_le_right _ C,
                 hwf_apply (some (fin64Add st.rrCursor k)) 0 (fin64Add (fin64Add st.rrCursor k) 1) (Nat.zero_le A),
                 fun i n h => hdec_apply (some (fin64Add st.rrCursor k)) i n h⟩
  | some s =>
      cases hb : findBgOffset st.slots st.rrCursor with
      | none =>
          dsimp only
          exact ⟨Nat.min_le_right _ C, hwf_apply (some s) 0 st.rrCursor (Nat.zero_le A),
                 fun i n h => hdec_apply (some s) i n h⟩
      | some k =>
          dsimp only
          by_cases hlt : st.bgAge < A
          · simp only [hlt, ↓reduceIte]
            exact ⟨Nat.min_le_right _ C, hwf_apply (some s) (st.bgAge + 1) st.rrCursor (by omega),
                   fun i n h => hdec_apply (some s) i n h⟩
          · simp only [hlt, ↓reduceIte]
            exact ⟨Nat.min_le_right _ C,
                   hwf_apply (some (fin64Add st.rrCursor k)) 0 (fin64Add (fin64Add st.rrCursor k) 1) (Nat.zero_le A),
                   fun i n h => hdec_apply (some (fin64Add st.rrCursor k)) i n h⟩

-- ----------------------------------------------------------------------------
-- 3.3 Theorem 3(a): Interactive TTFT Upper Bound (`<= 1 chunk + 1 decode tick`)
--     Completely Independent of Background Long-Prefill Length `L` (e.g. 128K)
-- ----------------------------------------------------------------------------

/-- **Theorem 3B (`B = 64` Preemptive Interactive TTFT Upper Bound Independent of `L`):**
    For ANY chunk cap `C > 0`, ANY aging bound `A >= 1`, and ANY well-formed 64-slot state `st`
    containing arbitrary background long prefills (of ANY lengths `L_j`, e.g., `L = 128K = 131,072`)
    where short interactive arrival `i` (`0 < len <= C`) is at the head of the short queue
    (`findShortSlot st.slots = some i`):
    - Either `i` completes prefill and emits its first decode token on tick 0
      (`0` background chunks waited + `1` decode tick),
    - OR tick 0 executes at most `1` aging-guaranteed background chunk (`<= C` tokens, resetting
      `bgAge = 0`), and on tick 1 slot `i` immediately preempts ALL background long prefills,
      finishes its entire prefill, and emits its first decode token (`1` background chunk + `1` decode tick).
    In BOTH cases, `bgChunksWaited <= 1` and `ttftTicks <= 2`, 100% independent of `L`! -/
theorem interactive_ttft_le_one_chunk_plus_one_decode {C A : Nat} (hA : 1 ≤ A)
    {st : SchedState} (hwf : SchedWF C A st) {i : Fin 64} {len : Nat}
    (hshort_i : st.slots i = .prefill len true)
    (hhead : findShortSlot st.slots = some i) :
    let r1 := schedStep C A st
    let r2 := schedStep C A r1.next
    (r1.ranBgChunk = false ∧ r1.next.slots i = .decoding 1) ∨
    (r1.ranBgChunk = true ∧ r1.prefillTokens ≤ C ∧ r2.ranBgChunk = false ∧ r2.next.slots i = .decoding 1) := by
  have ⟨_, hlen_le⟩ := hwf.short_bound i len hshort_i
  have hstep1_i : applyHybridTick C st.slots (some i) i = .decoding 1 := by
    unfold applyHybridTick
    simp [hshort_i, hlen_le]
  dsimp only
  unfold schedStep
  rw [hhead]
  cases hb : findBgOffset st.slots st.rrCursor with
  | none =>
      left
      exact ⟨rfl, hstep1_i⟩
  | some k =>
      by_cases hlt : st.bgAge < A
      · left
        simp only [hlt, ↓reduceIte]
        exact ⟨trivial, hstep1_i⟩
      · right
        simp only [hlt, ↓reduceIte]
        have ⟨_, hbg_b, _⟩ := findBgOffset_some_minimal st.slots st.rrCursor hb
        have hne_ib : i ≠ fin64Add st.rrCursor k := by
          intro heq
          rw [← heq, hshort_i] at hbg_b
          cases hbg_b
        have hpres_short : ∀ j : Fin 64,
            (applyHybridTick C st.slots (some (fin64Add st.rrCursor k)) j).isShortPrefill =
            (st.slots j).isShortPrefill := by
          intro j
          unfold applyHybridTick
          by_cases hjb : j = fin64Add st.rrCursor k
          · subst hjb
            simp only [↓reduceIte]
            cases hsb : st.slots (fin64Add st.rrCursor k) with
            | idle => rfl
            | decoding _ => rfl
            | prefill r fl =>
                rw [hsb] at hbg_b
                cases fl with
                | true => cases hbg_b
                | false =>
                    by_cases hr : r ≤ C
                    · simp only [hr, ↓reduceIte]; rfl
                    · simp only [hr, ↓reduceIte]; rfl
          · simp only [hjb, ↓reduceIte]
            cases st.slots j <;> rfl
        have hfind_same : ∀ m,
            findShortFrom (applyHybridTick C st.slots (some (fin64Add st.rrCursor k))) m =
            findShortFrom st.slots m := by
          have hall : ∀ d m, 64 - m = d →
              findShortFrom (applyHybridTick C st.slots (some (fin64Add st.rrCursor k))) m =
              findShortFrom st.slots m := by
            apply natStrongInd
            intro d ih m hrem
            unfold findShortFrom
            split
            · next hm =>
                dsimp only
                rw [hpres_short ⟨m, hm⟩]
                split
                · rfl
                · exact ih (64 - (m + 1)) (by omega) (m + 1) rfl
            · rfl
          intro m; exact hall (64 - m) m rfl
        have hhead2 : findShortSlot (applyHybridTick C st.slots (some (fin64Add st.rrCursor k))) = some i := by
          unfold findShortSlot
          rw [hfind_same 0]
          exact hhead
        have hslot1_i : applyHybridTick C st.slots (some (fin64Add st.rrCursor k)) i = .prefill len true := by
          unfold applyHybridTick
          simp [hne_ib, hshort_i]
        have hstep2_i : applyHybridTick C (applyHybridTick C st.slots (some (fin64Add st.rrCursor k))) (some i) i =
            .decoding 1 := by
          have h1 : ∀ (f : Fin 64 → SlotState), f i = .prefill len true →
              applyHybridTick C f (some i) i = .decoding 1 := by
            intro f hf; unfold applyHybridTick; simp [hf, hlen_le]
          exact h1 _ hslot1_i
        refine ⟨trivial, Nat.min_le_right _ C, ?_⟩
        rw [hhead2]
        cases findBgOffset (applyHybridTick C st.slots (some (fin64Add st.rrCursor k)))
              (fin64Add (fin64Add st.rrCursor k) 1) with
        | none => exact ⟨rfl, hstep2_i⟩
        | some _ =>
            have h0ltA : 0 < A := by omega
            simp only [h0ltA, ↓reduceIte]
            exact ⟨trivial, hstep2_i⟩

-- ----------------------------------------------------------------------------
-- 3.4 Theorem 3(b): Strict Starvation-Freedom & `<= ceil(L / C)` Chunk Bound
--     Under Arbitrary Adversarial Short-Arrival Streams
-- ----------------------------------------------------------------------------

/-- Exact Lyapunov waiting potential for background slot `j` to receive its next chunk:
    `Phi(st, j) = (A - bgAge) + (A + 1) * cyclicDist(rrCursor, j)`.
    Strictly decreases by at least `1` on EVERY tick where `j` is not served! -/
def bgPotential (A : Nat) (st : SchedState) (j : Fin 64) : Nat :=
  (A - st.bgAge) + (A + 1) * cyclicDist st.rrCursor j

theorem bgPotential_le_max (A : Nat) (st : SchedState) (j : Fin 64) :
    bgPotential A st j ≤ 64 * (A + 1) - 1 := by
  unfold bgPotential
  have hdist : cyclicDist st.rrCursor j ≤ 63 := by
    have := cyclicDist_lt st.rrCursor j; omega
  have hmul : (A + 1) * cyclicDist st.rrCursor j ≤ (A + 1) * 63 := Nat.mul_le_mul_left _ hdist
  omega

/-- Full completion potential bounding ticks remaining until background slot `j` completes
    its entire `rem`-token prefill. -/
def bgTotalPotential (C A : Nat) (st : SchedState) (j : Fin 64) : Nat :=
  match st.slots j with
  | .prefill rem false =>
      if rem = 0 then 0
      else (ceilDiv rem C - 1) * (64 * (A + 1)) + bgPotential A st j + 1
  | _ => 0

theorem bgTotalPotential_le_bound {C A L : Nat} (hC : 0 < C) (hL : 0 < L)
    {st : SchedState} {j : Fin 64}
    (hj : st.slots j = .prefill L false) :
    bgTotalPotential C A st j ≤ 64 * (A + 1) * ceilDiv L C := by
  have hcd_pos : 1 ≤ ceilDiv L C := ceilDiv_pos hL hC
  unfold bgTotalPotential
  rw [hj]
  have hne : L ≠ 0 := by omega
  simp only [hne, ↓reduceIte]
  have hphi := bgPotential_le_max A st j
  have hmul : (ceilDiv L C - 1) * (64 * (A + 1)) + 64 * (A + 1) = 64 * (A + 1) * ceilDiv L C := by
    calc (ceilDiv L C - 1) * (64 * (A + 1)) + 64 * (A + 1)
        = (ceilDiv L C - 1 + 1) * (64 * (A + 1)) := by
            rw [Nat.add_mul, Nat.one_mul]
      _ = ceilDiv L C * (64 * (A + 1)) := by
            have : ceilDiv L C - 1 + 1 = ceilDiv L C := by omega
            rw [this]
      _ = 64 * (A + 1) * ceilDiv L C := Nat.mul_comm _ _
  omega

/-- Adversarial arrival injection between ticks: may insert arbitrary short interactive
    arrivals (`0 < len <= C`) into other slots while preserving `SchedWF`, `bgAge`,
    `rrCursor`, and not modifying tracked background slot `j`. -/
def ValidAdversary (C A : Nat) (j : Fin 64) (adv : Nat → SchedState → SchedState) : Prop :=
  ∀ t st, SchedWF C A st →
    SchedWF C A (adv t st) ∧
    (adv t st).bgAge = st.bgAge ∧
    (adv t st).rrCursor = st.rrCursor ∧
    (adv t st).slots j = st.slots j

/-- Trace of `n` scheduler ticks interleaved with arbitrary adversarial short arrivals,
    recording `(finalState, chunksAssignedToJ)`. -/
def runAdversarialTrace (C A : Nat) (j : Fin 64)
    (adv : Nat → SchedState → SchedState) (st0 : SchedState) : Nat → SchedState × Nat
  | 0     => (st0, 0)
  | n + 1 =>
      let (stPrev, chunksPrev) := runAdversarialTrace C A j adv st0 n
      let stInj := adv n stPrev
      let res := schedStep C A stInj
      let gotChunk := if res.servedSlot = some j then 1 else 0
      (res.next, chunksPrev + gotChunk)

/-- Single-tick strict potential descent for tracked background slot `j`. -/
theorem schedStep_bg_progress {C A : Nat} (hC : 0 < C) {st : SchedState} (hwf : SchedWF C A st)
    {j : Fin 64} {rem : Nat} (hj : st.slots j = .prefill rem false) :
    let res := schedStep C A st
    (res.servedSlot = some j ∧
      ((rem ≤ C ∧ res.next.slots j = .decoding 1) ∨
       (C < rem ∧ res.next.slots j = .prefill (rem - C) false ∧
        ceilDiv (rem - C) C + 1 = ceilDiv rem C)) ∧
      bgTotalPotential C A res.next j + 1 ≤ bgTotalPotential C A st j) ∨
    (res.servedSlot ≠ some j ∧
      res.next.slots j = .prefill rem false ∧
      bgPotential A res.next j + 1 ≤ bgPotential A st j ∧
      bgTotalPotential C A res.next j + 1 ≤ bgTotalPotential C A st j) := by
  have hrem_pos : 0 < rem := hwf.bg_pos j rem hj
  have hj_bg : (st.slots j).isBgPrefill = true := by rw [hj]; rfl
  -- Helper when background slot `fin64Add st.rrCursor k` is served
  have hbg_case : ∀ k, findBgOffset st.slots st.rrCursor = some k →
      let b := fin64Add st.rrCursor k
      let nextSt : SchedState := ⟨applyHybridTick C st.slots (some b), 0, fin64Add b 1, st.tick + 1⟩
      (some b = some j ∧
        ((rem ≤ C ∧ nextSt.slots j = .decoding 1) ∨
         (C < rem ∧ nextSt.slots j = .prefill (rem - C) false ∧
          ceilDiv (rem - C) C + 1 = ceilDiv rem C)) ∧
        bgTotalPotential C A nextSt j + 1 ≤ bgTotalPotential C A st j) ∨
      (some b ≠ some j ∧
        nextSt.slots j = .prefill rem false ∧
        bgPotential A nextSt j + 1 ≤ bgPotential A st j ∧
        bgTotalPotential C A nextSt j + 1 ≤ bgTotalPotential C A st j) := by
    intro k hk
    have ⟨hk64, _, hmin⟩ := findBgOffset_some_minimal st.slots st.rrCursor hk
    have hkle : k ≤ cyclicDist st.rrCursor j := hmin j hj_bg
    by_cases hbj : fin64Add st.rrCursor k = j
    · left
      refine ⟨congrArg some hbj, ?_, ?_⟩
      · by_cases hle : rem ≤ C
        · left
          refine ⟨hle, ?_⟩
          show applyHybridTick C st.slots (some (fin64Add st.rrCursor k)) j = .decoding 1
          unfold applyHybridTick
          simp [hbj, hj, hle]
        · right
          have hgt : C < rem := by omega
          refine ⟨hgt, ?_, ceilDiv_sub_step hC hgt⟩
          show applyHybridTick C st.slots (some (fin64Add st.rrCursor k)) j = .prefill (rem - C) false
          unfold applyHybridTick
          simp [hbj, hj, hle]
      · unfold bgTotalPotential
        rw [hj]
        have hrem_ne : rem ≠ 0 := by omega
        simp only [hrem_ne, ↓reduceIte]
        by_cases hle : rem ≤ C
        · have hdec : applyHybridTick C st.slots (some (fin64Add st.rrCursor k)) j = .decoding 1 := by
            unfold applyHybridTick; simp [hbj, hj, hle]
          rw [hdec]
          dsimp only
          omega
        · have hgt : C < rem := by omega
          have hrem2 : applyHybridTick C st.slots (some (fin64Add st.rrCursor k)) j = .prefill (rem - C) false := by
            unfold applyHybridTick; simp [hbj, hj, hle]
          rw [hrem2]
          have hsub_ne : rem - C ≠ 0 := by omega
          simp only [hsub_ne, ↓reduceIte]
          have hcd_step := ceilDiv_sub_step hC hgt
          have hcd_pos : 1 ≤ ceilDiv (rem - C) C := ceilDiv_pos (by omega) hC
          have hphi_le := bgPotential_le_max A
            ⟨applyHybridTick C st.slots (some (fin64Add st.rrCursor k)), 0,
             fin64Add (fin64Add st.rrCursor k) 1, st.tick + 1⟩ j
          have hmul_step :
              (ceilDiv (rem - C) C - 1) * (64 * (A + 1)) + 64 * (A + 1) =
              (ceilDiv rem C - 1) * (64 * (A + 1)) := by
            have h1 : (ceilDiv (rem - C) C - 1) + 1 = ceilDiv rem C - 1 := by omega
            calc (ceilDiv (rem - C) C - 1) * (64 * (A + 1)) + 64 * (A + 1)
                = ((ceilDiv (rem - C) C - 1) + 1) * (64 * (A + 1)) := by
                    rw [Nat.add_mul, Nat.one_mul]
              _ = (ceilDiv rem C - 1) * (64 * (A + 1)) := by rw [h1]
          omega
    · right
      have hne_sym : j ≠ fin64Add st.rrCursor k := fun h => hbj h.symm
      have hlt_k : k < cyclicDist st.rrCursor j := by
        by_cases heq : k = cyclicDist st.rrCursor j
        · exfalso; apply hbj; rw [heq]; exact fin64Add_cyclicDist st.rrCursor j
        · omega
      have hdist_dec := cyclicDist_advance_strict st.rrCursor j hlt_k
      have hslot_eq : applyHybridTick C st.slots (some (fin64Add st.rrCursor k)) j = .prefill rem false := by
        unfold applyHybridTick; simp [hne_sym, hj]
      have hpot_dec :
          bgPotential A ⟨applyHybridTick C st.slots (some (fin64Add st.rrCursor k)), 0,
            fin64Add (fin64Add st.rrCursor k) 1, st.tick + 1⟩ j + 1 ≤ bgPotential A st j := by
        unfold bgPotential
        dsimp only
        have hage := hwf.age_le
        have hmul_le :
            (A + 1) * (cyclicDist (fin64Add (fin64Add st.rrCursor k) 1) j + 1) ≤
            (A + 1) * cyclicDist st.rrCursor j := Nat.mul_le_mul_left _ hdist_dec
        rw [Nat.mul_add, Nat.mul_one] at hmul_le
        omega
      refine ⟨fun h => hbj (Option.some.inj h), hslot_eq, hpot_dec, ?_⟩
      unfold bgTotalPotential
      dsimp only
      rw [hj, hslot_eq]
      have hrem_ne : rem ≠ 0 := by omega
      simp only [hrem_ne, ↓reduceIte]
      omega
  dsimp only
  unfold schedStep
  cases hb : findBgOffset st.slots st.rrCursor with
  | none =>
      exfalso
      have hf := findBgOffset_none_iff st.slots st.rrCursor hb j
      rw [hj_bg] at hf
      cases hf
  | some k =>
      cases hs : findShortSlot st.slots with
      | none => exact hbg_case k hb
      | some s =>
          by_cases hlt : st.bgAge < A
          · simp only [hlt, ↓reduceIte]
            right
            have hs_short := findShortSlot_some st.slots hs
            have hsj_ne : s ≠ j := by
              intro heq
              rw [heq, hj] at hs_short
              cases hs_short
            have hjs_ne : j ≠ s := fun h => hsj_ne h.symm
            have hslot_eq : applyHybridTick C st.slots (some s) j = .prefill rem false := by
              unfold applyHybridTick; simp [hjs_ne, hj]
            have hpot_dec :
                bgPotential A ⟨applyHybridTick C st.slots (some s), st.bgAge + 1, st.rrCursor, st.tick + 1⟩ j + 1 ≤
                bgPotential A st j := by
              unfold bgPotential
              dsimp only
              omega
            refine ⟨fun h => hsj_ne (Option.some.inj h), hslot_eq, hpot_dec, ?_⟩
            unfold bgTotalPotential
            dsimp only
            rw [hj, hslot_eq]
            have hrem_ne : rem ≠ 0 := by omega
            simp only [hrem_ne, ↓reduceIte]
            omega
          · simp only [hlt, ↓reduceIte]
            exact hbg_case k hb

theorem bgTotalPotential_pos_of_prefill {C A rem : Nat} {st : SchedState} {j : Fin 64}
    (hrem : 0 < rem) (hj : st.slots j = .prefill rem false) :
    1 ≤ bgTotalPotential C A st j := by
  unfold bgTotalPotential
  rw [hj]
  have hne : rem ≠ 0 := by omega
  simp only [hne, ↓reduceIte]
  omega

/-- **Theorem 3C (`B = 64` Strict Starvation-Freedom & `<= ceil(L / C)` Chunk Bound):**
    For ANY chunk cap `C > 0`, ANY aging bound `A >= 1`, ANY background long prefill of
    length `L > 0` in ANY slot `j : Fin 64`, and ANY adversarial short-arrival injector `adv`:
    1. Slot `j` completes its ENTIRE `L`-token prefill within at most `T_max = 64 * (A + 1) * ceil(L / C)`
       ticks (reaching `.decoding` -- ZERO starvation even under continuous short arrivals!).
    2. Across ANY prefix of `n` ticks, the total number of prefill chunks assigned to slot `j`
       is strictly bounded by `<= ceil(L / C)` (for `L = 128K, C = 512`, `<= 256` chunks!). -/
theorem bg_prefill_starvation_free_and_chunk_bound {C A : Nat} (hC : 0 < C)
    {st0 : SchedState} (hwf0 : SchedWF C A st0) {j : Fin 64} {L : Nat}
    (hL : 0 < L) (hj0 : st0.slots j = .prefill L false)
    {adv : Nat → SchedState → SchedState} (hadv : ValidAdversary C A j adv) :
    (∃ tDone ≤ 64 * (A + 1) * ceilDiv L C,
      ((runAdversarialTrace C A j adv st0 tDone).1.slots j).isDecoding = true ∧
      (runAdversarialTrace C A j adv st0 tDone).2 ≤ ceilDiv L C) ∧
    (∀ n : Nat, (runAdversarialTrace C A j adv st0 n).2 ≤ ceilDiv L C) := by
  have hinv : ∀ n : Nat,
      let tr := runAdversarialTrace C A j adv st0 n
      SchedWF C A tr.1 ∧
      ((∃ rem, 0 < rem ∧ tr.1.slots j = .prefill rem false ∧
          tr.2 + ceilDiv rem C ≤ ceilDiv L C ∧
          bgTotalPotential C A tr.1 j + n ≤ bgTotalPotential C A st0 j) ∨
       ((tr.1.slots j).isDecoding = true ∧ tr.2 ≤ ceilDiv L C)) := by
    intro n
    induction n with
    | zero =>
        refine ⟨hwf0, Or.inl ⟨L, hL, hj0, ?_, ?_⟩⟩
        · simp [runAdversarialTrace]
        · simp [runAdversarialTrace]
    | succ n ih =>
        dsimp only at ih ⊢
        rcases ih with ⟨hwf_n, hstate_n⟩
        cases htr : runAdversarialTrace C A j adv st0 n with
        | mk stPrev chunksPrev =>
            rw [htr] at hwf_n hstate_n
            dsimp only at hwf_n hstate_n
            have ⟨hwf_inj, hage_inj, hcur_inj, hslot_inj⟩ := hadv n stPrev hwf_n
            have hwf_next := (schedStep_budget_and_wf hwf_inj).2.1
            have hdec_next := (schedStep_budget_and_wf hwf_inj).2.2
            simp only [runAdversarialTrace, htr]
            refine ⟨hwf_next, ?_⟩
            cases hstate_n with
            | inr hdec =>
                rcases hdec with ⟨hjs_dec, hchunks_le⟩
                cases hdj : stPrev.slots j with
                | idle => rw [hdj] at hjs_dec; cases hjs_dec
                | prefill _ _ => rw [hdj] at hjs_dec; cases hjs_dec
                | decoding m =>
                    have hinj_dec : (adv n stPrev).slots j = .decoding m := hslot_inj.trans hdj
                    have hnext_dec : (schedStep C A (adv n stPrev)).next.slots j = .decoding (m + 1) :=
                      hdec_next j m hinj_dec
                    have hnot_served : (schedStep C A (adv n stPrev)).servedSlot ≠ some j := by
                      intro hserv
                      unfold schedStep at hserv
                      cases hs : findShortSlot (adv n stPrev).slots with
                      | none =>
                          rw [hs] at hserv
                          cases hb : findBgOffset (adv n stPrev).slots (adv n stPrev).rrCursor with
                          | none => rw [hb] at hserv; cases hserv
                          | some k =>
                              rw [hb] at hserv
                              have heq : fin64Add (adv n stPrev).rrCursor k = j := Option.some.inj hserv
                              have hbg := (findBgOffset_some_minimal _ _ hb).2.1
                              rw [heq, hinj_dec] at hbg; cases hbg
                      | some s =>
                          rw [hs] at hserv
                          cases hb : findBgOffset (adv n stPrev).slots (adv n stPrev).rrCursor with
                          | none =>
                              rw [hb] at hserv
                              have heq : s = j := Option.some.inj hserv
                              have hsh := findShortSlot_some _ hs
                              rw [heq, hinj_dec] at hsh; cases hsh
                          | some k =>
                              rw [hb] at hserv
                              by_cases hlt : (adv n stPrev).bgAge < A
                              · simp only [hlt, ↓reduceIte] at hserv
                                have heq : s = j := Option.some.inj hserv
                                have hsh := findShortSlot_some _ hs
                                rw [heq, hinj_dec] at hsh; cases hsh
                              · simp only [hlt, ↓reduceIte] at hserv
                                have heq : fin64Add (adv n stPrev).rrCursor k = j := Option.some.inj hserv
                                have hbg := (findBgOffset_some_minimal _ _ hb).2.1
                                rw [heq, hinj_dec] at hbg; cases hbg
                    right
                    simp only [hnot_served, ↓reduceIte, Nat.add_zero]
                    exact ⟨by rw [hnext_dec]; rfl, hchunks_le⟩
            | inl hpref =>
                rcases hpref with ⟨rem, hrem_pos, hjs_pref, hchunk_sum, hpot_le⟩
                have hinj_pref : (adv n stPrev).slots j = .prefill rem false := hslot_inj.trans hjs_pref
                have hpot_inj_eq : bgTotalPotential C A (adv n stPrev) j = bgTotalPotential C A stPrev j := by
                  unfold bgTotalPotential bgPotential
                  rw [hinj_pref, hjs_pref, hage_inj, hcur_inj]
                have hprog := schedStep_bg_progress hC hwf_inj hinj_pref
                cases hprog with
                | inl hserved =>
                    rcases hserved with ⟨hserv_eq, hstep_rem, hpot_dec⟩
                    simp only [hserv_eq, ↓reduceIte]
                    cases hstep_rem with
                    | inl hdone =>
                        right
                        have hcd1 : 1 ≤ ceilDiv rem C := ceilDiv_pos hrem_pos hC
                        exact ⟨by rw [hdone.2]; rfl, by omega⟩
                    | inr hcont =>
                        left
                        refine ⟨rem - C, by omega, hcont.2.1, ?_, ?_⟩
                        · have := hcont.2.2; omega
                        · rw [hpot_inj_eq] at hpot_dec; omega
                | inr hwait =>
                    rcases hwait with ⟨hserv_ne, hslot_same, _, hpot_dec⟩
                    simp only [hserv_ne, ↓reduceIte, Nat.add_zero]
                    left
                    refine ⟨rem, hrem_pos, hslot_same, hchunk_sum, ?_⟩
                    rw [hpot_inj_eq] at hpot_dec
                    omega
  have hbound : bgTotalPotential C A st0 j ≤ 64 * (A + 1) * ceilDiv L C :=
    bgTotalPotential_le_bound hC hL hj0
  refine ⟨⟨bgTotalPotential C A st0 j, hbound, ?_⟩, ?_⟩
  · have hn := (hinv (bgTotalPotential C A st0 j)).2
    cases hn with
    | inr hdec => exact hdec
    | inl hpref =>
        rcases hpref with ⟨rem, hrem_pos, hslot_rem, _, hpot_le⟩
        exfalso
        have hge1 := bgTotalPotential_pos_of_prefill (C := C) (A := A) hrem_pos hslot_rem
        omega
  · intro n
    have hn := (hinv n).2
    cases hn with
    | inr hdec => exact hdec.2
    | inl hpref => rcases hpref with ⟨_, _, _, hsum, _⟩; omega

-- ----------------------------------------------------------------------------
-- 3.5 Counterexample: Unaged Strict Priority Starves a 128K Prefill Forever
-- ----------------------------------------------------------------------------

/-- Unaged strict-priority scheduler (omits the aging bound `A`: whenever any short
    interactive slot exists, it ALWAYS preempts background long prefills). -/
def unagedStep (C : Nat) (st : SchedState) : SchedState :=
  match findShortSlot st.slots with
  | some s => ⟨applyHybridTick C st.slots (some s), st.bgAge + 1, st.rrCursor, st.tick + 1⟩
  | none =>
      match findBgOffset st.slots st.rrCursor with
      | some k =>
          let b := fin64Add st.rrCursor k
          ⟨applyHybridTick C st.slots (some b), 0, fin64Add b 1, st.tick + 1⟩
      | none => ⟨applyHybridTick C st.slots none, 0, st.rrCursor, st.tick + 1⟩

/-- Adversary that refreshes a 1-token short interactive arrival on slot `0` every tick. -/
def refreshSlot0Short (st : SchedState) : SchedState :=
  ⟨fun i => if i.val = 0 then .prefill 1 true else st.slots i, st.bgAge, st.rrCursor, st.tick⟩

/-- Initial 64-slot state with a short arrival on slot `0` and a 128K background prefill on slot `1`. -/
def unagedInitState : SchedState :=
  ⟨fun i =>
    if i.val = 0 then .prefill 1 true
    else if i.val = 1 then .prefill LONG_PREFILL_128K false
    else .idle,
   0, ⟨0, by decide⟩, 0⟩

/-- `n`-tick trace of the unaged strict-priority scheduler under continuous short arrivals. -/
def runUnagedStarve : Nat → SchedState
  | 0     => unagedInitState
  | n + 1 => unagedStep CHUNK_CAP_512 (refreshSlot0Short (runUnagedStarve n))

/-- **Theorem 3D (Necessity of Aging Bound -- Unaged Starvation Counterexample):**
    Without an aging bound, an adversary refreshing a 1-token short interactive arrival on
    slot `0` every tick starves a `128K`-token background prefill on slot `1` forever:
    after EVERY `n` ticks, slot `1` still has `rem = 131,072` tokens untouched! -/
theorem unaged_priority_starvation_counterexample :
    ∀ n : Nat, (runUnagedStarve n).slots ⟨1, by decide⟩ = .prefill LONG_PREFILL_128K false := by
  intro n
  induction n with
  | zero => rfl
  | succ n ih =>
      simp only [runUnagedStarve, unagedStep]
      have hshort0 : findShortSlot (refreshSlot0Short (runUnagedStarve n)).slots = some ⟨0, by decide⟩ := by
        unfold findShortSlot findShortFrom
        simp [refreshSlot0Short, SlotState.isShortPrefill]
      rw [hshort0]
      unfold applyHybridTick
      have hne10 : (⟨1, by decide⟩ : Fin 64) ≠ ⟨0, by decide⟩ := by decide
      simp only [hne10, ↓reduceIte, refreshSlot0Short]
      have hne10_nat : (1 : Nat) ≠ 0 := by decide
      simp only [hne10_nat, ↓reduceIte]
      rw [ih]
-- ============================================================================
-- Section 4: Theorem 4 -- Bijective `22-bit` (`2.875 bpw`) `E_8` Spherical
--            Shell Injectivity & `:8085` Isolation Firewall
-- ============================================================================

/-- Gosset lattice dimension (`E_8` lives in `R^8`). -/
def E8_DIM : Nat := 8

/-- Index code width per 8D `E_8` lattice vector (`22` bits). -/
def E8_CODE_BITS_22 : Nat := 22

/-- Maximum representable codeword count in `22` bits (`2^22 = 4,194,304`). -/
def E8_CODE_CAP_22 : Nat := 2 ^ 22

/-- FP16 group scale width (`16` bits) amortized per `128` weights (`0.125 bpw`). -/
def E8_SCALE_BITS : Nat := 16
def E8_SCALE_GROUP : Nat := 128

/-- Maximum squared Euclidean norm `||y||^2 <= 30` for the complete 22-bit `E_8` shell. -/
def E8_SHELL22_MAX_NORM_SQ : Nat := 30

/-- Production serving ports: `:8085` (strict 0.000000 KL lossless) vs `:8086` (Superluminal). -/
def PORT_LOSSLESS_8085 : Nat := 8085
def PORT_SUPERLUMINAL_8086 : Nat := 8086

/-- **Theorem 4A (Exact `2.875 bpw` Bitrate Identity):**
    `22 bits / 8 weights + 16 bits / 128 weights = 23/8 = 2875/1000 = 2.875 bpw`. -/
theorem e8_22bit_bitrate_exact_2875_bpw :
    (Q.ofNat E8_CODE_BITS_22) / (Q.ofNat E8_DIM) +
    (Q.ofNat E8_SCALE_BITS) / (Q.ofNat E8_SCALE_GROUP) =
      (Q.ofNat 23) / (Q.ofNat 8) ∧
    (Q.ofNat 23) / (Q.ofNat 8) = (Q.ofNat 2875) / (Q.ofNat 1000) := by
  have hscale : (Q.ofNat E8_SCALE_BITS) / (Q.ofNat E8_SCALE_GROUP) = (Q.ofNat 1) / (Q.ofNat 8) :=
    Q_ofNat_div_eq 16 128 1 8 (by decide) (by decide) (by decide)
  have hadd : (Q.ofNat 22) / (Q.ofNat 8) + (Q.ofNat 1) / (Q.ofNat 8) = (Q.ofNat 23) / (Q.ofNat 8) := by
    rw [← Q.add_div]; rfl
  have hdec : (Q.ofNat 23) / (Q.ofNat 8) = (Q.ofNat 2875) / (Q.ofNat 1000) :=
    Q_ofNat_div_eq 23 8 2875 1000 (by decide) (by decide) (by decide)
  refine ⟨?_, hdec⟩
  rw [hscale]
  exact hadd

/-- Divisor cube sum `sigma_3(n) = sum_{d | n} d^3` entering the `E_8` theta series
    `Theta_{E_8}(q) = 1 + 240 * sum_{m >= 1} sigma_3(m) q^{2m}`. -/
def sigma3 (n : Nat) : Nat :=
  ((List.range n).map (fun i => i + 1)).foldl
    (fun acc d => if n % d = 0 then acc + d * d * d else acc) 0

/-- Exact number of `E_8` Gosset lattice points in the closed spherical shell `||y||^2 <= 2m`. -/
def e8ThetaShellCount (m : Nat) : Nat :=
  1 + 240 * ((List.range m).map (fun i => sigma3 (i + 1))).foldl (· + ·) 0

/-- **Theorem 4B (Exact Conway-Sloane `E_8` Spherical Shell Capacity for 22-Bit Codec):**
    1. For `||y||^2 <= 30` (`m = 15`), the `E_8` shell has EXACTLY `3,721,681` lattice points,
       fitting strictly inside `2^22 = 4,194,304` (`88.73%` utilization).
    2. For `||y||^2 <= 32` (`m = 16`), the `E_8` shell has `4,845,121 > 2^22` points, proving
       `||y||^2 <= 30` is the exact maximum complete spherical `E_8` shell fitting in 22 bits.
    3. Also pins the sibling 17-bit (`117,361 <= 2^17`) and 19-bit (`522,001 <= 2^19`) shells. -/
theorem e8_theta_shell_22bit_capacity_exact :
    (e8ThetaShellCount 15 = 3721681 ∧ e8ThetaShellCount 15 ≤ E8_CODE_CAP_22) ∧
    (e8ThetaShellCount 16 = 4845121 ∧ E8_CODE_CAP_22 < e8ThetaShellCount 16) ∧
    (e8ThetaShellCount 6 = 117361 ∧ e8ThetaShellCount 6 ≤ 2 ^ 17) ∧
    (e8ThetaShellCount 9 = 522001 ∧ e8ThetaShellCount 9 ≤ 2 ^ 19) := by
  decide

/-- Doubled-coordinate representation `z = 2*y in Z^8` of an `E_8` lattice vector `y`. -/
abbrev E8Vec := Fin 8 → Int

def e8CoordSum (z : E8Vec) : Int :=
  (List.finRange 8).foldl (fun acc i => acc + z i) 0

def e8NormSq4 (z : E8Vec) : Int :=
  (List.finRange 8).foldl (fun acc i => acc + z i * z i) 0

/-- Exact `E_8 = D_8 U (D_8 + 1/2)` membership predicate on doubled integer coordinates `z = 2y`:
    all coordinates share the same parity (`mod 2`) and `sum(z_i) = 0 (mod 4)`. -/
def isE8Doubled (z : E8Vec) : Prop :=
  (∀ i : Fin 8, z i % 2 = z ⟨0, by decide⟩ % 2) ∧ e8CoordSum z % 4 = 0

/-- Membership in the closed `E_8` spherical shell `||y||^2 <= maxNormSq` (`||2y||^2 <= 4*maxNormSq`). -/
def inE8Shell (maxNormSq : Nat) (z : E8Vec) : Prop :=
  isE8Doubled z ∧ e8NormSq4 z ≤ (4 * maxNormSq : Int)

/-- **Theorem 4C (Concrete `E_8` Shell-30 Inhabitation Witnesses):**
    Origin, `D_8` root `(2,2,0,0,0,0,0,0)`, `D_8+1/2` root `(1,1,1,1,1,1,1,1)`, and an exact
    boundary vector `(6,6,4,4,2,2,2,2)` (`||2y||^2 = 120 = 4*30`) all inhabit `inE8Shell 30`. -/
theorem e8_shell30_canonical_witnesses :
    inE8Shell E8_SHELL22_MAX_NORM_SQ (fun _ => 0) ∧
    inE8Shell E8_SHELL22_MAX_NORM_SQ (fun i => if i.val < 2 then 2 else 0) ∧
    inE8Shell E8_SHELL22_MAX_NORM_SQ (fun _ => 1) ∧
    inE8Shell E8_SHELL22_MAX_NORM_SQ
      (fun i => if i.val < 2 then 6 else if i.val < 4 then 4 else 2) := by
  refine ⟨⟨⟨fun _ => rfl, by decide⟩, by decide⟩,
          ⟨⟨fun i => by by_cases h2 : i.val < 2 <;> simp [h2], by decide⟩, by decide⟩,
          ⟨⟨fun _ => rfl, by decide⟩, by decide⟩,
          ⟨⟨fun i => by
              by_cases h2 : i.val < 2
              · simp [h2]
              · by_cases h4 : i.val < 4 <;> simp [h2, h4], by decide⟩, by decide⟩⟩

-- ----------------------------------------------------------------------------
-- 4.2 General 22-Bit Rank-Bijective Index Codec & Bit-Packer Zero Round-Trip Error
-- ----------------------------------------------------------------------------

/-- Abstract `22-bit` rank-bijective index codec over any finite spherical shell `S`
    of cardinality `N <= 2^22`. -/
structure RankBijectiveCodec22 (α : Type) (inShell : α → Prop) (N : Nat) where
  cap_le      : N ≤ E8_CODE_CAP_22
  rank        : (x : α) → inShell x → Fin N
  unrank      : Fin N → α
  unrank_mem  : ∀ idx : Fin N, inShell (unrank idx)
  unrank_rank : ∀ (x : α) (hx : inShell x), unrank (rank x hx) = x
  rank_unrank : ∀ idx : Fin N, rank (unrank idx) (unrank_mem idx) = idx

/-- Encode a shell element `x` into its fixed-width `22-bit` codeword (`BitVec 22`). -/
def encode22 {α : Type} {inShell : α → Prop} {N : Nat}
    (codec : RankBijectiveCodec22 α inShell N) (x : α) (hx : inShell x) : BitVec 22 :=
  BitVec.ofNat 22 (codec.rank x hx).val

/-- Decode a `22-bit` codeword (`BitVec 22`) back into the shell (returning `none` if out-of-range). -/
def decode22 {α : Type} {inShell : α → Prop} {N : Nat}
    (codec : RankBijectiveCodec22 α inShell N) (code : BitVec 22) : Option α :=
  if h : code.toNat < N then
    some (codec.unrank ⟨code.toNat, h⟩)
  else
    none

/-- **Theorem 4D (Exact Zero Round-Trip Error & Strict Injectivity of Any `22-bit` Rank-Bijective Codec):**
    For ANY finite shell `|S| = N <= 2^22` and ANY rank-bijective `22-bit` codec:
    1. Exact zero round-trip error: `decode22 (encode22 x hx) = some x` for every `x in S`.
    2. Strict injectivity: `encode22 x hx = encode22 y hy -> x = y`.
    3. Exact range containment: `(encode22 x hx).toNat < N <= 2^22`.
    4. Exact bijection onto valid codewords `[0 .. N - 1]`. -/
theorem e8_22bit_rank_codec_zero_roundtrip_and_injective
    {α : Type} {inShell : α → Prop} {N : Nat}
    (codec : RankBijectiveCodec22 α inShell N) :
    (∀ (x : α) (hx : inShell x), decode22 codec (encode22 codec x hx) = some x) ∧
    (∀ (x y : α) (hx : inShell x) (hy : inShell y),
      encode22 codec x hx = encode22 codec y hy → x = y) ∧
    (∀ (x : α) (hx : inShell x),
      (encode22 codec x hx).toNat < N ∧ (encode22 codec x hx).toNat < E8_CODE_CAP_22) ∧
    (∀ code : BitVec 22, code.toNat < N →
      ∃ (x : α) (hx : inShell x), encode22 codec x hx = code ∧ decode22 codec code = some x) := by
  have htoNat : ∀ (x : α) (hx : inShell x),
      (encode22 codec x hx).toNat = (codec.rank x hx).val := by
    intro x hx
    unfold encode22
    rw [BitVec.toNat_ofNat]
    have hltN : (codec.rank x hx).val < N := (codec.rank x hx).isLt
    have hcap : N ≤ 2 ^ 22 := codec.cap_le
    exact Nat.mod_eq_of_lt (Nat.lt_of_lt_of_le hltN hcap)
  have hrt : ∀ (x : α) (hx : inShell x), decode22 codec (encode22 codec x hx) = some x := by
    intro x hx
    unfold decode22
    have hval := htoNat x hx
    have hlt : (encode22 codec x hx).toNat < N := hval ▸ (codec.rank x hx).isLt
    simp only [hlt, ↓reduceDIte]
    have hfin : (⟨(encode22 codec x hx).toNat, hlt⟩ : Fin N) = codec.rank x hx := Fin.ext hval
    rw [hfin, codec.unrank_rank x hx]
  refine ⟨hrt, ?_, ?_, ?_⟩
  · intro x y hx hy heq
    have h1 := hrt x hx
    have h2 := hrt y hy
    rw [heq] at h1
    rw [h1] at h2
    exact Option.some.inj h2
  · intro x hx
    rw [htoNat x hx]
    have hltN := (codec.rank x hx).isLt
    exact ⟨hltN, Nat.lt_of_lt_of_le hltN codec.cap_le⟩
  · intro code hlt
    let idx : Fin N := ⟨code.toNat, hlt⟩
    let x := codec.unrank idx
    let hx := codec.unrank_mem idx
    have henc : encode22 codec x hx = code := by
      apply BitVec.eq_of_toNat_eq
      rw [htoNat x hx, codec.rank_unrank idx]
    have hdec : decode22 codec code = some x := by
      unfold decode22
      simp only [hlt, ↓reduceDIte]
      rfl
    exact ⟨x, hx, henc, hdec⟩

/-- Lossless bitstream packing of an arbitrary list of `22-bit` codewords (base `2^22`). -/
def pack22 : List (BitVec 22) → Nat
  | []      => 0
  | c :: cs => c.toNat + E8_CODE_CAP_22 * pack22 cs

/-- Lossless bitstream unpacking of `k` `22-bit` codewords from a packed word. -/
def unpack22 : Nat → Nat → List (BitVec 22)
  | 0,     _    => []
  | k + 1, bits =>
      BitVec.ofNat 22 (bits % E8_CODE_CAP_22) :: unpack22 k (bits / E8_CODE_CAP_22)

/-- **Theorem 4E (Multi-Vector `22-bit` Bitstream Pack/Unpack & End-to-End Stream Zero Error):**
    1. `unpack22 cs.length (pack22 cs) = cs` for every codeword stream `cs`.
    2. Encoding any stream of `E_8` shell vectors -> `pack22` -> `unpack22` -> `decode22`
       recovers the exact original vector stream with ZERO round-trip error. -/
theorem e8_22bit_stream_bitpack_zero_error :
    (∀ cs : List (BitVec 22), unpack22 cs.length (pack22 cs) = cs) ∧
    (∀ {α : Type} {inShell : α → Prop} {N : Nat}
      (codec : RankBijectiveCodec22 α inShell N)
      (xs : List {x : α // inShell x}),
      let codes := xs.map (fun s => encode22 codec s.val s.property)
      (unpack22 xs.length (pack22 codes)).map (decode22 codec) =
        xs.map (fun s => some s.val)) := by
  have hpack : ∀ cs : List (BitVec 22), unpack22 cs.length (pack22 cs) = cs := by
    intro cs
    induction cs with
    | nil => rfl
    | cons c rest ih =>
        simp only [List.length_cons, pack22, unpack22]
        have hcap_pos : 0 < E8_CODE_CAP_22 := by decide
        have hc_lt : c.toNat < E8_CODE_CAP_22 := c.isLt
        have hmod : (c.toNat + E8_CODE_CAP_22 * pack22 rest) % E8_CODE_CAP_22 = c.toNat := by
          rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hc_lt]
        have hdiv : (c.toNat + E8_CODE_CAP_22 * pack22 rest) / E8_CODE_CAP_22 = pack22 rest := by
          rw [Nat.add_mul_div_left _ _ hcap_pos, Nat.div_eq_of_lt hc_lt, Nat.zero_add]
        rw [hmod, hdiv, ih]
        congr 1
        apply BitVec.eq_of_toNat_eq
        rw [BitVec.toNat_ofNat]
        exact Nat.mod_eq_of_lt hc_lt
  refine ⟨hpack, ?_⟩
  intro α inShell N codec xs
  dsimp only
  have hlen : xs.length = (xs.map (fun s => encode22 codec s.val s.property)).length := by
    simp
  rw [hlen, hpack, List.map_map]
  have hfn : (fun s : {x : α // inShell x} => decode22 codec (encode22 codec s.val s.property)) =
      (fun s : {x : α // inShell x} => some s.val) := by
    funext s
    exact (e8_22bit_rank_codec_zero_roundtrip_and_injective codec).1 s.val s.property
  exact congrArg (fun f => xs.map f) hfn

-- Constructive lexicographic rank/unrank codec from ANY duplicate-free finite shell `S`
private def findIdxInList {α : Type} [DecidableEq α] (x : α) : List α → Nat
  | []      => 0
  | y :: ys => if x = y then 0 else 1 + findIdxInList x ys

private theorem findIdxInList_lt {α : Type} [DecidableEq α] {x : α} :
    ∀ {xs : List α}, x ∈ xs → findIdxInList x xs < xs.length
  | [], h => by cases h
  | y :: ys, h => by
      simp only [findIdxInList, List.length_cons]
      by_cases hxy : x = y
      · simp [hxy]
      · simp only [hxy, ↓reduceIte]
        cases h with
        | head => exact absurd rfl hxy
        | tail _ hmem =>
            have hlt := findIdxInList_lt hmem
            omega

private theorem getElem_findIdxInList {α : Type} [DecidableEq α] {x : α} :
    ∀ {xs : List α} (h : x ∈ xs), xs[findIdxInList x xs]'(findIdxInList_lt h) = x
  | [], h => by cases h
  | y :: ys, h => by
      by_cases hxy : x = y
      · subst hxy
        simp [findIdxInList]
      · have hmem : x ∈ ys := by
          cases h with
          | head => exact absurd rfl hxy
          | tail _ hm => exact hm
        have hidx : findIdxInList x (y :: ys) = 1 + findIdxInList x ys := by
          simp [findIdxInList, hxy]
        simp only [findIdxInList, hxy, ↓reduceIte, Nat.one_add, List.getElem_cons_succ]
        exact getElem_findIdxInList hmem

private theorem findIdxInList_getElem {α : Type} [DecidableEq α] :
    ∀ {xs : List α}, xs.Nodup → ∀ (i : Nat) (hi : i < xs.length),
      findIdxInList (xs[i]'hi) xs = i
  | [], _, i, hi => by simp at hi
  | y :: ys, hnodup, i, hi => by
      have ⟨hy_not, hnodup_ys⟩ := List.nodup_cons.mp hnodup
      cases i with
      | zero => simp [findIdxInList]
      | succ i' =>
          have hi' : i' < ys.length := Nat.lt_of_succ_lt_succ hi
          have hne : ys[i']'hi' ≠ y := fun heq => hy_not (heq ▸ List.getElem_mem hi')
          simp only [List.getElem_cons_succ, findIdxInList, hne, ↓reduceIte]
          rw [findIdxInList_getElem hnodup_ys i' hi']
          omega

/-- Constructive `22-bit` rank-bijective codec from any finite duplicate-free shell `S` with `|S| <= 2^22`. -/
def mkNodupCodec22 {α : Type} [DecidableEq α] (S : List α)
    (hnodup : S.Nodup) (hcap : S.length ≤ E8_CODE_CAP_22) :
    RankBijectiveCodec22 α (fun x => x ∈ S) S.length where
  cap_le      := hcap
  rank        := fun x hx => ⟨findIdxInList x S, findIdxInList_lt hx⟩
  unrank      := fun idx => S[idx.val]'idx.isLt
  unrank_mem  := fun idx => List.getElem_mem idx.isLt
  unrank_rank := fun _ hx => getElem_findIdxInList hx
  rank_unrank := fun idx => Fin.ext (findIdxInList_getElem hnodup idx.val idx.isLt)

/-- **Theorem 4F (Constructive Inhabitation for Any Finite Shell `|S| <= 2^22`):**
    Any duplicate-free finite shell `S` with `S.length <= 2^22` admits a concrete executable
    `22-bit` codec satisfying `decode22 (encode22 x hx) = some x` and strict injectivity. -/
theorem nodup_shell_22bit_codec_inhabited {α : Type} [DecidableEq α] (S : List α)
    (hnodup : S.Nodup) (hcap : S.length ≤ E8_CODE_CAP_22) :
    let codec := mkNodupCodec22 S hnodup hcap
    (∀ (x : α) (hx : x ∈ S), decode22 codec (encode22 codec x hx) = some x) ∧
    (∀ (x y : α) (hx : x ∈ S) (hy : y ∈ S),
      encode22 codec x hx = encode22 codec y hy → x = y) :=
  let h := e8_22bit_rank_codec_zero_roundtrip_and_injective (mkNodupCodec22 S hnodup hcap)
  ⟨h.1, h.2.1⟩

-- ----------------------------------------------------------------------------
-- 4.3 `:8085` Lossless Tier Isolation Firewall (Fail-Closed Defense-in-Depth)
-- ----------------------------------------------------------------------------

/-- Serving tier tag in checkpoint isolation manifests (`export_exl3_52l_multigpu.py`). -/
inductive ServingTier where
  | lossless_zero_kl
  | superluminal_only
  deriving DecidableEq, Repr

/-- Explicit machine-readable rejection reason from the serving port firewall. -/
inductive FirewallRejectReason where
  | notLosslessEligible
  | superluminalOnlyTier
  | portForbidden
  | portNotAllowed
  deriving DecidableEq, Repr

/-- Verdict returned by `checkPortFirewall`. -/
inductive FirewallVerdict where
  | allow
  | reject (reason : FirewallRejectReason)
  deriving DecidableEq, Repr

/-- Checkpoint isolation manifest governing port mounting eligibility. -/
structure CheckpointManifest where
  tier                  : ServingTier
  lossless_zero_kl_eligible : Bool
  code_bits_8d          : Nat
  allowed_ports         : List Nat
  forbidden_ports       : List Nat

/-- Fail-closed `:8085` / `:8086` serving-tier isolation firewall.
    On `:8085`, BOTH `lossless_zero_kl_eligible = true` AND `tier = lossless_zero_kl` are mandatory
    regardless of `allowed_ports` / `forbidden_ports` (defense-in-depth!). -/
def checkPortFirewall (m : CheckpointManifest) (targetPort : Nat) : FirewallVerdict :=
  if targetPort = PORT_LOSSLESS_8085 then
    if m.lossless_zero_kl_eligible = false then
      .reject .notLosslessEligible
    else if m.tier = .superluminal_only then
      .reject .superluminalOnlyTier
    else if PORT_LOSSLESS_8085 ∈ m.forbidden_ports then
      .reject .portForbidden
    else if PORT_LOSSLESS_8085 ∈ m.allowed_ports then
      .allow
    else
      .reject .portNotAllowed
  else
    if targetPort ∈ m.forbidden_ports then
      .reject .portForbidden
    else if targetPort ∈ m.allowed_ports then
      .allow
    else
      .reject .portNotAllowed

/-- Canonical `22-bit` (`2.875 bpw`) `E_8` EXL3 checkpoint manifest (`:8086` Superluminal only). -/
def e8_22bit_superluminal_manifest : CheckpointManifest where
  tier                  := .superluminal_only
  lossless_zero_kl_eligible := false
  code_bits_8d          := E8_CODE_BITS_22
  allowed_ports         := [PORT_SUPERLUMINAL_8086]
  forbidden_ports       := [PORT_LOSSLESS_8085]

/-- Spoofed manifest attempting to whitelist `:8085` while `lossless_zero_kl_eligible = false`. -/
def spoofed_nonlossless_manifest : CheckpointManifest where
  tier                  := .lossless_zero_kl
  lossless_zero_kl_eligible := false
  code_bits_8d          := E8_CODE_BITS_22
  allowed_ports         := [PORT_LOSSLESS_8085, PORT_SUPERLUMINAL_8086]
  forbidden_ports       := []

/-- Spoofed manifest attempting to whitelist `:8085` while `tier = superluminal_only`. -/
def spoofed_superluminal_tier_manifest : CheckpointManifest where
  tier                  := .superluminal_only
  lossless_zero_kl_eligible := true
  code_bits_8d          := E8_CODE_BITS_22
  allowed_ports         := [PORT_LOSSLESS_8085, PORT_SUPERLUMINAL_8086]
  forbidden_ports       := []

/-- **Theorem 4G (`:8085` Fail-Closed Isolation Firewall):**
    1. ANY checkpoint with `lossless_zero_kl_eligible = false` is STRICTLY REJECTED on `:8085`.
    2. ANY checkpoint with `tier = superluminal_only` is STRICTLY REJECTED on `:8085`.
    3. Exact necessary & sufficient admission criterion on `:8085`:
       `checkPortFirewall m 8085 = .allow <-> lossless_zero_kl_eligible = true /\ tier = lossless_zero_kl /\ 8085 notin forbidden /\ 8085 in allowed`.
    4. Canonical `22-bit` (`2.875 bpw`) `E_8` manifest is allowed on `:8086` and rejected on `:8085`,
       AND both spoofed manifests trying to force `8085 in allowed_ports` are STILL REJECTED on `:8085`! -/
theorem firewall_8085_fail_closed_isolation :
    (∀ m : CheckpointManifest, m.lossless_zero_kl_eligible = false →
      checkPortFirewall m PORT_LOSSLESS_8085 = .reject .notLosslessEligible ∧
      checkPortFirewall m PORT_LOSSLESS_8085 ≠ .allow) ∧
    (∀ m : CheckpointManifest, m.tier = .superluminal_only →
      checkPortFirewall m PORT_LOSSLESS_8085 ≠ .allow) ∧
    (∀ m : CheckpointManifest,
      checkPortFirewall m PORT_LOSSLESS_8085 = .allow ↔
        (m.lossless_zero_kl_eligible = true ∧
         m.tier = .lossless_zero_kl ∧
         PORT_LOSSLESS_8085 ∉ m.forbidden_ports ∧
         PORT_LOSSLESS_8085 ∈ m.allowed_ports)) ∧
    (checkPortFirewall e8_22bit_superluminal_manifest PORT_LOSSLESS_8085 = .reject .notLosslessEligible ∧
     checkPortFirewall e8_22bit_superluminal_manifest PORT_SUPERLUMINAL_8086 = .allow ∧
     checkPortFirewall spoofed_nonlossless_manifest PORT_LOSSLESS_8085 = .reject .notLosslessEligible ∧
     checkPortFirewall spoofed_superluminal_tier_manifest PORT_LOSSLESS_8085 = .reject .superluminalOnlyTier) := by
  have h1 : ∀ m : CheckpointManifest, m.lossless_zero_kl_eligible = false →
      checkPortFirewall m PORT_LOSSLESS_8085 = .reject .notLosslessEligible ∧
      checkPortFirewall m PORT_LOSSLESS_8085 ≠ .allow := by
    intro m hf
    have heq : checkPortFirewall m PORT_LOSSLESS_8085 = .reject .notLosslessEligible := by
      unfold checkPortFirewall
      simp [hf]
    exact ⟨heq, by rw [heq]; intro h; cases h⟩
  have h2 : ∀ m : CheckpointManifest, m.tier = .superluminal_only →
      checkPortFirewall m PORT_LOSSLESS_8085 ≠ .allow := by
    intro m ht
    unfold checkPortFirewall
    simp only [↓reduceIte, ht]
    cases m.lossless_zero_kl_eligible <;> simp
  have h3 : ∀ m : CheckpointManifest,
      checkPortFirewall m PORT_LOSSLESS_8085 = .allow ↔
        (m.lossless_zero_kl_eligible = true ∧
         m.tier = .lossless_zero_kl ∧
         PORT_LOSSLESS_8085 ∉ m.forbidden_ports ∧
         PORT_LOSSLESS_8085 ∈ m.allowed_ports) := by
    intro m
    unfold checkPortFirewall
    simp only [↓reduceIte]
    cases helig : m.lossless_zero_kl_eligible with
    | false => simp
    | true =>
        cases htier : m.tier with
        | superluminal_only => simp
        | lossless_zero_kl =>
            simp only [Bool.true_eq_false, ↓reduceIte, reduceCtorEq]
            by_cases hforb : PORT_LOSSLESS_8085 ∈ m.forbidden_ports
            · simp [hforb]
            · by_cases hall : PORT_LOSSLESS_8085 ∈ m.allowed_ports
              · simp [hforb, hall]
              · simp [hforb, hall]
  exact ⟨h1, h2, h3, by decide⟩
-- ============================================================================
-- Section 5: Unified Wave 9 Master Certification Theorem
-- ============================================================================

/-- **Wave 9 Master Certification Theorem (`wave9_muse_glimmer_master_cert`):**
    Single machine-checked conjunction certifying ALL 4 Wave 9 formal theorems under
    pure Lean 4.35.0 (`Init` only, 0 sorrys, 0 custom axioms, 0 warnings):
      1. `OmniTrie64` 64-node DAG `Bitmask64` equivalence, greedy & stochastic coupling
         exact `0.000000 KL` autoregressive equivalence, and `M = 16 -> M = 64` expected
         accepted prefix dominance (`E[acc(T_64)] >= E[acc(T_16)]`),
      2. `GraphedWarpPda-DFlashFusion` forced-splice `0.000000 KL` conditional parity
         (`|Valid(s)| == 1`), multi-step mixed `[forced + DFlash]` conditional parity,
         per-token grammar soundness (`t_m in Valid(s_m)`), and fail-closed halt on
         `Valid(s_m) == empty`,
      3. `B = 64` preemptive `512`-tok chunked-prefill bounded interactive TTFT
         (`<= 1` background chunk + `1` decode tick, independent of `L = 128K`) AND
         strict starvation-freedom (`<= ceil(L / C)` chunks, `<= 64*(A+1)*ceil(L/C)` ticks),
      4. `22-bit` (`2.875 bpw`) `E_8` spherical shell (`3,721,681 <= 2^22`) rank-bijective
         codec exact zero round-trip error (`decode (encode x) = some x`), strict injectivity,
         bitstream pack/unpack invertibility, AND `:8085` fail-closed isolation firewall
         rejecting every checkpoint with `lossless_zero_kl_eligible = false` or `tier = superluminal_only`. -/
theorem wave9_muse_glimmer_master_cert
    -- 1. OmniTrie64 parameters
    {V : Nat} (T16 T64 : OmniTrie64 V) (hsub : SubTree T16 T64)
    (target : List (Fin V) → Fin V → Q)
    (ht : ∀ pref, IsProbDist (target pref))
    (qDraft : Fin 64 → Fin V → Q)
    (hqDraft : ∀ i : Fin 64, IsProbDist (qDraft i))
    (greedyNext : List (Fin V) → Fin V)
    (ctx seq : List (Fin V)) (iNode jNode : Fin 64)
    -- 2. GraphedWarpPda-DFlashFusion parameters
    {S Γ : Type} (pda : DetPda V S Γ)
    (hposMass : ∀ pref cfg, ¬ IsEmptyValid pda cfg → 0 < validMass pda cfg (target pref))
    (cfgForced : PdaConfig S Γ) (tStar : Fin V)
    (huniq : IsForcedUnique pda cfgForced tStar)
    (htStarPos : 0 < target ctx tStar)
    (plan : List (FusionPlanStep V))
    (hplanQ : ∀ q, FusionPlanStep.dflashDraft q ∈ plan → IsProbDist q)
    (cfg0 : PdaConfig S Γ) (hcfg0Stack : cfg0.stack.length ≤ pda.maxStackDepth)
    (props : List (MixedProposal V))
    -- 3. B=64 Preemptive 512-tok Chunked-Prefill parameters
    (A : Nat) (hA : 1 ≤ A)
    (stShort : SchedState) (hwfShort : SchedWF CHUNK_CAP_512 A stShort)
    (iShort : Fin 64) (lenShort : Nat)
    (hShortSlot : stShort.slots iShort = .prefill lenShort true)
    (hShortHead : findShortSlot stShort.slots = some iShort)
    (stBg : SchedState) (hwfBg : SchedWF CHUNK_CAP_512 A stBg)
    (jBg : Fin 64) (hjBg : stBg.slots jBg = .prefill LONG_PREFILL_128K false)
    (adv : Nat → SchedState → SchedState)
    (hadv : ValidAdversary CHUNK_CAP_512 A jBg adv)
    -- 4. 22-bit E_8 Codec & :8085 Firewall parameters
    {α : Type} {inShell : α → Prop} {N : Nat}
    (codec : RankBijectiveCodec22 α inShell N)
    (xShell : α) (hxShell : inShell xShell)
    (mBad : CheckpointManifest) :
    -- 1. OmniTrie64
    ((bitmaskHas (ancestorMask T64 iNode) jNode = true ↔ IsAncestor T64.parent iNode jNode) ∧
     omnitrie64GreedyVerify T64 greedyNext ctx =
       arGreedy greedyNext ctx (omnitrie64GreedyVerify T64 greedyNext ctx).length ∧
     omnitrie64CoupledSeqProb T64 target qDraft root64 ctx seq = arSeqProb target ctx seq ∧
     tvDist (fun v => omnitrie64CoupledSeqProb T64 target qDraft root64 ctx [v]) (target ctx) = 0 ∧
     expectedAccLen T16 target ctx ≤ expectedAccLen T64 target ctx) ∧
    -- 2. GraphedWarpPda-DFlashFusion
    (tvDist (pointDist tStar) (maskedTargetDist pda cfgForced (target ctx)) = 0 ∧
     fusedPdaSeqProb pda target cfg0 ctx plan seq = maskedArSeqProb pda target cfg0 ctx seq ∧
     runPda pda cfg0 (execFusedPdaCommit pda cfg0 props).committed =
       some (execFusedPdaCommit pda cfg0 props).finalCfg ∧
     (∀ (m : Nat) (hm : m < (execFusedPdaCommit pda cfg0 props).committed.length),
       ∃ sm, runPda pda cfg0 ((execFusedPdaCommit pda cfg0 props).committed.take m) = some sm ∧
             pdaValid pda sm ((execFusedPdaCommit pda cfg0 props).committed[m]'hm) = true)) ∧
    -- 3. B=64 Preemptive 512-tok Chunked-Prefill
    (((schedStep CHUNK_CAP_512 A stShort).ranBgChunk = false ∧
      (schedStep CHUNK_CAP_512 A stShort).next.slots iShort = .decoding 1) ∨
     ((schedStep CHUNK_CAP_512 A stShort).ranBgChunk = true ∧
      (schedStep CHUNK_CAP_512 A stShort).prefillTokens ≤ CHUNK_CAP_512 ∧
      (schedStep CHUNK_CAP_512 A (schedStep CHUNK_CAP_512 A stShort).next).ranBgChunk = false ∧
      (schedStep CHUNK_CAP_512 A (schedStep CHUNK_CAP_512 A stShort).next).next.slots iShort = .decoding 1)) ∧
    (∃ tDone ≤ 64 * (A + 1) * 256,
      ((runAdversarialTrace CHUNK_CAP_512 A jBg adv stBg tDone).1.slots jBg).isDecoding = true ∧
      (runAdversarialTrace CHUNK_CAP_512 A jBg adv stBg tDone).2 ≤ 256) ∧
    -- 4. 22-bit (2.875 bpw) E_8 Spherical Shell & :8085 Isolation Firewall
    ((Q.ofNat E8_CODE_BITS_22) / (Q.ofNat E8_DIM) +
       (Q.ofNat E8_SCALE_BITS) / (Q.ofNat E8_SCALE_GROUP) = (Q.ofNat 23) / (Q.ofNat 8) ∧
     e8ThetaShellCount 15 ≤ E8_CODE_CAP_22 ∧
     decode22 codec (encode22 codec xShell hxShell) = some xShell ∧
     ((mBad.lossless_zero_kl_eligible = false ∨ mBad.tier = .superluminal_only) →
       checkPortFirewall mBad PORT_LOSSLESS_8085 ≠ .allow)) := by
  have t1a := omnitrie64_bitmask64_iff_isAncestor T64 iNode jNode
  have t1g := (omnitrie64_greedy_verify_exact_ar_equiv T64 greedyNext ctx).1
  have t1c := omnitrie64_exact_coupling_seq_equiv T64 target qDraft ht hqDraft
  have t1w := (omnitrie64_widening_16_to_64_dominance hsub target (fun pref v => (ht pref).1 v) ctx).1.1
  have t2f := (pda_forced_splice_exact_zero_kl_parity pda cfgForced huniq htStarPos).2.2.1
  have t2m := graphed_warp_pda_dflash_fusion_multistep_zero_kl pda target ht hposMass plan hplanQ cfg0 ctx seq
  have t2c := (graphed_warp_pda_dflash_committed_sound_and_fail_closed pda).1 props cfg0 hcfg0Stack
  have t3a := interactive_ttft_le_one_chunk_plus_one_decode hA hwfShort hShortSlot hShortHead
  have t3b := (bg_prefill_starvation_free_and_chunk_bound
    (C := CHUNK_CAP_512) (A := A) (by decide) hwfBg (by decide) hjBg hadv).1
  rw [ceilDiv_128k_512] at t3b
  have t4r := e8_22bit_bitrate_exact_2875_bpw.1
  have t4s := e8_theta_shell_22bit_capacity_exact.1.2
  have t4c := (e8_22bit_rank_codec_zero_roundtrip_and_injective codec).1 xShell hxShell
  have t4fw := firewall_8085_fail_closed_isolation
  refine ⟨⟨t1a, t1g, t1c.1 root64 ctx seq, t1c.2.1 ctx, t1w⟩,
          ⟨t2f, t2m, t2c.1, ?_⟩,
          t3a, t3b,
          ⟨t4r, t4s, t4c, ?_⟩⟩
  · intro m hm
    rcases t2c.2.2 m hm with ⟨sm, hsm_run, hsm_val, _⟩
    exact ⟨sm, hsm_run, hsm_val⟩
  · intro hbad
    cases hbad with
    | inl hfalse => exact (t4fw.1 mBad hfalse).2
    | inr htier  => exact t4fw.2.1 mBad htier

end NeuTRGlimmerWave9Cert

-- ============================================================================
-- Section 6: Machine-Checked Axiom Audit (Confirm ZERO `sorryAx`, ZERO custom)
-- ============================================================================
#print axioms NeuTRGlimmerWave9Cert.spectr_single_coupling_exact_marginal
#print axioms NeuTRGlimmerWave9Cert.omnitrie64_bitmask64_iff_isAncestor
#print axioms NeuTRGlimmerWave9Cert.omnitrie64_bitmask64_lower_triangular
#print axioms NeuTRGlimmerWave9Cert.omnitrie64_greedy_verify_exact_ar_equiv
#print axioms NeuTRGlimmerWave9Cert.omnitrie64_multi_round_greedy_exact_ar_equiv
#print axioms NeuTRGlimmerWave9Cert.specTrNodeSplit_exact_sum
#print axioms NeuTRGlimmerWave9Cert.omnitrie64_exact_coupling_seq_equiv
#print axioms NeuTRGlimmerWave9Cert.omnitrie64_treeExpAcc_eq_sum_reachProb
#print axioms NeuTRGlimmerWave9Cert.omnitrie64_widening_16_to_64_dominance
#print axioms NeuTRGlimmerWave9Cert.pda_validCount_characterization
#print axioms NeuTRGlimmerWave9Cert.maskedTargetDist_isProbDist_and_support
#print axioms NeuTRGlimmerWave9Cert.pda_forced_splice_exact_zero_kl_parity
#print axioms NeuTRGlimmerWave9Cert.pda_dflash_masked_coupling_exact_and_sound
#print axioms NeuTRGlimmerWave9Cert.pda_global_conditional_forced_splice_zero_kl
#print axioms NeuTRGlimmerWave9Cert.graphed_warp_pda_dflash_fusion_multistep_zero_kl
#print axioms NeuTRGlimmerWave9Cert.graphed_warp_pda_dflash_committed_sound_and_fail_closed
#print axioms NeuTRGlimmerWave9Cert.pda_nonunique_splice_kl_leak_counterexample
#print axioms NeuTRGlimmerWave9Cert.ceilDiv_128k_512
#print axioms NeuTRGlimmerWave9Cert.schedStep_budget_and_wf
#print axioms NeuTRGlimmerWave9Cert.interactive_ttft_le_one_chunk_plus_one_decode
#print axioms NeuTRGlimmerWave9Cert.schedStep_bg_progress
#print axioms NeuTRGlimmerWave9Cert.bg_prefill_starvation_free_and_chunk_bound
#print axioms NeuTRGlimmerWave9Cert.unaged_priority_starvation_counterexample
#print axioms NeuTRGlimmerWave9Cert.e8_22bit_bitrate_exact_2875_bpw
#print axioms NeuTRGlimmerWave9Cert.e8_theta_shell_22bit_capacity_exact
#print axioms NeuTRGlimmerWave9Cert.e8_shell30_canonical_witnesses
#print axioms NeuTRGlimmerWave9Cert.e8_22bit_rank_codec_zero_roundtrip_and_injective
#print axioms NeuTRGlimmerWave9Cert.e8_22bit_stream_bitpack_zero_error
#print axioms NeuTRGlimmerWave9Cert.nodup_shell_22bit_codec_inhabited
#print axioms NeuTRGlimmerWave9Cert.firewall_8085_fail_closed_isolation
#print axioms NeuTRGlimmerWave9Cert.wave9_muse_glimmer_master_cert
