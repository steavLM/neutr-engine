/-
  SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

  NeuTRGlimmerOutputCert.lean -- Certified Output-Space Support & Anytime Pull
  Formal Specification & Certification Module (:8086 Superluminal Only)

  Scope:
    - Verifies abstract state-machine, fractional support-function (Dinkelbach),
      multi-head Minkowski sum, greedy argmax necessary-and-sufficient
      preservation, sharp Dobrushin / softmax tanh(Delta/4) perturbation,
      subspace-split IR + orthogonal key envelope, and anytime block-pull
      monotonicity specifications over exact ordered rationals `Q`.

  Properties:
    - Pure Lean 4.35.0 core stdlib (`Init` only; zero Mathlib dependency)
    - Zero `sorry`, zero custom axioms, zero warnings (`-DwarningAsError=true`)
    - Machine-checks:
        1. Hard `:8085` Dual-Port Firewall (`FLAG_SUPER_OUTPUT_CERT` & `authorizeOutputCert`).
        2. Exact Fractional Support Function `sigma_Y(p)` & Dinkelbach Optimality +
           Sorted Prefix-Threshold Breakpoint & Global Scan Attainability.
        3. Exact Additive Multi-Head Minkowski Sum `sigma_O(p)` (zero-slack bound & attainment).
        4. Exact Greedy Argmax Preservation Theorem (Necessary & Sufficient).
        5. Sharp Softmax Logit-Perturbation Bound (`(R - 1) / (R + 1) = tanh(Delta/4)`).
        6. Subspace-Split IR + Orthogonal Key Envelope Soundness & Anytime Block-Pull
           Refinement Monotonicity.
        7. Unified `output_cert_master_cert` + `#print axioms` audit.
-/

namespace NeuTRGlimmerOutputCert

-- ============================================================================
-- Section 0: Pure Init Exact Ordered Rational Field `Q` & Vector Algebra
-- ============================================================================

private theorem int_le_of_mul_le_mul_pos_right {a b c : Int} (hc : 0 < c) (h : a * c ≤ b * c) :
    a ≤ b := by
  by_cases hab : a ≤ b
  · exact hab
  · have hlt : b < a := Int.lt_of_not_ge hab
    have hpos : 0 < a - b := by omega
    have hmul : 0 < (a - b) * c := Int.mul_pos hpos hc
    rw [Int.sub_mul] at hmul
    omega

private theorem int_lt_of_mul_lt_mul_pos_right {a b c : Int} (hc : 0 < c) (h : a * c < b * c) :
    a < b := by
  by_cases hab : a < b
  · exact hab
  · have hge : b ≤ a := Int.le_of_not_gt hab
    have hnn : 0 ≤ a - b := by omega
    have hmul : 0 ≤ (a - b) * c := Int.mul_nonneg hnn (Int.le_of_lt hc)
    rw [Int.sub_mul] at hmul
    omega

private theorem int_eq_of_mul_eq_mul_pos_right {a b c : Int} (hc : 0 < c) (h : a * c = b * c) :
    a = b :=
  Int.le_antisymm
    (int_le_of_mul_le_mul_pos_right hc (Int.le_of_eq h))
    (int_le_of_mul_le_mul_pos_right hc (Int.le_of_eq h.symm))

private theorem int_mul_le_mul_of_nonneg_right {a b c : Int} (hab : a ≤ b) (hc : 0 ≤ c) :
    a * c ≤ b * c := by
  have hnn : 0 ≤ (b - a) * c := Int.mul_nonneg (by omega) hc
  rw [Int.sub_mul] at hnn
  omega

private theorem int_mul_lt_mul_of_pos_right {a b c : Int} (hab : a < b) (hc : 0 < c) :
    a * c < b * c := by
  have hpos : 0 < (b - a) * c := Int.mul_pos (by omega) hc
  rw [Int.sub_mul] at hpos
  omega

private theorem int_sq_nonneg (x : Int) : 0 ≤ x * x := by
  by_cases hx : 0 ≤ x
  · exact Int.mul_nonneg hx hx
  · have hnx : 0 ≤ -x := by omega
    have h := Int.mul_nonneg hnx hnx
    rw [Int.neg_mul, Int.mul_neg, Int.neg_neg] at h
    exact h

structure Q where
  num : Int
  den : Int
  den_pos : 0 < den

namespace Q

def ofInt (z : Int) : Q := ⟨z, 1, by decide⟩
def ofNat (n : Nat) : Q := ofInt (Int.ofNat n)
def zero : Q := ⟨0, 1, by decide⟩
def one  : Q := ⟨1, 1, by decide⟩

def eqv (a b : Q) : Prop := a.num * b.den = b.num * a.den
def le  (a b : Q) : Prop := a.num * b.den ≤ b.num * a.den
def lt  (a b : Q) : Prop := a.num * b.den < b.num * a.den

def leDec (a b : Q) : Bool := decide (a.num * b.den ≤ b.num * a.den)
def ltDec (a b : Q) : Bool := decide (a.num * b.den < b.num * a.den)

def neg (a : Q) : Q := ⟨-a.num, a.den, a.den_pos⟩

def add (a b : Q) : Q :=
  ⟨a.num * b.den + b.num * a.den, a.den * b.den, Int.mul_pos a.den_pos b.den_pos⟩

def sub (a b : Q) : Q :=
  ⟨a.num * b.den - b.num * a.den, a.den * b.den, Int.mul_pos a.den_pos b.den_pos⟩

def mul (a b : Q) : Q :=
  ⟨a.num * b.num, a.den * b.den, Int.mul_pos a.den_pos b.den_pos⟩

def max (a b : Q) : Q :=
  if leDec a b then b else a

def abs (a : Q) : Q :=
  ⟨if 0 ≤ a.num then a.num else -a.num, a.den, a.den_pos⟩

theorem num_pos_of_lt_zero {b : Q} (hb : lt zero b) : 0 < b.num := by
  unfold lt zero at hb
  dsimp only at hb
  omega

def divPos (a b : Q) (hb : lt zero b) : Q :=
  ⟨a.num * b.den, a.den * b.num, Int.mul_pos a.den_pos (num_pos_of_lt_zero hb)⟩

def sumList : List Q → Q
  | []      => zero
  | x :: xs => add x (sumList xs)

theorem leDec_eq_true {a b : Q} : leDec a b = true ↔ le a b := by
  unfold leDec le
  simp only [decide_eq_true_eq]

theorem ltDec_eq_true {a b : Q} : ltDec a b = true ↔ lt a b := by
  unfold ltDec lt
  simp only [decide_eq_true_eq]

theorem eqv_refl (a : Q) : eqv a a := rfl

theorem eqv_symm {a b : Q} (h : eqv a b) : eqv b a := h.symm

theorem eqv_trans {a b c : Q} (h1 : eqv a b) (h2 : eqv b c) : eqv a c := by
  unfold eqv at *
  have hmul : (a.num * c.den) * b.den = (c.num * a.den) * b.den := by
    have e1 : a.num * b.den * c.den = b.num * a.den * c.den := congrArg (· * c.den) h1
    have e2 : b.num * c.den * a.den = c.num * b.den * a.den := congrArg (· * a.den) h2
    grind
  exact int_eq_of_mul_eq_mul_pos_right b.den_pos hmul

theorem le_refl (a : Q) : le a a := Int.le_refl _

theorem le_of_eqv {a b : Q} (h : eqv a b) : le a b := Int.le_of_eq h

theorem le_antisymm_eqv {a b : Q} (h1 : le a b) (h2 : le b a) : eqv a b :=
  Int.le_antisymm h1 h2

theorem le_of_lt {a b : Q} (h : lt a b) : le a b := Int.le_of_lt h

theorem not_lt_of_le {a b : Q} (h : le a b) : ¬ lt b a := by
  unfold le lt at *
  omega

theorem le_of_not_lt {a b : Q} (h : ¬ lt a b) : le b a := by
  unfold le lt at *
  omega

theorem le_trans {a b c : Q} (h1 : le a b) (h2 : le b c) : le a c := by
  unfold le at *
  have e1 : a.num * b.den * c.den ≤ b.num * a.den * c.den :=
    int_mul_le_mul_of_nonneg_right h1 (Int.le_of_lt c.den_pos)
  have e2 : b.num * c.den * a.den ≤ c.num * b.den * a.den :=
    int_mul_le_mul_of_nonneg_right h2 (Int.le_of_lt a.den_pos)
  have hmul : (a.num * c.den) * b.den ≤ (c.num * a.den) * b.den := by
    have c1 : (a.num * c.den) * b.den = a.num * b.den * c.den := by ac_rfl
    have c2 : b.num * a.den * c.den = b.num * c.den * a.den := by ac_rfl
    have c3 : c.num * b.den * a.den = (c.num * a.den) * b.den := by ac_rfl
    rw [c1, ← c3]
    exact Int.le_trans e1 (by rw [c2]; exact e2)
  exact int_le_of_mul_le_mul_pos_right b.den_pos hmul

theorem lt_of_le_of_lt {a b c : Q} (h1 : le a b) (h2 : lt b c) : lt a c := by
  unfold le lt at *
  have e1 : a.num * b.den * c.den ≤ b.num * a.den * c.den :=
    int_mul_le_mul_of_nonneg_right h1 (Int.le_of_lt c.den_pos)
  have e2 : b.num * c.den * a.den < c.num * b.den * a.den :=
    int_mul_lt_mul_of_pos_right h2 a.den_pos
  have hmul : (a.num * c.den) * b.den < (c.num * a.den) * b.den := by
    have c1 : (a.num * c.den) * b.den = a.num * b.den * c.den := by ac_rfl
    have c2 : b.num * a.den * c.den = b.num * c.den * a.den := by ac_rfl
    have c3 : c.num * b.den * a.den = (c.num * a.den) * b.den := by ac_rfl
    rw [c1, ← c3]
    exact Int.lt_of_le_of_lt e1 (by rw [c2]; exact e2)
  exact int_lt_of_mul_lt_mul_pos_right b.den_pos hmul

theorem lt_of_lt_of_le {a b c : Q} (h1 : lt a b) (h2 : le b c) : lt a c := by
  unfold le lt at *
  have e1 : a.num * b.den * c.den < b.num * a.den * c.den :=
    int_mul_lt_mul_of_pos_right h1 c.den_pos
  have e2 : b.num * c.den * a.den ≤ c.num * b.den * a.den :=
    int_mul_le_mul_of_nonneg_right h2 (Int.le_of_lt a.den_pos)
  have hmul : (a.num * c.den) * b.den < (c.num * a.den) * b.den := by
    have c1 : (a.num * c.den) * b.den = a.num * b.den * c.den := by ac_rfl
    have c2 : b.num * a.den * c.den = b.num * c.den * a.den := by ac_rfl
    have c3 : c.num * b.den * a.den = (c.num * a.den) * b.den := by ac_rfl
    rw [c1, ← c3]
    exact Int.lt_of_lt_of_le e1 (by rw [c2]; exact e2)
  exact int_lt_of_mul_lt_mul_pos_right b.den_pos hmul

theorem le_of_eqv_left {a a' b : Q} (he : eqv a a') (h : le a' b) : le a b :=
  le_trans (le_of_eqv he) h

theorem le_of_eqv_right {a b b' : Q} (he : eqv b b') (h : le a b) : le a b' :=
  le_trans h (le_of_eqv he)

theorem lt_of_eqv_left {a a' b : Q} (he : eqv a a') (h : lt a' b) : lt a b :=
  lt_of_le_of_lt (le_of_eqv he) h

theorem lt_of_eqv_right {a b b' : Q} (he : eqv b b') (h : lt a b) : lt a b' :=
  lt_of_lt_of_le h (le_of_eqv he)

theorem num_nonneg_of_le_zero {a : Q} (h : le zero a) : 0 ≤ a.num := by
  unfold le zero at h
  dsimp only at h
  omega

theorem zero_le_of_num_nonneg {a : Q} (h : 0 ≤ a.num) : le zero a := by
  unfold le zero
  dsimp only
  omega

theorem zero_lt_of_num_pos {a : Q} (h : 0 < a.num) : lt zero a := by
  unfold lt zero
  dsimp only
  omega

theorem add_le_add {a b c d : Q} (h1 : le a b) (h2 : le c d) : le (add a c) (add b d) := by
  unfold le add at *
  dsimp only
  rw [Int.add_mul, Int.add_mul]
  have e1 : a.num * c.den * (b.den * d.den) ≤ b.num * d.den * (a.den * c.den) := by
    have t := int_mul_le_mul_of_nonneg_right h1 (Int.le_of_lt (Int.mul_pos c.den_pos d.den_pos))
    have l : a.num * c.den * (b.den * d.den) = (a.num * b.den) * (c.den * d.den) := by ac_rfl
    have r : b.num * d.den * (a.den * c.den) = (b.num * a.den) * (c.den * d.den) := by ac_rfl
    rw [l, r]; exact t
  have e2 : c.num * a.den * (b.den * d.den) ≤ d.num * b.den * (a.den * c.den) := by
    have t := int_mul_le_mul_of_nonneg_right h2 (Int.le_of_lt (Int.mul_pos a.den_pos b.den_pos))
    have l : c.num * a.den * (b.den * d.den) = (c.num * d.den) * (a.den * b.den) := by ac_rfl
    have r : d.num * b.den * (a.den * c.den) = (d.num * c.den) * (a.den * b.den) := by ac_rfl
    rw [l, r]; exact t
  exact Int.add_le_add e1 e2

theorem add_eqv_add {a b c d : Q} (h1 : eqv a b) (h2 : eqv c d) : eqv (add a c) (add b d) :=
  le_antisymm_eqv (add_le_add (le_of_eqv h1) (le_of_eqv h2))
                  (add_le_add (le_of_eqv h1.symm) (le_of_eqv h2.symm))

theorem neg_le_neg {a b : Q} (h : le a b) : le (neg b) (neg a) := by
  unfold le neg at *
  dsimp only
  rw [Int.neg_mul, Int.neg_mul]
  omega

theorem neg_eqv_neg {a b : Q} (h : eqv a b) : eqv (neg a) (neg b) :=
  le_antisymm_eqv (neg_le_neg (le_of_eqv h.symm)) (neg_le_neg (le_of_eqv h))

theorem neg_add_eqv (a b : Q) : eqv (neg (add a b)) (add (neg a) (neg b)) := by
  unfold eqv add neg
  dsimp only
  grind

theorem sub_eqv_add_neg (a b : Q) : eqv (sub a b) (add a (neg b)) := by
  unfold eqv sub add neg
  dsimp only
  grind

theorem sub_le_sub {a b c d : Q} (h1 : le a b) (h2 : le d c) : le (sub a c) (sub b d) :=
  le_of_eqv_left (sub_eqv_add_neg a c)
    (le_of_eqv_right (eqv_symm (sub_eqv_add_neg b d)) (add_le_add h1 (neg_le_neg h2)))

theorem sub_eqv_sub {a b c d : Q} (h1 : eqv a b) (h2 : eqv c d) : eqv (sub a c) (sub b d) :=
  le_antisymm_eqv (sub_le_sub (le_of_eqv h1) (le_of_eqv h2.symm))
                  (sub_le_sub (le_of_eqv h1.symm) (le_of_eqv h2))

theorem add_comm_eqv (a b : Q) : eqv (add a b) (add b a) := by
  unfold eqv add
  dsimp only
  grind

theorem add_assoc_eqv (a b c : Q) : eqv (add (add a b) c) (add a (add b c)) := by
  unfold eqv add
  dsimp only
  grind

theorem add_zero_eqv (a : Q) : eqv (add a zero) a := by
  unfold eqv add zero
  dsimp only
  grind

theorem zero_add_eqv (a : Q) : eqv (add zero a) a :=
  eqv_trans (add_comm_eqv zero a) (add_zero_eqv a)

theorem sub_self_eqv (a : Q) : eqv (sub a a) zero := by
  unfold eqv sub zero
  dsimp only
  grind

theorem sub_zero_eqv (a : Q) : eqv (sub a zero) a := by
  unfold eqv sub zero
  dsimp only
  grind

theorem add_sub_cancel_eqv (a b : Q) : eqv (add (sub a b) b) a := by
  unfold eqv add sub
  dsimp only
  grind

theorem sub_add_sub_eqv (a1 b1 a2 b2 : Q) :
    eqv (sub (add a1 b1) (add a2 b2)) (add (sub a1 a2) (sub b1 b2)) := by
  unfold eqv add sub
  dsimp only
  grind

theorem mul_comm_eqv (a b : Q) : eqv (mul a b) (mul b a) := by
  unfold eqv mul
  dsimp only
  ac_rfl

theorem mul_assoc_eqv (a b c : Q) : eqv (mul (mul a b) c) (mul a (mul b c)) := by
  unfold eqv mul
  dsimp only
  ac_rfl

theorem mul_one_eqv (a : Q) : eqv (mul a one) a := by
  unfold eqv mul one
  dsimp only
  grind

theorem one_mul_eqv (a : Q) : eqv (mul one a) a :=
  eqv_trans (mul_comm_eqv one a) (mul_one_eqv a)

theorem mul_zero_eqv (a : Q) : eqv (mul a zero) zero := by
  unfold eqv mul zero
  dsimp only
  grind

theorem zero_mul_eqv (a : Q) : eqv (mul zero a) zero :=
  eqv_trans (mul_comm_eqv zero a) (mul_zero_eqv a)

theorem mul_neg_eqv (a b : Q) : eqv (mul a (neg b)) (neg (mul a b)) := by
  unfold eqv mul neg
  dsimp only
  grind

theorem neg_mul_eqv (a b : Q) : eqv (mul (neg a) b) (neg (mul a b)) := by
  unfold eqv mul neg
  dsimp only
  grind

theorem mul_eqv_mul {a b c d : Q} (h1 : eqv a b) (h2 : eqv c d) : eqv (mul a c) (mul b d) := by
  unfold eqv mul at *
  dsimp only
  have e : (a.num * b.den) * (c.num * d.den) = (b.num * a.den) * (d.num * c.den) := by
    rw [h1, h2]
  have l : a.num * c.num * (b.den * d.den) = (a.num * b.den) * (c.num * d.den) := by ac_rfl
  have r : b.num * d.num * (a.den * c.den) = (b.num * a.den) * (d.num * c.den) := by ac_rfl
  rw [l, r]; exact e

theorem mul_add_eqv (a b c : Q) : eqv (mul a (add b c)) (add (mul a b) (mul a c)) := by
  unfold eqv mul add
  dsimp only
  grind

theorem add_mul_eqv (a b c : Q) : eqv (mul (add a b) c) (add (mul a c) (mul b c)) :=
  eqv_trans (mul_comm_eqv (add a b) c)
    (eqv_trans (mul_add_eqv c a b) (add_eqv_add (mul_comm_eqv c a) (mul_comm_eqv c b)))

theorem mul_sub_eqv (a b c : Q) : eqv (mul a (sub b c)) (sub (mul a b) (mul a c)) := by
  unfold eqv mul sub
  dsimp only
  grind

theorem sub_mul_eqv (a b c : Q) : eqv (mul (sub a b) c) (sub (mul a c) (mul b c)) :=
  eqv_trans (mul_comm_eqv (sub a b) c)
    (eqv_trans (mul_sub_eqv c a b) (sub_eqv_sub (mul_comm_eqv c a) (mul_comm_eqv c b)))

theorem le_iff_sub_nonneg {a b : Q} : le a b ↔ le zero (sub b a) := by
  unfold le sub zero
  dsimp only
  constructor <;> intro h <;> omega

theorem le_iff_sub_nonpos {a b : Q} : le a b ↔ le (sub a b) zero := by
  unfold le sub zero
  dsimp only
  constructor <;> intro h <;> omega

theorem lt_iff_sub_neg {a b : Q} : lt a b ↔ lt (sub a b) zero := by
  unfold lt sub zero
  dsimp only
  constructor <;> intro h <;> omega

theorem mul_le_mul_of_nonneg_left {c a b : Q} (hc : le zero c) (hab : le a b) :
    le (mul c a) (mul c b) := by
  have hcn : 0 ≤ c.num := num_nonneg_of_le_zero hc
  unfold le mul at *
  dsimp only
  have e : (a.num * b.den) * (c.num * c.den) ≤ (b.num * a.den) * (c.num * c.den) :=
    int_mul_le_mul_of_nonneg_right hab (Int.mul_nonneg hcn (Int.le_of_lt c.den_pos))
  have l : c.num * a.num * (c.den * b.den) = (a.num * b.den) * (c.num * c.den) := by ac_rfl
  have r : c.num * b.num * (c.den * a.den) = (b.num * a.den) * (c.num * c.den) := by ac_rfl
  rw [l, r]; exact e

theorem mul_le_mul_of_nonneg_right {c a b : Q} (hc : le zero c) (hab : le a b) :
    le (mul a c) (mul b c) :=
  le_of_eqv_left (mul_comm_eqv a c)
    (le_of_eqv_right (mul_comm_eqv c b) (mul_le_mul_of_nonneg_left hc hab))

theorem add_nonneg {a b : Q} (ha : le zero a) (hb : le zero b) : le zero (add a b) :=
  le_of_eqv_left (eqv_symm (add_zero_eqv zero)) (add_le_add ha hb)

theorem add_pos_left {a b : Q} (ha : lt zero a) (hb : le zero b) : lt zero (add a b) := by
  have han : 0 < a.num := num_pos_of_lt_zero ha
  have hbn : 0 ≤ b.num := num_nonneg_of_le_zero hb
  apply zero_lt_of_num_pos
  unfold add; dsimp only
  have h1 : 0 < a.num * b.den := Int.mul_pos han b.den_pos
  have h2 : 0 ≤ b.num * a.den := Int.mul_nonneg hbn (Int.le_of_lt a.den_pos)
  omega

theorem add_pos_right {a b : Q} (ha : le zero a) (hb : lt zero b) : lt zero (add a b) :=
  lt_of_eqv_right (add_comm_eqv b a) (add_pos_left hb ha)

theorem le_max_left (a b : Q) : le a (max a b) := by
  unfold max
  cases h : leDec a b
  · exact le_refl a
  · exact leDec_eq_true.mp h

theorem le_max_right (a b : Q) : le b (max a b) := by
  unfold max
  cases h : leDec a b
  · simp only [Bool.false_eq_true, ↓reduceIte]
    have hnl : ¬ le a b := by
      intro hl
      have ht := leDec_eq_true.mpr hl
      rw [h] at ht; cases ht
    unfold le at hnl ⊢
    omega
  · simp only [↓reduceIte]
    exact le_refl b

theorem max_le {a b c : Q} (ha : le a c) (hb : le b c) : le (max a b) c := by
  unfold max
  cases leDec a b
  · exact ha
  · exact hb

theorem max_eqv_left {a b : Q} (h : le b a) : eqv (max a b) a :=
  le_antisymm_eqv (max_le (le_refl a) h) (le_max_left a b)

theorem max_eqv_right {a b : Q} (h : le a b) : eqv (max a b) b :=
  le_antisymm_eqv (max_le h (le_refl b)) (le_max_right a b)

theorem abs_le_of_bounds {x b : Q} (hlo : le (neg b) x) (hhi : le x b) : le (abs x) b := by
  unfold abs le neg at *
  dsimp only at *
  split
  · exact hhi
  · rw [Int.neg_mul] at hlo ⊢
    omega

theorem divPos_mul_eqv (a b : Q) (hb : lt zero b) : eqv (mul (divPos a b hb) b) a := by
  unfold eqv mul divPos
  dsimp only
  ac_rfl

theorem divPos_le_iff {a b x : Q} (hb : lt zero b) :
    le (divPos a b hb) x ↔ le a (mul x b) := by
  unfold le divPos mul
  dsimp only
  have l : a.num * b.den * x.den = a.num * (x.den * b.den) := by ac_rfl
  have r : x.num * (a.den * b.num) = (x.num * b.num) * a.den := by ac_rfl
  rw [l, r]

theorem le_divPos_iff {a b x : Q} (hb : lt zero b) :
    le x (divPos a b hb) ↔ le (mul x b) a := by
  unfold le divPos mul
  dsimp only
  have l : x.num * (a.den * b.num) = (x.num * b.num) * a.den := by ac_rfl
  have r : a.num * b.den * x.den = a.num * (x.den * b.den) := by ac_rfl
  rw [l, r]

theorem eqv_of_mul_pos_right {a b c : Q} (hc : lt zero c) (h : eqv (mul a c) (mul b c)) :
    eqv a b := by
  have hcn : 0 < c.num := num_pos_of_lt_zero hc
  unfold eqv at h ⊢
  unfold mul at h
  dsimp only at h
  have hl : a.num * b.den * (c.num * c.den) = a.num * c.num * (b.den * c.den) := by ac_rfl
  have hr : b.num * a.den * (c.num * c.den) = b.num * c.num * (a.den * c.den) := by ac_rfl
  exact int_eq_of_mul_eq_mul_pos_right (Int.mul_pos hcn c.den_pos) (by rw [hl, hr]; exact h)

theorem le_of_mul_pos_left {c a b : Q} (hc : lt zero c) (h : le (mul c a) (mul c b)) :
    le a b := by
  have hcn : 0 < c.num := num_pos_of_lt_zero hc
  unfold le at h ⊢
  unfold mul at h
  dsimp only at h
  have hl : a.num * b.den * (c.num * c.den) = c.num * a.num * (c.den * b.den) := by ac_rfl
  have hr : b.num * a.den * (c.num * c.den) = c.num * b.num * (c.den * a.den) := by ac_rfl
  exact int_le_of_mul_le_mul_pos_right (Int.mul_pos hcn c.den_pos) (by rw [hl, hr]; exact h)

-- List sum helpers over `Q`

theorem sumList_append (xs ys : List Q) :
    eqv (sumList (xs ++ ys)) (add (sumList xs) (sumList ys)) := by
  induction xs with
  | nil =>
    simp only [List.nil_append, sumList]
    exact eqv_symm (zero_add_eqv (sumList ys))
  | cons x xs ih =>
    simp only [List.cons_append, sumList]
    exact eqv_trans (add_eqv_add (eqv_refl x) ih) (eqv_symm (add_assoc_eqv x (sumList xs) (sumList ys)))

theorem sumList_map_add {α : Type} (f g : α → Q) (xs : List α) :
    eqv (sumList (xs.map (fun x => add (f x) (g x))))
        (add (sumList (xs.map f)) (sumList (xs.map g))) := by
  induction xs with
  | nil =>
    simp only [List.map, sumList]
    exact eqv_symm (add_zero_eqv zero)
  | cons x xs ih =>
    simp only [List.map, sumList]
    have h1 := add_eqv_add (eqv_refl (add (f x) (g x))) ih
    have h2 : eqv (add (add (f x) (g x)) (add (sumList (xs.map f)) (sumList (xs.map g))))
                  (add (add (f x) (sumList (xs.map f))) (add (g x) (sumList (xs.map g)))) := by
      have s1 := add_assoc_eqv (f x) (g x) (add (sumList (xs.map f)) (sumList (xs.map g)))
      have s2 := add_eqv_add (eqv_refl (f x))
        (eqv_trans (eqv_symm (add_assoc_eqv (g x) (sumList (xs.map f)) (sumList (xs.map g))))
          (eqv_trans (add_eqv_add (add_comm_eqv (g x) (sumList (xs.map f))) (eqv_refl (sumList (xs.map g))))
            (add_assoc_eqv (sumList (xs.map f)) (g x) (sumList (xs.map g)))))
      have s3 := eqv_symm (add_assoc_eqv (f x) (sumList (xs.map f)) (add (g x) (sumList (xs.map g))))
      exact eqv_trans s1 (eqv_trans s2 s3)
    exact eqv_trans h1 h2

theorem sumList_map_sub {α : Type} (f g : α → Q) (xs : List α) :
    eqv (sumList (xs.map (fun x => sub (f x) (g x))))
        (sub (sumList (xs.map f)) (sumList (xs.map g))) := by
  induction xs with
  | nil =>
    simp only [List.map, sumList]
    exact eqv_symm (sub_self_eqv zero)
  | cons x xs ih =>
    simp only [List.map, sumList]
    exact eqv_trans (add_eqv_add (eqv_refl _) ih)
      (eqv_symm (sub_add_sub_eqv (f x) (sumList (xs.map f)) (g x) (sumList (xs.map g))))

theorem sumList_map_mul_left {α : Type} (c : Q) (f : α → Q) (xs : List α) :
    eqv (sumList (xs.map (fun x => mul c (f x)))) (mul c (sumList (xs.map f))) := by
  induction xs with
  | nil =>
    simp only [List.map, sumList]
    exact eqv_symm (mul_zero_eqv c)
  | cons x xs ih =>
    simp only [List.map, sumList]
    exact eqv_trans (add_eqv_add (eqv_refl _) ih) (eqv_symm (mul_add_eqv c (f x) (sumList (xs.map f))))

theorem sumList_map_mul_right {α : Type} (c : Q) (f : α → Q) (xs : List α) :
    eqv (sumList (xs.map (fun x => mul (f x) c))) (mul (sumList (xs.map f)) c) := by
  induction xs with
  | nil =>
    simp only [List.map, sumList]
    exact eqv_symm (zero_mul_eqv c)
  | cons x xs ih =>
    simp only [List.map, sumList]
    exact eqv_trans (add_eqv_add (eqv_refl _) ih) (eqv_symm (add_mul_eqv (f x) (sumList (xs.map f)) c))

theorem sumList_map_le {α : Type} (f g : α → Q) (xs : List α)
    (h : ∀ x, x ∈ xs → le (f x) (g x)) :
    le (sumList (xs.map f)) (sumList (xs.map g)) := by
  induction xs with
  | nil => exact le_refl zero
  | cons x xs ih =>
    simp only [List.map, sumList]
    have hx : le (f x) (g x) := h x (by simp)
    have hxs : le (sumList (xs.map f)) (sumList (xs.map g)) :=
      ih (fun y hy => h y (by simp [hy]))
    exact add_le_add hx hxs

theorem sumList_map_eqv {α : Type} (f g : α → Q) (xs : List α)
    (h : ∀ x, x ∈ xs → eqv (f x) (g x)) :
    eqv (sumList (xs.map f)) (sumList (xs.map g)) :=
  le_antisymm_eqv
    (sumList_map_le f g xs (fun x hx => le_of_eqv (h x hx)))
    (sumList_map_le g f xs (fun x hx => le_of_eqv (eqv_symm (h x hx))))

theorem sumList_map_nonneg {α : Type} (f : α → Q) (xs : List α)
    (h : ∀ x, x ∈ xs → le zero (f x)) :
    le zero (sumList (xs.map f)) := by
  induction xs with
  | nil => exact le_refl zero
  | cons x xs ih =>
    simp only [List.map, sumList]
    exact add_nonneg (h x (by simp)) (ih (fun y hy => h y (by simp [hy])))

theorem sumList_filter_partition {α : Type} (p : α → Bool) (f : α → Q) (xs : List α) :
    eqv (sumList (xs.map f))
        (add (sumList ((xs.filter p).map f)) (sumList ((xs.filter (fun x => !p x)).map f))) := by
  induction xs with
  | nil =>
    simp only [List.filter, List.map, sumList]
    exact eqv_symm (add_zero_eqv zero)
  | cons x xs ih =>
    cases hp : p x
    · simp only [List.filter, hp, Bool.not_false, List.map, sumList]
      have h1 := add_eqv_add (eqv_refl (f x)) ih
      have h2 := eqv_symm (add_assoc_eqv (f x) (sumList ((xs.filter p).map f))
                    (sumList ((xs.filter (fun y => !p y)).map f)))
      have h3 := add_eqv_add (add_comm_eqv (f x) (sumList ((xs.filter p).map f)))
                    (eqv_refl (sumList ((xs.filter (fun y => !p y)).map f)))
      have h4 := add_assoc_eqv (sumList ((xs.filter p).map f)) (f x)
                    (sumList ((xs.filter (fun y => !p y)).map f))
      exact eqv_trans h1 (eqv_trans h2 (eqv_trans h3 h4))
    · simp only [List.filter, hp, Bool.not_true, List.map, sumList]
      have h1 := add_eqv_add (eqv_refl (f x)) ih
      have h2 := eqv_symm (add_assoc_eqv (f x) (sumList ((xs.filter p).map f))
                    (sumList ((xs.filter (fun y => !p y)).map f)))
      exact eqv_trans h1 h2

theorem zero_lt_one : lt zero one := by
  unfold lt zero one; decide

theorem zero_le_one : le zero one :=
  le_of_lt zero_lt_one

theorem le_of_not_le {a b : Q} (h : ¬ le a b) : le b a := by
  unfold le at h ⊢; omega

theorem neg_neg_eqv (z : Q) : eqv (neg (neg z)) z := by
  unfold eqv neg; dsimp only; rw [Int.neg_neg]

theorem mul_nonpos_rev {c a b : Q} (hc : le c zero) (hab : le a b) :
    le (mul c b) (mul c a) := by
  have hnc : le zero (neg c) := by
    unfold le zero at hc ⊢
    unfold neg
    dsimp only at hc ⊢
    omega
  have hm : le (mul (neg c) a) (mul (neg c) b) := mul_le_mul_of_nonneg_left hnc hab
  have hneg_le : le (neg (mul c a)) (neg (mul c b)) :=
    le_of_eqv_left (eqv_symm (neg_mul_eqv c a)) (le_of_eqv_right (neg_mul_eqv c b) hm)
  have hnn : le (neg (neg (mul c b))) (neg (neg (mul c a))) := neg_le_neg hneg_le
  exact le_of_eqv_left (eqv_symm (neg_neg_eqv (mul c b))) (le_of_eqv_right (neg_neg_eqv (mul c a)) hnn)

theorem sub_balance_neg_eqv {a1 b1 a2 b2 : Q} (h : eqv (add a1 b1) (add a2 b2)) :
    eqv (sub b1 b2) (neg (sub a1 a2)) := by
  have hdiff0 : eqv (add (sub a1 a2) (sub b1 b2)) zero :=
    eqv_trans (eqv_symm (sub_add_sub_eqv a1 b1 a2 b2))
      (eqv_trans (sub_eqv_sub h (eqv_refl (add a2 b2))) (sub_self_eqv (add a2 b2)))
  have hadd_neg := add_eqv_add (eqv_refl (neg (sub a1 a2))) hdiff0
  have hl : eqv (add (neg (sub a1 a2)) (add (sub a1 a2) (sub b1 b2))) (sub b1 b2) := by
    have s1 := eqv_symm (add_assoc_eqv (neg (sub a1 a2)) (sub a1 a2) (sub b1 b2))
    have s2 : eqv (add (neg (sub a1 a2)) (sub a1 a2)) zero :=
      eqv_trans (add_comm_eqv (neg (sub a1 a2)) (sub a1 a2))
        (eqv_trans (eqv_symm (sub_eqv_add_neg (sub a1 a2) (sub a1 a2))) (sub_self_eqv (sub a1 a2)))
    exact eqv_trans s1 (eqv_trans (add_eqv_add s2 (eqv_refl (sub b1 b2))) (zero_add_eqv (sub b1 b2)))
  exact eqv_trans (eqv_symm hl) (eqv_trans hadd_neg (add_zero_eqv (neg (sub a1 a2))))

theorem add_neg_mul_eqv (t vMax vMin : Q) :
    eqv (add (mul t vMax) (mul (neg t) vMin)) (mul (sub vMax vMin) t) :=
  eqv_trans (add_eqv_add (eqv_refl (mul t vMax)) (neg_mul_eqv t vMin))
    (eqv_trans (eqv_symm (sub_eqv_add_neg (mul t vMax) (mul t vMin)))
      (eqv_trans (eqv_symm (mul_sub_eqv t vMax vMin)) (mul_comm_eqv t (sub vMax vMin))))

theorem neg_sub_mul_eqv (t vMax vMin : Q) :
    eqv (neg (mul (sub vMax vMin) t)) (add (mul t vMin) (mul (neg t) vMax)) := by
  have e1 := neg_eqv_neg (eqv_trans (mul_comm_eqv (sub vMax vMin) t) (mul_sub_eqv t vMax vMin))
  have e2 : eqv (neg (sub (mul t vMax) (mul t vMin))) (add (mul t vMin) (neg (mul t vMax))) := by
    unfold eqv neg sub add; dsimp only; grind
  exact eqv_trans e1 (eqv_trans e2 (add_eqv_add (eqv_refl (mul t vMin)) (eqv_symm (neg_mul_eqv t vMax))))

theorem neg_sub_eqv (a b : Q) : eqv (sub a b) (neg (sub b a)) := by
  unfold eqv sub neg; dsimp only; grind

theorem mul_left_swap_eqv (c x y : Q) : eqv (mul c (mul x y)) (mul x (mul c y)) := by
  unfold eqv mul; dsimp only; ac_rfl

theorem mul_four_reassoc_eqv (c R x y : Q) :
    eqv (mul (mul (mul c R) x) (mul R y)) (mul c (mul (mul R R) (mul x y))) := by
  unfold eqv mul; dsimp only; ac_rfl

theorem mul_pair_sq_eqv (R p : Q) :
    eqv (mul (mul R p) (mul R p)) (mul (mul R R) (mul p p)) := by
  unfold eqv mul; dsimp only; ac_rfl

theorem abs_le_to_bounds {x b : Q} (h : le (abs x) b) :
    le (neg b) x ∧ le x b := by
  unfold abs le neg at *
  dsimp only at *
  split at h
  · constructor
    · rw [Int.neg_mul]
      have hxnn : 0 ≤ x.num * b.den := Int.mul_nonneg (by assumption) (Int.le_of_lt b.den_pos)
      have hbnn : 0 ≤ b.num * x.den := Int.le_trans hxnn h
      omega
    · exact h
  · rw [Int.neg_mul] at h ⊢
    constructor
    · omega
    · have hxn : x.num * b.den < 0 := by
        have hpos : 0 < (-x.num) * b.den := Int.mul_pos (by omega) b.den_pos
        rw [Int.neg_mul] at hpos; omega
      omega

end Q

-- Vector & Matrix Algebra over `List Q`

def vecZero (n : Nat) : List Q := List.replicate n Q.zero

def vecScale (c : Q) (v : List Q) : List Q := v.map (Q.mul c)

def vecAdd : List Q → List Q → List Q
  | x :: xs, y :: ys => Q.add x y :: vecAdd xs ys
  | [], ys           => ys
  | xs, []           => xs

def vecSub : List Q → List Q → List Q
  | x :: xs, y :: ys => Q.sub x y :: vecSub xs ys
  | _, _             => []

def dotQ : List Q → List Q → Q
  | x :: xs, y :: ys => Q.add (Q.mul x y) (dotQ xs ys)
  | _, _             => Q.zero

def matVec (W : List (List Q)) (y : List Q) : List Q :=
  W.map (fun row => dotQ row y)

def matTransposeVec (d : Nat) : List (List Q) → List Q → List Q
  | row :: rows, p :: ps => vecAdd (vecScale p row) (matTransposeVec d rows ps)
  | _, _                 => vecZero d

theorem vecZero_length (n : Nat) : (vecZero n).length = n := by
  unfold vecZero
  simp

theorem vecScale_length (c : Q) (v : List Q) : (vecScale c v).length = v.length := by
  unfold vecScale
  simp

theorem vecAdd_length (u v : List Q) (h : u.length = v.length) :
    (vecAdd u v).length = u.length := by
  induction u generalizing v with
  | nil =>
    cases v with
    | nil => rfl
    | cons _ _ => simp at h
  | cons x xs ih =>
    cases v with
    | nil => simp at h
    | cons y ys =>
      simp only [vecAdd, List.length]
      have h' : xs.length = ys.length := by simp at h; omega
      rw [ih ys h']

theorem matVec_length (W : List (List Q)) (y : List Q) : (matVec W y).length = W.length := by
  unfold matVec
  simp

theorem matTransposeVec_length (d : Nat) (W : List (List Q)) (p : List Q)
    (hrows : ∀ r, r ∈ W → r.length = d) :
    (matTransposeVec d W p).length = d := by
  induction W generalizing p with
  | nil =>
    simp [matTransposeVec, vecZero_length]
  | cons row rows ih =>
    cases p with
    | nil =>
      simp [matTransposeVec, vecZero_length]
    | cons pv ps =>
      simp only [matTransposeVec]
      have hrow : row.length = d := hrows row (by simp)
      have hrest : (matTransposeVec d rows ps).length = d :=
        ih ps (fun r hr => hrows r (by simp [hr]))
      have hsc : (vecScale pv row).length = d := by rw [vecScale_length, hrow]
      rw [vecAdd_length (vecScale pv row) (matTransposeVec d rows ps) (by omega), hsc]

theorem dotQ_comm (u v : List Q) : Q.eqv (dotQ u v) (dotQ v u) := by
  induction u generalizing v with
  | nil =>
    cases v <;> exact Q.eqv_refl Q.zero
  | cons x xs ih =>
    cases v with
    | nil => exact Q.eqv_refl Q.zero
    | cons y ys =>
      simp only [dotQ]
      exact Q.add_eqv_add (Q.mul_comm_eqv x y) (ih ys)

theorem dotQ_vecZero_left (n : Nat) (v : List Q) : Q.eqv (dotQ (vecZero n) v) Q.zero := by
  induction n generalizing v with
  | zero => exact Q.eqv_refl Q.zero
  | succ n ih =>
    cases v with
    | nil => exact Q.eqv_refl Q.zero
    | cons y ys =>
      simp only [vecZero, List.replicate, dotQ]
      exact Q.eqv_trans (Q.add_eqv_add (Q.zero_mul_eqv y) (ih ys)) (Q.add_zero_eqv Q.zero)

theorem dotQ_vecZero_right (u : List Q) (n : Nat) : Q.eqv (dotQ u (vecZero n)) Q.zero :=
  Q.eqv_trans (dotQ_comm u (vecZero n)) (dotQ_vecZero_left n u)

theorem dotQ_vecScale_left (c : Q) (u v : List Q) :
    Q.eqv (dotQ (vecScale c u) v) (Q.mul c (dotQ u v)) := by
  induction u generalizing v with
  | nil =>
    simp only [vecScale, List.map, dotQ]
    exact Q.eqv_symm (Q.mul_zero_eqv c)
  | cons x xs ih =>
    cases v with
    | nil =>
      simp only [vecScale, List.map, dotQ]
      exact Q.eqv_symm (Q.mul_zero_eqv c)
    | cons y ys =>
      simp only [vecScale, List.map, dotQ]
      exact Q.eqv_trans (Q.add_eqv_add (Q.mul_assoc_eqv c x y) (ih ys))
        (Q.eqv_symm (Q.mul_add_eqv c (Q.mul x y) (dotQ xs ys)))

theorem dotQ_vecAdd_left (u1 u2 v : List Q) (h12 : u1.length = u2.length) :
    Q.eqv (dotQ (vecAdd u1 u2) v) (Q.add (dotQ u1 v) (dotQ u2 v)) := by
  induction u1 generalizing u2 v with
  | nil =>
    cases u2 with
    | nil =>
      simp only [vecAdd, dotQ]
      exact Q.eqv_symm (Q.add_zero_eqv Q.zero)
    | cons _ _ => simp at h12
  | cons x1 xs1 ih =>
    cases u2 with
    | nil => simp at h12
    | cons x2 xs2 =>
      cases v with
      | nil =>
        simp only [vecAdd, dotQ]
        exact Q.eqv_symm (Q.add_zero_eqv Q.zero)
      | cons y ys =>
        simp only [vecAdd, dotQ]
        have h' : xs1.length = xs2.length := by simp at h12; omega
        have hstep := Q.add_eqv_add (Q.add_mul_eqv x1 x2 y) (ih xs2 ys h')
        have hreassoc : Q.eqv
            (Q.add (Q.add (Q.mul x1 y) (Q.mul x2 y)) (Q.add (dotQ xs1 ys) (dotQ xs2 ys)))
            (Q.add (Q.add (Q.mul x1 y) (dotQ xs1 ys)) (Q.add (Q.mul x2 y) (dotQ xs2 ys))) := by
          have s1 := Q.add_assoc_eqv (Q.mul x1 y) (Q.mul x2 y) (Q.add (dotQ xs1 ys) (dotQ xs2 ys))
          have s2 := Q.add_eqv_add (Q.eqv_refl (Q.mul x1 y))
            (Q.eqv_trans (Q.eqv_symm (Q.add_assoc_eqv (Q.mul x2 y) (dotQ xs1 ys) (dotQ xs2 ys)))
              (Q.eqv_trans (Q.add_eqv_add (Q.add_comm_eqv (Q.mul x2 y) (dotQ xs1 ys)) (Q.eqv_refl (dotQ xs2 ys)))
                (Q.add_assoc_eqv (dotQ xs1 ys) (Q.mul x2 y) (dotQ xs2 ys))))
          have s3 := Q.eqv_symm (Q.add_assoc_eqv (Q.mul x1 y) (dotQ xs1 ys) (Q.add (Q.mul x2 y) (dotQ xs2 ys)))
          exact Q.eqv_trans s1 (Q.eqv_trans s2 s3)
        exact Q.eqv_trans hstep hreassoc

theorem dotQ_vecAdd_right (u v1 v2 : List Q) (h12 : v1.length = v2.length) :
    Q.eqv (dotQ u (vecAdd v1 v2)) (Q.add (dotQ u v1) (dotQ u v2)) :=
  Q.eqv_trans (dotQ_comm u (vecAdd v1 v2))
    (Q.eqv_trans (dotQ_vecAdd_left v1 v2 u h12)
      (Q.add_eqv_add (dotQ_comm v1 u) (dotQ_comm v2 u)))

theorem dotQ_vecSub_left (u1 u2 v : List Q) (h12 : u1.length = u2.length) :
    Q.eqv (dotQ (vecSub u1 u2) v) (Q.sub (dotQ u1 v) (dotQ u2 v)) := by
  induction u1 generalizing u2 v with
  | nil =>
    cases u2 with
    | nil =>
      simp only [vecSub, dotQ]
      exact Q.eqv_symm (Q.sub_self_eqv Q.zero)
    | cons _ _ => simp at h12
  | cons x1 xs1 ih =>
    cases u2 with
    | nil => simp at h12
    | cons x2 xs2 =>
      cases v with
      | nil =>
        simp only [vecSub, dotQ]
        exact Q.eqv_symm (Q.sub_self_eqv Q.zero)
      | cons y ys =>
        simp only [vecSub, dotQ]
        have h' : xs1.length = xs2.length := by simp at h12; omega
        exact Q.eqv_trans
          (Q.add_eqv_add (Q.sub_mul_eqv x1 x2 y) (ih xs2 ys h'))
          (Q.eqv_symm (Q.sub_add_sub_eqv (Q.mul x1 y) (dotQ xs1 ys) (Q.mul x2 y) (dotQ xs2 ys)))

theorem dotQ_append (u1 u2 v1 v2 : List Q) (hlen : u1.length = v1.length) :
    Q.eqv (dotQ (u1 ++ u2) (v1 ++ v2)) (Q.add (dotQ u1 v1) (dotQ u2 v2)) := by
  induction u1 generalizing v1 with
  | nil =>
    cases v1 with
    | nil =>
      simp only [List.nil_append, dotQ]
      exact Q.eqv_symm (Q.zero_add_eqv (dotQ u2 v2))
    | cons _ _ => simp at hlen
  | cons x xs ih =>
    cases v1 with
    | nil => simp at hlen
    | cons y ys =>
      simp only [List.cons_append, dotQ]
      have h' : xs.length = ys.length := by simp at hlen; omega
      exact Q.eqv_trans (Q.add_eqv_add (Q.eqv_refl _) (ih ys h'))
        (Q.eqv_symm (Q.add_assoc_eqv (Q.mul x y) (dotQ xs ys) (dotQ u2 v2)))

/-- Exact adjoint identity: `<p, W y> = <W^T p, y>`. -/
theorem dotQ_matVec_eqv_transpose (d : Nat) (W : List (List Q)) (p y : List Q)
    (hrows : ∀ r, r ∈ W → r.length = d) :
    Q.eqv (dotQ p (matVec W y)) (dotQ (matTransposeVec d W p) y) := by
  induction W generalizing p with
  | nil =>
    cases p <;> exact Q.eqv_symm (dotQ_vecZero_left d y)
  | cons row rows ih =>
    cases p with
    | nil =>
      exact Q.eqv_symm (dotQ_vecZero_left d y)
    | cons pv ps =>
      simp only [matVec, List.map, dotQ, matTransposeVec]
      have hrow : row.length = d := hrows row (by simp)
      have hrestRows : ∀ r, r ∈ rows → r.length = d := fun r hr => hrows r (by simp [hr])
      have hlenEq : (vecScale pv row).length = (matTransposeVec d rows ps).length := by
        rw [vecScale_length, hrow, matTransposeVec_length d rows ps hrestRows]
      have hadd := dotQ_vecAdd_left (vecScale pv row) (matTransposeVec d rows ps) y hlenEq
      have hsc := dotQ_vecScale_left pv row y
      have hih := ih ps hrestRows
      exact Q.eqv_trans (Q.add_eqv_add (Q.eqv_symm hsc) hih) (Q.eqv_symm hadd)

-- ============================================================================
-- Section 1: Hard `:8085` Dual-Port Firewall (`FLAG_SUPER_OUTPUT_CERT`)
-- ============================================================================

def PORT_LOSSLESS_8085      : Nat    := 8085
def PORT_SUPERLUMINAL_8086  : Nat    := 8086
def LOSSLESS_MASK           : UInt64 := 0x000000000000FFFF
def FLAG_SUPER_OUTPUT_CERT  : UInt64 := (1 : UInt64) <<< 25
def TIER_MAGIC_ORBS         : UInt32 := 0x4F524253
def RC_OK                   : Int    := 0
def RC_ERR_INVALID          : Int    := -1
def RC_ERR_SUPER_DENIED     : Int    := -2

inductive HyperdriveMode where
  | lossless_off
  | lossless_safe
  | superluminal_turbo
  | superluminal_extreme
  deriving DecidableEq, Repr

def HyperdriveMode.isLossless : HyperdriveMode → Bool
  | .lossless_off         => true
  | .lossless_safe        => true
  | .superluminal_turbo   => false
  | .superluminal_extreme => false

structure OutputCertConfig where
  tier_magic           : UInt32
  flags                : UInt32
  tier_commit_hash     : UInt64
  max_pull_rounds      : Nat
  max_blocks_per_round : Nat
  ir_subspace_dim      : Nat
  anytime_pull_enabled : Bool
  deriving DecidableEq, Repr

def authorizeOutputCert (mode : HyperdriveMode) (port : Nat) (cfg : OutputCertConfig) : Int :=
  if mode.isLossless || port == PORT_LOSSLESS_8085 then
    RC_ERR_SUPER_DENIED
  else if cfg.tier_magic != TIER_MAGIC_ORBS || cfg.flags != 0 || cfg.tier_commit_hash == 0 then
    RC_ERR_SUPER_DENIED
  else if cfg.max_pull_rounds == 0 || cfg.max_blocks_per_round == 0 || cfg.ir_subspace_dim == 0 then
    RC_ERR_INVALID
  else
    RC_OK

structure OutputCertRuntime where
  mode                : HyperdriveMode
  port                : Nat
  output_cert_active  : Bool
  anytime_pull_active : Bool
  unsafe_excess       : Nat
  vram_extra_bytes    : Nat
  deriving DecidableEq, Repr

inductive OutputCertCmd where
  | configure (cfg : OutputCertConfig)
  | triggerAnytimePull (blocks : Nat)
  | reset
  deriving DecidableEq, Repr

def execCmd (st : OutputCertRuntime) (cmd : OutputCertCmd) : Int × OutputCertRuntime :=
  match cmd with
  | .reset =>
    (RC_OK, { st with output_cert_active := false, anytime_pull_active := false, vram_extra_bytes := 0 })
  | .configure cfg =>
    let rc := authorizeOutputCert st.mode st.port cfg
    if rc == RC_OK then
      (RC_OK, { st with
        output_cert_active  := true,
        anytime_pull_active := cfg.anytime_pull_enabled,
        vram_extra_bytes    := cfg.max_blocks_per_round * 4096 })
    else
      (rc, st)
  | .triggerAnytimePull blocks =>
    if st.mode.isLossless || st.port == PORT_LOSSLESS_8085 || !st.output_cert_active then
      (RC_ERR_SUPER_DENIED, st)
    else if blocks == 0 then
      (RC_ERR_INVALID, st)
    else
      (RC_OK, { st with anytime_pull_active := true, vram_extra_bytes := st.vram_extra_bytes + blocks * 4096 })

def execSeq (st : OutputCertRuntime) : List OutputCertCmd → OutputCertRuntime
  | []      => st
  | c :: cs => execSeq (execCmd st c).2 cs

theorem output_cert_flag_disjoint_from_lossless :
    (FLAG_SUPER_OUTPUT_CERT &&& LOSSLESS_MASK) = 0 := by
  decide

theorem lossless_firewall_rejects_output_cert
    (mode : HyperdriveMode) (port : Nat) (cfg : OutputCertConfig)
    (h : mode.isLossless = true ∨ port = PORT_LOSSLESS_8085) :
    authorizeOutputCert mode port cfg = RC_ERR_SUPER_DENIED := by
  unfold authorizeOutputCert
  cases h with
  | inl hm => simp [hm]
  | inr hp => simp [hp]

theorem lossless_firewall_invariant_seq
    (st : OutputCertRuntime) (cmds : List OutputCertCmd)
    (hguard : st.mode.isLossless = true ∨ st.port = PORT_LOSSLESS_8085)
    (hinit : st.output_cert_active = false ∧ st.unsafe_excess = 0 ∧ st.vram_extra_bytes = 0) :
    let st' := execSeq st cmds
    st'.output_cert_active = false ∧ st'.unsafe_excess = 0 ∧ st'.vram_extra_bytes = 0 := by
  induction cmds generalizing st with
  | nil =>
    simpa [execSeq] using hinit
  | cons c cs ih =>
    cases c with
    | reset =>
      have hguard' : (execCmd st .reset).2.mode.isLossless = true ∨
          (execCmd st .reset).2.port = PORT_LOSSLESS_8085 := by
        simpa [execCmd] using hguard
      have hinit' : (execCmd st .reset).2.output_cert_active = false ∧
          (execCmd st .reset).2.unsafe_excess = 0 ∧ (execCmd st .reset).2.vram_extra_bytes = 0 := by
        simp [execCmd, hinit.2.1]
      exact ih (execCmd st .reset).2 hguard' hinit'
    | configure cfg =>
      have hrej : authorizeOutputCert st.mode st.port cfg = RC_ERR_SUPER_DENIED :=
        lossless_firewall_rejects_output_cert st.mode st.port cfg hguard
      have hsame : (execCmd st (.configure cfg)).2 = st := by
        simp [execCmd, hrej, RC_ERR_SUPER_DENIED, RC_OK]
      rw [execSeq, hsame]
      exact ih st hguard hinit
    | triggerAnytimePull blocks =>
      have hsame : (execCmd st (.triggerAnytimePull blocks)).2 = st := by
        cases hguard with
        | inl hm => simp [execCmd, hm]
        | inr hp => simp [execCmd, hp]
      rw [execSeq, hsame]
      exact ih st hguard hinit

-- ============================================================================
-- Section 2: Exact Fractional Support Function `sigma_Y(p)` & Dinkelbach
-- ============================================================================

structure GroupSpec where
  L : Q
  U : Q
  b : Q

structure GroupRealization where
  m : Q
  v : Q

def ValidGroup (g : GroupSpec) : Prop :=
  Q.lt Q.zero g.L ∧ Q.le g.L g.U

def ValidGroups (gs : List GroupSpec) : Prop :=
  gs ≠ [] ∧ ∀ g, g ∈ gs → ValidGroup g

def DescendingB : List GroupSpec → Prop
  | []              => True
  | [_]             => True
  | g1 :: g2 :: gs  => Q.le g2.b g1.b ∧ DescendingB (g2 :: gs)

def FeasibleGroupList : List GroupSpec → List GroupRealization → Prop
  | [], []         => True
  | g :: gs, r :: rs => (Q.le g.L r.m ∧ Q.le r.m g.U ∧ Q.le r.v g.b) ∧ FeasibleGroupList gs rs
  | _, _           => False

def weightedValueSum (rs : List GroupRealization) : Q :=
  Q.sumList (rs.map (fun r => Q.mul r.m r.v))

def totalMassSum (rs : List GroupRealization) : Q :=
  Q.sumList (rs.map (fun r => r.m))

def dinkelbachTerm (s : Q) (g : GroupSpec) : Q :=
  Q.add (Q.mul g.L (Q.sub g.b s))
        (Q.mul (Q.sub g.U g.L) (Q.max (Q.sub g.b s) Q.zero))

def dinkelbachObj (s : Q) (gs : List GroupSpec) : Q :=
  Q.sumList (gs.map (dinkelbachTerm s))

theorem dinkelbach_term_upper_bound
    (s : Q) (g : GroupSpec) (r : GroupRealization)
    (hvalid : ValidGroup g)
    (hfeas : Q.le g.L r.m ∧ Q.le r.m g.U ∧ Q.le r.v g.b) :
    Q.le (Q.sub (Q.mul r.m r.v) (Q.mul s r.m)) (dinkelbachTerm s g) := by
  have hm_nonneg : Q.le Q.zero r.m := Q.le_trans (Q.le_of_lt hvalid.1) hfeas.1
  have h1 : Q.le (Q.mul r.m (Q.sub r.v s)) (Q.mul r.m (Q.sub g.b s)) :=
    Q.mul_le_mul_of_nonneg_left hm_nonneg (Q.sub_le_sub hfeas.2.2 (Q.le_refl s))
  have hdecomp : Q.eqv (Q.mul r.m (Q.sub g.b s))
      (Q.add (Q.mul g.L (Q.sub g.b s)) (Q.mul (Q.sub r.m g.L) (Q.sub g.b s))) := by
    have hsplit : Q.eqv r.m (Q.add g.L (Q.sub r.m g.L)) :=
      Q.eqv_trans (Q.eqv_symm (Q.add_sub_cancel_eqv r.m g.L)) (Q.add_comm_eqv (Q.sub r.m g.L) g.L)
    exact Q.eqv_trans (Q.mul_eqv_mul hsplit (Q.eqv_refl _)) (Q.add_mul_eqv g.L (Q.sub r.m g.L) (Q.sub g.b s))
  have hmL_nonneg : Q.le Q.zero (Q.sub r.m g.L) := Q.le_iff_sub_nonneg.mp hfeas.1
  have hmL_le_UL : Q.le (Q.sub r.m g.L) (Q.sub g.U g.L) := Q.sub_le_sub hfeas.2.1 (Q.le_refl g.L)
  have hmax_ge_bs : Q.le (Q.sub g.b s) (Q.max (Q.sub g.b s) Q.zero) := Q.le_max_left _ _
  have hmax_nonneg : Q.le Q.zero (Q.max (Q.sub g.b s) Q.zero) := Q.le_max_right _ _
  have h2 : Q.le (Q.mul (Q.sub r.m g.L) (Q.sub g.b s))
                 (Q.mul (Q.sub g.U g.L) (Q.max (Q.sub g.b s) Q.zero)) :=
    Q.le_trans
      (Q.mul_le_mul_of_nonneg_left hmL_nonneg hmax_ge_bs)
      (Q.mul_le_mul_of_nonneg_right hmax_nonneg hmL_le_UL)
  have h3 : Q.le (Q.mul r.m (Q.sub r.v s)) (dinkelbachTerm s g) :=
    Q.le_trans h1 (Q.le_of_eqv_left hdecomp (Q.add_le_add (Q.le_refl _) h2))
  have hrewrite : Q.eqv (Q.sub (Q.mul r.m r.v) (Q.mul s r.m)) (Q.mul r.m (Q.sub r.v s)) :=
    Q.eqv_trans (Q.sub_eqv_sub (Q.eqv_refl _) (Q.mul_comm_eqv s r.m))
      (Q.eqv_symm (Q.mul_sub_eqv r.m r.v s))
  exact Q.le_of_eqv_left hrewrite h3

theorem dinkelbach_sum_upper_bound
    (s : Q) (gs : List GroupSpec) (rs : List GroupRealization)
    (hvalid : ∀ g, g ∈ gs → ValidGroup g)
    (hfeas : FeasibleGroupList gs rs) :
    Q.le (Q.sub (weightedValueSum rs) (Q.mul s (totalMassSum rs))) (dinkelbachObj s gs) := by
  induction gs generalizing rs with
  | nil =>
    cases rs with
    | nil =>
      unfold weightedValueSum totalMassSum dinkelbachObj
      simp only [List.map, Q.sumList]
      exact Q.le_of_eqv (Q.eqv_trans (Q.sub_eqv_sub (Q.eqv_refl _) (Q.mul_zero_eqv s)) (Q.sub_self_eqv Q.zero))
    | cons _ _ => cases hfeas
  | cons g gs ih =>
    cases rs with
    | nil => cases hfeas
    | cons r rs =>
      simp only [FeasibleGroupList] at hfeas
      have hhead := dinkelbach_term_upper_bound s g r (hvalid g (by simp)) hfeas.1
      have htail := ih rs (fun x hx => hvalid x (by simp [hx])) hfeas.2
      have hsum := Q.add_le_add hhead htail
      unfold weightedValueSum totalMassSum dinkelbachObj at *
      simp only [List.map, Q.sumList]
      have hL : Q.eqv
          (Q.sub (Q.add (Q.mul r.m r.v) (Q.sumList (rs.map fun r => Q.mul r.m r.v)))
                 (Q.mul s (Q.add r.m (Q.sumList (rs.map fun r => r.m)))))
          (Q.add (Q.sub (Q.mul r.m r.v) (Q.mul s r.m))
                 (Q.sub (Q.sumList (rs.map fun r => Q.mul r.m r.v))
                        (Q.mul s (Q.sumList (rs.map fun r => r.m))))) :=
        Q.eqv_trans
          (Q.sub_eqv_sub (Q.eqv_refl _) (Q.mul_add_eqv s r.m (Q.sumList (rs.map fun r => r.m))))
          (Q.sub_add_sub_eqv _ _ _ _)
      exact Q.le_of_eqv_left hL hsum

/-- Band 6 Dinkelbach Characterization Theorem (cleared-denominator form):
    If `dinkelbachObj s gs <= 0`, then for EVERY feasible mass/value realization
    `(m_J, v_J)`, `sum_J m_J v_J <= s * sum_J m_J`. -/
theorem dinkelbach_characterization_cleared
    (s : Q) (gs : List GroupSpec) (rs : List GroupRealization)
    (hvalid : ∀ g, g ∈ gs → ValidGroup g)
    (hfeas : FeasibleGroupList gs rs)
    (hdink : Q.le (dinkelbachObj s gs) Q.zero) :
    Q.le (weightedValueSum rs) (Q.mul s (totalMassSum rs)) :=
  Q.le_iff_sub_nonpos.mpr (Q.le_trans (dinkelbach_sum_upper_bound s gs rs hvalid hfeas) hdink)

theorem totalMassSum_pos
    (gs : List GroupSpec) (rs : List GroupRealization)
    (hvalid : ValidGroups gs)
    (hfeas : FeasibleGroupList gs rs) :
    Q.lt Q.zero (totalMassSum rs) := by
  have haux : ∀ (gs' : List GroupSpec) (rs' : List GroupRealization),
      gs' ≠ [] → (∀ g, g ∈ gs' → ValidGroup g) → FeasibleGroupList gs' rs' →
      Q.lt Q.zero (totalMassSum rs') := by
    intro gs'
    induction gs' with
    | nil => intro _ hne; exact absurd rfl hne
    | cons g gs' ih =>
      intro rs' _ hv hf
      cases rs' with
      | nil => cases hf
      | cons r rs' =>
        simp only [FeasibleGroupList] at hf
        have hr_pos : Q.lt Q.zero r.m := Q.lt_of_lt_of_le (hv g (by simp)).1 hf.1.1
        cases gs' with
        | nil =>
          cases rs' with
          | nil =>
            unfold totalMassSum; simp only [List.map, Q.sumList]
            exact Q.lt_of_eqv_right (Q.eqv_symm (Q.add_zero_eqv r.m)) hr_pos
          | cons _ _ => cases hf.2
        | cons g2 gs2 =>
          have htail := ih rs' (by simp) (fun x hx => hv x (by simp [hx])) hf.2
          unfold totalMassSum at *
          simp only [List.map, Q.sumList]
          exact Q.add_pos_left hr_pos (Q.le_of_lt htail)
  exact haux gs rs hvalid.1 hvalid.2 hfeas

/-- Band 6 Dinkelbach Characterization Theorem (explicit rational fraction form):
    `(sum_J m_J v_J) / (sum_J m_J) <= s`. -/
theorem dinkelbach_characterization_ratio
    (s : Q) (gs : List GroupSpec) (rs : List GroupRealization)
    (hvalid : ValidGroups gs)
    (hfeas : FeasibleGroupList gs rs)
    (hdink : Q.le (dinkelbachObj s gs) Q.zero) :
    Q.le (Q.divPos (weightedValueSum rs) (totalMassSum rs) (totalMassSum_pos gs rs hvalid hfeas)) s :=
  (Q.divPos_le_iff (totalMassSum_pos gs rs hvalid hfeas)).mpr
    (dinkelbach_characterization_cleared s gs rs hvalid.2 hfeas hdink)

-- Prefix-Threshold Ratio & Corner Realizations

def prefixNum (k : Nat) (gs : List GroupSpec) : Q :=
  Q.add
    (Q.sumList ((gs.take k).map (fun g => Q.mul g.U g.b)))
    (Q.sumList ((gs.drop k).map (fun g => Q.mul g.L g.b)))

def prefixDen (k : Nat) (gs : List GroupSpec) : Q :=
  Q.add
    (Q.sumList ((gs.take k).map (fun g => g.U)))
    (Q.sumList ((gs.drop k).map (fun g => g.L)))

def prefixCorner (k : Nat) (gs : List GroupSpec) : List GroupRealization :=
  ((gs.take k).map (fun g => ⟨g.U, g.b⟩)) ++ ((gs.drop k).map (fun g => ⟨g.L, g.b⟩))

theorem prefixCorner_feasible (k : Nat) (gs : List GroupSpec)
    (hvalid : ∀ g, g ∈ gs → ValidGroup g) :
    FeasibleGroupList gs (prefixCorner k gs) := by
  have htake : ∀ (xs : List GroupSpec), (∀ g, g ∈ xs → ValidGroup g) →
      FeasibleGroupList xs (xs.map (fun g => ⟨g.U, g.b⟩)) := by
    intro xs hv
    induction xs with
    | nil => trivial
    | cons x xs ih =>
      simp only [List.map, FeasibleGroupList]
      exact ⟨⟨(hv x (by simp)).2, Q.le_refl x.U, Q.le_refl x.b⟩,
             ih (fun y hy => hv y (by simp [hy]))⟩
  have hdrop : ∀ (xs : List GroupSpec), (∀ g, g ∈ xs → ValidGroup g) →
      FeasibleGroupList xs (xs.map (fun g => ⟨g.L, g.b⟩)) := by
    intro xs hv
    induction xs with
    | nil => trivial
    | cons x xs ih =>
      simp only [List.map, FeasibleGroupList]
      exact ⟨⟨Q.le_refl x.L, (hv x (by simp)).2, Q.le_refl x.b⟩,
             ih (fun y hy => hv y (by simp [hy]))⟩
  have happ : ∀ (xs1 xs2 : List GroupSpec) (rs1 rs2 : List GroupRealization),
      FeasibleGroupList xs1 rs1 → FeasibleGroupList xs2 rs2 →
      FeasibleGroupList (xs1 ++ xs2) (rs1 ++ rs2) := by
    intro xs1 xs2 rs1 rs2 h1 h2
    induction xs1 generalizing rs1 with
    | nil =>
      cases rs1 with
      | nil => exact h2
      | cons _ _ => cases h1
    | cons x xs1 ih =>
      cases rs1 with
      | nil => cases h1
      | cons r rs1 =>
        simp only [List.cons_append, FeasibleGroupList] at h1 ⊢
        exact ⟨h1.1, ih rs1 h1.2⟩
  have hsplit : gs.take k ++ gs.drop k = gs := List.take_append_drop k gs
  have h1 : FeasibleGroupList (gs.take k) ((gs.take k).map (fun g => ⟨g.U, g.b⟩)) :=
    htake (gs.take k) (fun g hg => hvalid g (by rw [← hsplit]; exact List.mem_append_left _ hg))
  have h2 : FeasibleGroupList (gs.drop k) ((gs.drop k).map (fun g => ⟨g.L, g.b⟩)) :=
    hdrop (gs.drop k) (fun g hg => hvalid g (by rw [← hsplit]; exact List.mem_append_right _ hg))
  have hcomb := happ (gs.take k) (gs.drop k) _ _ h1 h2
  rw [hsplit] at hcomb
  exact hcomb

theorem prefixCorner_weightedSum_eqv (k : Nat) (gs : List GroupSpec) :
    Q.eqv (weightedValueSum (prefixCorner k gs)) (prefixNum k gs) := by
  unfold weightedValueSum prefixCorner prefixNum
  rw [List.map_append, List.map_map, List.map_map]
  exact Q.sumList_append _ _

theorem prefixCorner_totalMass_eqv (k : Nat) (gs : List GroupSpec) :
    Q.eqv (totalMassSum (prefixCorner k gs)) (prefixDen k gs) := by
  unfold totalMassSum prefixCorner prefixDen
  rw [List.map_append, List.map_map, List.map_map]
  exact Q.sumList_append _ _

theorem prefixDen_pos (k : Nat) (gs : List GroupSpec) (hvalid : ValidGroups gs) :
    Q.lt Q.zero (prefixDen k gs) :=
  Q.lt_of_eqv_right (prefixCorner_totalMass_eqv k gs)
    (totalMassSum_pos gs (prefixCorner k gs) hvalid (prefixCorner_feasible k gs hvalid.2))

def prefixRatio (k : Nat) (gs : List GroupSpec) (hvalid : ValidGroups gs) : Q :=
  Q.divPos (prefixNum k gs) (prefixDen k gs) (prefixDen_pos k gs hvalid)

/-- Corner `m^(k)` attains `prefixRatio k gs` with exact equality. -/
theorem prefixCorner_attains_ratio (k : Nat) (gs : List GroupSpec) (hvalid : ValidGroups gs) :
    Q.eqv (weightedValueSum (prefixCorner k gs))
          (Q.mul (prefixRatio k gs hvalid) (totalMassSum (prefixCorner k gs))) := by
  have h1 := prefixCorner_weightedSum_eqv k gs
  have h2 := Q.eqv_symm (Q.divPos_mul_eqv (prefixNum k gs) (prefixDen k gs) (prefixDen_pos k gs hvalid))
  have h3 := Q.mul_eqv_mul (Q.eqv_refl (prefixRatio k gs hvalid)) (Q.eqv_symm (prefixCorner_totalMass_eqv k gs))
  exact Q.eqv_trans h1 (Q.eqv_trans h2 h3)

private theorem dinkelbachTerm_eqv_upper {s : Q} {g : GroupSpec} (h : Q.le s g.b) :
    Q.eqv (dinkelbachTerm s g) (Q.sub (Q.mul g.U g.b) (Q.mul s g.U)) := by
  unfold dinkelbachTerm
  have hmax : Q.eqv (Q.max (Q.sub g.b s) Q.zero) (Q.sub g.b s) :=
    Q.max_eqv_left (Q.le_iff_sub_nonneg.mp h)
  have e1 := Q.add_eqv_add (Q.eqv_refl (Q.mul g.L (Q.sub g.b s)))
    (Q.mul_eqv_mul (Q.eqv_refl (Q.sub g.U g.L)) hmax)
  have e2 := Q.eqv_symm (Q.add_mul_eqv g.L (Q.sub g.U g.L) (Q.sub g.b s))
  have e3 : Q.eqv (Q.add g.L (Q.sub g.U g.L)) g.U :=
    Q.eqv_trans (Q.add_comm_eqv g.L (Q.sub g.U g.L)) (Q.add_sub_cancel_eqv g.U g.L)
  have e4 := Q.mul_eqv_mul e3 (Q.eqv_refl (Q.sub g.b s))
  have e5 := Q.mul_sub_eqv g.U g.b s
  have e6 := Q.sub_eqv_sub (Q.eqv_refl (Q.mul g.U g.b)) (Q.mul_comm_eqv g.U s)
  exact Q.eqv_trans e1 (Q.eqv_trans e2 (Q.eqv_trans e4 (Q.eqv_trans e5 e6)))

private theorem dinkelbachTerm_eqv_lower {s : Q} {g : GroupSpec} (h : Q.le g.b s) :
    Q.eqv (dinkelbachTerm s g) (Q.sub (Q.mul g.L g.b) (Q.mul s g.L)) := by
  unfold dinkelbachTerm
  have hmax : Q.eqv (Q.max (Q.sub g.b s) Q.zero) Q.zero :=
    Q.max_eqv_right (Q.le_iff_sub_nonpos.mp h)
  have e1 := Q.add_eqv_add (Q.eqv_refl (Q.mul g.L (Q.sub g.b s)))
    (Q.eqv_trans (Q.mul_eqv_mul (Q.eqv_refl (Q.sub g.U g.L)) hmax) (Q.mul_zero_eqv (Q.sub g.U g.L)))
  have e2 := Q.add_zero_eqv (Q.mul g.L (Q.sub g.b s))
  have e3 := Q.mul_sub_eqv g.L g.b s
  have e4 := Q.sub_eqv_sub (Q.eqv_refl (Q.mul g.L g.b)) (Q.mul_comm_eqv g.L s)
  exact Q.eqv_trans e1 (Q.eqv_trans e2 (Q.eqv_trans e3 e4))

private theorem dinkelbachObj_eqv_prefix_residual
    (s : Q) (k : Nat) (gs : List GroupSpec)
    (hpre : ∀ g, g ∈ gs.take k → Q.le s g.b)
    (hsuf : ∀ g, g ∈ gs.drop k → Q.le g.b s) :
    Q.eqv (dinkelbachObj s gs) (Q.sub (prefixNum k gs) (Q.mul s (prefixDen k gs))) := by
  have hsplit : gs.take k ++ gs.drop k = gs := List.take_append_drop k gs
  have hpreSum : Q.eqv (Q.sumList ((gs.take k).map (dinkelbachTerm s)))
      (Q.sub (Q.sumList ((gs.take k).map (fun g => Q.mul g.U g.b)))
             (Q.mul s (Q.sumList ((gs.take k).map (fun g => g.U))))) := by
    have m1 := Q.sumList_map_eqv (dinkelbachTerm s) (fun g => Q.sub (Q.mul g.U g.b) (Q.mul s g.U))
      (gs.take k) (fun g hg => dinkelbachTerm_eqv_upper (hpre g hg))
    have m2 := Q.sumList_map_sub (fun g => Q.mul g.U g.b) (fun g => Q.mul s g.U) (gs.take k)
    have m3 := Q.sub_eqv_sub (Q.eqv_refl (Q.sumList ((gs.take k).map (fun g => Q.mul g.U g.b))))
      (Q.sumList_map_mul_left s (fun g => g.U) (gs.take k))
    exact Q.eqv_trans m1 (Q.eqv_trans m2 m3)
  have hsufSum : Q.eqv (Q.sumList ((gs.drop k).map (dinkelbachTerm s)))
      (Q.sub (Q.sumList ((gs.drop k).map (fun g => Q.mul g.L g.b)))
             (Q.mul s (Q.sumList ((gs.drop k).map (fun g => g.L))))) := by
    have m1 := Q.sumList_map_eqv (dinkelbachTerm s) (fun g => Q.sub (Q.mul g.L g.b) (Q.mul s g.L))
      (gs.drop k) (fun g hg => dinkelbachTerm_eqv_lower (hsuf g hg))
    have m2 := Q.sumList_map_sub (fun g => Q.mul g.L g.b) (fun g => Q.mul s g.L) (gs.drop k)
    have m3 := Q.sub_eqv_sub (Q.eqv_refl (Q.sumList ((gs.drop k).map (fun g => Q.mul g.L g.b))))
      (Q.sumList_map_mul_left s (fun g => g.L) (gs.drop k))
    exact Q.eqv_trans m1 (Q.eqv_trans m2 m3)
  have happ : Q.eqv (dinkelbachObj s gs)
      (Q.add (Q.sumList ((gs.take k).map (dinkelbachTerm s)))
             (Q.sumList ((gs.drop k).map (dinkelbachTerm s)))) := by
    unfold dinkelbachObj
    have h := Q.sumList_append ((gs.take k).map (dinkelbachTerm s)) ((gs.drop k).map (dinkelbachTerm s))
    rw [← List.map_append, hsplit] at h
    exact h
  unfold prefixNum prefixDen
  exact Q.eqv_trans happ
    (Q.eqv_trans (Q.add_eqv_add hpreSum hsufSum)
      (Q.eqv_trans (Q.eqv_symm (Q.sub_add_sub_eqv _ _ _ _))
        (Q.sub_eqv_sub (Q.eqv_refl _) (Q.eqv_symm (Q.mul_add_eqv s _ _)))))

private theorem descendingB_all_le_head :
    ∀ (g : GroupSpec) (gs : List GroupSpec), DescendingB (g :: gs) →
    ∀ x, x ∈ g :: gs → Q.le x.b g.b := by
  intro g gs
  induction gs generalizing g with
  | nil =>
    intro _ x hx
    simp only [List.mem_singleton] at hx
    rw [hx]; exact Q.le_refl g.b
  | cons g2 gs ih =>
    intro hdesc x hx
    simp only [DescendingB] at hdesc
    cases List.mem_cons.mp hx with
    | inl hxeq => rw [hxeq]; exact Q.le_refl g.b
    | inr hxmem =>
      have hle2 : Q.le x.b g2.b := ih g2 hdesc.2 x hxmem
      exact Q.le_trans hle2 hdesc.1

private theorem descendingB_tail {g : GroupSpec} {gs : List GroupSpec}
    (h : DescendingB (g :: gs)) : DescendingB gs := by
  cases gs with
  | nil => trivial
  | cons g2 gs => exact h.2

private theorem descendingB_drop (k : Nat) (gs : List GroupSpec) (h : DescendingB gs) :
    DescendingB (gs.drop k) := by
  induction k generalizing gs with
  | zero => exact h
  | succ k ih =>
    cases gs with
    | nil => trivial
    | cons g gs => exact ih gs (descendingB_tail h)

private theorem descendingB_take_ge_last (k : Nat) (gs : List GroupSpec) (h : DescendingB gs) :
    ∀ (hk : 0 < k) (hkl : k ≤ gs.length) (x : GroupSpec),
    x ∈ gs.take k → Q.le (gs[k - 1]'(by omega)).b x.b := by
  induction k generalizing gs with
  | zero => intro hk; omega
  | succ k ih =>
    cases gs with
    | nil => intro _ hkl; simp at hkl
    | cons g gs =>
      intro _ hkl x hx
      cases k with
      | zero =>
        simp only [List.take, List.mem_singleton] at hx
        rw [hx]
        exact Q.le_refl g.b
      | succ k' =>
        simp only [List.take] at hx
        have hkl' : k' + 1 ≤ gs.length := by simp at hkl; omega
        cases List.mem_cons.mp hx with
        | inl hxeq =>
          rw [hxeq]
          have hmem : gs[k']'(by omega) ∈ g :: gs := by
            apply List.mem_cons_of_mem
            exact List.getElem_mem (by omega)
          exact descendingB_all_le_head g gs h (gs[k']'(by omega)) hmem
        | inr hxmem =>
          exact ih gs (descendingB_tail h) (by omega) hkl' x hxmem

/-- Band 6 Sorted Prefix-Threshold Breakpoint Theorem:
    For descending-sorted valid groups `gs`, if index `k <= gs.length` is a
    breakpoint where `(k = 0 ∨ s^(k) <= b_{k-1})` and `(k = n ∨ b_k <= s^(k))`,
    then `dinkelbachObj s^(k) gs = 0`, `s^(k)` upper-bounds EVERY feasible
    realization, AND `prefixCorner k gs` attains `s^(k)` with equality. -/
theorem sorted_prefix_breakpoint_optimal
    (gs : List GroupSpec) (k : Nat)
    (hvalid : ValidGroups gs) (hdesc : DescendingB gs) (hkle : k ≤ gs.length)
    (hleft  : ∀ hk : 0 < k, Q.le (prefixRatio k gs hvalid) (gs[k - 1]'(by omega)).b)
    (hright : ∀ hk : k < gs.length, Q.le (gs[k]'hk).b (prefixRatio k gs hvalid)) :
    Q.eqv (dinkelbachObj (prefixRatio k gs hvalid) gs) Q.zero ∧
    (∀ rs, FeasibleGroupList gs rs →
      Q.le (weightedValueSum rs) (Q.mul (prefixRatio k gs hvalid) (totalMassSum rs))) ∧
    (FeasibleGroupList gs (prefixCorner k gs) ∧
      Q.eqv (weightedValueSum (prefixCorner k gs))
            (Q.mul (prefixRatio k gs hvalid) (totalMassSum (prefixCorner k gs)))) := by
  have hpre : ∀ g, g ∈ gs.take k → Q.le (prefixRatio k gs hvalid) g.b := by
    intro g hg
    by_cases hk0 : k = 0
    · rw [hk0] at hg; simp at hg
    · have hkpos : 0 < k := by omega
      exact Q.le_trans (hleft hkpos) (descendingB_take_ge_last k gs hdesc hkpos hkle g hg)
  have hsuf : ∀ g, g ∈ gs.drop k → Q.le g.b (prefixRatio k gs hvalid) := by
    intro g hg
    by_cases hkn : k < gs.length
    · have hdrop_eq : gs.drop k = (gs[k]'hkn) :: gs.drop (k + 1) := List.drop_eq_getElem_cons hkn
      have hdd : DescendingB ((gs[k]'hkn) :: gs.drop (k + 1)) := by
        rw [← hdrop_eq]; exact descendingB_drop k gs hdesc
      rw [hdrop_eq] at hg
      exact Q.le_trans (descendingB_all_le_head _ _ hdd g hg) (hright hkn)
    · have hge : gs.length ≤ k := by omega
      rw [List.drop_eq_nil_of_le hge] at hg
      cases hg
  have hd0 : Q.eqv (dinkelbachObj (prefixRatio k gs hvalid) gs) Q.zero := by
    have hres := dinkelbachObj_eqv_prefix_residual (prefixRatio k gs hvalid) k gs hpre hsuf
    have hcancel : Q.eqv (Q.sub (prefixNum k gs) (Q.mul (prefixRatio k gs hvalid) (prefixDen k gs))) Q.zero := by
      have hm := Q.divPos_mul_eqv (prefixNum k gs) (prefixDen k gs) (prefixDen_pos k gs hvalid)
      exact Q.eqv_trans (Q.sub_eqv_sub (Q.eqv_refl _) hm) (Q.sub_self_eqv (prefixNum k gs))
    exact Q.eqv_trans hres hcancel
  refine ⟨hd0, ?_, prefixCorner_feasible k gs hvalid.2, prefixCorner_attains_ratio k gs hvalid⟩
  intro rs hfeas
  exact dinkelbach_characterization_cleared (prefixRatio k gs hvalid) gs rs hvalid.2 hfeas (Q.le_of_eqv hd0)

-- Global Prefix-Threshold Scan `sigma_Y(p) = max_{0 <= k <= n} s^(k)`

def thresholdPrefixLen (s : Q) : List GroupSpec → Nat
  | []      => 0
  | g :: gs => if Q.ltDec s g.b then 1 + thresholdPrefixLen s gs else 0

theorem thresholdPrefixLen_le (s : Q) (gs : List GroupSpec) :
    thresholdPrefixLen s gs ≤ gs.length := by
  induction gs with
  | nil => simp [thresholdPrefixLen]
  | cons g gs ih =>
    simp only [thresholdPrefixLen, List.length]
    split <;> omega

theorem thresholdPrefixLen_split (s : Q) (gs : List GroupSpec) (hdesc : DescendingB gs) :
    (∀ g, g ∈ gs.take (thresholdPrefixLen s gs) → Q.le s g.b) ∧
    (∀ g, g ∈ gs.drop (thresholdPrefixLen s gs) → Q.le g.b s) := by
  induction gs with
  | nil =>
    simp [thresholdPrefixLen]
  | cons g gs ih =>
    simp only [thresholdPrefixLen]
    cases hlt : Q.ltDec s g.b
    · simp only [Bool.false_eq_true, ↓reduceIte, List.take, List.drop]
      have hgb : Q.le g.b s := by
        apply Q.le_of_not_lt
        intro h
        have ht := Q.ltDec_eq_true.mpr h
        rw [hlt] at ht; cases ht
      constructor
      · intro _ hx; cases hx
      · intro x hx
        exact Q.le_trans (descendingB_all_le_head g gs hdesc x hx) hgb
    · simp only [↓reduceIte]
      have hsg : Q.le s g.b := Q.le_of_lt (Q.ltDec_eq_true.mp hlt)
      have hih := ih (descendingB_tail hdesc)
      have h1 : 1 + thresholdPrefixLen s gs = thresholdPrefixLen s gs + 1 := by omega
      rw [h1]
      simp only [List.take, List.drop]
      refine ⟨?_, hih.2⟩
      intro x hx
      cases List.mem_cons.mp hx with
      | inl hxeq => rw [hxeq]; exact hsg
      | inr hxmem => exact hih.1 x hxmem

def maxPrefixRatioUpTo (gs : List GroupSpec) (hvalid : ValidGroups gs) : Nat → Q
  | 0     => prefixRatio 0 gs hvalid
  | k + 1 => Q.max (maxPrefixRatioUpTo gs hvalid k) (prefixRatio (k + 1) gs hvalid)

def maxPrefixRatio (gs : List GroupSpec) (hvalid : ValidGroups gs) : Q :=
  maxPrefixRatioUpTo gs hvalid gs.length

theorem maxPrefixRatioUpTo_ge (gs : List GroupSpec) (hvalid : ValidGroups gs) :
    ∀ m j, j ≤ m → Q.le (prefixRatio j gs hvalid) (maxPrefixRatioUpTo gs hvalid m) := by
  intro m
  induction m with
  | zero =>
    intro j hj
    have h0 : j = 0 := by omega
    rw [h0]
    exact Q.le_refl _
  | succ m ih =>
    intro j hj
    unfold maxPrefixRatioUpTo
    by_cases hjeq : j = m + 1
    · rw [hjeq]; exact Q.le_max_right _ _
    · have hjle : j ≤ m := by omega
      exact Q.le_trans (ih j hjle) (Q.le_max_left _ _)

theorem maxPrefixRatioUpTo_attained (gs : List GroupSpec) (hvalid : ValidGroups gs) :
    ∀ m, ∃ k, k ≤ m ∧ Q.eqv (maxPrefixRatioUpTo gs hvalid m) (prefixRatio k gs hvalid) := by
  intro m
  induction m with
  | zero =>
    exact ⟨0, Nat.le_refl 0, Q.eqv_refl _⟩
  | succ m ih =>
    unfold maxPrefixRatioUpTo
    unfold Q.max
    cases Q.leDec (maxPrefixRatioUpTo gs hvalid m) (prefixRatio (m + 1) gs hvalid)
    · simp only [Bool.false_eq_true, ↓reduceIte]
      rcases ih with ⟨k, hkm, heqv⟩
      exact ⟨k, by omega, heqv⟩
    · simp only [↓reduceIte]
      exact ⟨m + 1, Nat.le_refl (m + 1), Q.eqv_refl _⟩

/-- Band 6 Global Prefix-Threshold Scan Theorem:
    For ANY non-empty descending-sorted valid group list `gs`, the prefix-scan
    maximum `s* = max_{0 <= k <= n} s^(k)` satisfies `dinkelbachObj s* gs = 0`,
    is an EXACT upper bound for every feasible realization, AND is attained by
    a feasible corner `m^(k*)` with `k* <= n`. -/
theorem prefix_scan_exact_support
    (gs : List GroupSpec) (hvalid : ValidGroups gs) (hdesc : DescendingB gs) :
    let sStar := maxPrefixRatio gs hvalid
    Q.eqv (dinkelbachObj sStar gs) Q.zero ∧
    (∀ rs, FeasibleGroupList gs rs → Q.le (weightedValueSum rs) (Q.mul sStar (totalMassSum rs))) ∧
    (∃ k, k ≤ gs.length ∧ FeasibleGroupList gs (prefixCorner k gs) ∧
      Q.eqv (weightedValueSum (prefixCorner k gs)) (Q.mul sStar (totalMassSum (prefixCorner k gs)))) := by
  dsimp only
  let sStar := maxPrefixRatio gs hvalid
  have hk0_le : thresholdPrefixLen sStar gs ≤ gs.length := thresholdPrefixLen_le sStar gs
  have hsp := thresholdPrefixLen_split sStar gs hdesc
  have hres := dinkelbachObj_eqv_prefix_residual sStar (thresholdPrefixLen sStar gs) gs hsp.1 hsp.2
  have hge_k0 : Q.le (prefixRatio (thresholdPrefixLen sStar gs) gs hvalid) sStar :=
    maxPrefixRatioUpTo_ge gs hvalid gs.length (thresholdPrefixLen sStar gs) hk0_le
  have hnum_le : Q.le (prefixNum (thresholdPrefixLen sStar gs) gs)
                      (Q.mul sStar (prefixDen (thresholdPrefixLen sStar gs) gs)) :=
    (Q.divPos_le_iff (prefixDen_pos (thresholdPrefixLen sStar gs) gs hvalid)).mp hge_k0
  have hd_le_zero : Q.le (dinkelbachObj sStar gs) Q.zero :=
    Q.le_of_eqv_left hres (Q.le_iff_sub_nonpos.mp hnum_le)
  rcases maxPrefixRatioUpTo_attained gs hvalid gs.length with ⟨kStar, hkStar_le, hsStar_eq⟩
  have hfeas_star := prefixCorner_feasible kStar gs hvalid.2
  have hatt_star : Q.eqv (weightedValueSum (prefixCorner kStar gs))
      (Q.mul sStar (totalMassSum (prefixCorner kStar gs))) :=
    Q.eqv_trans (prefixCorner_attains_ratio kStar gs hvalid)
      (Q.mul_eqv_mul (Q.eqv_symm hsStar_eq) (Q.eqv_refl _))
  have hd_ge_zero : Q.le Q.zero (dinkelbachObj sStar gs) := by
    have hlo := dinkelbach_sum_upper_bound sStar gs (prefixCorner kStar gs) hvalid.2 hfeas_star
    have hzero : Q.eqv (Q.sub (weightedValueSum (prefixCorner kStar gs))
                              (Q.mul sStar (totalMassSum (prefixCorner kStar gs)))) Q.zero :=
      Q.eqv_trans (Q.sub_eqv_sub hatt_star (Q.eqv_refl _)) (Q.sub_self_eqv _)
    exact Q.le_of_eqv_left (Q.eqv_symm hzero) hlo
  refine ⟨Q.le_antisymm_eqv hd_le_zero hd_ge_zero, ?_, ⟨kStar, hkStar_le, hfeas_star, hatt_star⟩⟩
  intro rs hfeas
  exact dinkelbach_characterization_cleared sStar gs rs hvalid.2 hfeas hd_le_zero

-- ============================================================================
-- Section 3: Exact Additive Multi-Head Minkowski Sum `sigma_O(p)` (Band 6)
-- ============================================================================

structure HeadProjSpec where
  dV    : Nat
  W     : List (List Q)
  sigma : List Q → Q

def ValidHeadProj (dModel : Nat) (h : HeadProjSpec) : Prop :=
  h.W.length = dModel ∧ ∀ r, r ∈ h.W → r.length = h.dV

def sumHeadOutputs (dModel : Nat) : List (HeadProjSpec × List Q) → List Q
  | []              => vecZero dModel
  | (h, y) :: rest  => vecAdd (matVec h.W y) (sumHeadOutputs dModel rest)

def multiHeadOutput (dModel : Nat) (b : List Q) (heads : List (HeadProjSpec × List Q)) : List Q :=
  vecAdd b (sumHeadOutputs dModel heads)

def multiHeadSupport (b : List Q) (heads : List HeadProjSpec) (p : List Q) : Q :=
  Q.add (dotQ p b)
    (Q.sumList (heads.map (fun h => h.sigma (matTransposeVec h.dV h.W p))))

theorem sumHeadOutputs_length (dModel : Nat) (heads : List (HeadProjSpec × List Q))
    (hv : ∀ hy, hy ∈ heads → ValidHeadProj dModel hy.1) :
    (sumHeadOutputs dModel heads).length = dModel := by
  induction heads with
  | nil => exact vecZero_length dModel
  | cons hy rest ih =>
    rcases hy with ⟨h, y⟩
    simp only [sumHeadOutputs]
    have hW : (matVec h.W y).length = dModel := by
      rw [matVec_length]; exact (hv (h, y) (by simp)).1
    have hr : (sumHeadOutputs dModel rest).length = dModel :=
      ih (fun x hx => hv x (by simp [hx]))
    rw [vecAdd_length _ _ (by omega), hW]

theorem multiHeadOutput_length (dModel : Nat) (b : List Q) (heads : List (HeadProjSpec × List Q))
    (hb : b.length = dModel)
    (hv : ∀ hy, hy ∈ heads → ValidHeadProj dModel hy.1) :
    (multiHeadOutput dModel b heads).length = dModel := by
  unfold multiHeadOutput
  have hr := sumHeadOutputs_length dModel heads hv
  rw [vecAdd_length _ _ (by omega), hb]

theorem dotQ_multiHeadOutput_eqv
    (dModel : Nat) (b p : List Q) (heads : List (HeadProjSpec × List Q))
    (hb : b.length = dModel)
    (hv : ∀ hy, hy ∈ heads → ValidHeadProj dModel hy.1) :
    Q.eqv (dotQ p (multiHeadOutput dModel b heads))
          (Q.add (dotQ p b)
            (Q.sumList (heads.map (fun hy => dotQ (matTransposeVec hy.1.dV hy.1.W p) hy.2)))) := by
  have hsum : ∀ (hs : List (HeadProjSpec × List Q)),
      (∀ hy, hy ∈ hs → ValidHeadProj dModel hy.1) →
      Q.eqv (dotQ p (sumHeadOutputs dModel hs))
            (Q.sumList (hs.map (fun hy => dotQ (matTransposeVec hy.1.dV hy.1.W p) hy.2))) := by
    intro hs
    induction hs with
    | nil =>
      intro _
      simp only [sumHeadOutputs, List.map, Q.sumList]
      exact dotQ_vecZero_right p dModel
    | cons hy rest ih =>
      intro hvh
      rcases hy with ⟨h, y⟩
      simp only [sumHeadOutputs, List.map, Q.sumList]
      have hvh_head := hvh (h, y) (by simp)
      have hvh_rest : ∀ x, x ∈ rest → ValidHeadProj dModel x.1 := fun x hx => hvh x (by simp [hx])
      have hlen : (matVec h.W y).length = (sumHeadOutputs dModel rest).length := by
        rw [matVec_length, hvh_head.1, sumHeadOutputs_length dModel rest hvh_rest]
      have hadd := dotQ_vecAdd_right p (matVec h.W y) (sumHeadOutputs dModel rest) hlen
      have hadj := dotQ_matVec_eqv_transpose h.dV h.W p y hvh_head.2
      exact Q.eqv_trans hadd (Q.add_eqv_add hadj (ih hvh_rest))
  unfold multiHeadOutput
  have hlen : b.length = (sumHeadOutputs dModel heads).length := by
    rw [hb, sumHeadOutputs_length dModel heads hv]
  exact Q.eqv_trans (dotQ_vecAdd_right p b (sumHeadOutputs dModel heads) hlen)
    (Q.add_eqv_add (Q.eqv_refl _) (hsum heads hv))

/-- Band 6 Additive Multi-Head Minkowski Support Bound:
    `<p, b + sum_h W_h y_h> <= <p, b> + sum_h sigma_{Y_h}(W_h^T p) = sigma_O(p)`. -/
theorem multihead_minkowski_upper_bound
    (dModel : Nat) (b p : List Q) (heads : List (HeadProjSpec × List Q))
    (hb : b.length = dModel)
    (hv : ∀ hy, hy ∈ heads → ValidHeadProj dModel hy.1)
    (hhead_le : ∀ hy, hy ∈ heads →
      Q.le (dotQ (matTransposeVec hy.1.dV hy.1.W p) hy.2)
           (hy.1.sigma (matTransposeVec hy.1.dV hy.1.W p))) :
    Q.le (dotQ p (multiHeadOutput dModel b heads))
         (multiHeadSupport b (heads.map Prod.fst) p) := by
  have heq := dotQ_multiHeadOutput_eqv dModel b p heads hb hv
  have hsum_le : Q.le
      (Q.sumList (heads.map (fun hy => dotQ (matTransposeVec hy.1.dV hy.1.W p) hy.2)))
      (Q.sumList ((heads.map Prod.fst).map (fun h => h.sigma (matTransposeVec h.dV h.W p)))) := by
    rw [List.map_map]
    exact Q.sumList_map_le
      (fun hy => dotQ (matTransposeVec hy.1.dV hy.1.W p) hy.2)
      (fun hy => hy.1.sigma (matTransposeVec hy.1.dV hy.1.W p))
      heads hhead_le
  unfold multiHeadSupport
  exact Q.le_of_eqv_left heq (Q.add_le_add (Q.le_refl _) hsum_le)

/-- Band 6 Zero-Slack Attainment:
    When every head attains its directional support point `y_h*`, the assembled
    output `o* = b + sum_h W_h y_h*` attains `<p, o*> = sigma_O(p)` identically. -/
theorem multihead_minkowski_exact_attainment
    (dModel : Nat) (b p : List Q) (heads : List (HeadProjSpec × List Q))
    (hb : b.length = dModel)
    (hv : ∀ hy, hy ∈ heads → ValidHeadProj dModel hy.1)
    (hhead_eq : ∀ hy, hy ∈ heads →
      Q.eqv (dotQ (matTransposeVec hy.1.dV hy.1.W p) hy.2)
            (hy.1.sigma (matTransposeVec hy.1.dV hy.1.W p))) :
    Q.eqv (dotQ p (multiHeadOutput dModel b heads))
          (multiHeadSupport b (heads.map Prod.fst) p) := by
  have heq := dotQ_multiHeadOutput_eqv dModel b p heads hb hv
  have hsum_eq : Q.eqv
      (Q.sumList (heads.map (fun hy => dotQ (matTransposeVec hy.1.dV hy.1.W p) hy.2)))
      (Q.sumList ((heads.map Prod.fst).map (fun h => h.sigma (matTransposeVec h.dV h.W p)))) := by
    rw [List.map_map]
    exact Q.sumList_map_eqv
      (fun hy => dotQ (matTransposeVec hy.1.dV hy.1.W p) hy.2)
      (fun hy => hy.1.sigma (matTransposeVec hy.1.dV hy.1.W p))
      heads hhead_eq
  unfold multiHeadSupport
  exact Q.eqv_trans heq (Q.add_eqv_add (Q.eqv_refl _) hsum_eq)

-- ============================================================================
-- Section 4: Exact Greedy Argmax Preservation Theorem (Necessary & Sufficient)
-- ============================================================================

structure LinearHeadRow where
  w    : List Q
  beta : Q

def logit (row : LinearHeadRow) (o : List Q) : Q :=
  Q.add (dotQ row.w o) row.beta

def argmaxMargin (sigmaO : List Q → Q) (rowJ rowK : LinearHeadRow) : Q :=
  Q.add (sigmaO (vecSub rowJ.w rowK.w)) (Q.sub rowJ.beta rowK.beta)

def IsSupportUpperBound (Reachable : List Q → Prop) (sigmaO : List Q → Q) : Prop :=
  ∀ p o, Reachable o → Q.le (dotQ p o) (sigmaO p)

def AttainsSupport (Reachable : List Q → Prop) (sigmaO : List Q → Q) (p : List Q) : Prop :=
  ∃ o, Reachable o ∧ Q.eqv (dotQ p o) (sigmaO p)

theorem logit_sub_eqv (rowJ rowK : LinearHeadRow) (o : List Q)
    (hlen : rowJ.w.length = rowK.w.length) :
    Q.eqv (Q.sub (logit rowJ o) (logit rowK o))
          (Q.add (dotQ (vecSub rowJ.w rowK.w) o) (Q.sub rowJ.beta rowK.beta)) := by
  unfold logit
  have hdot := dotQ_vecSub_left rowJ.w rowK.w o hlen
  exact Q.eqv_trans (Q.sub_add_sub_eqv _ _ _ _) (Q.add_eqv_add (Q.eqv_symm hdot) (Q.eqv_refl _))

/-- Band 6 Greedy Argmax Preservation -- Sufficiency (Zero-Flip Guarantee):
    If `sigma_O(w_j - w_k) + beta_j - beta_k < 0` for every `j != k`, then for
    EVERY feasible `o' in O` and EVERY `j != k`, `logit_j(o') < logit_k(o')`. -/
theorem greedy_argmax_sufficient
    {ι : Type} (rows : ι → LinearHeadRow) (k : ι) (dModel : Nat)
    (hdim : ∀ i, (rows i).w.length = dModel)
    (Reachable : List Q → Prop) (sigmaO : List Q → Q)
    (hsup : IsSupportUpperBound Reachable sigmaO)
    (hcert : ∀ j, j ≠ k → Q.lt (argmaxMargin sigmaO (rows j) (rows k)) Q.zero) :
    ∀ o', Reachable o' → ∀ j, j ≠ k → Q.lt (logit (rows j) o') (logit (rows k) o') := by
  intro o' ho' j hjk
  have hlen : (rows j).w.length = (rows k).w.length := by rw [hdim j, hdim k]
  have hdot_le := hsup (vecSub (rows j).w (rows k).w) o' ho'
  have hmargin_le : Q.le (Q.sub (logit (rows j) o') (logit (rows k) o'))
                         (argmaxMargin sigmaO (rows j) (rows k)) := by
    unfold argmaxMargin
    exact Q.le_of_eqv_left (logit_sub_eqv (rows j) (rows k) o' hlen)
      (Q.add_le_add hdot_le (Q.le_refl _))
  exact Q.lt_iff_sub_neg.mpr (Q.lt_of_le_of_lt hmargin_le (hcert j hjk))

/-- Band 6 Greedy Argmax Preservation -- Necessity (Attained Tightness):
    If `sigma_O(w_j - w_k)` is attained by `o* in O` and
    `sigma_O(w_j - w_k) + beta_j - beta_k >= 0`, then `logit_k(o*) <= logit_j(o*)`,
    so `k` is NOT strictly unique on `O`. -/
theorem greedy_argmax_necessary
    {ι : Type} (rows : ι → LinearHeadRow) (k j : ι) (dModel : Nat)
    (hdim : ∀ i, (rows i).w.length = dModel)
    (Reachable : List Q → Prop) (sigmaO : List Q → Q)
    (oStar : List Q)
    (hreach : Reachable oStar)
    (hatt : Q.eqv (dotQ (vecSub (rows j).w (rows k).w) oStar) (sigmaO (vecSub (rows j).w (rows k).w)))
    (hfail : Q.le Q.zero (argmaxMargin sigmaO (rows j) (rows k))) :
    Reachable oStar ∧ Q.le (logit (rows k) oStar) (logit (rows j) oStar) := by
  have hlen : (rows j).w.length = (rows k).w.length := by rw [hdim j, hdim k]
  have heq : Q.eqv (Q.sub (logit (rows j) oStar) (logit (rows k) oStar))
                   (argmaxMargin sigmaO (rows j) (rows k)) :=
    Q.eqv_trans (logit_sub_eqv (rows j) (rows k) oStar hlen)
      (Q.add_eqv_add hatt (Q.eqv_refl _))
  refine ⟨hreach, Q.le_iff_sub_nonneg.mpr (Q.le_of_eqv_right (Q.eqv_symm heq) hfail)⟩

/-- Band 6 Exact Necessary & Sufficient Equivalence when `sigma_O` is attained
    along every competitor direction `w_j - w_k`. -/
theorem greedy_argmax_iff_when_attained
    {ι : Type} (rows : ι → LinearHeadRow) (k : ι) (dModel : Nat)
    (hdim : ∀ i, (rows i).w.length = dModel)
    (Reachable : List Q → Prop) (sigmaO : List Q → Q)
    (hsup : IsSupportUpperBound Reachable sigmaO)
    (hatt : ∀ j, j ≠ k → AttainsSupport Reachable sigmaO (vecSub (rows j).w (rows k).w)) :
    (∀ o', Reachable o' → ∀ j, j ≠ k → Q.lt (logit (rows j) o') (logit (rows k) o')) ↔
    (∀ j, j ≠ k → Q.lt (argmaxMargin sigmaO (rows j) (rows k)) Q.zero) := by
  constructor
  · intro hunique j hjk
    by_cases hlt : Q.lt (argmaxMargin sigmaO (rows j) (rows k)) Q.zero
    · exact hlt
    · have hge : Q.le Q.zero (argmaxMargin sigmaO (rows j) (rows k)) := Q.le_of_not_lt hlt
      rcases hatt j hjk with ⟨oStar, hreach, hoStar⟩
      have hnec := greedy_argmax_necessary rows k j dModel hdim Reachable sigmaO oStar hreach hoStar hge
      exact absurd (hunique oStar hnec.1 j hjk) (Q.not_lt_of_le hnec.2)
  · exact greedy_argmax_sufficient rows k dModel hdim Reachable sigmaO hsup

-- ============================================================================
-- Section 5: Sharp Softmax Logit-Perturbation Bound (`tanh(Delta/4)` over `Q`)
-- ============================================================================

/-- Exact integer core of the Dobrushin / softmax ratio contraction inequality:
    If `0 <= p, p', q, q'`, `0 < p + p'`, `0 < s <= r`, and
    `s^2 * q * p' <= r^2 * p * q'`, then
    `(r + s) * (q * p' - p * q') <= (r - s) * (p + p') * (q + q')`. -/
theorem dobrushin_int_core
    (p p' q q' r s : Int)
    (hp : 0 ≤ p) (hp' : 0 ≤ p') (hq : 0 ≤ q) (hq' : 0 ≤ q')
    (hpp : 0 < p + p') (hs : 0 < s) (hrs : s ≤ r)
    (hratio : s * s * q * p' ≤ r * r * p * q') :
    (r + s) * (q * p' - p * q') ≤ (r - s) * (p + p') * (q + q') := by
  have hr : 0 < r := Int.lt_of_lt_of_le hs hrs
  have hweight_pos : 0 < r * r * p + s * s * p' := by
    have hrr : 0 < r * r := Int.mul_pos hr hr
    have hss : 0 < s * s := Int.mul_pos hs hs
    by_cases hp0 : 0 < p
    · have h1 : 0 < r * r * p := Int.mul_pos hrr hp0
      have h2 : 0 ≤ s * s * p' := Int.mul_nonneg (Int.le_of_lt hss) hp'
      omega
    · have hp'0 : 0 < p' := by omega
      have h1 : 0 ≤ r * r * p := Int.mul_nonneg (Int.le_of_lt hrr) hp
      have h2 : 0 < s * s * p' := Int.mul_pos hss hp'0
      omega
  -- Identity 1:
  -- `(q*p' - p*q')*(r^2*p + s^2*p') = (p + p')*(s^2*q*p' - r^2*p*q') + (r^2 - s^2)*p*p'*(q + q')`
  have hid1 : (q * p' - p * q') * (r * r * p + s * s * p') =
      (p + p') * (s * s * q * p' - r * r * p * q') + (r * r - s * s) * p * p' * (q + q') := by
    grind
  -- Identity 2 (sum-of-squares):
  -- `(p + p') * (r^2 * p + s^2 * p') = (r + s)^2 * p * p' + (r * p - s * p')^2`
  have hid2 : (p + p') * (r * r * p + s * s * p') =
      (r + s) * (r + s) * p * p' + (r * p - s * p') * (r * p - s * p') := by
    grind
  -- Step 1: Drop the non-positive `(p + p')*(s^2*q*p' - r^2*p*q')` term
  have hterm_le : (p + p') * (s * s * q * p' - r * r * p * q') ≤ 0 := by
    have hpos_neg : 0 ≤ (p + p') * (r * r * p * q' - s * s * q * p') :=
      Int.mul_nonneg (Int.le_of_lt hpp) (by omega)
    rw [Int.mul_sub] at hpos_neg ⊢
    omega
  have hstep1 : (q * p' - p * q') * (r * r * p + s * s * p') ≤
      (r * r - s * s) * p * p' * (q + q') := by
    rw [hid1]; omega
  -- Step 2: Multiply by `(r + s) > 0`
  have hrs_pos : 0 < r + s := by omega
  have hstep2 : (r + s) * ((q * p' - p * q') * (r * r * p + s * s * p')) ≤
      (r + s) * ((r * r - s * s) * p * p' * (q + q')) :=
    Int.mul_le_mul_of_nonneg_left hstep1 (Int.le_of_lt hrs_pos)
  have hrhs_eq : (r + s) * ((r * r - s * s) * p * p' * (q + q')) =
      (r - s) * (q + q') * ((r + s) * (r + s) * p * p') := by
    grind
  -- Step 3: Bound `(r + s)^2 * p * p' <= (p + p') * (r^2 * p + s^2 * p')` via SOS Identity 2
  have hsos : (r + s) * (r + s) * p * p' ≤ (p + p') * (r * r * p + s * s * p') := by
    have hsq := int_sq_nonneg (r * p - s * p')
    rw [hid2]; omega
  have hfac_nn : 0 ≤ (r - s) * (q + q') := Int.mul_nonneg (by omega) (by omega)
  have hstep3 : (r - s) * (q + q') * ((r + s) * (r + s) * p * p') ≤
      (r - s) * (q + q') * ((p + p') * (r * r * p + s * s * p')) :=
    Int.mul_le_mul_of_nonneg_left hsos hfac_nn
  have hcomb : ((r + s) * (q * p' - p * q')) * (r * r * p + s * s * p') ≤
      ((r - s) * (p + p') * (q + q')) * (r * r * p + s * s * p') := by
    have hl : ((r + s) * (q * p' - p * q')) * (r * r * p + s * s * p') =
              (r + s) * ((q * p' - p * q') * (r * r * p + s * s * p')) := by ac_rfl
    have hr' : ((r - s) * (p + p') * (q + q')) * (r * r * p + s * s * p') =
               (r - s) * (q + q') * ((p + p') * (r * r * p + s * s * p')) := by ac_rfl
    rw [hl, hr']
    exact Int.le_trans hstep2 (by rw [hrhs_eq]; exact hstep3)
  exact int_le_of_mul_le_mul_pos_right hweight_pos hcomb

/-- Exact rational Dobrushin contraction constant `(R - 1) / (R + 1) = tanh(Delta/4)`
    for `1 <= R`. -/
theorem R_add_one_pos {R : Q} (hR : Q.le Q.one R) : Q.lt Q.zero (Q.add R Q.one) := by
  have h1 : Q.lt Q.zero Q.one := by unfold Q.lt Q.zero Q.one; decide
  exact Q.add_pos_right (Q.le_trans (Q.le_of_lt h1) hR) h1

def tanhQuarterOfRatio (R : Q) (hR : Q.le Q.one R) : Q :=
  Q.divPos (Q.sub R Q.one) (Q.add R Q.one) (R_add_one_pos hR)

/-- Exact subset-mass Dobrushin inequality over `Q`:
    If `P_A, P_B, Q_A, Q_B >= 0`, `P_A + P_B = 1`, `Q_A + Q_B = 1`, `1 <= R`,
    and `Q_A * P_B <= R^2 * P_A * Q_B`, then `Q_A - P_A <= (R - 1) / (R + 1)`. -/
theorem dobrushin_subset_bound
    (P_A P_B Q_A Q_B R : Q)
    (hPA : Q.le Q.zero P_A) (hPB : Q.le Q.zero P_B)
    (hQA : Q.le Q.zero Q_A) (hQB : Q.le Q.zero Q_B)
    (hPsum : Q.eqv (Q.add P_A P_B) Q.one)
    (hQsum : Q.eqv (Q.add Q_A Q_B) Q.one)
    (hR : Q.le Q.one R)
    (hratio : Q.le (Q.mul Q_A P_B) (Q.mul (Q.mul R R) (Q.mul P_A Q_B))) :
    Q.le (Q.sub Q_A P_A) (tanhQuarterOfRatio R hR) := by
  have hPAn : 0 ≤ P_A.num := Q.num_nonneg_of_le_zero hPA
  have hPBn : 0 ≤ P_B.num := Q.num_nonneg_of_le_zero hPB
  have hQAn : 0 ≤ Q_A.num := Q.num_nonneg_of_le_zero hQA
  have hQBn : 0 ≤ Q_B.num := Q.num_nonneg_of_le_zero hQB
  have hRle : R.den ≤ R.num := by
    unfold Q.le Q.one at hR; dsimp only at hR; omega
  let p  := P_A.num * P_B.den
  let p' := P_B.num * P_A.den
  let q  := Q_A.num * Q_B.den
  let q' := Q_B.num * Q_A.den
  have hp  : 0 ≤ p  := Int.mul_nonneg hPAn (Int.le_of_lt P_B.den_pos)
  have hp' : 0 ≤ p' := Int.mul_nonneg hPBn (Int.le_of_lt P_A.den_pos)
  have hq  : 0 ≤ q  := Int.mul_nonneg hQAn (Int.le_of_lt Q_B.den_pos)
  have hq' : 0 ≤ q' := Int.mul_nonneg hQBn (Int.le_of_lt Q_A.den_pos)
  have hpp_eq : p + p' = P_A.den * P_B.den := by
    unfold Q.eqv Q.add Q.one at hPsum; dsimp only at hPsum; omega
  have hqq_eq : q + q' = Q_A.den * Q_B.den := by
    unfold Q.eqv Q.add Q.one at hQsum; dsimp only at hQsum; omega
  have hpp_pos : 0 < p + p' := by rw [hpp_eq]; exact Int.mul_pos P_A.den_pos P_B.den_pos
  have hratio_int : R.den * R.den * q * p' ≤ R.num * R.num * p * q' := by
    unfold Q.le Q.mul at hratio
    dsimp only at hratio
    have hl : R.den * R.den * q * p' =
              Q_A.num * P_B.num * (R.den * R.den * (P_A.den * Q_B.den)) := by
      dsimp only [q, p']; ac_rfl
    have hr : R.num * R.num * p * q' =
              R.num * R.num * (P_A.num * Q_B.num) * (Q_A.den * P_B.den) := by
      dsimp only [p, q']; ac_rfl
    rw [hl, hr]
    exact hratio
  have hcore := dobrushin_int_core p p' q q' R.num R.den hp hp' hq hq' hpp_pos R.den_pos hRle hratio_int
  have hdiff_fac : q * p' - p * q' = (Q_A.num * P_A.den - P_A.num * Q_A.den) * (P_B.den * Q_B.den) := by
    have h1 : q * p' - p * q' = q * (p + p') - p * (q + q') := by grind
    rw [h1, hpp_eq, hqq_eq]
    dsimp only [p, q]
    grind
  have hprod_fac : (p + p') * (q + q') = (P_A.den * Q_A.den) * (P_B.den * Q_B.den) := by
    rw [hpp_eq, hqq_eq]; ac_rfl
  have hcancel : (R.num + R.den) * (Q_A.num * P_A.den - P_A.num * Q_A.den) ≤
                 (R.num - R.den) * (P_A.den * Q_A.den) := by
    have hc1 : ((R.num + R.den) * (Q_A.num * P_A.den - P_A.num * Q_A.den)) * (P_B.den * Q_B.den) ≤
               ((R.num - R.den) * (P_A.den * Q_A.den)) * (P_B.den * Q_B.den) := by
      rw [Int.mul_assoc (R.num + R.den) _ (P_B.den * Q_B.den), ← hdiff_fac,
          Int.mul_assoc (R.num - R.den) (P_A.den * Q_A.den) (P_B.den * Q_B.den), ← hprod_fac,
          ← Int.mul_assoc (R.num - R.den) (p + p') (q + q')]
      exact hcore
    exact int_le_of_mul_le_mul_pos_right (Int.mul_pos P_B.den_pos Q_B.den_pos) hc1
  unfold tanhQuarterOfRatio Q.divPos Q.le Q.sub Q.add Q.one
  dsimp only
  have hl : (Q_A.num * P_A.den - P_A.num * Q_A.den) * (R.den * 1 * (R.num * 1 + 1 * R.den)) =
            ((R.num + R.den) * (Q_A.num * P_A.den - P_A.num * Q_A.den)) * R.den := by grind
  have hr : (R.num * 1 - 1 * R.den) * (R.den * 1) * (Q_A.den * P_A.den) =
            ((R.num - R.den) * (P_A.den * Q_A.den)) * R.den := by grind
  rw [hl, hr]
  exact int_mul_le_mul_of_nonneg_right hcancel (Int.le_of_lt R.den_pos)

attribute [irreducible] Q.add Q.sub Q.mul Q.neg Q.divPos Q.eqv Q.le Q.lt Q.abs

structure SoftmaxEntry where
  p : Q
  q : Q
  v : Q

def posEntryPred (x : SoftmaxEntry) : Bool := Q.leDec x.p x.q

def ValidSoftmaxDist (xs : List SoftmaxEntry) : Prop :=
  (∀ x, x ∈ xs → Q.le Q.zero x.p ∧ Q.le Q.zero x.q) ∧
  Q.eqv (Q.sumList (xs.map (fun x => x.p))) Q.one ∧
  Q.eqv (Q.sumList (xs.map (fun x => x.q))) Q.one

def PairwiseRatioBounded (R : Q) (xs : List SoftmaxEntry) : Prop :=
  ∀ x, x ∈ xs → ∀ y, y ∈ xs →
    Q.le (Q.mul x.q y.p) (Q.mul (Q.mul R R) (Q.mul x.p y.q))

/-- Equivalence helper: centered 2-sided multiplicative ratio bounds
    `c * p_t <= R * q_t` and `q_t <= c * R * p_t` (for `c > 0, R >= 1`) imply
    the pairwise odds-ratio condition `q_t * p_s <= R^2 * p_t * q_s`. -/
theorem pairwise_ratio_from_centered_bounds
    (R c : Q) (xs : List SoftmaxEntry)
    (hc : Q.lt Q.zero c) (hR : Q.le Q.one R)
    (hbounds : ∀ x, x ∈ xs →
      Q.le Q.zero x.p ∧ Q.le Q.zero x.q ∧
      Q.le (Q.mul c x.p) (Q.mul R x.q) ∧
      Q.le x.q (Q.mul (Q.mul c R) x.p)) :
    PairwiseRatioBounded R xs := by
  intro x hx y hy
  have hxB := hbounds x hx
  have hyB := hbounds y hy
  have hR_nn : Q.le Q.zero R := Q.le_trans Q.zero_le_one hR
  have h1 : Q.le (Q.mul x.q (Q.mul c y.p)) (Q.mul (Q.mul (Q.mul c R) x.p) (Q.mul c y.p)) :=
    Q.mul_le_mul_of_nonneg_right (Q.le_of_eqv_left (Q.eqv_symm (Q.mul_zero_eqv c))
      (Q.mul_le_mul_of_nonneg_left (Q.le_of_lt hc) hyB.1)) hxB.2.2.2
  have hcRxp_nn : Q.le Q.zero (Q.mul (Q.mul c R) x.p) := by
    have hcR_nn : Q.le Q.zero (Q.mul c R) :=
      Q.le_of_eqv_left (Q.eqv_symm (Q.mul_zero_eqv c)) (Q.mul_le_mul_of_nonneg_left (Q.le_of_lt hc) hR_nn)
    exact Q.le_of_eqv_left (Q.eqv_symm (Q.mul_zero_eqv (Q.mul c R)))
      (Q.mul_le_mul_of_nonneg_left hcR_nn hxB.1)
  have h2 : Q.le (Q.mul (Q.mul (Q.mul c R) x.p) (Q.mul c y.p))
                 (Q.mul (Q.mul (Q.mul c R) x.p) (Q.mul R y.q)) :=
    Q.mul_le_mul_of_nonneg_left hcRxp_nn hyB.2.2.1
  have h12 := Q.le_trans h1 h2
  exact Q.le_of_mul_pos_left hc
    (Q.le_of_eqv_left (Q.mul_left_swap_eqv c x.q y.p)
      (Q.le_of_eqv_right (Q.mul_four_reassoc_eqv c R x.p y.q) h12))

private theorem sum_cross_mul_le {α β : Type} (f1 f2 : α → Q) (g1 g2 : β → Q) (c : Q)
    (xs : List α) (ys : List β)
    (h : ∀ x, x ∈ xs → ∀ y, y ∈ ys → Q.le (Q.mul (f1 x) (g1 y)) (Q.mul c (Q.mul (f2 x) (g2 y)))) :
    Q.le (Q.mul (Q.sumList (xs.map f1)) (Q.sumList (ys.map g1)))
         (Q.mul c (Q.mul (Q.sumList (xs.map f2)) (Q.sumList (ys.map g2)))) := by
  induction xs with
  | nil =>
    simp only [List.map, Q.sumList]
    have hl := Q.zero_mul_eqv (Q.sumList (ys.map g1))
    have hr := Q.eqv_trans (Q.mul_eqv_mul (Q.eqv_refl c) (Q.zero_mul_eqv (Q.sumList (ys.map g2)))) (Q.mul_zero_eqv c)
    exact Q.le_of_eqv (Q.eqv_trans hl (Q.eqv_symm hr))
  | cons x xs ih =>
    simp only [List.map, Q.sumList]
    have hhead : Q.le (Q.mul (f1 x) (Q.sumList (ys.map g1)))
                      (Q.mul c (Q.mul (f2 x) (Q.sumList (ys.map g2)))) := by
      have hy : ∀ (zs : List β), (∀ y, y ∈ zs → Q.le (Q.mul (f1 x) (g1 y)) (Q.mul c (Q.mul (f2 x) (g2 y)))) →
          Q.le (Q.mul (f1 x) (Q.sumList (zs.map g1)))
               (Q.mul c (Q.mul (f2 x) (Q.sumList (zs.map g2)))) := by
        intro zs
        induction zs with
        | nil =>
          intro _
          simp only [List.map, Q.sumList]
          have e1 := Q.mul_zero_eqv (f1 x)
          have e2 := Q.eqv_trans (Q.mul_eqv_mul (Q.eqv_refl c) (Q.mul_zero_eqv (f2 x))) (Q.mul_zero_eqv c)
          exact Q.le_of_eqv (Q.eqv_trans e1 (Q.eqv_symm e2))
        | cons y zs ihy =>
          intro hz
          simp only [List.map, Q.sumList]
          have hy1 := hz y (by simp)
          have hys := ihy (fun w hw => hz w (by simp [hw]))
          have hsum := Q.add_le_add hy1 hys
          have hl := Q.mul_add_eqv (f1 x) (g1 y) (Q.sumList (zs.map g1))
          have hr := Q.eqv_trans
            (Q.mul_eqv_mul (Q.eqv_refl c) (Q.mul_add_eqv (f2 x) (g2 y) (Q.sumList (zs.map g2))))
            (Q.mul_add_eqv c (Q.mul (f2 x) (g2 y)) (Q.mul (f2 x) (Q.sumList (zs.map g2))))
          exact Q.le_of_eqv_left hl (Q.le_of_eqv_right (Q.eqv_symm hr) hsum)
      exact hy ys (fun y hy' => h x (by simp) y hy')
    have htail := ih (fun x' hx' y hy' => h x' (by simp [hx']) y hy')
    have hsum := Q.add_le_add hhead htail
    have hl := Q.add_mul_eqv (f1 x) (Q.sumList (xs.map f1)) (Q.sumList (ys.map g1))
    have hr := Q.eqv_trans
      (Q.mul_eqv_mul (Q.eqv_refl c) (Q.add_mul_eqv (f2 x) (Q.sumList (xs.map f2)) (Q.sumList (ys.map g2))))
      (Q.mul_add_eqv c (Q.mul (f2 x) (Q.sumList (ys.map g2))) (Q.mul (Q.sumList (xs.map f2)) (Q.sumList (ys.map g2))))
    exact Q.le_of_eqv_left hl (Q.le_of_eqv_right (Q.eqv_symm hr) hsum)

/-- Band 5 Softmax Total-Variation Contraction Theorem (`tanh(Delta/4)`):
    Partitioning tokens into `A = {t : p_t <= q_t}` and `B = {t : q_t < p_t}`,
    `Q(A) - P(A) <= (R - 1) / (R + 1)`. -/
theorem softmax_tv_bound
    (R : Q) (xs : List SoftmaxEntry)
    (hR : Q.le Q.one R)
    (hdist : ValidSoftmaxDist xs)
    (hratio : PairwiseRatioBounded R xs) :
    let posSet := xs.filter posEntryPred
    Q.le (Q.sub (Q.sumList (posSet.map (fun x => x.q)))
                (Q.sumList (posSet.map (fun x => x.p))))
         (tanhQuarterOfRatio R hR) := by
  dsimp only
  have hPA : Q.le Q.zero (Q.sumList ((xs.filter posEntryPred).map (fun x => x.p))) :=
    Q.sumList_map_nonneg (fun x => x.p) (xs.filter posEntryPred)
      (fun x hx => (hdist.1 x (List.mem_filter.mp hx).1).1)
  have hPB : Q.le Q.zero (Q.sumList ((xs.filter (fun x => !posEntryPred x)).map (fun x => x.p))) :=
    Q.sumList_map_nonneg (fun x => x.p) (xs.filter (fun x => !posEntryPred x))
      (fun x hx => (hdist.1 x (List.mem_filter.mp hx).1).1)
  have hQA : Q.le Q.zero (Q.sumList ((xs.filter posEntryPred).map (fun x => x.q))) :=
    Q.sumList_map_nonneg (fun x => x.q) (xs.filter posEntryPred)
      (fun x hx => (hdist.1 x (List.mem_filter.mp hx).1).2)
  have hQB : Q.le Q.zero (Q.sumList ((xs.filter (fun x => !posEntryPred x)).map (fun x => x.q))) :=
    Q.sumList_map_nonneg (fun x => x.q) (xs.filter (fun x => !posEntryPred x))
      (fun x hx => (hdist.1 x (List.mem_filter.mp hx).1).2)
  have hPsum : Q.eqv
      (Q.add (Q.sumList ((xs.filter posEntryPred).map (fun x => x.p)))
             (Q.sumList ((xs.filter (fun x => !posEntryPred x)).map (fun x => x.p)))) Q.one :=
    Q.eqv_trans (Q.eqv_symm (Q.sumList_filter_partition posEntryPred (fun x => x.p) xs)) hdist.2.1
  have hQsum : Q.eqv
      (Q.add (Q.sumList ((xs.filter posEntryPred).map (fun x => x.q)))
             (Q.sumList ((xs.filter (fun x => !posEntryPred x)).map (fun x => x.q)))) Q.one :=
    Q.eqv_trans (Q.eqv_symm (Q.sumList_filter_partition posEntryPred (fun x => x.q) xs)) hdist.2.2
  have hcross : Q.le
      (Q.mul (Q.sumList ((xs.filter posEntryPred).map (fun x => x.q)))
             (Q.sumList ((xs.filter (fun x => !posEntryPred x)).map (fun x => x.p))))
      (Q.mul (Q.mul R R)
             (Q.mul (Q.sumList ((xs.filter posEntryPred).map (fun x => x.p)))
                    (Q.sumList ((xs.filter (fun x => !posEntryPred x)).map (fun x => x.q))))) :=
    sum_cross_mul_le (fun x => x.q) (fun x => x.p) (fun y => y.p) (fun y => y.q) (Q.mul R R)
      (xs.filter posEntryPred) (xs.filter (fun x => !posEntryPred x))
      (fun x hx y hy => hratio x (List.mem_filter.mp hx).1 y (List.mem_filter.mp hy).1)
  exact dobrushin_subset_bound
    (Q.sumList ((xs.filter posEntryPred).map (fun x => x.p)))
    (Q.sumList ((xs.filter (fun x => !posEntryPred x)).map (fun x => x.p)))
    (Q.sumList ((xs.filter posEntryPred).map (fun x => x.q)))
    (Q.sumList ((xs.filter (fun x => !posEntryPred x)).map (fun x => x.q)))
    R hPA hPB hQA hQB hPsum hQsum hR hcross

private theorem softmax_partition_expectation_bound
    (vMin vMax tvBound : Q) (A B : List SoftmaxEntry)
    (hD : Q.le vMin vMax)
    (hPsum : Q.eqv (Q.add (Q.sumList (A.map (fun x => x.p))) (Q.sumList (B.map (fun x => x.p)))) Q.one)
    (hQsum : Q.eqv (Q.add (Q.sumList (A.map (fun x => x.q))) (Q.sumList (B.map (fun x => x.q)))) Q.one)
    (htv_le : Q.le (Q.sub (Q.sumList (A.map (fun x => x.q))) (Q.sumList (A.map (fun x => x.p)))) tvBound)
    (hA_nn : ∀ x, x ∈ A → Q.le Q.zero (Q.sub x.q x.p))
    (hB_np : ∀ x, x ∈ B → Q.le (Q.sub x.q x.p) Q.zero)
    (hvA : ∀ x, x ∈ A → Q.le vMin x.v ∧ Q.le x.v vMax)
    (hvB : ∀ x, x ∈ B → Q.le vMin x.v ∧ Q.le x.v vMax) :
    Q.le (Q.neg (Q.mul (Q.sub vMax vMin) tvBound))
         (Q.add (Q.sumList (A.map (fun x => Q.mul (Q.sub x.q x.p) x.v)))
                (Q.sumList (B.map (fun x => Q.mul (Q.sub x.q x.p) x.v)))) ∧
    Q.le (Q.add (Q.sumList (A.map (fun x => Q.mul (Q.sub x.q x.p) x.v)))
                (Q.sumList (B.map (fun x => Q.mul (Q.sub x.q x.p) x.v))))
         (Q.mul (Q.sub vMax vMin) tvBound) := by
  let tv := Q.sub (Q.sumList (A.map (fun x => x.q))) (Q.sumList (A.map (fun x => x.p)))
  have hD_nn : Q.le Q.zero (Q.sub vMax vMin) := Q.le_iff_sub_nonneg.mp hD
  have hbal : Q.eqv
      (Q.sub (Q.sumList (B.map (fun x => x.q))) (Q.sumList (B.map (fun x => x.p))))
      (Q.neg tv) :=
    Q.sub_balance_neg_eqv (Q.eqv_trans hQsum (Q.eqv_symm hPsum))
  have hsumA_eq : Q.eqv (Q.sumList (A.map (fun x => Q.sub x.q x.p))) tv :=
    Q.sumList_map_sub (fun x => x.q) (fun x => x.p) A
  have hsumB_eq : Q.eqv (Q.sumList (B.map (fun x => Q.sub x.q x.p))) (Q.neg tv) :=
    Q.eqv_trans (Q.sumList_map_sub (fun x => x.q) (fun x => x.p) B) hbal
  have hhi_A : Q.le (Q.sumList (A.map (fun x => Q.mul (Q.sub x.q x.p) x.v))) (Q.mul tv vMax) := by
    have h1 := Q.sumList_map_le
      (fun x => Q.mul (Q.sub x.q x.p) x.v)
      (fun x => Q.mul (Q.sub x.q x.p) vMax) A
      (fun x hx => Q.mul_le_mul_of_nonneg_left (hA_nn x hx) (hvA x hx).2)
    have h2 := Q.eqv_trans (Q.sumList_map_mul_right vMax (fun x => Q.sub x.q x.p) A)
      (Q.mul_eqv_mul hsumA_eq (Q.eqv_refl vMax))
    exact Q.le_of_eqv_right h2 h1
  have hhi_B : Q.le (Q.sumList (B.map (fun x => Q.mul (Q.sub x.q x.p) x.v)))
      (Q.mul (Q.neg tv) vMin) := by
    have h1 := Q.sumList_map_le
      (fun x => Q.mul (Q.sub x.q x.p) x.v)
      (fun x => Q.mul (Q.sub x.q x.p) vMin) B
      (fun x hx => Q.mul_nonpos_rev (hB_np x hx) (hvB x hx).1)
    have h2 := Q.eqv_trans (Q.sumList_map_mul_right vMin (fun x => Q.sub x.q x.p) B)
      (Q.mul_eqv_mul hsumB_eq (Q.eqv_refl vMin))
    exact Q.le_of_eqv_right h2 h1
  have hlo_A : Q.le (Q.mul tv vMin)
      (Q.sumList (A.map (fun x => Q.mul (Q.sub x.q x.p) x.v))) := by
    have h1 := Q.sumList_map_le
      (fun x => Q.mul (Q.sub x.q x.p) vMin)
      (fun x => Q.mul (Q.sub x.q x.p) x.v) A
      (fun x hx => Q.mul_le_mul_of_nonneg_left (hA_nn x hx) (hvA x hx).1)
    have h2 := Q.eqv_trans (Q.sumList_map_mul_right vMin (fun x => Q.sub x.q x.p) A)
      (Q.mul_eqv_mul hsumA_eq (Q.eqv_refl vMin))
    exact Q.le_of_eqv_left (Q.eqv_symm h2) h1
  have hlo_B : Q.le (Q.mul (Q.neg tv) vMax)
      (Q.sumList (B.map (fun x => Q.mul (Q.sub x.q x.p) x.v))) := by
    have h1 := Q.sumList_map_le
      (fun x => Q.mul (Q.sub x.q x.p) vMax)
      (fun x => Q.mul (Q.sub x.q x.p) x.v) B
      (fun x hx => Q.mul_nonpos_rev (hB_np x hx) (hvB x hx).2)
    have h2 := Q.eqv_trans (Q.sumList_map_mul_right vMax (fun x => Q.sub x.q x.p) B)
      (Q.mul_eqv_mul hsumB_eq (Q.eqv_refl vMax))
    exact Q.le_of_eqv_left (Q.eqv_symm h2) h1
  constructor
  · exact Q.le_trans
      (Q.neg_le_neg (Q.mul_le_mul_of_nonneg_left hD_nn htv_le))
      (Q.le_of_eqv_left (Q.neg_sub_mul_eqv tv vMax vMin) (Q.add_le_add hlo_A hlo_B))
  · exact Q.le_trans
      (Q.le_of_eqv_right (Q.add_neg_mul_eqv tv vMax vMin) (Q.add_le_add hhi_A hhi_B))
      (Q.mul_le_mul_of_nonneg_left hD_nn htv_le)

/-- Band 5 Sharp Softmax Logit-Perturbation Bound (`tanh(Delta/4)`):
    For any probability distributions `(p_t)` and `(q_t)` with pairwise odds-ratio
    bound `q_t * p_s <= R^2 * p_t * q_s` (`1 <= R`) and values `v_t in [vMin, vMax]`,
    `|sum_t q_t v_t - sum_t p_t v_t| <= (vMax - vMin) * ((R - 1) / (R + 1))`. -/
theorem softmax_perturbation_bound
    (R vMin vMax : Q) (xs : List SoftmaxEntry)
    (hR : Q.le Q.one R)
    (hD : Q.le vMin vMax)
    (hdist : ValidSoftmaxDist xs)
    (hratio : PairwiseRatioBounded R xs)
    (hv : ∀ x, x ∈ xs → Q.le vMin x.v ∧ Q.le x.v vMax) :
    Q.le (Q.abs (Q.sub (Q.sumList (xs.map (fun x => Q.mul x.q x.v)))
                       (Q.sumList (xs.map (fun x => Q.mul x.p x.v)))))
         (Q.mul (Q.sub vMax vMin) (tanhQuarterOfRatio R hR)) := by
  have hPsum : Q.eqv
      (Q.add (Q.sumList ((xs.filter posEntryPred).map (fun x => x.p)))
             (Q.sumList ((xs.filter (fun x => !posEntryPred x)).map (fun x => x.p)))) Q.one :=
    Q.eqv_trans (Q.eqv_symm (Q.sumList_filter_partition posEntryPred (fun x => x.p) xs)) hdist.2.1
  have hQsum : Q.eqv
      (Q.add (Q.sumList ((xs.filter posEntryPred).map (fun x => x.q)))
             (Q.sumList ((xs.filter (fun x => !posEntryPred x)).map (fun x => x.q)))) Q.one :=
    Q.eqv_trans (Q.eqv_symm (Q.sumList_filter_partition posEntryPred (fun x => x.q) xs)) hdist.2.2
  have htv_le := softmax_tv_bound R xs hR hdist hratio
  have hA_nn : ∀ x, x ∈ xs.filter posEntryPred → Q.le Q.zero (Q.sub x.q x.p) := by
    intro x hx
    exact Q.le_iff_sub_nonneg.mp (Q.leDec_eq_true.mp (List.mem_filter.mp hx).2)
  have hB_np : ∀ x, x ∈ xs.filter (fun x => !posEntryPred x) → Q.le (Q.sub x.q x.p) Q.zero := by
    intro x hx
    have hp : (!posEntryPred x) = true := (List.mem_filter.mp hx).2
    have hfalse : posEntryPred x = false := by cases hpx : posEntryPred x <;> simp_all
    have hnl : ¬ Q.le x.p x.q := by
      intro hl
      have ht : posEntryPred x = true := Q.leDec_eq_true.mpr hl
      rw [hfalse] at ht; cases ht
    exact Q.le_iff_sub_nonpos.mp (Q.le_of_not_le hnl)
  have hbounds := softmax_partition_expectation_bound vMin vMax (tanhQuarterOfRatio R hR)
    (xs.filter posEntryPred) (xs.filter (fun x => !posEntryPred x))
    hD hPsum hQsum htv_le hA_nn hB_np
    (fun x hx => hv x (List.mem_filter.mp hx).1)
    (fun x hx => hv x (List.mem_filter.mp hx).1)
  have hdiff_split : Q.eqv
      (Q.sub (Q.sumList (xs.map (fun x => Q.mul x.q x.v)))
             (Q.sumList (xs.map (fun x => Q.mul x.p x.v))))
      (Q.add (Q.sumList ((xs.filter posEntryPred).map (fun x => Q.mul (Q.sub x.q x.p) x.v)))
             (Q.sumList ((xs.filter (fun x => !posEntryPred x)).map (fun x => Q.mul (Q.sub x.q x.p) x.v)))) := by
    have m1 := Q.eqv_symm (Q.sumList_map_sub (fun x => Q.mul x.q x.v) (fun x => Q.mul x.p x.v) xs)
    have m2 := Q.sumList_map_eqv
      (fun x => Q.sub (Q.mul x.q x.v) (Q.mul x.p x.v))
      (fun x => Q.mul (Q.sub x.q x.p) x.v) xs
      (fun x _ => Q.eqv_symm (Q.sub_mul_eqv x.q x.p x.v))
    have m3 := Q.sumList_filter_partition posEntryPred (fun x => Q.mul (Q.sub x.q x.p) x.v) xs
    exact Q.eqv_trans m1 (Q.eqv_trans m2 m3)
  exact Q.abs_le_of_bounds
    (Q.le_of_eqv_right (Q.eqv_symm hdiff_split) hbounds.1)
    (Q.le_of_eqv_left hdiff_split hbounds.2)

/-- Band 5 Exact 2-Point Sharpness Witness:
    On `p = (1/(R+1), R/(R+1))`, `q = (R/(R+1), 1/(R+1))`, `v = (vMax, vMin)`,
    the pairwise odds-ratio bound holds and the expectation shift attains
    `(vMax - vMin) * ((R - 1) / (R + 1))` with EXACT equality. -/
theorem softmax_perturbation_sharp_two_point
    (R vMin vMax : Q) (hR : Q.le Q.one R) :
    let den := Q.add R Q.one
    let hden : Q.lt Q.zero den := R_add_one_pos hR
    let p1 := Q.divPos Q.one den hden
    let p2 := Q.divPos R den hden
    let xs : List SoftmaxEntry := [⟨p1, p2, vMax⟩, ⟨p2, p1, vMin⟩]
    ValidSoftmaxDist xs ∧
    PairwiseRatioBounded R xs ∧
    Q.eqv (Q.sub (Q.sumList (xs.map (fun x => Q.mul x.q x.v)))
                 (Q.sumList (xs.map (fun x => Q.mul x.p x.v))))
          (Q.mul (Q.sub vMax vMin) (tanhQuarterOfRatio R hR)) := by
  dsimp only
  let den := Q.add R Q.one
  have hden : Q.lt Q.zero den := R_add_one_pos hR
  let p1 := Q.divPos Q.one den hden
  let p2 := Q.divPos R den hden
  have hR_nn : Q.le Q.zero R := Q.le_trans Q.zero_le_one hR
  have h1_nn : Q.le Q.zero Q.one := Q.zero_le_one
  have hp1_nn : Q.le Q.zero p1 :=
    (Q.le_divPos_iff hden).mpr (Q.le_of_eqv_left (Q.zero_mul_eqv den) h1_nn)
  have hp2_nn : Q.le Q.zero p2 :=
    (Q.le_divPos_iff hden).mpr (Q.le_of_eqv_left (Q.zero_mul_eqv den) hR_nn)
  have hsum12 : Q.eqv (Q.add p1 p2) Q.one := by
    apply Q.eqv_of_mul_pos_right hden
    have e1 := Q.add_mul_eqv p1 p2 den
    have e2 := Q.add_eqv_add (Q.divPos_mul_eqv Q.one den hden) (Q.divPos_mul_eqv R den hden)
    exact Q.eqv_trans e1 (Q.eqv_trans e2 (Q.eqv_trans (Q.add_comm_eqv Q.one R) (Q.eqv_symm (Q.one_mul_eqv den))))
  have hp2_eq_Rp1 : Q.eqv p2 (Q.mul R p1) := by
    apply Q.eqv_of_mul_pos_right hden
    have h1 := Q.divPos_mul_eqv R den hden
    have h2 : Q.eqv (Q.mul (Q.mul R p1) den) R :=
      Q.eqv_trans (Q.mul_assoc_eqv R p1 den)
        (Q.eqv_trans (Q.mul_eqv_mul (Q.eqv_refl R) (Q.divPos_mul_eqv Q.one den hden)) (Q.mul_one_eqv R))
    exact Q.eqv_trans h1 (Q.eqv_symm h2)
  have hR2_ge_1 : Q.le Q.one (Q.mul R R) :=
    Q.le_trans hR (Q.le_of_eqv_left (Q.eqv_symm (Q.mul_one_eqv R)) (Q.mul_le_mul_of_nonneg_left hR_nn hR))
  have hp1p2_nn : Q.le Q.zero (Q.mul p1 p2) :=
    Q.le_of_eqv_left (Q.eqv_symm (Q.mul_zero_eqv p1)) (Q.mul_le_mul_of_nonneg_left hp1_nn hp2_nn)
  have hsub_p2_p1 : Q.eqv (Q.sub p2 p1) (tanhQuarterOfRatio R hR) := by
    apply Q.eqv_of_mul_pos_right hden
    have h1 : Q.eqv (Q.mul (Q.sub p2 p1) den) (Q.sub R Q.one) :=
      Q.eqv_trans (Q.sub_mul_eqv p2 p1 den)
        (Q.sub_eqv_sub (Q.divPos_mul_eqv R den hden) (Q.divPos_mul_eqv Q.one den hden))
    have h2 : Q.eqv (Q.mul (tanhQuarterOfRatio R hR) den) (Q.sub R Q.one) :=
      Q.divPos_mul_eqv (Q.sub R Q.one) den hden
    exact Q.eqv_trans h1 (Q.eqv_symm h2)
  refine ⟨⟨?_, ?_, ?_⟩, ?_, ?_⟩
  · intro x hx
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
    cases hx with
    | inl h => rw [h]; exact ⟨hp1_nn, hp2_nn⟩
    | inr h => rw [h]; exact ⟨hp2_nn, hp1_nn⟩
  · simp only [List.map, Q.sumList]
    exact Q.eqv_trans (Q.add_eqv_add (Q.eqv_refl p1) (Q.add_zero_eqv p2)) hsum12
  · simp only [List.map, Q.sumList]
    exact Q.eqv_trans (Q.add_eqv_add (Q.eqv_refl p2) (Q.add_zero_eqv p1))
      (Q.eqv_trans (Q.add_comm_eqv p2 p1) hsum12)
  · intro x hx y hy
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hx hy
    cases hx with
    | inl hx1 =>
      cases hy with
      | inl hy1 =>
        rw [hx1, hy1]; dsimp only
        exact Q.le_of_eqv_left (Q.eqv_trans (Q.mul_comm_eqv p2 p1) (Q.eqv_symm (Q.one_mul_eqv (Q.mul p1 p2))))
          (Q.mul_le_mul_of_nonneg_right hp1p2_nn hR2_ge_1)
      | inr hy2 =>
        rw [hx1, hy2]; dsimp only
        exact Q.le_of_eqv (Q.eqv_trans (Q.mul_eqv_mul hp2_eq_Rp1 hp2_eq_Rp1) (Q.mul_pair_sq_eqv R p1))
    | inr hx2 =>
      cases hy with
      | inl hy1 =>
        rw [hx2, hy1]; dsimp only
        have hp1_le_p2 : Q.le p1 p2 :=
          Q.le_of_eqv_right (Q.eqv_symm hp2_eq_Rp1)
            (Q.le_of_eqv_left (Q.eqv_symm (Q.one_mul_eqv p1)) (Q.mul_le_mul_of_nonneg_right hp1_nn hR))
        have hp11_le_p22 : Q.le (Q.mul p1 p1) (Q.mul p2 p2) :=
          Q.le_trans (Q.mul_le_mul_of_nonneg_left hp1_nn hp1_le_p2)
                     (Q.mul_le_mul_of_nonneg_right hp2_nn hp1_le_p2)
        have hp22_nn : Q.le Q.zero (Q.mul p2 p2) :=
          Q.le_of_eqv_left (Q.eqv_symm (Q.mul_zero_eqv p2)) (Q.mul_le_mul_of_nonneg_left hp2_nn hp2_nn)
        exact Q.le_trans hp11_le_p22
          (Q.le_of_eqv_left (Q.eqv_symm (Q.one_mul_eqv (Q.mul p2 p2)))
            (Q.mul_le_mul_of_nonneg_right hp22_nn hR2_ge_1))
      | inr hy2 =>
        rw [hx2, hy2]; dsimp only
        exact Q.le_of_eqv_left (Q.eqv_symm (Q.one_mul_eqv (Q.mul p1 p2)))
          (Q.le_of_eqv_right (Q.mul_eqv_mul (Q.eqv_refl (Q.mul R R)) (Q.mul_comm_eqv p1 p2))
            (Q.mul_le_mul_of_nonneg_right hp1p2_nn hR2_ge_1))
  · simp only [List.map, Q.sumList]
    have hq := Q.add_eqv_add (Q.eqv_refl (Q.mul p2 vMax)) (Q.add_zero_eqv (Q.mul p1 vMin))
    have hp := Q.add_eqv_add (Q.eqv_refl (Q.mul p1 vMax)) (Q.add_zero_eqv (Q.mul p2 vMin))
    have hsub1 := Q.sub_eqv_sub hq hp
    have hsub2 := Q.sub_add_sub_eqv (Q.mul p2 vMax) (Q.mul p1 vMin) (Q.mul p1 vMax) (Q.mul p2 vMin)
    have hfac1 := Q.eqv_symm (Q.sub_mul_eqv p2 p1 vMax)
    have hfac2 := Q.eqv_trans (Q.eqv_symm (Q.sub_mul_eqv p1 p2 vMin))
      (Q.eqv_trans (Q.mul_eqv_mul (Q.neg_sub_eqv p1 p2) (Q.eqv_refl vMin)) (Q.neg_mul_eqv (Q.sub p2 p1) vMin))
    have hcomb := Q.eqv_trans (Q.add_eqv_add hfac1 hfac2)
      (Q.eqv_trans (Q.eqv_symm (Q.sub_eqv_add_neg (Q.mul (Q.sub p2 p1) vMax) (Q.mul (Q.sub p2 p1) vMin)))
        (Q.eqv_trans (Q.eqv_symm (Q.mul_sub_eqv (Q.sub p2 p1) vMax vMin))
          (Q.eqv_trans (Q.mul_comm_eqv (Q.sub p2 p1) (Q.sub vMax vMin))
            (Q.mul_eqv_mul (Q.eqv_refl (Q.sub vMax vMin)) hsub_p2_p1))))
    exact Q.eqv_trans hsub1 (Q.eqv_trans hsub2 hcomb)

-- ============================================================================
-- Section 6: Subspace-Split IR + Orthogonal Key Envelope & Anytime Monotonicity
-- ============================================================================

/-- Subspace-Split IR + Orthogonal Key Envelope Soundness:
    For orthogonal decomposition `Q = Q_IR + Q_perp`, `K = mu + Delta_IR + Delta_perp`
    with `<Q_perp, mu> = 0`, `<Q_IR, Delta_perp> = 0`, `<Q_perp, Delta_IR> = 0`,
    if `|<Q_IR, Delta_IR>| <= B_IR` and `|<Q_perp, Delta_perp>| <= B_perp`, then
    `<Q_IR, mu> - (B_IR + B_perp) <= <Q, K> <= <Q_IR, mu> + (B_IR + B_perp)`. -/
theorem subspace_split_ir_envelope_soundness
    (d : Nat) (qIR qPerp mu deltaIR deltaPerp : List Q) (bIR bPerp : Q)
    (hqIR : qIR.length = d) (hqPerp : qPerp.length = d)
    (hmu : mu.length = d) (hdIR : deltaIR.length = d) (hdPerp : deltaPerp.length = d)
    (horth_mu : Q.eqv (dotQ qPerp mu) Q.zero)
    (horth_1  : Q.eqv (dotQ qIR deltaPerp) Q.zero)
    (horth_2  : Q.eqv (dotQ qPerp deltaIR) Q.zero)
    (hbIR   : Q.le (Q.abs (dotQ qIR deltaIR)) bIR)
    (hbPerp : Q.le (Q.abs (dotQ qPerp deltaPerp)) bPerp) :
    let qVec := vecAdd qIR qPerp
    let kVec := vecAdd mu (vecAdd deltaIR deltaPerp)
    Q.le (Q.sub (dotQ qIR mu) (Q.add bIR bPerp)) (dotQ qVec kVec) ∧
    Q.le (dotQ qVec kVec) (Q.add (dotQ qIR mu) (Q.add bIR bPerp)) := by
  dsimp only
  let qVec := vecAdd qIR qPerp
  let dVec := vecAdd deltaIR deltaPerp
  let kVec := vecAdd mu dVec
  have hdVec_len : dVec.length = d := by rw [vecAdd_length deltaIR deltaPerp (by omega), hdIR]
  have h1 := dotQ_vecAdd_left qIR qPerp kVec (by omega)
  have h2a := dotQ_vecAdd_right qIR mu dVec (by omega)
  have h2b := dotQ_vecAdd_right qPerp mu dVec (by omega)
  have h3a := dotQ_vecAdd_right qIR deltaIR deltaPerp (by omega)
  have h3b := dotQ_vecAdd_right qPerp deltaIR deltaPerp (by omega)
  have hIR_term : Q.eqv (dotQ qIR kVec) (Q.add (dotQ qIR mu) (dotQ qIR deltaIR)) :=
    Q.eqv_trans h2a
      (Q.add_eqv_add (Q.eqv_refl _)
        (Q.eqv_trans h3a (Q.eqv_trans (Q.add_eqv_add (Q.eqv_refl _) horth_1) (Q.add_zero_eqv _))))
  have hPerp_term : Q.eqv (dotQ qPerp kVec) (dotQ qPerp deltaPerp) :=
    Q.eqv_trans h2b
      (Q.eqv_trans
        (Q.add_eqv_add horth_mu
          (Q.eqv_trans h3b (Q.eqv_trans (Q.add_eqv_add horth_2 (Q.eqv_refl _)) (Q.zero_add_eqv _))))
        (Q.zero_add_eqv _))
  have hdecomp : Q.eqv (dotQ qVec kVec)
      (Q.add (dotQ qIR mu) (Q.add (dotQ qIR deltaIR) (dotQ qPerp deltaPerp))) :=
    Q.eqv_trans h1
      (Q.eqv_trans (Q.add_eqv_add hIR_term hPerp_term) (Q.add_assoc_eqv _ _ _))
  have hIR_b := Q.abs_le_to_bounds hbIR
  have hPerp_b := Q.abs_le_to_bounds hbPerp
  have hsum_hi : Q.le (Q.add (dotQ qIR deltaIR) (dotQ qPerp deltaPerp)) (Q.add bIR bPerp) :=
    Q.add_le_add hIR_b.2 hPerp_b.2
  have hsum_lo : Q.le (Q.neg (Q.add bIR bPerp)) (Q.add (dotQ qIR deltaIR) (dotQ qPerp deltaPerp)) :=
    Q.le_of_eqv_left (Q.neg_add_eqv bIR bPerp) (Q.add_le_add hIR_b.1 hPerp_b.1)
  constructor
  · exact Q.le_of_eqv_left (Q.sub_eqv_add_neg _ _)
      (Q.le_of_eqv_right (Q.eqv_symm hdecomp) (Q.add_le_add (Q.le_refl _) hsum_lo))
  · exact Q.le_of_eqv_left hdecomp (Q.add_le_add (Q.le_refl _) hsum_hi)

/-- Concrete Coordinate-Split Instantiation:
    For concatenated orthogonal blocks `Q = qIR ++ qPerp`, `mu = muIR ++ 0`,
    `K = (muIR + deltaIR) ++ deltaPerp`, the three orthogonality side-conditions
    are automatically discharged by `dotQ_append`. -/
theorem subspace_split_coord_concat_soundness
    (dIR dPerp : Nat) (qIR qPerp muIR deltaIR deltaPerp : List Q) (bIR bPerp : Q)
    (hqIR : qIR.length = dIR) (_hqPerp : qPerp.length = dPerp)
    (hmuIR : muIR.length = dIR) (hdIR : deltaIR.length = dIR) (_hdPerp : deltaPerp.length = dPerp)
    (hbIR   : Q.le (Q.abs (dotQ qIR deltaIR)) bIR)
    (hbPerp : Q.le (Q.abs (dotQ qPerp deltaPerp)) bPerp) :
    let qFull := qIR ++ qPerp
    let kFull := vecAdd muIR deltaIR ++ deltaPerp
    Q.le (Q.sub (dotQ qIR muIR) (Q.add bIR bPerp)) (dotQ qFull kFull) ∧
    Q.le (dotQ qFull kFull) (Q.add (dotQ qIR muIR) (Q.add bIR bPerp)) := by
  dsimp only
  have hlen : qIR.length = (vecAdd muIR deltaIR).length := by
    rw [vecAdd_length muIR deltaIR (by omega), hqIR, hmuIR]
  have h1 := dotQ_append qIR qPerp (vecAdd muIR deltaIR) deltaPerp hlen
  have h2 := dotQ_vecAdd_right qIR muIR deltaIR (by omega)
  have hdecomp : Q.eqv (dotQ (qIR ++ qPerp) (vecAdd muIR deltaIR ++ deltaPerp))
      (Q.add (dotQ qIR muIR) (Q.add (dotQ qIR deltaIR) (dotQ qPerp deltaPerp))) :=
    Q.eqv_trans h1 (Q.eqv_trans (Q.add_eqv_add h2 (Q.eqv_refl _)) (Q.add_assoc_eqv _ _ _))
  have hIR_b := Q.abs_le_to_bounds hbIR
  have hPerp_b := Q.abs_le_to_bounds hbPerp
  have hsum_hi : Q.le (Q.add (dotQ qIR deltaIR) (dotQ qPerp deltaPerp)) (Q.add bIR bPerp) :=
    Q.add_le_add hIR_b.2 hPerp_b.2
  have hsum_lo : Q.le (Q.neg (Q.add bIR bPerp)) (Q.add (dotQ qIR deltaIR) (dotQ qPerp deltaPerp)) :=
    Q.le_of_eqv_left (Q.neg_add_eqv bIR bPerp) (Q.add_le_add hIR_b.1 hPerp_b.1)
  constructor
  · exact Q.le_of_eqv_left (Q.sub_eqv_add_neg _ _)
      (Q.le_of_eqv_right (Q.eqv_symm hdecomp) (Q.add_le_add (Q.le_refl _) hsum_lo))
  · exact Q.le_of_eqv_left hdecomp (Q.add_le_add (Q.le_refl _) hsum_hi)

-- Anytime Block-Pull Refinement Monotonicity

def SetSubset (S1 S2 : List Q → Prop) : Prop :=
  ∀ o, S1 o → S2 o

/-- Anytime Refinement Support Monotonicity (attained support form):
    Whenever `O^(r+1) ⊆ O^(r)`, `sigma_{O^(r+1)}(p) <= sigma_{O^(r)}(p)`. -/
theorem anytime_support_monotone
    (O_next O_curr : List Q → Prop) (sigma_next sigma_curr : List Q → Q) (p : List Q)
    (hsub : SetSubset O_next O_curr)
    (hcurr_ub : IsSupportUpperBound O_curr sigma_curr)
    (hnext_att : AttainsSupport O_next sigma_next p) :
    Q.le (sigma_next p) (sigma_curr p) := by
  rcases hnext_att with ⟨oStar, hoNext, heq⟩
  have hoCurr : O_curr oStar := hsub oStar hoNext
  exact Q.le_of_eqv_left (Q.eqv_symm heq) (hcurr_ub p oStar hoCurr)

/-- Anytime Refinement Argmax Certificate Persistence:
    Whenever `O^(r+1) ⊆ O^(r)`, any argmax certificate valid at round `r`
    (`sigma^(r)(w_j - w_k) + beta_j - beta_k < 0`) stays valid at round `r+1`
    and certifies `k` as the unique greedy argmax on `O^(r+1)`. -/
theorem anytime_argmax_cert_monotone
    {ι : Type} (rows : ι → LinearHeadRow) (k : ι) (dModel : Nat)
    (hdim : ∀ i, (rows i).w.length = dModel)
    (O_next O_curr : List Q → Prop) (sigma_next sigma_curr : List Q → Q)
    (hsub : SetSubset O_next O_curr)
    (hcurr_ub : IsSupportUpperBound O_curr sigma_curr)
    (hnext_ub : IsSupportUpperBound O_next sigma_next)
    (hnext_att : ∀ j, j ≠ k → AttainsSupport O_next sigma_next (vecSub (rows j).w (rows k).w))
    (hcert_curr : ∀ j, j ≠ k → Q.lt (argmaxMargin sigma_curr (rows j) (rows k)) Q.zero) :
    (∀ j, j ≠ k → Q.lt (argmaxMargin sigma_next (rows j) (rows k)) Q.zero) ∧
    (∀ o', O_next o' → ∀ j, j ≠ k → Q.lt (logit (rows j) o') (logit (rows k) o')) := by
  have hcert_next : ∀ j, j ≠ k → Q.lt (argmaxMargin sigma_next (rows j) (rows k)) Q.zero := by
    intro j hjk
    have hmono := anytime_support_monotone O_next O_curr sigma_next sigma_curr
      (vecSub (rows j).w (rows k).w) hsub hcurr_ub (hnext_att j hjk)
    have hmargin_le : Q.le (argmaxMargin sigma_next (rows j) (rows k))
                           (argmaxMargin sigma_curr (rows j) (rows k)) := by
      unfold argmaxMargin
      exact Q.add_le_add hmono (Q.le_refl _)
    exact Q.lt_of_le_of_lt hmargin_le (hcert_curr j hjk)
  exact ⟨hcert_next, greedy_argmax_sufficient rows k dModel hdim O_next sigma_next hnext_ub hcert_next⟩

/-- Concrete Cold-Block Pull Monotonicity in Band 6 Dinkelbach Space:
    Pulling a coarse cold block `(L, U, b)` into its exact active constituent
    tokens `(m_t, m_t, v_t)` (with `L_t <= m_t <= U_t`, `sum L_t = L`,
    `sum U_t = U`, and `v_t <= b`) strictly lowers or preserves the Dinkelbach
    objective for EVERY scalar `s : Q`. -/
theorem cold_block_pull_dinkelbach_monotone
    (s : Q) (coarse : GroupSpec) (exactTokens : List (GroupSpec × GroupRealization))
    (hvalid_tok : ∀ gr, gr ∈ exactTokens → ValidGroup gr.1 ∧
      Q.le gr.1.L gr.2.m ∧ Q.le gr.2.m gr.1.U ∧ Q.le gr.2.v coarse.b)
    (hL : Q.eqv (Q.sumList (exactTokens.map (fun gr => gr.1.L))) coarse.L)
    (hU : Q.eqv (Q.sumList (exactTokens.map (fun gr => gr.1.U))) coarse.U) :
    Q.le (dinkelbachObj s (exactTokens.map (fun gr => ⟨gr.2.m, gr.2.m, gr.2.v⟩)))
         (dinkelbachTerm s coarse) := by
  have hterm_le : ∀ gr, gr ∈ exactTokens →
      Q.le (dinkelbachTerm s ⟨gr.2.m, gr.2.m, gr.2.v⟩)
           (Q.add (Q.mul gr.1.L (Q.sub coarse.b s))
                  (Q.mul (Q.sub gr.1.U gr.1.L) (Q.max (Q.sub coarse.b s) Q.zero))) := by
    intro gr hgr
    have hv := hvalid_tok gr hgr
    have hself : Q.eqv (dinkelbachTerm s ⟨gr.2.m, gr.2.m, gr.2.v⟩)
                       (Q.sub (Q.mul gr.2.m gr.2.v) (Q.mul s gr.2.m)) := by
      unfold dinkelbachTerm
      have hz := Q.eqv_trans
        (Q.mul_eqv_mul (Q.sub_self_eqv gr.2.m) (Q.eqv_refl (Q.max (Q.sub gr.2.v s) Q.zero)))
        (Q.zero_mul_eqv (Q.max (Q.sub gr.2.v s) Q.zero))
      have e1 := Q.eqv_trans (Q.add_eqv_add (Q.eqv_refl (Q.mul gr.2.m (Q.sub gr.2.v s))) hz)
        (Q.add_zero_eqv (Q.mul gr.2.m (Q.sub gr.2.v s)))
      have e2 := Q.mul_sub_eqv gr.2.m gr.2.v s
      exact Q.eqv_trans e1 (Q.eqv_trans e2 (Q.sub_eqv_sub (Q.eqv_refl _) (Q.mul_comm_eqv gr.2.m s)))
    have hbound := dinkelbach_term_upper_bound s ⟨gr.1.L, gr.1.U, coarse.b⟩ gr.2 hv.1
      ⟨hv.2.1, hv.2.2.1, hv.2.2.2⟩
    exact Q.le_of_eqv_left hself hbound
  unfold dinkelbachObj
  rw [List.map_map]
  have hsum_le := Q.sumList_map_le
    (fun gr : GroupSpec × GroupRealization => dinkelbachTerm s ⟨gr.2.m, gr.2.m, gr.2.v⟩)
    (fun gr : GroupSpec × GroupRealization =>
      Q.add (Q.mul gr.1.L (Q.sub coarse.b s))
            (Q.mul (Q.sub gr.1.U gr.1.L) (Q.max (Q.sub coarse.b s) Q.zero)))
    exactTokens hterm_le
  have hsum_eq : Q.eqv
      (Q.sumList (exactTokens.map (fun gr =>
        Q.add (Q.mul gr.1.L (Q.sub coarse.b s))
              (Q.mul (Q.sub gr.1.U gr.1.L) (Q.max (Q.sub coarse.b s) Q.zero)))))
      (dinkelbachTerm s coarse) := by
    have e1 := Q.sumList_map_add
      (fun gr : GroupSpec × GroupRealization => Q.mul gr.1.L (Q.sub coarse.b s))
      (fun gr : GroupSpec × GroupRealization =>
        Q.mul (Q.sub gr.1.U gr.1.L) (Q.max (Q.sub coarse.b s) Q.zero))
      exactTokens
    have e2a := Q.eqv_trans
      (Q.sumList_map_mul_right (Q.sub coarse.b s) (fun gr : GroupSpec × GroupRealization => gr.1.L) exactTokens)
      (Q.mul_eqv_mul hL (Q.eqv_refl _))
    have e2b := Q.eqv_trans
      (Q.sumList_map_mul_right (Q.max (Q.sub coarse.b s) Q.zero)
        (fun gr : GroupSpec × GroupRealization => Q.sub gr.1.U gr.1.L) exactTokens)
      (Q.mul_eqv_mul
        (Q.eqv_trans (Q.sumList_map_sub (fun gr => gr.1.U) (fun gr => gr.1.L) exactTokens)
                     (Q.sub_eqv_sub hU hL))
        (Q.eqv_refl _))
    unfold dinkelbachTerm
    exact Q.eqv_trans e1 (Q.add_eqv_add e2a e2b)
  exact Q.le_of_eqv_right hsum_eq hsum_le

-- ============================================================================
-- Section 7: Unified Master Certificate & Axiom Audit
-- ============================================================================

theorem output_cert_master_cert :
    -- 1. Hard `:8085` Dual-Port Firewall
    (FLAG_SUPER_OUTPUT_CERT &&& LOSSLESS_MASK) = 0 ∧
    (∀ st cmds, (st.mode.isLossless = true ∨ st.port = PORT_LOSSLESS_8085) →
      (st.output_cert_active = false ∧ st.unsafe_excess = 0 ∧ st.vram_extra_bytes = 0) →
      let st' := execSeq st cmds
      st'.output_cert_active = false ∧ st'.unsafe_excess = 0 ∧ st'.vram_extra_bytes = 0) ∧
    -- 2. Exact Fractional Support Function `sigma_Y(p)` (Dinkelbach + Global Prefix Scan)
    (∀ s gs rs, (∀ g, g ∈ gs → ValidGroup g) → FeasibleGroupList gs rs →
      Q.le (dinkelbachObj s gs) Q.zero →
      Q.le (weightedValueSum rs) (Q.mul s (totalMassSum rs))) ∧
    (∀ gs (hvalid : ValidGroups gs), DescendingB gs →
      let sStar := maxPrefixRatio gs hvalid
      Q.eqv (dinkelbachObj sStar gs) Q.zero ∧
      (∀ rs, FeasibleGroupList gs rs → Q.le (weightedValueSum rs) (Q.mul sStar (totalMassSum rs))) ∧
      (∃ k, k ≤ gs.length ∧ FeasibleGroupList gs (prefixCorner k gs) ∧
        Q.eqv (weightedValueSum (prefixCorner k gs)) (Q.mul sStar (totalMassSum (prefixCorner k gs))))) ∧
    -- 3. Exact Additive Multi-Head Minkowski Sum `sigma_O(p)` (Upper Bound & Zero-Slack Attainment)
    (∀ dModel b p heads, b.length = dModel →
      (∀ hy, hy ∈ heads → ValidHeadProj dModel hy.1) →
      (∀ hy, hy ∈ heads →
        Q.le (dotQ (matTransposeVec hy.1.dV hy.1.W p) hy.2)
             (hy.1.sigma (matTransposeVec hy.1.dV hy.1.W p))) →
      Q.le (dotQ p (multiHeadOutput dModel b heads))
           (multiHeadSupport b (heads.map Prod.fst) p)) ∧
    -- 4. Exact Greedy Argmax Preservation (Necessary & Sufficient)
    (∀ {ι : Type} (rows : ι → LinearHeadRow) (k : ι) (dModel : Nat),
      (∀ i, (rows i).w.length = dModel) →
      ∀ (Reachable : List Q → Prop) (sigmaO : List Q → Q),
      IsSupportUpperBound Reachable sigmaO →
      (∀ j, j ≠ k → AttainsSupport Reachable sigmaO (vecSub (rows j).w (rows k).w)) →
      ((∀ o', Reachable o' → ∀ j, j ≠ k → Q.lt (logit (rows j) o') (logit (rows k) o')) ↔
       (∀ j, j ≠ k → Q.lt (argmaxMargin sigmaO (rows j) (rows k)) Q.zero))) ∧
    -- 5. Sharp Softmax Logit-Perturbation Bound (`tanh(Delta/4)` over `Q`)
    (∀ R vMin vMax xs (hR : Q.le Q.one R),
      Q.le vMin vMax → ValidSoftmaxDist xs → PairwiseRatioBounded R xs →
      (∀ x, x ∈ xs → Q.le vMin x.v ∧ Q.le x.v vMax) →
      Q.le (Q.abs (Q.sub (Q.sumList (xs.map (fun x => Q.mul x.q x.v)))
                         (Q.sumList (xs.map (fun x => Q.mul x.p x.v)))))
           (Q.mul (Q.sub vMax vMin) (tanhQuarterOfRatio R hR))) ∧
    -- 6. Subspace-Split IR + Orthogonal Key Envelope Soundness & Anytime Refinement Monotonicity
    (∀ d qIR qPerp mu deltaIR deltaPerp bIR bPerp,
      qIR.length = d → qPerp.length = d → mu.length = d →
      deltaIR.length = d → deltaPerp.length = d →
      Q.eqv (dotQ qPerp mu) Q.zero →
      Q.eqv (dotQ qIR deltaPerp) Q.zero →
      Q.eqv (dotQ qPerp deltaIR) Q.zero →
      Q.le (Q.abs (dotQ qIR deltaIR)) bIR →
      Q.le (Q.abs (dotQ qPerp deltaPerp)) bPerp →
      Q.le (Q.sub (dotQ qIR mu) (Q.add bIR bPerp)) (dotQ (vecAdd qIR qPerp) (vecAdd mu (vecAdd deltaIR deltaPerp))) ∧
      Q.le (dotQ (vecAdd qIR qPerp) (vecAdd mu (vecAdd deltaIR deltaPerp))) (Q.add (dotQ qIR mu) (Q.add bIR bPerp))) ∧
    (∀ O_next O_curr sigma_next sigma_curr p,
      SetSubset O_next O_curr →
      IsSupportUpperBound O_curr sigma_curr →
      AttainsSupport O_next sigma_next p →
      Q.le (sigma_next p) (sigma_curr p)) :=
  ⟨output_cert_flag_disjoint_from_lossless,
   lossless_firewall_invariant_seq,
   dinkelbach_characterization_cleared,
   prefix_scan_exact_support,
   multihead_minkowski_upper_bound,
   fun rows k dModel hdim Reachable sigmaO hsup hatt =>
     greedy_argmax_iff_when_attained rows k dModel hdim Reachable sigmaO hsup hatt,
   softmax_perturbation_bound,
   subspace_split_ir_envelope_soundness,
   anytime_support_monotone⟩

#print axioms output_cert_master_cert
#print axioms lossless_firewall_invariant_seq
#print axioms sorted_prefix_breakpoint_optimal
#print axioms prefix_scan_exact_support
#print axioms multihead_minkowski_exact_attainment
#print axioms greedy_argmax_iff_when_attained
#print axioms softmax_perturbation_bound
#print axioms softmax_perturbation_sharp_two_point
#print axioms subspace_split_ir_envelope_soundness
#print axioms anytime_argmax_cert_monotone
#print axioms cold_block_pull_dinkelbach_monotone

end NeuTRGlimmerOutputCert
