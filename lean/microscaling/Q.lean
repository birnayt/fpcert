/-!
# Exact Rational Arithmetic & IEEE-754 Binary32 RN-Even Certifiers (`microscaling.Q`)

Pure Lean 4 core (zero Mathlib) exact rational arithmetic `(num : Int, den : Nat, den_pos : 0 < den)`
with exact order (`≤`, `<`), equivalence (`≈`), absolute value, finite sums over `Fin n`,
and integer-cross-multiplication lemmas for fast, kernel-verified proofs (`nanoda`-clean).

**Scope note:** Operations `+`, `-`, `*`, `/`, `pow2` on `Q` are exact rational operations
(no floating-point rounding, overflow, or signed zero). Floating-point rounding behavior for
IEEE-754 binary32 witnesses is certified explicitly via `isExactBinary32Normal` and
`isIEEE754Binary32RNEven`, which enforce exact normal binade membership `[2^23 * 2^e, 2^24 * 2^e)`,
valid exponent range `-149 ≤ e ≤ 104`, 24-bit significand bounds, and round-to-nearest-ties-to-even.
-/

namespace Microscaling

structure Q where
  num : Int
  den : Nat
  den_pos : 0 < den
  deriving Repr

namespace Q

@[inline] def mk' (n : Int) (d : Nat) (h : 0 < d := by decide) : Q :=
  ⟨n, d, h⟩

@[inline] def ofInt (n : Int) : Q := ⟨n, 1, Nat.zero_lt_one⟩
@[inline] def ofNat (n : Nat) : Q := ⟨(n : Int), 1, Nat.zero_lt_one⟩
@[inline] def zero : Q := ofInt 0
@[inline] def one : Q := ofInt 1

instance : OfNat Q n where
  ofNat := ofNat n

@[inline] def denInt (a : Q) : Int := (a.den : Int)

theorem denInt_pos (a : Q) : (0 : Int) < a.denInt := by
  have h : 0 < a.den := a.den_pos
  unfold denInt
  omega

theorem denInt_ne_zero (a : Q) : a.denInt ≠ 0 :=
  Int.ne_of_gt (denInt_pos a)

/-- Exact mathematical equality of rationals (`a.num * b.den = b.num * a.den`). -/
def eqv (a b : Q) : Prop :=
  a.num * b.denInt = b.num * a.denInt

infix:50 " ≈ " => Q.eqv

instance (a b : Q) : Decidable (a ≈ b) :=
  inferInstanceAs (Decidable (a.num * b.denInt = b.num * a.denInt))

def le (a b : Q) : Prop :=
  a.num * b.denInt ≤ b.num * a.denInt

def lt (a b : Q) : Prop :=
  a.num * b.denInt < b.num * a.denInt

instance : LE Q := ⟨Q.le⟩
instance : LT Q := ⟨Q.lt⟩

instance (a b : Q) : Decidable (a ≤ b) :=
  inferInstanceAs (Decidable (a.num * b.denInt ≤ b.num * a.denInt))

instance (a b : Q) : Decidable (a < b) :=
  inferInstanceAs (Decidable (a.num * b.denInt < b.num * a.denInt))

def neg (a : Q) : Q :=
  ⟨-a.num, a.den, a.den_pos⟩

def abs (a : Q) : Q :=
  ⟨(a.num.natAbs : Int), a.den, a.den_pos⟩

def add (a b : Q) : Q :=
  ⟨a.num * b.denInt + b.num * a.denInt, a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

def sub (a b : Q) : Q :=
  ⟨a.num * b.denInt - b.num * a.denInt, a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

def mul (a b : Q) : Q :=
  ⟨a.num * b.num, a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

/-- Safe total reciprocal: maps `0` to `0`, and `n/d ≠ 0` to `sgn(n)*d / |n|`. -/
def inv (a : Q) : Q :=
  if h : a.num = 0 then zero
  else if a.num > 0 then
    ⟨a.denInt, a.num.natAbs, Int.natAbs_pos.mpr h⟩
  else
    ⟨-a.denInt, a.num.natAbs, Int.natAbs_pos.mpr h⟩

def div (a b : Q) : Q := mul a (inv b)

instance : Neg Q := ⟨Q.neg⟩
instance : Add Q := ⟨Q.add⟩
instance : Sub Q := ⟨Q.sub⟩
instance : Mul Q := ⟨Q.mul⟩
instance : Div Q := ⟨Q.div⟩

/-- Exact power of two `2^e` for integer exponent `e : Int`. -/
def pow2 (e : Int) : Q :=
  if e ≥ 0 then
    ⟨((2 ^ e.toNat : Nat) : Int), 1, Nat.zero_lt_one⟩
  else
    ⟨1, 2 ^ (-e).toNat, Nat.pow_pos (by decide)⟩

/-- Exact finite sum `∑_{i : Fin n} f i`. -/
def sumFin : {n : Nat} → (Fin n → Q) → Q
  | 0, _ => zero
  | _ + 1, f => add (sumFin (fun i => f i.castSucc)) (f (Fin.last _))

-- =============================================================================
-- Core Algebraic & Order Lemmas
-- =============================================================================

theorem eqv_refl (a : Q) : a ≈ a := rfl

theorem eqv_symm {a b : Q} (h : a ≈ b) : b ≈ a := h.symm

theorem eqv_trans {a b c : Q} (h1 : a ≈ b) (h2 : b ≈ c) : a ≈ c := by
  unfold eqv at *
  have hb : b.denInt ≠ 0 := denInt_ne_zero b
  have h : (a.num * c.denInt) * b.denInt = (c.num * a.denInt) * b.denInt := by
    calc (a.num * c.denInt) * b.denInt
        = (a.num * b.denInt) * c.denInt := by rw [Int.mul_right_comm]
      _ = (b.num * a.denInt) * c.denInt := by rw [h1]
      _ = (b.num * c.denInt) * a.denInt := by rw [Int.mul_right_comm]
      _ = (c.num * b.denInt) * a.denInt := by rw [h2]
      _ = (c.num * a.denInt) * b.denInt := by rw [Int.mul_right_comm]
  exact Int.eq_of_mul_eq_mul_right hb h

theorem le_refl (a : Q) : a ≤ a := Int.le_refl _

theorem le_trans {a b c : Q} (h1 : a ≤ b) (h2 : b ≤ c) : a ≤ c := by
  change a.num * b.denInt ≤ b.num * a.denInt at h1
  change b.num * c.denInt ≤ c.num * b.denInt at h2
  change a.num * c.denInt ≤ c.num * a.denInt
  have hb : (0 : Int) < b.denInt := denInt_pos b
  have hc : (0 : Int) ≤ c.denInt := Int.le_of_lt (denInt_pos c)
  have ha : (0 : Int) ≤ a.denInt := Int.le_of_lt (denInt_pos a)
  have h1' : (a.num * c.denInt) * b.denInt ≤ (b.num * c.denInt) * a.denInt := by
    have := Int.mul_le_mul_of_nonneg_right h1 hc
    simpa [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm] using this
  have h2' : (b.num * c.denInt) * a.denInt ≤ (c.num * a.denInt) * b.denInt := by
    have := Int.mul_le_mul_of_nonneg_right h2 ha
    simpa [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm] using this
  have h3 := Int.le_trans h1' h2'
  exact Int.le_of_mul_le_mul_right h3 hb

theorem le_of_lt {a b : Q} (h : a < b) : a ≤ b := Int.le_of_lt h

theorem lt_of_lt_of_le {a b c : Q} (h1 : a < b) (h2 : b ≤ c) : a < c := by
  change a.num * b.denInt < b.num * a.denInt at h1
  change b.num * c.denInt ≤ c.num * b.denInt at h2
  change a.num * c.denInt < c.num * a.denInt
  have hb : (0 : Int) < b.denInt := denInt_pos b
  have hc : (0 : Int) < c.denInt := denInt_pos c
  have ha : (0 : Int) ≤ a.denInt := Int.le_of_lt (denInt_pos a)
  have h1' : (a.num * c.denInt) * b.denInt < (b.num * c.denInt) * a.denInt := by
    have := Int.mul_lt_mul_of_pos_right h1 hc
    simpa [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm] using this
  have h2' : (b.num * c.denInt) * a.denInt ≤ (c.num * a.denInt) * b.denInt := by
    have := Int.mul_le_mul_of_nonneg_right h2 ha
    simpa [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm] using this
  exact Int.lt_of_mul_lt_mul_right (Int.lt_of_lt_of_le h1' h2') (Int.le_of_lt hb)

theorem lt_of_le_of_lt {a b c : Q} (h1 : a ≤ b) (h2 : b < c) : a < c := by
  change a.num * b.denInt ≤ b.num * a.denInt at h1
  change b.num * c.denInt < c.num * b.denInt at h2
  change a.num * c.denInt < c.num * a.denInt
  have hb : (0 : Int) < b.denInt := denInt_pos b
  have hc : (0 : Int) ≤ c.denInt := Int.le_of_lt (denInt_pos c)
  have ha : (0 : Int) < a.denInt := denInt_pos a
  have h1' : (a.num * c.denInt) * b.denInt ≤ (b.num * c.denInt) * a.denInt := by
    have := Int.mul_le_mul_of_nonneg_right h1 hc
    simpa [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm] using this
  have h2' : (b.num * c.denInt) * a.denInt < (c.num * a.denInt) * b.denInt := by
    have := Int.mul_lt_mul_of_pos_right h2 ha
    simpa [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm] using this
  exact Int.lt_of_mul_lt_mul_right (Int.lt_of_le_of_lt h1' h2') (Int.le_of_lt hb)

theorem le_of_eqv {a b : Q} (h : a ≈ b) : a ≤ b := Int.le_of_eq h

theorem le_of_le_of_eqv {a b c : Q} (h1 : a ≤ b) (h2 : b ≈ c) : a ≤ c :=
  le_trans h1 (le_of_eqv h2)

theorem le_of_eqv_of_le {a b c : Q} (h1 : a ≈ b) (h2 : b ≤ c) : a ≤ c :=
  le_trans (le_of_eqv h1) h2

theorem eqv_of_le_of_le {a b : Q} (h1 : a ≤ b) (h2 : b ≤ a) : a ≈ b :=
  Int.le_antisymm h1 h2

theorem zero_le_iff (a : Q) : (0 : Q) ≤ a ↔ 0 ≤ a.num := by
  change (0 : Int) * a.denInt ≤ a.num * (1 : Int) ↔ 0 ≤ a.num
  simp

theorem zero_lt_iff (a : Q) : (0 : Q) < a ↔ 0 < a.num := by
  change (0 : Int) * a.denInt < a.num * (1 : Int) ↔ 0 < a.num
  simp

theorem eqv_zero_iff (a : Q) : a ≈ (0 : Q) ↔ a.num = 0 := by
  change a.num * (1 : Int) = (0 : Int) * a.denInt ↔ a.num = 0
  simp

theorem abs_nonneg (a : Q) : (0 : Q) ≤ a.abs := by
  rw [zero_le_iff]
  exact Int.natCast_nonneg _

theorem abs_neg (a : Q) : (-a).abs = a.abs := by
  change ({ num := ((-a.num).natAbs : Int), den := a.den, den_pos := a.den_pos } : Q) =
         { num := (a.num.natAbs : Int), den := a.den, den_pos := a.den_pos }
  simp [Int.natAbs_neg]

theorem sq_nonneg (a : Q) : (0 : Q) ≤ a * a := by
  rw [zero_le_iff]
  change 0 ≤ a.num * a.num
  by_cases h : 0 ≤ a.num
  · exact Int.mul_nonneg h h
  · have hn : 0 ≤ -a.num := by omega
    have hm : 0 ≤ (-a.num) * (-a.num) := Int.mul_nonneg hn hn
    simpa [Int.neg_mul, Int.mul_neg, Int.neg_neg] using hm

theorem neg_le_neg {a b : Q} (h : a ≤ b) : -b ≤ -a := by
  change a.num * b.denInt ≤ b.num * a.denInt at h
  change (-b.num) * a.denInt ≤ (-a.num) * b.denInt
  rw [Int.neg_mul, Int.neg_mul]
  omega

theorem add_le_add {a b c d : Q} (h1 : a ≤ b) (h2 : c ≤ d) : a + c ≤ b + d := by
  change a.num * b.denInt ≤ b.num * a.denInt at h1
  change c.num * d.denInt ≤ d.num * c.denInt at h2
  change (a.num * c.denInt + c.num * a.denInt) * ((b.den * d.den : Nat) : Int) ≤
         (b.num * d.denInt + d.num * b.denInt) * ((a.den * c.den : Nat) : Int)
  have hcd : (0 : Int) ≤ c.denInt * d.denInt := Int.mul_nonneg (Int.le_of_lt (denInt_pos c)) (Int.le_of_lt (denInt_pos d))
  have hab : (0 : Int) ≤ a.denInt * b.denInt := Int.mul_nonneg (Int.le_of_lt (denInt_pos a)) (Int.le_of_lt (denInt_pos b))
  have t1 := Int.mul_le_mul_of_nonneg_right h1 hcd
  have t2 := Int.mul_le_mul_of_nonneg_right h2 hab
  have t3 := Int.add_le_add t1 t2
  simp only [Int.natCast_mul, denInt] at t3 ⊢
  rw [Int.add_mul, Int.add_mul]
  have e1 : a.num * ↑c.den * (↑b.den * ↑d.den) = a.num * ↑b.den * (↑c.den * ↑d.den) := by
    simp [Int.mul_assoc, Int.mul_left_comm]
  have e2 : c.num * ↑a.den * (↑b.den * ↑d.den) = c.num * ↑d.den * (↑a.den * ↑b.den) := by
    simp [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
  have e3 : b.num * ↑d.den * (↑a.den * ↑c.den) = b.num * ↑a.den * (↑c.den * ↑d.den) := by
    simp [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
  have e4 : d.num * ↑b.den * (↑a.den * ↑c.den) = d.num * ↑c.den * (↑a.den * ↑b.den) := by
    simp [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
  rw [e1, e2, e3, e4]
  exact t3

theorem mul_le_mul_of_nonneg_left {a b c : Q} (h : a ≤ b) (hc : (0 : Q) ≤ c) : c * a ≤ c * b := by
  rw [zero_le_iff] at hc
  change a.num * b.denInt ≤ b.num * a.denInt at h
  change (c.num * a.num) * ((c.den * b.den : Nat) : Int) ≤ (c.num * b.num) * ((c.den * a.den : Nat) : Int)
  have hc2 : (0 : Int) ≤ c.num * c.denInt := Int.mul_nonneg hc (Int.le_of_lt (denInt_pos c))
  have t := Int.mul_le_mul_of_nonneg_left h hc2
  simp only [Int.natCast_mul, denInt] at t ⊢
  have e1 : c.num * a.num * (↑c.den * ↑b.den) = c.num * ↑c.den * (a.num * ↑b.den) := by
    simp [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
  have e2 : c.num * b.num * (↑c.den * ↑a.den) = c.num * ↑c.den * (b.num * ↑a.den) := by
    simp [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
  rw [e1, e2]
  exact t

theorem mul_le_mul_of_nonneg_right {a b c : Q} (h : a ≤ b) (hc : (0 : Q) ≤ c) : a * c ≤ b * c := by
  have h1 := mul_le_mul_of_nonneg_left h hc
  have e1 : a * c ≈ c * a := by
    change (a.num * c.num) * ((c.den * a.den : Nat) : Int) = (c.num * a.num) * ((a.den * c.den : Nat) : Int)
    simp [Int.natCast_mul, Int.mul_assoc, Int.mul_comm]
  have e2 : c * b ≈ b * c := by
    change (c.num * b.num) * ((b.den * c.den : Nat) : Int) = (b.num * c.num) * ((c.den * b.den : Nat) : Int)
    simp [Int.natCast_mul, Int.mul_assoc, Int.mul_comm]
  exact le_trans (le_of_eqv e1) (le_trans h1 (le_of_eqv e2))

theorem mul_pos {a b : Q} (ha : (0 : Q) < a) (hb : (0 : Q) < b) : (0 : Q) < a * b := by
  rw [zero_lt_iff] at ha hb ⊢
  exact Int.mul_pos ha hb

theorem mul_nonneg {a b : Q} (ha : (0 : Q) ≤ a) (hb : (0 : Q) ≤ b) : (0 : Q) ≤ a * b := by
  rw [zero_le_iff] at ha hb ⊢
  exact Int.mul_nonneg ha hb

theorem add_pos_of_nonneg_of_pos {a b : Q} (ha : (0 : Q) ≤ a) (hb : (0 : Q) < b) : (0 : Q) < a + b := by
  rw [zero_le_iff] at ha
  rw [zero_lt_iff] at hb ⊢
  change 0 < a.num * b.denInt + b.num * a.denInt
  have h1 : 0 ≤ a.num * b.denInt := Int.mul_nonneg ha (Int.le_of_lt (denInt_pos b))
  have h2 : 0 < b.num * a.denInt := Int.mul_pos hb (denInt_pos a)
  omega

theorem inv_pos {a : Q} (ha : (0 : Q) < a) : (0 : Q) < inv a := by
  rw [zero_lt_iff] at ha
  have hne : a.num ≠ 0 := Int.ne_of_gt ha
  unfold inv
  simp only [hne, ha, ↓reduceDIte, ↓reduceIte]
  rw [zero_lt_iff]
  exact denInt_pos a

theorem mul_inv_cancel {a : Q} (ha : ¬ (a ≈ 0)) : a * inv a ≈ 1 := by
  have hne : a.num ≠ 0 := fun h => ha ((eqv_zero_iff a).mpr h)
  unfold inv
  simp only [hne, ↓reduceDIte]
  by_cases hp : a.num > 0
  · simp only [hp, ↓reduceIte]
    change (a.num * a.denInt) * 1 = 1 * ((a.den * a.num.natAbs : Nat) : Int)
    have hnat : (a.num.natAbs : Int) = a.num := Int.natAbs_of_nonneg (Int.le_of_lt hp)
    simp only [Int.natCast_mul, denInt, hnat, Int.mul_one, Int.mul_comm]
  · simp only [hp, ↓reduceIte]
    change (a.num * -a.denInt) * 1 = 1 * ((a.den * a.num.natAbs : Nat) : Int)
    have hneg : a.num < 0 := by omega
    have hnat : (a.num.natAbs : Int) = -a.num := Int.ofNat_natAbs_of_nonpos (Int.le_of_lt hneg)
    simp only [Int.natCast_mul, denInt, hnat, Int.one_mul, Int.mul_one]
    rw [Int.mul_neg, Int.mul_neg, Int.mul_comm]

theorem div_self_eqv_one {a : Q} (ha : (0 : Q) < a) : a / a ≈ 1 := by
  have hne : ¬ (a ≈ 0) := by
    rw [eqv_zero_iff]
    rw [zero_lt_iff] at ha
    exact Int.ne_of_gt ha
  exact mul_inv_cancel hne

theorem inv_le_inv_of_le {a b : Q} (ha : (0 : Q) < a) (hab : a ≤ b) : inv b ≤ inv a := by
  have hb : (0 : Q) < b := lt_of_lt_of_le ha hab
  rw [zero_lt_iff] at ha hb
  have hna : a.num ≠ 0 := Int.ne_of_gt ha
  have hnb : b.num ≠ 0 := Int.ne_of_gt hb
  unfold inv
  simp only [hna, hnb, ha, hb, ↓reduceDIte, ↓reduceIte]
  change b.denInt * (a.num.natAbs : Int) ≤ a.denInt * (b.num.natAbs : Int)
  rw [Int.natAbs_of_nonneg (Int.le_of_lt ha), Int.natAbs_of_nonneg (Int.le_of_lt hb)]
  change a.num * b.denInt ≤ b.num * a.denInt at hab
  simpa [Int.mul_comm] using hab

theorem sumFin_nonneg : ∀ {n : Nat} (f : Fin n → Q), (∀ i, (0 : Q) ≤ f i) → (0 : Q) ≤ sumFin f
  | 0, _, _ => le_refl 0
  | n + 1, f, h => by
      have ih := sumFin_nonneg (fun i : Fin n => f i.castSucc) (fun i => h i.castSucc)
      have hlast := h (Fin.last n)
      have hadd := add_le_add ih hlast
      have hz : (0 : Q) ≤ (0 : Q) + (0 : Q) := by decide
      exact le_trans hz hadd

theorem sumFin_le_sumFin :
    ∀ {n : Nat} (f g : Fin n → Q), (∀ i, f i ≤ g i) → sumFin f ≤ sumFin g
  | 0, _, _, _ => le_refl 0
  | n + 1, f, g, h =>
      add_le_add
        (sumFin_le_sumFin (fun i : Fin n => f i.castSucc) (fun i : Fin n => g i.castSucc) (fun i => h i.castSucc))
        (h (Fin.last n))

theorem add_congr {a b c d : Q} (h1 : a ≈ b) (h2 : c ≈ d) : a + c ≈ b + d := by
  unfold eqv at h1 h2 ⊢
  change (a.num * c.denInt + c.num * a.denInt) * ((b.den * d.den : Nat) : Int) =
         (b.num * d.denInt + d.num * b.denInt) * ((a.den * c.den : Nat) : Int)
  simp only [Int.natCast_mul, denInt] at h1 h2 ⊢
  rw [Int.add_mul, Int.add_mul]
  have e1 : a.num * ↑c.den * (↑b.den * ↑d.den) = (a.num * ↑b.den) * (↑c.den * ↑d.den) := by
    simp [Int.mul_assoc, Int.mul_left_comm]
  have e2 : c.num * ↑a.den * (↑b.den * ↑d.den) = (c.num * ↑d.den) * (↑a.den * ↑b.den) := by
    simp [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
  have e3 : b.num * ↑d.den * (↑a.den * ↑c.den) = (b.num * ↑a.den) * (↑c.den * ↑d.den) := by
    simp [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
  have e4 : d.num * ↑b.den * (↑a.den * ↑c.den) = (d.num * ↑c.den) * (↑a.den * ↑b.den) := by
    simp [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
  rw [e1, e2, e3, e4, h1, h2]

theorem sub_congr {a b c d : Q} (h1 : a ≈ b) (h2 : c ≈ d) : a - c ≈ b - d := by
  unfold eqv at h1 h2 ⊢
  change (a.num * c.denInt - c.num * a.denInt) * ((b.den * d.den : Nat) : Int) =
         (b.num * d.denInt - d.num * b.denInt) * ((a.den * c.den : Nat) : Int)
  simp only [Int.natCast_mul, denInt] at h1 h2 ⊢
  rw [Int.sub_mul, Int.sub_mul]
  have e1 : a.num * ↑c.den * (↑b.den * ↑d.den) = (a.num * ↑b.den) * (↑c.den * ↑d.den) := by
    simp [Int.mul_assoc, Int.mul_left_comm]
  have e2 : c.num * ↑a.den * (↑b.den * ↑d.den) = (c.num * ↑d.den) * (↑a.den * ↑b.den) := by
    simp [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
  have e3 : b.num * ↑d.den * (↑a.den * ↑c.den) = (b.num * ↑a.den) * (↑c.den * ↑d.den) := by
    simp [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
  have e4 : d.num * ↑b.den * (↑a.den * ↑c.den) = (d.num * ↑c.den) * (↑a.den * ↑b.den) := by
    simp [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
  rw [e1, e2, e3, e4, h1, h2]

theorem mul_congr {a b c d : Q} (h1 : a ≈ b) (h2 : c ≈ d) : a * c ≈ b * d := by
  unfold eqv at h1 h2 ⊢
  change (a.num * c.num) * ((b.den * d.den : Nat) : Int) =
         (b.num * d.num) * ((a.den * c.den : Nat) : Int)
  simp only [Int.natCast_mul, denInt] at h1 h2 ⊢
  calc a.num * c.num * (↑b.den * ↑d.den)
      = (a.num * ↑b.den) * (c.num * ↑d.den) := by simp [Int.mul_assoc, Int.mul_left_comm]
    _ = (b.num * ↑a.den) * (d.num * ↑c.den) := by rw [h1, h2]
    _ = b.num * d.num * (↑a.den * ↑c.den) := by simp [Int.mul_assoc, Int.mul_left_comm]

theorem mul_comm (a b : Q) : a * b ≈ b * a := by
  change (a.num * b.num) * ((b.den * a.den : Nat) : Int) =
         (b.num * a.num) * ((a.den * b.den : Nat) : Int)
  simp [Int.natCast_mul, Int.mul_assoc, Int.mul_comm]

theorem mul_assoc (a b c : Q) : (a * b) * c ≈ a * (b * c) := by
  change ((a.num * b.num) * c.num) * ((a.den * (b.den * c.den) : Nat) : Int) =
         (a.num * (b.num * c.num)) * (((a.den * b.den) * c.den : Nat) : Int)
  simp [Int.natCast_mul, Int.mul_assoc]

theorem one_mul (a : Q) : (1 : Q) * a ≈ a := by
  change (1 * a.num) * a.denInt = a.num * ((1 * a.den : Nat) : Int)
  simp [denInt]

theorem mul_one (a : Q) : a * (1 : Q) ≈ a :=
  eqv_trans (mul_comm a 1) (one_mul a)

theorem zero_mul (a : Q) : (0 : Q) * a ≈ 0 := by
  change (0 * a.num) * 1 = 0 * ((1 * a.den : Nat) : Int)
  simp

theorem mul_zero (a : Q) : a * (0 : Q) ≈ 0 :=
  eqv_trans (mul_comm a 0) (zero_mul a)

theorem add_zero (a : Q) : a + (0 : Q) ≈ a := by
  change (a.num * 1 + 0 * a.denInt) * a.denInt = a.num * ((a.den * 1 : Nat) : Int)
  simp [denInt]

theorem zero_add (a : Q) : (0 : Q) + a ≈ a := by
  change (0 * a.denInt + a.num * 1) * a.denInt = a.num * ((1 * a.den : Nat) : Int)
  simp [denInt]

theorem sub_self (a : Q) : a - a ≈ 0 := by
  change (a.num * a.denInt - a.num * a.denInt) * 1 = 0 * ((a.den * a.den : Nat) : Int)
  simp

theorem add_mul_right (a b c : Q) : (a + b) * c ≈ a * c + b * c := by
  change ((a.num * b.denInt + b.num * a.denInt) * c.num) * (((a.den * c.den) * (b.den * c.den) : Nat) : Int) =
         ((a.num * c.num) * ((b.den * c.den : Nat) : Int) + (b.num * c.num) * ((a.den * c.den : Nat) : Int)) *
           (((a.den * b.den) * c.den : Nat) : Int)
  simp only [Int.natCast_mul, denInt]
  rw [Int.add_mul, Int.add_mul, Int.add_mul]
  have e1 : a.num * ↑b.den * c.num * (↑a.den * ↑c.den * (↑b.den * ↑c.den)) =
            a.num * c.num * (↑b.den * ↑c.den) * (↑a.den * ↑b.den * ↑c.den) := by
    simp [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
  have e2 : b.num * ↑a.den * c.num * (↑a.den * ↑c.den * (↑b.den * ↑c.den)) =
            b.num * c.num * (↑a.den * ↑c.den) * (↑a.den * ↑b.den * ↑c.den) := by
    simp [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
  rw [e1, e2]

theorem mul_add_left (c a b : Q) : c * (a + b) ≈ c * a + c * b := by
  refine eqv_trans (mul_comm c (a + b)) ?_
  refine eqv_trans (add_mul_right a b c) ?_
  exact add_congr (mul_comm a c) (mul_comm b c)

theorem mul_div_cancel {s x : Q} (hs : (0 : Q) < s) : s * (x / s) ≈ x := by
  have hne : ¬ (s ≈ 0) := by
    rw [eqv_zero_iff]
    rw [zero_lt_iff] at hs
    exact Int.ne_of_gt hs
  change s * (x * inv s) ≈ x
  have h1 : s * (x * inv s) ≈ (s * inv s) * x := by
    refine eqv_trans (eqv_symm (mul_assoc s x (inv s))) ?_
    refine eqv_trans (mul_congr (mul_comm s x) (eqv_refl (inv s))) ?_
    refine eqv_trans (mul_assoc x s (inv s)) ?_
    exact mul_comm x (s * inv s)
  exact eqv_trans h1 (eqv_trans (mul_congr (mul_inv_cancel hne) (eqv_refl x)) (one_mul x))

theorem div_le_of_le_mul {x y s : Q} (hs : (0 : Q) < s) (h : x ≤ y * s) : x / s ≤ y := by
  have hinv : (0 : Q) ≤ inv s := le_of_lt (inv_pos hs)
  have h1 : x * inv s ≤ (y * s) * inv s := mul_le_mul_of_nonneg_right h hinv
  have hne : ¬ (s ≈ 0) := by
    rw [eqv_zero_iff]
    rw [zero_lt_iff] at hs
    exact Int.ne_of_gt hs
  have h2 : (y * s) * inv s ≈ y :=
    eqv_trans (mul_assoc y s (inv s)) (eqv_trans (mul_congr (eqv_refl y) (mul_inv_cancel hne)) (mul_one y))
  exact le_of_le_of_eqv h1 h2

theorem le_div_of_mul_le {x y s : Q} (hs : (0 : Q) < s) (h : y * s ≤ x) : y ≤ x / s := by
  have hinv : (0 : Q) ≤ inv s := le_of_lt (inv_pos hs)
  have h1 : (y * s) * inv s ≤ x * inv s := mul_le_mul_of_nonneg_right h hinv
  have hne : ¬ (s ≈ 0) := by
    rw [eqv_zero_iff]
    rw [zero_lt_iff] at hs
    exact Int.ne_of_gt hs
  have h2 : y ≈ (y * s) * inv s :=
    eqv_symm (eqv_trans (mul_assoc y s (inv s)) (eqv_trans (mul_congr (eqv_refl y) (mul_inv_cancel hne)) (mul_one y)))
  exact le_of_eqv_of_le h2 h1

theorem sumFin_const_eqv : ∀ (n : Nat) (c : Q), sumFin (fun _ : Fin n => c) ≈ ofNat n * c
  | 0, c => by
      change (0 : Int) * ((1 * c.den : Nat) : Int) = (0 * c.num) * 1
      simp
  | n + 1, c => by
      have ih := sumFin_const_eqv n c
      unfold sumFin
      have h1 : sumFin (fun _ : Fin n => c) + c ≈ ofNat n * c + (1 : Q) * c :=
        add_congr ih (eqv_symm (one_mul c))
      have h2 : ofNat n * c + (1 : Q) * c ≈ (ofNat n + 1) * c :=
        eqv_symm (add_mul_right (ofNat n) 1 c)
      have h3 : ofNat n + (1 : Q) ≈ ofNat (n + 1) := by
        change ((n : Int) * 1 + 1 * 1) * 1 = ((n + 1 : Nat) : Int) * ((1 * 1 : Nat) : Int)
        omega
      exact eqv_trans h1 (eqv_trans h2 (mul_congr h3 (eqv_refl c)))

theorem sumFin_mul_right : ∀ {n : Nat} (f : Fin n → Q) (c : Q),
    sumFin (fun i => f i * c) ≈ sumFin f * c
  | 0, _, c => eqv_symm (zero_mul c)
  | n + 1, f, c => by
      unfold sumFin
      have ih := sumFin_mul_right (fun i : Fin n => f i.castSucc) c
      exact eqv_trans (add_congr ih (eqv_refl _)) (eqv_symm (add_mul_right _ _ _))

theorem sumFin_div_self {n : Nat} (f : Fin n → Q) (hpos : (0 : Q) < sumFin f) :
    sumFin (fun i => f i / sumFin f) ≈ 1 := by
  have h1 : sumFin (fun i => f i * inv (sumFin f)) ≈ sumFin f * inv (sumFin f) :=
    sumFin_mul_right f (inv (sumFin f))
  exact eqv_trans h1 (div_self_eqv_one hpos)

theorem abs_le_iff (a b : Q) : a.abs ≤ b ↔ (-b ≤ a ∧ a ≤ b) := by
  change (a.num.natAbs : Int) * b.denInt ≤ b.num * a.denInt ↔
         ((-b.num) * a.denInt ≤ a.num * b.denInt ∧ a.num * b.denInt ≤ b.num * a.denInt)
  rw [Int.neg_mul]
  have hda : (0 : Int) < a.denInt := denInt_pos a
  have hdb : (0 : Int) < b.denInt := denInt_pos b
  by_cases h : 0 ≤ a.num
  · rw [Int.natAbs_of_nonneg h]
    constructor
    · intro hle
      refine ⟨?_, hle⟩
      have h0 : 0 ≤ a.num * b.denInt := Int.mul_nonneg h (Int.le_of_lt hdb)
      omega
    · intro ⟨_, hle⟩; exact hle
  · have hneg : a.num < 0 := by omega
    rw [Int.ofNat_natAbs_of_nonpos (Int.le_of_lt hneg), Int.neg_mul]
    constructor
    · intro hle
      refine ⟨?_, ?_⟩
      · omega
      · have h0 : 0 < (-a.num) * b.denInt := Int.mul_pos (by omega) hdb
        rw [Int.neg_mul] at h0
        omega
    · intro ⟨h1, _⟩
      omega

theorem abs_congr {x y : Q} (hxy : x ≈ y) : x.abs ≈ y.abs := by
  change (x.num.natAbs : Int) * y.denInt = (y.num.natAbs : Int) * x.denInt
  have hna : (x.num * y.denInt).natAbs = (y.num * x.denInt).natAbs := congrArg Int.natAbs hxy
  simp only [denInt, Int.natAbs_mul, Int.natAbs_natCast] at hna
  have hna' : ((x.num.natAbs * y.den : Nat) : Int) = ((y.num.natAbs * x.den : Nat) : Int) :=
    congrArg Int.ofNat hna
  simpa [Int.natCast_mul, denInt] using hna'

theorem abs_mul (a b : Q) : (a * b).abs ≈ a.abs * b.abs := by
  change ((a.num * b.num).natAbs : Int) * ((a.den * b.den : Nat) : Int) =
         ((a.num.natAbs : Int) * (b.num.natAbs : Int)) * ((a.den * b.den : Nat) : Int)
  rw [Int.natAbs_mul, Int.natCast_mul]

theorem abs_sub_mul_factor (s a b : Q) (hs : (0 : Q) ≤ s) :
    (s * a - s * b).abs ≈ s * (a - b).abs := by
  have h1 : s * a - s * b ≈ s * (a - b) := by
    change ((s.num * a.num) * ((s.den * b.den : Nat) : Int) - (s.num * b.num) * ((s.den * a.den : Nat) : Int)) *
             ((s.den * (a.den * b.den) : Nat) : Int) =
           (s.num * (a.num * b.denInt - b.num * a.denInt)) * (((s.den * a.den) * (s.den * b.den) : Nat) : Int)
    simp only [Int.natCast_mul, denInt]
    rw [Int.sub_mul, Int.mul_sub, Int.sub_mul]
    have e1 : s.num * a.num * (↑s.den * ↑b.den) * (↑s.den * (↑a.den * ↑b.den)) =
              s.num * (a.num * ↑b.den) * (↑s.den * ↑a.den * (↑s.den * ↑b.den)) := by
      simp [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
    have e2 : s.num * b.num * (↑s.den * ↑a.den) * (↑s.den * (↑a.den * ↑b.den)) =
              s.num * (b.num * ↑a.den) * (↑s.den * ↑a.den * (↑s.den * ↑b.den)) := by
      simp [Int.mul_assoc, Int.mul_left_comm]
    rw [e1, e2]
  have hsabs : s.abs ≈ s := by
    rw [zero_le_iff] at hs
    change (s.num.natAbs : Int) * s.denInt = s.num * s.denInt
    rw [Int.natAbs_of_nonneg hs]
  exact eqv_trans (abs_congr h1) (eqv_trans (abs_mul s (a - b)) (mul_congr hsabs (eqv_refl _)))

theorem pow2_pos (e : Int) : (0 : Q) < pow2 e := by
  unfold pow2
  by_cases h : e ≥ 0
  · simp only [h, ↓reduceIte, zero_lt_iff]
    have hp : 0 < 2 ^ e.toNat := Nat.pow_pos (by decide)
    omega
  · simp only [h, ↓reduceIte, zero_lt_iff]
    change (0 : Int) < 1
    decide

theorem pow2_le_pow2_of_le {e1 e2 : Int} (h : e1 ≤ e2) : pow2 e1 ≤ pow2 e2 := by
  unfold pow2
  by_cases h1 : e1 ≥ 0
  · have h2 : e2 ≥ 0 := by omega
    simp only [h1, h2, ↓reduceIte]
    change ((2 ^ e1.toNat : Nat) : Int) * 1 ≤ ((2 ^ e2.toNat : Nat) : Int) * 1
    have hnat : e1.toNat ≤ e2.toNat := by omega
    have hp : 2 ^ e1.toNat ≤ 2 ^ e2.toNat := Nat.pow_le_pow_right (by decide) hnat
    omega
  · by_cases h2 : e2 ≥ 0
    · simp only [h1, h2, ↓reduceIte]
      change (1 : Int) * 1 ≤ ((2 ^ e2.toNat : Nat) : Int) * ((2 ^ (-e1).toNat : Nat) : Int)
      have hp1 : 1 ≤ 2 ^ (-e1).toNat := Nat.pow_pos (by decide)
      have hp2 : 1 ≤ 2 ^ e2.toNat := Nat.pow_pos (by decide)
      have hm : 1 * 1 ≤ (2 ^ e2.toNat) * (2 ^ (-e1).toNat) := Nat.mul_le_mul hp2 hp1
      omega
    · simp only [h1, h2, ↓reduceIte]
      change (1 : Int) * ((2 ^ (-e2).toNat : Nat) : Int) ≤ (1 : Int) * ((2 ^ (-e1).toNat : Nat) : Int)
      have hnat : (-e2).toNat ≤ (-e1).toNat := by omega
      have hp : 2 ^ (-e2).toNat ≤ 2 ^ (-e1).toNat := Nat.pow_le_pow_right (by decide) hnat
      omega

/-- Exact IEEE-754 binary32 positive normal representability:
    `x` equals `k * 2^e` with valid normal ULP exponent `-149 ≤ e ≤ 104`
    (representing `[2^-126, (2^24 - 1) * 2^104]`) and 24-bit normal significand
    `2^23 = 8388608 ≤ k < 16777216 = 2^24`. -/
def isExactBinary32Normal (x : Q) (e k : Int) : Prop :=
  (-149 : Int) ≤ e ∧ e ≤ 104 ∧
  (8388608 : Int) ≤ k ∧ k < 16777216 ∧
  x ≈ Q.ofInt k * Q.pow2 e

/-- Exact IEEE-754 binary32 positive normal round-to-nearest-ties-to-even certifier:
    `r = k * 2^e` is the exact IEEE-754 binary32 RN-even rounding of `v` in normal binade `e` iff:
    1. `-149 ≤ e ≤ 104` (valid binary32 normal ULP exponent),
    2. `v` lies in the normal binade `[2^23 * 2^e, 2^24 * 2^e)`,
    3. `2^23 ≤ k ≤ 2^24` (with `k = 2^24 → e < 104` so carry-out stays finite normal `2^23 * 2^(e+1)`),
    4. `|v - k * 2^e| ≤ 2^(e - 1)` (nearest representable binary32 grid point),
    5. exact midpoint tie breaks to even significand: `|v - k * 2^e| ≈ 2^(e - 1) → k % 2 = 0`. -/
def isIEEE754Binary32RNEven (v : Q) (e k : Int) : Prop :=
  (-149 : Int) ≤ e ∧ e ≤ 104 ∧
  (8388608 : Int) ≤ k ∧ k ≤ 16777216 ∧
  (k = 16777216 → e < 104) ∧
  Q.ofInt 8388608 * Q.pow2 e ≤ v ∧ v < Q.ofInt 16777216 * Q.pow2 e ∧
  (v - Q.ofInt k * Q.pow2 e).abs ≤ Q.pow2 (e - 1) ∧
  ((v - Q.ofInt k * Q.pow2 e).abs ≈ Q.pow2 (e - 1) → k % 2 = 0)

end Q
end Microscaling
