import microscaling

/-!
# Shared Trusted Definitions — Target 4: `online_softmax_and_rmsnorm_fp_safe`

**Scope note:**
- Online softmax rescaling, tile merge, and RMSNorm/LayerNorm universal bounds are formalized over
  exact rational `Q` with integer-scaled base-2 exponents `Q.pow2` (FlashAttention `exp2` scaling).
  Real-valued logits and `m = -∞` sentinel states are outside this rational model.
- The LayerNorm uncentered variance counterexample (`(4097.0f, 4097.5f)`) uses the full IEEE-754
  binary32 normal binade and RN-even certifiers (`Q.isExactBinary32Normal`, `Q.isIEEE754Binary32RNEven`)
  covering EVERY operation from inputs through the final Sterbenz subtraction (`16787456 - 16787458 = -2`).
-/

namespace KernelProofs.OnlineSoftmaxRMSNorm

open Microscaling

-- =============================================================================
-- Online Softmax (FlashAttention Base-2 Exponential Model)
-- =============================================================================

/-- Online-softmax rescaling factor `2^(m_old - m_new)`. -/
@[inline] def rescaleFactor (m_old m_new : Int) : Q :=
  Q.pow2 (m_old - m_new)

/-- Guarded softmax normalization preventing `0 / 0` on zero-denominator rows (`l = 0`). -/
def guardedNormalize (num denom : Q) : Q :=
  if (0 : Q) < denom then num / denom else (0 : Q)

/-- Online softmax state `(m, l, o)` tracking running max `m`, running normalizer `l`,
    and running weighted output numerator `o`. -/
structure OnlineState where
  m : Int
  l : Q
  o : Q

/-- FlashAttention online merge of two tiles `(m₁, l₁, o₁)` and `(m₂, l₂, o₂)`. -/
def onlineMerge (s1 s2 : OnlineState) : OnlineState :=
  let mNew := max s1.m s2.m
  let a1 := rescaleFactor s1.m mNew
  let a2 := rescaleFactor s2.m mNew
  { m := mNew
  , l := a1 * s1.l + a2 * s2.l
  , o := a1 * s1.o + a2 * s2.o }

-- =============================================================================
-- RMSNorm & LayerNorm
-- =============================================================================

/-- Exact mean of a non-empty vector `x : Fin (n + 1) → Q`. -/
def meanVec {n : Nat} (x : Fin (n + 1) → Q) : Q :=
  Q.sumFin x / Q.ofNat (n + 1)

/-- Exact mean of squares `E[x²] = (1 / (n + 1)) * ∑ x_i²`. -/
def meanSq {n : Nat} (x : Fin (n + 1) → Q) : Q :=
  Q.sumFin (fun i => x i * x i) / Q.ofNat (n + 1)

/-- RMSNorm denominator before `rsqrt`: `meanSq x + eps`. -/
def rmsDenom {n : Nat} (x : Fin (n + 1) → Q) (eps : Q) : Q :=
  meanSq x + eps

/-- Centered LayerNorm variance `E[(x - μ)²] = (1 / (n + 1)) * ∑ (x_i - μ)²`. -/
def centeredVar {n : Nat} (x : Fin (n + 1) → Q) : Q :=
  let mu := meanVec x
  Q.sumFin (fun i => (x i - mu) * (x i - mu)) / Q.ofNat (n + 1)

end KernelProofs.OnlineSoftmaxRMSNorm
