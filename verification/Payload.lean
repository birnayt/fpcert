import microscaling.Blocks

namespace FpcertReplay
open Microscaling

/-- Each element of an all-zero rational block receives the canonical positive
    zero nibble under the modeled quantizer, including when the scale is zero. -/
theorem canonical_zero_nibble (xs : Fin 16 → Q) (scale : BitVec 8) (g : Q)
    (finite : E4M3FN.isNaN scale = false) (zeros : ∀ i, xs i ≈ (0 : Q)) (i : Fin 16) :
    (NVFP4Block.quantize xs scale g).elems i = 0x0#4 := by
  unfold NVFP4Block.quantize
  dsimp only
  simp only [finite, Bool.false_eq_true, ↓reduceIte]
  split
  · let q := xs i / (E4M3FN.decode scale * g)
    have h0 : q.num = 0 := by
      change (xs i).num * (Q.inv _).num = 0
      rw [(Q.eqv_zero_iff (xs i)).mp (zeros i), Int.zero_mul]
    change E2M1.encodeRN q = 0x0#4
    unfold E2M1.encodeRN
    dsimp only
    have hnotlt : ¬(q < (0 : Q)) := by
      change ¬(q.num * 1 < 0 * q.denInt)
      rw [h0]
      omega
    simp only [hnotlt, ↓reduceIte]
    unfold E2M1.encodeMagRN
    have hle : q.abs ≤ Q.mk' 1 4 := by
      change (q.num.natAbs : Int) * 4 ≤ 1 * q.denInt
      rw [h0]
      have hd := Q.denInt_pos q
      omega
    simp only [hle, ↓reduceIte]
  · rfl

/-- Concatenating two modeled nibbles yields 0x00 for any pair of lanes. -/
theorem canonical_zero_byte (xs : Fin 16 → Q) (scale : BitVec 8) (g : Q)
    (finite : E4M3FN.isNaN scale = false) (zeros : ∀ i, xs i ≈ (0 : Q)) (i j : Fin 16) :
    ((NVFP4Block.quantize xs scale g).elems i ++
     (NVFP4Block.quantize xs scale g).elems j) = 0x00#8 := by
  rw [canonical_zero_nibble xs scale g finite zeros i,
      canonical_zero_nibble xs scale g finite zeros j]
  rfl

end FpcertReplay
