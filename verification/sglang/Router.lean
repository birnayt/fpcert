import Captured


namespace SGL

/- This small decoder accepts two concrete SSA normalizers, not general MLIR.
   Its input boundary is the eight post-mask scores %24 or %34. We validate
   the reduction region, denominator operands, lane masks and stored value.
   The unrelated shared-expert division is outside the data slice. -/
inductive Instr where
  | reduce | bias | splat | divide
  deriving DecidableEq

open Instr

def rangeLine := "    %3 = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32>"
def argsLine := "    ^bb0(%arg6: f32, %arg7: f32):"
def endLine := "    }) : (tensor<8xf32>) -> f32"

def decode (ir : List String) : Option (List Instr) :=
  if ir[2]? == some "    %cst = arith.constant 9.99999968E-21 : f32" &&
      ir[9]? == some "    %cst_5 = arith.constant dense<8> : tensor<8xi32>" &&
      (ir.drop 14).take 3 == [rangeLine,
        "    %4 = arith.cmpi slt, %3, %cst_5 : tensor<8xi32>",
        "    %5 = arith.cmpi sge, %3, %cst_5 : tensor<8xi32>"] &&
      (ir.drop 46).take 5 == [
        "    %35 = \"tt.reduce\"(%34) <{axis = 0 : i32}> ({", argsLine,
        "      %49 = arith.addf %arg6, %arg7 : f32",
        "      tt.reduce.return %49 : f32", endLine] &&
      (ir.drop 52).take 3 == [
        "    %37 = arith.addf %35, %cst : f32",
        "    %38 = tt.splat %37 : f32 -> tensor<8xf32>",
        "    %39 = arith.divf %34, %38 : tensor<8xf32>"] &&
      ir[56]? == some "    %41 = arith.select %5, %40, %39 : tensor<8xi1>, tensor<8xf32>" &&
      ir[62]? == some "    tt.store %46, %41, %4 : tensor<8x!tt.ptr<f32>>" then
    some [reduce, bias, splat, divide]
  else if ir[7]? == some "    %cst_3 = arith.constant dense<8> : tensor<8xi32>" &&
      (ir.drop 12).take 3 == [rangeLine,
        "    %4 = arith.cmpi slt, %3, %cst_3 : tensor<8xi32>",
        "    %5 = arith.cmpi sge, %3, %cst_3 : tensor<8xi32>"] &&
      (ir.drop 34).take 5 == [
        "    %25 = \"tt.reduce\"(%24) <{axis = 0 : i32}> ({", argsLine,
        "      %38 = arith.addf %arg6, %arg7 : f32",
        "      tt.reduce.return %38 : f32", endLine] &&
      (ir.drop 40).take 2 == [
        "    %27 = tt.splat %25 : f32 -> tensor<8xf32>",
        "    %28 = arith.divf %24, %27 : tensor<8xf32>"] &&
      ir[43]? == some "    %30 = arith.select %5, %29, %28 : tensor<8xi1>, tensor<8xf32>" &&
      ir[49]? == some "    tt.store %35, %30, %4 : tensor<8x!tt.ptr<f32>>" then
    some [reduce, splat, divide]
  else none

/-- Scalar semantics are parameters. No associativity or rounding assumption here. -/
structure Ops (α β : Type) where
  sum : List α → α
  add : α → α → α
  eps : α
  div : α → α → β

inductive Reg (α β : Type) where
  | empty | scalar (v : α) | broadcast (v : α) | result (xs : List β)

def step {α β : Type} (m : Ops α β) (xs : List α) : Reg α β → Instr → Reg α β
  | .empty, .reduce => .scalar (m.sum xs)
  | .scalar d, .bias => .scalar (m.add d m.eps)
  | .scalar d, .splat => .broadcast d
  | .broadcast d, .divide => .result (xs.map (fun x => m.div x d))
  | _, _ => .empty

def execute {α β : Type} (m : Ops α β) (ir : List String) (xs : List α) : Reg α β :=
  match decode ir with
  | none => .empty
  | some code => code.foldl (step m xs) .empty

set_option maxRecDepth 8192
set_option maxHeartbeats 2000000

theorem decodeBase : decode baseIR = some [reduce, splat, divide] := by decide +kernel
theorem decodePatch : decode patchIR = some [reduce, bias, splat, divide] := by decide +kernel

theorem base_refines {α β : Type} (m : Ops α β) (xs : List α) :
    execute m baseIR xs = .result (xs.map (fun x => m.div x (m.sum xs))) := by
  unfold execute
  rw [decodeBase]
  rfl

theorem patch_refines {α β : Type} (m : Ops α β) (xs : List α) :
    execute m patchIR xs = .result (xs.map (fun x => m.div x (m.add (m.sum xs) m.eps))) := by
  unfold execute
  rw [decodePatch]
  rfl

/-- Every nonnegative finite binary32 number is an integer multiple of 2^-149. -/
def units (w : Nat) : Nat :=
  let e := w / 8388608
  let f := w % 8388608
  if e == 0 then f else (8388608 + f) * 2^(e-1)

def eps : Nat := units 0x1e3ce508

/-- 10^-20 lies strictly between the midpoints of the adjacent FP32 values.
    All three encodings are positive normals in the same binade. -/
theorem epsilon_rounding :
    eps = 1547425 * 2^62 ∧
    (units 0x1e3ce507 + eps) * 10^20 < 2 * 2^149 ∧
    2 * 2^149 < (eps + units 0x1e3ce509) * 10^20 := by decide +kernel

/-- Nonnegative scores in units of 2^-149. The division result is a fraction
    (numerator, denominator). A zero denominator represents an invalid ratio.
    This interpretation has no intermediate rounding. -/
def exactOps : Ops Nat (Nat × Nat) := ⟨List.sum, Nat.add, eps, Prod.mk⟩

def row (xs : List Nat) (d : Nat) := xs.map (fun x => (x, d))

theorem base_zero : execute exactOps baseIR (List.replicate 8 0) =
    .result (List.replicate 8 (0, 0)) := by
  rw [base_refines]
  rfl

theorem patch_zero : execute exactOps patchIR (List.replicate 8 0) =
    .result (List.replicate 8 (0, eps)) := by
  rw [patch_refines]
  rfl

/-- For every list of nonnegative scores the common denominator is positive.
    The numerator of the total mass is the sum of input scores. The missing
    numerator is exactly eps. -/
theorem mass (xs : List Nat) :
    ∃ ys : List (Nat × Nat), execute exactOps patchIR xs = .result ys ∧
      (∀ y ∈ ys, y.2 = xs.sum + eps ∧ 0 < y.2) ∧
      (ys.map Prod.fst).sum = xs.sum ∧
      (ys.map Prod.fst).sum < xs.sum + eps ∧
      (xs.sum + eps) - (ys.map Prod.fst).sum = eps := by
  have hp : 0 < eps := by decide +kernel
  refine ⟨row xs (xs.sum + eps), patch_refines exactOps xs, ?_, ?_⟩
  · intro y hy
    obtain ⟨x, _, rfl⟩ := List.mem_map.mp hy
    exact ⟨rfl, Nat.add_pos_right _ hp⟩
  · have h : (row xs (xs.sum + eps)).map Prod.fst = xs := by
      simp [row, List.map_map, Function.comp_def]
    rw [h]
    exact ⟨rfl, Nat.lt_add_of_pos_right hp, Nat.add_sub_cancel_left _ _⟩

/-- For mass s/(s+eps), deficit ≤ 10^-5 iff s ≥ 99999 eps.
    Compare by cross multiplication with the strictly positive denominator. -/
theorem deficit_bound (s : Nat) :
    (s + eps) * 99999 ≤ s * 100000 ↔ eps * 99999 ≤ s := by
  rw [Nat.add_mul, show s * 100000 = s * 99999 + s from Nat.mul_succ s 99999,
      Nat.add_le_add_iff_left]


def good (row : List Nat) : Bool := row.length == 8 && row.all (· < 0x7f800000)
def nanRow (row : List Nat) : Bool :=
  row.length == 8 && row.all (fun w => w < 2^32 && w % 2^31 > 0x7f800000)
def nearOne (row : List Nat) : Bool :=
  let m := (row.map units).sum * 100000
  decide (99999 * 2^149 ≤ m ∧ m ≤ 100001 * 2^149)

/-- Facts about the recorded bits only. Exact integer tests avoid host FP summation. -/
theorem observations :
    baseWords.map nanRow = [true,true,true,true,false,false,false,false,false,true] ∧
    patchWords.all good = true ∧
    patchWords[0]? = some (List.replicate 8 0x3e000000) ∧
    patchWords[2]? = some (List.replicate 8 0x3c88e1e4) ∧
    patchWords[3]? = some (List.replicate 8 0) ∧
    patchWords.map nearOne = [true,true,false,false,true,true,true,true,true,true] := by
  decide +kernel

end SGL
