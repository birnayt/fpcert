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

/- One active lane. Scalar operations, including transcendental functions,
   comparisons and rounding behavior, remain parameters of this semantics.
   Registers 0, 1, 2 denote the literal zero, one and half. Input is %15. -/
structure MathOps (α : Type) where
  zero : α
  one : α
  half : α
  add : α → α → α
  sub : α → α → α
  mul : α → α → α
  div : α → α → α
  maxnum : α → α → α
  abs : α → α
  exp : α → α
  log : α → α
  sqrt : α → α
  oeq : α → α → Bool
  ole : α → α → Bool

inductive Scalar where
  | abs | exp | log | sqrt | add | sub | mul | div | maxnum | oeq | ole | sel
  deriving DecidableEq

structure Assignment where
  dst : Nat
  op : Scalar
  a : Nat
  b : Nat
  c : Nat
  deriving DecidableEq

def readScore (s : String) : Option Assignment :=
  if s == "    %16 = arith.maxnumf %15, %cst_1 : tensor<8xf32>" then some ⟨16, .maxnum, 15, 0, 0⟩ else
  if s == "    %17 = math.absf %15 : tensor<8xf32>" then some ⟨17, .abs, 15, 0, 0⟩ else
  if s == "    %18 = arith.subf %cst_1, %17 : tensor<8xf32>" then some ⟨18, .sub, 0, 17, 0⟩ else
  if s == "    %19 = math.exp %18 : tensor<8xf32>" then some ⟨19, .exp, 18, 0, 0⟩ else
  if s == "    %20 = arith.addf %19, %cst : tensor<8xf32>" then some ⟨20, .add, 19, 1, 0⟩ else
  if s == "    %21 = math.log %20 : tensor<8xf32>" then some ⟨21, .log, 20, 0, 0⟩ else
  if s == "    %22 = arith.addf %16, %21 : tensor<8xf32>" then some ⟨22, .add, 16, 21, 0⟩ else
  if s == "    %23 = math.sqrt %22 : tensor<8xf32>" then some ⟨23, .sqrt, 22, 0, 0⟩ else
  if s == "    %16 = math.absf %15 : tensor<8xf32>" then some ⟨16, .abs, 15, 0, 0⟩ else
  if s == "    %17 = arith.subf %cst_3, %16 : tensor<8xf32>" then some ⟨17, .sub, 0, 16, 0⟩ else
  if s == "    %18 = math.exp %17 : tensor<8xf32>" then some ⟨18, .exp, 17, 0, 0⟩ else
  if s == "    %19 = arith.addf %18, %cst_1 : tensor<8xf32>" then some ⟨19, .add, 18, 1, 0⟩ else
  if s == "    %20 = arith.cmpf oeq, %19, %cst_1 : tensor<8xf32>" then some ⟨20, .oeq, 19, 1, 0⟩ else
  if s == "    %21 = math.log %19 : tensor<8xf32>" then some ⟨21, .log, 19, 0, 0⟩ else
  if s == "    %22 = arith.subf %19, %cst_1 : tensor<8xf32>" then some ⟨22, .sub, 19, 1, 0⟩ else
  if s == "    %23 = arith.divf %21, %22 : tensor<8xf32>" then some ⟨23, .div, 21, 22, 0⟩ else
  if s == "    %24 = arith.select %20, %cst_1, %23 : tensor<8xi1>, tensor<8xf32>" then some ⟨24, .sel, 20, 1, 23⟩ else
  if s == "    %25 = arith.cmpf ole, %15, %cst_3 : tensor<8xf32>" then some ⟨25, .ole, 15, 0, 0⟩ else
  if s == "    %26 = arith.mulf %15, %cst_0 : tensor<8xf32>" then some ⟨26, .mul, 15, 2, 0⟩ else
  if s == "    %27 = math.exp %26 : tensor<8xf32>" then some ⟨27, .exp, 26, 0, 0⟩ else
  if s == "    %28 = math.sqrt %24 : tensor<8xf32>" then some ⟨28, .sqrt, 24, 0, 0⟩ else
  if s == "    %29 = arith.mulf %27, %28 : tensor<8xf32>" then some ⟨29, .mul, 27, 28, 0⟩ else
  if s == "    %30 = arith.mulf %18, %24 : tensor<8xf32>" then some ⟨30, .mul, 18, 24, 0⟩ else
  if s == "    %31 = arith.addf %15, %30 : tensor<8xf32>" then some ⟨31, .add, 15, 30, 0⟩ else
  if s == "    %32 = math.sqrt %31 : tensor<8xf32>" then some ⟨32, .sqrt, 31, 0, 0⟩ else
  if s == "    %33 = arith.select %25, %29, %32 : tensor<8xi1>, tensor<8xf32>" then some ⟨33, .sel, 25, 29, 32⟩ else
  none

def baseOps : List Assignment := [
  ⟨16, .maxnum, 15, 0, 0⟩,
  ⟨17, .abs, 15, 0, 0⟩,
  ⟨18, .sub, 0, 17, 0⟩,
  ⟨19, .exp, 18, 0, 0⟩,
  ⟨20, .add, 19, 1, 0⟩,
  ⟨21, .log, 20, 0, 0⟩,
  ⟨22, .add, 16, 21, 0⟩,
  ⟨23, .sqrt, 22, 0, 0⟩]
def patchOps : List Assignment := [
  ⟨16, .abs, 15, 0, 0⟩,
  ⟨17, .sub, 0, 16, 0⟩,
  ⟨18, .exp, 17, 0, 0⟩,
  ⟨19, .add, 18, 1, 0⟩,
  ⟨20, .oeq, 19, 1, 0⟩,
  ⟨21, .log, 19, 0, 0⟩,
  ⟨22, .sub, 19, 1, 0⟩,
  ⟨23, .div, 21, 22, 0⟩,
  ⟨24, .sel, 20, 1, 23⟩,
  ⟨25, .ole, 15, 0, 0⟩,
  ⟨26, .mul, 15, 2, 0⟩,
  ⟨27, .exp, 26, 0, 0⟩,
  ⟨28, .sqrt, 24, 0, 0⟩,
  ⟨29, .mul, 27, 28, 0⟩,
  ⟨30, .mul, 18, 24, 0⟩,
  ⟨31, .add, 15, 30, 0⟩,
  ⟨32, .sqrt, 31, 0, 0⟩,
  ⟨33, .sel, 25, 29, 32⟩]

def decodeScore (ir : List String) : Option (List Assignment) :=
  if ir[2]? == some "    %cst = arith.constant dense<1.000000e+00> : tensor<8xf32>" &&
     ir[4]? == some "    %cst_1 = arith.constant dense<0.000000e+00> : tensor<8xf32>" &&
     ir[33]? == some "    %24 = arith.select %4, %23, %cst_1 : tensor<8xi1>, tensor<8xf32>" then
    ((ir.drop 25).take 8).mapM readScore
  else if ir[3]? == some "    %cst_0 = arith.constant dense<5.000000e-01> : tensor<8xf32>" &&
     ir[4]? == some "    %cst_1 = arith.constant dense<1.000000e+00> : tensor<8xf32>" &&
     ir[6]? == some "    %cst_3 = arith.constant dense<0.000000e+00> : tensor<8xf32>" &&
     ir[45]? == some "    %34 = arith.select %4, %33, %cst_3 : tensor<8xi1>, tensor<8xf32>" then
    ((ir.drop 27).take 18).mapM readScore
  else none

def scalarStep {α : Type} (m : MathOps α) (reg : (Nat → α) × (Nat → Bool))
    (i : Assignment) : (Nat → α) × (Nat → Bool) :=
  let a := reg.1 i.a
  let b := reg.1 i.b
  let write (v : α) := (fun k => if k == i.dst then v else reg.1 k, reg.2)
  let cmp (v : Bool) := (reg.1, fun k => if k == i.dst then v else reg.2 k)
  match i.op with
  | .abs => write (m.abs a)
  | .exp => write (m.exp a)
  | .log => write (m.log a)
  | .sqrt => write (m.sqrt a)
  | .add => write (m.add a b)
  | .sub => write (m.sub a b)
  | .mul => write (m.mul a b)
  | .div => write (m.div a b)
  | .maxnum => write (m.maxnum a b)
  | .oeq => cmp (m.oeq a b)
  | .ole => cmp (m.ole a b)
  | .sel => write (if reg.2 i.a then b else reg.1 i.c)

def lane {α : Type} (m : MathOps α) (ir : List String) (x : α) (dst : Nat) : Option α := do
  let code ← decodeScore ir
  let initial := fun k : Nat => if k == 15 then x else if k == 1 then m.one
                                else if k == 2 then m.half else m.zero
  return (code.foldl (scalarStep m) (initial, fun _ => false)).1 dst

def z {α : Type} (m : MathOps α) (x : α) := m.exp (m.sub m.zero (m.abs x))
def u {α : Type} (m : MathOps α) (x : α) := m.add (z m x) m.one
def ratio {α : Type} (m : MathOps α) (x : α) :=
  if m.oeq (u m x) m.one then m.one else m.div (m.log (u m x)) (m.sub (u m x) m.one)

theorem score_base {α : Type} (m : MathOps α) (x : α) :
    lane m baseIR x 23 = some (m.sqrt (m.add (m.maxnum x m.zero) (m.log (u m x)))) := by
  have h : decodeScore baseIR = some baseOps := by decide +kernel
  unfold lane
  rw [h]
  rfl

theorem score_patch {α : Type} (m : MathOps α) (x : α) :
    lane m patchIR x 33 = some (if m.ole x m.zero then
      m.mul (m.exp (m.mul x m.half)) (m.sqrt (ratio m x))
      else m.sqrt (m.add x (m.mul (z m x) (ratio m x)))) := by
  have h : decodeScore patchIR = some patchOps := by decide +kernel
  unfold lane
  rw [h]
  rfl

theorem rounded_tail {α : Type} (m : MathOps α) (x : α)
    (below : m.ole x m.zero = true) (clip : m.maxnum x m.zero = m.zero)
    (lost : u m x = m.one) (eq : m.oeq m.one m.one = true)
    (log : m.log m.one = m.zero) (add : m.add m.zero m.zero = m.zero)
    (sq0 : m.sqrt m.zero = m.zero) (sq1 : m.sqrt m.one = m.one)
    (mul : ∀ a, m.mul a m.one = a) :
    lane m baseIR x 23 = some m.zero ∧
    lane m patchIR x 33 = some (m.exp (m.mul x m.half)) := by
  rw [score_base, score_patch]
  simp only [ratio, below, lost, eq, clip, log, add, sq0, sq1, mul, ↓reduceIte, and_self]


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
