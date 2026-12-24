/-
  Formal soundness proofs for LoL-align local log-odds intra-protein distance scoring
  and upper-bound branch-and-bound pruning.

  Pure Lean 4 (no Mathlib, zero `sorry`, zero custom `axiom`s).

  Models the scaled fixed-point representation used by `src/lol_align.zig`:
    * `pairScore maxScore slope minScore da db`:
        symmetric, clamped piecewise-linear local log-odds score decreasing with
        absolute distance discrepancy `|da - db|`, upper-bounded by `maxScore`.
    * `weightedPairScore maxScore slope minScore w da db`:
        multiplies `pairScore` by a non-negative locality weight `0 <= w <= wMax`.
    * `totalScore`: sum of weighted pair scores over a list of aligned pairs.
    * `pruneSound`: if `curScore + remaining * (wMax * maxScore) < bestScore`,
      then no extension of length `<= remaining` can reach or beat `bestScore`.
    * `rowUpperBoundSound`: summing per-row upper bounds safely upper-bounds any
      matching that selects at most one pair per row.
-/

namespace LolAlignBounds

/-- Absolute difference of two integer distance values (in fixed-point units). -/
def absDiff (a b : Int) : Int :=
  if a >= b then a - b else b - a

theorem absDiff_symm (a b : Int) : absDiff a b = absDiff b a := by
  unfold absDiff
  omega

theorem absDiff_nonneg (a b : Int) : 0 ≤ absDiff a b := by
  unfold absDiff
  omega

theorem absDiff_self (a : Int) : absDiff a a = 0 := by
  unfold absDiff
  omega

/-- Local log-odds distance-pair score model:
    starts at `maxScore` for exact distance match (`da = db`), decreases linearly
    at rate `slope ≥ 0` with `|da - db|`, and is floored at `minScore`. -/
def pairScore (maxScore minScore slope da db : Int) : Int :=
  if maxScore - slope * absDiff da db < minScore then minScore
  else maxScore - slope * absDiff da db

/-- Weighted pair score with locality weight `w`. -/
def weightedPairScore (maxScore minScore slope w da db : Int) : Int :=
  w * pairScore maxScore minScore slope da db

/-- Helper: `slope * diff ≥ 0` when both factors are non-negative. -/
private theorem mul_nonneg_int {a b : Int} (ha : 0 ≤ a) (hb : 0 ≤ b) : 0 ≤ a * b := by
  have := Int.mul_nonneg ha hb
  exact this

/-- Symmetry: swapping structures A and B leaves the pair score unchanged. -/
theorem pairScore_symm (maxScore minScore slope da db : Int) :
    pairScore maxScore minScore slope da db =
    pairScore maxScore minScore slope db da := by
  unfold pairScore
  rw [absDiff_symm]

/-- Exact upper bound: when `minScore ≤ maxScore` and `0 ≤ slope`,
    `pairScore` never exceeds `maxScore`. -/
theorem pairScore_le_max (maxScore minScore slope da db : Int)
    (hminmax : minScore ≤ maxScore) (hslope : 0 ≤ slope) :
    pairScore maxScore minScore slope da db ≤ maxScore := by
  unfold pairScore
  have hdiff : 0 ≤ absDiff da db := absDiff_nonneg da db
  have hpen : 0 ≤ slope * absDiff da db := mul_nonneg_int hslope hdiff
  split <;> omega

/-- Exact attainment: matching distances achieve `maxScore` (when `minScore ≤ maxScore`). -/
theorem pairScore_self (maxScore minScore slope da : Int)
    (hminmax : minScore ≤ maxScore) :
    pairScore maxScore minScore slope da da = maxScore := by
  unfold pairScore
  rw [absDiff_self]
  simp only [Int.mul_zero, Int.sub_zero]
  by_cases h : maxScore < minScore <;> simp [h] <;> omega

/-- Monotonicity in distance discrepancy: smaller `|da - db|` yields a score
    at least as large as a larger discrepancy. -/
theorem pairScore_mono (maxScore minScore slope da db da' db' : Int)
    (hslope : 0 ≤ slope)
    (hle : absDiff da db ≤ absDiff da' db') :
    pairScore maxScore minScore slope da' db' ≤
    pairScore maxScore minScore slope da db := by
  unfold pairScore
  have hmul : slope * absDiff da db ≤ slope * absDiff da' db' :=
    Int.mul_le_mul_of_nonneg_left hle hslope
  split <;> split <;> omega

/-- Weighted pair score upper bound: if `0 ≤ w ≤ wMax` and `0 ≤ maxScore`,
    then `w * pairScore ≤ wMax * maxScore`. -/
theorem weightedPairScore_le_bound (maxScore minScore slope w wMax da db : Int)
    (hminmax : minScore ≤ maxScore)
    (hslope : 0 ≤ slope)
    (hmax_nonneg : 0 ≤ maxScore)
    (hw_nonneg : 0 ≤ w)
    (hw_le : w ≤ wMax) :
    weightedPairScore maxScore minScore slope w da db ≤ wMax * maxScore := by
  unfold weightedPairScore
  have hs : pairScore maxScore minScore slope da db ≤ maxScore :=
    pairScore_le_max maxScore minScore slope da db hminmax hslope
  have h1 : w * pairScore maxScore minScore slope da db ≤ w * maxScore :=
    Int.mul_le_mul_of_nonneg_left hs hw_nonneg
  have h2 : w * maxScore ≤ wMax * maxScore :=
    Int.mul_le_mul_of_nonneg_right hw_le hmax_nonneg
  omega

/-- A single scored distance-pair observation `(w, da, db)`. -/
structure PairObs where
  w  : Int
  da : Int
  db : Int

/-- All observations satisfy the locality-weight invariant `0 ≤ w ≤ wMax`. -/
def allValidWeights (wMax : Int) : List PairObs → Prop
  | [] => True
  | p :: ps => (0 ≤ p.w ∧ p.w ≤ wMax) ∧ allValidWeights wMax ps

/-- Total local log-odds score over a list of distance-pair observations. -/
def totalScore (maxScore minScore slope : Int) : List PairObs → Int
  | [] => 0
  | p :: ps =>
      weightedPairScore maxScore minScore slope p.w p.da p.db +
      totalScore maxScore minScore slope ps

/-- Global additive upper bound: `totalScore ps ≤ ps.length * (wMax * maxScore)`. -/
theorem totalScore_le_length_bound (maxScore minScore slope wMax : Int)
    (ps : List PairObs)
    (hminmax : minScore ≤ maxScore)
    (hslope : 0 ≤ slope)
    (hmax_nonneg : 0 ≤ maxScore)
    (hvalid : allValidWeights wMax ps) :
    totalScore maxScore minScore slope ps ≤ (ps.length : Int) * (wMax * maxScore) := by
  induction ps with
  | nil =>
      simp [totalScore]
  | cons p rest ih =>
      obtain ⟨⟨hw0, hwm⟩, hrest⟩ := hvalid
      have hhead : weightedPairScore maxScore minScore slope p.w p.da p.db ≤ wMax * maxScore :=
        weightedPairScore_le_bound maxScore minScore slope p.w wMax p.da p.db
          hminmax hslope hmax_nonneg hw0 hwm
      have htail := ih hrest
      simp only [totalScore, List.length_cons]
      have hlen : ((rest.length + 1 : Nat) : Int) * (wMax * maxScore) =
          wMax * maxScore + (rest.length : Int) * (wMax * maxScore) := by
        push_cast
        rw [Int.add_mul, Int.one_mul]
        omega
      omega

/-- Branch-and-bound pruning soundness:
    If the partial score plus the optimistic bound for at most `remaining` unseen pairs
    is strictly below `bestScore`, then NO valid completion can attain `bestScore`. -/
theorem pruning_sound (maxScore minScore slope wMax curScore bestScore : Int)
    (remaining : Nat)
    (ext : List PairObs)
    (hminmax : minScore ≤ maxScore)
    (hslope : 0 ≤ slope)
    (hmax_nonneg : 0 ≤ maxScore)
    (hwMax_nonneg : 0 ≤ wMax)
    (hvalid : allValidWeights wMax ext)
    (hlen : ext.length ≤ remaining)
    (hprune : curScore + (remaining : Int) * (wMax * maxScore) < bestScore) :
    curScore + totalScore maxScore minScore slope ext < bestScore := by
  have htot := totalScore_le_length_bound maxScore minScore slope wMax ext
    hminmax hslope hmax_nonneg hvalid
  have hbound_nonneg : 0 ≤ wMax * maxScore := mul_nonneg_int hwMax_nonneg hmax_nonneg
  have hcast : (ext.length : Int) ≤ (remaining : Int) := by omega
  have hmul : (ext.length : Int) * (wMax * maxScore) ≤ (remaining : Int) * (wMax * maxScore) :=
    Int.mul_le_mul_of_nonneg_right hcast hbound_nonneg
  omega

/-- Row-wise upper bound soundness for DP / seed screening:
    Given a list of `(actualScore, rowUpperBound)` pairs where each `actual ≤ rowUB`,
    the total score is bounded above by the sum of row upper bounds. -/
def sumFst : List (Int × Int) → Int
  | [] => 0
  | (s, _) :: xs => s + sumFst xs

def sumSnd : List (Int × Int) → Int
  | [] => 0
  | (_, u) :: xs => u + sumSnd xs

def allLe : List (Int × Int) → Prop
  | [] => True
  | (s, u) :: xs => s ≤ u ∧ allLe xs

theorem row_upper_bound_sound (rows : List (Int × Int)) (h : allLe rows) :
    sumFst rows ≤ sumSnd rows := by
  induction rows with
  | nil =>
      simp [sumFst, sumSnd]
  | cons p rest ih =>
      obtain ⟨hhead, hrest⟩ := h
      have htail := ih hrest
      simp only [sumFst, sumSnd]
      omega

/-- Exactness when matching two identical distance profiles (all discrepancies = 0). -/
def allZeroDiff : List PairObs → Prop
  | [] => True
  | p :: ps => p.da = p.db ∧ allZeroDiff ps

def sumWeights : List PairObs → Int
  | [] => 0
  | p :: ps => p.w + sumWeights ps

theorem totalScore_identical (maxScore minScore slope : Int)
    (ps : List PairObs)
    (hminmax : minScore ≤ maxScore)
    (hid : allZeroDiff ps) :
    totalScore maxScore minScore slope ps = sumWeights ps * maxScore := by
  induction ps with
  | nil =>
      simp [totalScore, sumWeights]
  | cons p rest ih =>
      obtain ⟨heq, hrest⟩ := hid
      simp only [totalScore, sumWeights, weightedPairScore]
      rw [heq, pairScore_self maxScore minScore slope p.db hminmax, ih hrest]
      rw [Int.add_mul]

/-- Seed pruning soundness using row upper bounds:
    If `sumSnd remainingRows + curScore < bestScore`, no valid selection beats `bestScore`. -/
theorem row_pruning_sound (curScore bestScore : Int) (rows : List (Int × Int))
    (h : allLe rows)
    (hprune : curScore + sumSnd rows < bestScore) :
    curScore + sumFst rows < bestScore := by
  have hle := row_upper_bound_sound rows h
  omega

-- Explicit axiom audit (must show only standard Lean axioms or none).
#print axioms pairScore_symm
#print axioms pairScore_le_max
#print axioms pairScore_mono
#print axioms totalScore_le_length_bound
#print axioms pruning_sound
#print axioms row_upper_bound_sound
#print axioms totalScore_identical
#print axioms row_pruning_sound

end LolAlignBounds
