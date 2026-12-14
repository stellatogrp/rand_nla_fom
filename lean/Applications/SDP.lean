import Mathlib.Analysis.Matrix.Order
import Mathlib.Tactic

/-! The normal cone of the positive semidefinite cone in the trace pairing (§5). -/
namespace Applications.SDP
open Matrix
open scoped MatrixOrder
variable {n : Type*} [Fintype n] [DecidableEq n] {A Z : Matrix n n ℝ}

/-- Positive semidefinite matrices form a self-dual cone inside the symmetric matrices. -/
theorem self_dual (hA : A.IsHermitian) :
    A.PosSemidef ↔ ∀ X : Matrix n n ℝ, X.PosSemidef → 0 ≤ (A*X).trace := by
  constructor
  · intro ha X hx
    obtain ⟨Y,rfl⟩ := CStarAlgebra.nonneg_iff_eq_star_mul_self.mp hx.nonneg
    rw [← Matrix.mul_assoc, trace_mul_cycle, star_eq_conjTranspose]
    exact (ha.mul_mul_conjTranspose_same Y).trace_nonneg
  · intro h
    apply PosSemidef.of_dotProduct_mulVec_nonneg hA
    intro v
    have hv := h _ (posSemidef_vecMulVec_self_star v)
    simpa only [mul_vecMulVec,trace_vecMulVec,dotProduct_comm (A *ᵥ v)] using hv

/-- The effective domain is built into the normal cone, including the infeasible case. -/
def Normal (Z A : Matrix n n ℝ) : Prop :=
  Z.PosSemidef ∧ ∀ X : Matrix n n ℝ, X.PosSemidef → (A*(X-Z)).trace ≤ 0

theorem normal_iff (hA : A.IsHermitian) :
    Normal Z A ↔ Z.PosSemidef ∧ (-A).PosSemidef ∧ (A*Z).trace = 0 := by
  constructor
  · rintro ⟨hz,h⟩
    have hlo := h 0 PosSemidef.zero
    have hhi := h (Z+Z) (hz.add hz)
    simp only [zero_sub,mul_neg,trace_neg,neg_nonpos,add_sub_cancel_right] at hlo hhi
    have ht := le_antisymm hhi hlo
    refine ⟨hz,(self_dual hA.neg).mpr (fun X hx => ?_),ht⟩
    simpa only [mul_sub,trace_sub,ht,sub_zero,neg_mul,trace_neg,neg_nonneg] using h X hx
  · rintro ⟨hz,ha,ht⟩
    exact ⟨hz,fun X hx => by simpa only [mul_sub,trace_sub,ht,sub_zero,neg_mul,trace_neg,
      neg_nonneg] using (self_dual hA.neg).mp ha X hx⟩

theorem normal_posDef (hz : Z.PosDef) (hA : A.IsHermitian) : Normal Z A ↔ A = 0 := by
  constructor
  · intro h
    obtain ⟨_,ha,ht⟩ := (normal_iff hA).mp h
    obtain ⟨Y,hY,rfl⟩ := CStarAlgebra.isStrictlyPositive_iff_eq_star_mul_self.mp hz.isStrictlyPositive
    have he : (Y*(-A)*Yᴴ).trace = 0 := by
      simpa only [← star_eq_conjTranspose,neg_mul,mul_neg,trace_neg,neg_eq_zero,
        ← Matrix.mul_assoc,trace_mul_cycle A (star Y) Y] using ht
    have hy := (ha.mul_mul_conjTranspose_same Y).trace_eq_zero_iff.mp he
    have hYs : IsUnit Yᴴ := by simpa only [star_eq_conjTranspose] using hY.star
    simpa using hY.mul_right_inj.mp (hYs.mul_left_inj.mp (by simpa using hy : Y*(-A)*Yᴴ = Y*0*Yᴴ))
  · rintro rfl
    exact ⟨hz.posSemidef, by simp⟩

end Applications.SDP
