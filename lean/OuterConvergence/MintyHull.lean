import OuterConvergence.Resolvent
import Mathlib.Analysis.Convex.Combination

/-! Convex-hull estimate for Minty's range theorem. -/
namespace OuterConvergence
open scoped InnerProductSpace
open Finset

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

def mintyLift (B : E → Set E) : Set (E × ℝ) :=
  {v | ∃ x z, z ∈ B x ∧ v = (x-z, ⟪x,z⟫_ℝ)}

theorem minty_hull_bound {B : E → Set E} (hB : MonotoneGraph B) {p : E} {t : ℝ}
    (h : (p,t) ∈ convexHull ℝ (mintyLift B)) : -(‖p‖^2)/4 ≤ t := by
  obtain ⟨ι, _, w, v, hw, hsum, hv, he⟩ := mem_convexHull_iff_exists_fintype.mp h
  choose x z hz eq using hv
  simp only [eq] at he
  let m := ∑ i, w i • x i
  let n := ∑ i, w i • z i
  have hp : m-n = p := by simpa [m,n,Prod.fst_sum,smul_sub,sum_sub_distrib] using congrArg Prod.fst he
  have ht : ∑ i, w i * ⟪x i,z i⟫_ℝ = t := by simpa [Prod.snd_sum] using congrArg Prod.snd he
  have hl (v : E) : ∑ i, w i * ⟪x i,v⟫_ℝ = ⟪m,v⟫_ℝ := by simp [m,sum_inner,real_inner_smul_left]
  have hr (v : E) : ∑ i, w i * ⟪v,z i⟫_ℝ = ⟪v,n⟫_ℝ := by simp [n,inner_sum,real_inner_smul_right]
  have row (i) : ⟪x i,n⟫_ℝ + ⟪m,z i⟫_ℝ ≤ ⟪x i,z i⟫_ℝ + t := by
    have cross (j) : ⟪x i,z j⟫_ℝ + ⟪x j,z i⟫_ℝ ≤ ⟪x i,z i⟫_ℝ + ⟪x j,z j⟫_ℝ := by
      have H := hB (hz i) (hz j)
      simp only [inner_sub_left,inner_sub_right] at H
      linarith
    have H := sum_le_sum (s := univ) (fun j _ => mul_le_mul_of_nonneg_left (cross j) (hw j))
    simpa only [mul_add,sum_add_distrib,hl,hr,← sum_mul,hsum,one_mul,ht] using H
  have H := sum_le_sum (s := univ) (fun i _ => mul_le_mul_of_nonneg_left (row i) (hw i))
  simp only [mul_add,sum_add_distrib,hl,hr,ht,← sum_mul,hsum,one_mul] at H
  rw [← hp,norm_sub_sq_real]
  nlinarith [sq_nonneg ‖m+n‖,norm_add_sq_real m n]

end OuterConvergence
