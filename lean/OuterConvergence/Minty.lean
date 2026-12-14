import OuterConvergence.MintyHull
import Mathlib.Analysis.LocallyConvex.Separation

/-! Minty's full-range theorem on a real Hilbert space (§2, weak assumptions). -/
namespace OuterConvergence
open scoped InnerProductSpace
open Set
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]

private theorem minty_separator {B : E → Set E} (hm : MonotoneGraph B) :
    ∃ y : E, ∀ x z, z ∈ B x → 0 ≤ ⟪y-x,-y-z⟫_ℝ := by
  by_cases hne : (mintyLift B).Nonempty
  swap
  · exact ⟨0, fun x z hz => (hne ⟨_, x, z, hz, rfl⟩).elim⟩
  let U : Set (E × ℝ) := {p | p.2 < -(‖p.1‖^2)/4}
  have hconv : Convex ℝ U := by
    rintro ⟨x,s⟩ hs ⟨z,t⟩ ht a b ha hb hab
    change s < -(‖x‖^2)/4 at hs
    change t < -(‖z‖^2)/4 at ht
    change a*s + b*t < -(‖a • x + b • z‖^2)/4
    have hn : ‖a • x + b • z‖ ≤ a*‖x‖ + b*‖z‖ := by
      simpa [norm_smul,abs_of_nonneg ha,abs_of_nonneg hb] using norm_add_le (a • x) (b • z)
    have hid : (a*‖x‖+b*‖z‖)^2 = a*‖x‖^2+b*‖z‖^2-a*b*(‖x‖-‖z‖)^2 := by
      rw [show b = 1-a by linarith]; ring
    have hlt : a*s+b*t < a*(-(‖x‖^2)/4)+b*(-(‖z‖^2)/4) := by
      rcases ha.eq_or_lt with rfl | ha'
      · simpa [show b = 1 by linarith] using ht
      · exact add_lt_add_of_lt_of_le (mul_lt_mul_of_pos_left hs ha') (mul_le_mul_of_nonneg_left ht.le hb)
    nlinarith only [hlt, pow_le_pow_left₀ (norm_nonneg _) hn 2, hid,
      mul_nonneg (mul_nonneg ha hb) (sq_nonneg (‖x‖-‖z‖))]
  obtain ⟨L,c,hu,hg⟩ := geometric_hahn_banach_open hconv (isOpen_lt continuous_snd (by fun_prop))
    (convex_convexHull ℝ (mintyLift B)) (disjoint_left.mpr
      (fun ⟨p,t⟩ hp h => (not_lt_of_ge (minty_hull_bound hm h)) hp))
  let d := L (0,1)
  let l := L.comp (ContinuousLinearMap.inl ℝ E ℝ)
  have he (v : E) (t : ℝ) : L (v,t) = l v + t*d := by
    rw [show (v,t) = (v,0)+t • ((0,1) : E × ℝ) by simp, map_add, map_smul]; rfl
  obtain ⟨⟨p,t⟩,hp⟩ := hne
  let s := min t (-(‖p‖^2)/4)-1
  have h₁ := hu (p,s) (show s < -(‖p‖^2)/4 by dsimp [s]; linarith [min_le_right t (-(‖p‖^2)/4)])
  have h₂ := hg (p,t) (subset_convexHull ℝ _ hp)
  rw [he] at h₁ h₂
  have hd : 0 < d := by
    by_contra! hn
    have hs : s ≤ t := by dsimp [s]; linarith [min_le_left t (-(‖p‖^2)/4)]
    linarith [mul_le_mul_of_nonpos_right hs hn]
  let y := d⁻¹ • (InnerProductSpace.toDual ℝ E).symm l
  have hy (v : E) : l v = d*⟪y,v⟫_ℝ := by
    simp [y,real_inner_smul_left,InnerProductSpace.toDual_symm_apply,hd.ne']
  have hc (v : E) : l v - ‖v‖^2/4*d ≤ c := by
    by_contra! h
    have hlt : (c-l v)/d < -(‖v‖^2)/4 := (div_lt_iff₀ hd).mpr (by linarith)
    have hu' := hu (v,(c-l v)/d) hlt
    rw [he, div_mul_cancel₀ _ hd.ne'] at hu'; linarith
  have h := hc ((2:ℝ) • y)
  have hn : ‖(2:ℝ) • y‖ = 2*‖y‖ := by rw [norm_smul,Real.norm_eq_abs,abs_of_pos (by norm_num)]
  rw [hy,real_inner_smul_right,real_inner_self_eq_norm_sq,hn] at h
  refine ⟨y,fun x z hz => ?_⟩
  have hg' := hg _ (subset_convexHull ℝ _ (show (x-z,⟪x,z⟫_ℝ) ∈ mintyLift B from ⟨x,z,hz,rfl⟩))
  rw [he,hy] at hg'
  have hbound : ‖y‖^2 ≤ ⟪y,x-z⟫_ℝ + ⟪x,z⟫_ℝ := by
    apply le_of_mul_le_mul_left (a := d) _ hd
    nlinarith only [h,hg']
  simp only [inner_sub_left,inner_sub_right,inner_neg_right,real_inner_self_eq_norm_sq,
    real_inner_comm x y] at *
  linarith

theorem full_range_of_maximal {B : E → Set E} (hm : MaximalMonotoneGraph B) {γ : ℝ}
    (hγ : 0 < γ) (w : E) : ∃ x, Resolves B γ w x := by
  let T (p : E) : Set E := (γ • ·) '' B (p+w)
  have hT : MonotoneGraph T := by
    rintro p q _ _ ⟨z,hz,rfl⟩ ⟨v,hv,rfl⟩
    rw [← smul_sub,real_inner_smul_right]
    exact mul_nonneg hγ.le (by simpa only [add_sub_add_right_eq_sub] using hm.1 hz hv)
  obtain ⟨y,hy⟩ := minty_separator hT
  refine ⟨w+y, γ⁻¹ • (-y), hm.2 _ _ (fun x z hz => ?_), ?_⟩
  · have h := hy (x-w) (γ • z) ⟨z,by simpa using hz,rfl⟩
    have he : γ⁻¹ • (-y-γ • z) = γ⁻¹ • (-y)-z := by
      rw [smul_sub, smul_smul, inv_mul_cancel₀ hγ.ne', one_smul]
    rw [← he, real_inner_smul_right, show w+y-x = y-(x-w) by abel]
    exact mul_nonneg (inv_nonneg.mpr hγ.le) h
  · rw [smul_smul,mul_inv_cancel₀ hγ.ne',one_smul]; abel

theorem exists_resolvent {B : E → Set E} (hm : MaximalMonotoneGraph B) {γ : ℝ} (hγ : 0 < γ) :
    ∃ J : E → E, ∀ w, Resolves B γ w (J w) := Classical.axiomOfChoice (full_range_of_maximal hm hγ)

/-- Scaling the values by a positive stepsize preserves maximal monotonicity. -/
theorem maximal_scaled {B : E → Set E} (hm : MaximalMonotoneGraph B) {γ : ℝ} (hγ : 0 < γ) :
    MaximalMonotoneGraph (fun x => (γ • ·) '' B x) := by
  apply maximal_of_full_range zero_lt_one
  · rintro _ _ _ _ ⟨u,hu,rfl⟩ ⟨v,hv,rfl⟩
    rw [← smul_sub,real_inner_smul_right]
    exact mul_nonneg hγ.le (hm.1 hu hv)
  · intro w
    obtain ⟨x,z,hz,hw⟩ := full_range_of_maximal hm hγ w
    exact ⟨x,γ • z,⟨z,hz,rfl⟩,by simpa only [one_smul] using hw⟩

end OuterConvergence
