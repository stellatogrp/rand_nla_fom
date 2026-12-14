import Paper.ApplicationPrimitives
import Applications.ADMMResolvent
import Applications.ConvexProx

/-! Attainment of the two convex ADMM subproblems, and maximality of their reduced graphs. -/
namespace Applications.ADMM
open OuterConvergence Applications.ConvexProx
open scoped InnerProductSpace

variable {X Y : Type*} [NormedAddCommGroup X] [InnerProductSpace ℝ X]
  [NormedAddCommGroup Y] [InnerProductSpace ℝ Y]

theorem Objective.slope_monotone (f : Objective X) {c : ℝ} (hc : 0 < c) :
    MonotoneGraph (f.slope c) := by
  intro x y a b ha hb
  have h := ConvexProx.monotone ha hb
  rw [← smul_sub, real_inner_smul_right] at h
  exact nonneg_of_mul_nonneg_right h hc

omit [InnerProductSpace ℝ X] in
private theorem shift_bound (u v : X) : ‖u‖^2 ≤ 2*(‖u-v‖^2+‖v‖^2) := by
  have h : ‖u‖ ≤ ‖u-v‖+‖v‖ := by simpa using norm_add_le (u-v) v
  nlinarith [pow_le_pow_left₀ (norm_nonneg _) h 2, sq_nonneg (‖u-v‖-‖v‖)]

private theorem along_line (u v : X) (s : ℝ) :
    ‖u+s • v‖^2 = ‖u‖^2 + 2*s*⟪u,v⟫_ℝ + s^2*‖v‖^2 := by
  rw [norm_add_sq_real, real_inner_smul_right, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]
  ring

variable [FiniteDimensional ℝ X] [FiniteDimensional ℝ Y]

omit [FiniteDimensional ℝ Y] in
private theorem quadratic_coercive (E : X →L[ℝ] Y) (w : Y) (t : X)
    {c r : ℝ} (hc : 0 < c) (hr : r ≠ 0 ∨ Function.Injective E) :
    ∃ m > (0 : ℝ), ∃ b : ℝ, ∀ x, m*‖x‖^2-b ≤ c/2*(‖E x-w‖^2+r^2*‖x-t‖^2) := by
  rcases hr with hr | hi
  · refine ⟨c*r^2/4, by positivity, c*r^2/2*‖t‖^2, fun x => ?_⟩
    nlinarith [mul_le_mul_of_nonneg_left (shift_bound x t) (mul_nonneg hc.le (sq_nonneg r)),
      mul_nonneg hc.le (sq_nonneg ‖E x-w‖)]
  · obtain ⟨K,hK,h⟩ := E.toLinearMap.injective_iff_antilipschitz.mp hi
    have hK' : 0 < (K:ℝ) := by exact_mod_cast hK
    refine ⟨c/(4*(K:ℝ)^2), by positivity, c/2*‖w‖^2, fun x => ?_⟩
    have hk : ‖x‖ ≤ K*‖E x‖ := by simpa using h.le_mul_dist x 0
    have hnorm : ‖x‖^2 / (K:ℝ)^2 ≤ ‖E x‖^2 := (div_le_iff₀ (by positivity)).2 (by
      simpa [mul_pow, mul_comm] using pow_le_pow_left₀ (norm_nonneg x) hk 2)
    have hh := mul_le_mul_of_nonneg_left (hnorm.trans (shift_bound (E x) w)) hc.le
    have hr₀ := mul_nonneg (mul_nonneg hc.le (sq_nonneg r)) (sq_nonneg ‖x-t‖)
    calc
      _ = c/4*(‖x‖^2/(K:ℝ)^2)-c/2*‖w‖^2 := by ring
      _ ≤ _ := by linarith

/-- First proximal inclusion for ρ=r²>0 or for full column rank E. -/
theorem Objective.first_optimal (f : Objective X) (E : X →L[ℝ] Y) {c r : ℝ}
    (hc : 0 < c) (hr : r ≠ 0 ∨ Function.Injective E) (w : Y) (t : X) :
    ∃ x, ∃ a ∈ f.slope c x, a + E.adjoint (E x-w) + r^2 • (x-t) = 0 := by
  let q (x : X) := c/2*(‖E x-w‖^2+r^2*‖x-t‖^2)
  obtain ⟨m,hm,b,hb⟩ := quadratic_coercive E w t hc hr
  obtain ⟨x,hx,hmin⟩ := minimum f.proper f.convex f.closed (q := q)
    (by dsimp [q]; fun_prop) hm hb
  let d := E.adjoint (E x-w) + r^2 • (x-t)
  refine ⟨x,-d,?_, by dsimp [d]; abel⟩
  change c • -d ∈ subgradient f.dom f.val x
  rw [smul_neg]
  apply optimality f.convex hx hmin
  intro v
  refine ⟨c/2*(‖E v‖^2+r^2*‖v‖^2), fun s => ?_⟩
  dsimp [q,d]
  rw [map_add, map_smul, show E x+s • E v-w = (E x-w)+s • E v by abel,
    show x+s • v-t = (x-t)+s • v by abel, along_line, along_line,
    real_inner_smul_left, inner_add_left, real_inner_smul_left, E.adjoint_inner_left]
  ring

theorem Objective.first_unique (f : Objective X) (E : X →L[ℝ] Y) {c r : ℝ}
    (hc : 0 < c) (hr : r ≠ 0 ∨ Function.Injective E) {w : Y} {t x y a b : X}
    (ha : a ∈ f.slope c x) (hb : b ∈ f.slope c y)
    (hx : a + E.adjoint (E x-w) + r^2 • (x-t) = 0)
    (hy : b + E.adjoint (E y-w) + r^2 • (y-t) = 0) : x = y := by
  have hd : a-b = -E.adjoint (E (x-y)) - r^2 • (x-y) := by
    simp only [map_sub,smul_sub] at *
    linear_combination (norm := abel) hx-hy
  have H := f.slope_monotone hc ha hb
  rw [hd,inner_sub_right,inner_neg_right,E.adjoint_inner_right,real_inner_smul_right,
    real_inner_self_eq_norm_sq,real_inner_self_eq_norm_sq] at H
  rcases hr with hr | hE
  · by_contra h
    nlinarith [mul_pos (sq_pos_of_ne_zero hr) (sq_pos_of_pos (norm_pos_iff.mpr (sub_ne_zero.mpr h))),
      sq_nonneg ‖E (x-y)‖]
  · have h : ‖E (x-y)‖ = 0 := by
      nlinarith [mul_nonneg (sq_nonneg r) (sq_nonneg ‖x-y‖), norm_nonneg (E (x-y))]
    exact hE (sub_eq_zero.mp (by simpa only [map_sub] using norm_eq_zero.mp h))

/-- Full column rank provides the dual lift used by the zero-ρ inner solver. -/
theorem adjoint_onto (E : X →L[ℝ] Y) (hE : Function.Injective E) :
    Function.Surjective E.adjoint := by
  have h := E.toLinearMap.orthogonal_ker
  rw [LinearMap.ker_eq_bot.mpr hE, Submodule.bot_orthogonal_eq_top] at h
  exact LinearMap.range_eq_top.mp h.symm

/-- The ordinary proximal problem, at the penalty c. -/
theorem Objective.prox_range (f : Objective X) {c : ℝ} (hc : 0 < c) (w : X) :
    ∃ x, w-x ∈ f.slope c x := by
  obtain ⟨x,a,ha,h⟩ := f.first_optimal (ContinuousLinearMap.id ℝ X) (r := 0) hc
    (Or.inr fun _ _ h => h) w 0
  simp at h
  exact ⟨x, (show a = w-x by abel_nf at h ⊢; grind) ▸ ha⟩

theorem Objective.slope_full_range (f : Objective X) {c t : ℝ} (hc : 0 < c) (ht : 0 < t) (w : X) :
    ∃ x, Resolves (f.slope c) t w x := by
  obtain ⟨x,hx⟩ := f.prox_range (div_pos hc ht) w
  refine ⟨x,t⁻¹ • (w-x),?_,?_⟩
  · simpa only [slope, Set.mem_setOf_eq, smul_smul, div_eq_mul_inv] using hx
  · rw [smul_smul, mul_inv_cancel₀ ht.ne', one_smul]; abel

theorem Objective.regularized (f : Objective X) (g : Objective Y) (E : X →L[ℝ] Y)
    {c r : ℝ} (hc : 0 < c) (hr : r ≠ 0) :
    let B := Reduced E E.adjoint (f.slope c) (g.slope c) r
    MaximalMonotoneGraph B ∧ ∀ W, ∃ P, Resolves B 1 W P :=
  regularized_resolvent E E.adjoint _ _ hr E.adjoint_inner_right (f.slope_monotone hc)
    (g.slope_monotone hc) (f.first_optimal E hc (Or.inl hr)) (g.prox_range hc)

theorem Objective.unregularized (f : Objective X) (g : Objective Y) (E : X →L[ℝ] Y)
    {c : ℝ} (hc : 0 < c) (hE : Function.Injective E) :
    let B := ReducedZero E E.adjoint (f.slope c) (g.slope c)
    MaximalMonotoneGraph B ∧ ∀ w, ∃ p, Resolves B 1 w p := by
  apply unregularized_resolvent E E.adjoint _ _ E.adjoint_inner_right (f.slope_monotone hc)
    (g.slope_monotone hc) _ (g.prox_range hc)
  intro w
  simpa using f.first_optimal E (r := 0) hc (Or.inr hE) w 0

end Applications.ADMM
