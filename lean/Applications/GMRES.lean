import Applications.OSQP
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Chebyshev.RootsExtrema
import Mathlib.Analysis.InnerProductSpace.Spectrum
import Mathlib.LinearAlgebra.Eigenspace.Minpoly

/-! Exact-arithmetic GMRES, within one restart cycle. A j-dimensional Krylov
search uses corrections q(K)r₀ with degree(q) < j. -/
namespace Applications.OSQP
open Polynomial
open scoped InnerProductSpace
variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]

/-- The affine GMRES residual search space, in its polynomial representation. -/
def Search (K : H →ₗ[ℝ] H) (r₀ : H) (j : ℕ) : Set H :=
  {v | ∃ p : ℝ[X], p.natDegree ≤ j ∧ p.eval 0 = 1 ∧ v = aeval K p r₀}

theorem search_corrections (K : H →ₗ[ℝ] H) (r₀ v : H) (j : ℕ) :
    v ∈ Search K r₀ (j+1) ↔ ∃ q : ℝ[X], q.natDegree ≤ j ∧ v = r₀ - K (aeval K q r₀) := by
  constructor
  · rintro ⟨p,hp,hz,rfl⟩
    refine ⟨-p.divX, by simpa [natDegree_divX_eq_natDegree_tsub_one] using Nat.sub_le_of_le_add hp, ?_⟩
    have he := X_mul_divX_add p
    rw [coeff_zero_eq_eval_zero, hz, C_1] at he
    conv_lhs => rw [← he]
    simp [Module.End.mul_apply,add_comm]
  · rintro ⟨q,hq,rfl⟩
    refine ⟨1-X*q, (natDegree_sub_le ..).trans (max_le (by simp) ?_), by simp, ?_⟩
    · exact (natDegree_mul_le ..).trans (by simpa [Nat.add_comm] using Nat.succ_le_succ hq)
    · simp [Module.End.mul_apply]

/-- A GMRES residual attains the minimum norm in its affine search space. -/
def IsGMRES (K : H →ₗ[ℝ] H) (r₀ : H) (j : ℕ) (r : H) : Prop :=
  r ∈ Search K r₀ j ∧ ∀ v ∈ Search K r₀ j, ‖r‖ ≤ ‖v‖

/-- Finite-dimensional least squares attains the GMRES minimum at each step. -/
theorem exists_gmres [FiniteDimensional ℝ H] (K : H →ₗ[ℝ] H) (r₀ : H) (j : ℕ) :
    ∃ r, IsGMRES K r₀ j r := by
  cases j with
  | zero =>
    refine ⟨r₀,⟨1,by simp,by simp,by simp⟩,?_⟩
    rintro _ ⟨p,hp,hz,rfl⟩
    have he := eq_C_of_natDegree_eq_zero (Nat.eq_zero_of_le_zero hp)
    rw [coeff_zero_eq_eval_zero,hz,C_1] at he
    simp [he]
  | succ j =>
    let L : ℝ[X] →ₗ[ℝ] H :=
      { toFun := fun p => K ((aeval K p) r₀)
        map_add' := by intros; simp
        map_smul' := by intros; simp }
    let V := (degreeLE ℝ j).map L
    letI := FiniteDimensional.complete ℝ V
    obtain ⟨v,hv,he⟩ := V.exists_norm_eq_iInf_of_complete_subspace
      (completeSpace_coe_iff_isComplete.mp inferInstance) r₀
    obtain ⟨q,hq,hv'⟩ := hv
    refine ⟨r₀-v,(search_corrections ..).mpr ⟨q,natDegree_le_iff_degree_le.mpr (mem_degreeLE.mp hq),
      by rw [← hv']; rfl⟩,?_⟩
    intro z hz
    obtain ⟨p,hp,rfl⟩ := (search_corrections ..).mp hz
    rw [he]
    exact ciInf_le ⟨0,fun _ ⟨_,h⟩ => h ▸ norm_nonneg _⟩
      (⟨L p, p, mem_degreeLE.mpr (degree_le_of_natDegree_le hp),rfl⟩ : V)

theorem search_residual_direction (K : H →ₗ[ℝ] H) {r₀ r : H} {j : ℕ}
    (hr : r ∈ Search K r₀ j) (t : ℝ) : r-t • K r ∈ Search K r₀ (j+1) := by
  obtain ⟨p,hp,hz,rfl⟩ := hr
  have hd : (1-C t*X).natDegree ≤ 1 :=
    (natDegree_sub_le ..).trans (max_le (by simp) ((natDegree_C_mul_le ..).trans natDegree_X_le))
  exact ⟨(1-C t*X)*p, (natDegree_mul_le ..).trans (by omega), by simp [hz],
    by simp [Module.End.mul_apply, Module.algebraMap_end_apply]⟩

/-- The step bound holds at any position of any positive-length restart cycle. -/
theorem gmres_krylov_step (K : H →ₗ[ℝ] H) {r₀ r next : H} {j : ℕ} {Λ : ℝ}
    (hΛ : 1 < Λ) (hacc : ‖r‖^2 ≤ ⟪r,K r⟫_ℝ) (hop : ‖K r‖ ≤ Λ*‖r‖)
    (hr : r ∈ Search K r₀ j) (hn : IsGMRES K r₀ (j+1) next) :
    ‖next‖^2 ≤ (1-1/Λ^2)*‖r‖^2 :=
  gmres_step _ _ _ hΛ hacc hop (fun t => hn.2 _ (search_residual_direction K hr t))

/-- Within a restarted run, j and the cycle's initial residual are local to each step. -/
theorem restarted_gmres (K : H →ₗ[ℝ] H) (r : ℕ → H) {Λ : ℝ} (hΛ : 1 < Λ)
    (hacc : ∀ v, ‖v‖^2 ≤ ⟪v,K v⟫_ℝ) (hop : ∀ v, ‖K v‖ ≤ Λ*‖v‖)
    (hcycle : ∀ i, ∃ u j, r i ∈ Search K u j ∧ IsGMRES K u (j+1) (r (i+1))) (n : ℕ) :
    ‖r n‖^2 ≤ (1-1/Λ^2)^n * ‖r 0‖^2 := by
  apply geometric (e := fun i => ‖r i‖^2) _ _ n
  · rw [sub_nonneg, div_le_one (sq_pos_of_pos (show 0 < Λ by linarith))]
    nlinarith [sq_nonneg (Λ-1)]
  · intro i
    obtain ⟨u,j,hi,hi'⟩ := hcycle i
    exact gmres_krylov_step K hΛ (hacc _) (hop _) hi hi'

open Chebyshev Real

/-- The normalized Chebyshev polynomial on [lo,lo t²], t = √κ. -/
theorem schur_polynomial (n : ℕ) {lo t : ℝ} (hl : 0 < lo) (ht : 1 < t) :
    ∃ p : ℝ[X], p.natDegree ≤ n ∧ p.eval 0 = 1 ∧ ∀ x ∈ Set.Icc lo (lo*t^2),
      |p.eval x| ≤ 2*((t-1)/(t+1))^n := by
  let q := (t-1)/(t+1)
  let a := (t^2+1)/(t^2-1)
  let b := 2/(lo*(t^2-1))
  have hq : 0 < q := div_pos (sub_pos.mpr ht) (by linarith)
  have ht₂ : 0 < t^2-1 := by nlinarith [sq_nonneg (t-1)]
  have ha : a = cosh (log q) := by
    rw [cosh_eq,exp_neg,exp_log hq]
    dsimp [q,a]; rw [inv_div]; field_simp [show t-1 ≠ 0 by linarith]; ring
  let d := (T ℝ n).eval a
  have hd : d = (q^n+(q^n)⁻¹)/2 := by
    dsimp [d]; rw [ha,T_real_cosh,cosh_eq,exp_neg]
    simp [exp_nat_mul,exp_log hq]
  have hdp : 0 < d := by rw [hd]; positivity
  let m : ℝ[X] := C a - C b*X
  have hm : m.natDegree ≤ 1 :=
    (natDegree_sub_le ..).trans (max_le (by simp) ((natDegree_C_mul_le ..).trans natDegree_X_le))
  refine ⟨C d⁻¹ * (T ℝ n).comp m, (natDegree_C_mul_le ..).trans (natDegree_comp_le.trans ?_), ?_, ?_⟩
  · simp only [natDegree_T,Int.natAbs_natCast]
    simpa using Nat.mul_le_mul_left n hm
  · simp [m,d,hdp.ne']
  · intro x hx
    have hbl : b*lo = 2/(t^2-1) := by dsimp [b]; field_simp
    have hbu : b*(lo*t^2) = 2*t^2/(t^2-1) := by dsimp [b]; field_simp
    have hh : |a-b*x| ≤ 1 := by
      have H := mul_le_mul_of_nonneg_left hx.1 (show 0 ≤ b by dsimp [b]; positivity)
      have H' := mul_le_mul_of_nonneg_left hx.2 (show 0 ≤ b by dsimp [b]; positivity)
      rw [hbl] at H; rw [hbu] at H'
      dsimp [a]; rw [abs_le]; constructor <;> field_simp at * <;> nlinarith
    have hbound := abs_eval_T_real_le_one (n:ℤ) hh
    simp only [m,eval_mul,eval_C,eval_comp,eval_sub,eval_X,abs_mul,abs_inv,abs_of_pos hdp]
    calc
      _ ≤ d⁻¹ * 1 := mul_le_mul_of_nonneg_left hbound (inv_nonneg.mpr hdp.le)
      _ ≤ _ := by
        rw [mul_one, inv_le_iff_one_le_mul₀ hdp, hd]
        have H := mul_inv_cancel₀ (pow_pos hq n).ne'
        nlinarith [sq_nonneg (q^n)]

/-- Polynomial spectral bound in the orthonormal eigenbasis of a symmetric Schur operator. -/
private theorem spectral_estimate [FiniteDimensional ℝ H] {K : H →ₗ[ℝ] H} (hs : K.IsSymmetric)
    (p : ℝ[X]) (r : H) {c : ℝ} (hc : 0 ≤ c) (hp : ∀ i, |p.eval (hs.eigenvalues rfl i)| ≤ c) :
    ‖aeval K p r‖ ≤ c*‖r‖ := by
  let B := hs.eigenvectorBasis rfl
  have he i : (aeval K p) (B i) = p.eval (hs.eigenvalues rfl i) • B i :=
    Module.End.aeval_apply_of_hasEigenvector (hs.hasEigenvector_eigenvectorBasis rfl i)
  have hre (i) : B.repr (aeval K p r) i = p.eval (hs.eigenvalues rfl i) * B.repr r i := by
    conv_lhs => rw [← B.sum_repr r]
    classical
    simp [map_sum,he,Pi.single_apply,mul_comm]
  have H (v : H) : ∑ i, |B.repr v i|^2 = ‖v‖^2 := by
    simpa [OrthonormalBasis.repr_apply_apply,Real.norm_eq_abs] using B.sum_sq_norm_inner_right v
  apply le_of_pow_le_pow_left₀ (by norm_num : 2 ≠ 0) (by positivity)
  rw [mul_pow, ← H _, ← H _, Finset.mul_sum]
  apply Finset.sum_le_sum
  intro i _
  rw [hre,abs_mul,mul_pow]
  exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (abs_nonneg _) (hp i) 2) (sq_nonneg _)

/-- Rayleigh bounds on Q/τ give the required spectral enclosure. -/
theorem schur_spectral_bounds [FiniteDimensional ℝ H] {K : H →ₗ[ℝ] H} (hs : K.IsSymmetric)
    {lo hi : ℝ} (h : ∀ x, lo*‖x‖^2 ≤ ⟪x,K x⟫_ℝ ∧ ⟪x,K x⟫_ℝ ≤ hi*‖x‖^2) (i) :
    hs.eigenvalues rfl i ∈ Set.Icc lo hi := by
  have hb := h (hs.eigenvectorBasis rfl i)
  simpa [hs.apply_eigenvectorBasis rfl i,real_inner_smul_right,real_inner_self_eq_norm_sq,
    OrthonormalBasis.norm_eq_one] using hb

/-- Unrestarted GMRES Chebyshev bound for every symmetric positive-definite Schur system. -/
theorem schur_gmres [FiniteDimensional ℝ H] {K : H →ₗ[ℝ] H} (hs : K.IsSymmetric)
    {lo hi : ℝ} (hl : 0 < lo) (hgap : lo < hi)
    (hspec : ∀ i, hs.eigenvalues rfl i ∈ Set.Icc lo hi)
    {r₀ r : H} {j : ℕ} (hgm : IsGMRES K r₀ j r) :
    ‖r‖ ≤ 2*((sqrt (hi/lo)-1)/(sqrt (hi/lo)+1))^j * ‖r₀‖ := by
  have hκ : 1 < hi/lo := (one_lt_div hl).mpr hgap
  have he := sq_sqrt (by linarith : 0 ≤ hi/lo)
  have ht : 1 < sqrt (hi/lo) := by nlinarith [sqrt_nonneg (hi/lo)]
  obtain ⟨p,hd,hz,hp⟩ := schur_polynomial j hl ht
  have hh : lo*(sqrt (hi/lo))^2 = hi := by rw [he]; field_simp
  rw [hh] at hp
  exact (hgm.2 _ ⟨p,hd,hz,rfl⟩).trans (spectral_estimate hs _ r₀
    (by have := sub_pos.mpr ht; positivity) (fun i => hp _ (hspec i)))

/-- When κ = 1 the first GMRES correction solves the Schur system exactly. -/
theorem schur_gmres_one_eigenvalue [FiniteDimensional ℝ H] {K : H →ₗ[ℝ] H}
    (hs : K.IsSymmetric) {lo : ℝ} (hl : 0 < lo) (he : ∀ i, hs.eigenvalues rfl i = lo)
    {r₀ r : H} (hgm : IsGMRES K r₀ 1 r) : r = 0 := by
  let p : ℝ[X] := 1-C lo⁻¹*X
  have hd : p.natDegree ≤ 1 :=
    (natDegree_sub_le ..).trans (max_le (by simp) ((natDegree_C_mul_le ..).trans natDegree_X_le))
  have hb := spectral_estimate hs p r₀ (c := 0) le_rfl (by intro i; simp [p,he,hl.ne'])
  exact norm_eq_zero.mp (le_antisymm ((hgm.2 _ ⟨p,hd,by simp [p],rfl⟩).trans (by simpa using hb))
    (norm_nonneg _))

end Applications.OSQP
