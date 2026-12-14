import Applications.OSQP

/-! The projection, quadratic graph, fixed points and consensus coordinates of OSQP. -/
namespace Applications.OSQP
open scoped InnerProductSpace

variable {X Y : Type*} [NormedAddCommGroup X] [InnerProductSpace ℝ X]
  [NormedAddCommGroup Y] [InnerProductSpace ℝ Y]

def Normal (Z : Set Y) (z y : Y) : Prop := z ∈ Z ∧ ∀ v ∈ Z, ⟪y,v-z⟫_ℝ ≤ 0

def Projects (Z : Set Y) (π : Y → Y) : Prop := ∀ u z, π u = z ↔ Normal Z z (u-z)

/-- The metric projection on a nonempty closed convex constraint set. -/
theorem exists_projection [CompleteSpace Y] {Z : Set Y} (hne : Z.Nonempty)
    (hcl : IsClosed Z) (hcv : Convex ℝ Z) : ∃ π, Projects Z π := by
  choose π hm hd using exists_norm_eq_iInf_of_complete_convex hne hcl.isComplete hcv
  have hp u : Normal Z (π u) (u-π u) :=
    ⟨hm u, (norm_eq_iInf_iff_real_inner_le_zero hcv (hm u)).mp (hd u)⟩
  refine ⟨π, fun u z => ⟨fun e => e ▸ hp u, fun hz => ?_⟩⟩
  have h₁ := (hp u).2 z hz.1
  have h₂ := hz.2 (π u) (hm u)
  rw [← neg_sub (π u) z,inner_neg_right] at h₁
  have E : ⟪u-z,π u-z⟫_ℝ - ⟪u-π u,π u-z⟫_ℝ = ‖π u-z‖^2 := by
    rw [← inner_sub_left,show u-z-(u-π u) = π u-z by abel,real_inner_self_eq_norm_sq]
  exact sub_eq_zero.mp (norm_eq_zero.mp (by nlinarith [norm_nonneg (π u-z)]))

private theorem normal_smul {Z : Set Y} {z y : Y} {c : ℝ} (hc : 0 < c) :
    Normal Z z (c • y) ↔ Normal Z z y := by
  simp [Normal,real_inner_smul_left,mul_nonpos_iff,hc.le,not_le.mpr hc]

variable [CompleteSpace X] [CompleteSpace Y]
variable (P : X →L[ℝ] X) (A : X →L[ℝ] Y) (q : X) (τ ρ : ℝ)

/-- The unscaled support inequality for the constrained quadratic at (x,Ax),
for every candidate multiplier, including an inexact one. -/
theorem quadratic_graph (hP : ∀ x, 0 ≤ ⟪P x,x⟫_ℝ)
    (hs : ∀ x v, ⟪P x,v⟫_ℝ = ⟪x,P v⟫_ℝ) (x v : X) (ν : Y) :
    ⟪P x+q+A.adjoint ν,v-x⟫_ℝ + ⟪-ν,A v-A x⟫_ℝ ≤
      (⟪P v,v⟫_ℝ/2+⟪q,v⟫_ℝ) - (⟪P x,x⟫_ℝ/2+⟪q,x⟫_ℝ) := by
  have h := hP (v-x)
  simp only [map_sub,inner_sub_left,inner_sub_right] at h
  rw [hs v x,real_inner_comm v (P x)] at h
  rw [inner_add_left,inner_add_left,A.adjoint_inner_left,map_sub,inner_neg_left]
  simp only [inner_sub_right]; linarith [real_inner_comm v (P x)]

/-- The block KKT matrix of the quadratic resolvent. -/
noncomputable def kktMatrix : X × Y →ₗ[ℝ] X × Y where
  toFun p := (P p.1 + τ • p.1 + A.adjoint p.2, A p.1 - ρ⁻¹ • p.2)
  map_add' _ _ := by ext <;> simp <;> abel
  map_smul' c p := by ext <;> simp [smul_add,smul_sub,smul_comm c]

def QuadraticSolve (F : X × Y → X × Y) : Prop := ∀ w x z, F w = (x,z) ↔
  z = A x ∧ ∃ ν, kktMatrix P A τ ρ (x,ν) = (τ • w.1-q,w.2)

/-- The KKT system defines an affine resolvent, as required by `reorder`. -/
theorem exists_quadratic [FiniteDimensional ℝ X] [FiniteDimensional ℝ Y]
    (hP : ∀ x, 0 ≤ ⟪x,P x⟫_ℝ) (hτ : 0 < τ) (hρ : 0 < ρ) :
    ∃ (M : X × Y →ₗ[ℝ] X × Y) (b : X × Y), QuadraticSolve P A q τ ρ (fun w => M w + b) := by
  let K := kktMatrix P A τ ρ
  have hi : Function.Injective K := by
    apply (injective_iff_map_eq_zero K).mpr
    rintro ⟨x,ν⟩ hk
    have hx : P x+τ • x+A.adjoint ν = 0 := congrArg Prod.fst hk
    have hz : A x-ρ⁻¹ • ν = 0 := congrArg Prod.snd hk
    have e := congrArg (inner ℝ x) hx
    simp only [inner_add_right,real_inner_smul_right,A.adjoint_inner_right,
      sub_eq_zero.mp hz,real_inner_smul_left,real_inner_self_eq_norm_sq,inner_zero_right] at e
    have hx' : x = 0 := by
      by_contra hn
      linarith [hP x, mul_nonneg (inv_pos.mpr hρ).le (sq_nonneg ‖ν‖),
        mul_pos hτ (sq_pos_of_pos (norm_pos_iff.mpr hn))]
    subst x
    simpa [hρ.ne'] using hz
  let B := (LinearEquiv.ofInjectiveEndo K hi).symm.toLinearMap
  let D : X × Y →ₗ[ℝ] X × Y := (τ • LinearMap.fst ℝ X Y).prod (LinearMap.snd ℝ X Y)
  let L : X × Y →ₗ[ℝ] X × Y := (LinearMap.fst ℝ X Y).prod (A.toLinearMap.comp (LinearMap.fst ℝ X Y))
  refine ⟨L.comp (B.comp D), L (B (-q,0)), ?_⟩
  intro w x z
  have he : (L.comp (B.comp D)) w + L (B (-q,0)) = L (B (τ • w.1-q,w.2)) := by
    simp only [LinearMap.comp_apply, ← map_add]; congr 2; ext <;> simp [D,sub_eq_add_neg]
  dsimp only
  rw [he]
  let u := B (τ • w.1-q,w.2)
  have hu : K u = (τ • w.1-q,w.2) := (LinearEquiv.ofInjectiveEndo K hi).apply_symm_apply _
  change (u.1,A u.1) = (x,z) ↔ _
  constructor
  · rintro e; obtain rfl : u.1 = x := congrArg Prod.fst e
    exact ⟨(congrArg Prod.snd e).symm, u.2, hu⟩
  · rintro ⟨rfl,ν,h⟩; rw [show u = (x,ν) from hi (hu.trans h.symm)]

variable {P A q τ ρ} {Z : Set Y} {π : Y → Y} {F : X × Y → X × Y}

/-- Fixed points of the reordered DRS map in primal-dual coordinates. -/
theorem fixed_iff_kkt (hF : QuadraticSolve P A q τ ρ F) (hp : Projects Z π)
    (hρ : 0 < ρ) {θ : ℝ} (hθ : θ ≠ 0) (w : X × Y) :
    let G := fun p : X × Y => (p.1,π p.2)
    w + θ • (G ((2:ℝ) • F w-w)-F w) = w ↔
      ∃ x y, w = (x,A x-ρ⁻¹ • y) ∧ P x+q+A.adjoint y = 0 ∧ Normal Z (A x) y := by
  dsimp only
  rw [add_eq_left,smul_eq_zero,or_iff_right hθ,sub_eq_zero]
  obtain ⟨hA,ν,hK⟩ := (hF w (F w).1 (F w).2).mp rfl
  have hx : P (F w).1+τ • (F w).1+A.adjoint ν = τ • w.1-q := congrArg Prod.fst hK
  have hz : A (F w).1-ρ⁻¹ • ν = w.2 := congrArg Prod.snd hK
  constructor
  · intro e
    have ex : (2:ℝ) • (F w).1-w.1 = (F w).1 := congrArg Prod.fst e
    have ez : π ((2:ℝ) • (F w).2-w.2) = (F w).2 := congrArg Prod.snd e
    have ex' : w.1 = (F w).1 := by rw [two_smul] at ex; linear_combination (norm := abel) -ex
    refine ⟨(F w).1,ν,Prod.ext ex' hz.symm,?_,?_⟩
    · rw [ex'] at hx; linear_combination (norm := abel) hx
    · rw [hA,← hz,two_smul,show A (F w).1+A (F w).1-(A (F w).1-ρ⁻¹ • ν) = A (F w).1+ρ⁻¹ • ν by abel] at ez
      have hn := (hp _ _).mp ez
      simpa [add_sub_cancel_left,normal_smul (inv_pos.mpr hρ)] using hn
  · rintro ⟨x,y,rfl,hs,hn⟩
    have h : F (x,A x-ρ⁻¹ • y) = (x,A x) := (hF _ _ _).mpr ⟨rfl,y, Prod.ext (by
      change P x+τ • x+A.adjoint y = τ • x-q; linear_combination (norm := abel) hs) rfl⟩
    rw [h]; apply Prod.ext
    · change (2:ℝ) • x-x = x; simp [two_smul]
    · change π ((2:ℝ) • A x-(A x-ρ⁻¹ • y)) = A x
      apply (hp _ _).mpr
      rw [two_smul,show A x+A x-(A x-ρ⁻¹ • y)-A x = ρ⁻¹ • y by abel]
      exact (normal_smul (inv_pos.mpr hρ)).mpr hn

/-- One exact OSQP consensus step is the original-order relaxed DRS update. The
projection places the updated multiplier in the normal cone for the next step. -/
theorem consensus_step (hF : QuadraticSolve P A q τ ρ F) (hp : Projects Z π)
    (hρ : 0 < ρ) (θ : ℝ) (x t : X) (z y ν : Y) (hn : Normal Z z y)
    (hk : kktMatrix P A τ ρ (t,ν) = (τ • x-q,z-ρ⁻¹ • y)) :
    let tZ := z+ρ⁻¹ • (ν-y)
    let a := θ • tZ+(1-θ) • z
    let x' := θ • t+(1-θ) • x
    let z' := π (a+ρ⁻¹ • y)
    let y' := y+ρ • (a-z')
    let S := (x,z+ρ⁻¹ • y)
    let G := fun p : X × Y => (p.1,π p.2)
    A t = tZ ∧ Normal Z z' y' ∧ (x',z'+ρ⁻¹ • y') = S+θ • (F ((2:ℝ) • G S-S)-G S) := by
  dsimp only
  let a := θ • (z+ρ⁻¹ • (ν-y))+(1-θ) • z
  let v := π (a+ρ⁻¹ • y)
  have htz : A t = z+ρ⁻¹ • (ν-y) := by
    have e : A t-ρ⁻¹ • ν = z-ρ⁻¹ • y := congrArg Prod.snd hk
    rw [smul_sub]; linear_combination (norm := abel) e
  have hpz : π (z+ρ⁻¹ • y) = z := (hp _ _).mpr (by
    rw [add_sub_cancel_left]; exact (normal_smul (inv_pos.mpr hρ)).mpr hn)
  refine ⟨htz, ?_, ?_⟩
  · have hv := (normal_smul hρ).mpr ((hp (a+ρ⁻¹ • y) v).mp rfl)
    change Normal Z v (y+ρ • (a-v))
    convert hv using 1; simp [smul_add,smul_sub,smul_smul,hρ.ne']; abel
  · rw [hpz,show (2:ℝ) • (x,z)-(x,z+ρ⁻¹ • y) = (x,z-ρ⁻¹ • y) by ext <;> simp [two_smul],
      (hF _ _ _).mpr ⟨rfl,ν,hk⟩]
    apply Prod.ext
    · change θ • t+(1-θ) • x = x+θ • (t-x); module
    · change v+ρ⁻¹ • (y+ρ • (a-v)) = z+ρ⁻¹ • y+θ • (A t-z)
      simp only [smul_add,smul_smul,inv_mul_cancel₀ hρ.ne',one_smul,htz,a]; module

end Applications.OSQP
