import Paper.ApplicationPrimitives
import OuterConvergence.Minty
import Applications.ADMMMaximal

/-! Douglas–Rachford and Davis–Yin. The three operators below already include the
stepsize τ. Thus the cocoercivity denominator of the forward operator is L = τ L₃. -/

namespace Applications.Splitting

open scoped InnerProductSpace

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
variable (A B : H → Set H) (F : H → H) (θ : ℝ)

theorem lift_iff (x y v ζ : H) :
    Lift A B F θ x y v ζ ↔ ∃ u ∈ A x, x - u - F x - y ∈ B y ∧
      v = u - ζ + y ∧ ζ = θ • (x - y) := by
  constructor
  · rintro ⟨ha, hb, hz⟩
    refine ⟨_, ha, ?_, by abel, hz⟩
    convert hb using 1; abel
  · rintro ⟨u, ha, hb, rfl, hz⟩
    exact ⟨by convert ha using 1; abel, by convert hb using 1; abel, hz⟩

theorem graph_iff (p ζ : H) :
    Graph A B F θ p ζ ↔ ∃ x y u, u ∈ A x ∧ x - u - F x - y ∈ B y ∧
      ζ = θ • (x - y) ∧ p = x + u - ζ := by
  constructor
  · rintro ⟨x, y, v, rfl, h⟩
    obtain ⟨u, ha, hb, rfl, hz⟩ := (lift_iff ..).mp h
    exact ⟨x, y, u, ha, hb, hz, by abel⟩
  · rintro ⟨x, y, u, ha, hb, hz, rfl⟩
    exact ⟨x, y, _, by abel, (lift_iff ..).mpr ⟨u, ha, hb, rfl, hz⟩⟩

/-- Item 2 as printed fails for fixed lifts, even for the three zero operators. -/
theorem fixed_lift_counterexample :
    let Z := fun _ : ℝ => ({0} : Set ℝ)
    Graph Z Z (fun _ => 0) (1/2) (1-0+0) 0 ∧
      ¬ Lift Z Z (fun _ => 0) (1/2) 1 0 0 0 := by
  dsimp only
  constructor
  · exact ⟨1, 1, 1, by norm_num, by norm_num [Lift]⟩
  · norm_num [Lift]

theorem zeros (hθ : θ ≠ 0) (x : H) :
    (∃ y v, Lift A B F θ x y v 0) ↔ ∃ u ∈ A x, -u - F x ∈ B x := by
  constructor
  · rintro ⟨y, v, h⟩
    obtain ⟨u, ha, hb, _, hz⟩ := (lift_iff ..).mp h
    have hxy : x = y := sub_eq_zero.mp ((smul_eq_zero.mp hz.symm).resolve_left hθ)
    subst y
    exact ⟨u, ha, by convert hb using 1; abel⟩
  · rintro ⟨u, ha, hb⟩
    exact ⟨x, _, (lift_iff ..).mpr ⟨u, ha, by convert hb using 1; abel, rfl, by simp⟩⟩

theorem reduced_residuals (x y u w : H) :
    let ζ := θ • (x - y)
    let p := x + u - ζ
    p = (1-θ) • x + θ • y + u ∧ ζ + p - w = x + u - w :=
  ⟨by module, by abel⟩

theorem terminal (x y u : H) {τ δ : ℝ} (hτ : 0 < τ) (hθ : 0 < θ)
    (hb : x - u - F x - y ∈ B y) (hstop : ‖θ • (x - y)‖ ≤ δ) :
    ∃ v ∈ B y, ‖x - y‖ ≤ δ / θ ∧
      ‖τ⁻¹ • (u + v + F x)‖ = ‖x - y‖ / τ ∧ ‖x - y‖ / τ ≤ δ / (τ * θ) := by
  rw [norm_smul, Real.norm_eq_abs, abs_of_pos hθ] at hstop
  have hd := (le_div_iff₀ hθ).mpr (by linarith : ‖x-y‖ * θ ≤ δ)
  refine ⟨_, hb, hd, ?_, ?_⟩
  · have : u + (x - u - F x - y) + F x = x - y := by abel
    rw [this, norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hτ), div_eq_inv_mul]
  · rw [mul_comm τ θ, ← div_div]
    exact div_le_div_of_nonneg_right hd hτ.le

/-- Minty's test uses the range of I+B. Here J₁ and J₂ are the two resolvents. -/
theorem resolvent (J₁ J₂ : H → H)
    (h₁ : ∀ w, w - J₁ w ∈ A (J₁ w)) (h₂ : ∀ w, w - J₂ w ∈ B (J₂ w)) (w : H) :
    let x := J₁ w
    let y := J₂ (2 • x - w - F x)
    let ζ := θ • (x - y)
    Graph A B F θ (w - ζ) ζ := by
  dsimp only
  apply (graph_iff ..).mpr
  refine ⟨_, _, _, h₁ w, ?_, rfl, by abel⟩
  convert h₂ (2 • J₁ w - w - F (J₁ w)) using 1; abel

/-- Monotonicity of the reduced graph, via the Davis–Yin square completion. -/
theorem monotone {L : ℝ} (hL : 0 < L) (hθ : 0 ≤ θ) (hpar : θ ≤ 1 - L/4)
    (hA : ∀ x x' u u', u ∈ A x → u' ∈ A x' → 0 ≤ ⟪u-u', x-x'⟫_ℝ)
    (hB : ∀ y y' v v', v ∈ B y → v' ∈ B y' → 0 ≤ ⟪v-v', y-y'⟫_ℝ)
    (hF : ∀ x x', ‖F x - F x'‖^2 ≤ L * ⟪F x - F x', x-x'⟫_ℝ)
    {p p' z z' : H} (h : Graph A B F θ p z) (h' : Graph A B F θ p' z') :
    0 ≤ ⟪p-p', z-z'⟫_ℝ := by
  obtain ⟨x, y, u, ha, hb, rfl, rfl⟩ := (graph_iff ..).mp h
  obtain ⟨X, Y, U, hA', hB', rfl, rfl⟩ := (graph_iff ..).mp h'
  let d := (x-X) - (y-Y)
  let f := F x - F X
  have ha' := hA _ _ _ _ ha hA'
  have hb' := hB _ _ _ _ hb hB'
  have hc := hF x X
  change ‖f‖^2 ≤ L * ⟪f, x-X⟫_ℝ at hc
  have heq : x-u-F x-y-(X-U-F X-Y) = d-(u-U)-f := by dsimp [f,d]; abel
  rw [heq, inner_sub_left, inner_sub_left] at hb'
  have hxd : x-X = y-Y+d := by dsimp [d]; abel
  rw [hxd, inner_add_right] at ha' hc
  have cs := real_inner_le_norm f d
  have hs : 0 ≤ L * ((1-θ)*‖d‖^2 + ⟪u-U,d⟫_ℝ + ⟪y-Y,d⟫_ℝ) := by
    rw [real_inner_comm (y-Y) d] at hb'
    nlinarith [mul_nonneg hL.le ha', mul_nonneg hL.le hb',
      mul_le_mul_of_nonneg_left cs hL.le, sq_nonneg (‖f‖ - L/2*‖d‖),
      mul_nonneg (mul_nonneg hL.le (sub_nonneg.mpr hpar)) (sq_nonneg ‖d‖)]
  have hz : θ • (x-y) - θ • (X-Y) = θ • d := by dsimp [d]; module
  have hp : x+u-θ • (x-y)-(X+U-θ • (X-Y)) = (1-θ) • d+(u-U)+(y-Y) := by
    dsimp [d]; module
  rw [hz, hp, real_inner_smul_right, inner_add_left, inner_add_left,
      real_inner_smul_left, real_inner_self_eq_norm_sq]
  exact mul_nonneg hθ (nonneg_of_mul_nonneg_right hs hL)

/-- Douglas–Rachford is the endpoint F = 0, θ = 1. -/
theorem douglas_rachford (w x y u : H) (ha : u ∈ A x) (hb : x-u-y ∈ B y) :
    Graph A B (fun _ => 0) 1 (y+u) (x-y) ∧
    (x-y)+(y+u)-w = x+u-w := by
  refine ⟨(graph_iff ..).mpr ⟨x,y,u,ha,by simpa using hb,by simp,by abel⟩,by abel⟩

open OuterConvergence

/-- The Douglas–Rachford reduced graph is monotone even at full relaxation. -/
theorem dr_monotone (hA : MonotoneGraph A) (hB : MonotoneGraph B) :
    MonotoneGraph (Graph A B (fun _ => 0) 1) := by
  intro p p' z z' h h'
  obtain ⟨x,y,u,ha,hb,rfl,rfl⟩ := (graph_iff ..).mp h
  obtain ⟨X,Y,U,ha',hb',rfl,rfl⟩ := (graph_iff ..).mp h'
  simp only [sub_zero] at hb hb'
  simp only [one_smul]
  let d := (x-y)-(X-Y)
  have hp : x+u-(x-y)-(X+U-(X-Y)) = (y-Y)+(u-U) := by abel
  have hv : (x-u-y)-(X-U-Y) = d-(u-U) := by dsimp [d]; abel
  have hd : d = x-X-(y-Y) := by dsimp [d]; abel
  have h₂ := hB hb hb'
  rw [hv, inner_sub_right] at h₂
  change 0 ≤ ⟪_,d⟫_ℝ
  rw [hp, inner_add_left, real_inner_comm d (u-U), hd, inner_sub_left (x-X) (y-Y) (u-U)]
  rw [hd] at h₂
  linarith [hA ha ha']


theorem maximal (hm : MonotoneGraph (Graph A B F θ))
    (J₁ J₂ : H → H) (h₁ : ∀ w, w-J₁ w ∈ A (J₁ w)) (h₂ : ∀ w, w-J₂ w ∈ B (J₂ w)) :
    MaximalMonotoneGraph (Graph A B F θ) := by
  apply maximal_of_full_range (γ := 1) zero_lt_one hm
  intro w
  exact ⟨_, _, resolvent A B F θ J₁ J₂ h₁ h₂ w, by simp⟩

variable [CompleteSpace H]

/-- The two component resolvents used by both splittings exist under the paper's assumptions. -/
private lemma unit_resolvent {S : H → Set H} (hs : MaximalMonotoneGraph S) :
    ∃ J : H → H, ∀ w, w-J w ∈ S (J w) := by
  obtain ⟨J,hJ⟩ := exists_resolvent hs zero_lt_one
  refine ⟨J,fun w => ?_⟩
  obtain ⟨z,hz,hw⟩ := hJ w
  exact (show w-J w = z by simpa using congrArg (· - J w) hw) ▸ hz

theorem davis_yin_maximal (hA : MaximalMonotoneGraph A) (hB : MaximalMonotoneGraph B)
    {L : ℝ} (hL : 0 < L) (hθ : 0 ≤ θ) (hp : θ ≤ 1-L/4)
    (hF : ∀ x y, ‖F x-F y‖^2 ≤ L*⟪F x-F y,x-y⟫_ℝ) :
    MaximalMonotoneGraph (Graph A B F θ) := by
  obtain ⟨J,hJ⟩ := unit_resolvent hA
  obtain ⟨T,hT⟩ := unit_resolvent hB
  apply maximal A B F θ _ J T hJ hT
  intro _ _ _ _ hz hz'
  apply monotone A B F θ hL hθ hp _ _ hF hz hz' <;>
    intro _ _ _ _ ha hb <;> rw [real_inner_comm] <;> first | exact hA.1 ha hb | exact hB.1 ha hb

/-- For Douglas–Rachford both the lifted and reduced graphs are maximal monotone. -/
theorem dr_maximal (hA : MaximalMonotoneGraph A) (hB : MaximalMonotoneGraph B) :
    MaximalMonotoneGraph (ADMM.blockGraph (.id ℝ H) (.id ℝ H) A B) ∧
    MaximalMonotoneGraph (Graph A B (fun _ => 0) 1) := by
  refine ⟨ADMM.block_maximal _ _ _ _ (fun _ _ => rfl) hA.1 hB.1
    (fun _ ht => full_range_of_maximal hA ht) (fun _ ht => full_range_of_maximal hB ht), ?_⟩
  obtain ⟨J,hJ⟩ := unit_resolvent hA
  obtain ⟨T,hT⟩ := unit_resolvent hB
  exact maximal A B _ 1 (dr_monotone A B hA.1 hB.1) J T hJ hT

end Applications.Splitting
