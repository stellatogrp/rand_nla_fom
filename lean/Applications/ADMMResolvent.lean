import Paper.ApplicationPrimitives
import Applications.ADMM
import OuterConvergence.Resolvent
import Mathlib.Analysis.InnerProductSpace.ProdL2
import Mathlib.Analysis.Convex.SpecificFunctions.Pow

/-! The two reduced ADMM graphs and their resolvents. -/
namespace Applications.ADMM
open OuterConvergence WithLp Set
open scoped InnerProductSpace

variable {X Y : Type*} [NormedAddCommGroup X] [InnerProductSpace ℝ X]
  [NormedAddCommGroup Y] [InnerProductSpace ℝ Y]
variable (E : X →L[ℝ] Y) (T : Y →L[ℝ] X) (A : X → Set X) (B : Y → Set Y)

theorem projection_onto {r : ℝ} (hr : r ≠ 0) (W : WithLp 2 (Y × X)) :
    ∃ x z v, W = toLp 2 (E x-z+v,r • x) := by
  let x := r⁻¹ • W.snd
  refine ⟨x,0,W.fst-E x,congrArg (toLp 2) (Prod.ext ?_ ?_)⟩
  · change W.fst = E x-0+(W.fst-E x); abel
  · change W.snd = r • r⁻¹ • W.snd
    rw [smul_smul,mul_inv_cancel₀ hr,one_smul]

theorem reduced_zero_iff (r : ℝ) :
    (∃ P, Reduced E T A B r P 0) ↔ ∃ x z, E x = z ∧ ∃ a ∈ A x, ∃ b ∈ B z, a+T b=0 := by
  constructor
  · rintro ⟨_,x,z,v,_,hl⟩
    exact ⟨x,z,(zeros T E A B r x z).mp ⟨v,hl⟩⟩
  · rintro ⟨x,z,hxz⟩
    obtain ⟨v,hl⟩ := (zeros T E A B r x z).mpr hxz
    exact ⟨_,x,z,v,rfl,hl⟩

private theorem lift_pairing {r : ℝ} (hadj : ∀ x y, ⟪x,T y⟫_ℝ = ⟪E x,y⟫_ℝ)
    (hA : MonotoneGraph A) (hB : MonotoneGraph B)
    {x X' s S : X} {z Z v V d D : Y}
    (h : Lift T E A B r x z v d s) (h' : Lift T E A B r X' Z V D S) :
    0 ≤ ⟪(E x-z+v)-(E X'-Z+V), d-D⟫_ℝ + ⟪r • x-r • X', s-S⟫_ℝ := by
  obtain ⟨a,ha,b,hb,hd,rfl,hs⟩ := (lift_iff ..).mp h
  obtain ⟨a',ha',b',hb',hd',rfl,hs'⟩ := (lift_iff ..).mp h'
  have hp : (E x-z+(z-b))-(E X'-Z+(Z-b')) = E (x-X')-(b-b') := by rw [map_sub]; abel
  have hz : d-D = E (x-X')-(z-Z) := by rw [hd,hd',map_sub]; abel
  have hq : r • (s-S) = (a-a')+T (b-b')-T (d-D) := by
    rw [smul_sub,hs,hs']; simp only [map_sub]; abel
  rw [hp, ← smul_sub, real_inner_smul_left, ← real_inner_smul_right, hq, inner_sub_right (x-X') _ _,
    inner_add_right (x-X') _ _, hadj, hadj, inner_sub_left (E (x-X')) _ (d-D), real_inner_comm (d-D) (b-b'), hz,
    inner_sub_left (E (x-X')) (z-Z) (b-b')]
  linarith [hA ha ha', hB hb hb']

/-- Minty maximality and full resolvent range, from the two proximal optimality inclusions. -/
theorem regularized_resolvent {r : ℝ} (hr : r ≠ 0)
    (hadj : ∀ x y, ⟪x,T y⟫_ℝ = ⟪E x,y⟫_ℝ) (hA : MonotoneGraph A) (hB : MonotoneGraph B)
    (h₁ : ∀ w t, ∃ x, ∃ a ∈ A x, a + T (E x-w) + r^2 • (x-t) = 0)
    (h₂ : ∀ v, ∃ z, v-z ∈ B z) :
    MaximalMonotoneGraph (Reduced E T A B r) ∧ ∀ W, ∃ P, Resolves (Reduced E T A B r) 1 W P := by
  have hm : MonotoneGraph (Reduced E T A B r) := by
    rintro _ _ d D ⟨x,z,v,rfl,h⟩ ⟨x',z',v',rfl,h'⟩
    exact lift_pairing E T A B hadj hA hB h h'
  suffices hrange : ∀ W, ∃ P, Resolves (Reduced E T A B r) 1 W P from
    ⟨maximal_of_full_range zero_lt_one hm hrange,hrange⟩
  intro W
  obtain ⟨x,z,v,d,s,hl,hw,ht⟩ := resolvent_range T E A B r W.fst (r⁻¹ • W.snd)
    (h₁ ..) h₂
  rw [smul_smul,mul_inv_cancel₀ hr,one_smul] at ht
  refine ⟨toLp 2 (E x-z+v,r • x),toLp 2 (d,s),⟨x,z,v,rfl,hl⟩,?_⟩
  rw [one_smul]
  exact congrArg (toLp 2) (Prod.ext (hw.trans (add_comm ..)) (ht.trans (add_comm ..)))

theorem unregularized_resolvent (hadj : ∀ x y, ⟪x,T y⟫_ℝ = ⟪E x,y⟫_ℝ)
    (hA : MonotoneGraph A) (hB : MonotoneGraph B)
    (h₁ : ∀ w, ∃ x, ∃ a ∈ A x, a + T (E x-w) = 0) (h₂ : ∀ v, ∃ z, v-z ∈ B z) :
    MaximalMonotoneGraph (ReducedZero E T A B) ∧ ∀ w, ∃ p, Resolves (ReducedZero E T A B) 1 w p := by
  have hm : MonotoneGraph (ReducedZero E T A B) := by
    rintro _ _ d D ⟨x,z,v,rfl,h⟩ ⟨x',z',v',rfl,h'⟩
    simpa using lift_pairing E T A B hadj hA hB h h'
  suffices hrange : ∀ w, ∃ p, Resolves (ReducedZero E T A B) 1 w p from
    ⟨maximal_of_full_range zero_lt_one hm hrange,hrange⟩
  intro w
  obtain ⟨x,z,v,d,s,hl,hw,ht⟩ := resolvent_range T E A B 0 w 0 (by simpa using h₁ w) h₂
  have hs : s = 0 := by simpa using ht.symm
  subst s
  exact ⟨_,d,⟨x,z,v,rfl,hl⟩,by simpa [add_comm] using hw⟩

/-- E = I, f(x) = −√x on [0,∞), g = indicator of {0}. The closed convex
objective attains its minimum at the sole feasible finite point, but its
first subgradient at zero would have to minorize −√x on the half-line. -/
theorem attained_without_kkt :
    ConvexOn ℝ (Ici (0:ℝ)) (fun x => -Real.sqrt x) ∧
    Continuous (fun x : ℝ => -Real.sqrt x) ∧
    IsMinOn (fun x : ℝ => -Real.sqrt x) ({0} ∩ Ici 0) 0 ∧
    ¬ ∃ a : ℝ, ∀ x ∈ Ici 0, a*x ≤ -Real.sqrt x := by
  refine ⟨Real.strictConcaveOn_sqrt.concaveOn.neg, Real.continuous_sqrt.neg, ?_, ?_⟩
  · rintro x ⟨rfl,_⟩; exact le_refl (-Real.sqrt 0)
  · rintro ⟨a,ha⟩
    let t := 1/(|a|+1)
    have ht : 0 < t := by dsimp [t]; positivity
    have h := ha (t^2) (sq_nonneg t)
    rw [Real.sqrt_sq ht.le] at h
    have hd : (|a|+1)*t = 1 := by dsimp [t]; field_simp
    have h' : -1 ≤ a*t - t := by nlinarith [mul_le_mul_of_nonneg_right (neg_abs_le a) ht.le]
    nlinarith [mul_pos ht (by linarith : 0 < a*t+1)]

end Applications.ADMM
