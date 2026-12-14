import Paper.ApplicationPrimitives
import Applications.ADMMProx
import OuterConvergence.Basic
import OuterConvergence.Resolvent
import Mathlib.Analysis.InnerProductSpace.ProdL2
import Mathlib.Topology.MetricSpace.Contracting

/-! Maximality of the full three-row ADMM operator of Appendix E. -/
namespace Applications.ADMM
open OuterConvergence WithLp
open scoped InnerProductSpace NNReal
noncomputable section

/-- A bounded monotone linear perturbation preserves maximality. For a small
positive step the perturbed resolvent is the fixed point of a contraction. -/
theorem maximal_add_linear {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    [CompleteSpace H] {D : H → Set H} (hm : MonotoneGraph D)
    (hr : ∀ t > 0, ∀ w, ∃ y, Resolves D t w y)
    (K : H →L[ℝ] H) (hK : ∀ x, 0 ≤ ⟪x,K x⟫_ℝ) :
    MaximalMonotoneGraph (fun x ↦ {z | z-K x ∈ D x}) := by
  let t := 1/(1+‖K‖)
  have ht : 0 < t := by dsimp [t]; positivity
  let c : ℝ≥0 := ⟨t*‖K‖, mul_nonneg ht.le (norm_nonneg _)⟩
  have hc : c < 1 := by
    change 1/(1+‖K‖)*‖K‖ < 1
    rw [div_mul_eq_mul_div,div_lt_one (by positivity)]; linarith
  choose J hJ using hr t ht
  have F : Firm J := resolvent_monotonicity hm ht.le hJ
  have hL (x y : H) : ‖J x-J y‖ ≤ ‖x-y‖ := by
    nlinarith [F.components x y,sq_nonneg ‖OuterConvergence.residual J x-OuterConvergence.residual J y‖,
      norm_nonneg (x-y)]
  apply maximal_of_full_range ht
  · intro x y u v hu hv
    have hp := hK (x-y)
    have h := hm hu hv
    rw [show (u-K x)-(v-K y) = (u-v)-K (x-y) by rw [map_sub]; abel,inner_sub_right] at h
    linarith
  · intro w
    let f x := J (w-t • K x)
    have hcon : ContractingWith c f := by
      refine ⟨hc,LipschitzWith.of_dist_le_mul fun x y ↦ ?_⟩
      simp only [dist_eq_norm]
      calc
        ‖f x-f y‖ ≤ ‖(w-t • K x)-(w-t • K y)‖ := hL ..
        _ = t*‖K (y-x)‖ := by
          rw [show (w-t • K x)-(w-t • K y) = t • K (y-x) by rw [map_sub,smul_sub]; abel,
            norm_smul,Real.norm_eq_abs,abs_of_pos ht]
        _ ≤ c*‖x-y‖ := by
          change t*‖K (y-x)‖ ≤ (t*‖K‖)*‖x-y‖
          simpa only [mul_assoc,norm_sub_rev x y] using mul_le_mul_of_nonneg_left (K.le_opNorm (y-x)) ht.le
    let x := hcon.fixedPoint f
    have hfix : J (w-t • K x) = x := hcon.fixedPoint_isFixedPt
    obtain ⟨z,hz,hw⟩ := hJ (w-t • K x)
    rw [hfix] at hz hw
    exact ⟨x,z+K x,by simpa using hz,by rw [smul_add]; linear_combination (norm := abel) hw⟩

variable {X Y : Type*}

private theorem triple_ext {x y : Triple X Y} (h : x.fst = y.fst)
    (h' : x.snd.fst = y.snd.fst) (h'' : x.snd.snd = y.snd.snd) : x=y :=
  (WithLp.ext_iff 2).mpr (Prod.ext h ((WithLp.ext_iff 2).mpr (Prod.ext h' h'')))

variable [NormedAddCommGroup X] [InnerProductSpace ℝ X] [NormedAddCommGroup Y] [InnerProductSpace ℝ Y]

private def skewBlock (E : X →L[ℝ] Y) (T : Y →L[ℝ] X) : Triple X Y →L[ℝ] Triple X Y where
  toFun p := triple (T p.snd.fst-T p.snd.snd) (-E p.fst+p.snd.snd) (E p.fst-p.snd.fst)
  map_add' x y := by apply triple_ext <;> simp [triple] <;> abel
  map_smul' r x := by apply triple_ext <;> simp [triple,smul_sub,smul_add]
  cont := by unfold triple; fun_prop (disch := first | apply WithLp.prod_continuous_toLp)

private def diagonal (A : X → Set X) (B : Y → Set Y) (p z : Triple X Y) : Prop :=
  z.fst ∈ A p.fst ∧ z.snd.fst ∈ B p.snd.fst ∧ z.snd.snd = 0

theorem lift_iff_block (E : X →L[ℝ] Y) (T : Y →L[ℝ] X) (A : X → Set X) (B : Y → Set Y)
    (r : ℝ) (x : X) (z v d : Y) (s : X) :
    Lift T E A B r x z v d s ↔ blockGraph E T A B (triple x z v) (triple (T d+r • s) (-d) d) := by
  change _ ↔ T d+r • s-(T z-T v) ∈ A x ∧ -d-(-E x+v) ∈ B z ∧ d-(E x-z)=0
  constructor
  · rintro ⟨a,ha,b,hb,h₁,h₂,h₃⟩
    exact ⟨(show T d+r • s-(T z-T v) = a by rw [h₁]; abel) ▸ ha,
      (show -d-(-E x+v) = b by rw [h₂]; abel) ▸ hb,sub_eq_zero.mpr h₃⟩
  · rintro ⟨ha,hb,hz⟩
    exact ⟨_,ha,_,hb,by abel,by abel,sub_eq_zero.mp hz⟩

variable [CompleteSpace X] [CompleteSpace Y]

theorem block_maximal (E : X →L[ℝ] Y) (T : Y →L[ℝ] X) (A : X → Set X) (B : Y → Set Y)
    (hadj : ∀ x z, ⟪x,T z⟫_ℝ = ⟪E x,z⟫_ℝ) (hA : MonotoneGraph A) (hB : MonotoneGraph B)
    (rA : ∀ t > 0, ∀ w, ∃ y, Resolves A t w y) (rB : ∀ t > 0, ∀ w, ∃ y, Resolves B t w y) :
    MaximalMonotoneGraph (blockGraph E T A B) := by
  refine maximal_add_linear (D := diagonal A B) ?_ ?_ (skewBlock E T) ?_
  · rintro x y u v ⟨hu,hb,h₀⟩ ⟨hv,hb',h₀'⟩
    simp only [WithLp.prod_inner_apply,WithLp.ofLp_fst,WithLp.ofLp_snd,WithLp.sub_fst,WithLp.sub_snd,h₀,h₀',
      sub_self,inner_zero_right,add_zero]
    exact add_nonneg (hA hu hv) (hB hb hb')
  · intro t ht w
    obtain ⟨x,a,ha,hx⟩ := rA t ht w.fst
    obtain ⟨z,b,hb,hz⟩ := rB t ht w.snd.fst
    exact ⟨triple x z w.snd.snd,triple a b 0,⟨ha,hb,rfl⟩,
      by apply triple_ext <;> first | exact hx | exact hz | simp [triple]⟩
  · intro p
    change 0 ≤ ⟪p.fst,T p.snd.fst-T p.snd.snd⟫_ℝ + (⟪p.snd.fst,-E p.fst+p.snd.snd⟫_ℝ+
      ⟪p.snd.snd,E p.fst-p.snd.fst⟫_ℝ)
    simpa [add_assoc] using block_monotone E.toLinearMap T.toLinearMap hadj p.fst 0 p.snd.fst
      p.snd.snd 0 (by simp) (by simp)

/-- Maximality of 𝒜_E for the paper's two closed proper convex objectives. -/
theorem objective_block_maximal [FiniteDimensional ℝ X] [FiniteDimensional ℝ Y]
    (f : Objective X) (g : Objective Y) (E : X →L[ℝ] Y) {c : ℝ} (hc : 0 < c) :
    MaximalMonotoneGraph (blockGraph E E.adjoint (f.slope c) (g.slope c)) :=
  block_maximal E E.adjoint _ _ E.adjoint_inner_right (f.slope_monotone hc) (g.slope_monotone hc)
    (fun _ ht ↦ f.slope_full_range hc ht) (fun _ ht ↦ g.slope_full_range hc ht)

end
end Applications.ADMM
