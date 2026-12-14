import InnerAnalysis.Basic
import OuterConvergence.Basic

/-! The two graph tests give the threshold and β in the stopping bounds.
Here d = γz and τ = γδ. A block contains s inner iterations. -/
open MeasureTheory OuterConvergence
namespace GeneralInexactness.Inner
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

def passes (σ τ : ℝ) (w y d : E) : Prop := ‖d‖ ≤ τ ∨ ‖d-(w-y)‖ ≤ σ*‖w-y‖
noncomputable def threshold (J : E → E) (σ τ : ℝ) (w : E) :=
  σ/(1+σ)*max ‖OuterConvergence.residual J w‖ τ

theorem failure_of_graph {J : E → E} (F : Firm J) {σ τ : ℝ} (hs : 0 < σ) {w y d : E}
    (hg : J (d+y) = y) (h : ¬passes σ τ w y d) :
    threshold J σ τ w < ‖d-(w-y)‖ := by
  have H := (graph_components (w := w) F hg).2
  have he : ‖y-J w‖ ≤ ‖d-(w-y)‖ := by nlinarith [sq_nonneg ‖d-OuterConvergence.residual J w‖,norm_nonneg (d-(w-y))]
  apply failure_threshold hs (d := ‖w-y‖) (z := ‖d‖)
  · calc
      _ = ‖(w-y)+(y-J w)‖ := by congr 1; dsimp [OuterConvergence.residual]; abel
      _ ≤ _ := (norm_add_le ..).trans (by linarith)
  · simpa using norm_add_le (d-(w-y)) (w-y)
  · exact lt_of_not_ge fun h' ↦ h (Or.inr h')
  · exact lt_of_not_ge fun h' ↦ h (Or.inl h')

omit [InnerProductSpace ℝ E] in
theorem threshold_pos {J : E → E} {σ τ : ℝ} (hs : 0 < σ) (ht : 0 < τ) (w : E) :
    0 < threshold J σ τ w := mul_pos (div_pos hs (by linarith)) (lt_max_of_lt_right ht)

theorem cutoff_stride (α : ℝ) (s : ℕ) (β : ℝ) :
    cutoff β (α^s) = max (Real.log β) 0 / (s*Real.log (1/α)) := by
  simp [cutoff, Real.log_pow]

/-- First passing block under a pointwise contraction, including an exact cold start. -/
theorem deterministic_graph_stopping {J : E → E} (F : Firm J) {σ τ α C : ℝ}
    (hs : 0 < σ) (hτ : 0 < τ) (ha : 0 < α) (ha' : α < 1) (hC : 0 ≤ C)
    (w : E) (s : ℕ) (hs' : 0 < s) (y d : ℕ → E) (hg : ∀ j, J (d j+y j) = y j)
    (hc : ∀ j, ‖d j-(w-y j)‖^2 ≤ C*α^(s*j)*‖d 0-(w-y 0)‖^2) :
    let β := C*‖d 0-(w-y 0)‖^2 / (threshold J σ τ w)^2
    ∃ j ≤ ⌈max (Real.log β) 0 / (s*Real.log (1/α))⌉₊, passes σ τ w (y j) (d j) := by
  dsimp only
  rw [← cutoff_stride α s]
  apply deterministic_stopping (by positivity) (pow_pos ha _) (pow_lt_one₀ ha.le ha' hs'.ne')
  intro j hj
  by_contra hf
  have H := failure_of_graph F hs (hg j) hf
  have Ht := threshold_pos (J := J) hs hτ w
  rw [div_mul_eq_mul_div, div_le_one (by positivity)] at hj
  have h := hc j
  rw [pow_mul] at h
  nlinarith [sq_lt_sq' (by linarith) H]

/-- The conditional tail criterion applied to the graph-pair contraction. -/
theorem graph_tail {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    {J : E → E} (F : Firm J) {σ τ B : ℝ} (hs : 0 < σ) (hτ : 0 < τ)
    (w : E) (y d : Ω → E) (A : Set Ω) (hg : ∀ ω ∈ A, J (d ω+y ω) = y ω)
    (hf : ∀ ω ∈ A, ¬passes σ τ w (y ω) (d ω))
    (hi : Integrable (fun ω ↦ ‖d ω-(w-y ω)‖^2) μ)
    (hc : ∫ ω, ‖d ω-(w-y ω)‖^2 ∂μ ≤ B) :
    μ.real A ≤ min 1 (B/(threshold J σ τ w)^2) := by
  have ht := threshold_pos (J := J) hs hτ w
  exact stopping_tail μ (sq_pos_of_pos ht) hi (ae_of_all _ fun ω ↦ sq_nonneg _)
    (fun ω h ↦ pow_le_pow_left₀ ht.le (failure_of_graph F hs (hg ω h) (hf ω h)).le 2) hc

end GeneralInexactness.Inner
