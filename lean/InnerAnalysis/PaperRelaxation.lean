import InnerAnalysis.PaperWork

/-! Relaxed PPM, including its terminal inclusion and deterministic accuracy bound. -/
namespace Paper.InnerProof
open OuterConvergence GeneralInexactness.Inner MeasureTheory ProbabilityTheory Finset Real
noncomputable section
variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]

theorem deterministic_accuracy (p : InnerParams) {J : H → H} (F : Firm J)
    (fixed : (OuterConvergence.fixed J).Nonempty) {γ θ D : ℝ} (hγ : 0 < γ) (hθ : 0 < θ)
    (hadm : p.σ < (2-θ)/θ) (rule : ∀ τ > 0, WorkRule J p.σ τ p.C₀ θ D)
    (x : ℝ → InnerPath H) (run : ∀ δ > 0, (x δ).Follows J p.σ (γ*δ) θ)
    (contract : ∀ δ > 0, (x δ).Contracts p) {w₀ : H} {E₀ : ℝ}
    (cold : ∀ δ > 0, (x δ).w 0 = w₀ ∧ (x δ).errorSq 0 0 = E₀) :
    (fun δ => (x δ).work p (γ*δ)) =O[nhdsWithin 0 (Set.Ioi 0)] (fun δ : ℝ => 1/δ^2) := by
  have hE : 0 ≤ E₀ := by rw [← (cold 1 zero_lt_one).2]; exact sq_nonneg _
  refine io_bigO (J := J) (w₀ := w₀) (k := fun δ => ((x δ).Kδ p.σ (γ*δ):ℝ)) hγ hE (rule 1 zero_lt_one).one_le
    (relaxed_coefficient_pos hθ p.hσ.le hadm)
    (fun δ _ => sum_nonneg fun k _ => mul_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _))
    ?_ (p.s:ℝ) (Nat.cast_nonneg _) ?_
  · intro δ hδ
    have ret k : ∃ j, passesInner p.σ (γ*δ) ((x δ).w k) ((x δ).y k j) ((x δ).d k j) := by
      obtain ⟨j,_,hj⟩ := deterministic_graph_stopping F p.hσ (mul_pos hγ hδ) p.hα p.hα1
        (zero_le_one.trans p.hC₀) _ p.s p.hs _ _ ((run δ hδ).graph k) (contract δ hδ k)
      exact ⟨j,hj⟩
    exact Nat.cast_le.mpr (by simpa only [← (cold δ hδ).1] using
      (path_bounds F fixed (mul_pos hγ hδ) hθ hadm (run δ hδ) ret).1)
  · intro δ hδ
    let τ := γ*δ
    let β := innerBeta p J τ w₀ E₀
    let a := log (1/p.α)
    have ha : 0 < a := log_pos ((one_lt_div p.hα).2 p.hα1)
    have hs : (0:ℝ)<p.s := Nat.cast_pos.2 p.hs
    have he := (bound_deterministic F fixed (mul_pos hγ hδ) hθ hadm (rule _ (mul_pos hγ hδ))
      (run δ hδ) (contract δ hδ)).2
    simp only [(cold δ hδ).1,(cold δ hδ).2] at he
    have hr : (p.s:ℝ)*(⌈max (log β) 0/(p.s*a)⌉₊:ℝ) ≤ p.s+max (log β) 0/a := by
      have hh := mul_le_mul_of_nonneg_left (Nat.ceil_lt_add_one
        (div_nonneg (le_max_right (log β) 0) (mul_pos hs ha).le)).le hs.le
      exact hh.trans_eq (by field_simp; ring)
    exact he.trans (add_le_add (add_le_add hr le_rfl) le_rfl)

variable {G : Type*} [NormedAddCommGroup G] [InnerProductSpace ℝ G] [CompleteSpace G] [CompleteSpace H]

theorem exit_certificate (C : H →L[ℝ] G) (A : G → Set G) {γ δ : ℝ} (hγ : 0 < γ)
    (hm : MaximalMonotone (reducedOperator C A)) {d y : H}
    (hg : resolvent (reducedOperator C A) γ (d+y) = y) (hd : ‖d‖ ≤ γ*δ) :
    ∃ u z, C.adjoint u=y ∧ γ • z=d ∧ ‖z‖ ≤ δ ∧ C z ∈ A u ∧
      Metric.infDist 0 (A u) ≤ ‖C z‖ ∧ ‖C z‖ ≤ ‖C‖*δ ∧
      ‖y-resolvent (reducedOperator C A) γ y‖ ≤ γ*δ := by
  have h := resolution hm hγ (d+y)
  rw [hg] at h
  obtain ⟨z,⟨u,hu,hz⟩,hzy⟩ := h
  have hdz : γ • z = d := by calc
    _ = (y+γ • z)-y := by abel
    _ = d := by rw [← hzy]; abel
  have hzn : ‖z‖ ≤ δ := by
    rw [← hdz,norm_smul, Real.norm_eq_abs,abs_of_pos hγ] at hd
    exact le_of_mul_le_mul_left hd hγ
  refine ⟨u,z,hu,hdz,hzn,hz,?_⟩
  simpa only [← hu] using OuterConvergence.terminal_certificate C hm.1 hγ (resolution hm hγ) hz hzn

end
end Paper.InnerProof
