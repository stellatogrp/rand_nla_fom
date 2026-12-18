import PPM.Defs
import InnerAnalysis.Deterministic

/-! Deterministic inner solves. A check at index ℓ follows exactly ℓ steps.
In the graph lemmas the scaled slope is γ∇f and the tolerance is γδ. -/

namespace PPM
open GeneralInexactness.Inner OuterConvergence Finset Real
noncomputable section
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [FiniteDimensional ℝ E] (p : Problem E)

private theorem error_eq (x w : E) : p.γ • p.g w - (x-w) = p.e x w := by
  unfold Problem.e
  abel

private theorem passes_iff (σ δ : ℝ) (x w : E) :
    passes σ (p.γ*δ) x w (p.γ • p.g w) ↔
    ‖p.g w‖ ≤ δ ∨ ‖p.e x w‖ ≤ σ*‖w-x‖ := by
  rw [passes, error_eq, norm_sub_rev x w, norm_smul, Real.norm_eq_abs, abs_of_pos p.hγ,
    mul_le_mul_iff_right₀ p.hγ]

private theorem accepted_pair (graph : ∀ w, p.prox (p.γ • p.g w + w) = w)
    {σ : ℝ} {x w : E} (h : ‖p.e x w‖ ≤ σ*‖w-x‖) :
    Accepted p.prox σ x w (p.γ • p.g w) := by
  refine ⟨graph w, ?_⟩
  rw [error_eq, norm_sub_rev x w]
  exact h

private theorem contraction {α C₀ : ℝ} {x : E} {w : ℕ → E}
    (hc : ∀ ℓ, ‖p.e x (w ℓ)‖^2 ≤ C₀ * α^ℓ * ‖p.e x (w 0)‖^2) (ℓ : ℕ) :
    ‖p.γ • p.g (w ℓ) - (x - w ℓ)‖^2 ≤
      C₀ * α^(1*ℓ) * ‖p.γ • p.g (w 0) - (x - w 0)‖^2 := by
  rw [error_eq, error_eq, one_mul]
  exact hc ℓ

namespace Run
variable {p : Problem E} {σ δ C₀ α : ℝ} (r : Run p σ δ)

/-- The proof of `thm:deterministic-total` uses the radius before squaring. -/
def radius (k : ℕ) := max ‖p.R (r.x k)‖ (p.γ*δ)

theorem radiusSq_eq (hδ : 0 < δ) (k : ℕ) : r.radiusSq k = (r.radius k)^2 := by
  unfold radiusSq radius
  rw [← mul_pow]
  rcases le_total ‖p.R (r.x k)‖ (p.γ*δ) with h | h
  · rw [max_eq_right h, max_eq_right (pow_le_pow_left₀ (norm_nonneg _) h 2)]
  · rw [max_eq_left h, max_eq_left (pow_le_pow_left₀ (mul_pos p.hγ hδ).le h 2)]

/-- Convert the logarithm in the note to the library expression even when β = 0. -/
theorem logPlus_β (hC : 1 ≤ C₀) (k : ℕ) :
    logPlus (r.β C₀ k) = max (log (r.β C₀ k)) 0 := by
  have hb : 0 ≤ r.β C₀ k := by
    have : 0 ≤ C₀ := zero_le_one.trans hC
    unfold β radiusSq
    positivity
  unfold logPlus
  rcases le_total (r.β C₀ k) 1 with h | h
  · rw [max_eq_left h, log_one, max_eq_right (log_nonpos hb h)]
  · rw [max_eq_right h, max_eq_left (log_nonneg h)]

private theorem first_pass {k : ℕ} (hex : r.exits k) :
    IsLeast {ℓ | r.passes k ℓ} (r.N k) := by
  classical
  rw [N, dif_pos hex]
  exact ⟨Nat.find_spec hex, fun _ h => Nat.find_min' hex h⟩

private theorem β_eq (hσ : 0 < σ) (hδ : 0 < δ) (C₀ : ℝ) (k : ℕ) :
    C₀ * ‖p.γ • p.g (r.w k 0) - (r.x k - r.w k 0)‖^2 /
      (threshold p.prox σ (p.γ*δ) (r.x k))^2 = r.β C₀ k := by
  rw [error_eq, β, r.radiusSq_eq hδ]
  change C₀ * _ / (σ/(1+σ)*r.radius k)^2 = _
  have hr : 0 < r.radius k := lt_max_of_lt_right (mul_pos p.hγ hδ)
  field_simp

/-- Specialize the graph stopping inequality to a single inner step between checks. -/
theorem per_step (F : Firm p.prox) (graph : ∀ w, p.prox (p.γ • p.g w + w) = w)
    (hσ : 0 < σ) (hδ : 0 < δ) (hC : 1 ≤ C₀) (ha : 0 < α) (ha' : α < 1)
    (k : ℕ) (hc : r.Contracts C₀ α k) :
    IsLeast {ℓ | r.passes k ℓ} (r.N k) ∧
    r.N k ≤ ⌈max (log (r.β C₀ k)) 0 / log (1/α)⌉₊ ∧
    (⌈max (log (r.β C₀ k)) 0 / log (1/α)⌉₊ : ℝ) ≤ 1 + max (log (r.β C₀ k)) 0 / log (1/α) := by
  obtain ⟨j,hj,hp⟩ := deterministic_graph_stopping F hσ (mul_pos p.hγ hδ) ha ha'
    (zero_le_one.trans hC) (r.x k) 1 Nat.one_pos (r.w k) (fun ℓ => p.γ • p.g (r.w k ℓ))
    (fun ℓ => graph _) (contraction p hc)
  rw [r.β_eq hσ hδ, Nat.cast_one, one_mul] at hj
  have hpass : r.passes k j := (passes_iff p σ δ _ _).mp hp
  have hfirst := r.first_pass (k := k) ⟨j,hpass⟩
  have hn := (hfirst.2 hpass).trans hj
  have hr := log_pos ((one_lt_div ha).2 ha')
  refine ⟨hfirst, hn, ?_⟩
  rw [add_comm]
  exact (Nat.ceil_lt_add_one (div_nonneg (le_max_right _ _) hr.le)).le

private theorem accepted_at (graph : ∀ w, p.prox (p.γ • p.g w + w) = w)
    {k : ℕ} (hk : r.accepted k) :
    Accepted p.prox σ (r.x k) (r.candidate k) (p.γ • p.g (r.candidate k)) := by
  have hpass : r.passes k (r.N k) := (r.first_pass hk.1).1
  exact accepted_pair p graph (hpass.resolve_left (not_le.mpr hk.2))

/-- At a reached solve k+1 the initial candidate is exactly the previous exit. -/
theorem beta_bound (F : Firm p.prox) (graph : ∀ w, p.prox (p.γ • p.g w + w) = w)
    (run : r.Follows) (hσ : 0 < σ) (hs : σ < 1) (hδ : 0 < δ) (hC : 1 ≤ C₀)
    (k : ℕ) (hk : r.reached (k+1)) :
    r.β C₀ (k+1) ≤ D σ C₀ * ‖p.R (r.x k)‖^2 / (r.radius (k+1))^2 := by
  have ha := hk k (Nat.lt_succ_self _)
  obtain ⟨hu,hw⟩ := run.advance k (fun i hi => hk i (Nat.lt_succ_of_lt hi)) ha
  have hd := ((r.accepted_at graph ha).relaxed_drift F hσ.le hs zero_le_one).1
  have he : ‖p.e (r.x (k+1)) (r.w (k+1) 0)‖ ≤ G σ * ‖p.R (r.x k)‖ := by
    rw [hu, hw, Problem.e, add_comm (r.candidate k), G, add_comm 1 σ]
    simpa only [one_smul, Problem.R, OuterConvergence.residual] using hd
  have he₂ := pow_le_pow_left₀ (norm_nonneg _) he 2
  rw [mul_pow] at he₂
  have hr : 0 < r.radius (k+1) := lt_max_of_lt_right (mul_pos p.hγ hδ)
  have hd' : 0 ≤ (1+σ)^2*C₀/σ^2 :=
    div_nonneg (mul_nonneg (sq_nonneg _) (zero_le_one.trans hC)) (sq_nonneg _)
  rw [β, r.radiusSq_eq hδ, D]
  convert warm_beta hd' (sq_pos_of_pos hr) he₂ using 1 <;> ring

/-- Sum the realized counts up to and including the terminal solve. -/
theorem total (F : Firm p.prox) (graph : ∀ w, p.prox (p.γ • p.g w + w) = w)
    (run : r.Follows) (hσ : 0 < σ) (hs : σ < 1) (hδ : 0 < δ) (hC : 1 ≤ C₀)
    (ha : 0 < α) (ha' : α < 1) (hc : ∀ k, r.reached k → r.Contracts C₀ α k)
    (K : ℕ) (hK : r.terminal K) :
    ∑ k ∈ range (K+1), (r.N k : ℝ) ≤
      (⌈max (log (r.β C₀ 0)) 0 / log (1/α)⌉₊ : ℝ) + K*(1+log (D σ C₀)/log (1/α)) +
        log ((r.radius 0)^2/(p.γ*δ)^2)/log (1/α) := by
  have reachedK k (hk : k ≤ K) : r.reached k := fun i hi => hK.1 i (hi.trans_le hk)
  have advance k (hk : k < K) := run.advance k (reachedK k hk.le) (hK.1 k hk)
  have rule : WorkRule p.prox σ (p.γ*δ) C₀ 1 (D σ C₀) := by
    rw [D, G, add_comm 1 σ]
    simpa only [add_comm σ 1] using relaxed_rule F hσ hs (mul_pos p.hγ hδ) hC zero_lt_one
  have h := deterministic_total F rule hσ (mul_pos p.hγ hδ) ha ha' hC Nat.one_pos
    K r.x r.w (fun k ℓ => p.γ • p.g (r.w k ℓ)) r.N
    (fun k _ ℓ => graph _) (fun k hk => contraction p (hc k (reachedK k hk)))
    (fun k _ j hj => by
      have hp : r.passes k j := (passes_iff p σ δ _ _).mp hj
      exact (r.first_pass (k := k) ⟨j,hp⟩).2 hp)
    (fun k hk => r.accepted_at graph (hK.1 k hk))
    (fun k hk => by rw [one_smul]; exact (advance k hk).1)
    (fun k hk => ⟨(advance k hk).2, by rw [(advance k hk).2]; rfl⟩)
  simpa only [Nat.cast_one, one_mul, initialRatio, r.β_eq hσ hδ, clippedSq, radius,
    Problem.R, OuterConvergence.residual] using h

end Run
end
end PPM
