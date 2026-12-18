import PPM.Defs
import Applications.FirstOrder
import OuterConvergence.Rates

/-! Objective decrease and termination for the smooth convex PPM. -/
namespace PPM

open Finset
open scoped RealInnerProductSpace
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Completing the square keeps the convexity gap in the distance estimate. -/
private theorem gap_expansion (x w u g : E) {γ a : ℝ} (hγ : 0 < γ)
    (hgap : a ≤ ⟪g, w-u⟫) :
    ‖x-γ • g-u‖^2 + 2*γ*a ≤ ‖x-u‖^2 - ‖x-w‖^2 + ‖w+γ • g-x‖^2 := by
  rw [show x-γ • g-u = (x-u)-γ • g by abel, norm_sub_sq_real (x-u),
    show w+γ • g-x = γ • g-(x-w) by abel, norm_sub_sq_real (γ • g),
    real_inner_comm (γ • g) (x-u), real_inner_smul_left, real_inner_smul_left]
  simp only [inner_sub_right] at hgap ⊢
  linarith only [mul_le_mul_of_nonneg_left hgap hγ.le]

omit [InnerProductSpace ℝ E] in
private theorem relative_penalty {x w d : E} {σ : ℝ} (hσ : 0 ≤ σ) (hs : σ < 1)
    (h : ‖w+d-x‖ ≤ σ*‖w-x‖) :
    (1-σ)/(1+σ)*‖d‖^2 ≤ ‖x-w‖^2 - ‖w+d-x‖^2 := by
  have ha : ‖d‖ ≤ (1+σ)*‖w-x‖ := by
    have ht := norm_sub_le (w+d-x) (w-x)
    rw [show w+d-x-(w-x) = d by abel] at ht
    linarith
  have hd := pow_le_pow_left₀ (norm_nonneg d) ha 2
  have he := pow_le_pow_left₀ (norm_nonneg _) h 2
  rw [norm_sub_rev x, div_mul_eq_mul_div, div_le_iff₀ (show 0 < 1+σ by linarith)]
  linarith only [mul_le_mul_of_nonneg_left hd (sub_nonneg.mpr hs.le),
    mul_le_mul_of_nonneg_left he (show 0 ≤ 1+σ by linarith)]


private theorem best_gap {γ B : ℝ} {K : ℕ} {a b : ℕ → ℝ} (hγ : 0 < γ) (hK : 0 < K)
    (hn : ∀ k, 0 ≤ b k)
    (hB : ∑ k ∈ range K, (2*γ*a k + b k) ≤ B) :
    ∃ k < K, a k ≤ B / (2*γ*K) := by
  have hK' : 0 < (K : ℝ) := by exact_mod_cast hK
  have ha : ∑ k ∈ range K, 2*γ*a k ≤ B :=
    (sum_le_sum fun k _ => le_add_of_nonneg_right (hn k)).trans hB
  rw [← mul_sum] at ha
  have hsum : ∑ k ∈ range K, a k ≤ ∑ _k ∈ range K, B / (2*γ*K) := by
    rw [sum_const, card_range, nsmul_eq_mul]
    exact ((le_div_iff₀' (by positivity : 0 < 2*γ)).mpr ha).trans_eq (by field_simp)
  simpa only [mem_range] using exists_le_of_sum_le ⟨0, mem_range.mpr hK⟩ hsum

private theorem count_bound {γ σ δ B : ℝ} {K : ℕ} {a b : ℕ → ℝ}
    (hγ : 0 < γ) (hσ : 0 ≤ σ) (hs : σ < 1) (hδ : 0 < δ)
    (ha : ∀ k, 0 ≤ a k) (hb : ∀ k < K, γ*δ < b k)
    (hB : ∑ k ∈ range K, (a k + (1-σ)/(1+σ)*(b k)^2) ≤ B) :
    K ≤ ⌊(1+σ)*B/(γ^2*δ^2*(1-σ))⌋₊ ∧
      (0 < K → (K : ℝ) < (1+σ)*B/(γ^2*δ^2*(1-σ))) := by
  have hg : 0 < (1-σ)/(1+σ) := div_pos (sub_pos.mpr hs) (by linarith)
  have ht : 0 < (1-σ)/(1+σ)*(γ*δ)^2 := by positivity
  have he : (1+σ)*B/(γ^2*δ^2*(1-σ)) = B / ((1-σ)/(1+σ)*(γ*δ)^2) := by
    have : 0 < 1-σ := by linarith
    field_simp
  rw [he]
  apply OuterConvergence.stopping_floor ht _ hB
  intro k hk
  exact (mul_lt_mul_of_pos_left (pow_lt_pow_left₀ (hb k hk) (by positivity)
    (by decide : 2 ≠ 0)) hg).trans_le (le_add_of_nonneg_left (ha k))

variable [FiniteDimensional ℝ E]

/-- `lem:one-step-decrease-inequality`. The first estimate needs only convexity.
The second uses the relative test to absorb the squared error. -/
theorem Problem.decrease (p : Problem E) (x w u : E) (_hu : u ∈ p.minimizers)
    (σ : ℝ) (hσ : 0 ≤ σ) (hs : σ < 1) :
    ‖x-p.γ • p.g w-u‖^2 + 2*p.γ*(p.f w - p.f u) ≤
      ‖x-u‖^2 - ‖x-w‖^2 + ‖p.e x w‖^2 ∧
    (‖p.e x w‖ ≤ σ*‖w-x‖ →
      ‖x-p.γ • p.g w-u‖^2 + 2*p.γ*(p.f w-p.f u) + (1-σ)/(1+σ)*‖p.γ • p.g w‖^2 ≤
        ‖x-u‖^2) := by
  have hc := Applications.Proximal.models_of_convex_lipschitz_gradient p.convex p.grad p.lip
  have hg : p.f w-p.f u ≤ ⟪p.g w,w-u⟫ := by
    have hh := (hc w u).1
    rw [← neg_sub w u, inner_neg_right] at hh
    linarith
  have h := gap_expansion x w u (p.g w) p.hγ hg
  refine ⟨h, fun ht => ?_⟩
  linarith only [h, relative_penalty (d := p.γ • p.g w) hσ hs ht]

namespace Run
variable {p : Problem E} {σ δ : ℝ} (r : Run p σ δ)

private theorem relative_of_accepted {k : ℕ} (hk : r.accepted k) :
    ‖p.e (r.x k) (r.candidate k)‖ ≤ σ * ‖r.candidate k - r.x k‖ := by
  classical
  have h : r.passes k (r.N k) := by
    rw [N, dif_pos hk.1]
    exact Nat.find_spec hk.1
  exact h.resolve_left (not_le.mpr hk.2)

/-- `thm:convergence-guarantee`. Telescope the strengthened decrease along every
accepted prefix, then take the infimum over the comparison minimizer. -/
theorem energy (hσ : 0 ≤ σ) (hs : σ < 1) (hf : r.Follows)
    (u : E) (hu : u ∈ p.minimizers) (K : ℕ) (hk : r.reached K) :
    (∑ k ∈ range K, (2*p.γ*(p.f (r.candidate k)-p.f u) +
        (1-σ)/(1+σ)*‖p.γ • p.g (r.candidate k)‖^2)) ≤ Metric.infDist (r.x 0) p.minimizers ^ 2 ∧
    (0 < K → ∃ k < K, p.f (r.candidate k)-p.f u ≤
      Metric.infDist (r.x 0) p.minimizers ^ 2 / (2*p.γ*K)) := by
  have hg : 0 ≤ (1-σ)/(1+σ) := div_nonneg (by linarith) (by linarith)
  have hb (k : ℕ) : 0 ≤ (1-σ)/(1+σ)*‖p.γ • p.g (r.candidate k)‖^2 := by positivity
  suffices H : (∑ k ∈ range K, (2*p.γ*(p.f (r.candidate k)-p.f u) +
        (1-σ)/(1+σ)*‖p.γ • p.g (r.candidate k)‖^2)) ≤ Metric.infDist (r.x 0) p.minimizers ^ 2 by
    exact ⟨H, fun hK => best_gap p.hγ hK hb H⟩
  apply OuterConvergence.le_infDist_sq ⟨u, hu⟩
  · exact sum_nonneg fun k _ =>
      add_nonneg (mul_nonneg (mul_nonneg (by norm_num) p.hγ.le) (sub_nonneg.mpr (hu _))) (hb k)
  intro v hv
  have heq : p.f v = p.f u := le_antisymm (hv u) (hu v)
  have hstep (k : ℕ) (hi : k ∈ range K) :
      2*p.γ*(p.f (r.candidate k)-p.f u) + (1-σ)/(1+σ)*‖p.γ • p.g (r.candidate k)‖^2 ≤
        ‖r.x k-v‖^2 - ‖r.x (k+1)-v‖^2 := by
    have hlt := mem_range.mp hi
    have hacc := hk k hlt
    have hreach : r.reached k := fun i h => hk i (h.trans hlt)
    have hd := (p.decrease (r.x k) (r.candidate k) v hv σ hσ hs).2
      (r.relative_of_accepted hacc)
    rw [heq] at hd
    rw [(hf.advance k hreach hacc).1]
    linarith only [hd]
  have hsum := sum_le_sum hstep
  rw [sum_range_sub'] at hsum
  exact hsum.trans (sub_le_self _ (sq_nonneg _))

private theorem prefix_bound (hσ : 0 ≤ σ) (hs : σ < 1) (hd : 0 < δ)
    (hf : r.Follows) (K : ℕ) (hk : r.reached K) :
    K ≤ ⌊(1+σ) * Metric.infDist (r.x 0) p.minimizers ^ 2 / (p.γ^2*δ^2*(1-σ))⌋₊ ∧
    (0 < K → (K:ℝ) < (1+σ) * Metric.infDist (r.x 0) p.minimizers ^ 2 / (p.γ^2*δ^2*(1-σ))) := by
  obtain ⟨u, hu⟩ := p.attained
  apply count_bound p.hγ hσ hs hd _ _ (r.energy hσ hs hf u hu K hk).1
  · exact fun k => mul_nonneg (mul_nonneg (by norm_num) p.hγ.le) (sub_nonneg.mpr (hu _))
  · intro k hi
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos p.hγ]
    exact mul_lt_mul_of_pos_left (hk k hi).2 p.hγ

/-- `thm:convergence-guarantee`. A first nonaccepted index exists by the count
bound. Its inner solve must exit, so the terminal test holds there. -/
theorem termination (hσ : 0 ≤ σ) (hs : σ < 1) (hd : 0 < δ) (hf : r.Follows)
    (hex : ∀ k, r.reached k → r.exits k) :
    ∃ K, r.terminal K ∧
      K ≤ ⌊(1+σ) * Metric.infDist (r.x 0) p.minimizers ^ 2 / (p.γ^2*δ^2*(1-σ))⌋₊ ∧
      (0 < K → (K:ℝ) < (1+σ) * Metric.infDist (r.x 0) p.minimizers ^ 2 / (p.γ^2*δ^2*(1-σ))) := by
  classical
  have h : ∃ k, ¬r.accepted k := by
    by_contra! hall
    let M := ⌊(1+σ) * Metric.infDist (r.x 0) p.minimizers ^ 2 / (p.γ^2*δ^2*(1-σ))⌋₊
    exact Nat.not_succ_le_self M (r.prefix_bound hσ hs hd hf (M+1) fun i _ => hall i).1
  let K := Nat.find h
  have hk : r.reached K := fun _ hi => not_not.mp (Nat.find_min h hi)
  have hx := hex K hk
  refine ⟨K, ⟨hk, hx, ?_⟩, r.prefix_bound hσ hs hd hf K hk⟩
  exact le_of_not_gt (fun hgt => Nat.find_spec h ⟨hx, hgt⟩)

end Run
end PPM
