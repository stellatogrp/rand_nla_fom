import OuterConvergence.Rates

/-! Graph/resolvent interface and the relaxed update (prop:relaxed-inexact-ppm). -/
namespace OuterConvergence
open scoped RealInnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {B : E → Set E} {J : E → E} {γ σ θ : ℝ} {w p y z d : E}

theorem accepted_of_graph (hm : MonotoneGraph B) (hγ : 0 < γ)
    (hJ : ∀ x, Resolves B γ x (J x)) (hg : z ∈ B y)
    (ht : ‖γ • z - (w-y)‖ ≤ σ*‖w-y‖) : Accepted J σ w y (γ • z) :=
  ⟨resolvent_unique hm hγ (hJ _) ⟨z, hg, add_comm ..⟩, ht⟩

theorem fixed_eq_zeros (hm : MonotoneGraph B) (hγ : 0 < γ) (hJ : ∀ x, Resolves B γ x (J x)) :
    fixed J = {p | 0 ∈ B p} := by
  ext p
  change J p = p ↔ _
  constructor
  · intro hp
    obtain ⟨v, hv, he⟩ := hJ p
    rw [hp] at he hv
    have hz : γ • v = 0 := by simpa using (add_left_cancel (show p + γ • v = p + 0 by simpa using he.symm))
    simpa [(smul_eq_zero.mp hz).resolve_left hγ.ne'] using hv
  · intro hp
    exact resolvent_unique hm hγ (hJ _) ⟨0, hp, by simp⟩

theorem Accepted.relaxed_decrease (h : Accepted J σ w y d) (F : Firm J)
    (hσ : 0 ≤ σ) (hs : σ < 1) (ht : 0 ≤ θ) (hp : p ∈ fixed J) :
    ‖w - θ • d - p‖^2 + θ*(2/(1+σ)-θ)*‖d‖^2 ≤ ‖w-p‖^2 := by
  have he := h.decrease F hσ hs hp (norm_nonneg d) (h.bounds F hσ hs).2.1.2
  rw [show w-d-p = (w-p)-d by abel, norm_sub_sq_real] at he
  rw [show w-θ • d-p = (w-p)-θ • d by abel, norm_sub_sq_real, real_inner_smul_right,
    norm_smul, Real.norm_eq_abs, abs_of_nonneg ht]
  have he' : (2/(1+σ))*‖d‖^2 ≤ 2*⟪w-p,d⟫ := by
    have hs' : 2/(1+σ) = 1 + (1-σ)/(1+σ) := by field_simp; ring
    rw [hs']; linarith
  nlinarith [mul_le_mul_of_nonneg_left he' ht]

theorem relaxed_coefficient_pos (ht : 0 < θ) (hσ : 0 ≤ σ) (hadm : σ < (2-θ)/θ) :
    0 < θ*(2/(1+σ)-θ) := by
  apply mul_pos ht (sub_pos.mpr ((lt_div_iff₀ (by linarith : 0 < 1+σ)).2 ?_))
  linarith [(lt_div_iff₀ ht).mp hadm]

/-- The deterministic bound on every accepted prefix, with scaled tolerance `t = γδ`. -/
theorem relaxed_stopping {w d : ℕ → E} {K : ℕ} {t : ℝ} (F : Firm J)
    (hS : (fixed J).Nonempty) (hσ : 0 ≤ σ) (hs : σ < 1) (ht : 0 < θ)
    (hadm : σ < (2-θ)/θ) (htol : 0 < t)
    (run : ∀ k < K, w (k+1) = w k - θ • d k ∧ ∃ y, Accepted J σ (w k) y (d k))
    (live : ∀ k < K, t < ‖d k‖) :
    K ≤ ⌊distance J (w 0)^2 / (θ*(2/(1+σ)-θ)*t^2)⌋₊ := by
  let c := θ*(2/(1+σ)-θ)
  have hc : 0 < c := relaxed_coefficient_pos ht hσ hadm
  have hsum : c*(∑ k ∈ Finset.range K, ‖d k‖^2) ≤ distance J (w 0)^2 := by
    apply le_infDist_sq hS (by positivity)
    intro p hp
    have hstep (k) (hk : k ∈ Finset.range K) :
        c*‖d k‖^2 ≤ ‖w k-p‖^2 - ‖w (k+1)-p‖^2 := by
      obtain ⟨hw,y,hy⟩ := run k (Finset.mem_range.mp hk)
      rw [hw]
      exact (le_sub_iff_add_le').2 (hy.relaxed_decrease F hσ hs ht.le hp)
    have hh := Finset.sum_le_sum hstep
    rw [← Finset.mul_sum, Finset.sum_range_sub'] at hh
    linarith [sq_nonneg ‖w K-p‖]
  have energy : ∑ k ∈ Finset.range K, ‖d k‖^2 ≤ distance J (w 0)^2 / c :=
    (le_div_iff₀ hc).2 (by simpa only [mul_comm c] using hsum)
  simpa [div_div, c] using (stopping_floor (sq_pos_of_pos htol)
    (fun k hk => pow_lt_pow_left₀ (live k hk) htol.le (by decide : 2 ≠ 0)) energy).1

/-- On any path where each reached inner solve returns a graph pair, the first terminal
test succeeds within the outer budget. Take θ=1 for the original algorithm. The
terminal pair need only pass the absolute test, even if its relative test fails. -/
theorem algorithm_terminates {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    [CompleteSpace E] [CompleteSpace H] (C : E →L[ℝ] H) (A : H → Set H)
    (hm : MonotoneGraph (reducedGraph C A)) (hS : {x | 0 ∈ reducedGraph C A x}.Nonempty)
    (hγ : 0 < γ) (hJ : ∀ x, Resolves (reducedGraph C A) γ x (J x))
    (hσ : 0 ≤ σ) (hs : σ < 1) (ht : 0 < θ) (hadm : σ < (2-θ)/θ)
    {δ : ℝ} (hδ : 0 < δ) (w z : ℕ → E) (u : ℕ → H)
    (run : ∀ k, (∀ i < k, δ < ‖z i‖) → C (z k) ∈ A (u k) ∧
      (δ < ‖z k‖ → w (k+1) = w k - θ • (γ • z k) ∧
        ‖γ • z k - (w k-C.adjoint (u k))‖ ≤ σ*‖w k-C.adjoint (u k)‖)) :
    ∃ K ≤ ⌊(Metric.infDist (w 0) {x | 0 ∈ reducedGraph C A x})^2 /
      (θ*(2/(1+σ)-θ)*(γ*δ)^2)⌋₊, (∀ i < K, δ < ‖z i‖) ∧ ‖z K‖ ≤ δ ∧
      C (z K) ∈ A (u K) ∧ Metric.infDist 0 (A (u K)) ≤ ‖C (z K)‖ ∧
      ‖C (z K)‖ ≤ ‖C‖*δ ∧ ‖residual J (C.adjoint (u K))‖ ≤ γ*δ := by
  classical
  let M := ⌊distance J (w 0)^2 / (θ*(2/(1+σ)-θ)*(γ*δ)^2)⌋₊
  have heq := fixed_eq_zeros hm hγ hJ
  have cap (n : ℕ) (live : ∀ i < n, δ < ‖z i‖) : n ≤ M := by
    apply relaxed_stopping (w := w) (d := fun k => γ • z k) (resolvent_monotonicity hm hγ.le hJ)
      (heq.symm ▸ hS) hσ hs ht hadm (mul_pos hγ hδ)
    · intro k hk
      obtain ⟨hg, hp⟩ := run k (fun i hi => live i (hi.trans hk))
      obtain ⟨hw, hrel⟩ := hp (live k hk)
      exact ⟨hw, _, accepted_of_graph hm hγ hJ ⟨_,rfl,hg⟩ hrel⟩
    · intro k hk
      simpa [norm_smul, abs_of_pos hγ] using mul_lt_mul_of_pos_left (live k hk) hγ
  have hex : ∃ k, ‖z k‖ ≤ δ := by
    by_contra! h
    exact Nat.not_succ_le_self M (cap (M+1) (fun i _ => h i))
  let K := Nat.find hex
  have stop : ‖z K‖ ≤ δ := Nat.find_spec hex
  have before : ∀ i < K, δ < ‖z i‖ := fun _ hi => lt_of_not_ge (Nat.find_min hex hi)
  have hg := (run K before).1
  refine ⟨K, ?_, before, stop, hg, terminal_certificate C hm hγ hJ hg stop⟩
  simpa only [M, distance, heq] using cap K before

/-- The normal cone to `{0}` has zero resolvent. Its admissible scalar orbit
alternates at the parameter boundary and grows without bound above it. -/
theorem relaxation_boundary (hσ : 0 ≤ σ) (θ : ℝ) :
    let r := 1-θ*(1+σ)
    Firm (fun _ : ℝ => (0 : ℝ)) ∧
    (∀ k : ℕ, Accepted (fun _ : ℝ => 0) σ (r^k) 0 ((1+σ)*r^k) ∧
      r^(k+1) = r^k - θ*((1+σ)*r^k)) ∧
    (θ*(1+σ) = 2 → ∀ k : ℕ, r^k = (-1)^k) ∧
    (2 < θ*(1+σ) → Filter.Tendsto (fun k : ℕ => ‖r^k‖) Filter.atTop Filter.atTop) := by
  dsimp only
  refine ⟨fun _ _ => by simp, ?_, ?_, ?_⟩
  · intro k
    refine ⟨⟨rfl, ?_⟩, by rw [pow_succ]; ring⟩
    rw [sub_zero, show (1+σ)*(1-θ*(1+σ))^k-(1-θ*(1+σ))^k = σ*(1-θ*(1+σ))^k by ring,
      norm_mul, Real.norm_eq_abs σ, abs_of_nonneg hσ]
  · intro h k; rw [h]; norm_num
  · intro h
    simp only [norm_pow]
    apply tendsto_pow_atTop_atTop_of_one_lt
    rw [Real.norm_eq_abs, abs_of_neg (by linarith)]
    linarith

theorem Accepted.relaxed_drift (h : Accepted J σ w y d) (F : Firm J)
    (hσ : 0 ≤ σ) (hs : σ < 1) (ht : 0 ≤ θ) :
    ‖d + y - (w - θ • d)‖ ≤ ((σ+θ)/(1-σ))*‖residual J w‖ ∧
    ‖residual J (w - θ • d)‖ ≤ (1+θ/(1-σ))*‖residual J w‖ := by
  have hb := (h.bounds F hσ hs).2.2
  have hc : 0 < 1-σ := by linarith
  have ht' : ‖θ • d‖ = θ*‖d‖ := by rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg ht]
  constructor
  · have htri := norm_add_le (d-(w-y)) (θ • d)
    rw [show d-(w-y)+θ • d = d+y-(w-θ • d) by abel, ht'] at htri
    rw [div_mul_eq_mul_div, le_div_iff₀ hc]
    nlinarith [mul_le_mul_of_nonneg_right htri hc.le, mul_le_mul_of_nonneg_left hb.2 ht, hb.1]
  · have htri := (norm_sub_norm_le (residual J (w-θ • d)) (residual J w)).trans
      (F.residual_le (w-θ • d) w)
    rw [show w-θ • d-w = -(θ • d) by abel, norm_neg, ht'] at htri
    rw [add_mul, one_mul, div_mul_eq_mul_div, ← sub_le_iff_le_add', le_div_iff₀ hc]
    nlinarith [mul_le_mul_of_nonneg_right htri hc.le, mul_le_mul_of_nonneg_left hb.2 ht]

theorem relaxed_constants {C : ℝ} (hC : 1 ≤ C) (hσ : 0 < σ) (hs : σ < 1) (ht : 0 < θ) :
    (1+θ/(1-σ))^2 ≤ (1+σ)^2*C*((σ+θ)/(1-σ))^2/σ^2 := by
  have hp : 0 < 1-σ := by linarith
  have h : 1+θ/(1-σ) ≤ (1+σ)*((σ+θ)/(1-σ))/σ := by
    field_simp
    nlinarith [sq_nonneg σ]
  have hsq := pow_le_pow_left₀ (show 0 ≤ 1+θ/(1-σ) by positivity) h 2
  calc _ ≤ _ := hsq
       _ ≤ C * ((1+σ)*((σ+θ)/(1-σ))/σ)^2 := le_mul_of_one_le_left (sq_nonneg _) hC
       _ = _ := by ring

end OuterConvergence
