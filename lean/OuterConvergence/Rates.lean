import OuterConvergence.Basic

namespace OuterConvergence

open Finset Filter
open scoped Topology

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- The first `K` updates were accepted. -/
def Prefix (J : E → E) (σ : ℝ) (w d : ℕ → E) (K : ℕ) : Prop :=
  ∀ k < K, w (k+1) = w k - d k ∧ ∃ y, Accepted J σ (w k) y (d k)

noncomputable abbrev gain (σ : ℝ) := (1-σ)/(1+σ)
noncomputable abbrev distance (J : E → E) (x : E) := Metric.infDist x (fixed J)

omit [InnerProductSpace ℝ E] in
theorem le_infDist_sq {x : E} {S : Set E} (hS : S.Nonempty) {a : ℝ}
    (ha : 0 ≤ a) (h : ∀ p ∈ S, a ≤ ‖x-p‖^2) : a ≤ (Metric.infDist x S)^2 := by
  have hs : √a ≤ Metric.infDist x S := (Metric.le_infDist hS).2 fun p hp =>
    Real.sqrt_le_iff.mpr ⟨dist_nonneg, by simpa [dist_eq_norm] using h p hp⟩
  simpa [Real.sq_sqrt ha] using pow_le_pow_left₀ (Real.sqrt_nonneg _) hs 2

variable {J : E → E} {σ : ℝ} {w d : ℕ → E} {K : ℕ}

/-- Distance decrease for both quantities controlled by the one-step lemma. -/
theorem Prefix.step (run : Prefix J σ w d K) (F : Firm J) (hS : (fixed J).Nonempty)
    (hs : 0 ≤ σ) (hs' : σ < 1) {k : ℕ} (hk : k < K) :
    distance J (w (k+1))^2 + gain σ * ‖d k‖^2 ≤ distance J (w k)^2 ∧
    distance J (w (k+1))^2 + gain σ * ‖residual J (w k)‖^2 ≤ distance J (w k)^2 := by
  obtain ⟨hw, y, hy⟩ := run k hk
  have hg : 0 ≤ gain σ := div_nonneg (by linarith) (by linarith)
  have step {r : ℝ} (hr : 0 ≤ r) (hb : r ≤ (1+σ)*‖w k-y‖) :
      distance J (w (k+1))^2 + gain σ*r^2 ≤ distance J (w k)^2 := by
    apply le_infDist_sq hS (by positivity)
    intro p hp
    have hdist := Metric.infDist_le_dist_of_mem (x := w (k+1)) hp
    rw [dist_eq_norm, hw] at hdist
    exact (add_le_add_left (pow_le_pow_left₀ Metric.infDist_nonneg
      (by simpa [hw] using hdist) 2) _).trans (hy.decrease F hs hs' hp hr hb)
  exact ⟨step (norm_nonneg _) (hy.bounds F hs hs').2.1.2,
    step (norm_nonneg _) (hy.bounds F hs hs').1.2⟩

theorem Prefix.energy (run : Prefix J σ w d K) (F : Firm J) (hS : (fixed J).Nonempty)
    (hs : 0 ≤ σ) (hs' : σ < 1) :
    ∑ k ∈ range K, ‖d k‖^2 ≤ distance J (w 0)^2 / gain σ := by
  have hg : 0 < gain σ := div_pos (by linarith) (by linarith)
  have hstep := sum_le_sum (s := range K) (fun k hk =>
    (le_sub_iff_add_le').2 (run.step F hS hs hs' (mem_range.mp hk)).1)
  rw [← mul_sum, sum_range_sub'] at hstep
  exact (le_div_iff₀ hg).2 (by nlinarith [sq_nonneg (distance J (w K))])

/-- If all accepted slopes exceed the tolerance, the strictly valid comparison
is with the real budget. Its natural-number floor is a weak upper bound. -/
theorem stopping_floor {a : ℕ → ℝ} {B t : ℝ} (ht : 0 < t)
    (hn : ∀ k < K, t < a k) (hB : ∑ k ∈ range K, a k ≤ B) :
    K ≤ ⌊B/t⌋₊ ∧ (0 < K → (K : ℝ) < B/t) := by
  have h (hK : 0 < K) : (K : ℝ) < B/t := by
    apply (lt_div_iff₀ ht).2
    have hlt := sum_lt_sum_of_nonempty (s := range K)
      ⟨0, mem_range.mpr hK⟩ (fun k hk => hn k (mem_range.mp hk))
    simpa using hlt.trans_le hB
  exact ⟨by by_cases hK : 0 < K; exact Nat.le_floor (h hK).le; omega, h⟩

theorem Prefix.stopping (run : Prefix J σ w d K) (F : Firm J) (hS : (fixed J).Nonempty)
    (hs : 0 ≤ σ) (hs' : σ < 1) {t : ℝ} (ht : 0 < t) (live : ∀ k < K, t < ‖d k‖) :
    K ≤ ⌊(distance J (w 0)^2 / gain σ) / t^2⌋₊ := by
  exact (stopping_floor (sq_pos_of_pos ht)
    (fun k hk => pow_lt_pow_left₀ (live k hk) ht.le (by decide : 2 ≠ 0))
    (run.energy F hS hs hs')).1

theorem best_certificate {H : Type*} [NormedAddCommGroup H] [NormedSpace ℝ H]
    (C : E →L[ℝ] H) (z : ℕ → E) {γ B : ℝ} (hγ : 0 < γ) (hK : 0 < K)
    (hB : ∑ k ∈ range K, ‖γ • z k‖^2 ≤ B) :
    ∃ k < K, ‖C (z k)‖ ≤ ‖C‖ * √(B / K) / γ := by
  have hK' : 0 < (K : ℝ) := by exact_mod_cast hK
  obtain ⟨k, hk, h⟩ : ∃ k < K, ‖γ • z k‖^2 ≤ B/K := by
    by_contra! h
    have hlt := sum_lt_sum_of_nonempty (s := range K)
      ⟨0, mem_range.mpr hK⟩ (fun k hk => h k (mem_range.mp hk))
    simp [hK'.ne', mul_div_cancel₀] at hlt
    linarith
  have hb := (Real.le_sqrt (norm_nonneg _) ((sq_nonneg _).trans h)).2 h
  rw [norm_smul, Real.norm_eq_abs, abs_of_pos hγ] at hb
  refine ⟨k, hk, (le_div_iff₀ hγ).2 ?_⟩
  nlinarith [mul_le_mul_of_nonneg_left hb (norm_nonneg C),
    mul_le_mul_of_nonneg_right (C.le_opNorm (z k)) hγ.le]

/-- Squared-distance linear convergence for an error-bound constant `Λ ≥ 1`. -/
theorem Prefix.linear (run : Prefix J σ w d K) (F : Firm J) (hS : (fixed J).Nonempty)
    (hs : 0 ≤ σ) (hs' : σ < 1) {Λ : ℝ} (hΛ : 1 ≤ Λ)
    (eb : ∀ k < K, distance J (w k) ≤ Λ*‖residual J (w k)‖) :
    ∀ k ≤ K, distance J (w k)^2 ≤ (1-gain σ/Λ^2)^k * distance J (w 0)^2 := by
  have hL : 0 < Λ^2 := by positivity
  have hg : 0 ≤ gain σ := div_nonneg (by linarith) (by linarith)
  have hg1 : gain σ ≤ 1 := (div_le_one (by linarith)).2 (by linarith)
  have hω : 0 ≤ 1-gain σ/Λ^2 := sub_nonneg.mpr ((div_le_one hL).2 (by nlinarith))
  intro k hk
  induction k with
  | zero => simp
  | succ k ih =>
    have hk' : k < K := by omega
    have h := pow_le_pow_left₀ Metric.infDist_nonneg (eb k hk') 2
    have hsmall : gain σ/Λ^2 * distance J (w k)^2 ≤ gain σ * ‖residual J (w k)‖^2 := by
      rw [div_mul_eq_mul_div, div_le_iff₀ hL]
      nlinarith [mul_le_mul_of_nonneg_left h hg]
    calc
      _ ≤ (1-gain σ/Λ^2)*distance J (w k)^2 := by
        nlinarith [(run.step F hS hs hs' hk').2]
      _ ≤ _ := by rw [pow_succ' (1-gain σ/Λ^2) k, mul_assoc]; exact mul_le_mul_of_nonneg_left (ih hk'.le) hω

/-- Integer logarithmic stopping bound when `0 < ω < 1`. Here `A` is the initial
squared distance and `t` is the positive squared stopping threshold. -/
theorem stopping_log {A t ω : ℝ} (ht : 0 < t) (hA : 0 < A) (hω : 0 < ω) (hω' : ω < 1)
    (live : ∀ k < K, t < ω^k*A) : K ≤ ⌈(Real.log A - Real.log t)/(-Real.log ω)⌉₊ := by
  by_contra! h
  let n := ⌈(Real.log A - Real.log t)/(-Real.log ω)⌉₊
  have hlog := Real.log_lt_log ht (live n h)
  rw [Real.log_mul (pow_pos hω _).ne' hA.ne', Real.log_pow] at hlog
  have hceil := (div_le_iff₀ (neg_pos.mpr (Real.log_neg hω hω'))).mp
    (Nat.le_ceil ((Real.log A - Real.log t)/(-Real.log ω)))
  change Real.log A - Real.log t ≤ (n : ℝ)*(-Real.log ω) at hceil
  linarith

/-- A power threshold form of the stopping bound valid also at zero initial
distance or zero contraction factor. The scaled tolerance is `t = γδ`. -/
theorem Prefix.stopping_power (run : Prefix J σ w d K) (F : Firm J) (hS : (fixed J).Nonempty)
    (hs : 0 ≤ σ) (hs' : σ < 1) {Λ t : ℝ} (hΛ : 1 ≤ Λ) (ht : 0 < t)
    (eb : ∀ k < K, distance J (w k) ≤ Λ*‖residual J (w k)‖)
    (live : ∀ k < K, t < ‖d k‖) {n : ℕ}
    (hn : (1-gain σ/Λ^2)^n * distance J (w 0)^2 ≤ ((1-σ)*t)^2) : K ≤ n := by
  by_contra! hn'
  obtain ⟨_, y, hy⟩ := run n hn'
  have hnorm := ((hy.bounds F hs hs').2.2.2).trans (F.residual_le_infDist hS)
  have hlt := (mul_lt_mul_of_pos_left (live n hn') (sub_pos.mpr hs')).trans_le hnorm
  exact (not_lt_of_ge ((run.linear F hS hs hs' hΛ eb n hn'.le).trans hn))
    (pow_lt_pow_left₀ hlt (by positivity) (by decide : 2 ≠ 0))

theorem Prefix.stopping_log (run : Prefix J σ w d K) (F : Firm J) (hS : (fixed J).Nonempty)
    (hs : 0 ≤ σ) (hs' : σ < 1) {Λ t : ℝ} (hΛ : 1 ≤ Λ) (ht : 0 < t)
    (eb : ∀ k < K, distance J (w k) ≤ Λ*‖residual J (w k)‖)
    (live : ∀ k < K, t < ‖d k‖) (hw : 0 < distance J (w 0))
    (hω : 0 < 1-gain σ/Λ^2) :
    K ≤ ⌈(Real.log (distance J (w 0)^2) - Real.log (((1-σ)*t)^2)) /
      (-Real.log (1-gain σ/Λ^2))⌉₊ := by
  have hg : 0 < gain σ := div_pos (by linarith) (by linarith)
  have hω' : 1-gain σ/Λ^2 < 1 := by
    have := div_pos hg (sq_pos_of_pos (show 0 < Λ by linarith))
    linarith
  apply OuterConvergence.stopping_log (by positivity) (sq_pos_of_pos hw) hω hω'
  intro k hk
  by_contra! h
  exact (Nat.not_le_of_lt hk) (run.stopping_power F hS hs hs' hΛ ht eb live h)

/-- The minimum among the first `n+1` terms. -/
noncomputable def best (a : ℕ → ℝ) (n : ℕ) :=
  (range (n+1)).inf' nonempty_range_add_one a

/-- Best-iterate little-o estimate: `(n+1) min_{k≤n} aₖ → 0` for a nonnegative
sequence with bounded partial sums. Apply with `a k = ‖z k‖²`. -/
theorem best_little_o {a : ℕ → ℝ} {B : ℝ} (ha : ∀ k, 0 ≤ a k)
    (hB : ∀ n, ∑ k ∈ range n, a k ≤ B) :
    Tendsto (fun n : ℕ => ((n+1 : ℕ) : ℝ) * best a n) atTop (𝓝 0) := by
  let S (n : ℕ) := ∑ k ∈ range n, a k
  have hsum := (summable_of_sum_range_le ha hB).tendsto_sum_tsum_nat
  have h₁ : Tendsto (fun n : ℕ => n+1) atTop atTop := tendsto_add_atTop_nat 1
  have h₂ : Tendsto (fun n : ℕ => (n+1)/2) atTop atTop := by
    apply tendsto_atTop.2
    intro b
    filter_upwards [eventually_ge_atTop (2*b)] with n hn
    omega
  have hm (n) : 0 ≤ best a n := le_inf' _ _ (fun k _ => ha k)
  apply squeeze_zero (g := fun n => 2*(S (n+1)-S ((n+1)/2))) (fun n => by
    exact mul_nonneg (Nat.cast_nonneg _) (hm n))
  · intro n
    let l := (n+1)/2
    have he : l ≤ n+1 := Nat.div_le_self _ _
    have htail := sum_le_sum (s := Ico l (n+1)) (f := fun _ => best a n)
      (g := a) (fun k hk => inf'_le a (mem_range.mpr (mem_Ico.mp hk).2))
    simp only [sum_const, Nat.card_Ico, nsmul_eq_mul, sum_Ico_eq_sub a he] at htail
    have hc : (n+1 : ℝ) ≤ 2*(((n+1-l : ℕ) : ℝ)) := by
      exact_mod_cast (show n+1 ≤ 2*(n+1-l) by dsimp [l]; omega)
    dsimp only [S]
    push_cast
    nlinarith [mul_le_mul_of_nonneg_right hc (hm n)]
  · simpa [S] using ((hsum.comp h₁).sub (hsum.comp h₂)).const_mul 2

theorem best_update_little_o {z : ℕ → E} {γ : ℝ} (hγ : 0 < γ)
    (run : ∀ n, Prefix J σ w (fun k => γ • z k) n) (F : Firm J)
    (hS : (fixed J).Nonempty) (hs : 0 ≤ σ) (hs' : σ < 1) :
    Tendsto (fun n : ℕ => ((n+1 : ℕ) : ℝ) * best (fun k => ‖z k‖^2) n) atTop (𝓝 0) := by
  apply best_little_o (B := distance J (w 0)^2 / gain σ / γ^2) (fun _ => sq_nonneg _)
  intro n
  have h := (run n).energy F hS hs hs'
  simpa only [le_div_iff₀ (sq_pos_of_pos hγ), mul_comm (∑ k ∈ range n, ‖z k‖^2) _,
    norm_smul, Real.norm_eq_abs, abs_of_pos hγ, mul_pow, mul_sum] using h

/-- Exact projection onto the origin with `w₀=1, γ=1, δ=9/10`.
There is one accepted step, equaling the floored energy budget. With the valid
error-bound constant `Λ=2`, the unrounded logarithmic bound is less than one. -/
theorem stopping_rounding_example :
    let J : ℝ → ℝ := fun _ => 0
    let w : ℕ → ℝ := fun k => if k = 0 then 1 else 0
    Firm J ∧ Prefix J 0 w w 1 ∧ (9/10 : ℝ) < ‖w 0‖ ∧ ‖w 1‖ ≤ 9/10 ∧
    (∀ v, distance J v ≤ 2*‖residual J v‖) ∧
    ⌊(1 : ℝ)/(9/10)^2⌋₊ = 1 ∧
    (Real.log 1 - Real.log ((9/10)^2))/(-Real.log (3/4)) < 1 := by
  dsimp only
  refine ⟨fun _ _ => by simp, ?_, by norm_num, by norm_num, ?_, by norm_num, ?_⟩
  · intro k hk
    have : k = 0 := by omega
    subst k
    exact ⟨by norm_num, 0, ⟨rfl, by norm_num⟩⟩
  · intro v
    have hz : (0 : ℝ) ∈ fixed (fun _ : ℝ => (0 : ℝ)) := rfl
    have h := Metric.infDist_le_dist_of_mem (x := v) hz
    simp only [residual, sub_zero]
    rw [dist_zero_right] at h
    exact h.trans (by linarith [norm_nonneg v])
  · rw [div_lt_one (neg_pos.mpr (Real.log_neg (by norm_num) (by norm_num))), Real.log_one]
    linarith [Real.log_lt_log (by norm_num : 0 < (3/4 : ℝ))
      (by norm_num : (3/4 : ℝ) < (9/10)^2)]

end OuterConvergence
