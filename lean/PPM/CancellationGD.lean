import PPM.CancellationDefs

/-! Exact evaluation counts for constant-step GD in `ex:gd-cancellation`. -/
namespace PPM.Cancellation

private theorem m_bounds : 417/1000 ≤ m ∧ m ≤ 418/1000 := by
  have h := Real.sq_sqrt (by norm_num : (0:ℝ) ≤ 2)
  have hp := Real.sqrt_nonneg 2
  unfold m
  constructor <;> nlinarith

private theorem coordinates (t : ℝ) (n : ℕ) :
    H (gd t n) 0 = m * (1 - t*m)^n ∧ H (gd t n) 1 = 8 * (1 - t)^n := by
  have h : gd t n 0 = (1 - t*m)^n ∧ gd t n 1 = 8 * (1 - t)^n := by
    induction n with
    | zero => simp [gd, x₀]
    | succ n ih =>
      simp [gd, H, ih.1, ih.2, pow_succ]
      constructor <;> ring
  simp [H, h.1, h.2]

/-- A lower bound on a coordinate multiplier excludes all stops up to index k. -/
private theorem early {a b c q : ℝ} {n k : ℕ} (ha : 0 ≤ a) (hab : a ≤ b)
    (hq : 0 ≤ q) (hq' : q ≤ 1) (hc : q ≤ |c|) (hn : n ≤ k)
    (h : δ < a*q^k) : δ < ‖b*c^n‖ := by
  rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (ha.trans hab), abs_pow]
  exact h.trans_le (mul_le_mul hab ((pow_le_pow_of_le_one hq hq' hn).trans
    (pow_le_pow_left₀ hq hc n)) (pow_nonneg hq k) (ha.trans hab))

private theorem upper {t q : ℝ} {n : ℕ} (hq : |1-t*m| ≤ q)
    (h : (418/1000*q^n)^2 + (8*(1-t)^n)^2 ≤ δ^2) : ‖H (gd t n)‖ ≤ δ := by
  apply (sq_le_sq₀ (norm_nonneg _) (by unfold δ; norm_num : 0 ≤ δ)).mp
  rw [EuclideanSpace.real_norm_sq_eq, Fin.sum_univ_two, (coordinates t n).1, (coordinates t n).2]
  apply le_trans _ h
  apply add_le_add_left
  rw [← sq_abs, abs_mul, abs_pow, abs_of_nonneg (show 0 ≤ m by linarith [m_bounds.1])]
  exact pow_le_pow_left₀ (mul_nonneg (by linarith [m_bounds.1]) (by positivity))
    (mul_le_mul m_bounds.2 (pow_le_pow_left₀ (abs_nonneg _) hq _) (by positivity)
      (by norm_num)) 2

theorem gd_counts :
    (∀ t : ℝ, 0 < t → ∀ n : ℕ, n < 16 → δ < ‖H (gd t n)‖) ∧
    ‖H (gd (34/25) 16)‖ ≤ δ ∧
    (∀ n : ℕ, n < 24 → δ < ‖H (gd 1 n)‖) ∧ ‖H (gd 1 24)‖ ≤ δ := by
  obtain ⟨hl, hu⟩ := m_bounds
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro t _ n hn
    rcases le_total t (34/25) with ht | ht
    · apply lt_of_lt_of_le _ (PiLp.norm_apply_le (H (gd t n)) 0)
      rw [(coordinates t n).1]
      apply early (by norm_num) hl (q := 1-34/25*(418/1000)) (by norm_num)
        (by norm_num) _ (show n ≤ 15 by omega) (by norm_num [δ])
      have hprod := mul_le_mul_of_nonneg_right ht (show 0 ≤ m by linarith)
      linarith [le_abs_self (1 - t*m)]
    · apply lt_of_lt_of_le _ (PiLp.norm_apply_le (H (gd t n)) 1)
      rw [(coordinates t n).2]
      apply early (by norm_num) le_rfl (q := 9/25) (by norm_num)
        (by norm_num) _ (show n ≤ 15 by omega) (by norm_num [δ])
      linarith [neg_le_abs (1-t)]
  · apply upper (q := 1-34/25*(417/1000)) _ (by norm_num [δ])
    rw [abs_le]
    constructor <;> linarith
  · intro n hn
    apply lt_of_lt_of_le _ (PiLp.norm_apply_le (H (gd 1 n)) 0)
    rw [(coordinates 1 n).1]
    apply early (by norm_num) hl (q := 582/1000) (by norm_num)
      (by norm_num) _ (show n ≤ 23 by omega) (by norm_num [δ])
    linarith [le_abs_self (1-1*m)]
  · apply upper (q := 583/1000) _ (by norm_num [δ])
    rw [abs_le]
    constructor <;> linarith

end PPM.Cancellation
