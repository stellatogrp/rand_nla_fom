import InnerAnalysis.WarmStart

/-! Both sharp warm-start factors are attained by explicit planar resolvents.
We identify the Euclidean plane with the complex numbers. -/
namespace GeneralInexactness.Inner

open OuterConvergence

private noncomputable def clip (shift cap : ℝ) (z : ℂ) : ℂ := ↑(min cap (z.re + shift))

private theorem clip_firm (s m : ℝ) : Firm (clip s m) := by
  intro x y
  simp [Complex.inner, Complex.mul_re, OuterConvergence.residual, clip]
  rcases le_total (x.re+s) m with hx | hx <;> rcases le_total (y.re+s) m with hy | hy <;>
    simp [hx, hy]
  all_goals first | solve_by_elim | (apply mul_nonneg <;> linarith) |
    (apply mul_nonneg_of_nonpos_of_nonpos <;> linarith)

private theorem clip_fixed {s : ℝ} (hs : 0 ≤ s) (m : ℝ) : (fixed (clip s m)).Nonempty := by
  exact ⟨(m : ℂ), by simp [fixed, clip, hs]⟩

private theorem squared (z : ℂ) : ‖z‖ ^ 2 = z.re^2 + z.im^2 := by
  rw [Complex.sq_norm, Complex.normSq_apply, sq, sq]

/-- The maximizing normalized error parameter in each of the three branches. -/
private theorem maximizer {σ : ℝ} (hs : 0 < σ) (hs' : σ < 1) :
    ∃ t : ℝ, 1 ≤ t ∧ (1-σ)*t ≤ 1 ∧
      4+4*σ*t-(3-4*σ^2)*t^2 = warmFactorSq σ := by
  unfold warmFactorSq
  split_ifs with h₁ h₂
  · exact ⟨1, by norm_num, by linarith, by ring⟩
  · have hp : 0 < 3-4*σ^2 := lt_of_lt_of_le (by positivity : 0 < 2*σ*(1-σ)) h₂
    refine ⟨2*σ/(3-4*σ^2), (le_div_iff₀ hp).2 (by linarith), ?_, ?_⟩
    · rw [← mul_div_assoc, div_le_one hp]; linarith
    · field_simp; ring
  · have hp : 0 < 1-σ := by linarith
    refine ⟨1/(1-σ), (le_div_iff₀ hp).2 (by linarith), ?_, ?_⟩
    · rw [mul_one_div_cancel hp.ne']
    · field_simp; ring

theorem warm_start_sharp {σ : ℝ} (hs : 0 < σ) (hs' : σ < 1) :
    ∃ (J : ℂ → ℂ) (w y d : ℂ), Firm J ∧ (fixed J).Nonempty ∧ Accepted J σ w y d ∧
      ‖OuterConvergence.residual J w‖ = 1 ∧ ‖d + y - (w-d)‖^2 = warmFactorSq σ := by
  obtain ⟨t, ht, ht', hmax⟩ := maximizer hs hs'
  let e := σ*t
  have he : 0 < e := mul_pos hs (by linarith)
  have hden : 0 < e^2+2*e := by positivity
  let u := √((t^2-1)/(e^2+2*e))
  have hu := Real.sq_sqrt (show 0 ≤ (t^2-1)/(e^2+2*e) by
    apply div_nonneg _ hden.le; nlinarith)
  change u^2 = _ at hu
  have ha : u^2*(e^2+2*e) = t^2-1 := (eq_div_iff hden.ne').1 hu
  have hu1 : u^2 ≤ 1 := by
    rw [hu, div_le_one hden]
    have hle : t ≤ e+1 := by dsimp [e]; linarith
    nlinarith [pow_le_pow_left₀ (by linarith : 0 ≤ t) hle 2]
  let v := √(1-u^2)
  have hv : v^2 = 1-u^2 := Real.sq_sqrt (by linarith)
  let w : ℂ := ⟨-u, v⟩
  let y : ℂ := ↑(e*u)
  let d : ℂ := ⟨-u, (1+e)*v⟩
  let J := clip u (e*u)
  have hu0 : 0 ≤ u := Real.sqrt_nonneg _
  have hJ : J w = 0 := by simp [J, clip, w, mul_nonneg he.le hu0]
  have hg : J (d+y) = y := by simp [J, clip, d, y]
  have hw : ‖OuterConvergence.residual J w‖^2 = 1 := by simp [hJ, OuterConvergence.residual, w, squared, hv]
  have hd : ‖d-(w-y)‖^2 = e^2 := by
    simp only [squared, Complex.sub_re, Complex.sub_im, w, d, y, Complex.ofReal_re,
      Complex.ofReal_im]
    linear_combination e^2 * hv
  have hwy : ‖w-y‖^2 = t^2 := by
    simp only [squared, Complex.sub_re, Complex.sub_im, w, y, Complex.ofReal_re, Complex.ofReal_im]
    linear_combination ha + hv
  refine ⟨J, w, y, d, clip_firm _ _, clip_fixed hu0 _, ⟨hg, ?_⟩, ?_, ?_⟩
  · have heq : ‖d-(w-y)‖ = e := by nlinarith [norm_nonneg (d-(w-y))]
    have htq : ‖w-y‖ = t := by nlinarith [norm_nonneg (w-y)]
    rw [heq, htq]
  · nlinarith [norm_nonneg (OuterConvergence.residual J w)]
  · rw [← hmax]
    simp only [squared, Complex.sub_re, Complex.sub_im, Complex.add_re, Complex.add_im,
      w, d, y, Complex.ofReal_re, Complex.ofReal_im]
    rw [mul_assoc (4 : ℝ) σ t]
    change _ = 4+4*e - (3-4*σ^2)*t^2
    have he2 : e^2 = σ^2*t^2 := by dsimp [e]; ring
    linear_combination (1+2*e)^2 * hv - 3*ha + 4*he2

/-- A one-sided real threshold and zero imaginary resolvent attain Hσ. -/
theorem residual_drift_sharp {σ : ℝ} (hs : 0 < σ) (hs' : σ < 1) :
    ∃ (J : ℂ → ℂ) (w y d : ℂ), Firm J ∧ (fixed J).Nonempty ∧ Accepted J σ w y d ∧
      ‖OuterConvergence.residual J w‖ = 1 ∧ (1-σ^2)*‖OuterConvergence.residual J (w-d)‖^2 = 1 ∧
      ‖d+y-(w-d)‖^2 = (1/(1-σ^2))^2 := by
  have hp : 0 < 1-σ^2 := by nlinarith [mul_pos (sub_pos.mpr hs') (show 0 < 1+σ by linarith)]
  let L := 1/(1-σ^2)
  have hL : L*(1-σ^2) = 1 := div_mul_cancel₀ _ hp.ne'
  have hL1 : 1 ≤ L := (le_div_iff₀ hp).2 (by nlinarith [sq_nonneg σ])
  let b := √(L-1)
  have hb : b^2 = L-1 := Real.sq_sqrt (sub_nonneg.mpr hL1)
  let w : ℂ := ⟨-1-L, 0⟩
  let y : ℂ := -1
  let d : ℂ := ⟨-1,b⟩
  let J := clip 1 0
  have hj : J w = ↑(-L) := by simp [J, clip, w, show -1-L+1 = -L by ring, min_eq_right (by linarith : -L ≤ 0)]
  have hn : J (w-d) = ↑(1-L) := by
    apply congrArg Complex.ofReal
    change min 0 (-1-L-(-1)+1) = 1-L
    rw [show -1-L-(-1)+1 = 1-L by ring, min_eq_right (by linarith : 1-L ≤ 0)]
  have hg : J (d+y) = y := by norm_num [J, clip, d, y]
  have hw : ‖OuterConvergence.residual J w‖^2 = 1 := by simp [OuterConvergence.residual, hj, squared, w]
  have hd : ‖d-(w-y)‖^2 = σ^2*‖w-y‖^2 := by
    simp [squared, w, y, d]
    linear_combination hb + L*hL
  refine ⟨J, w, y, d, clip_firm _ _, clip_fixed (by norm_num : (0:ℝ) ≤ 1) _,
    ⟨hg, ?_⟩, ?_, ?_, ?_⟩
  · nlinarith [norm_nonneg (d-(w-y)), mul_nonneg hs.le (norm_nonneg (w-y))]
  · nlinarith [norm_nonneg (OuterConvergence.residual J w)]
  · simp [OuterConvergence.residual, hn, squared, w, d]
    linear_combination (1-σ^2)*hb + hL

  · change _ = L^2
    simp [squared, w, y, d]
    linear_combination 4*hb

theorem warm_dominates_drift {σ : ℝ} (hs : 0 < σ) (hs' : σ < 1) :
    1/(1-σ^2) ≤ warmFactorSq σ := by
  obtain ⟨J, w, y, d, F, _, h, hr, _, he⟩ := residual_drift_sharp hs hs'
  have hi := (accepted_drift h F hs hs').1
  rw [he, hr, one_pow, mul_one] at hi
  have hp : 0 < 1-σ^2 := by nlinarith [mul_pos (sub_pos.mpr hs') (show 0 < 1+σ by linarith)]
  have hL : 1 ≤ 1/(1-σ^2) := (le_div_iff₀ hp).2 (by nlinarith [sq_nonneg σ])
  nlinarith [sq_nonneg (1/(1-σ^2)-1)]

theorem warm_strictMono : StrictMonoOn warmFactorSq (Set.Ioo 0 1) := by
  intro x hx y hy hxy
  obtain ⟨t, ht, ht', hm⟩ := maximizer hx.1 hx.2
  have htp : 0 < t := by linarith
  have hh := quadratic_max hy.1 hy.2 (by norm_num : (0 : ℝ) ≤ 1) ht
    (show (1-y)*t ≤ 1 by nlinarith [mul_pos (sub_pos.mpr hxy) htp])
  rw [← hm]
  have hsq := pow_lt_pow_left₀ hxy hx.1.le (by decide : 2 ≠ 0)
  nlinarith [mul_pos (sub_pos.mpr hxy) htp, mul_pos (sub_pos.mpr hsq) (sq_pos_of_pos htp)]

/-- A clamped maximizer gives one continuous formula across both breakpoints. -/
theorem warm_continuous : ContinuousOn warmFactorSq (Set.Ioo 0 1) := by
  let den (x : ℝ) := max (2*x*(1-x)) (3-4*x^2)
  let t (x : ℝ) := max 1 (2*x/den x)
  have hd (x : ℝ) (hx : x ∈ Set.Ioo (0:ℝ) 1) : 0 < den x :=
    lt_of_lt_of_le (mul_pos (mul_pos (by norm_num) hx.1) (sub_pos.mpr hx.2)) (le_max_left ..)
  have hc : ContinuousOn t (Set.Ioo 0 1) := by
    dsimp [t, den]
    fun_prop (disch := exact fun x hx => (hd x hx).ne')
  apply (show ContinuousOn (fun x => 4+4*x*t x-(3-4*x^2)*(t x)^2) (Set.Ioo 0 1) by fun_prop).congr
  intro x hx
  change warmFactorSq x = 4+4*x*t x-(3-4*x^2)*(t x)^2
  have hpos := hx.1
  have hone := hx.2
  change 0 < x at hpos
  change x < 1 at hone
  unfold warmFactorSq
  split_ifs with h₁ h₂
  · have hle : 2*x*(1-x) ≤ 3-4*x^2 := by nlinarith [sq_nonneg x]
    have hp : 0 < 3-4*x^2 := by linarith
    have ht : t x = 1 := by simp [t, den, max_eq_right hle, max_eq_left ((div_le_one hp).2 h₁)]
    rw [ht]; ring
  · have hp : 0 < 3-4*x^2 := lt_of_lt_of_le (by positivity : 0 < 2*x*(1-x)) h₂
    have ht : t x = 2*x/(3-4*x^2) := by
      have hle : 1 ≤ 2*x/(3-4*x^2) := (le_div_iff₀ hp).2 (by linarith)
      simp [t, den, max_eq_right h₂, max_eq_right hle]
    apply (div_eq_iff hp.ne').2
    have heq := (eq_div_iff hp.ne').1 ht
    linear_combination (t x*(3-4*x^2)-2*x)*heq
  · have h₂' := le_of_not_ge h₂
    have ht : t x = 1/(1-x) := by
      have hden : den x = 2*x*(1-x) := max_eq_left h₂'
      have heq : 2*x/den x = 1/(1-x) := by rw [hden]; field_simp
      exact (congrArg (max 1) heq).trans (max_eq_right ((le_div_iff₀ (by linarith)).2 (by linarith)))
    rw [ht]; field_simp [(sub_pos.mpr hone).ne']; ring

end GeneralInexactness.Inner
