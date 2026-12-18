import PPM.CancellationProblem
import PPM.CancellationSteps
import PPM.GDPath

/-! Recover the stopping times in `ex:gd-cancellation` from Algorithm 1. -/
namespace PPM.Cancellation
open Finset

theorem exists_run : ∃ r : Run problem σ δ, usesGD r :=
  ⟨gdRun problem σ δ x₀, gdRun_start .., gdRun_follows .., fun k _ => gdRun_step _ _ _ _ k⟩

variable {r : Run problem σ δ} {k i : ℕ}

private theorem first (hp : r.passes k i) (hf : ∀ j < i, ¬r.passes k j) :
    r.N k = i := by
  classical
  have he : r.exits k := ⟨i, hp⟩
  rw [Run.N, dif_pos he]
  exact le_antisymm (Nat.find_min' he hp)
    (le_of_not_gt fun h => hf _ h (Nat.find_spec he))

private theorem advance (hr : r.Follows) (hk : r.reached k) (hx : r.x k = center k)
    (hw : r.w k i = y) (hi : r.N k = i) (hp : relative (center k) y) :
    r.reached (k+1) ∧ r.x (k+1) = center (k+1) ∧ r.w (k+1) 0 = y := by
  have hy : r.candidate k = y := by rw [Run.candidate, hi, hw]
  have ha : r.accepted k := by
    refine ⟨⟨i, Or.inr ?_⟩, ?_⟩
    · rw [hx, hw]
      exact hp
    · rw [hy]
      exact checks.2.2.1
  obtain ⟨hstep,hstart⟩ := hr.advance k hk ha
  refine ⟨?_, ?_, hstart.trans hy⟩
  · intro j hj
    rcases Nat.lt_succ_iff_lt_or_eq.mp hj with hj | rfl
    · exact hk j hj
    · exact ha
  · rw [hstep, hx, hy]
    change center k - γ • H y = center (k+1)
    simp only [center, Nat.cast_add, Nat.cast_one, add_mul, one_mul, add_smul]
    abel

/-- The warm start passes immediately at the second and third centers. -/
theorem trajectory (r : Run problem σ δ) (hr : usesGD r) :
    r.terminal 3 ∧ r.candidate 3 = 0 ∧ r.candidate 3 ∈ problem.minimizers ∧
    (r.N 0, r.N 1, r.N 2, r.N 3) = (1, 0, 0, 1) ∧ 1 + ∑ k ∈ range 4, r.N k = 3 := by
  obtain ⟨hx, hf, hg⟩ := hr
  obtain ⟨hgt,hfail,hy,h₀,h₁,h₂,h₃,hend⟩ := checks
  have step_one (k : ℕ) (hk : r.reached k) : r.w k 1 = step (r.x k) (r.w k 0) := by
    have h := hg k hk 0
    change r.w k 1 = r.w k 0 - (2/(γ*1+2)) • (r.w k 0 + γ • H (r.w k 0) - r.x k) at h
    rwa [mul_one] at h
  have start : r.reached 0 := fun i hi => (Nat.not_lt_zero i hi).elim
  have hx₀ : r.x 0 = center 0 := by simp [center, hx]
  have hw₀ : r.w 0 1 = y := by rw [step_one 0 start, hf.init, hx]; rfl
  have n₀ : r.N 0 = 1 := by
    apply first
    · exact Or.inr (by rw [hx₀, hw₀]; exact h₀)
    · intro j hj
      have : j = 0 := by omega
      rw [this, Run.passes, hf.init, hx]
      exact not_or.mpr ⟨not_le.mpr hgt, hfail⟩
  obtain ⟨reach₁, hx₁, hw₁⟩ := advance hf start hx₀ hw₀ n₀ h₀
  have n₁ : r.N 1 = 0 := by
    apply first _ (fun j hj => (Nat.not_lt_zero j hj).elim)
    exact Or.inr (by rw [hx₁, hw₁]; exact h₁)
  obtain ⟨reach₂, hx₂, hw₂⟩ := advance hf reach₁ hx₁ hw₁ n₁ h₁
  have n₂ : r.N 2 = 0 := by
    apply first _ (fun j hj => (Nat.not_lt_zero j hj).elim)
    exact Or.inr (by rw [hx₂, hw₂]; exact h₂)
  obtain ⟨reach₃, hx₃, hw₃⟩ := advance hf reach₂ hx₂ hw₂ n₂ h₂
  have final : r.w 3 1 = 0 := by rw [step_one 3 reach₃, hx₃, hw₃, hend]
  have stop : ‖problem.g (r.w 3 1)‖ ≤ δ := by
    rw [final]
    have h : H 0 = 0 := by ext i; fin_cases i <;> simp [H]
    change ‖H 0‖ ≤ δ
    rw [h, norm_zero]
    norm_num [δ]
  have n₃ : r.N 3 = 1 := by
    apply first (Or.inl stop : r.passes 3 1)
    intro j hj
    have : j = 0 := by omega
    rw [this, Run.passes, hw₃, hx₃]
    exact not_or.mpr ⟨not_le.mpr hy, h₃⟩
  have hout : r.candidate 3 = 0 := by rw [Run.candidate, n₃, final]
  refine ⟨⟨reach₃, ⟨1, Or.inl stop⟩, by rwa [Run.candidate, n₃]⟩, hout, ?_, ?_, ?_⟩
  · rw [hout]
    intro z
    change f 0 ≤ f z
    have hm : 0 ≤ m := by
      unfold m
      nlinarith [Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)]
    simp [f]
    positivity
  · rw [n₀, n₁, n₂, n₃]
  · norm_num [sum_range_succ, n₀, n₁, n₂, n₃]

end PPM.Cancellation
