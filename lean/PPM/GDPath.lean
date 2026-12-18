import PPM.Defs

/-! Construct the run of Algorithm 1 with the GD step from Proposition 2.1. -/
namespace PPM
noncomputable section

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
    (p : Problem E) (σ δ : ℝ) (a : E)

private def orbit (x w : E) : ℕ → E :=
  Nat.rec w fun _ v => v - (2/(p.γ*p.L+2)) • p.e x v

/-- One outer iteration uses the same first passing index as `Run.candidate`.
Only the current center and initial candidate enter that index. -/
private def nextPair (z : E × E) : E × E :=
  let row : Run p σ δ := ⟨fun _ => z.1, fun _ => orbit p z.1 z.2⟩
  let w := row.candidate 0
  (if ‖p.g w‖ ≤ δ then w else z.1 - p.γ • p.g w, w)

private def state : ℕ → E × E :=
  Nat.rec (a, a) fun _ z => nextPair p σ δ z

/-- The formal trajectory continues past the return, but only reached solves count. -/
def gdRun : Run p σ δ where
  x k := (state p σ δ a k).1
  w k := orbit p (state p σ δ a k).1 (state p σ δ a k).2

theorem gdRun_start : (gdRun p σ δ a).x 0 = a := rfl

theorem gdRun_step (k i : ℕ) :
    (gdRun p σ δ a).w k (i+1) = (gdRun p σ δ a).w k i -
      (2/(p.γ*p.L+2)) • p.e ((gdRun p σ δ a).x k) ((gdRun p σ δ a).w k i) := rfl

private theorem next_center (k : ℕ) :
    let r := gdRun p σ δ a
    r.x (k+1) = if ‖p.g (r.candidate k)‖ ≤ δ then r.candidate k
      else r.x k - p.γ • p.g (r.candidate k) := rfl

theorem gdRun_follows : (gdRun p σ δ a).Follows := by
  refine ⟨rfl, ?_, ?_⟩
  · intro k _ ha
    exact ⟨(next_center p σ δ a k).trans (if_neg (not_le.mpr ha.2)), rfl⟩
  · intro k h
    exact (next_center p σ δ a k).trans (if_pos h.2.2)

end
end PPM
