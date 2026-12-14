import Paper.Defs
import OuterConvergence.Minty
import OuterConvergence.Relaxation
import InnerAnalysis.SharpChecks
import InnerAnalysis.PaperRelaxation
import InnerAnalysis.PaperCost
import Applications.PaperSpecializations
import InnerAnalysis.TightRuns
import InnerAnalysis.PaperWork

/-! Proofs for the manuscript targets. Each declaration has the header of its challenge. -/

/-! ## The Degenerate Preconditioned Proximal Point Method -/

namespace Paper
section OuterPublic

open scoped InnerProductSpace Topology
open Finset Filter

variable {D H : Type*} [NormedAddCommGroup D] [InnerProductSpace ℝ D] [CompleteSpace D]
  [NormedAddCommGroup H] [InnerProductSpace ℝ H] [CompleteSpace H]

private theorem outer_resolves {B : D → Set D} (hm : MaximalMonotone B) {γ : ℝ} (hγ : 0 < γ)
    (x : D) : OuterConvergence.Resolves B γ x (resolvent B γ x) := by
  have h : ∃ y, Resolves B γ x y := OuterConvergence.full_range_of_maximal hm hγ x
  change Resolves B γ x _
  simpa only [resolvent, dif_pos h] using h.choose_spec

/-- `lem:B-properties`. The zeros of the reduced graph are the adjoint images of
the original zeros. Its resolvent admits the stated graph decomposition everywhere,
and the reduced graph is maximal monotone. -/
theorem reduced_operator_properties (C : D →L[ℝ] H) (A : H → Set H) {γ : ℝ} (hγ : 0 < γ)
    (hm : MaximalMonotone A) (_hzero : (zeros A).Nonempty) (hs : Function.Surjective C.adjoint)
    (hdom : ∀ t, ∃ v, γ⁻¹ • C (C.adjoint (t-v)) ∈ A v) :
    let B := reducedOperator C A
    zeros B = C.adjoint '' zeros A ∧
    (∀ x w, resolvent B γ x = w ↔
      ∃ v z, x = C.adjoint v+γ • z ∧ C z ∈ A v ∧ w = C.adjoint v) ∧
    (∀ x, ∃ v z, x = C.adjoint v+γ • z ∧ C z ∈ A v) ∧ MaximalMonotone B := by
  let B := reducedOperator C A
  have hmB : MaximalMonotone B := OuterConvergence.reduced_maximal C hγ hm.1 hs hdom
  have hj := outer_resolves hmB hγ
  refine ⟨OuterConvergence.reduced_zeros C A, ?_, ?_, hmB⟩
  · intro x w
    rw [← OuterConvergence.reduced_resolves_iff]
    exact ⟨fun e => e ▸ hj x, fun h => OuterConvergence.resolvent_unique hmB.1 hγ (hj x) h⟩
  · intro x
    obtain ⟨v,z,e,h,-⟩ := (OuterConvergence.reduced_resolves_iff C A γ x _).mp (hj x)
    exact ⟨v,z,e,h⟩

/-- `prop:certificate`. A terminal graph pair certifies both the original inclusion
and the fixed-point residual, independently of the relative test. -/
theorem terminal_certificate (C : D →L[ℝ] H) (A : H → Set H) {γ δ : ℝ} (hγ : 0 < γ)
    (hm : MaximalMonotone (reducedOperator C A)) (u : H) (z : D) (hz : C z ∈ A u)
    (hstop : ‖z‖ ≤ δ) :
    C z ∈ A u ∧ Metric.infDist 0 (A u) ≤ ‖C z‖ ∧ ‖C z‖ ≤ ‖C‖*δ ∧
      ‖C.adjoint u-resolvent (reducedOperator C A) γ (C.adjoint u)‖ ≤ γ*δ :=
  ⟨hz, OuterConvergence.terminal_certificate C hm.1 hγ (outer_resolves hm hγ) hz hstop⟩

/-! ## Outer Convergence Guarantees -/

/-- `lem:exact-inexact-graph-pair-inequalities`. Firmness of J and R, the two graph
identities, the component bound, the four relative bounds, and the distance estimate. -/
theorem exact_inexact_graph_bounds (B : D → Set D) (hm : MaximalMonotone B)
    (hS : (zeros B).Nonempty) {σ γ : ℝ} (hσ : 0 ≤ σ) (hs : σ < 1) (hγ : 0 < γ) :
    let J := resolvent B γ
    let R := fun w => w-J w
    FirmlyNonexpansive J ∧ FirmlyNonexpansive R ∧
    (∀ w y z, z ∈ B y →
      J (γ • z+y) = y ∧ R (γ • z+y) = γ • z ∧
      ‖y-J w‖^2+‖γ • z-R w‖^2 ≤ ‖γ • z+y-w‖^2 ∧
      (‖γ • z+y-w‖ ≤ σ*‖y-w‖ →
        ((1-σ)*‖y-w‖ ≤ ‖R w‖ ∧ ‖R w‖ ≤ (1+σ)*‖y-w‖) ∧
        ((1-σ)*‖y-w‖ ≤ ‖γ • z‖ ∧ ‖γ • z‖ ≤ (1+σ)*‖y-w‖) ∧
        ‖γ • z+y-w‖ ≤ σ/(1-σ)*‖R w‖ ∧ ‖γ • z‖ ≤ ‖R w‖/(1-σ))) ∧
    ∀ w, ‖R w‖ ≤ Metric.infDist w (zeros B) := by
  let J := resolvent B γ
  let R := OuterConvergence.residual J
  have hj := outer_resolves hm hγ
  have F : OuterConvergence.Firm J := OuterConvergence.resolvent_monotonicity hm.1 hγ.le hj
  have he (x v : D) : x-v = (J x-J v)+(R x-R v) := by dsimp [R,OuterConvergence.residual]; abel
  have hz : OuterConvergence.fixed J = zeros B := OuterConvergence.fixed_eq_zeros hm.1 hγ hj
  refine ⟨?_,?_,?_,fun w => hz ▸ F.residual_le_infDist (hz.symm ▸ hS) (w := w)⟩
  · intro x v
    rw [he x v,inner_add_right,real_inner_self_eq_norm_sq]
    linarith [F x v]
  · intro x v
    change ‖R x-R v‖^2 ≤ ⟪R x-R v,x-v⟫_ℝ
    rw [he x v,inner_add_right,real_inner_self_eq_norm_sq,real_inner_comm (J x-J v) (R x-R v)]
    linarith [F x v]
  · intro w y z hg
    have hJ : J (γ • z+y) = y := OuterConvergence.resolvent_unique hm.1 hγ (hj _) ⟨z,hg,add_comm ..⟩
    have hc := OuterConvergence.graph_components (w := w) F hJ
    have e : γ • z-(w-y) = γ • z+y-w := by abel
    refine ⟨hJ,hc.1,by simpa only [e] using hc.2,?_⟩
    intro ht
    have h : OuterConvergence.Accepted J σ w y (γ • z) := ⟨hJ,by simpa only [e,norm_sub_rev w y] using ht⟩
    obtain ⟨h₁,h₂,h₃,h₄⟩ := h.bounds F hσ hs
    rw [norm_sub_rev y w]
    refine ⟨h₁,h₂,?_,(le_div_iff₀ (sub_pos.mpr hs)).mpr (by linarith)⟩
    rw [div_mul_eq_mul_div,le_div_iff₀ (sub_pos.mpr hs),← e]; linarith

/-- `lem:one-step-decrease-inequality`. A graph update decreases squared distance
up to its graph error, with separate slope and residual gains under the relative test. -/
theorem one_step_decrease (B : D → Set D) (hm : MaximalMonotone B) {σ γ : ℝ}
    (hσ : 0 ≤ σ) (hs : σ < 1) (hγ : 0 < γ) (w y z p : D) (hg : z ∈ B y) (hp : p ∈ zeros B) :
    let R := fun x => x-resolvent B γ x
    let w' := w-γ • z
    ‖w'-p‖^2 ≤ ‖w-p‖^2-‖y-w‖^2+‖γ • z+y-w‖^2 ∧
    (‖γ • z+y-w‖ ≤ σ*‖y-w‖ →
      ‖w'-p‖^2 ≤ ‖w-p‖^2-γ^2*(1-σ)/(1+σ)*‖z‖^2 ∧
      ‖w'-p‖^2 ≤ ‖w-p‖^2-(1-σ)/(1+σ)*‖R w‖^2) := by
  let J := resolvent B γ
  have hj := outer_resolves hm hγ
  have F : OuterConvergence.Firm J := OuterConvergence.resolvent_monotonicity hm.1 hγ.le hj
  have hz : OuterConvergence.fixed J = zeros B := OuterConvergence.fixed_eq_zeros hm.1 hγ hj
  have hJ : J (γ • z+y) = y := OuterConvergence.resolvent_unique hm.1 hγ (hj _) ⟨z,hg,add_comm ..⟩
  have e : γ • z-(w-y) = γ • z+y-w := by abel
  have hp' := hz.symm ▸ hp
  refine ⟨by simpa only [e,norm_sub_rev y w] using OuterConvergence.graph_decrease (w := w) F hJ hp',?_⟩
  intro ht
  have h : OuterConvergence.Accepted J σ w y (γ • z) := ⟨hJ,by simpa only [e,norm_sub_rev w y] using ht⟩
  have hB := h.bounds F hσ hs
  have hz' := h.decrease F hσ hs hp' (norm_nonneg _) hB.2.1.2
  have hR := h.decrease F hσ hs hp' (norm_nonneg _) hB.1.2
  rw [norm_smul,Real.norm_eq_abs,abs_of_pos hγ,mul_pow] at hz'
  constructor
  · rw [show γ^2*(1-σ)/(1+σ)*‖z‖^2 = (1-σ)/(1+σ)*(γ^2*‖z‖^2) by ring]
    linarith only [hz']
  · exact (le_sub_iff_add_le).mpr hR

private theorem outer_prefix (C : D →L[ℝ] H) (A : H → Set H) {γ σ δ : ℝ} (hγ : 0 < γ)
    (hm : MaximalMonotone (reducedOperator C A)) (p : OuterTrials D H) (run : p.follows C γ σ δ A)
    {K : ℕ} (hk : p.reached C γ σ δ K) :
    OuterConvergence.Prefix (resolvent (reducedOperator C A) γ) σ p.w
      (fun k => γ • p.slope C γ σ δ k) K := by
  classical
  intro k h
  have reach : p.reached C γ σ δ k := fun i hi => hk i (hi.trans h)
  obtain ⟨hr,hlive⟩ := hk k h
  let j := p.check C γ σ δ k
  have hj : p.passes C γ σ δ k j := by simpa [j,OuterTrials.check,hr] using Nat.find_spec hr
  have rel := hj.resolve_left hlive.not_ge
  have hg : p.slope C γ σ δ k ∈ reducedOperator C A (C.adjoint (p.u k j)) :=
    ⟨_,rfl,run.1 k reach j⟩
  refine ⟨run.2 k reach (hk k h),_,OuterConvergence.accepted_of_graph hm.1 hγ
    (outer_resolves hm hγ) hg ?_⟩
  simpa only [OuterTrials.slope,j,norm_sub_rev (p.w k),sub_sub_eq_add_sub] using rel

/-- `thm:convergence-guarantee`. The squared slopes have a common energy budget,
the best original certificate decays as 1/√K, and the first terminal check occurs
within the floored budget, strictly within the unrounded budget for Kδ>0. -/
theorem outer_convergence (C : D →L[ℝ] H) (A : H → Set H)
    (hm : MaximalMonotone (reducedOperator C A)) (hS : (zeros (reducedOperator C A)).Nonempty)
    {γ σ δ : ℝ} (hγ : 0 < γ) (hσ : 0 ≤ σ) (hs : σ < 1)
    (p : OuterTrials D H) (run : p.follows C γ σ δ A) :
    let z := p.slope C γ σ δ
    let d₀ := Metric.infDist (p.w 0) (zeros (reducedOperator C A))
    (∀ K, p.reached C γ σ δ K →
      (∑ k ∈ range K, ‖γ • z k‖^2) ≤ (1+σ)*d₀^2/(1-σ) ∧
      (0 < K → ∃ k < K, ‖C (z k)‖ ≤ ‖C‖*Real.sqrt (1+σ)*d₀/(γ*Real.sqrt ((1-σ)*K)))) ∧
    (0 < δ → (∀ k, p.reached C γ σ δ k → p.returns C γ σ δ k) →
      ∃ K, p.reached C γ σ δ K ∧ p.returns C γ σ δ K ∧ ‖z K‖ ≤ δ ∧
        K ≤ ⌊(1+σ)*d₀^2/(γ^2*δ^2*(1-σ))⌋₊ ∧
        (0 < K → (K:ℝ) < (1+σ)*d₀^2/(γ^2*δ^2*(1-σ)))) := by
  classical
  let B := reducedOperator C A
  let J := resolvent B γ
  let z := p.slope C γ σ δ
  let d := Metric.infDist (p.w 0) (zeros B)
  let b := (1+σ)*d^2/(1-σ)
  have hj := outer_resolves hm hγ
  have F : OuterConvergence.Firm J := OuterConvergence.resolvent_monotonicity hm.1 hγ.le hj
  have hz : OuterConvergence.fixed J = zeros B := OuterConvergence.fixed_eq_zeros hm.1 hγ hj
  have energy (K : ℕ) (hk : p.reached C γ σ δ K) : ∑ k ∈ range K, ‖γ • z k‖^2 ≤ b := by
    have h := (outer_prefix C A hγ hm p run hk).energy F (hz.symm ▸ hS) hσ hs
    convert h using 1
    change (1+σ)*d^2/(1-σ) = (Metric.infDist (p.w 0) (OuterConvergence.fixed J))^2/((1-σ)/(1+σ))
    rw [hz,div_div_eq_mul_div]; dsimp [d]; ring
  refine ⟨fun K hk => ⟨energy K hk,fun hK => ?_⟩,?_⟩
  · obtain ⟨k,hk',h⟩ := OuterConvergence.best_certificate C z hγ hK (energy K hk)
    refine ⟨k,hk',h.trans_eq ?_⟩
    dsimp [b,d]
    rw [div_div,Real.sqrt_div (mul_nonneg (by linarith) (sq_nonneg _)),
      Real.sqrt_mul (by linarith : 0 ≤ 1+σ),Real.sqrt_sq Metric.infDist_nonneg]
    rw [div_eq_mul_inv,div_eq_mul_inv,div_eq_mul_inv,mul_inv_rev]; ring
  · intro hd hr
    have cap (K : ℕ) (hk : p.reached C γ σ δ K) :=
      OuterConvergence.stopping_floor (sq_pos_of_pos (mul_pos hγ hd))
        (fun k h => pow_lt_pow_left₀ (show γ*δ < ‖γ • z k‖ by
          rw [norm_smul,Real.norm_eq_abs,abs_of_pos hγ]
          exact mul_lt_mul_of_pos_left (hk k h).2 hγ) (mul_pos hγ hd).le (by decide : 2 ≠ 0))
        (energy K hk)
    have ex : ∃ k, ¬p.accepted C γ σ δ k := by
      by_contra! h
      let n := ⌊b/(γ*δ)^2⌋₊
      exact Nat.not_succ_le_self n (cap (n+1) (fun i _ => h i)).1
    let K := Nat.find ex
    have before : p.reached C γ σ δ K := fun i hi => not_not.mp (Nat.find_min ex hi)
    have stop : ‖z K‖ ≤ δ := le_of_not_gt fun h => Nat.find_spec ex ⟨hr K before,h⟩
    have hbudget : b/(γ*δ)^2 = (1+σ)*d^2/(γ^2*δ^2*(1-σ)) := by dsimp [b]; rw [div_div,mul_pow,mul_comm (1-σ)]
    exact ⟨K,before,hr K before,stop,hbudget ▸ (cap K before).1,hbudget ▸ (cap K before).2⟩

/-- `cor:best-iterate-residual`. Along an infinite sequence of accepted updates the
best squared slope among the first K iterates is o(1/K), written with K=n+1. -/
theorem best_iterate_residual (B : D → Set D) (hm : MaximalMonotone B)
    (hS : (zeros B).Nonempty) {γ σ : ℝ} (hγ : 0 < γ) (hσ : 0 ≤ σ) (hs : σ < 1)
    (w y z : ℕ → D) (hg : ∀ k, z k ∈ B (y k))
    (step : ∀ k, w (k+1) = w k-γ • z k)
    (rel : ∀ k, ‖γ • z k+y k-w k‖ ≤ σ*‖y k-w k‖) :
    Tendsto (fun n : ℕ => (n+1:ℝ) *
      (range (n+1)).inf' nonempty_range_add_one (fun k => ‖z k‖^2)) atTop (𝓝 0) := by
  have hj := outer_resolves hm hγ
  have hz : OuterConvergence.fixed (resolvent B γ) = zeros B := OuterConvergence.fixed_eq_zeros hm.1 hγ hj
  simpa only [Nat.cast_add,Nat.cast_one,OuterConvergence.best] using OuterConvergence.best_update_little_o hγ
    (fun _ k _ => ⟨step k, y k, OuterConvergence.accepted_of_graph hm.1 hγ hj (hg k)
      (by simpa only [norm_sub_rev (w k) (y k),sub_sub_eq_add_sub] using rel k)⟩)
    (OuterConvergence.resolvent_monotonicity hm.1 hγ.le hj) (hz.symm ▸ hS) hσ hs

/-- `ex:infinite-inner-loop`. For the identity graph at w=0, the error contracts
exactly: every relative check fails, while every positive absolute tolerance
eventually succeeds. The slope (√α)^j is α^(j/2). -/
theorem infinite_inner_loop {α σ : ℝ} (ha : 0 < α) (ha' : α < 1) (hσ : 0 < σ) (hs : σ < 1) :
    let u := fun j : ℕ => (Real.sqrt α)^j
    let z := u
    let e := fun j => z j+u j
    u 0 = 1 ∧ (∀ j, z j = u j ∧ |e j|^2 = α^j*|e 0|^2 ∧ σ*|u j| < |e j|) ∧
      (∀ δ : ℝ, 0 < δ → ∃ j, |z j| ≤ δ) ∧
      (∀ (B : D → Set D), MaximalMonotone B → ∀ γ : ℝ, 0 < γ → ∀ (w : D) (y v : ℕ → D),
        w-resolvent B γ w ≠ 0 → (∀ j, v j ∈ B (y j)) →
        Tendsto (fun j => ‖γ • v j+y j-w‖) atTop (𝓝 0) →
        ∃ j, ‖γ • v j+y j-w‖ ≤ σ*‖y j-w‖) := by
  dsimp only
  have hq := Real.sqrt_pos.mpr ha
  refine ⟨pow_zero _,fun j => ⟨rfl,?_,?_⟩,?_,?_⟩
  · have h := (GeneralInexactness.Inner.relative_only_fixed_point hs hq j).1
    simpa only [Real.sq_sqrt ha.le,pow_zero,show |(1:ℝ)+1|^2 = 4 by norm_num] using h
  · exact (GeneralInexactness.Inner.relative_only_fixed_point hs hq j).2
  · intro δ hd
    have hq' : Real.sqrt α < 1 := by nlinarith [Real.sq_sqrt ha.le]
    have lim := tendsto_pow_atTop_nhds_zero_of_lt_one hq.le hq'
    obtain ⟨j,hj⟩ := (lim.eventually_lt_const hd).exists
    exact ⟨j,by simpa [abs_of_pos (pow_pos hq j)] using hj.le⟩

  · intro B hm γ hγ w y v hw hg hlim
    let J := resolvent B γ
    have hj := outer_resolves hm hγ
    have F : OuterConvergence.Firm J := OuterConvergence.resolvent_monotonicity hm.1 hγ.le hj
    have hpos : 0 < σ/(1+σ)*‖w-J w‖ := mul_pos (div_pos hσ (by linarith)) (norm_pos_iff.mpr hw)
    obtain ⟨j,hj'⟩ := (hlim.eventually_lt_const hpos).exists
    refine ⟨j,?_⟩
    by_contra hn
    have hJ : J (γ • v j+y j) = y j := OuterConvergence.resolvent_unique hm.1 hγ (hj _) ⟨_,hg j,add_comm ..⟩
    have hf := GeneralInexactness.Inner.failure_of_graph (w := w) (τ := -1) F hσ hJ
      (fun h => h.elim (fun h => by linarith [norm_nonneg (γ • v j)])
        (fun h => hn (by simpa only [sub_sub_eq_add_sub,norm_sub_rev w (y j)] using h)))
    have he : γ • v j-(w-y j) = γ • v j+y j-w := by abel
    rw [GeneralInexactness.Inner.threshold,max_eq_left (by linarith [norm_nonneg (w-J w)]),he] at hf
    exact (not_lt_of_ge hj'.le) hf

/-- `thm:error-bound-outer-convergence-guarantee`. A residual error bound contracts
squared distance at each step and bounds the stopping index by the logarithmic
ceiling, with explicit cases for small initial distance and zero contraction. -/
theorem error_bound_outer_convergence (C : D →L[ℝ] H) (A : H → Set H)
    (hm : MaximalMonotone (reducedOperator C A)) (hS : (zeros (reducedOperator C A)).Nonempty)
    {γ σ δ Λ : ℝ} (hγ : 0 < γ) (hσ : 0 ≤ σ) (hs : σ < 1) (hΛ : 1 ≤ Λ)
    (p : OuterTrials D H) (run : p.follows C γ σ δ A)
    (eb : ∀ k, p.reached C γ σ δ k → p.accepted C γ σ δ k →
      Metric.infDist (p.w k) (zeros (reducedOperator C A)) ≤
        Λ*‖p.w k-resolvent (reducedOperator C A) γ (p.w k)‖) :
    let d := fun k => Metric.infDist (p.w k) (zeros (reducedOperator C A))
    let ω := 1-(1-σ)/((1+σ)*Λ^2)
    let t := (1-σ)*γ*δ
    (∀ k, p.reached C γ σ δ k → d k^2 ≤ ω^k*d 0^2) ∧
    (0 < δ → (∀ k, p.reached C γ σ δ k → p.returns C γ σ δ k) →
      ∃ K, p.reached C γ σ δ K ∧ p.returns C γ σ δ K ∧ ‖p.slope C γ σ δ K‖ ≤ δ ∧
        (t < d 0 → 0 < ω → ω < 1 → K ≤ ⌈Real.log (d 0^2/t^2)/Real.log (1/ω)⌉₊) ∧
        (d 0 ≤ t → K = 0) ∧ (ω = 0 → t < d 0 → K ≤ 1)) := by
  let B := reducedOperator C A
  let J := resolvent B γ
  have hj := outer_resolves hm hγ
  have F : OuterConvergence.Firm J := OuterConvergence.resolvent_monotonicity hm.1 hγ.le hj
  have hz : OuterConvergence.fixed J = zeros B := OuterConvergence.fixed_eq_zeros hm.1 hγ hj
  have he (k : ℕ) (hk : p.reached C γ σ δ k) (i : ℕ) (hi : i < k) :
      OuterConvergence.distance J (p.w i) ≤ Λ*‖OuterConvergence.residual J (p.w i)‖ := by
    rw [OuterConvergence.distance,hz]
    exact eb i (fun l hl => hk l (hl.trans hi)) (hk i hi)
  have hω : 1-OuterConvergence.gain σ/Λ^2 = 1-(1-σ)/((1+σ)*Λ^2) := by rw [OuterConvergence.gain,div_div]
  refine ⟨fun k hk => ?_,?_⟩
  · have h := (outer_prefix C A hγ hm p run hk).linear F (hz.symm ▸ hS) hσ hs hΛ (he k hk) k le_rfl
    change OuterConvergence.distance J (p.w k)^2 ≤ (1-OuterConvergence.gain σ/Λ^2)^k*OuterConvergence.distance J (p.w 0)^2 at h
    simpa only [OuterConvergence.distance,hz,hω] using h
  · intro hd hr
    obtain ⟨K,hK,hrK,htK,_,_⟩ := (outer_convergence C A hm hS hγ hσ hs p run).2 hd hr
    have pref := outer_prefix C A hγ hm p run hK
    have live (i : ℕ) (hi : i < K) : γ*δ < ‖γ • p.slope C γ σ δ i‖ := by
      rw [norm_smul,Real.norm_eq_abs,abs_of_pos hγ]; exact mul_lt_mul_of_pos_left (hK i hi).2 hγ
    have small (n : ℕ) := pref.stopping_power (n := n) F (hz.symm ▸ hS) hσ hs hΛ (mul_pos hγ hd) (he K hK) live
    have logbound := pref.stopping_log F (hz.symm ▸ hS) hσ hs hΛ (mul_pos hγ hd) (he K hK) live
    have hz' : OuterConvergence.fixed (resolvent (reducedOperator C A) γ) = zeros (reducedOperator C A) := hz
    simp only [OuterConvergence.distance,hz',hω] at small logbound
    have hp : 0 < (1-σ)*γ*δ := mul_pos (mul_pos (sub_pos.mpr hs) hγ) hd
    refine ⟨K,hK,hrK,htK,?_,?_,?_⟩
    · intro h hw _
      have hd₀ := hp.trans h
      rw [Real.log_div (sq_pos_of_pos hd₀).ne' (sq_pos_of_pos hp).ne',one_div,Real.log_inv,mul_assoc]
      exact logbound hd₀ hw
    · intro h
      apply Nat.eq_zero_of_le_zero (small (n := 0) ?_)
      simp only [pow_zero,one_mul,← mul_assoc]
      exact pow_le_pow_left₀ Metric.infDist_nonneg h 2
    · intro hw _
      apply small (n := 1)
      rw [hw]; simpa using sq_nonneg ((1-σ)*(γ*δ))
end OuterPublic
end Paper

/-! ## Inner Complexity Properties -/

namespace Paper
section InnerPublic
open MeasureTheory ProbabilityTheory Finset Real
open scoped Topology
variable {H Ω : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
  [m : MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
  {F : Filtration ℕ m}

/-- `thm:stopping-time-concentration`. Given the start of solve k, its first passing
check exists almost surely and its iteration count satisfies both conditional bounds. -/
theorem stopping_time_concentration (p : InnerParams) {J : H → H} (firm : FirmlyNonexpansive J)
    {τ : ℝ} (hτ : 0 < τ) (X : Ω → InnerPath H)
    (hist : InnerHistory μ F X J p τ) (contract : ContractsConditionally μ F X p) (k : ℕ)
    (graph : ∀ j ω, J ((X ω).d k j+(X ω).y k j)=(X ω).y k j) :
    let β ω := innerBeta p J τ ((X ω).w k) ((X ω).errorSq k 0)
    let N ω := p.s * (X ω).blocks p.σ τ k
    (∀ᵐ ω ∂μ, ∃ j, passesInner p.σ τ ((X ω).w k) ((X ω).y k j) ((X ω).d k j)) ∧
    (∀ l : ℕ, ∀ᵐ ω ∂μ, (μ⟦{v | p.s*l < N v} | F k⟧) ω ≤ min 1 (β ω*p.α^(p.s*l))) ∧
    ∀ᵐ ω ∂μ, (μ[fun v => (N v:ℝ) | F k]) ω ≤ max (log (β ω)) 0/log (1/p.α) + p.s/(1-p.α^p.s) := by
  intro β N
  have f := InnerProof.firm firm
  have tail j : ∀ᵐ ω ∂μ, (μ⟦{v | j < (X v).blocks p.σ τ k} | F k⟧) ω ≤ min 1 (β ω*(p.α^p.s)^j) :=
    GeneralInexactness.Inner.conditional_graph_tail (F.le k)
      (measurableSet_lt measurable_const ((hist.checks k).mono (F.le _) le_rfl)) f p.hσ hτ p.s j _ _ _ _
      (fun ω _ => graph j ω) (fun _ hj hp => (not_le.mpr hj) (InnerProof.first_le hp))
      (hist.threshold k) (hist.variance k j) (contract k j)
  refine ⟨GeneralInexactness.Inner.graph_loop_returns (F.le k) f p.hσ hτ p.hα p.hα1 p.hs _ _ _ _
    (hist.failure k) graph (hist.threshold k) (hist.variance k) (contract k),?_,?_⟩
  · intro l
    simpa only [N, Nat.mul_lt_mul_left p.hs, pow_mul] using tail l
  · have h := GeneralInexactness.Inner.conditional_stride_work (β := β) (F.le k)
      ((hist.checks k).mono (F.le _) le_rfl) (InnerProof.checks_integrable f hτ hist contract k graph)
      (.of_forall fun ω => div_nonneg (mul_nonneg (zero_le_one.trans p.hC₀) (sq_nonneg _)) (sq_nonneg _))
      p.hα p.hα1 p.hs tail
    filter_upwards [h] with ω hh
    simpa only [N,Nat.cast_mul] using hh.trans_eq (add_comm _ _)

/-! ## Warm Start Analysis -/

/-- `lem:warm-start-bounds`. The reused graph pair and next residual obey the two
sharp bounds. Each equality has a planar witness with normalized initial residual. -/
theorem warm_start_bounds {σ : ℝ} (hσ : 0 < σ) (hs : σ < 1) {J : H → H}
    (firm : FirmlyNonexpansive J) (w y d : H) (hg : J (d+y)=y) (accept : ‖d-(w-y)‖ ≤ σ*‖w-y‖) :
    ‖d+y-(w-d)‖ ≤ Gσ σ*‖w-J w‖ ∧ ‖(w-d)-J (w-d)‖ ≤ Hσ σ*‖w-J w‖ ∧
    ContinuousOn Gσ (Set.Ioo 0 1) ∧ StrictMonoOn Gσ (Set.Ioo 0 1) ∧ Hσ σ ≤ Gσ σ ∧
    (∃ (T : ℂ → ℂ) (w y d : ℂ), FirmlyNonexpansive T ∧ (∃ v, T v=v) ∧ T (d+y)=y ∧
      ‖d-(w-y)‖ ≤ σ*‖w-y‖ ∧ ‖w-T w‖=1 ∧ ‖d+y-(w-d)‖=Gσ σ) ∧
    ∃ (T : ℂ → ℂ) (w y d : ℂ), FirmlyNonexpansive T ∧ (∃ v, T v=v) ∧ T (d+y)=y ∧
      ‖d-(w-y)‖ ≤ σ*‖w-y‖ ∧ ‖w-T w‖=1 ∧ ‖(w-d)-T (w-d)‖=Hσ σ := by
  exact InnerProof.warm_bounds hσ hs (InnerProof.firm firm) w y d hg accept

/-- `cor:beta-bound`. At a live warm start the accepted pair is already observed.
Its normalized initial error is bounded by the previous squared residual. -/
theorem beta_bound (p : InnerParams) {J : H → H} (firm : FirmlyNonexpansive J)
    {τ : ℝ} (ht : 0 < τ) (w y d : H) (hg : J (d+y)=y) (accept : ‖d-(w-y)‖ ≤ p.σ*‖w-y‖) :
    innerBeta p J τ (w-d) (‖d-((w-d)-y)‖^2) ≤
      Dσ p.σ p.C₀*‖w-J w‖^2/clippedResidual J τ (w-d) := by
  exact InnerProof.beta_bound p (InnerProof.firm firm) ht w y d hg accept

/-- `thm:total-inner-work-bound`. The expected work, including the terminal solve,
is bounded in terms of the expected accepted updates. At fixed initialization it is O(δ⁻²). -/
theorem total_inner_work_bound (p : InnerParams) {J : H → H} (firm : FirmlyNonexpansive J)
    (fixed : ∃ v, J v=v) {γ E₀ : ℝ} (hγ : 0 < γ) (w₀ : H) (X : ℝ → Ω → InnerPath H)
    (run : ∀ δ > 0, ∀ ω, (X δ ω).Follows J p.σ (γ*δ) 1)
    (hist : ∀ δ > 0, InnerHistory μ F (X δ) J p (γ*δ))
    (contract : ∀ δ > 0, ContractsConditionally μ F (X δ) p)
    (cold : ∀ δ > 0, ∀ ω, (X δ ω).w 0=w₀ ∧ (X δ ω).errorSq 0 0=E₀) :
    (∀ δ > 0, (∫ ω, (X δ ω).work p (γ*δ) ∂μ) ≤ totalBudget p (Dσ p.σ p.C₀)
      (innerBeta p J (γ*δ) w₀ E₀) (clippedResidual J (γ*δ) w₀) (γ*δ)
      (∫ ω, ((X δ ω).Kδ p.σ (γ*δ):ℝ) ∂μ)) ∧
    (fun δ => ∫ ω, (X δ ω).work p (γ*δ) ∂μ) =O[𝓝[>] 0] (fun δ : ℝ => 1/δ^2) := by
  exact InnerProof.expected_family hγ (InnerProof.firm firm) fixed zero_lt_one (InnerProof.admissible_one p)
    (fun _ ht => InnerProof.ordinaryRule (InnerProof.firm firm) ht) hist run contract cold

/-- `thm:total-inner-work-concentration`. Both tail bounds use the realized work budget.
The Bernstein deviation uses Kδ⁺; the second deviation uses the realized Kδ. -/
theorem total_inner_work_concentration (p : InnerParams) {J : H → H} (firm : FirmlyNonexpansive J)
    (fixed : ∃ v, J v=v) {τ : ℝ} (ht : 0 < τ) (X : Ω → InnerPath H) (w₀ : H)
    (cold : ∀ ω, (X ω).w 0=w₀) (run : ∀ ω, (X ω).Follows J p.σ τ 1)
    (hist : InnerHistory μ F X J p τ) (contract : ContractsConditionally μ F X p)
    {η : ℝ} (hη : 0 < η) (hη1 : η < 1) :
    let K ω := (X ω).Kδ p.σ τ
    let W ω := (X ω).work p τ
    let T ω := totalBudget p (Dσ p.σ p.C₀) (innerBeta p J τ w₀ ((X ω).errorSq 0 0))
      (clippedResidual J τ w₀) τ (K ω)
    let Kmax := workCap J p.σ 1 τ w₀
    μ.real {ω | T ω+(√(2*((Kmax:ℝ)+1)*log (1/η))+log (1/η))/log (1/p.α) < W ω} ≤ η ∧
    μ.real {ω | T ω+((K ω:ℝ)+1+4*log (1/η))/(2*log (1/p.α)) < W ω} ≤ η := by
  exact InnerProof.bound_concentration (InnerProof.firm firm) fixed ht zero_lt_one (InnerProof.admissible_one p)
    (InnerProof.ordinaryRule (InnerProof.firm firm) ht) hist run contract cold hη hη1

/-- `thm:deterministic-inner-work`. Every first passing check obeys the ceiling bound.
The deterministic total preserves the cold-start ceiling and the endpoint logarithm. -/
theorem deterministic_inner_work (p : InnerParams) {J : H → H} (firm : FirmlyNonexpansive J)
    (fixed : ∃ v, J v=v) {τ : ℝ} (ht : 0 < τ) (x : InnerPath H)
    (run : x.Follows J p.σ τ 1) (contract : x.Contracts p) :
    let β k := innerBeta p J τ (x.w k) (x.errorSq k 0)
    let a := log (1/p.α)
    (∀ k, ∃ j ≤ ⌈max (log (β k)) 0/(p.s*a)⌉₊,
      IsLeast {i | passesInner p.σ τ (x.w k) (x.y k i) (x.d k i)} j) ∧
    x.work p τ ≤ p.s*⌈max (log (β 0)) 0/(p.s*a)⌉₊ +
      x.Kδ p.σ τ*(p.s+log (Dσ p.σ p.C₀)/a) + log (clippedResidual J τ (x.w 0)/τ^2)/a := by
  exact InnerProof.bound_deterministic (InnerProof.firm firm) fixed ht zero_lt_one (InnerProof.admissible_one p)
    (InnerProof.ordinaryRule (InnerProof.firm firm) ht) run contract

variable {G : Type*} [NormedAddCommGroup G] [InnerProductSpace ℝ G] [CompleteSpace G] [CompleteSpace H]

/-- `prop:relaxed-inexact-ppm`. Every accepted relaxed update decreases squared distance.
The first terminal pair has the original certificate, and the relaxed warm-start constant
gives the expected, both high-probability, and deterministic work bounds. -/
theorem relaxed_inexact_ppm (p : InnerParams) (C : H →L[ℝ] G) (A : G → Set G)
    (hm : MaximalMonotone (reducedOperator C A)) (zero : (zeros (reducedOperator C A)).Nonempty)
    {γ θ E₀ : ℝ} (hγ : 0 < γ) (hθ : 0 < θ) (_hθ2 : θ < 2) (hadm : p.σ < (2-θ)/θ)
    (w₀ : H) (X : ℝ → Ω → InnerPath H)
    (run : ∀ δ > 0, ∀ ω, (X δ ω).Follows (resolvent (reducedOperator C A) γ) p.σ (γ*δ) θ)
    (hist : ∀ δ > 0, InnerHistory μ F (X δ) (resolvent (reducedOperator C A) γ) p (γ*δ))
    (contract : ∀ δ > 0, ContractsConditionally μ F (X δ) p)
    (cold : ∀ δ > 0, ∀ ω, (X δ ω).w 0=w₀ ∧ (X δ ω).errorSq 0 0=E₀) :
    let B := reducedOperator C A
    let J := resolvent B γ
    let D := Drelaxed p.σ θ p.C₀
    let c := θ*(2/(1+p.σ)-θ)
    0 < c ∧
    (∀ δ > 0, ∀ᵐ ω ∂μ, let x := X δ ω; let τ := γ*δ; let K := x.Kδ p.σ τ
      let y := x.y K (x.blocks p.σ τ K)
      K ≤ ⌊Metric.infDist w₀ (zeros B)^2/(c*τ^2)⌋₊ ∧
      (∀ k < K, ∀ v ∈ zeros B, ‖x.w (k+1)-v‖^2 ≤ ‖x.w k-v‖^2-c*‖x.exitSlope p.σ τ k‖^2) ∧
      ∃ u z, C.adjoint u=y ∧ γ • z=x.exitSlope p.σ τ K ∧ ‖z‖ ≤ δ ∧ C z ∈ A u ∧
        Metric.infDist 0 (A u) ≤ ‖C z‖ ∧ ‖C z‖ ≤ ‖C‖*δ ∧ ‖y-J y‖ ≤ τ) ∧
    (∀ δ > 0, (∫ ω, (X δ ω).work p (γ*δ) ∂μ) ≤ totalBudget p D (innerBeta p J (γ*δ) w₀ E₀)
      (clippedResidual J (γ*δ) w₀) (γ*δ) (∫ ω, ((X δ ω).Kδ p.σ (γ*δ):ℝ) ∂μ)) ∧
    (fun δ => ∫ ω, (X δ ω).work p (γ*δ) ∂μ) =O[𝓝[>] 0] (fun δ : ℝ => 1/δ^2) ∧
    (∀ δ > 0, ∀ η ∈ Set.Ioo (0:ℝ) 1, concentrationEstimate μ (X δ) p J w₀ θ (γ*δ) D η) ∧
    ((∀ δ > 0, ∀ ω, (X δ ω).Contracts p) →
      (∀ δ > 0, ∀ ω, deterministicEstimate (X δ ω) p J (γ*δ) D) ∧
      ∀ ω, (fun δ => (X δ ω).work p (γ*δ)) =O[𝓝[>] 0] (fun δ : ℝ => 1/δ^2)) := by
  intro B J D c
  have hJ := InnerProof.resolution hm hγ
  have firm : OuterConvergence.Firm J := OuterConvergence.resolvent_monotonicity hm.1 hγ.le hJ
  have hfix : OuterConvergence.fixed J = zeros B := OuterConvergence.fixed_eq_zeros hm.1 hγ hJ
  have fixed := hfix.symm ▸ zero
  have rule τ (ht : 0 < τ) : GeneralInexactness.Inner.WorkRule J p.σ τ p.C₀ θ D :=
    GeneralInexactness.Inner.relaxed_rule firm p.hσ p.hσ1 ht p.hC₀ hθ
  have ex := InnerProof.expected_family hγ firm fixed hθ hadm rule hist run contract cold
  refine ⟨OuterConvergence.relaxed_coefficient_pos hθ p.hσ.le hadm,?_,ex.1,ex.2,?_,?_⟩
  · intro δ hδ
    filter_upwards [InnerProof.returns_ae firm (mul_pos hγ hδ) (hist δ hδ) (run δ hδ) (contract δ hδ)] with ω hr
    dsimp only
    obtain ⟨hcap,hstop,hl⟩ := InnerProof.path_bounds firm fixed (mul_pos hγ hδ) hθ hadm (run δ hδ ω) hr
    refine ⟨?_,?_,InnerProof.exit_certificate C A hγ hm ((run δ hδ ω).graph _ _) hstop⟩
    · simpa only [workCap, (cold δ hδ ω).1, ← hfix] using hcap
    · intro k hk v hv
      obtain ⟨hp,hw,-⟩ := hl k hk
      rw [hw]
      exact (le_sub_iff_add_le).mpr (hp.relaxed_decrease firm p.hσ.le p.hσ1 hθ.le (hfix.symm ▸ hv))
  · intro δ hδ η hη
    exact InnerProof.bound_concentration firm fixed (mul_pos hγ hδ) hθ hadm (rule _ (mul_pos hγ hδ))
      (hist δ hδ) (run δ hδ) (contract δ hδ) (fun ω => (cold δ hδ ω).1) hη.1 hη.2
  · intro hc
    exact ⟨fun δ hδ ω => InnerProof.bound_deterministic firm fixed (mul_pos hγ hδ) hθ hadm
      (rule _ (mul_pos hγ hδ)) (run δ hδ ω) (hc δ hδ ω),
      fun ω => InnerProof.deterministic_accuracy p firm fixed hγ hθ hadm rule (fun δ => X δ ω)
        (fun δ hδ => run δ hδ ω) (fun δ hδ => hc δ hδ ω) (fun δ hδ => cold δ hδ ω)⟩

end InnerPublic
end Paper

/-! ## Selection of Parameters -/

namespace Paper
section StridePublic
open MeasureTheory ProbabilityTheory Real

/-- `lem:check-frequency-s-star`. The expected sum of initialization, outer,
inner, and test costs is bounded by U(s). One of the two neighboring positive
integers of the continuous minimizer minimizes U over all positive integer strides. -/
theorem check_frequency_s_star {H Ω : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    [m : MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ] (F : Filtration ℕ m)
    (J : H → H) (hJ : FirmlyNonexpansive J) (fixed : {w | J w = w}.Nonempty)
    (p : InnerParams) {τ : ℝ} (ht : 0 < τ) (X : Ω → InnerPath H)
    (hist : InnerHistory μ F X J p τ) (run : ∀ ω, (X ω).Follows J p.σ τ 1)
    (contract : ContractsConditionally μ F X p) (w₀ : H) (E₀ : ℝ)
    (cold : ∀ ω, (X ω).w 0 = w₀ ∧ (X ω).errorSq 0 0 = E₀)
    (K_up : ℝ) (hK : (∫ ω, ((X ω).Kδ p.σ τ:ℝ) ∂μ) ≤ K_up)
    (c_init c_out c_in c_test : ℝ) (ho : 0 ≤ c_out) (hi : 0 ≤ c_in) (hc : 0 ≤ c_test) :
    let a := log (1/p.α)
    let β₀ := innerBeta p J τ w₀ E₀
    let N' := (K_up*log (Dσ p.σ p.C₀)+max (log β₀) 0+log (clippedResidual J τ w₀/τ^2))/a
    let Ntot := fun s : ℕ => (K_up+1)*((s:ℝ)+1/a)+N'
    let U := fun s : ℕ => c_init+c_out*(K_up+1)+c_in*Ntot s+c_test*(K_up+1+Ntot s/s)
    let sStar := √(c_test*(N'+(K_up+1)/a)/(c_in*(K_up+1)))
    (∫ ω, (X ω).cost p τ c_init c_out c_in c_test ∂μ) ≤ U p.s ∧
      (0 < c_in → 0 < c_test →
        ∃ n ∈ ({max 1 ⌊sStar⌋₊, ⌈sStar⌉₊} : Finset ℕ), 0 < n ∧ ∀ m : ℕ, 0 < m → U n ≤ U m) := by
  intro a β₀ N' Ntot U sStar
  let K := ∫ ω, ((X ω).Kδ p.σ τ:ℝ) ∂μ
  let D := Dσ p.σ p.C₀
  let r₀ := clippedResidual J τ w₀
  let c := (p.s:ℝ)/(1-p.α^p.s)
  have ha : 0 < a := log_pos ((one_lt_div p.hα).mpr p.hα1)
  have hD : 0 ≤ log D := log_nonneg (InnerProof.one_le_Dσ p)
  have hK₀ : 0 ≤ K := integral_nonneg (fun ω => Nat.cast_nonneg _)
  have hup := hK₀.trans hK
  have hc₀ : 0 ≤ c := div_nonneg (Nat.cast_nonneg _) (sub_nonneg.mpr (pow_le_one₀ p.hα.le p.hα1.le))
  have hr : τ^2 ≤ r₀ := pow_le_pow_left₀ ht.le (le_max_right ..) 2
  have hlog : 0 ≤ log (r₀/τ^2) := log_nonneg ((one_le_div (sq_pos_of_pos ht)).mpr hr)
  have hN' : 0 ≤ N' := div_nonneg (add_nonneg (add_nonneg (mul_nonneg hup hD) (le_max_right ..)) hlog) ha.le
  have hFirm := InnerProof.firm hJ
  refine ⟨?_,?_⟩
  · rw [InnerProof.expected_cost_identity hFirm fixed ht hist run contract (fun ω => (cold ω).1)]
    apply InnerAnalysis.check_cost_bound hK _ ho hi hc (Nat.cast_pos.mpr p.hs)
    have bound := InnerProof.bound_expected hFirm fixed ht zero_lt_one (InnerProof.admissible_one p)
      (InnerProof.ordinaryRule hFirm ht) hist run contract cold
    have hc' : c ≤ p.s+1/a := InnerAnalysis.stride_allowance p.hα p.hα1 p.hs
    apply bound.trans
    change (c+max (log β₀) 0/a)+K*(c+log D/a)+log (r₀/τ^2)/a ≤ Ntot p.s
    calc
      _ ≤ (↑p.s+1/a+max (log β₀) 0/a)+K_up*((↑p.s+1/a)+log D/a)+log (r₀/τ^2)/a := by
        gcongr
      _ = _ := by dsimp [Ntot,N',D,r₀]; ring
  · intro cin ctest
    let T := N'+(K_up+1)/a
    have hKup : 0 < K_up+1 := by linarith
    have hT : 0 < T := add_pos_of_nonneg_of_pos hN' (div_pos hKup ha)
    obtain ⟨n,hn,hpos,hmin⟩ := InnerAnalysis.optimal_integer_stride (mul_pos cin hKup) (mul_pos ctest hT)
    refine ⟨n,hn,hpos,fun m hm => ?_⟩
    have eq (k : ℕ) (hk : 0 < k) :
        U k = (c_init+c_out*(K_up+1)+c_in*T+2*c_test*(K_up+1)) +
          c_in*(K_up+1)*k+c_test*T/k := by
      have e : Ntot k = (K_up+1)*k+T := by dsimp [Ntot,T]; ring
      dsimp only [U]; rw [e]
      exact InnerAnalysis.stride_cost (Nat.cast_ne_zero.mpr hk.ne')
    rw [eq n hpos, eq m hm]; linarith only [hmin m hm]
end StridePublic
end Paper

/-! ## Application to First-Order Methods -/

namespace Paper
section FirstOrderApplications
open Applications.Proximal Applications.PaperSpecializations Applications.Splitting
open OuterConvergence Applications.ADMM Applications.ConvexProx Set Real
open scoped InnerProductSpace

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H] [CompleteSpace H]

/-! ## Proximal Point Method -/

/-- `prop:optimal-sigma-gradient-descent-inside-ppm`. For any proximal center and
warm start, GD has the stated squared graph-residual envelope. The two total-work bounds
have the leading coefficient, unique optimizer, and logarithmic remainder in `ProximalWork`. -/
theorem proximal_gradient_descent (f : H → ℝ) (G : H → H) (L γ : ℝ)
    (hL : 0 < L) (hγ : 0 < γ) (hc : ConvexOn ℝ univ f)
    (hg : ∀ x, HasGradientAt f (G x) x) (hl : ∀ x y, ‖G x-G y‖ ≤ L*‖x-y‖)
    (w₀ w : H) (s : ℕ) (x : ℕ → H)
    (hstep : ∀ l, x (l+1) = x l - (2*γ/(γ*L+2)) • (G (x l)+γ⁻¹ • (x l-w))) :
    let α := (γ*L/(γ*L+2))^2
    let C₀ := (1+γ*L)^2
    (∀ l, ‖γ • G (x l)+x l-w‖^2 ≤ C₀*α^l*‖γ • G (x 0)+x 0-w‖^2) ∧
      ProximalWork γ α C₀ (Metric.infDist w₀ {v | G v = 0}) s := by
  have hf := models_of_convex_lipschitz_gradient hc hg hl
  obtain ⟨p,hp⟩ := prox_point hf hL hγ w
  refine ⟨gd_from_models hf hL hγ x w p hp hstep, work s hγ (by positivity) ?_ ?_⟩
  · have hu : γ*L/(γ*L+2) < 1 := (div_lt_one (by positivity)).mpr (by linarith)
    exact pow_lt_one₀ (by positivity) hu (by norm_num)
  · nlinarith [mul_pos hγ hL,sq_nonneg (γ*L)]

/-- `prop:optimal-sigma-accelerated-gradient-inside-ppm`. Accelerated GD resets
momentum at each outer step. Its graph residual contracts with C₀ = 2κ, and its
work has the unique optimal σ and logarithmic remainder of `ProximalWork`. -/
theorem proximal_accelerated_gradient (f : H → ℝ) (G : H → H) (L γ : ℝ)
    (hL : 0 < L) (hγ : 0 < γ) (hc : ConvexOn ℝ univ f)
    (hg : ∀ x, HasGradientAt f (G x) x) (hl : ∀ x y, ‖G x-G y‖ ≤ L*‖x-y‖)
    (w₀ w : H) (s : ℕ) (x prev : ℕ → H) (hreset : prev 0 = x 0)
    (hprev : ∀ l, prev (l+1) = x l)
    (hstep : ∀ l, let t := sqrt (1+γ*L)
                  let v := x l+((t-1)/(t+1)) • (x l-prev l)
                  x (l+1) = v-(L+1/γ)⁻¹ • (G v+γ⁻¹ • (v-w))) :
    let κ := 1+γ*L
    let α := 1-1/sqrt κ
    (∀ l, ‖γ • G (x l)+x l-w‖^2 ≤ (2*κ)*α^l*‖γ • G (x 0)+x 0-w‖^2) ∧
      ProximalWork γ α (2*κ) (Metric.infDist w₀ {v | G v = 0}) s := by
  have hf := models_of_convex_lipschitz_gradient hc hg hl
  obtain ⟨p,hp⟩ := prox_point hf hL hγ w
  obtain ⟨hq,hq',_⟩ := accelerated_constants hγ hL
  exact ⟨accelerated_ppm hf hL hγ x prev w p hp hreset hprev hstep,
    work s hγ (sub_pos.mpr hq') (by linarith) (by nlinarith [mul_pos hγ hL])⟩

/-! ## Douglas–Rachford -/

/-- `alg:inexact-drs`, proved in `sec:drs-proof`. The maximal lifted and reduced
Douglas–Rachford graphs give the stopping tests, step, and terminal inclusion certificate.
The two component memberships describe the first graph pair and the exact second resolvent. -/
theorem douglas_rachford_specialization (A₁ A₂ : H → Set H) (τ : ℝ) (hτ : 0 < τ)
    (h₁ : MaximalMonotoneGraph A₁) (h₂ : MaximalMonotoneGraph A₂) :
    let A := scaledGraph τ A₁
    let B := scaledGraph τ A₂
    let R := Applications.Splitting.Graph A B (fun _ => 0) 1
    MaximalMonotoneGraph (blockGraph (.id ℝ H) (.id ℝ H) A B) ∧
    MaximalMonotoneGraph R ∧
    (∀ w, ∃ x y v d, Applications.Splitting.Lift A B (fun _ => 0) 1 x y v d ∧ w = d+(x-y+v)) ∧
    (∀ x, (∃ y v, Applications.Splitting.Lift A B (fun _ => 0) 1 x y v 0) ↔
      ∃ u ∈ A₁ x, -u ∈ A₂ x) ∧
    ∀ w x y u, u ∈ A₁ x → x-τ • u-y ∈ B y →
      R (y+τ • u) (x-y) ∧ (x-y)+(y+τ • u)-w = x+τ • u-w ∧
      w-(x-y) = w+y-x ∧
      ∀ δ, ‖x-y‖ ≤ δ →
        let v := τ⁻¹ • (x-y)-u
        v ∈ A₂ y ∧ ‖u+v‖ = ‖x-y‖/τ ∧ ‖u+v‖ ≤ δ/τ := by
  dsimp only
  obtain ⟨hl,hr⟩ := dr_maximal _ _ (scaled_maximal _ h₁ hτ) (scaled_maximal _ h₂ hτ)
  refine ⟨hl,hr,?_,?_,?_⟩
  · intro w
    obtain ⟨p,d,⟨x,y,v,rfl,h⟩,he⟩ := full_range_of_maximal hr zero_lt_one w
    exact ⟨x,y,v,d,h,by simpa [add_comm] using he⟩
  · intro x; rw [Applications.Splitting.zeros _ _ _ _ one_ne_zero]; simp only [sub_zero]
    constructor
    · rintro ⟨_,⟨u,hu,rfl⟩,v,hv,he⟩
      exact ⟨u,hu, (show v = -u by apply (smul_right_injective H hτ.ne'); simpa using he) ▸ hv⟩
    · rintro ⟨u,hu,hv⟩
      exact ⟨τ • u,⟨u,hu,rfl⟩,-u,hv,by simp⟩
  · intro w x y u hu hy
    obtain ⟨hp,he⟩ := Applications.Splitting.douglas_rachford (scaledGraph τ A₁) (scaledGraph τ A₂) w x y (τ • u) ⟨u,hu,rfl⟩ hy
    refine ⟨hp,he,by abel,?_⟩
    intro δ hs
    obtain ⟨hv,_,hb,hb'⟩ := split_terminal (fun _ => 0) x y u hτ zero_lt_one
      (by simpa using hy) (by simpa using hs)
    simpa using (show _ ∧ _ ∧ _ from ⟨hv,hb,hb.trans_le hb'⟩)

/-! ## ADMM -/

/-- `prop:admm`. A KKT point, closed proper convex objectives, and full column rank
when ρ=0 give a maximal lifted graph with a zero, surjective projection and full
resolvent range. `ADMMTests` expresses the algorithm and the terminal KKT bounds.
The finite-dimensional Hilbert spaces represent the paper's Euclidean spaces. -/
theorem admm_specialization {X Y : Type*} [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    [FiniteDimensional ℝ X] [CompleteSpace X] [NormedAddCommGroup Y] [InnerProductSpace ℝ Y]
    [FiniteDimensional ℝ Y] [CompleteSpace Y] (f : Objective X) (g : Objective Y) (E : X →L[ℝ] Y)
    {c ρ : ℝ} (hc : 0 < c) (hρ : 0 ≤ ρ) (hrank : ρ = 0 → Function.Injective E)
    (hkkt : ∃ x z, E x = z ∧ ∃ a ∈ subgradient f.dom f.val x,
      ∃ b ∈ subgradient g.dom g.val z, a+E.adjoint b = 0) :
    let r := sqrt ρ
    let A := f.slope c
    let B := g.slope c
    MaximalMonotoneGraph (blockGraph E E.adjoint A B) ∧
    (∃ U, blockGraph E E.adjoint A B U 0) ∧
    (∀ w t, ∃ x z v d s, Applications.ADMM.Lift E.adjoint E A B r x z v d s ∧
      w = d+(E x-z+v) ∧ r • t = s+r • x) ∧
    (0 < ρ → (∀ W : WithLp 2 (Y × X), ∃ x z v, W = WithLp.toLp 2 (E x-z+v,r • x)) ∧
      MaximalMonotoneGraph (Reduced E E.adjoint A B r)) ∧
    (ρ = 0 → (∀ w : Y, ∃ x z v, w = E x-z+v) ∧ MaximalMonotoneGraph (ReducedZero E E.adjoint A B)) ∧
    ADMMTests f g E c r := by
  dsimp only
  obtain ⟨x,z,hxz,a,ha,b,hb,hstat⟩ := hkkt
  have ha' : c⁻¹ • a ∈ f.slope c x := by simpa [Objective.slope,smul_smul,hc.ne'] using ha
  have hb' : c⁻¹ • b ∈ g.slope c z := by simpa [Objective.slope,smul_smul,hc.ne'] using hb
  obtain ⟨v,hv⟩ := (Applications.ADMM.zeros E.adjoint E (f.slope c) (g.slope c) (sqrt ρ) x z).mpr
    ⟨hxz,_,ha',_,hb',by rw [map_smul,← smul_add,hstat,smul_zero]⟩
  refine ⟨objective_block_maximal f g E hc,⟨triple x z v,?_⟩,?_,?_,?_,admm_tests f g E hc (sqrt_nonneg _)⟩
  · have h := (lift_iff_block ..).mp hv
    simp only [map_zero,smul_zero,add_zero,neg_zero] at h
    exact h
  · intro w t
    apply resolvent_range E.adjoint E _ _ _ w t _ (g.prox_range hc)
    apply f.first_optimal E hc
    by_cases h : ρ = 0
    · exact Or.inr (hrank h)
    · exact Or.inl (sqrt_pos_of_pos (lt_of_le_of_ne hρ (Ne.symm h))).ne'
  · intro hp; exact ⟨projection_onto E (sqrt_pos_of_pos hp).ne', (f.regularized g E hc (sqrt_pos_of_pos hp).ne').1⟩
  · intro hz; exact ⟨fun w => ⟨0,0,w,by simp⟩,(f.unregularized g E hc (hrank hz)).1⟩

/-! ## Inexact Davis–Yin -/

/-- `prop:davis-yin`. The lifted zero equations, existentially projected graph, relaxed
resolvent, graph-residual tests, and terminal certificate for the three-operator inclusion.
The equivalences defining J₁ and J₂ identify the usual resolvents at scale τ. -/
theorem davis_yin_specialization (A₁ A₂ : H → Set H) (F : H → H) {L₃ τ θ : ℝ}
    (h₁ : MaximalMonotoneGraph A₁) (h₂ : MaximalMonotoneGraph A₂)
    (hL : 0 < L₃) (hF : ∀ x y, ‖F x-F y‖^2 ≤ L₃*⟪F x-F y,x-y⟫_ℝ)
    (hτ : 0 < τ) (_hstepsize : τ < 2/L₃) (hθ : 0 < θ) (hpar : θ ≤ 1-τ*L₃/4) :
    let A := scaledGraph τ A₁
    let B := scaledGraph τ A₂
    let Lift := Applications.Splitting.Lift A B (fun x => τ • F x) θ
    let R := Applications.Splitting.Graph A B (fun x => τ • F x) θ
    let P := fun U : H × H × H => U.1-U.2.1+U.2.2
    Function.Surjective P ∧
    (∀ x y v, Lift x y v 0 ↔ x = y ∧ v-x ∈ A x ∧ x-v-τ • F x ∈ B x) ∧
    {p | R p 0} = P '' {U | Lift U.1 U.2.1 U.2.2 0} ∧
    ((∃ p, R p 0) ↔ ∃ x u, u ∈ A₁ x ∧ -u-F x ∈ A₂ x) ∧
    MaximalMonotoneGraph R ∧
    ∃ J₁ J₂ : H → H, (∀ w x, J₁ w = x ↔ w-x ∈ A x) ∧ (∀ w x, J₂ w = x ↔ w-x ∈ B x) ∧
      (∀ x y v ζ, Lift x y v ζ ↔ ∃ u ∈ A₁ x, y = J₂ (x-τ • u-τ • F x) ∧
          v = τ • u-θ • x+(1+θ) • y ∧ ζ = θ • (x-y)) ∧
      (∀ p ζ, R p ζ ↔ ∃ x y v, P (x,y,v) = p ∧ Lift x y v ζ) ∧
      (∀ w, let x := J₁ w
            let y := J₂ (2 • x-w-τ • F x)
            OuterConvergence.Resolves R 1 w (w-θ • (x-y))) ∧
      ∀ w x u, u ∈ A₁ x →
        let y := J₂ (x-τ • u-τ • F x)
        let ζ := θ • (x-y)
        let p := (1-θ) • x+θ • y+τ • u
        R p ζ ∧ ζ+p-w = x+τ • u-w ∧
        ∀ δ, ‖ζ‖ ≤ δ →
          let v := τ⁻¹ • (x-y)-u-F x
          v ∈ A₂ y ∧ ‖x-y‖ ≤ δ/θ ∧ ‖u+v+F x‖ = ‖x-y‖/τ ∧ ‖x-y‖/τ ≤ δ/(τ*θ) := by
  let A := scaledGraph τ A₁
  let B := scaledGraph τ A₂
  let T := fun x => τ • F x
  let Lift := Applications.Splitting.Lift A B T θ
  let R := Applications.Splitting.Graph A B T θ
  let P := fun U : H × H × H => U.1-U.2.1+U.2.2
  have hmA := scaled_maximal _ h₁ hτ
  have hmB := scaled_maximal _ h₂ hτ
  obtain ⟨J₁,hJ₁⟩ := unit_map _ hmA
  obtain ⟨J₂,hJ₂⟩ := unit_map _ hmB
  have hlift x y v ζ : Lift x y v ζ ↔ ∃ u ∈ A₁ x, y = J₂ (x-τ • u-τ • F x) ∧
      v = τ • u-θ • x+(1+θ) • y ∧ ζ = θ • (x-y) := by
    rw [show Lift x y v ζ = Applications.Splitting.Lift A B T θ x y v ζ from rfl,
      Applications.Splitting.lift_iff]
    constructor
    · rintro ⟨_,⟨u,hu,rfl⟩,hb,rfl,rfl⟩
      exact ⟨u,hu,((hJ₂ ..).2 hb).symm,by module,rfl⟩
    · rintro ⟨u,hu,hy,rfl,rfl⟩
      exact ⟨_,⟨u,hu,rfl⟩,(hJ₂ ..).1 hy.symm,by module,rfl⟩
  have hgraph p ζ : R p ζ ↔ ∃ x y v, P (x,y,v) = p ∧ Lift x y v ζ := by
    constructor <;> rintro ⟨x,y,v,he,h⟩ <;> exact ⟨x,y,v,he.symm,h⟩
  refine ⟨fun p => ⟨(p,0,0),by simp⟩,?_,?_,?_,?_,J₁,J₂,hJ₁,hJ₂,hlift,hgraph,?_,?_⟩
  · intro x y v
    constructor
    · rintro ⟨ha,hb,hz⟩
      have hxy : x = y := sub_eq_zero.mp ((smul_eq_zero.mp hz.symm).resolve_left hθ.ne')
      subst y
      refine ⟨rfl,?_,?_⟩
      · convert ha using 1; abel
      · convert hb using 1; dsimp [T]; abel
    · rintro ⟨rfl,ha,hb⟩
      exact ⟨by convert ha using 1; abel,by convert hb using 1; dsimp [T]; abel,by simp⟩
  · ext p
    constructor
    · rintro ⟨x,y,v,rfl,h⟩; exact ⟨(x,y,v),h,rfl⟩
    · rintro ⟨⟨x,y,v⟩,h,rfl⟩; exact ⟨x,y,v,rfl,h⟩
  · constructor
    · rintro ⟨p,x,y,v,_,hl⟩
      obtain ⟨_,⟨u,hu,rfl⟩,b,hb,he⟩ := (Applications.Splitting.zeros A B T θ hθ.ne' x).1 ⟨y,v,hl⟩
      refine ⟨x,u,hu,(show b = -u-F x by apply smul_right_injective H hτ.ne'; simpa [T,smul_sub] using he) ▸ hb⟩
    · rintro ⟨x,u,hu,hw⟩
      obtain ⟨y,v,hl⟩ := (Applications.Splitting.zeros A B T θ hθ.ne' x).2
        ⟨_,⟨u,hu,rfl⟩,-u-F x,hw,by simp [T,smul_sub]⟩
      exact ⟨_,x,y,v,rfl,hl⟩
  · exact davis_yin_maximal A B T θ hmA hmB (mul_pos hτ hL) hθ.le hpar (scaled_forward F hτ hF)
  · intro w
    exact ⟨_,Applications.Splitting.resolvent A B T θ J₁ J₂ (fun w => (hJ₁ ..).1 rfl)
      (fun w => (hJ₂ ..).1 rfl) w,by simp [T]⟩
  · intro w x u hu y ζ p
    have hy : x-τ • u-τ • F x-y ∈ B y := (hJ₂ ..).1 rfl
    obtain ⟨hp,he⟩ := reduced_residuals θ x y (τ • u) w
    refine ⟨(graph_iff A B T θ p ζ).2 ⟨x,y,τ • u,⟨u,hu,rfl⟩,hy,rfl,hp.symm⟩,
      by dsimp [p,ζ]; rw [← hp]; exact he,fun δ hs => split_terminal F x y u hτ hθ hy hs⟩

end FirstOrderApplications
end Paper

/-! ## Tightness of Bounds -/

namespace Paper
section Tightness
open Real Finset
open InnerAnalysis.Tightness

/-- `prop:necessary-logarithm`. One fixed scalar quadratic and one gradient-descent
initialization give one outer update and the exact logarithmic work for every tolerance.
The difference from the total-work bound is uniformly bounded. -/
theorem necessary_logarithm (p : InnerParams) (hC : p.C₀ = 1) :
    ∃ μ > 0, ∃ η > 0, ∃ x : TrialSequence ℝ, ∃ M : ℝ,
      StrongConvexOn Set.univ μ (fun y : ℝ => μ/2*y^2) ∧
      (∀ k l, x.z k l = μ*x.y k l ∧
        x.y k (l+1) = x.y k l - η*((1+μ)*x.y k l-x.w k)) ∧
      x.contracts p.α ∧ ∀ δ ∈ Set.Ioo (0:ℝ) 1,
        let J := fun w : ℝ => w/(1+μ)
        let K := (x.atStride p.s).Kδ p.σ δ
        let W := (x.atStride p.s).work p δ
        let B := totalBudget p (Dσ p.σ p.C₀) (innerBeta p J δ (x.w 0) ((x.atStride p.s).errorSq 0 0))
          (clippedResidual J δ (x.w 0)) δ K
        (∃ n, x.stopsAt p.σ δ p.s K n) ∧ K = 1 ∧
        W = (p.s:ℝ)*⌈log (1/δ^2)/(p.s*log (1/p.α))⌉₊ ∧ 0 ≤ B-W ∧ B-W ≤ M := by
  let μ := 1+1/p.σ
  let c := (p.s:ℝ)/(1-p.α^p.s)
  let a := log (1/p.α)
  have hσ := p.hσ
  have hμ : 0 < μ := by dsimp [μ]; positivity
  have hη : 0 < (1-√p.α)/(1+μ) :=
    div_pos (sub_pos.mpr (by simpa using Real.sqrt_lt_sqrt p.hα.le p.hα1)) (by linarith)
  have ha : 0 < a := log_pos ((one_lt_div p.hα).2 p.hα1)
  have hc : (p.s:ℝ) ≤ c := by
    apply (le_div_iff₀ (sub_pos.mpr (pow_lt_one₀ p.hα.le p.hα1 p.hs.ne'))).2
    nlinarith [mul_nonneg (Nat.cast_nonneg (α := ℝ) p.s) (pow_nonneg p.hα.le p.s)]
  let x := quadraticRun μ (√p.α)
  obtain ⟨steps, contraction⟩ := quadratic_run_descent hμ p.hα
  refine ⟨μ,hμ,_,hη,x,2*c+log (Dσ p.σ p.C₀)/a,quadratic_strong μ,
    fun k l => ⟨rfl,steps k l⟩,contraction,?_⟩
  intro δ hδ J K W B
  obtain ⟨n, run, count⟩ := quadratic_run_counts p.hσ p.hσ1 p.hα p.hα1 hδ.1 hδ.2 p.hs
  obtain ⟨hK,hW⟩ := counts_of_stopsAt x p δ 1 n run
  change K = 1 at hK
  change W = _ at hW
  have hsum : W = (p.s:ℝ)*⌈log (1/δ^2)/(p.s*log (1/p.α))⌉₊ := by
    rw [hW]; exact_mod_cast count
  refine ⟨hK ▸ ⟨n,run⟩,hK,hsum,?_⟩
  have h := quadratic_run_budget (α := p.α) p.hσ ha hδ.1 hδ.2 p.hs hc (InnerProof.one_le_Dσ p)
  obtain ⟨hr,hβ⟩ := initial_quantities x J p hδ.1.le hC
  dsimp only [B]
  rw [hK,hsum,hβ,hr]
  simpa only [Nat.cast_one,totalBudget,GeneralInexactness.Inner.workBudget,GeneralInexactness.Inner.solveBudget,c,a] using h

/-- `prop:quadratic-accuracy-lower-bound`. In the real Euclidean plane (in coordinates
1 and i), a family at unit initial distance has exact work of order δ⁻². The constant
bounding the scaled total-work estimate is chosen before δ. -/
theorem quadratic_accuracy_lower_bound (p : InnerParams) (hs : p.s = 1) (hC : p.C₀ = 1) :
    ∃ M : ℝ, ∀ δ ∈ Set.Ioo (0:ℝ) (1/2), ∃ B J : ℂ → ℂ, ∃ x : TrialSequence ℂ,
      MaximalMonotone (fun y => {B y}) ∧ (∀ w, J w+B (J w) = w) ∧
      Metric.infDist (x.w 0) {y | B y = 0} = 1 ∧ (∀ k l, x.z k l = B (x.y k l)) ∧
      x.contracts p.α ∧
        let K := (x.atStride p.s).Kδ p.σ δ
        let W := (x.atStride p.s).work p δ
        (∃ n, x.stopsAt p.σ δ p.s K n) ∧ W = (K:ℝ)+1 ∧
        K+1 = ⌈log 4/log (1+4*δ^2)⌉₊ ∧ log 4/(4*δ^2) ≤ W ∧
        totalBudget p (Dσ p.σ p.C₀) (innerBeta p J δ (x.w 0) ((x.atStride p.s).errorSq 0 0))
          (clippedResidual J δ (x.w 0)) δ K * δ^2 ≤ M := by
  let c := (p.s:ℝ)/(1-p.α^p.s)
  let a := log (1/p.α)
  let D := Dσ p.σ p.C₀
  let A := ((1+p.σ)/p.σ)^2
  have hc : 0 ≤ c := div_nonneg (Nat.cast_nonneg _)
    (sub_nonneg.mpr (pow_lt_one₀ p.hα.le p.hα1 p.hs.ne').le)
  have ha : 0 < a := log_pos ((one_lt_div p.hα).2 p.hα1)
  refine ⟨c+log (2*A)/a+(c+log D/a)*(log 4/4+log 4+1)+log 4/a,?_⟩
  intro δ hδ
  let x := skewRun δ
  have hw : x.w 0 = 1 := by simp [x,skewRun,orbit]
  obtain ⟨contracts,K,hK,hceil⟩ := skew_run_counts hδ.1 p.hα p.hσ.le
  have run : x.stopsAt p.σ δ p.s K (fun _ => 1) := hs ▸ hK
  obtain ⟨stop,work⟩ := counts_of_stopsAt x p δ K _ run
  have W : (x.atStride p.s).work p δ = (K:ℝ)+1 := by rw [work]; simp [hs]
  have bound := skew_budget_upper hδ.1 hδ.2 p.hσ hc ha (InnerProof.one_le_Dσ p) K
    (show K ≤ ⌈log 4/log (1+4*δ^2)⌉₊ by omega)
  refine ⟨skew δ,skewJ δ,x,skew_maximal δ,skew_resolves δ,hw ▸ skew_initial_distance hδ.1,
    fun _ _ => rfl,contracts,?_⟩
  dsimp only
  rw [stop,W]
  refine ⟨⟨_,run⟩,rfl,hceil,?_,?_⟩
  · exact_mod_cast hceil ▸ (skew_work_bounds hδ.1).1
  · obtain ⟨hr,hβ⟩ := initial_quantities x (skewJ δ) p hδ.1.le hC
    rw [hβ,hr]
    have hy : x.y 0 0 = 1 := hw
    have hz : x.z 0 0 = skew δ 1 := congrArg (skew δ) hy
    simpa only [totalBudget,GeneralInexactness.Inner.workBudget,GeneralInexactness.Inner.solveBudget,c,a,D,A,TrialSequence.initialRatio,TrialSequence.initialResidualSq,hw,hy,hz,
      add_sub_cancel_right] using bound

end Tightness
end Paper
