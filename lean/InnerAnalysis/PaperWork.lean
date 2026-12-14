import OuterConvergence.Minty
import Paper.InnerDefs
import Paper.OuterDefs
import InnerAnalysis.Deterministic
import InnerAnalysis.WorkConcentration
import InnerAnalysis.Expected
import InnerAnalysis.Accuracy

/-! Proof bridges from the observed iteration and its first passing checks. -/
namespace Paper.InnerProof
open OuterConvergence GeneralInexactness.Inner MeasureTheory ProbabilityTheory Finset Real
noncomputable section
variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
variable {J : H → H} {σ θ τ : ℝ} {p : InnerParams}

theorem firm (hJ : FirmlyNonexpansive J) : Firm J := by
  intro x y
  have h := hJ x y
  rw [show x-y = (J x-J y)+(OuterConvergence.residual J x-OuterConvergence.residual J y) by dsimp [OuterConvergence.residual]; abel,
    inner_add_right, real_inner_self_eq_norm_sq] at h
  linarith

theorem firmly (hJ : Firm J) : FirmlyNonexpansive J := by
  intro x y
  rw [show x-y = (J x-J y)+(OuterConvergence.residual J x-OuterConvergence.residual J y) by dsimp [OuterConvergence.residual]; abel,
    inner_add_right, real_inner_self_eq_norm_sq]
  exact le_add_of_nonneg_right (hJ x y)

theorem G_eq (hs : 0 ≤ σ) : Gσ σ = √(warmFactorSq σ) := by
  simp only [Gσ, warmFactorSq, (warm_breakpoints hs).1, (warm_breakpoints hs).2]

theorem G_sq (hs : 0 < σ) (hs' : σ < 1) : (Gσ σ)^2 = warmFactorSq σ := by
  rw [G_eq hs.le, Real.sq_sqrt]
  exact (one_div_nonneg.mpr (by nlinarith [mul_pos (sub_pos.mpr hs') (show 0 < 1+σ by linarith)])).trans
    (warm_dominates_drift hs hs')

theorem ordinaryRule (F : Firm J) (ht : 0 < τ) :
    WorkRule J p.σ τ p.C₀ 1 (Dσ p.σ p.C₀) := by
  simpa only [Dσ,G_sq p.hσ p.hσ1,warmD] using warm_rule F p.hσ p.hσ1 ht p.hC₀

theorem one_le_Dσ (p : InnerParams) : 1 ≤ Dσ p.σ p.C₀ :=
  (ordinaryRule (J := id (α := ℝ)) (τ := 1) (by intro _ _; simp [OuterConvergence.residual]) zero_lt_one).one_le

theorem first_le {P : ℕ → Prop} {j : ℕ} (h : P j) : firstCheck P ≤ j := by
  classical
  simp only [firstCheck, dif_pos (show ∃ i, P i from ⟨_,h⟩)]
  exact Nat.find_min' _ h

theorem first_spec {P : ℕ → Prop} (h : ∃ j, P j) : P (firstCheck P) := by
  classical
  simpa only [firstCheck,dif_pos h] using Nat.find_spec h

theorem path_bounds {x : InnerPath H} (F : Firm J) (fixed : (OuterConvergence.fixed J).Nonempty)
    (ht : 0 < τ) (hθ : 0 < θ) (hadm : p.σ < (2-θ)/θ) (run : x.Follows J p.σ τ θ)
    (returns : ∀ k, ∃ j, passesInner p.σ τ (x.w k) (x.y k j) (x.d k j)) :
    let K := x.Kδ p.σ τ
    K ≤ workCap J p.σ θ τ (x.w 0) ∧ ‖x.exitSlope p.σ τ K‖ ≤ τ ∧
    ∀ k < K, Accepted J p.σ (x.w k) (x.y k (x.blocks p.σ τ k)) (x.exitSlope p.σ τ k) ∧
      x.w (k+1) = x.w k - θ • x.exitSlope p.σ τ k ∧
      x.y (k+1) 0 = x.y k (x.blocks p.σ τ k) ∧ x.d (k+1) 0 = x.exitSlope p.σ τ k := by
  intro K
  let v := x.exitSlope p.σ τ
  have rel (k) (hl : τ < ‖v k‖) : Accepted J p.σ (x.w k) (x.y k (x.blocks p.σ τ k)) (v k) :=
    ⟨run.graph k _, (first_spec (returns k)).resolve_left (not_le.mpr hl)⟩
  have cap (n : ℕ) (before : ∀ i < n, τ < ‖v i‖) : n ≤ workCap J p.σ θ τ (x.w 0) :=
    relaxed_stopping F fixed p.hσ.le p.hσ1 hθ hadm ht
      (fun k hk => ⟨(run.advance k (fun i hi => before i (hi.trans_lt hk))).1, _, rel k (before k hk)⟩)
      before
  have stop : ∃ k, ‖v k‖ ≤ τ := by
    by_contra! hn
    exact Nat.not_succ_le_self _ (cap (_+1) (fun k _ => hn k))
  have live (i) (hi : i < K) : τ < ‖v i‖ :=
    lt_of_not_ge fun h => (not_le.mpr hi) (first_le (P := fun k => ‖v k‖ ≤ τ) h)
  exact ⟨cap K live,first_spec stop,fun k hk => ⟨rel k (live k hk),
    run.advance k (fun i hi => live i (hi.trans_lt hk))⟩⟩

theorem admissible_one (p : InnerParams) : p.σ < (2-(1:ℝ))/1 := by norm_num; exact p.hσ1

variable {Ω : Type*} [m : MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
variable {F : Filtration ℕ m} {X : Ω → InnerPath H}

theorem returns_ae (hJ : Firm J) (ht : 0 < τ) (hist : InnerHistory μ F X J p τ)
    (run : ∀ ω, (X ω).Follows J p.σ τ θ) (contract : ContractsConditionally μ F X p) :
    ∀ᵐ ω ∂μ, ∀ k, ∃ j, passesInner p.σ τ ((X ω).w k) ((X ω).y k j) ((X ω).d k j) := by
  apply ae_all_iff.mpr
  intro k
  exact graph_loop_returns (F.le k) hJ p.hσ ht p.hα p.hα1 p.hs _ _ _ _
    (hist.failure k) (fun j ω => (run ω).graph k j) (hist.threshold k) (hist.variance k) (contract k)

theorem check_tail (hJ : Firm J) (ht : 0 < τ) (hist : InnerHistory μ F X J p τ)
    (run : ∀ ω, (X ω).Follows J p.σ τ θ) (contract : ContractsConditionally μ F X p) (k j : ℕ) :
    ∀ᵐ ω ∂μ, (μ⟦{v | j < (X v).blocks p.σ τ k} | F k⟧) ω ≤
      min 1 (innerBeta p J τ ((X ω).w k) ((X ω).errorSq k 0)*(p.α^p.s)^j) := by
  exact conditional_graph_tail (F.le k)
    (measurableSet_lt measurable_const ((hist.checks k).mono (F.le _) le_rfl))
    hJ p.hσ ht p.s j _ _ _ _ (fun ω _ => (run ω).graph k j)
    (fun _ h hf => (not_le.mpr h) (first_le hf)) (hist.threshold k) (hist.variance k j) (contract k j)

theorem path_account {x : InnerPath H} (rule : WorkRule J p.σ τ p.C₀ θ D)
    (hJ : Firm J) (fixed : (OuterConvergence.fixed J).Nonempty)
    (ht : 0 < τ) (hθ : 0 < θ) (hadm : p.σ < (2-θ)/θ) (run : x.Follows J p.σ τ θ)
    (returns : ∀ k, ∃ j, passesInner p.σ τ (x.w k) (x.y k j) (x.d k j)) :
    (∀ k ≤ x.Kδ p.σ τ, τ^2 ≤ clippedResidual J τ (x.w k)) ∧
    ∀ k < x.Kδ p.σ τ, innerBeta p J τ (x.w (k+1)) (x.errorSq (k+1) 0) *
      clippedResidual J τ (x.w (k+1)) ≤ D*clippedResidual J τ (x.w k) ∧
      clippedResidual J τ (x.w (k+1)) ≤ D*clippedResidual J τ (x.w k) := by
  refine ⟨fun _ _ => pow_le_pow_left₀ ht.le (le_max_right ..) 2, ?_⟩
  intro k hk
  obtain ⟨hp,hw,hy,hd⟩ := (path_bounds hJ fixed ht hθ hadm run returns).2.2 k hk
  simpa only [innerBeta, innerThreshold, clippedResidual, InnerPath.errorSq, hw,hy,hd,
    threshold,initialRatio,clippedSq] using rule.step hp

theorem bound_expected (hJ : Firm J) (fixed : (OuterConvergence.fixed J).Nonempty)
    (ht : 0 < τ) (hθ : 0 < θ) (hadm : p.σ < (2-θ)/θ) (rule : WorkRule J p.σ τ p.C₀ θ D)
    (hist : InnerHistory μ F X J p τ) (run : ∀ ω, (X ω).Follows J p.σ τ θ)
    (contract : ContractsConditionally μ F X p) {w₀ : H} {E₀ : ℝ}
    (cold : ∀ ω, (X ω).w 0 = w₀ ∧ (X ω).errorSq 0 0 = E₀) :
    (∫ ω, (X ω).work p τ ∂μ) ≤ totalBudget p D (innerBeta p J τ w₀ E₀)
      (clippedResidual J τ w₀) τ (∫ ω, ((X ω).Kδ p.σ τ:ℝ) ∂μ) := by
  let K ω := (X ω).Kδ p.σ τ
  have hk : Measurable K := measurable_of_Ici fun k =>
    F.le k _ (hist.live k)
  have ret := returns_ae hJ ht hist run contract
  have cap : ∀ᵐ ω ∂μ, K ω < workCap J p.σ θ τ w₀ + 1 := by
    filter_upwards [ret] with ω hr
    apply Nat.lt_succ_of_le
    simpa only [← (cold ω).1] using (path_bounds hJ fixed ht hθ hadm (run ω) hr).1
  apply (expected_total_work (fun k => F k) F.le K hk cap hist.live _ (fun k => (hist.checks k).mono (F.le _) le_rfl)
    (fun k ω => innerBeta p J τ ((X ω).w k) ((X ω).errorSq k 0))
    (fun k ω => clippedResidual J τ ((X ω).w k)) p.hs p.hα p.hα1 (sq_pos_of_pos ht)
    rule.one_le (check_tail hJ ht hist run contract) _ _).2
  · exact .of_forall fun ω k => div_nonneg (mul_nonneg (zero_le_one.trans p.hC₀) (sq_nonneg _)) (sq_nonneg _)
  · filter_upwards [ret] with ω hr
    exact ⟨by rw [(cold ω).1,(cold ω).2], by rw [(cold ω).1],
      path_account rule hJ fixed ht hθ hadm (run ω) hr⟩

theorem checks_integrable (hJ : Firm J) (ht : 0 < τ) (hist : InnerHistory μ F X J p τ)
    (contract : ContractsConditionally μ F X p) (k : ℕ)
    (graph : ∀ j ω, J ((X ω).d k j+(X ω).y k j)=(X ω).y k j) :
    Integrable (fun ω => ((X ω).blocks p.σ τ k:ℝ)) μ := by
  let n ω := (X ω).blocks p.σ τ k
  let t := p.σ/(1+p.σ)*τ
  let E j ω := (X ω).errorSq k j
  have hσ := p.hσ
  have hC := zero_le_one.trans p.hC₀
  have hα := p.hα
  have ht' : 0 < t := by dsimp [t]; positivity
  have hn : Measurable n := (hist.checks k).mono (F.le _) le_rfl
  have hi j : (∫ ω, E j ω ∂μ) ≤ p.C₀*p.α^(p.s*j)*(∫ ω, E 0 ω ∂μ) := by
    rw [← integral_condExp (F.le k) (f := E j), ← integral_const_mul]
    exact integral_mono_ae integrable_condExp ((hist.variance k 0).const_mul _) (contract k j)
  have tail j : μ.real {ω | j < n ω} ≤ (p.C₀*(∫ ω, E 0 ω ∂μ)/t^2)*(p.α^p.s)^j := by
    have H := stopping_tail μ (sq_pos_of_pos ht') (hist.variance k j)
      (.of_forall fun _ => sq_nonneg _) (S := {ω | j < n ω}) (fun ω h => ?_) (hi j)
    · exact (H.trans (min_le_right ..)).trans_eq (by rw [pow_mul]; ring)
    · apply pow_le_pow_left₀ ht'.le _ 2
      have hf : ¬passes p.σ τ ((X ω).w k) ((X ω).y k j) ((X ω).d k j) :=
        fun hP => (not_le.mpr h) (first_le hP)
      exact (mul_le_mul_of_nonneg_left (le_max_right ..) (by positivity : 0 ≤ p.σ/(1+p.σ))).trans
        (failure_of_graph hJ p.hσ (graph j ω) hf).le
  have summ := Summable.of_nonneg_of_le (fun j => measureReal_nonneg (μ := μ) (s := {ω | j < n ω}))
    tail ((summable_geometric_of_lt_one (pow_nonneg hα.le p.s)
      (pow_lt_one₀ hα.le p.hα1 p.hs.ne')).mul_left _)
  by_contra hh
  have he := integral_tail_sum μ n hn (fun _ => 1) (fun _ => zero_le_one) (by simpa using summ)
  simp only [sum_const,card_range,nsmul_eq_mul,mul_one,one_mul] at he
  rw [integral_undef hh] at he
  have h0 : μ.real {ω | 0 < n ω} = 0 :=
    le_antisymm ((summ.le_tsum 0 (fun _ _ => measureReal_nonneg)).trans he.ge) measureReal_nonneg
  have hz : ∀ᵐ ω ∂μ, n ω = 0 := by
    rw [ae_iff]; simpa only [Nat.pos_iff_ne_zero] using ((measureReal_eq_zero_iff (measure_ne_top _ _)).mp h0)
  apply hh
  exact (integrable_const (0:ℝ)).congr (hz.mono fun _ h => by simp [n] at h; simp [h])

theorem bound_concentration (hJ : Firm J) (fixed : (OuterConvergence.fixed J).Nonempty)
    (ht : 0 < τ) (hθ : 0 < θ) (hadm : p.σ < (2-θ)/θ) (rule : WorkRule J p.σ τ p.C₀ θ D)
    (hist : InnerHistory μ F X J p τ) (run : ∀ ω, (X ω).Follows J p.σ τ θ)
    (contract : ContractsConditionally μ F X p) {w₀ : H} (cold : ∀ ω, (X ω).w 0 = w₀)
    {η : ℝ} (hη : 0 < η) (hη1 : η < 1) :
    let K ω := (X ω).Kδ p.σ τ
    let W ω := (X ω).work p τ
    let T ω := totalBudget p D (innerBeta p J τ w₀ ((X ω).errorSq 0 0)) (clippedResidual J τ w₀) τ (K ω)
    let Kmax := workCap J p.σ θ τ w₀
    μ.real {ω | T ω+(√(2*((Kmax:ℝ)+1)*log (1/η))+log (1/η))/log (1/p.α) < W ω} ≤ η ∧
    μ.real {ω | T ω+((K ω:ℝ)+1+4*log (1/η))/(2*log (1/p.α)) < W ω} ≤ η := by
  intro K W T Kmax
  let β k ω := innerBeta p J τ ((X ω).w k) ((X ω).errorSq k 0)
  have hm k : Measurable[F k] (β k) :=
    (stronglyMeasurable_const.mul (hist.cold k)).measurable.div (hist.threshold k).measurable
  have hC := zero_le_one.trans p.hC₀
  have hb k ω : 0 ≤ β k ω := div_nonneg (mul_nonneg hC (sq_nonneg _)) (sq_nonneg _)
  have ret := returns_ae hJ ht hist run contract
  have cap : ∀ᵐ ω ∂μ, K ω < Kmax+1 := by
    filter_upwards [ret] with ω hr
    exact Nat.lt_succ_of_le (by simpa only [K,Kmax,← cold ω] using (path_bounds hJ fixed ht hθ hadm (run ω) hr).1)
  have he : exp (-((p.s:ℝ)*log (1/p.α))) = p.α^p.s := by
    rw [one_div,log_inv,mul_neg,neg_neg,exp_nat_mul,exp_log p.hα]
  have H := total_work_concentration F K (Kmax+1) cap (Nat.succ_pos _) hist.live _ hist.checks
    β (fun k ω => clippedResidual J τ ((X ω).w k)) hm hb (log_pos ((one_lt_div p.hα).2 p.hα1))
    (Nat.cast_pos.2 p.hs) rule.one_le (sq_pos_of_pos ht) (log_pos ((one_lt_div hη).2 hη1))
    (ret.mono fun ω hr => path_account rule hJ fixed ht hθ hadm (run ω) hr)
    (fun k j => he.symm ▸ check_tail hJ ht hist run contract k j)
  have heη : exp (-log (1/η)) = η := by rw [one_div,log_inv,neg_neg,exp_log hη]
  simpa only [he,heη,Nat.cast_add,Nat.cast_one,K,W,T,totalBudget,
    workBudget,solveBudget,InnerPath.work,β,cold] using H

theorem bound_deterministic (hJ : Firm J) (fixed : (OuterConvergence.fixed J).Nonempty)
    (ht : 0 < τ) (hθ : 0 < θ) (hadm : p.σ < (2-θ)/θ) (rule : WorkRule J p.σ τ p.C₀ θ D)
    {x : InnerPath H} (run : x.Follows J p.σ τ θ) (contract : x.Contracts p) :
    let β k := innerBeta p J τ (x.w k) (x.errorSq k 0)
    let a := log (1/p.α)
    (∀ k, ∃ j ≤ ⌈max (log (β k)) 0/(p.s*a)⌉₊,
      IsLeast {i | passesInner p.σ τ (x.w k) (x.y k i) (x.d k i)} j) ∧
    x.work p τ ≤ p.s*⌈max (log (β 0)) 0/(p.s*a)⌉₊ +
      x.Kδ p.σ τ*(p.s+log D/a) + log (clippedResidual J τ (x.w 0)/τ^2)/a := by
  intro β a
  have h k := deterministic_graph_stopping hJ p.hσ ht p.hα p.hα1 (zero_le_one.trans p.hC₀)
    (x.w k) p.s p.hs (x.y k) (x.d k) (run.graph k) (contract k)
  have returns k : ∃ j, passesInner p.σ τ (x.w k) (x.y k j) (x.d k j) := by
    obtain ⟨j,_,hj⟩ := h k; exact ⟨j,hj⟩
  have live := (path_bounds hJ fixed ht hθ hadm run returns).2.2
  refine ⟨fun k => ?_, deterministic_total hJ rule p.hσ ht p.hα p.hα1 p.hC₀ p.hs _
    x.w x.y x.d _ (fun k _ => run.graph k) (fun k _ => contract k) (fun k _ j hj => first_le (P := fun i => passesInner p.σ τ (x.w k) (x.y k i) (x.d k i)) hj)
    (fun k hk => (live k hk).1) (fun k hk => (live k hk).2.1) (fun k hk => (live k hk).2.2)⟩
  obtain ⟨j,hj,hp⟩ := h k
  exact ⟨x.blocks p.σ τ k,(first_le hp).trans hj,first_spec (returns k),fun _ hm => first_le hm⟩

theorem resolution [CompleteSpace H] {B : H → Set H} (hm : MaximalMonotone B) {γ : ℝ}
    (hγ : 0 < γ) (v : H) : OuterConvergence.Resolves B γ v (resolvent B γ v) := by
  have hx : ∃ y, Paper.Resolves B γ v y := OuterConvergence.full_range_of_maximal hm hγ v
  change Paper.Resolves B γ v _
  simpa [resolvent,dif_pos hx] using hx.choose_spec

omit [InnerProductSpace ℝ H] in
theorem io_bigO {V k : ℝ → ℝ} {D γ θ E₀ : ℝ} (hγ : 0 < γ) (hE : 0 ≤ E₀) (hD : 1 ≤ D)
    {w₀ : H} (hc : 0 < θ*(2/(1+p.σ)-θ)) (hn : ∀ δ > 0, 0 ≤ V δ)
    (hk : ∀ δ > 0, k δ ≤ workCap J p.σ θ (γ*δ) w₀) (sCost : ℝ) (hs : 0 ≤ sCost)
    (hW : ∀ δ > 0, V δ ≤ workBudget sCost (log (1/p.α)) D (innerBeta p J (γ*δ) w₀ E₀)
      (clippedResidual J (γ*δ) w₀) ((γ*δ)^2) (k δ)) :
    V =O[nhdsWithin 0 (Set.Ioi 0)] (fun δ : ℝ => 1/δ^2) := by
  let c := θ*(2/(1+p.σ)-θ)
  let d := Metric.infDist w₀ {v | J v=v}
  let a := p.C₀*E₀/(p.σ/(1+p.σ))^2
  have hC := zero_le_one.trans p.hC₀
  refine total_work_isBigO (k := k) (a := a) (R := ‖w₀-J w₀‖^2) (g := γ^2) (K := d^2/(c*γ^2))
    (by dsimp [a]; positivity) (sq_pos_of_pos hγ) hs (log_pos ((one_lt_div p.hα).2 p.hα1)) hD ?_ hn ?_
  · intro δ hδ
    refine (hk δ hδ).trans ((Nat.floor_le (by positivity : 0 ≤ d^2/(θ*(2/(1+p.σ)-θ)*(γ*δ)^2))).trans_eq ?_)
    change d^2/(c*(γ*δ)^2) = d^2/(c*γ^2)/δ^2
    simp only [mul_pow,div_div,mul_assoc,c]
  · intro δ hδ
    have hm : (max ‖w₀-J w₀‖ (γ*δ))^2 = max (‖w₀-J w₀‖^2) (γ^2*δ^2) := by
      rcases le_total ‖w₀-J w₀‖ (γ*δ) with hh|hh
      · rw [max_eq_right hh,← mul_pow,max_eq_right (pow_le_pow_left₀ (norm_nonneg _) hh 2)]
      · rw [max_eq_left hh,← mul_pow,max_eq_left (pow_le_pow_left₀ (mul_nonneg hγ.le hδ.le) hh 2)]
    simpa only [innerBeta,innerThreshold,clippedResidual,mul_pow,hm,div_div,a,mul_assoc] using hW δ hδ

theorem expected_family {Y : ℝ → Ω → InnerPath H} {θ D γ E₀ : ℝ} {w₀ : H} (hγ : 0 < γ)
    (hJ : Firm J) (fixed : (OuterConvergence.fixed J).Nonempty)
    (hθ : 0 < θ) (hadm : p.σ < (2-θ)/θ)
    (rule : ∀ τ > 0, WorkRule J p.σ τ p.C₀ θ D)
    (hist : ∀ δ > 0, InnerHistory μ F (Y δ) J p (γ*δ))
    (run : ∀ δ > 0, ∀ ω, (Y δ ω).Follows J p.σ (γ*δ) θ)
    (contract : ∀ δ > 0, ContractsConditionally μ F (Y δ) p)
    (cold : ∀ δ > 0, ∀ ω, (Y δ ω).w 0 = w₀ ∧ (Y δ ω).errorSq 0 0 = E₀) :
    (∀ δ > 0, (∫ ω, (Y δ ω).work p (γ*δ) ∂μ) ≤ totalBudget p D
      (innerBeta p J (γ*δ) w₀ E₀) (clippedResidual J (γ*δ) w₀) (γ*δ)
      (∫ ω, ((Y δ ω).Kδ p.σ (γ*δ):ℝ) ∂μ)) ∧
    (fun δ => ∫ ω, (Y δ ω).work p (γ*δ) ∂μ) =O[nhdsWithin 0 (Set.Ioi 0)] (fun δ : ℝ => 1/δ^2) := by
  have hw δ (hδ : 0 < δ) := bound_expected hJ fixed (mul_pos hγ hδ) hθ hadm
    (rule _ (mul_pos hγ hδ)) (hist δ hδ) (run δ hδ) (contract δ hδ) (cold δ hδ)
  refine ⟨hw, ?_⟩
  have hE : 0 ≤ E₀ := by
    obtain ⟨ω,-⟩ := nonempty_of_measure_ne_zero (show μ Set.univ ≠ 0 by simp)
    rw [← (cold 1 zero_lt_one ω).2]; exact sq_nonneg _
  have hp := pow_lt_one₀ p.hα.le p.hα1 p.hs.ne'
  apply io_bigO hγ hE (rule 1 zero_lt_one).one_le (relaxed_coefficient_pos hθ p.hσ.le hadm)
    (fun δ _ => integral_nonneg fun ω => sum_nonneg fun k _ => mul_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _)) _
    _ (div_nonneg (Nat.cast_nonneg _) (sub_pos.2 hp).le) hw
  intro δ hδ
  have ret := returns_ae hJ (mul_pos hγ hδ) (hist δ hδ) (run δ hδ) (contract δ hδ)
  have hc := ret.mono fun ω hr => (Nat.cast_le (α := ℝ)).mpr
    (show (Y δ ω).Kδ p.σ (γ*δ) ≤ workCap J p.σ θ (γ*δ) w₀ by simpa only [← (cold δ hδ ω).1] using
      (path_bounds hJ fixed (mul_pos hγ hδ) hθ hadm (run δ hδ ω) hr).1)
  exact (integral_mono_of_nonneg (.of_forall fun _ => Nat.cast_nonneg _) (integrable_const _) hc).trans_eq
    (by simp)

theorem warm_bounds (hs : 0 < σ) (hs' : σ < 1) (F : Firm J) (w y d : H)
    (hg : J (d+y)=y) (accept : ‖d-(w-y)‖ ≤ σ*‖w-y‖) :
    ‖d+y-(w-d)‖ ≤ Gσ σ*‖w-J w‖ ∧ ‖(w-d)-J (w-d)‖ ≤ Hσ σ*‖w-J w‖ ∧
    ContinuousOn Gσ (Set.Ioo 0 1) ∧ StrictMonoOn Gσ (Set.Ioo 0 1) ∧ Hσ σ ≤ Gσ σ ∧
    (∃ (T : ℂ → ℂ) (w y d : ℂ), FirmlyNonexpansive T ∧ (∃ v, T v=v) ∧ T (d+y)=y ∧
      ‖d-(w-y)‖ ≤ σ*‖w-y‖ ∧ ‖w-T w‖=1 ∧ ‖d+y-(w-d)‖=Gσ σ) ∧
    ∃ (T : ℂ → ℂ) (w y d : ℂ), FirmlyNonexpansive T ∧ (∃ v, T v=v) ∧ T (d+y)=y ∧
      ‖d-(w-y)‖ ≤ σ*‖w-y‖ ∧ ‖w-T w‖=1 ∧ ‖(w-d)-T (w-d)‖=Hσ σ := by
  have hz : 0 < 1-σ^2 := by nlinarith [mul_pos (sub_pos.mpr hs') (show 0 < 1+σ by linarith)]
  have hG : 0 ≤ Gσ σ := sqrt_nonneg _
  have hH : 0 ≤ Hσ σ := sqrt_nonneg _
  have HG : Hσ σ ≤ Gσ σ := by rw [Hσ,G_eq hs.le]; exact sqrt_le_sqrt (warm_dominates_drift hs hs')
  have hHsq : (Hσ σ)^2=1/(1-σ^2) := sq_sqrt (one_div_nonneg.mpr hz.le)
  obtain ⟨hg',hh⟩ := accepted_drift (show Accepted J σ w y d from ⟨hg,accept⟩) F hs hs'
  refine ⟨(sq_le_sq₀ (norm_nonneg _) (mul_nonneg hG (norm_nonneg _))).mp ?_,
    (sq_le_sq₀ (norm_nonneg _) (mul_nonneg hH (norm_nonneg _))).mp ?_,?_,?_,HG,?_,?_⟩
  · simpa only [mul_pow,G_sq hs hs'] using hg'
  · rw [mul_pow,hHsq,one_div_mul_eq_div,le_div_iff₀ hz]; simpa only [mul_comm] using hh
  · exact (continuous_sqrt.comp_continuousOn warm_continuous).congr (fun x hx => G_eq hx.1.le)
  · intro x hx y hy hxy
    rw [G_eq hx.1.le,G_eq hy.1.le]
    apply Real.sqrt_lt_sqrt _ (warm_strictMono hx hy hxy)
    exact (sq_nonneg (Gσ x)).trans_eq (G_sq hx.1 hx.2)
  · obtain ⟨T,v,b,z,hT,fix,A,hn,he⟩ := warm_start_sharp hs hs'
    exact ⟨T,v,b,z,firmly hT,fix,A.graph,A.test,hn,
      (sq_eq_sq₀ (norm_nonneg _) hG).mp (he.trans (G_sq hs hs').symm)⟩
  · obtain ⟨T,v,b,z,hT,fix,A,hn,he,_⟩ := residual_drift_sharp hs hs'
    exact ⟨T,v,b,z,firmly hT,fix,A.graph,A.test,hn,(sq_eq_sq₀ (norm_nonneg _) hH).mp
      (((eq_div_iff hz.ne').mpr (by simpa only [mul_comm] using he)).trans hHsq.symm)⟩

theorem beta_bound (p : InnerParams) (F : Firm J) (ht : 0 < τ) (w y d : H)
    (hg : J (d+y)=y) (accept : ‖d-(w-y)‖ ≤ p.σ*‖w-y‖) :
    innerBeta p J τ (w-d) (‖d-((w-d)-y)‖^2) ≤
      Dσ p.σ p.C₀*‖w-J w‖^2/clippedResidual J τ (w-d) := by
  have h := (accepted_drift (show Accepted J p.σ w y d from ⟨hg,accept⟩) F p.hσ p.hσ1).1
  have hs := p.hσ
  have hmax : 0 < max ‖(w-d)-J (w-d)‖ τ := lt_max_of_lt_right ht
  have hC := zero_le_one.trans p.hC₀
  rw [show d-((w-d)-y)=d+y-(w-d) by abel,innerBeta,clippedResidual,innerThreshold,Dσ,G_sq p.hσ p.hσ1]
  rw [mul_pow,← div_div]
  apply div_le_div_of_nonneg_right _ (sq_nonneg _)
  conv_lhs => rw [div_pow,div_div_eq_mul_div]
  apply (div_le_iff₀ (sq_pos_of_pos hs)).2
  convert mul_le_mul_of_nonneg_left h (mul_nonneg hC (sq_nonneg (1+p.σ))) using 1 <;> field_simp

end
end Paper.InnerProof
