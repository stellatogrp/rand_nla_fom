import Applications.FirstOrder
import Applications.Splitting
import InnerAnalysis.Accuracy
import Paper.ApplicationDefs

/-! Bridges from the application proofs to the manuscript's parameters and units. -/
namespace Applications.PaperSpecializations
open Paper Applications.Proximal GeneralInexactness.Inner OuterConvergence Real Set Asymptotics
open scoped InnerProductSpace Topology NNReal
noncomputable section

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H] [CompleteSpace H]

/-- Banach's theorem supplies the exact proximal point for each right-hand side. -/
theorem prox_point {f : H → ℝ} {G : H → H} {L γ : ℝ} (hf : Models f G 0 L)
    (hL : 0 < L) (hγ : 0 < γ) (w : H) : ∃ x, γ • G x + x = w := by
  let η := 2*γ/(γ*L+2)
  let q : ℝ≥0 := ⟨γ*L/(γ*L+2), by positivity⟩
  let T x := x - η • (G x + γ⁻¹ • (x-w))
  have hT : ContractingWith q T := by
    refine ⟨?_, LipschitzWith.of_dist_le_mul fun x y ↦ ?_⟩
    · change γ*L/(γ*L+2) < 1
      exact (div_lt_one (by positivity)).mpr (by linarith)
    · rw [dist_eq_norm, dist_eq_norm]
      have he : T x - T y = (x-y)-η • ((G x-G y)+γ⁻¹ • (x-y)) := by dsimp [T]; module
      rw [he]
      have hh := gd_step (x-y) (G x-G y) hγ hL.le (gradient_bounds hf hL.le x y).1
      exact (sq_le_sq₀ (norm_nonneg _) (mul_nonneg q.property (norm_nonneg _))).mp
        (by simpa only [mul_pow,η,q] using hh)
  let x := hT.fixedPoint T
  have hfix : T x = x := hT.fixedPoint_isFixedPt
  have hη : η ≠ 0 := by dsimp [η]; positivity
  have hz : G x + γ⁻¹ • (x-w) = 0 := (smul_eq_zero.mp (sub_eq_self.mp hfix)).resolve_left hη
  have h := congrArg (γ • ·) hz
  simp only [smul_add,smul_smul,mul_inv_cancel₀ hγ.ne',one_smul,smul_zero] at h
  exact ⟨x,by linear_combination (norm := abel) h⟩

private theorem sigma_eq {χ C x : ℝ} (hC : 0 < C) (hx : 0 < x) :
    h (χ + log C) x = 0 ↔ OptimalSigmaEquation χ C x := by
  have h₁ : 0 < 1+x := by linarith
  have h₂ : 0 < 1+2*x := by linarith
  unfold OptimalSigmaEquation h ψ b
  rw [log_div (by positivity) (by positivity),log_mul (by positivity) hC.ne',
    log_mul (by positivity) (by positivity)]
  simp only [log_pow]; constructor <;> intro H <;> linarith

/-- The unrounded cold allowance exceeds the exact ceiling by at most one stride. -/
private theorem cold_rounding (s : ℕ) {rate : ℝ} (hs : 0 < s) (hr : 0 < rate) (β : ℝ) :
    let T := max (log β) 0 / rate
    let rounded := (s:ℝ)*⌈max (log β) 0/(s*rate)⌉₊
    T ≤ rounded ∧ rounded ≤ s+T := by
  let x := max (log β) 0/(s*rate)
  have hs' : 0 < (s:ℝ) := by exact_mod_cast hs
  have hx : 0 ≤ x := div_nonneg (le_max_right ..) (mul_nonneg hs'.le hr.le)
  have he : (s:ℝ)*x = max (log β) 0/rate := by dsimp [x]; field_simp
  exact ⟨he ▸ mul_le_mul_of_nonneg_left (Nat.le_ceil x) hs'.le,
    by linarith [mul_lt_mul_of_pos_left (Nat.ceil_lt_add_one hx) hs']⟩

theorem work {γ α C d : ℝ} (s : ℕ) (hg : 0 < γ) (ha : 0 < α) (ha' : α < 1) (hC : 1 ≤ C) :
    ProximalWork γ α C d s := by
  let rate := log (1/α)
  have hr : 0 < rate := log_pos ((one_lt_div ha).mpr ha')
  intro χ hχ
  have hsχ : (s:ℝ)*rate ≤ χ := by
    rcases hχ with h | h
    · change χ = s*rate/(1-α^s) at h
      rw [h]; cases s with
      | zero => simp
      | succ s =>
        have hd : 0 < 1-α^(s+1) := sub_pos.mpr (pow_lt_one₀ ha.le ha' (by omega))
        exact (le_div_iff₀ hd).mpr (mul_le_of_le_one_right (by positivity) (by linarith [pow_nonneg ha.le (s+1)]))
    · exact le_of_eq (Set.mem_singleton_iff.mp h).symm
  have hχ₀ : 0 ≤ χ := (mul_nonneg (Nat.cast_nonneg _) hr.le).trans hsχ
  have hC₀ : 0 < C := zero_lt_one.trans_le hC
  have hlog := log_nonneg hC
  obtain ⟨x,hx,hz,hbound,hu,hm⟩ := leadingCost_optimum hχ₀ hC
  have hsqrt := Real.sq_sqrt (by norm_num : (0:ℝ) ≤ 13)
  have hs₁ : (1/2:ℝ) < (sqrt 13-1)/4 := by nlinarith [sqrt_nonneg (13:ℝ)]
  have hs₂ : (sqrt 13-1)/4 < 1 := by nlinarith [sqrt_nonneg (13:ℝ)]
  constructor
  · refine ⟨x,⟨hx.1,hx.2.trans hs₁⟩,(sigma_eq hC₀ hx.1).mp hz,?_,hbound,?_,hm,?_⟩
    · intro t ht he; exact hu t ⟨ht.1,ht.2.trans hs₂⟩ ((sigma_eq hC₀ ht.1).mpr he)
    · apply one_div_le_one_div_of_le (by positivity); linarith
    · intro hd t ht hne; apply mul_lt_mul_of_pos_left (hm t ht hne); positivity
  · intro σ hσ a ha₀ R hR
    let D := (1+σ)^2*C*warmFactorSq σ/σ^2
    let c := χ/rate
    let W δ := let floor := γ^2*δ^2
               let i := max R floor
               workBudget c rate D (a/i) i floor 0
    have ident (δ : ℝ) : workBudget c rate D (a/max R (γ^2*δ^2)) (max R (γ^2*δ^2))
          (γ^2*δ^2) ((1+σ)/(1-σ)*d^2/(γ^2*δ^2)) - d^2/(γ^2*rate)*leadingCost χ C σ/δ^2 = W δ := by
      unfold W workBudget leadingCost
      dsimp only [D,c,rate]; ring_nf
    have hW δ (hδ : 0 < δ) : 0 ≤ W δ := by
      have hf : 0 < γ^2*δ^2 := by positivity
      have hlog₁ := log_nonneg ((one_le_div hf).mpr (le_max_right R _))
      simp only [W,workBudget,solveBudget,zero_mul,add_zero]
      exact add_nonneg (add_nonneg (div_nonneg hχ₀ hr.le) (div_nonneg (le_max_right ..) hr.le))
        (div_nonneg hlog₁ hr.le)
    have bound : W =O[𝓝[>] 0] (fun δ : ℝ => log (1/δ)) := by
      apply total_work_log (a:=a) (R:=R) (g:=γ^2) (c:=c) (rate:=rate) (D:=1) (k:=fun _ => 0)
        ha₀ (sq_pos_of_pos hg) (div_nonneg hχ₀ hr.le) hr le_rfl (isBigO_zero _ _) hW
      intro δ _; simp [W,workBudget]
    constructor
    · convert bound using 1; exact funext ident
    · intro hs hdet
      have hc : c = s := by change χ/rate = s; change χ = s*rate at hdet; rw [hdet]; field_simp
      obtain ⟨K,hK⟩ := isBigO_iff.mp bound
      apply IsBigO.of_bound K
      filter_upwards [Ioo_mem_nhdsGT (zero_lt_one : (0:ℝ) < 1),hK] with δ hδ hδK
      let i := max R (γ^2*δ^2)
      let β := a/i
      have hf : 0 < γ^2*δ^2 := by positivity [hδ.1]
      have hclip := log_nonneg ((one_le_div hf).mpr (le_max_right R _))
      have hh := cold_rounding s hs hr β
      have he : deterministicWorkBudget s rate D β i (γ^2*δ^2) ((1+σ)/(1-σ)*d^2/(γ^2*δ^2))
          - d^2/(γ^2*rate)*leadingCost χ C σ/δ^2 =
          (s:ℝ)*⌈max (log β) 0/(s*rate)⌉₊ + log (i/(γ^2*δ^2))/rate := by
        have H := ident δ
        change workBudget c rate D β i _ _ - _ = workBudget c rate D β i _ 0 at H
        unfold workBudget solveBudget at H
        rw [hc] at H
        unfold deterministicWorkBudget
        linarith only [H]
      change ‖deterministicWorkBudget s rate D β i _ _ - _‖ ≤ _
      rw [he,Real.norm_eq_abs,abs_of_nonneg (add_nonneg (by positivity) (div_nonneg hclip hr.le))]
      apply le_trans _ hδK
      rw [Real.norm_eq_abs,abs_of_nonneg (hW δ hδ.1)]
      change _ ≤ workBudget c rate D β i _ 0
      simp only [workBudget,solveBudget,zero_mul,add_zero,hc]
      exact add_le_add hh.2 le_rfl

theorem scaled_maximal (A : H → Set H) (ha : MaximalMonotoneGraph A) {τ : ℝ} (ht : 0 < τ) :
    MaximalMonotoneGraph (scaledGraph τ A) := by
  apply maximal_of_full_range (γ:=1) zero_lt_one
  · rintro x y u v ⟨u,hu,rfl⟩ ⟨v,hv,rfl⟩
    rw [← smul_sub,real_inner_smul_right]; exact mul_nonneg ht.le (ha.1 hu hv)
  · intro w
    obtain ⟨x,z,hz,hw⟩ := full_range_of_maximal ha ht w
    exact ⟨x,τ • z,⟨z,hz,rfl⟩,by simpa using hw⟩

omit [CompleteSpace H] in
theorem scaled_forward (F : H → H) {L τ : ℝ} (ht : 0 < τ)
    (hf : ∀ x y, ‖F x-F y‖^2 ≤ L*⟪F x-F y,x-y⟫_ℝ) (x y : H) :
    ‖τ • F x-τ • F y‖^2 ≤ (τ*L)*⟪τ • F x-τ • F y,x-y⟫_ℝ := by
  rw [← smul_sub,norm_smul,Real.norm_eq_abs,abs_of_pos ht,mul_pow,real_inner_smul_left]
  nlinarith [mul_le_mul_of_nonneg_left (hf x y) (sq_nonneg τ)]

theorem unit_map (A : H → Set H) (ha : MaximalMonotoneGraph A) :
    ∃ J : H → H, ∀ w x, J w = x ↔ w-x ∈ A x := by
  obtain ⟨J,hJ⟩ := exists_resolvent ha zero_lt_one
  refine ⟨J,fun w x => ⟨?_,?_⟩⟩
  · rintro rfl
    obtain ⟨z,hz,hw⟩ := hJ w
    rw [show w - J w = z by simpa using congrArg (· - J w) hw]
    exact hz
  · intro h; exact resolvent_unique ha.1 zero_lt_one (hJ w) ⟨_,h,by simp⟩

omit [CompleteSpace H] in
theorem split_terminal (F : H → H) (x y u : H) {τ θ δ : ℝ} {B : H → Set H}
    (ht : 0 < τ) (hθ : 0 < θ) (hv : x-τ • u-τ • F x-y ∈ scaledGraph τ B y)
    (hs : ‖θ • (x-y)‖ ≤ δ) :
    let v := τ⁻¹ • (x-y)-u-F x
    v ∈ B y ∧ ‖x-y‖ ≤ δ/θ ∧ ‖u+v+F x‖ = ‖x-y‖/τ ∧ ‖x-y‖/τ ≤ δ/(τ*θ) := by
  obtain ⟨v,hv,he⟩ := hv
  have hv' : τ⁻¹ • (x-y)-u-F x = v := by
    have hh := congrArg (τ⁻¹ • ·) he
    simp only [smul_sub,smul_smul,inv_mul_cancel₀ ht.ne',one_smul] at hh ⊢
    linear_combination (norm := abel) -hh
  have hd : ‖x-y‖ ≤ δ/θ := by
    rw [norm_smul,Real.norm_eq_abs,abs_of_pos hθ] at hs
    exact (le_div_iff₀ hθ).mpr (by linarith)
  refine ⟨hv' ▸ hv,hd,?_,?_⟩
  · rw [show u+(τ⁻¹ • (x-y)-u-F x)+F x = τ⁻¹ • (x-y) by abel,norm_smul,
      Real.norm_eq_abs,abs_of_pos (inv_pos.mpr ht),div_eq_inv_mul]
  · rw [mul_comm τ θ,← div_div]; exact div_le_div_of_nonneg_right hd ht.le

open Applications.ADMM
variable {X Y : Type*} [NormedAddCommGroup X] [InnerProductSpace ℝ X] [CompleteSpace X]
  [NormedAddCommGroup Y] [InnerProductSpace ℝ Y] [CompleteSpace Y]

theorem admm_tests (f : Objective X) (g : Objective Y) (E : X →L[ℝ] Y)
    {c r : ℝ} (hc : 0 < c) (hr : 0 ≤ r) : ADMMTests f g E c r := by
  intro x a t z b w ha hb d q s rf rg hzero
  have hq : r • s = q := by
    by_cases h : r = 0
    · obtain ⟨ℓ,he,hb⟩ := hzero h
      simp [s,q,h,hb,← he,map_sub]
    · simp [s,smul_smul,mul_inv_cancel₀ h]
  obtain ⟨he,hp⟩ := residuals E.adjoint E r x a t z b w
  have htests : s+r • x-r • t = r⁻¹ • (rf+E.adjoint rg) ∧
      t-(r^2)⁻¹ • q = (if r=0 then t else x-(r^2)⁻¹ • (rf+E.adjoint rg)) := by
    by_cases h : r = 0
    · simp [s,h]
    · simpa only [if_neg h] using (regularized_tests E.adjoint E h x a t z b w).2
  refine ⟨(ADMM.lift_iff ..).mpr ⟨_,ha,_,hb,rfl,rfl,hq⟩,by dsimp [d,rg]; abel,
    htests.1,hp,htests.2,fun p zold hw => multiplier_update E c hc.ne' p zold z w d hw rfl,?_⟩
  intro δ hδ hs
  rw [← ContinuousLinearMap.adjoint.norm_map E]
  apply ADMM.terminal E.adjoint c r δ hc.le hr hδ _ _ _ d _ hs
  rw [hq,map_smul,← smul_add]
  congr 1; dsimp [q]; abel

end
end Applications.PaperSpecializations
