import Paper.ApplicationPrimitives
import Mathlib.Analysis.InnerProductSpace.Adjoint
import Mathlib.Topology.MetricSpace.HausdorffDistance
import Mathlib.Tactic

/-! The reduced graph, Minty's range argument, and the terminal certificate (§2). -/
namespace OuterConvergence
open scoped InnerProductSpace

variable {E H : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [NormedAddCommGroup H] [InnerProductSpace ℝ H]

private lemma same_decomposition {x y u v : E} {γ : ℝ} (hγ : 0 < γ)
    (he : x + γ • u = y + γ • v) (h : 0 ≤ ⟪x-y, u-v⟫_ℝ) : x = y ∧ u = v := by
  have hd : x - y = -(γ • (u - v)) := by rw [smul_sub]; linear_combination (norm := abel) he
  rw [hd, inner_neg_left, real_inner_smul_left, real_inner_self_eq_norm_sq] at h
  have hs := nonpos_of_mul_nonpos_right (neg_nonneg.mp h) hγ
  have huv : u = v := sub_eq_zero.mp (norm_eq_zero.mp (by nlinarith [norm_nonneg (u-v)]))
  exact ⟨add_right_cancel (huv ▸ he), huv⟩

theorem maximal_of_full_range {B : E → Set E} {γ : ℝ} (hγ : 0 < γ)
    (hm : MonotoneGraph B) (hr : ∀ x, ∃ y, Resolves B γ x y) : MaximalMonotoneGraph B := by
  refine ⟨hm, fun x u h => ?_⟩
  obtain ⟨y, v, hv, he⟩ := hr (x + γ • u)
  obtain ⟨rfl, rfl⟩ := same_decomposition hγ he (h y v hv)
  exact hv

variable [CompleteSpace E] [CompleteSpace H]

def reducedGraph (C : E →L[ℝ] H) (A : H → Set H) (y : E) : Set E :=
  {z | ∃ u, C.adjoint u = y ∧ C z ∈ A u}

theorem reduced_zeros (C : E →L[ℝ] H) (A : H → Set H) :
    {y | 0 ∈ reducedGraph C A y} = C.adjoint '' {u | 0 ∈ A u} := by
  ext y
  simp [reducedGraph, Set.mem_image, and_comm]

theorem reduced_resolves_iff (C : E →L[ℝ] H) (A : H → Set H) (γ : ℝ) (x y : E) :
    Resolves (reducedGraph C A) γ x y ↔
      ∃ u z, x = C.adjoint u + γ • z ∧ C z ∈ A u ∧ y = C.adjoint u := by
  constructor
  · rintro ⟨z, ⟨u, rfl, hu⟩, hx⟩
    exact ⟨u, z, hx, hu, rfl⟩
  · rintro ⟨u, z, hx, hu, rfl⟩
    exact ⟨z, ⟨u, rfl, hu⟩, hx⟩

theorem reduced_monotone (C : E →L[ℝ] H) {A : H → Set H} (hm : MonotoneGraph A) :
    MonotoneGraph (reducedGraph C A) := by
  rintro _ _ z v ⟨x, rfl, hx⟩ ⟨y, rfl, hy⟩
  rw [← map_sub, ContinuousLinearMap.adjoint_inner_left, map_sub]
  exact hm hx hy

theorem reduced_full_range (C : E →L[ℝ] H) {A : H → Set H} {γ : ℝ} (hγ : 0 < γ)
    (hs : Function.Surjective C.adjoint)
    (hdom : ∀ t, ∃ v, γ⁻¹ • C (C.adjoint (t-v)) ∈ A v) :
    ∀ x, ∃ y, Resolves (reducedGraph C A) γ x y := by
  intro x
  obtain ⟨t, rfl⟩ := hs x
  obtain ⟨v, hv⟩ := hdom t
  refine ⟨C.adjoint v, γ⁻¹ • C.adjoint (t-v), ⟨v, rfl, ?_⟩, ?_⟩
  · simpa using hv
  · rw [smul_smul, mul_inv_cancel₀ hγ.ne', one_smul, map_sub]; abel

theorem reduced_maximal (C : E →L[ℝ] H) {A : H → Set H} {γ : ℝ} (hγ : 0 < γ)
    (hm : MonotoneGraph A) (hs : Function.Surjective C.adjoint)
    (hdom : ∀ t, ∃ v, γ⁻¹ • C (C.adjoint (t-v)) ∈ A v) :
    MaximalMonotoneGraph (reducedGraph C A) :=
  maximal_of_full_range hγ (reduced_monotone C hm) (reduced_full_range C hγ hs hdom)

variable {B : E → Set E} {γ : ℝ} {J : E → E}

omit [CompleteSpace E] in
theorem resolvent_unique (hm : MonotoneGraph B) (hγ : 0 < γ) {x y t : E}
    (hy : Resolves B γ x y) (ht : Resolves B γ x t) : y = t := by
  obtain ⟨u, hu, hx⟩ := hy
  obtain ⟨v, hv, hvx⟩ := ht
  exact (same_decomposition hγ (hx.symm.trans hvx) (hm hu hv)).1

omit [CompleteSpace E] in
theorem resolvent_monotonicity (hm : MonotoneGraph B) (hγ : 0 ≤ γ)
    (hJ : ∀ x, Resolves B γ x (J x)) (x y : E) :
    0 ≤ ⟪J x - J y, (x - J x) - (y - J y)⟫_ℝ := by
  obtain ⟨u, hu, hxu⟩ := hJ x
  obtain ⟨v, hv, hyv⟩ := hJ y
  have hx : x - J x = γ • u := by rw [sub_eq_iff_eq_add]; simpa [add_comm] using hxu
  have hy : y - J y = γ • v := by rw [sub_eq_iff_eq_add]; simpa [add_comm] using hyv
  rw [hx, hy, ← smul_sub, real_inner_smul_right]
  exact mul_nonneg hγ (hm hu hv)

theorem terminal_certificate (C : E →L[ℝ] H) {A : H → Set H} {u : H} {z : E} {δ : ℝ}
    (hm : MonotoneGraph (reducedGraph C A)) (hγ : 0 < γ)
    (hJ : ∀ x, Resolves (reducedGraph C A) γ x (J x))
    (hu : C z ∈ A u) (hz : ‖z‖ ≤ δ) :
    Metric.infDist 0 (A u) ≤ ‖C z‖ ∧ ‖C z‖ ≤ ‖C‖ * δ ∧
    ‖C.adjoint u - J (C.adjoint u)‖ ≤ γ * δ := by
  refine ⟨by simpa using (Metric.infDist_le_dist_of_mem (x := 0) hu),
    (C.le_opNorm z).trans (mul_le_mul_of_nonneg_left hz (norm_nonneg _)), ?_⟩
  let y := C.adjoint u
  obtain ⟨v, hv, he⟩ := hJ y
  have hd : y - J y = γ • v := by rw [sub_eq_iff_eq_add]; simpa [add_comm] using he
  have hi := hm (show z ∈ reducedGraph C A y from ⟨u, rfl, hu⟩) hv
  rw [hd, real_inner_smul_left, inner_sub_right, real_inner_self_eq_norm_sq] at hi
  have hvz : ‖v‖ ≤ ‖z‖ := by
    have aux := real_inner_le_norm v z
    have aux' := nonneg_of_mul_nonneg_right hi hγ
    by_contra! h
    nlinarith [mul_pos (sub_pos.mpr h) (lt_of_le_of_lt (norm_nonneg z) h)]
  change ‖y - J y‖ ≤ _
  rw [hd, norm_smul, Real.norm_eq_abs, abs_of_pos hγ]
  exact mul_le_mul_of_nonneg_left (hvz.trans hz) hγ.le

end OuterConvergence
