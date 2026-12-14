import Paper.ApplicationPrimitives
import Mathlib

/-! Proximal optimality on a possibly nonclosed effective domain. Closedness is imposed
on the epigraph, so boundary values of extended-real convex objectives are covered. -/
namespace Applications.ConvexProx
open Set
open scoped InnerProductSpace Topology
variable {X : Type*} [NormedAddCommGroup X] [InnerProductSpace ℝ X]

theorem monotone {S : Set X} {f : X → ℝ} {x y a b : X}
    (ha : a ∈ subgradient S f x) (hb : b ∈ subgradient S f y) :
    0 ≤ ⟪x-y,a-b⟫_ℝ := by
  have h₁ := ha.2 y hb.1
  have h₂ := hb.2 x ha.1
  rw [← neg_sub x y, inner_neg_right] at h₁
  rw [real_inner_comm, inner_sub_left]; linarith

abbrev epi (S : Set X) (f : X → ℝ) := {p : X × ℝ | p.1 ∈ S ∧ f p.1 ≤ p.2}

/-- A closed proper convex epigraph has a continuous affine lower bound. -/
private theorem minorant {S : Set X} {f : X → ℝ} (hS : S.Nonempty)
    (hc : ConvexOn ℝ S f) (hcl : IsClosed (epi S f)) :
    ∃ A ≥ (0:ℝ), ∃ c : ℝ, ∀ p ∈ epi S f, c - A*‖p.1‖ ≤ p.2 := by
  obtain ⟨x,hx⟩ := hS
  obtain ⟨L,b,hl,hr⟩ := geometric_hahn_banach_point_closed hc.convex_epigraph hcl
    (x := (x,f x-1)) (by simp)
  let d := L (0,1)
  have he (y : X) (t : ℝ) : L (y,t) = L (y,0) + t*d := by
    rw [show (y,t) = (y,0) + t • ((0,1) : X × ℝ) by simp, map_add, map_smul]; rfl
  have h := hr (x,f x) ⟨hx,le_rfl⟩
  rw [he] at h hl
  have hd : 0 < d := by linarith
  refine ⟨‖L‖/d, by positivity, b/d, ?_⟩
  rintro ⟨y,t⟩ hy
  have h := hr (y,t) hy
  rw [he] at h
  have hnorm : L (y,0) ≤ ‖L‖*‖y‖ := (le_abs_self _).trans (by simpa using L.le_opNorm (y,0))
  dsimp only
  field_simp
  linarith

/-- Attainment for a continuous coercive quadratic regularizer, with an explicit
quadratic lower estimate. The sublevel set in the epigraph is compact. -/
theorem minimum {S : Set X} {f q : X → ℝ} [ProperSpace X] (hS : S.Nonempty)
    (hc : ConvexOn ℝ S f) (hcl : IsClosed (epi S f)) (hq : Continuous q)
    {m b : ℝ} (hm : 0 < m) (hl : ∀ x, m*‖x‖^2-b ≤ q x) :
    ∃ x ∈ S, ∀ y ∈ S, f x + q x ≤ f y + q y := by
  obtain ⟨x₀,h₀⟩ := hS
  let U := f x₀ + q x₀
  let obj := fun p : X × ℝ => p.2 + q p.1
  let L := epi S f ∩ {p | obj p ≤ U}
  have ho : Continuous obj := continuous_snd.add (hq.comp continuous_fst)
  have hclosed : IsClosed L := hcl.inter (isClosed_le ho continuous_const)
  obtain ⟨A,hA,c,hmin⟩ := minorant ⟨x₀,h₀⟩ hc hcl
  let R := 1 + (A+|U+b-c|)/m
  have bound (p : X × ℝ) (hp : p ∈ L) : ‖p.1‖ ≤ R := by
    have hlo := hmin p hp.1
    have hup : p.2 + q p.1 ≤ U := hp.2
    by_cases h : ‖p.1‖ ≤ 1
    · exact h.trans (le_add_of_nonneg_right (by positivity))
    have hq' : m*‖p.1‖^2 ≤ A*‖p.1‖ + |U+b-c| *‖p.1‖ := by
      linarith [hl p.1, le_abs_self (U+b-c), mul_le_mul_of_nonneg_left (le_of_not_ge h) (abs_nonneg (U+b-c))]
    have h' : ‖p.1‖ ≤ (A+|U+b-c|)/m := by
      apply (le_div_iff₀ hm).mpr
      apply le_of_mul_le_mul_right (a := ‖p.1‖) _ (by linarith : 0 < ‖p.1‖)
      nlinarith only [hq']
    dsimp [R]; linarith
  have hbnd : Bornology.IsBounded L := by
    apply isBounded_iff_forall_norm_le.mpr
    refine ⟨max R (max (U+b) (A*R-c)), fun p hp => ?_⟩
    have ht := hmin p hp.1
    have hu : p.2 + q p.1 ≤ U := hp.2
    rw [Prod.norm_def, Real.norm_eq_abs, max_le_iff]
    refine ⟨(bound p hp).trans (le_max_left ..), (abs_le.mpr ⟨?_, ?_⟩).trans (le_max_right ..)⟩
    · linarith [mul_le_mul_of_nonneg_left (bound p hp) hA, le_max_right (U+b) (A*R-c)]
    · exact le_trans (by linarith [hl p.1, mul_nonneg hm.le (sq_nonneg ‖p.1‖)]) (le_max_left ..)
  have hbase : (x₀,f x₀) ∈ L := ⟨⟨h₀,le_rfl⟩,show U ≤ U from le_rfl⟩
  obtain ⟨p,hp,hbest⟩ := (Metric.isCompact_of_isClosed_isBounded hclosed hbnd).exists_isMinOn
    ⟨_,hbase⟩ ho.continuousOn
  refine ⟨p.1, hp.1.1, fun y hy => ?_⟩
  have h₁ : f p.1 + q p.1 ≤ obj p := add_le_add_left hp.1.2 _
  by_cases h : f y + q y ≤ U
  · exact h₁.trans (hbest (show (y,f y) ∈ L from ⟨⟨hy,le_rfl⟩,h⟩))
  · exact h₁.trans (hp.2.trans (le_of_not_ge h))

/-- At a minimizer, the negative quadratic gradient supports the convex term.
The remainder along each line is quadratic and disappears after division by t. -/
theorem optimality {S : Set X} {f q : X → ℝ} (hc : ConvexOn ℝ S f)
    {x g : X} (hx : x ∈ S) (hmin : ∀ y ∈ S, f x+q x ≤ f y+q y)
    (htaylor : ∀ v, ∃ C : ℝ, ∀ t : ℝ, q (x+t • v) = q x + t*⟪g,v⟫_ℝ + C*t^2) :
    -g ∈ subgradient S f x := by
  refine ⟨hx, fun y hy => ?_⟩
  obtain ⟨C,hC⟩ := htaylor (y-x)
  have line (t : ℝ) (ht : 0 < t) (h : t ≤ 1) :
      0 ≤ f y-f x+⟪g,y-x⟫_ℝ+C*t := by
    have he : (1-t) • x + t • y = x + t • (y-x) := by module
    have hc' := hc.2 hx hy (sub_nonneg.mpr h) ht.le (sub_add_cancel 1 t)
    have hs := hc.1 hx hy (sub_nonneg.mpr h) ht.le (sub_add_cancel 1 t)
    rw [he] at hs hc'
    have h' := hmin _ hs
    rw [hC] at h'
    simp only [smul_eq_mul] at hc'
    exact nonneg_of_mul_nonneg_right (a := t) (by nlinarith only [h', hc']) ht
  have hlim : Filter.Tendsto (fun t : ℝ => f y-f x+⟪g,y-x⟫_ℝ+C*t) (𝓝[>] 0)
      (𝓝 (f y-f x+⟪g,y-x⟫_ℝ+C*0)) := (by fun_prop : Continuous _).continuousAt.tendsto.mono_left
        nhdsWithin_le_nhds
  have hp := ge_of_tendsto hlim (by
    filter_upwards [Ioc_mem_nhdsGT (by norm_num : (0:ℝ)<1)] with t ht
    exact line t ht.1 ht.2)
  rw [inner_neg_left]; linarith

end Applications.ConvexProx
