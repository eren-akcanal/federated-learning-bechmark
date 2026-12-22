module
public import Mathlib

public section

/-!
# Deterministic preconditioner drift and disagreement

This file proves the finite-client deterministic inequality underlying the FedPAC
preconditioner-drift argument.  The client set is an explicit nonempty `Finset`,
so all averages and cardinality denominators are well-defined.
-/

namespace FedPAC

open scoped BigOperators

variable {ι Θ E F : Type*}

/-- **Unnormalized deterministic preconditioner-disagreement bound.**

The preconditioner `P` is Lipschitz in its state, uniformly in the vector on
which it acts.  Only normed additive commutative groups are needed here. -/
theorem norm_sum_preconditioner_disagreement_sq_le
    [NormedAddCommGroup Θ] [NormedAddCommGroup E] [NormedAddCommGroup F]
    (s : Finset ι) (P : Θ → E → F) (θ : ι → Θ) (θbar : Θ) (u : ι → E)
    (L : ℝ) (hL : 0 ≤ L)
    (hP : ∀ θ θ' v, ‖P θ v - P θ' v‖ ≤ L * ‖θ - θ'‖ * ‖v‖) :
    ‖∑ i ∈ s, (P (θ i) (u i) - P θbar (u i))‖ ^ 2 ≤
      L ^ 2 * (∑ i ∈ s, ‖θ i - θbar‖ ^ 2) * (∑ i ∈ s, ‖u i‖ ^ 2) := by
  have hnorm : ‖∑ i ∈ s, (P (θ i) (u i) - P θbar (u i))‖ ≤
      L * ∑ i ∈ s, ‖θ i - θbar‖ * ‖u i‖ := by
    calc
      ‖∑ i ∈ s, (P (θ i) (u i) - P θbar (u i))‖
          ≤ ∑ i ∈ s, ‖P (θ i) (u i) - P θbar (u i)‖ := norm_sum_le _ _
      _ ≤ ∑ i ∈ s, L * ‖θ i - θbar‖ * ‖u i‖ := by
        exact Finset.sum_le_sum fun i _ ↦ hP (θ i) θbar (u i)
      _ = L * ∑ i ∈ s, ‖θ i - θbar‖ * ‖u i‖ := by
        simp only [Finset.mul_sum, mul_assoc]
  have hnonneg : 0 ≤ L * ∑ i ∈ s, ‖θ i - θbar‖ * ‖u i‖ :=
    mul_nonneg hL (Finset.sum_nonneg fun _ _ ↦ mul_nonneg (norm_nonneg _) (norm_nonneg _))
  calc
    ‖∑ i ∈ s, (P (θ i) (u i) - P θbar (u i))‖ ^ 2
        ≤ (L * ∑ i ∈ s, ‖θ i - θbar‖ * ‖u i‖) ^ 2 :=
      (sq_le_sq₀ (norm_nonneg _) hnonneg).2 hnorm
    _ = L ^ 2 * (∑ i ∈ s, ‖θ i - θbar‖ * ‖u i‖) ^ 2 := by ring
    _ ≤ L ^ 2 * ((∑ i ∈ s, ‖θ i - θbar‖ ^ 2) * ∑ i ∈ s, ‖u i‖ ^ 2) :=
      mul_le_mul_of_nonneg_left
        (Finset.sum_mul_sq_le_sq_mul_sq s (fun i ↦ ‖θ i - θbar‖) (fun i ↦ ‖u i‖))
        (sq_nonneg L)
    _ = L ^ 2 * (∑ i ∈ s, ‖θ i - θbar‖ ^ 2) * (∑ i ∈ s, ‖u i‖ ^ 2) := by ring

/-- **Averaged deterministic preconditioner-disagreement bound.**

For a nonempty finite client set `s`, the squared norm of the averaged error is
at most `L²` times the average squared state error times the average squared
vector norm. -/
theorem norm_average_preconditioner_disagreement_sq_le
    [NormedAddCommGroup Θ] [NormedAddCommGroup E]
    [NormedAddCommGroup F] [NormedSpace ℝ F]
    (s : Finset ι) (hs : s.Nonempty) (P : Θ → E → F)
    (θ : ι → Θ) (θbar : Θ) (u : ι → E) (L : ℝ) (hL : 0 ≤ L)
    (hP : ∀ θ θ' v, ‖P θ v - P θ' v‖ ≤ L * ‖θ - θ'‖ * ‖v‖) :
    ‖(s.card : ℝ)⁻¹ • ∑ i ∈ s, (P (θ i) (u i) - P θbar (u i))‖ ^ 2 ≤
      L ^ 2 *
        ((s.card : ℝ)⁻¹ * ∑ i ∈ s, ‖θ i - θbar‖ ^ 2) *
        ((s.card : ℝ)⁻¹ * ∑ i ∈ s, ‖u i‖ ^ 2) := by
  have hcard : 0 ≤ (s.card : ℝ) := by
    exact_mod_cast hs.card_pos.le
  have hsum := norm_sum_preconditioner_disagreement_sq_le s P θ θbar u L hL hP
  calc
    ‖(s.card : ℝ)⁻¹ • ∑ i ∈ s, (P (θ i) (u i) - P θbar (u i))‖ ^ 2
        = (s.card : ℝ)⁻¹ ^ 2 *
            ‖∑ i ∈ s, (P (θ i) (u i) - P θbar (u i))‖ ^ 2 := by
      rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (inv_nonneg.mpr hcard)]
      ring
    _ ≤ (s.card : ℝ)⁻¹ ^ 2 *
          (L ^ 2 * (∑ i ∈ s, ‖θ i - θbar‖ ^ 2) * (∑ i ∈ s, ‖u i‖ ^ 2)) :=
      mul_le_mul_of_nonneg_left hsum (sq_nonneg _)
    _ = L ^ 2 *
        ((s.card : ℝ)⁻¹ * ∑ i ∈ s, ‖θ i - θbar‖ ^ 2) *
        ((s.card : ℝ)⁻¹ * ∑ i ∈ s, ‖u i‖ ^ 2) := by ring

/-- Exact state alignment makes the averaged geometry-induced disagreement zero. -/
theorem average_preconditioner_disagreement_eq_zero_of_aligned
    [NormedAddCommGroup E] [NormedAddCommGroup F] [NormedSpace ℝ F]
    (s : Finset ι) (P : Θ → E → F) (θ : ι → Θ) (θbar : Θ) (u : ι → E)
    (hθ : ∀ i ∈ s, θ i = θbar) :
    (s.card : ℝ)⁻¹ • ∑ i ∈ s, (P (θ i) (u i) - P θbar (u i)) = 0 := by
  have hsum : (∑ i ∈ s, (P (θ i) (u i) - P θbar (u i))) = 0 :=
    Finset.sum_eq_zero fun i hi ↦ by rw [hθ i hi, sub_self]
  rw [hsum, smul_zero]

/-- Exact state alignment gives equality of the averaged preconditioned vectors. -/
theorem average_preconditioned_eq_of_aligned
    [NormedAddCommGroup E] [NormedAddCommGroup F] [NormedSpace ℝ F]
    (s : Finset ι) (P : Θ → E → F) (θ : ι → Θ) (θbar : Θ) (u : ι → E)
    (hθ : ∀ i ∈ s, θ i = θbar) :
    (s.card : ℝ)⁻¹ • ∑ i ∈ s, P (θ i) (u i) =
      (s.card : ℝ)⁻¹ • ∑ i ∈ s, P θbar (u i) := by
  congr 1
  exact Finset.sum_congr rfl fun i hi ↦ by rw [hθ i hi]

end FedPAC
