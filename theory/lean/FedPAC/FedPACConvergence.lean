module
public import Mathlib
import FedPAC.FedSOA

public section

/-!
# FedPAC convergence arguments

This module proves reusable algebraic and analytic convergence lemmas. Much
of it formalizes the recursive-estimator presentation from the earlier
manuscript. The revised Appendix C instead uses an auxiliary iterate and the
summed bounds in Lemma C.1; the estimator results below remain valid
standalone results, but are not claimed to formalize revised Theorem C.2 or
Corollaries C.3–C.4.

Probabilistic inputs and sufficient absorption conditions are explicit
hypotheses. In particular, no heterogeneity-cancellation or zero-bias claim is
inferred from these algebraic lemmas.
-/

open scoped BigOperators InnerProductSpace
open Finset

namespace FedPAC

variable {E : Type*}

/-- The algebraic recursion for the global-direction estimation error. -/
theorem estimator_error_decomposition [AddCommGroup E] [Module ℝ E]
    (grad direction observation : ℕ → E) (β : ℝ)
    (hupdate : ∀ r, direction (r + 2) =
      (1 - β) • direction (r + 1) + β • observation (r + 1)) (r : ℕ) :
    let error := fun r => grad r - direction (r + 1)
    error (r + 1) =
      (1 - β) • error r +
        (1 - β) • (grad (r + 1) - grad r) +
        β • (grad (r + 1) - observation (r + 1)) := by
  dsimp
  rw [hupdate r]
  module

/-- Smoothness and the global update bound the successive-gradient difference. -/
theorem successive_gradient_sq_bound [NormedAddCommGroup E] [NormedSpace ℝ E]
    (grad model direction : ℕ → E) (L γ : ℝ) (r : ℕ)
    (hL : 0 ≤ L) (hγ : 0 ≤ γ)
    (hsmooth : ‖grad (r + 1) - grad r‖ ≤ L * ‖model (r + 1) - model r‖)
    (hmodel : model (r + 1) = model r - γ • direction (r + 1)) :
    ‖grad (r + 1) - grad r‖ ^ 2 ≤
      L ^ 2 * γ ^ 2 * ‖direction (r + 1)‖ ^ 2 := by
  have hstep : model (r + 1) - model r = -γ • direction (r + 1) := by
    rw [hmodel]
    module
  have hnorm : ‖model (r + 1) - model r‖ = γ * ‖direction (r + 1)‖ := by
    rw [hstep, norm_smul]
    simp [abs_of_nonneg hγ]
  rw [hnorm] at hsmooth
  have hnonneg : 0 ≤ ‖grad (r + 1) - grad r‖ := norm_nonneg _
  have hsquare := (sq_le_sq₀ hnonneg (by positivity)).2 hsmooth
  nlinarith [sq_nonneg (L * γ * ‖direction (r + 1)‖)]

/-- The unweighted two-term squared-norm inequality. -/
theorem norm_add_sq_le_two [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (x y : E) : ‖x + y‖ ^ 2 ≤ 2 * ‖x‖ ^ 2 + 2 * ‖y‖ ^ 2 := by
  rw [norm_add_sq_real]
  have hinner := real_inner_le_norm x y
  nlinarith [sq_nonneg (‖x‖ - ‖y‖)]

/-- Weighted Young's inequality for squared norms, with an arbitrary `ε > 0`. -/
theorem norm_add_sq_le_weighted [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (x y : E) (ε : ℝ) (hε : 0 < ε) :
    ‖x + y‖ ^ 2 ≤ (1 + ε) * ‖x‖ ^ 2 + (1 + ε⁻¹) * ‖y‖ ^ 2 := by
  have hinner : 2 * inner ℝ x y ≤ 2 * ‖x‖ * ‖y‖ := by
    linarith [real_inner_le_norm x y]
  have hinnerε := mul_le_mul_of_nonneg_left hinner hε.le
  have hsquare := sq_nonneg (ε * ‖x‖ - ‖y‖)
  have hcross_mul : ε * (2 * inner ℝ x y) ≤
      ε * (ε * ‖x‖ ^ 2 + ε⁻¹ * ‖y‖ ^ 2) := by
    have hid : ε * (ε * ‖x‖ ^ 2 + ε⁻¹ * ‖y‖ ^ 2) =
        ε ^ 2 * ‖x‖ ^ 2 + ‖y‖ ^ 2 := by
      field_simp
    rw [hid]
    nlinarith
  have hcross : 2 * inner ℝ x y ≤ ε * ‖x‖ ^ 2 + ε⁻¹ * ‖y‖ ^ 2 :=
    (mul_le_mul_iff_of_pos_left hε).1 hcross_mul
  rw [norm_add_sq_real]
  nlinarith

/-- A direction differs from the gradient by the estimator error. -/
theorem direction_norm_sq_le [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (grad direction : E) :
    ‖direction‖ ^ 2 ≤ 2 * ‖grad‖ ^ 2 + 2 * ‖grad - direction‖ ^ 2 := by
  have hdecomp : direction = grad + (direction - grad) := by abel
  have hbound := norm_add_sq_le_two grad (direction - grad)
  have hnorm : ‖direction - grad‖ = ‖grad - direction‖ := by
    rw [← norm_neg]
    congr 1
    abel
  rw [hnorm] at hbound
  calc
    ‖direction‖ ^ 2 = ‖grad + (direction - grad)‖ ^ 2 := by rw [← hdecomp]
    _ ≤ 2 * ‖grad‖ ^ 2 + 2 * ‖grad - direction‖ ^ 2 := hbound

/-- General inexact-direction descent from the earlier recursive-estimator
presentation. This is not a reference to the revised appendix's numbering. -/
theorem descent_with_inexact_direction [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (fnext fcur L γ : ℝ) (grad direction : E)
    (hL : 0 < L) (hγ : 0 < γ) (hγL : γ * L ≤ 1 / 24)
    (hsmooth : fnext ≤ fcur - γ * inner ℝ grad direction +
      (L * γ ^ 2 / 2) * ‖direction‖ ^ 2) :
    fnext ≤ fcur - (11 * γ / 24) * ‖grad‖ ^ 2 +
      (13 * γ / 24) * ‖grad - direction‖ ^ 2 := by
  let error := grad - direction
  have hid : inner ℝ grad direction = ‖grad‖ ^ 2 - inner ℝ grad error := by
    dsimp [error]
    rw [inner_sub_right, real_inner_self_eq_norm_sq]
    ring
  have hcauchy : inner ℝ grad error ≤ ‖grad‖ * ‖error‖ :=
    real_inner_le_norm _ _
  have hyoung : inner ℝ grad error ≤
      (1 / 2 : ℝ) * ‖grad‖ ^ 2 + (1 / 2 : ℝ) * ‖error‖ ^ 2 := by
    nlinarith [sq_nonneg (‖grad‖ - ‖error‖), norm_nonneg grad, norm_nonneg error]
  have hdecomp : direction = grad - error := by
    dsimp [error]
    abel
  have hnorm_le : ‖direction‖ ≤ ‖grad‖ + ‖error‖ := by
    rw [hdecomp]
    exact norm_sub_le _ _
  have hnorm_sq : ‖direction‖ ^ 2 ≤
      2 * ‖grad‖ ^ 2 + 2 * ‖error‖ ^ 2 := by
    have hnorm_nonneg : 0 ≤ ‖direction‖ := norm_nonneg _
    have hsq := (sq_le_sq₀ hnorm_nonneg (by positivity)).2 hnorm_le
    nlinarith [sq_nonneg (‖grad‖ - ‖error‖)]
  have hyoung' := mul_le_mul_of_nonneg_left hyoung hγ.le
  have hnorm_sq' := mul_le_mul_of_nonneg_left hnorm_sq
    (show 0 ≤ L * γ ^ 2 / 2 by positivity)
  rw [hid] at hsmooth
  dsimp [error] at *
  have hcoef : L * γ ^ 2 ≤ γ / 24 := by
    have hmul := mul_le_mul_of_nonneg_right hγL hγ.le
    nlinarith
  have hcoefGrad := mul_le_mul_of_nonneg_right hcoef (sq_nonneg ‖grad‖)
  have hcoefError := mul_le_mul_of_nonneg_right hcoef (sq_nonneg ‖grad - direction‖)
  nlinarith

set_option maxHeartbeats 800000 in
/--
Squared-norm form of the estimator decomposition. The two exact Young
coefficients are displayed instead of being hidden in an unspecified `C`.
-/
theorem estimator_error_sq_decomposition
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (grad direction observation : ℕ → E) (β : ℝ)
    (hβ : 0 < β) (hβle : β ≤ 1)
    (hupdate : ∀ r, direction (r + 2) =
      (1 - β) • direction (r + 1) + β • observation (r + 1)) (r : ℕ) :
    ‖grad (r + 1) - direction (r + 2)‖ ^ 2 ≤
      (1 + β / 2) * (1 - β) ^ 2 * ‖grad r - direction (r + 1)‖ ^ 2 +
        2 * (1 + 2 / β) * (1 - β) ^ 2 * ‖grad (r + 1) - grad r‖ ^ 2 +
        2 * (1 + 2 / β) * β ^ 2 * ‖grad (r + 1) - observation (r + 1)‖ ^ 2 := by
  let previousError := grad r - direction (r + 1)
  let gradientChange := grad (r + 1) - grad r
  let observationError := grad (r + 1) - observation (r + 1)
  let oldPart := (1 - β) • previousError
  let newPart := (1 - β) • gradientChange + β • observationError
  have hdecomp : grad (r + 1) - direction (r + 2) = oldPart + newPart := by
    dsimp [oldPart, newPart, previousError, gradientChange, observationError]
    rw [hupdate r]
    module
  rw [hdecomp]
  have hweighted := norm_add_sq_le_weighted oldPart newPart (β / 2) (by positivity)
  have hpair : ‖newPart‖ ^ 2 ≤
      2 * ((1 - β) ^ 2 * ‖gradientChange‖ ^ 2) +
        2 * (β ^ 2 * ‖observationError‖ ^ 2) := by
    dsimp [newPart]
    calc
      ‖(1 - β) • gradientChange + β • observationError‖ ^ 2 ≤
          2 * ‖(1 - β) • gradientChange‖ ^ 2 +
            2 * ‖β • observationError‖ ^ 2 := norm_add_sq_le_two _ _
      _ = 2 * ((1 - β) ^ 2 * ‖gradientChange‖ ^ 2) +
          2 * (β ^ 2 * ‖observationError‖ ^ 2) := by
        rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
          abs_of_nonneg hβ.le, abs_of_nonneg (sub_nonneg.mpr hβle)]
        ring
  have hpair' := mul_le_mul_of_nonneg_left hpair
    (show 0 ≤ 1 + (β / 2)⁻¹ by positivity)
  have hold : ‖oldPart‖ ^ 2 = (1 - β) ^ 2 * ‖previousError‖ ^ 2 := by
    dsimp [oldPart]
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (sub_nonneg.mpr hβle)]
    ring
  have hyoungWeight : 1 + (β / 2)⁻¹ = 1 + 2 / β := by
    field_simp
  calc
    ‖oldPart + newPart‖ ^ 2 ≤
        (1 + β / 2) * ‖oldPart‖ ^ 2 + (1 + (β / 2)⁻¹) * ‖newPart‖ ^ 2 := hweighted
    _ ≤ (1 + β / 2) * ‖oldPart‖ ^ 2 +
        (1 + (β / 2)⁻¹) *
          (2 * ((1 - β) ^ 2 * ‖gradientChange‖ ^ 2) +
            2 * (β ^ 2 * ‖observationError‖ ^ 2)) := add_le_add (le_refl _) hpair'
    _ = (1 + β / 2) * (1 - β) ^ 2 * ‖grad r - direction (r + 1)‖ ^ 2 +
        2 * (1 + 2 / β) * (1 - β) ^ 2 * ‖grad (r + 1) - grad r‖ ^ 2 +
        2 * (1 + 2 / β) * β ^ 2 * ‖grad (r + 1) - observation (r + 1)‖ ^ 2 := by
      rw [hold, hyoungWeight]
      dsimp [previousError, gradientChange, observationError]
      ring

/--
The previous-error terms are absorbed into an exact contraction factor for
the standalone estimator recursion. All polynomial estimates are checked.
-/
theorem estimator_contraction_le (β L γ : ℝ)
    (hβ : 0 < β) (hβle : β ≤ 1) (hL : 0 ≤ L) (hγ : 0 ≤ γ)
    (hγL : γ * L ≤ β / 6) :
    (1 + β / 2) * (1 - β) ^ 2 +
      4 * L ^ 2 * γ ^ 2 * (1 + 2 / β) * (1 - β) ^ 2 ≤ 1 - 8 * β / 9 := by
  have hq : 0 ≤ (1 - β) ^ 2 := sq_nonneg _
  have hLγ : 0 ≤ L * γ := mul_nonneg hL hγ
  have hβ6 : 0 ≤ β / 6 := by positivity
  have hsquare : (L * γ) ^ 2 ≤ (β / 6) ^ 2 := by
    apply (sq_le_sq₀ hLγ hβ6).2
    nlinarith
  have hsquare' : L ^ 2 * γ ^ 2 ≤ β ^ 2 / 36 := by
    nlinarith
  have hfactor := mul_le_mul_of_nonneg_right hsquare'
    (show 0 ≤ 4 * (1 + 2 / β) by positivity)
  have hfactor_eq : β ^ 2 / 36 * (4 * (1 + 2 / β)) = β ^ 2 / 9 + 2 * β / 9 := by
    field_simp
    ring
  rw [hfactor_eq] at hfactor
  have hcontribution := mul_le_mul_of_nonneg_right hfactor hq
  have hcubic : β ^ 3 ≤ β ^ 2 := by
    have hmul := mul_le_mul_of_nonneg_right hβle (sq_nonneg β)
    nlinarith
  have hbracket : 0 ≤ 7 + 6 * β - 9 * β ^ 2 - 2 * β ^ 3 := by
    have hfactorization : 0 ≤ (1 - β) * (11 * β + 7) :=
      mul_nonneg (sub_nonneg.mpr hβle) (by positivity)
    nlinarith
  have hpoly : 0 ≤ β * (7 + 6 * β - 9 * β ^ 2 - 2 * β ^ 3) :=
    mul_nonneg hβ.le hbracket
  nlinarith

set_option maxHeartbeats 800000 in
/--
Estimator-error recursion with explicit Young constants. The observation-error
bound is an input because its stochastic and local-trajectory estimates are
outside this algebraic theorem. No removal of heterogeneity is asserted here;
in the revised manuscript, the corresponding drift–heterogeneity contribution
remains visible as `D_R * B_χ`.
-/
theorem estimator_error_sq_recursion
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (grad model direction observation : ℕ → E) (residual : ℕ → ℝ) (β L γ : ℝ)
    (hβ : 0 < β) (hβle : β ≤ 1) (hL : 0 ≤ L) (hγ : 0 ≤ γ)
    (hγL : γ * L ≤ β / 6)
    (hupdate : ∀ r, direction (r + 2) =
      (1 - β) • direction (r + 1) + β • observation (r + 1))
    (hsmooth : ∀ r, ‖grad (r + 1) - grad r‖ ≤ L * ‖model (r + 1) - model r‖)
    (hmodel : ∀ r, model (r + 1) = model r - γ • direction (r + 1))
    (hobservation : ∀ r,
      ‖grad (r + 1) - observation (r + 1)‖ ^ 2 ≤ residual r) (r : ℕ) :
    ‖grad (r + 1) - direction (r + 2)‖ ^ 2 ≤
      (1 - 8 * β / 9) * ‖grad r - direction (r + 1)‖ ^ 2 +
        4 * L ^ 2 * γ ^ 2 * (1 + 2 / β) * (1 - β) ^ 2 * ‖grad r‖ ^ 2 +
        2 * (1 + 2 / β) * β ^ 2 * residual r := by
  let a := 2 * (1 + 2 / β) * (1 - β) ^ 2
  let b := 2 * (1 + 2 / β) * β ^ 2
  let c := L ^ 2 * γ ^ 2
  have ha : 0 ≤ a := by dsimp [a]; positivity
  have hb : 0 ≤ b := by dsimp [b]; positivity
  have hc : 0 ≤ c := by dsimp [c]; positivity
  have hchange := successive_gradient_sq_bound grad model direction L γ r hL hγ
    (hsmooth r) (hmodel r)
  have hdirection := direction_norm_sq_le (grad r) (direction (r + 1))
  have hchange' : a * ‖grad (r + 1) - grad r‖ ^ 2 ≤
      a * (2 * c * ‖grad r‖ ^ 2 +
        2 * c * ‖grad r - direction (r + 1)‖ ^ 2) := by
    apply mul_le_mul_of_nonneg_left _ ha
    calc
      ‖grad (r + 1) - grad r‖ ^ 2 ≤ c * ‖direction (r + 1)‖ ^ 2 := hchange
      _ ≤ c * (2 * ‖grad r‖ ^ 2 + 2 * ‖grad r - direction (r + 1)‖ ^ 2) :=
        mul_le_mul_of_nonneg_left hdirection hc
      _ = 2 * c * ‖grad r‖ ^ 2 +
          2 * c * ‖grad r - direction (r + 1)‖ ^ 2 := by ring
  have hobservation' := mul_le_mul_of_nonneg_left (hobservation r) hb
  have hdecomp := estimator_error_sq_decomposition grad direction observation β
    hβ hβle hupdate r
  have hcontraction : (1 + β / 2) * (1 - β) ^ 2 + 2 * a * c ≤ 1 - 8 * β / 9 := by
    have habsorb := estimator_contraction_le β L γ hβ hβle hL hγ hγL
    dsimp [a, c]
    nlinarith
  calc
    ‖grad (r + 1) - direction (r + 2)‖ ^ 2 ≤
        (1 + β / 2) * (1 - β) ^ 2 * ‖grad r - direction (r + 1)‖ ^ 2 +
          2 * (1 + 2 / β) * (1 - β) ^ 2 * ‖grad (r + 1) - grad r‖ ^ 2 +
          2 * (1 + 2 / β) * β ^ 2 * ‖grad (r + 1) - observation (r + 1)‖ ^ 2 :=
      hdecomp
    _ ≤ (1 + β / 2) * (1 - β) ^ 2 * ‖grad r - direction (r + 1)‖ ^ 2 +
          a * (2 * c * ‖grad r‖ ^ 2 +
            2 * c * ‖grad r - direction (r + 1)‖ ^ 2) + b * residual r := by
      exact add_le_add (add_le_add (le_refl _) hchange') hobservation'
    _ = ((1 + β / 2) * (1 - β) ^ 2 + 2 * a * c) *
          ‖grad r - direction (r + 1)‖ ^ 2 +
        2 * a * c * ‖grad r‖ ^ 2 + b * residual r := by ring
    _ ≤ (1 - 8 * β / 9) * ‖grad r - direction (r + 1)‖ ^ 2 +
        2 * a * c * ‖grad r‖ ^ 2 + b * residual r := by
      exact add_le_add
        (add_le_add (mul_le_mul_of_nonneg_right hcontraction (sq_nonneg _)) (le_refl _))
        (le_refl _)
    _ = (1 - 8 * β / 9) * ‖grad r - direction (r + 1)‖ ^ 2 +
        4 * L ^ 2 * γ ^ 2 * (1 + 2 / β) * (1 - β) ^ 2 * ‖grad r‖ ^ 2 +
        2 * (1 + 2 / β) * β ^ 2 * residual r := by
      dsimp [a, b, c]
      ring

/-- Reindex a finite sum over successor terms. -/
theorem sum_succ_eq_sum_add_last_sub_initial (value : ℕ → ℝ) (R : ℕ) :
    (∑ r ∈ range R, value (r + 1)) =
      (∑ r ∈ range R, value r) + value R - value 0 := by
  induction R with
  | zero => simp
  | succ R ih =>
      rw [sum_range_succ, ih, sum_range_succ]
      ring

/-- Sum a contraction recursion without leaving any unproved placeholder. -/
theorem contracted_error_sum_bound
    (error residual : ℕ → ℝ) (contraction : ℝ) (R : ℕ)
    (herror : ∀ r, 0 ≤ error r)
    (_hresidual : ∀ r, 0 ≤ residual r)
    (hcontraction : 0 < 1 - contraction)
    (hrec : ∀ r, error (r + 1) ≤ contraction * error r + residual r) :
    (∑ r ∈ range R, error r) ≤
      (error 0 + ∑ r ∈ range R, residual r) / (1 - contraction) := by
  have hsum := sum_le_sum (s := range R) (fun r _ => hrec r)
  have hsum' : (∑ r ∈ range R, error (r + 1)) ≤
      contraction * (∑ r ∈ range R, error r) +
        ∑ r ∈ range R, residual r := by
    calc
      (∑ r ∈ range R, error (r + 1)) ≤
          ∑ r ∈ range R, (contraction * error r + residual r) := hsum
      _ = contraction * (∑ r ∈ range R, error r) +
          ∑ r ∈ range R, residual r := by
          rw [sum_add_distrib, ← mul_sum]
  rw [sum_succ_eq_sum_add_last_sub_initial] at hsum'
  have hlast : 0 ≤ error R := herror R
  have hmain : (1 - contraction) * (∑ r ∈ range R, error r) ≤
      error 0 + ∑ r ∈ range R, residual r := by
    nlinarith
  exact (le_div_iff₀ hcontraction).2 (by nlinarith)

/-- Telescoped descent and estimator recursion before constant absorption. -/
theorem descent_and_estimator_before_absorption
    (objective energy error residual : ℕ → ℝ) (fstar a b contraction : ℝ)
    (R : ℕ)
    (herror : ∀ r, 0 ≤ error r)
    (hresidual : ∀ r, 0 ≤ residual r)
    (hb : 0 ≤ b) (hcontraction : 0 < 1 - contraction)
    (hdescent : ∀ r, objective (r + 1) ≤
      objective r - a * energy r + b * error r)
    (hrec : ∀ r, error (r + 1) ≤ contraction * error r + residual r)
    (hfstar : ∀ r, fstar ≤ objective r) :
    a * (∑ r ∈ range R, energy r) ≤
      objective 0 - fstar +
        (b / (1 - contraction)) *
          (error 0 + ∑ r ∈ range R, residual r) := by
  have hdescsum := sum_le_sum (s := range R) (fun r _ => hdescent r)
  have hdescsum' : (∑ r ∈ range R, objective (r + 1)) ≤
      (∑ r ∈ range R, objective r) -
        a * (∑ r ∈ range R, energy r) +
        b * (∑ r ∈ range R, error r) := by
    calc
      (∑ r ∈ range R, objective (r + 1)) ≤
          ∑ r ∈ range R, (objective r - a * energy r + b * error r) := hdescsum
      _ = (∑ r ∈ range R, objective r) -
          a * (∑ r ∈ range R, energy r) +
          b * (∑ r ∈ range R, error r) := by
          rw [sum_add_distrib, sum_sub_distrib, ← mul_sum, ← mul_sum]
  rw [sum_succ_eq_sum_add_last_sub_initial] at hdescsum'
  have hesum := contracted_error_sum_bound error residual contraction R
    herror hresidual hcontraction hrec
  have hfR : fstar ≤ objective R := hfstar R
  have hesum' := mul_le_mul_of_nonneg_left hesum hb
  have hdiv : b * ((error 0 + ∑ r ∈ range R, residual r) / (1 - contraction)) =
      (b / (1 - contraction)) * (error 0 + ∑ r ∈ range R, residual r) := by
    ring
  rw [hdiv] at hesum'
  calc
    a * (∑ r ∈ range R, energy r) ≤ objective 0 - objective R +
        b * (∑ r ∈ range R, error r) := by linarith
    _ ≤ objective 0 - fstar + b * (∑ r ∈ range R, error r) := by linarith
    _ ≤ objective 0 - fstar +
        (b / (1 - contraction)) *
          (error 0 + ∑ r ∈ range R, residual r) := by linarith

/--
Generic FedPAC-shaped telescoping after a constant-absorption step.

`residual = gradientCoefficient * energy + otherResidual` isolates the only
term that has to be absorbed into the descent coefficient. The hypothesis
`habsorb` is an explicit sufficient small-parameter condition. This standalone
recursion is distinct from the revised Lemma C.1/Theorem C.2 calculation.
-/
theorem fedpac_telescoped_bound
    (objective energy error otherResidual : ℕ → ℝ)
    (fstar γ β gradientCoefficient : ℝ) (R : ℕ)
    (hγ : 0 < γ) (hβ : 0 < β) (_hβle : β ≤ 1)
    (henergy : ∀ r, 0 ≤ energy r)
    (herror : ∀ r, 0 ≤ error r)
    (hother : ∀ r, 0 ≤ otherResidual r)
    (hgradientCoefficient : 0 ≤ gradientCoefficient)
    (hdescent : ∀ r, objective (r + 1) ≤ objective r -
      (11 * γ / 24) * energy r + (13 * γ / 24) * error r)
    (hrec : ∀ r, error (r + 1) ≤ (1 - 8 * β / 9) * error r +
      gradientCoefficient * energy r + otherResidual r)
    (habsorb :
      (13 * γ / 24) / (8 * β / 9) * gradientCoefficient ≤ 11 * γ / 48)
    (hfstar : ∀ r, fstar ≤ objective r) :
    (11 * γ / 48) * (∑ r ∈ range R, energy r) ≤
      objective 0 - fstar +
        ((13 * γ / 24) / (8 * β / 9)) *
          (error 0 + ∑ r ∈ range R, otherResidual r) := by
  let residual := fun r => gradientCoefficient * energy r + otherResidual r
  have hcontraction : 0 < 1 - (1 - 8 * β / 9) := by
    nlinarith
  have hresidual : ∀ r, 0 ≤ residual r := by
    intro r
    exact add_nonneg (mul_nonneg hgradientCoefficient (henergy r)) (hother r)
  have hrec' : ∀ r, error (r + 1) ≤ (1 - 8 * β / 9) * error r + residual r := by
    intro r
    simpa only [residual, add_assoc] using hrec r
  have hbase := descent_and_estimator_before_absorption
    objective energy error residual fstar (11 * γ / 24) (13 * γ / 24)
      (1 - 8 * β / 9) R herror hresidual (by positivity) hcontraction
      hdescent hrec' hfstar
  have hresidual_sum : (∑ r ∈ range R, residual r) =
      gradientCoefficient * (∑ r ∈ range R, energy r) +
        ∑ r ∈ range R, otherResidual r := by
    simp only [residual, sum_add_distrib, ← mul_sum]
  rw [hresidual_sum] at hbase
  have hcontraction_eq : 1 - (1 - 8 * β / 9) = 8 * β / 9 := by ring
  rw [hcontraction_eq] at hbase
  have hcoeff : 0 ≤ (13 * γ / 24) / (8 * β / 9) := by positivity
  have hnonnegResidual : 0 ≤ error 0 + ∑ r ∈ range R, otherResidual r :=
    add_nonneg (herror 0) (sum_nonneg fun r _ => hother r)
  have henergySum : 0 ≤ ∑ r ∈ range R, energy r :=
    sum_nonneg fun r _ => henergy r
  have habsorb' := mul_le_mul_of_nonneg_right habsorb henergySum
  nlinarith

/-- Average form of the FedPAC telescoped bound, with explicit constants. -/
theorem fedpac_average_gradient_bound
    (objective energy error otherResidual : ℕ → ℝ)
    (fstar γ β gradientCoefficient : ℝ) (R : ℕ)
    (hR : 0 < R) (hγ : 0 < γ) (hβ : 0 < β) (_hβle : β ≤ 1)
    (henergy : ∀ r, 0 ≤ energy r)
    (herror : ∀ r, 0 ≤ error r)
    (hother : ∀ r, 0 ≤ otherResidual r)
    (hgradientCoefficient : 0 ≤ gradientCoefficient)
    (hdescent : ∀ r, objective (r + 1) ≤ objective r -
      (11 * γ / 24) * energy r + (13 * γ / 24) * error r)
    (hrec : ∀ r, error (r + 1) ≤ (1 - 8 * β / 9) * error r +
      gradientCoefficient * energy r + otherResidual r)
    (habsorb :
      (13 * γ / 24) / (8 * β / 9) * gradientCoefficient ≤ 11 * γ / 48)
    (hfstar : ∀ r, fstar ≤ objective r) :
    (∑ r ∈ range R, energy r) / (R : ℝ) ≤
      48 * (objective 0 - fstar) / (11 * γ * (R : ℝ)) +
      117 * (error 0 + ∑ r ∈ range R, otherResidual r) /
        (44 * β * (R : ℝ)) := by
  have hbound := fedpac_telescoped_bound objective energy error otherResidual
    fstar γ β gradientCoefficient R hγ hβ _hβle henergy herror hother
      hgradientCoefficient hdescent hrec habsorb hfstar
  have hRreal : (0 : ℝ) < R := by exact_mod_cast hR
  have hmain : (∑ r ∈ range R, energy r) ≤
      (48 / (11 * γ)) * (objective 0 - fstar) +
      (117 / (44 * β)) * (error 0 + ∑ r ∈ range R, otherResidual r) := by
    have hscaled := mul_le_mul_of_nonneg_left hbound
      (show 0 ≤ 48 / (11 * γ) by positivity)
    calc
      (∑ r ∈ range R, energy r) =
          (48 / (11 * γ)) * ((11 * γ / 48) * (∑ r ∈ range R, energy r)) := by
            field_simp
      _ ≤ (48 / (11 * γ)) * (objective 0 - fstar +
            ((13 * γ / 24) / (8 * β / 9)) *
              (error 0 + ∑ r ∈ range R, otherResidual r)) := hscaled
      _ = (48 / (11 * γ)) * (objective 0 - fstar) +
          (117 / (44 * β)) * (error 0 + ∑ r ∈ range R, otherResidual r) := by
          field_simp
          ring
  calc
    (∑ r ∈ range R, energy r) / (R : ℝ) ≤
        ((48 / (11 * γ)) * (objective 0 - fstar) +
          (117 / (44 * β)) * (error 0 + ∑ r ∈ range R, otherResidual r)) /
            (R : ℝ) := div_le_div_of_nonneg_right hmain hRreal.le
    _ = 48 * (objective 0 - fstar) / (11 * γ * (R : ℝ)) +
        117 * (error 0 + ∑ r ∈ range R, otherResidual r) /
          (44 * β * (R : ℝ)) := by
        field_simp

/--
The averaged standalone estimator bound with stochastic noise, local trajectory
drift, and geometry drift displayed separately. The successor indexing of the
trajectory and drift sequences is retained explicitly.
-/
theorem fedpac_average_gradient_with_noise_and_drift
    (objective energy error trajectory drift : ℕ → ℝ)
    (fstar γ β gradientCoefficient noise localCoeff driftCoeff : ℝ) (R : ℕ)
    (hR : 0 < R) (hγ : 0 < γ) (hβ : 0 < β) (hβle : β ≤ 1)
    (henergy : ∀ r, 0 ≤ energy r)
    (herror : ∀ r, 0 ≤ error r)
    (htrajectory : ∀ r, 0 ≤ trajectory r)
    (hdrift : ∀ r, 0 ≤ drift r)
    (hgradientCoefficient : 0 ≤ gradientCoefficient)
    (hnoise : 0 ≤ noise) (hlocalCoeff : 0 ≤ localCoeff)
    (hdriftCoeff : 0 ≤ driftCoeff)
    (hdescent : ∀ r, objective (r + 1) ≤ objective r -
      (11 * γ / 24) * energy r + (13 * γ / 24) * error r)
    (hrec : ∀ r, error (r + 1) ≤ (1 - 8 * β / 9) * error r +
      gradientCoefficient * energy r +
        (noise + localCoeff * trajectory (r + 1) + driftCoeff * drift (r + 1)))
    (habsorb :
      (13 * γ / 24) / (8 * β / 9) * gradientCoefficient ≤ 11 * γ / 48)
    (hfstar : ∀ r, fstar ≤ objective r) :
    (∑ r ∈ range R, energy r) / (R : ℝ) ≤
      48 * (objective 0 - fstar) / (11 * γ * (R : ℝ)) +
      (117 / (44 * β * (R : ℝ))) *
        (error 0 + (R : ℝ) * noise +
          localCoeff * (∑ r ∈ range R, trajectory (r + 1)) +
          driftCoeff * (∑ r ∈ range R, drift (r + 1))) := by
  let otherResidual := fun r =>
    noise + localCoeff * trajectory (r + 1) + driftCoeff * drift (r + 1)
  have hother : ∀ r, 0 ≤ otherResidual r := by
    intro r
    exact add_nonneg
      (add_nonneg hnoise (mul_nonneg hlocalCoeff (htrajectory (r + 1))))
      (mul_nonneg hdriftCoeff (hdrift (r + 1)))
  have hrec' : ∀ r, error (r + 1) ≤ (1 - 8 * β / 9) * error r +
      gradientCoefficient * energy r + otherResidual r := by
    intro r
    exact hrec r
  have hbound := fedpac_average_gradient_bound objective energy error otherResidual
    fstar γ β gradientCoefficient R hR hγ hβ hβle henergy herror hother
      hgradientCoefficient hdescent hrec' habsorb hfstar
  have hsumOther : (∑ r ∈ range R, otherResidual r) =
      (R : ℝ) * noise + localCoeff * (∑ r ∈ range R, trajectory (r + 1)) +
        driftCoeff * (∑ r ∈ range R, drift (r + 1)) := by
    simp only [otherResidual, sum_add_distrib, sum_const, card_range,
      nsmul_eq_mul, ← mul_sum]
  rw [hsumOther] at hbound
  convert hbound using 1
  ring

/--
Generic parameter balancing for a stochastic residual. Here `noise` can play
the role of a gradient-noise variance and `SK` the product of the client and
local-step counts. The cap-active branch contributes `L * Delta / R`.

This is not revised Corollary C.4, which instead supplies a sufficient
operator-stability condition for vanishing drift.
-/
theorem fedpac_stochastic_parameter_balance
    {L Delta noise SK R : ℝ}
    (hL : 0 < L) (hDelta : 0 < Delta) (hnoise : 0 < noise)
    (hSK : 0 < SK) (hR : 0 < R) :
    ∃ β : ℝ, 0 < β ∧ β ≤ 1 ∧
      L * Delta / (β * R) + β * noise / SK ≤
        2 * L * Delta / R + 2 * √(L * Delta * noise / (SK * R)) := by
  have hA : 0 < L * Delta / R := by positivity
  have hB : 0 < noise / SK := by positivity
  obtain ⟨β, hβ, hβle, hbalance⟩ :=
    FedSOA.capped_stepsize_balance hA hB (show (0 : ℝ) < 1 by norm_num)
  refine ⟨β, hβ, hβle, ?_⟩
  calc
    L * Delta / (β * R) + β * noise / SK =
        (L * Delta / R) / β + (noise / SK) * β := by ring
    _ ≤ 2 * (L * Delta / R) / 1 + 2 * √((L * Delta / R) * (noise / SK)) :=
      hbalance
    _ = 2 * L * Delta / R + 2 * √(L * Delta * noise / (SK * R)) := by
      have hid : (L * Delta / R) * (noise / SK) = L * Delta * noise / (SK * R) := by
        field_simp
      rw [hid]
      ring

end FedPAC
