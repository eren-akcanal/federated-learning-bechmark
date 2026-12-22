module
public import Mathlib

public section

/-!
# FedSOA convergence lemmas

This file isolates reusable algebraic and numerical parts of a FedSOA
convergence argument. In particular, no probabilistic estimate is hidden in
the statements: the aggregate error and aggregate update estimates needed
after the deterministic descent step are hypotheses of
`one_round_recursion_with_error_estimates`.

The local-model term in `local_direction_decomposition` is the term retained
by revised Lemma A.9. A second formulation combines stochastic error and local
trajectory error into one vector. The generic recursions and balancing lemmas
near the end of this file predate the revised manuscript: they are valid
standalone results, but are not a formalization of revised Theorem B.1 or
Corollary B.2, whose local-error and drift terms have different stepsize
powers.
-/

open scoped BigOperators InnerProductSpace

namespace FedSOA

variable {V : Type _}

/-- The exact local direction decomposition.  The fourth summand on the right
is the local-model drift

`P_ref (∇f_i (x_i^{r,k})) - P_ref (∇f_i (x^r))`.

The five arguments are, respectively, the actual preconditioned stochastic
direction, the reference-preconditioned global gradient, the
reference-preconditioned local gradient at the server state, the
reference-preconditioned local gradient at the local state, and the
reference-preconditioned stochastic gradient.  The final geometry-drift
summand is `actual - preconditionedStochastic`.

All operations take place in an arbitrary additive commutative group, so no
linearity or symmetry of the preconditioner is needed. -/
theorem local_direction_decomposition [AddCommGroup V]
    (actual preconditionedGradient localGradientAtServer localGradientAtClient
      preconditionedStochastic : V) :
    actual =
      preconditionedGradient +
        (localGradientAtServer - preconditionedGradient) +
        (preconditionedStochastic - localGradientAtClient) +
        (localGradientAtClient - localGradientAtServer) +
        (actual - preconditionedStochastic) := by
  abel

/-- The same decomposition when stochastic error and local-model drift are
combined. This is the four-term identity with the combined second error term
made explicit. -/
theorem local_direction_decomposition_combined [AddCommGroup V]
    (actual preconditionedGradient localGradient preconditionedStochastic : V) :
    actual =
      preconditionedGradient +
        (localGradient - preconditionedGradient) +
        (preconditionedStochastic - localGradient) +
        (actual - preconditionedStochastic) := by
  abel

/-- Young's inequality with the exact constants used in the FedSOA descent
proof.  The parameter of the square completion is `K * μ`; this produces
`K * μ / 4` and `1 / (K * μ)`, without silently changing either constant. -/
theorem scaled_neg_inner_le_young [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    (gradient error : V) {η K μ : ℝ}
    (hη : 0 ≤ η) (hK : 0 < K) (hμ : 0 < μ) :
    -η * ⟪gradient, error⟫_ℝ ≤
      η * K * μ / 4 * ‖gradient‖ ^ 2 +
        η / (K * μ) * ‖error‖ ^ 2 := by
  have hm : 0 < K * μ := mul_pos hK hμ
  have hcauchy : -⟪gradient, error⟫_ℝ ≤ ‖gradient‖ * ‖error‖ := by
    have h := neg_le_of_abs_le (abs_real_inner_le_norm gradient error)
    linarith
  have hsquare := sq_nonneg ((K * μ / 2) * ‖gradient‖ - ‖error‖)
  have hyoung : ‖gradient‖ * ‖error‖ ≤
      K * μ / 4 * ‖gradient‖ ^ 2 + (K * μ)⁻¹ * ‖error‖ ^ 2 := by
    apply (mul_le_mul_iff_left₀ hm).mp
    have hscaled : K * μ * (‖gradient‖ * ‖error‖) ≤
        (K * μ) ^ 2 / 4 * ‖gradient‖ ^ 2 + ‖error‖ ^ 2 := by
      nlinarith
    calc
      (‖gradient‖ * ‖error‖) * (K * μ) =
          K * μ * (‖gradient‖ * ‖error‖) := by ring
      _ ≤ (K * μ) ^ 2 / 4 * ‖gradient‖ ^ 2 + ‖error‖ ^ 2 := hscaled
      _ = K * μ *
          (K * μ / 4 * ‖gradient‖ ^ 2 + (K * μ)⁻¹ * ‖error‖ ^ 2) := by
            field_simp
      _ = (K * μ / 4 * ‖gradient‖ ^ 2 + (K * μ)⁻¹ * ‖error‖ ^ 2) *
          (K * μ) := by ring
  calc
    -η * ⟪gradient, error⟫_ℝ = η * (-⟪gradient, error⟫_ℝ) := by ring
    _ ≤ η * (‖gradient‖ * ‖error‖) := mul_le_mul_of_nonneg_left hcauchy hη
    _ ≤ η * (K * μ / 4 * ‖gradient‖ ^ 2 +
        (K * μ)⁻¹ * ‖error‖ ^ 2) := mul_le_mul_of_nonneg_left hyoung hη
    _ = η * K * μ / 4 * ‖gradient‖ ^ 2 +
        η / (K * μ) * ‖error‖ ^ 2 := by ring

/-- Deterministic one-round nonconvex descent.  `hquadratic` is the explicitly
assumed quadratic upper bound (a consequence of smoothness in applications),
and `hcoercive` is preconditioner coercivity.  The conclusion retains both the
quadratic update term and the error term; no norm estimate is presupposed. -/
theorem one_round_descent [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    (objective : V → ℝ) (x next gradient preconditioned error update : V)
    {f : ℝ} {η L K μ : ℝ}
    (hη : 0 ≤ η) (hK : 0 < K) (hμ : 0 < μ)
    (hstep : next = x - η • update)
    (hquadratic : objective next ≤
      f + ⟪gradient, next - x⟫_ℝ + L / 2 * ‖next - x‖ ^ 2)
    (hdecomposition : update = K • preconditioned + error)
    (hcoercive : μ * ‖gradient‖ ^ 2 ≤ ⟪gradient, preconditioned⟫_ℝ) :
    objective next ≤
      f - 3 * η * K * μ / 4 * ‖gradient‖ ^ 2 +
        η / (K * μ) * ‖error‖ ^ 2 + L * η ^ 2 / 2 * ‖update‖ ^ 2 := by
  have hdiff : next - x = -η • update := by
    rw [hstep]
    module
  have hyoung := scaled_neg_inner_le_young gradient error hη hK hμ
  have hcoercive' : η * K * (μ * ‖gradient‖ ^ 2) ≤
      η * K * ⟪gradient, preconditioned⟫_ℝ := by
    exact mul_le_mul_of_nonneg_left hcoercive (mul_nonneg hη hK.le)
  calc
    objective next ≤ f + ⟪gradient, next - x⟫_ℝ +
        L / 2 * ‖next - x‖ ^ 2 := hquadratic
    _ = f - η * (K * ⟪gradient, preconditioned⟫_ℝ +
          ⟪gradient, error⟫_ℝ) +
        L * η ^ 2 / 2 * ‖update‖ ^ 2 := by
      rw [hdiff, hdecomposition]
      simp only [inner_smul_right, inner_add_right, norm_neg, norm_smul,
        Real.norm_eq_abs, abs_of_nonneg hη, mul_pow]
      ring
    _ ≤ f - 3 * η * K * μ / 4 * ‖gradient‖ ^ 2 +
          η / (K * μ) * ‖error‖ ^ 2 +
          L * η ^ 2 / 2 * ‖update‖ ^ 2 := by
      nlinarith

/-- One-round descent after inserting two aggregate estimates.

`herrorEstimate` packages stochastic, heterogeneity, local-trajectory and
preconditioner-drift estimates. Revised Lemmas A.9 and A.11 supply such
estimates at the probabilistic level. They remain hypotheses here because this
module proves only the deterministic algebra, not the measure-theoretic
sampling and martingale arguments. `hupdateEstimate` is the corresponding
aggregate second-moment estimate. -/
theorem one_round_recursion_with_error_estimates
    [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    (objective : V → ℝ) (x next gradient preconditioned error update : V)
    {f η L K μ M errorBound : ℝ}
    (hη : 0 ≤ η) (hL : 0 ≤ L) (hK : 0 < K) (hμ : 0 < μ)
    (hstep : next = x - η • update)
    (hquadratic : objective next ≤
      f + ⟪gradient, next - x⟫_ℝ + L / 2 * ‖next - x‖ ^ 2)
    (hdecomposition : update = K • preconditioned + error)
    (hcoercive : μ * ‖gradient‖ ^ 2 ≤ ⟪gradient, preconditioned⟫_ℝ)
    (herrorEstimate : ‖error‖ ^ 2 ≤ errorBound)
    (hupdateEstimate : ‖update‖ ^ 2 ≤
      2 * K ^ 2 * M ^ 2 * ‖gradient‖ ^ 2 + 2 * errorBound) :
    objective next ≤
      f - η * K * (3 * μ / 4 - L * η * K * M ^ 2) * ‖gradient‖ ^ 2 +
        (η / (K * μ) + L * η ^ 2) * errorBound := by
  have hdescent := one_round_descent objective x next gradient preconditioned
    error update hη hK hμ hstep hquadratic hdecomposition hcoercive
  have herrorCoefficient : 0 ≤ η / (K * μ) := by positivity
  have hupdateCoefficient : 0 ≤ L * η ^ 2 / 2 := by positivity
  have he := mul_le_mul_of_nonneg_left herrorEstimate herrorCoefficient
  have hu := mul_le_mul_of_nonneg_left hupdateEstimate hupdateCoefficient
  nlinarith

/-- Sum a scalar per-round recursion and telescope it.

`G r` represents the expected squared gradient, `noise` the round-independent
noise contribution, and `drift r` the preconditioner drift contribution.  The
coefficients `a` and `b` are arbitrary, with `a > 0`.  No nonnegativity of
`G`, positivity of `b`, or a uniform drift bound is needed for the algebra. -/
theorem average_squared_gradient_of_recursion
    (objective G drift : ℕ → ℝ) (noise fstar : ℝ) {a b : ℝ} (R : ℕ)
    (hR : 0 < R) (ha : 0 < a)
    (hrecursion : ∀ r, objective (r + 1) ≤
      objective r - a * G r + b * (noise + drift r))
    (hlower : fstar ≤ objective R) :
    (∑ r ∈ Finset.range R, G r) / (R : ℝ) ≤
      (objective 0 - fstar) / (a * (R : ℝ)) +
        (b / a) *
          (noise + (∑ r ∈ Finset.range R, drift r) / (R : ℝ)) := by
  have hRreal : 0 < (R : ℝ) := by exact_mod_cast hR
  have htelescopeAll : ∀ n : ℕ,
      a * ∑ r ∈ Finset.range n, G r ≤
        objective 0 - objective n + b * (n : ℝ) * noise +
          b * ∑ r ∈ Finset.range n, drift r := by
    intro n
    induction n with
    | zero => simp
    | succ n ih =>
        rw [Finset.sum_range_succ, Finset.sum_range_succ]
        have hr := hrecursion n
        push_cast
        nlinarith
  have htelescope := htelescopeAll R
  have hscaled : a * ((∑ r ∈ Finset.range R, G r) / (R : ℝ)) ≤
      (objective 0 - objective R) / (R : ℝ) +
        b * (noise + (∑ r ∈ Finset.range R, drift r) / (R : ℝ)) := by
    have hdiv := div_le_div_of_nonneg_right htelescope hRreal.le
    convert hdiv using 1 <;> field_simp; ring_nf
  calc
    (∑ r ∈ Finset.range R, G r) / (R : ℝ) =
        (a * ((∑ r ∈ Finset.range R, G r) / (R : ℝ))) / a := by
          field_simp
    _ ≤ ((objective 0 - objective R) / (R : ℝ) +
          b * (noise + (∑ r ∈ Finset.range R, drift r) / (R : ℝ))) / a :=
      div_le_div_of_nonneg_right hscaled ha.le
    _ ≤ ((objective 0 - fstar) / (R : ℝ) +
          b * (noise + (∑ r ∈ Finset.range R, drift r) / (R : ℝ))) / a := by
      gcongr
    _ = (objective 0 - fstar) / (a * (R : ℝ)) +
          (b / a) *
            (noise + (∑ r ∈ Finset.range R, drift r) / (R : ℝ)) := by
      field_simp

/-- The average-gradient bound obtained from a generic FedSOA-shaped scalar
recursion. The constant `C` and the passage from a one-round bound to this
recursion are explicit hypotheses.

This bundles noise and drift into the same stepsize-dependent contribution.
It is therefore not the separate recurse-and-absorb calculation of revised
Theorem B.1, which also has a quadratic local-error term and a generally
stepsize-independent drift–heterogeneity term. -/
theorem fedsoa_average_squared_gradient
    (objective G drift : ℕ → ℝ) (noise fstar : ℝ)
    {η L K μ C : ℝ} (R : ℕ)
    (hR : 0 < R) (hη : 0 < η) (hK : 0 < K) (hμ : 0 < μ)
    (hrecursion : ∀ r, objective (r + 1) ≤
      objective r - (η * K * μ / 2) * G r +
        C * L * η ^ 2 * K * (noise + drift r))
    (hlower : fstar ≤ objective R) :
    (∑ r ∈ Finset.range R, G r) / (R : ℝ) ≤
      2 * (objective 0 - fstar) / (μ * η * K * (R : ℝ)) +
        (2 * C * L * η / μ) *
          (noise + (∑ r ∈ Finset.range R, drift r) / (R : ℝ)) := by
  have ha : 0 < η * K * μ / 2 := by positivity
  have h := average_squared_gradient_of_recursion objective G drift noise fstar
    (a := η * K * μ / 2) (b := C * L * η ^ 2 * K) R hR ha hrecursion hlower
  convert h using 1
  field_simp

/-- Capped stepsize balancing for `A / η + B * η`, with positive `A` and `B`.
The minimizing uncapped stepsize is `√(A / B)`; the cap-active branch gives the
`2 * A / cap` term and the balance-active branch gives `2 * √(A * B)`. -/
theorem capped_stepsize_balance {A B cap : ℝ}
    (hA : 0 < A) (hB : 0 < B) (hcap : 0 < cap) :
    ∃ η : ℝ, 0 < η ∧ η ≤ cap ∧
      A / η + B * η ≤ 2 * A / cap + 2 * √(A * B) := by
  let η₀ := √(A / B)
  have hratio : 0 < A / B := div_pos hA hB
  have hη₀ : 0 < η₀ := Real.sqrt_pos.2 hratio
  by_cases hsmall : cap ≤ η₀
  · refine ⟨cap, hcap, le_rfl, ?_⟩
    have hsq : cap * cap ≤ η₀ * η₀ := by
      unfold η₀
      exact mul_self_le_mul_self hcap.le hsmall
    have hsqrt : η₀ * η₀ = A / B := by
      dsimp [η₀]
      nlinarith [Real.sq_sqrt hratio.le]
    have hcapSq : cap * cap * B ≤ A := by
      have h := (le_div_iff₀ hB).mp (hsq.trans_eq hsqrt)
      nlinarith
    have hlinear : B * cap ≤ A / cap := by
      apply (le_div_iff₀ hcap).2
      nlinarith
    calc
      A / cap + B * cap ≤ A / cap + A / cap := by
        simpa [add_comm] using add_le_add_right hlinear (A / cap)
      _ = 2 * A / cap := by ring
      _ ≤ 2 * A / cap + 2 * √(A * B) :=
        le_add_of_nonneg_right (by positivity)
  · have hle : η₀ ≤ cap := le_of_not_ge hsmall
    refine ⟨η₀, hη₀, hle, ?_⟩
    have hsqrtA : 0 < √A := Real.sqrt_pos.2 hA
    have hsqrtB : 0 < √B := Real.sqrt_pos.2 hB
    have hη₀' : η₀ = √A / √B := Real.sqrt_div hA.le B
    have hfirst : A / η₀ = √A * √B := by
      rw [hη₀']
      field_simp [ne_of_gt hsqrtA, ne_of_gt hsqrtB]
      nlinarith [Real.sq_sqrt hA.le]
    have hsecond : B * η₀ = √A * √B := by
      rw [hη₀']
      field_simp [ne_of_gt hsqrtA, ne_of_gt hsqrtB]
      nlinarith [Real.sq_sqrt hB.le]
    rw [hfirst, hsecond, Real.sqrt_mul hA.le B]
    have hnonneg : 0 ≤ 2 * A / cap := by positivity
    linarith

/-- A generic capped stepsize balance, with
`A = 2 * Delta / (μ * K * R)` and
`B = (2 * C * L / μ) * noise`, and cap `μ / (4 * L * K * M²)`.
The cap-active term is a constant times `L * Delta / R`.

This is a standalone balancing lemma for a recursion with only a linear
stepsize-dependent residual. It is not the horizon-dependent rate in revised
Corollary B.2, which balances both linear and quadratic residuals and retains
a separate drift–heterogeneity term.

The strict positivity assumptions on `Delta`, `C`, and `noise` put us in the
nontrivial balancing case; degenerate zero-noise or zero-initial-gap cases can
be handled separately and are not silently assigned a reciprocal zero. -/
theorem fedsoa_capped_stepsize_balance
    {Delta L K R μ M C noise : ℝ}
    (hDelta : 0 < Delta) (hL : 0 < L) (hK : 0 < K) (hR : 0 < R)
    (hμ : 0 < μ) (hM : 0 < M) (hC : 0 < C) (hnoise : 0 < noise) :
    ∃ η : ℝ, 0 < η ∧ η ≤ μ / (4 * L * K * M ^ 2) ∧
      2 * Delta / (μ * η * K * R) + (2 * C * L * η / μ) * noise ≤
        16 * M ^ 2 * (L * Delta / (μ ^ 2 * R)) +
          2 * √(4 * C * L * Delta * noise / (μ ^ 2 * K * R)) := by
  have hcap : 0 < μ / (4 * L * K * M ^ 2) := by positivity
  have hA : 0 < 2 * Delta / (μ * K * R) := by positivity
  have hB : 0 < (2 * C * L / μ) * noise := mul_pos (by positivity) hnoise
  obtain ⟨η, hη, hηcap, hbalance⟩ :=
    capped_stepsize_balance hA hB hcap
  refine ⟨η, hη, hηcap, ?_⟩
  calc
    2 * Delta / (μ * η * K * R) + (2 * C * L * η / μ) * noise =
        (2 * Delta / (μ * K * R)) / η +
          ((2 * C * L / μ) * noise) * η := by ring
    _ ≤ 2 * (2 * Delta / (μ * K * R)) / (μ / (4 * L * K * M ^ 2)) +
          2 * √((2 * Delta / (μ * K * R)) * ((2 * C * L / μ) * noise)) :=
      hbalance
    _ = 16 * M ^ 2 * (L * Delta / (μ ^ 2 * R)) +
          2 * √(4 * C * L * Delta * noise / (μ ^ 2 * K * R)) := by
      congr 1
      · field_simp [ne_of_gt hμ, ne_of_gt hL, ne_of_gt hK, ne_of_gt hM,
          ne_of_gt hR]
        ring
      · congr 1
        field_simp [ne_of_gt hμ, ne_of_gt hK, ne_of_gt hR]
        ring_nf

end FedSOA
