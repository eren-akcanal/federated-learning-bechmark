# FedPAC convergence proofs in Lean

This Lake project uses Lean 4 and Mathlib to check deterministic identities, norm inequalities, scalar recursions, telescoping arguments, and parameter-balancing results related to the three proof documents in `../mds/`.

The revised manuscript's complete measure-theoretic arguments are not packaged as single Lean theorems. In particular, revised Theorems B.1 and C.2 and their corollaries are reconstructed in the Markdown documents, while this development verifies reusable components. Sampling, conditional expectations, and pathwise probabilistic estimates enter the relevant generic Lean theorems as explicit hypotheses.

## Modules

- `FedPAC/PreconditionerDrift.lean` proves unnormalized and averaged finite-client disagreement bounds by the triangle inequality and Cauchy–Schwarz, together with exact-alignment identities. Its abstract state-Lipschitz formulation is a specialization of the disagreement calculation; the revised manuscript works directly with matrix operator norms and pathwise drift.
- `FedPAC/FedSOA.lean` proves the exact local-direction identity, coercive one-round descent, scalar recursion and telescoping bounds, and capped-stepsize balancing. The local-trajectory term agrees with the decomposition retained in revised Lemma A.9. The older two-term balancing recursion is a valid standalone result, not revised Corollary B.2.
- `FedPAC/FedPACConvergence.lean` proves inexact-direction descent, estimator-error algebra and contraction, and summed/averaged recursive-estimator bounds with explicit residuals. These are primarily auxiliary results from the earlier presentation. They must not be read as a formalization of revised Lemma C.1 or Theorem C.2: the revised proof uses an auxiliary iterate and retains the drift–heterogeneity term `D_R * B_χ`. The final stochastic parameter balance is likewise not revised Corollary C.4, which concerns operator stability.

## Explicit assumptions and scope

The development contains no `sorry`, `admit`, or custom axioms. Assertions not proved inside these modules are hypotheses of the relevant theorems rather than unproved declarations:

- probabilistic error and update estimates are inputs to the deterministic FedSOA descent theorem;
- scalar recursions include their required absorption conditions explicitly;
- `hobservation` supplies the observation-error estimate to the standalone estimator recursion, without asserting that heterogeneity disappears;
- stochastic noise, local trajectory error, and geometry drift can be supplied as separate residuals.

These hypotheses describe the boundary of the Lean formalization; they do **not** allege corresponding omissions in the revised paper. Revised Lemmas A.9–A.12 derive the shared probabilistic estimates, Appendix B proves the FedSOA bound, and Appendix C proves the FedPAC bound with the persistent drift term retained.

## Build

The installed toolchain is Lean 4.37.1, and Mathlib is pinned to tag `v4.37.1`.

```bash
cd theory/lean
lake build
```

To check an individual module:

```bash
lake env lean FedPAC/PreconditionerDrift.lean
lake env lean FedPAC/FedSOA.lean
lake env lean FedPAC/FedPACConvergence.lean
```

`FedPAC.lean` imports all three proof modules and is the default Lake target.
