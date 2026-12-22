# Preconditioner-drift and convergence proofs

Source: *Taming Preconditioner Drift: Unlocking the Potential of Second-Order Optimizers for Federated Learning on Non-IID Data*, revised manuscript in [`../texts/taming_precond.txt`](../texts/taming_precond.txt) (PDF: [`../pdfs/taming_precond.pdf`](../pdfs/taming_precond.pdf)). The older arXiv v1 extraction remains in `../texts/fedpac.txt` only for comparison; these documents follow the revised manuscript.

## List of proofs

1. **[Geometry drift induces preconditioned disagreement](01-preconditioner-drift-disagreement.md)**
   - Covers Assumptions A.2–A.5 and Lemmas A.6–A.9.
   - Transfers drift at indices $1,\ldots,K$ to the operators actually applied at $0,\ldots,K-1$.
   - Proves the pathwise disagreement bound and the exact bias–noise decomposition, including the local-trajectory term.
   - Distinguishes predictable operators ($\chi=0$) from operators that may depend on the current gradient sample ($\chi=1$).

2. **[Drift-coupled convergence of FedSOA](02-fedsoa-convergence.md)**
   - Covers Theorem 5.6, Theorem B.1, and Corollary B.2.
   - Uses the local-trajectory bound in Lemma A.11 and the descent/absorption argument in Lemma A.12.
   - The revised argument fixes the older incomplete direction decomposition; no unidentified local-drift residual remains.
   - Gives a finite-horizon bound with variance terms that vanish as the stepsize decreases and a drift–heterogeneity term that need not vanish.

3. **[Non-convex convergence of FedPAC](03-fedpac-convergence.md)**
   - Covers Theorem 5.7, Lemma C.1, Theorem C.2, Corollaries C.3–C.4, and Propositions D.1–D.2.
   - Derives the auxiliary-iterate descent bound and closes the coupled momentum, trajectory, and bias sums.
   - Retains the drift–heterogeneity term; it does not claim that heterogeneity disappears.
   - Includes the explicit aligned, predictable counterexample showing why persistent drift can prevent stationarity.

## Research notes

- **[FedPAC_Muon under extreme label skew](04-fedpac-muon-label-skew.md)**
  - Investigates weaker FedPAC_Muon performance when each CIFAR-10 client observes only 1–3 classes; this is a diagnostic note, not a fourth convergence proof.
  - Derives the exact correction recursion for practical momentum/Newton–Schulz directions and explains why the idealized linear SPD theorem does not directly apply.
  - Gives a toy nonzero-update example at zero aggregate gradient and proposes Muon-specific direction decompositions, measurements, and controlled ablations.

- **[Takezawa et al.'s FedMuon versus FedPAC_Muon under label skew](05-fedmuon-pre-lmo-correction-label-skew.md)**
  - Distinguishes LocalMuon, FedMuon's client-specific **pre-LMO** control variates, and FedPAC_Muon's synchronized momentum and shared **post-normalization** correction.
  - Reconstructs the LocalMuon two-quadratic counterexample and shows its direct implication for FedPAC_Muon with full participation, $K=1$, and $\mu=0$.
  - Analyzes FedPAC_AdamW with averaged first and second moments on the same example, separating bias correction, $\epsilon$, nonzero-memory effects, and decoupled weight decay.
  - Explains why FedMuon's exact/inexact-LMO convergence theorems do not transfer to FedPAC_Muon, and identifies controlled experiments relevant to the 1–3-class CIFAR-10 setting.

## Main comparison

Write

$$
\mathcal G_R:=\frac1R\sum_{r=0}^{R-1}\mathbb E\|\nabla f(x^r)\|^2,
\qquad
u:=\eta K,
\qquad
\Delta:=f(x^0)-f^\star,
$$

and

$$
V:=M^2\left(\frac{\sigma^2}{SK}+\rho_S\sigma_g^2\right),
\qquad
B:=\sigma^2+\sigma_g^2,
\qquad
B_\chi:=\sigma_g^2+\chi\sigma^2.
$$

Here $S$ clients perform $K$ local steps, $\rho_S$ is the without-replacement sampling coefficient, and $D_R$ is round-averaged **applied-index** preconditioner drift. Predictable operators use $\chi=0$; general current-sample-dependent operators use $\chi=1$.

### FedSOA

For $0<u\le m/(24LM^2)$, Theorem B.1 gives

$$
\boxed{
\mathcal G_R
\le
\frac{8\Delta}{muR}
+\frac{16Lu}{m}V
+\frac{384M^4L^2u^2}{m^2}B
+\frac{96D_R}{m^2}B_\chi .
}
$$

Without additional alignment information,

$$
D_R=\widehat D_R+\frac{C_R}{K},
$$

and the uniform assumptions permit $D_R=\bar D_P+(M-m)^2/K$. The initial mismatch cannot automatically be discarded.

### FedPAC

With $h^0=0$, $a=\beta/(1-\beta)$, and the stepsize restrictions in Theorem C.2,

$$
\boxed{
\begin{aligned}
\mathcal G_R
\le{}&
\frac{8\Delta}{m\gamma R}
+\frac{16L\gamma}{m}V
+\frac{48M^2L^2\gamma^2a^2}{m^2}V\\
&+\frac{2048M^4L^2u^2}{m^2}B
+\frac{3072M^2L^2u^2}{m^2}V
+\frac{256D_R}{m^2}B_\chi .
\end{aligned}
}
$$

Round-start alignment permits $D_R=\widehat D_R$ (or $\bar D_P$ under the uniform assumption), but does not eliminate later within-round drift.

Both bounds therefore retain a term of the form

$$
\frac{D_RB_\chi}{m^2}
$$

with no factor of $u$ or $\gamma$. For fixed problem parameters and fixed $\beta<1$, horizon-dependent stepsizes of order $R^{-1/2}$ give

$$
\mathcal G_R=O(R^{-1/2}+R^{-1})
+O\!\left(\frac{D_RB_\chi}{m^2}\right).
$$

Consequently, $D_R=O(R^{-1/2})$ suffices for an $O(R^{-1/2})$ stationarity bound. Bounded drift alone does not yield a vanishing guarantee. For predictable operators, $B_\chi=\sigma_g^2$, so the persistent penalty specifically couples drift to client heterogeneity.

## What the revision resolves

- **FedSOA decomposition:** Lemma A.9 explicitly includes $\nabla f_i(x_i^{r,k})-\nabla f_i(x^r)$. The old incorrect cancellation is no longer used.
- **Local-trajectory control:** Lemma A.11 proves $U^r\le4u^2M^2(G^r+B)$ for FedSOA and the corresponding momentum-coupled estimate for FedPAC.
- **Probabilistic bookkeeping:** pathwise drift avoids factoring expectations of random products; client sampling and martingale orthogonality are stated explicitly; current-sample-dependent preconditioner bias is not incorrectly assigned mean zero.
- **Applied versus assumed indices:** Lemma A.6 accounts exactly for the initial and terminal index mismatch.
- **Final rate:** the old square-root-rate summaries are obsolete. The revised statements contain an explicit drift–heterogeneity bias, and Appendix D shows that such a floor can actually occur.

## Remaining limitations

- The proofs concern the idealized linear, symmetric positive-definite operator model. They do not automatically cover the full practical SOAP, Sophia, or Muon implementations.
- A decay bound on $D_R$ is additional; bounded drift and round-start alignment do not imply it. Corollary C.4 supplies a sufficient within-round operator-increment condition, but that condition must be verified for a concrete optimizer.
- These are average expected stationarity guarantees, not last-iterate, almost-sure, global-optimality, or unconditional FedPAC-superiority claims.
- The Markdown documents reconstruct the revised paper's argument. The companion [Lean development](../lean/README.md) checks algebraic and numerical components; probabilistic estimates that are instantiated externally remain explicit Lean hypotheses rather than unproved custom axioms.

Read the three proofs in order: the disagreement and bias–noise estimates are shared by both convergence arguments. Minor OCR notation has been normalized, but the revised theorem numbering and constants are preserved.
