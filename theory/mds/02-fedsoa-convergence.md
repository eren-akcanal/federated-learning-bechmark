# Proof 2: Drift-coupled convergence of FedSOA

**Source:** Theorem 5.6, Lemmas A.9–A.12, Theorem B.1, and Corollary B.2 of the revised manuscript in [`../texts/taming_precond.txt`](../texts/taming_precond.txt).

**Purpose:** Prove a finite-horizon non-convex stationarity bound for federated local preconditioned SGD, with preconditioner drift appearing explicitly as a possible systematic bias.

**Revision verdict:** The revised manuscript repairs the earlier incomplete direction decomposition. Lemma A.9 retains the local-trajectory term, Lemma A.11 proves the required trajectory estimate, and Lemma A.12 performs the descent/absorption step with explicit constants. The old extra hypothesis that an unidentified local-drift residual be absorbed is no longer needed. The final rate has changed accordingly.

## 1. Algorithm and notation

The global objective is

$$
f(x):=\frac1N\sum_{i=1}^N f_i(x),
$$

with $f(x)\ge f^\star>-\infty$. In round $r$, a uniformly sampled set $\mathcal S_r$ of $S$ clients participates, and every participating client starts at $x_i^{r,0}=x^r$. For $k=0,\ldots,K-1$,

$$
g_i^{r,k}=\nabla f_i(x_i^{r,k})+\varepsilon_i^{r,k},
\qquad
x_i^{r,k+1}=x_i^{r,k}-\eta P_i^{r,k}g_i^{r,k}.
$$

Define the averaged preconditioned direction and effective round stepsize by

$$
q^r:=\frac1{SK}\sum_{i\in\mathcal S_r}\sum_{k=0}^{K-1}P_i^{r,k}g_i^{r,k},
\qquad
u:=\eta K.
$$

The server update is therefore

$$
x^{r+1}=x^r-uq^r.
$$

The matrices $P_i^{r,k}$ are the operators **actually applied** to the gradients. They are symmetric, positive definite, and bounded by

$$
mI\preceq P_i^{r,k}\preceq MI,
\qquad
mI\preceq P^r\preceq MI,
\qquad 0<m\le M.
$$

The reference $P^r$ is known before round-$r$ sampling. The stochastic gradients are conditionally unbiased with conditional variance at most $\sigma^2$, client sampling is uniform without replacement, and

$$
\frac1N\sum_{i=1}^N
\|\nabla f_i(x)-\nabla f(x)\|^2\le\sigma_g^2.
$$

Use the notation from [Proof 1](01-preconditioner-drift-disagreement.md):

$$
\rho_S=
\begin{cases}
\dfrac{N-S}{S(N-1)},&N>1,\\[4pt]
0,&N=1,
\end{cases}
$$

$$
V:=M^2\left(\frac{\sigma^2}{SK}+\rho_S\sigma_g^2\right),
\qquad
B:=\sigma^2+\sigma_g^2,
\qquad
B_\chi:=\sigma_g^2+\chi\sigma^2.
$$

Here $\chi=0$ if every applied operator is measurable before its current gradient sample is revealed; otherwise $\chi=1$. Predictability permits $B_0=\sigma_g^2$. Current-sample-dependent operators require $B_1=\sigma_g^2+\sigma^2$.

For each round, $D^r$ is a deterministic pathwise bound on the drift at the applied indices $k=0,\ldots,K-1$. Define

$$
D_R:=\frac1R\sum_{r=0}^{R-1}D^r,
\qquad
G^r:=\mathbb E\|\nabla f(x^r)\|^2,
\qquad
\Delta:=f(x^0)-f^\star.
$$

Also define the second-moment quantities used in the proof:

$$
U^r:=\mathbb E\left[
\frac1{SK}\sum_{i,k}\|x_i^{r,k}-x^r\|^2
\right],
\qquad
E_r:=\mathbb E\|e^r\|^2,
\qquad
Q^r:=\mathbb E\|q^r\|^2,
$$

where $e^r$ is the bias vector constructed in Lemma A.9.

Unlike the older proof, this argument needs neither a uniform stochastic-gradient bound $G^2$ nor a Lipschitz preconditioner-state parameter $L_\Theta$.

## 2. Theorem B.1: explicit finite-horizon bound

Choose

$$
\boxed{0<u=\eta K\le\frac{m}{24LM^2}.}
$$

Then

$$
\boxed{
\frac1R\sum_{r=0}^{R-1}G^r
\le
\frac{8\Delta}{muR}
+\frac{16Lu}{m}V
+\frac{384M^4L^2u^2}{m^2}B
+\frac{96D_R}{m^2}B_\chi .
}
$$

This is also the inequality abbreviated by $\lesssim$ in revised Theorem 5.6.

The effective drift must include the initial-index correction from Lemma A.6. If $\widehat D^r$ bounds drift at indices $1,\ldots,K$ and $C^r$ bounds the round-start mismatch, then

$$
D^r=\widehat D^r+\frac{C^r}{K},
\qquad
D_R=\widehat D_R+\frac{C_R}{K}.
$$

Under only uniform Assumption 5.5, one may always take

$$
D_R=\bar D_P+\frac{(M-m)^2}{K}.
$$

Thus a bound at the terminal indices alone does not generally control the initial operators applied by FedSOA. Round-start alignment, if separately imposed, can remove this extra contribution.

### What is different from the old rate

The former bound was a square root involving $\sigma^2$, $\sigma_g^2$, and a state-drift quantity. The revised bound instead contains:

- an optimization term of order $\Delta/(uR)$;
- stepsize-dependent variance and local-optimization terms, linear in $u$ and quadratic in $u$;
- a drift–heterogeneity term $D_RB_\chi/m^2$ with **no factor of $u$**.

Consequently, choosing $u\to0$ does not by itself make the displayed bound vanish when effective drift remains nonzero.

## 3. Proof

### Step 1: Exact averaged-direction decomposition

Lemma A.9 gives

$$
q^r=A^r\nabla f(x^r)+e^r+n^r,
\qquad
mI\preceq A^r\preceq MI,
$$

where $\mathbb E[n^r\mid\mathcal F_r]=0$ and

$$
\mathbb E\|n^r\|^2\le V.
$$

The crucial identity for the individual stochastic gradient is

$$
g_i^{r,k}
=\nabla f(x^r)
+\underbrace{\nabla f_i(x^r)-\nabla f(x^r)}_{\text{client heterogeneity}}
+\underbrace{\nabla f_i(x_i^{r,k})-\nabla f_i(x^r)}_{\text{local trajectory}}
+\varepsilon_i^{r,k}.
$$

The local-trajectory difference is retained inside $e^r$ rather than incorrectly canceled. The resulting estimates, proved in [Proof 1](01-preconditioner-drift-disagreement.md), are

$$
\boxed{E_r\le4M^2L^2U^r+4D^rB_\chi}
$$

and

$$
\boxed{Q^r\le3M^2G^r+3E_r+3V.}
$$

For predictable operators, the sharper underlying statement is $E_r\le2M^2L^2U^r+2D^r\sigma_g^2$; for general operators it is $E_r\le3M^2L^2U^r+3D^r(\sigma_g^2+\sigma^2)$. The common bound above deliberately relaxes both.

No expectation of a product is factored without justification: the drift estimate is pathwise. No current-sample noise term is claimed to have mean zero unless predictability supplies the required orthogonality.

### Step 2: Lemma A.11 controls the local trajectories

Define the average stochastic-gradient second moment

$$
T^r:=\mathbb E\left[
\frac1{SK}\sum_{i,k}\|g_i^{r,k}\|^2
\right].
$$

Conditional unbiasedness and variance give

$$
\mathbb E\left[\|g_i^{r,k}\|^2\mid\mathcal H_{r,i,k}\right]
\le
\|\nabla f_i(x_i^{r,k})\|^2+\sigma^2.
$$

Splitting the local gradient around $x^r$ and using smoothness and the sampling/heterogeneity identities yield

$$
T^r\le2G^r+2\sigma_g^2+2L^2U^r+\sigma^2.
$$

On the other hand, unrolling the local update and using Cauchy–Schwarz gives

$$
\|x_i^{r,k}-x^r\|^2
\le
\eta^2kM^2\sum_{t=0}^{k-1}\|g_i^{r,t}\|^2.
$$

Averaging and interchanging finite sums imply

$$
U^r\le\eta^2K^2M^2T^r=u^2M^2T^r.
$$

No independence between local steps is used. Substitution closes the scalar inequality:

$$
(1-2L^2M^2u^2)U^r
\le
u^2M^2(2G^r+2\sigma_g^2+\sigma^2).
$$

If $2L^2M^2u^2\le1/2$, the left-hand multiplier is at least $1/2$, hence

$$
\boxed{U^r\le4u^2M^2(G^r+B).}
$$

This is the estimate missing from the older presentation. Together with Step 1, it gives

$$
\boxed{
E_r\le16M^4L^2u^2(G^r+B)+4D^rB_\chi .
}
$$

The trajectory contribution is now expressed using quantities already present in the recursion; it is not left as an uncontrolled residual.

### Step 3: Lemma A.12 gives descent at $x^r$

For FedSOA, the auxiliary iterate in Lemma A.12 is simply $z^r=x^r$. If $u\le m/(6LM^2)$, then

$$
\boxed{
\mathbb Ef(x^{r+1})
\le
\mathbb Ef(x^r)
-\frac{mu}{4}G^r
+\frac{3u}{m}E_r
+2Lu^2V .
}
$$

To see the structure of this lemma, smoothness gives

$$
f(x^r-uq^r)
\le
f(x^r)-u\langle\nabla f(x^r),q^r\rangle
+\frac{Lu^2}{2}\|q^r\|^2.
$$

Because $x^r$ is $\mathcal F_r$-measurable, the inner product with $n^r$ vanishes in expectation. Coercivity handles $A^r\nabla f(x^r)$, and Young's inequality gives

$$
-\langle\nabla f(x^r),A^r\nabla f(x^r)+e^r\rangle
\le
-\frac m2\|\nabla f(x^r)\|^2+\frac2m\|e^r\|^2
$$

after taking expectations. Inserting $Q^r\le3M^2G^r+3E_r+3V$ and using the stepsize restriction yields the displayed lemma. Cross terms inside $\|q^r\|^2$ are bounded by Cauchy–Schwarz, not discarded through an unsupported independence claim.

### Step 4: Substitute the trajectory estimate and absorb the gradient term

Inserting the bound on $E_r$ into descent gives

$$
\begin{aligned}
\mathbb Ef(x^{r+1})
\le{}&\mathbb Ef(x^r)
-u\left(\frac m4-\frac{48M^4L^2u^2}{m}\right)G^r\\
&+\frac{48M^4L^2u^3}{m}B
+\frac{12uD^r}{m}B_\chi
+2Lu^2V .
\end{aligned}
$$

The theorem's stronger restriction $u\le m/(24LM^2)$ implies

$$
\frac{48M^4L^2u^2}{m}\le\frac m{12},
$$

so the retained descent coefficient satisfies

$$
\frac m4-\frac{48M^4L^2u^2}{m}
\ge\frac m6\ge\frac m8.
$$

Therefore,

$$
\frac{mu}{8}G^r
\le
\mathbb Ef(x^r)-\mathbb Ef(x^{r+1})
+\frac{48M^4L^2u^3}{m}B
+\frac{12uD^r}{m}B_\chi
+2Lu^2V .
$$

This completes the absorption whose necessity was only conjectural in the old proof summary.

### Step 5: Telescope and divide by the correct coefficients

Summing over $r=0,\ldots,R-1$ and using

$$
f(x^0)-\mathbb Ef(x^R)\le\Delta
$$

give

$$
\frac{mu}{8}\sum_{r=0}^{R-1}G^r
\le
\Delta
+\frac{48M^4L^2u^3R}{m}B
+\frac{12uR D_R}{m}B_\chi
+2Lu^2RV .
$$

Dividing by $muR/8$ proves Theorem B.1. In particular,

$$
\frac{12uD_RB_\chi/m}{muR/8}
=\frac{96D_RB_\chi}{m^2},
$$

whereas the variance contribution retains a factor $u$. The systematic drift bias and the stepsize-dependent variance therefore have genuinely different powers of $u$. $\square$

## 4. Corollary B.2: horizon-dependent stepsize

Define

$$
A_0:=\frac{8\Delta}{m},
\qquad
A_1:=\frac{16LV}{m},
\qquad
A_2:=\frac{384M^4L^2B}{m^2},
\qquad
u_{\max}:=\frac{m}{24LM^2}.
$$

For $\Delta>0$, choose

$$
u=\min\left\{
u_{\max},
\sqrt{\frac{A_0}{A_1R}},
\left(\frac{A_0}{A_2R}\right)^{1/3}
\right\},
$$

omitting a candidate whose denominator is zero. Then

$$
\boxed{
\frac1R\sum_{r=0}^{R-1}G^r
\le
\frac{A_0}{u_{\max}R}
+2\sqrt{\frac{A_0A_1}{R}}
+2\left(\frac{A_0^2A_2}{R^2}\right)^{1/3}
+\frac{96D_RB_\chi}{m^2} .
}
$$

Indeed, Theorem B.1 reads

$$
\frac1R\sum_rG^r
\le\frac{A_0}{uR}+A_1u+A_2u^2+\frac{96D_RB_\chi}{m^2}.
$$

The minimizing unconstrained powers are $u\asymp(A_0/(A_1R))^{1/2}$ and $u\asymp(A_0/(A_2R))^{1/3}$. Taking their minimum together with $u_{\max}$ handles every active branch and yields the displayed bound. For $\Delta=0$, the finite-horizon theorem still applies directly; the reciprocal balancing candidates are unnecessary.

For fixed problem parameters, $u=\Theta(R^{-1/2})$ gives the simpler order

$$
\frac1R\sum_rG^r
=O(R^{-1/2}+R^{-1})
+O\!\left(\frac{D_RB_\chi}{m^2}\right).
$$

Thus $D_R=O(R^{-1/2})$ suffices for an $O(R^{-1/2})$ upper bound. Bounded drift alone does not imply a vanishing bound.

## 5. Interpretation and remaining scope limits

1. **The old algebraic gap is repaired.** The local-trajectory difference is explicit in Lemma A.9, bounded by Lemma A.11, and absorbed with verified constants in Theorem B.1. There is no remaining $\delta_{\mathrm{loc}}^r$ hypothesis.
2. **Drift is not merely variance.** The term $D_RB_\chi/m^2$ can survive arbitrarily small stepsizes. For predictable operators it is $D_R\sigma_g^2$; current-sample dependence additionally couples drift to $\sigma^2$.
3. **Heterogeneity has not disappeared.** It enters $B$, $B_\chi$, and the client-sampling part of $V$. The first two kinds of contribution scale differently with $u$.
4. **FedSOA has an initial-index issue.** Unless round-start alignment or a better estimate is supplied, its effective drift includes $C_R/K$, even when the assumption at indices $1,\ldots,K$ has zero drift.
5. **The theorem has a restricted algorithmic scope.** It covers the idealized linear symmetric positive-definite operator updates above. Momentum, clipping, orthogonalization, nonlinear state transformations, and related details of practical SOAP, Sophia, or Muon implementations require a separate verification.
6. **This is an average expected stationarity bound.** It is neither a last-iterate nor an almost-sure guarantee. A uniform random iterate from the $R$ rounds gives the corresponding random-output interpretation.

Appendix D gives an explicit aligned, deterministic, predictable example with a nonzero stationary-error floor of the same order as the drift–heterogeneity term. Hence the persistent bias is not just an artifact of failing to take $u$ small enough; see the [FedPAC proof and obstruction](03-fedpac-convergence.md).
