# Proof 3: Non-convex convergence of FedPAC

**Source:** Theorem 5.7, Lemmas A.9–A.12, Lemma C.1, Theorem C.2, Corollaries C.3–C.4, and Propositions D.1–D.2 of the revised manuscript in [`../texts/taming_precond.txt`](../texts/taming_precond.txt).

**Purpose:** Analyze FedPAC's round-start preconditioner alignment and exponential global-direction correction under partial participation.

**Main qualitative change:** The revised result does **not** remove data heterogeneity. Both FedSOA and FedPAC retain the potentially stepsize-independent drift–heterogeneity bias $D_RB_\chi/m^2$. FedPAC removes the FedSOA initial-index mismatch by alignment, but round-start alignment alone does not force subsequent within-round drift to zero.

## 1. Algorithm and notation

Each client starts round $r$ at $x_i^{r,0}=x^r$ and initializes its preconditioner from the common reference $P^r$. The local update is

$$
x_i^{r,k+1}
=x_i^{r,k}-\eta\left[(1-\beta)P_i^{r,k}g_i^{r,k}+\beta h^r\right],
\qquad 0\le\beta<1.
$$

Define the unaveraged local preconditioned-gradient observation

$$
q^r:=\frac1{SK}\sum_{i\in\mathcal S_r}\sum_{k=0}^{K-1}P_i^{r,k}g_i^{r,k}.
$$

With $h^0=0$, the global direction and model satisfy

$$
\boxed{h^{r+1}=\beta h^r+(1-\beta)q^r,}
\qquad
\boxed{x^{r+1}=x^r-\gamma h^{r+1}.}
$$

This recursion follows exactly from summing the local updates: the correction $\beta h^r$ is repeated for every client and local step. If returned models are averaged with server stepsize $\eta K$, then $\gamma=\eta K$; the theorem also permits a separately chosen $\gamma$.

Set

$$
u:=\eta K,
\qquad
a:=\frac{\beta}{1-\beta},
$$

and use the common quantities

$$
V:=M^2\left(\frac{\sigma^2}{SK}+\rho_S\sigma_g^2\right),
\qquad
B:=\sigma^2+\sigma_g^2,
\qquad
B_\chi:=\sigma_g^2+\chi\sigma^2.
$$

As in [Proof 1](01-preconditioner-drift-disagreement.md), $\chi=0$ for operators fixed before their current gradient samples and $\chi=1$ otherwise. Also define

$$
G^r:=\mathbb E\|\nabla f(x^r)\|^2,
\qquad
H^r:=\mathbb E\|h^r\|^2,
\qquad
Q^r:=\mathbb E\|q^r\|^2,
$$

$$
U^r:=\mathbb E\left[\frac1{SK}\sum_{i,k}\|x_i^{r,k}-x^r\|^2\right],
\qquad
E_r:=\mathbb E\|e^r\|^2,
$$

where $e^r$ is the Lemma A.9 bias vector, and

$$
D_R:=\frac1R\sum_{r=0}^{R-1}D^r,
\qquad
\Delta:=f(x^0)-f^\star.
$$

Because FedPAC aligns at round start, Lemma A.6 permits $D^r=\widehat D^r$: no initial-mismatch term $C^r/K$ is needed. Under only uniform Assumption 5.5, $D_R=\bar D_P$. This does not assert that $D^r=0$ at later local steps.

The objective, sampling, stochastic-gradient, spectral, and pathwise-drift assumptions are the same as in the [FedSOA proof](02-fedsoa-convergence.md).

## 2. Theorem C.2: explicit finite-horizon bound

Let $h^0=0$, $0\le\beta<1$, and choose

$$
\boxed{
0<u=\eta K\le\frac{m}{96LM^2},
\qquad
0<\gamma\le\frac{m}{6LM^2},
\qquad
\gamma\frac{\beta}{1-\beta}\le\frac{m}{16LM^2}.
}
$$

The last condition is vacuous when $\beta=0$. Then

$$
\boxed{
\begin{aligned}
\frac1R\sum_{r=0}^{R-1}G^r
\le{}&
\frac{8\Delta}{m\gamma R}
+\frac{16L\gamma}{m}V
+\frac{48M^2L^2\gamma^2}{m^2}
 \left(\frac{\beta}{1-\beta}\right)^2V\\
&+\frac{2048M^4L^2u^2}{m^2}B
+\frac{3072M^2L^2u^2}{m^2}V
+\frac{256D_R}{m^2}B_\chi .
\end{aligned}
}
$$

This is the explicit version of revised Theorem 5.7. No bound on $\|P^{r+1}-P^r\|$, no smallness assumption on $D_R$, and no relation between the uploaded terminal operator and each within-round operator is needed beyond the stated alignment and pathwise drift assumptions.

Two structural features matter:

- the correction contributes the factor $a^2=(\beta/(1-\beta))^2$, which is not uniformly bounded as $\beta\uparrow1$;
- the final term $256D_RB_\chi/m^2$ has no factor of $u$ or $\gamma$.

## 3. Proof

### Step 1: Reuse the exact direction and drift estimates

Lemma A.9 decomposes the observation as

$$
q^r=A^r\nabla f(x^r)+e^r+n^r,
$$

with

$$
mI\preceq A^r\preceq MI,
\qquad
\mathbb E[n^r\mid\mathcal F_r]=0,
\qquad
\mathbb E\|n^r\|^2\le V,
$$

$$
E_r\le4M^2L^2U^r+4D^rB_\chi,
\qquad
Q^r\le3M^2G^r+3E_r+3V.
$$

The decomposition includes the local-trajectory term. Predictable and current-sample-dependent operators are treated separately before using these common relaxed bounds, as detailed in [Proof 1](01-preconditioner-drift-disagreement.md).

### Step 2: Bound FedPAC local trajectories, including momentum

Lemma A.11 uses the same average gradient-moment estimate as for FedSOA:

$$
T^r:=\mathbb E\left[\frac1{SK}\sum_{i,k}\|g_i^{r,k}\|^2\right]
\le2G^r+2\sigma_g^2+2L^2U^r+\sigma^2.
$$

Unrolling the local update gives

$$
x_i^{r,k}-x^r
=-\eta(1-\beta)\sum_{t=0}^{k-1}P_i^{r,t}g_i^{r,t}
-\eta k\beta h^r.
$$

Using $\|v+w\|^2\le2\|v\|^2+2\|w\|^2$ and averaging yield

$$
U^r
\le2u^2(1-\beta)^2M^2T^r+2u^2\beta^2H^r
\le2u^2M^2T^r+2u^2H^r.
$$

Substituting the bound on $T^r$ and closing the inequality under $4L^2M^2u^2\le1/2$ give

$$
\boxed{U^r\le8u^2M^2(G^r+B)+4u^2H^r.}
$$

Thus local displacement is controlled jointly by stationarity, noise/heterogeneity, and the global-direction energy $H^r$. The latter requires its own summed bound; it is not silently bounded by a universal constant.

### Step 3: Lemma A.12 uses an exact auxiliary iterate

Define

$$
z^r:=x^r-\gamma ah^r,
\qquad a=\frac{\beta}{1-\beta}.
$$

Since $1+a=1/(1-\beta)$ and $h^0=0$,

$$
z^0=x^0,
\qquad
z^{r+1}=z^r-\gamma q^r.
$$

Indeed,

$$
\begin{aligned}
z^{r+1}
&=x^{r+1}-\gamma ah^{r+1}
=x^r-\gamma(1+a)h^{r+1}\\
&=x^r-\gamma ah^r-\gamma q^r
=z^r-\gamma q^r.
\end{aligned}
$$

This exact identity avoids treating a fictitious previous target as if it were the real initialization. Also, $z^r$ is known at the start of round $r$, so the valid zero-mean noise term cancels in the descent inner product.

If $\gamma\le m/(6LM^2)$, Lemma A.12 states

$$
\boxed{
\mathbb Ef(z^{r+1})
\le
\mathbb Ef(z^r)
-\frac{m\gamma}{4}G^r
+\frac{3\gamma}{m}E_r
+\gamma\mathcal T H^r
+2L\gamma^2V ,
}
$$

where

$$
\mathcal T:=\frac{2M^2L^2\gamma^2a^2}{m}.
$$

The additional $H^r$ term comes from the exact displacement

$$
\|z^r-x^r\|^2=\gamma^2a^2\|h^r\|^2
$$

and smoothness. The proof uses $Q^r\le3M^2G^r+3E_r+3V$ and explicit Young inequalities. It discards only $\langle\nabla f(z^r),n^r\rangle$ in expectation, where the tower property is valid.

For FedSOA one may take $z^r=x^r$ and $\mathcal T=0$, which is the specialization used in [Proof 2](02-fedsoa-convergence.md).

### Step 4: Lemma C.1 closes the summed momentum and bias inequalities

Assume the theorem's local-step restriction and define

$$
\mathcal A:=160M^4L^2u^2,
$$

$$
\mathcal C_R:=
64M^4L^2u^2B
+96M^2L^2u^2V
+8D_RB_\chi.
$$

Lemma C.1 then gives

$$
\boxed{
\sum_{r=0}^{R-1}E_r
\le
\mathcal A\sum_{r=0}^{R-1}G^r+R\mathcal C_R,
}
$$

and

$$
\boxed{
\sum_{r=0}^{R-1}H^r
\le
3(M^2+\mathcal A)\sum_{r=0}^{R-1}G^r
+3R(\mathcal C_R+V).
}
$$

The derivation has three coupled parts.

#### (a) Momentum recursion with its boundary terms

The exact convexity identity for squared norms implies

$$
H^{r+1}\le\beta H^r+(1-\beta)Q^r.
$$

Summing and reindexing give

$$
(1-\beta)\sum_{r=0}^{R-1}H^r
\le
(1-\beta)\sum_{r=0}^{R-1}Q^r+H^0-H^R.
$$

Here $H^0=0$ and $H^R\ge0$. A nonzero initialization would add $H^0/(1-\beta)$. Consequently,

$$
\sum_rH^r
\le\sum_rQ^r
\le3M^2\sum_rG^r+3\sum_rE_r+3RV.
$$

#### (b) Eliminate the summed local displacement

Summing Step 2 and inserting the momentum bound give

$$
\sum_rU^r
\le
20u^2M^2\sum_rG^r
+12u^2\sum_rE_r
+8u^2M^2RB
+12u^2RV.
$$

#### (c) Close the summed bias inequality

The Lemma A.9 bias bound yields

$$
\begin{aligned}
\sum_rE_r
\le{}&80M^4L^2u^2\sum_rG^r
+48M^2L^2u^2\sum_rE_r\\
&+32M^4L^2u^2RB
+48M^2L^2u^2RV
+4RD_RB_\chi .
\end{aligned}
$$

The stepsize condition ensures

$$
1-48M^2L^2u^2\ge\frac12.
$$

Moving the $\sum_rE_r$ term to the left and using that positive denominator produces the stated $\mathcal A$ and $\mathcal C_R$. Substituting back into (a) gives the summed momentum bound. No independence relation between the uploaded terminal preconditioner and the applied within-round operators is required.

### Step 5: Combine auxiliary descent with Lemma C.1

Sum Step 3 and use $z^0=x^0$ and $f(z^R)\ge f^\star$. After dividing by $\gamma$,

$$
\frac m4\sum_rG^r
\le
\frac\Delta\gamma
+\frac3m\sum_rE_r
+\mathcal T\sum_rH^r
+2L\gamma RV.
$$

Substituting both bounds from Lemma C.1 gives

$$
\begin{aligned}
&\left[\frac m4-\frac{3\mathcal A}{m}
-3\mathcal T(M^2+\mathcal A)\right]\sum_rG^r\\
&\qquad\le
\frac\Delta\gamma
+\left(\frac3m+3\mathcal T\right)R\mathcal C_R
+(3\mathcal T+2L\gamma)RV.
\end{aligned}
$$

The drift–heterogeneity contribution remains on the right; it is not a gradient-dependent term that can be absorbed.

The stepsize restrictions imply

$$
\mathcal A\le\frac{m^2}{48}\le M^2,
\qquad
\frac{3\mathcal A}{m}\le\frac m{16},
$$

and

$$
3\mathcal T(M^2+\mathcal A)
\le6\mathcal TM^2
\le\frac m{16}.
$$

Therefore,

$$
\frac m4-\frac{3\mathcal A}{m}-3\mathcal T(M^2+\mathcal A)
\ge\frac m8.
$$

The same restrictions give $3/m+3\mathcal T\le4/m$, so

$$
\frac1R\sum_rG^r
\le
\frac{8\Delta}{m\gamma R}
+\frac{32\mathcal C_R}{m^2}
+\left(\frac{24\mathcal T}{m}+\frac{16L\gamma}{m}\right)V.
$$

Expanding $\mathcal C_R$ and $\mathcal T$ proves Theorem C.2 with every numerical coefficient shown. $\square$

## 4. Corollaries: when the upper bound vanishes

### Horizon-dependent stepsizes (Corollary C.3)

Fix $m,M,L,S,K,N$ and $\beta<1$. Choose positive constants $c_u,c_\gamma$ satisfying

$$
c_u\le\frac{m}{96LM^2},
\qquad
c_\gamma\le\frac{m}{6LM^2},
\qquad
c_\gamma\frac{\beta}{1-\beta}\le\frac{m}{16LM^2}.
$$

For each horizon $R$, set

$$
u=c_uR^{-1/2},
\qquad
\gamma=c_\gamma R^{-1/2},
\qquad
\eta=\frac{u}{K}.
$$

Then the theorem becomes

$$
\boxed{
\begin{aligned}
\frac1R\sum_rG^r
\le{}&
\left(\frac{8\Delta}{mc_\gamma}
+\frac{16Lc_\gamma V}{m}\right)R^{-1/2}\\
&+\frac{
48M^2L^2c_\gamma^2a^2V
+2048M^4L^2c_u^2B
+3072M^2L^2c_u^2V
}{m^2R}\\
&+\frac{256D_RB_\chi}{m^2}.
\end{aligned}
}
$$

Thus, for this horizon-dependent family:

- $D_R\to0$ implies vanishing average expected stationarity;
- $D_R=O(R^{-1/2})$ gives an $O(R^{-1/2})$ bound;
- $B_\chi=0$ eliminates the persistent drift term even without vanishing drift;
- fixed nonzero $D_RB_\chi$ leaves an error floor in this upper bound.

A uniform random round $\widehat r\in\{0,\ldots,R-1\}$, sampled independently of the run, converts the average into $\mathbb E\|\nabla f(x^{\widehat r})\|^2$. This remains an average/random-output guarantee, not a last-iterate claim.

### Sufficient within-round operator stability (Corollary C.4)

Round-start alignment alone does not imply $D_R\to0$. As an additional sufficient condition, suppose

$$
P_i^{r,0}=P^r,
\qquad
\|P_i^{r,k+1}-P_i^{r,k}\|\le\Lambda\eta
\quad\text{almost surely},
$$

for $k=0,\ldots,K-1$, with deterministic $\Lambda$ independent of $R$. Telescoping the increments gives the sharper applied-index bound

$$
D^r
\le
\Lambda^2\eta^2\frac{(K-1)(2K-1)}6
\le\frac{\Lambda^2u^2}{3}.
$$

Under the Corollary C.3 stepsizes one may take $D_R=O(R^{-1})$, so the drift contribution is $O(R^{-1})$. This is an **extra operator-increment assumption**; it does not follow from boundedness, state averaging, or round-start alignment by themselves.

## 5. Proposition D.1: the persistent bias is necessary in general

The revision also supplies a worst-case example, so the residual term is not merely a loose bookkeeping artifact.

Take

$$
N=S=2,\qquad K=2,
\qquad
f_1(x)=\frac12(x-1)^2,
\qquad
f_2(x)=\frac12(x+1)^2.
$$

Then

$$
f(x)=\frac{x^2+1}{2},
\qquad
\nabla f(x)=x,
\qquad
L=1,
\qquad
\sigma=0,
\qquad
\sigma_g^2=1.
$$

For $0<\delta<1$, use deterministic scalar operators

$$
P^r=P_1^{r,0}=P_2^{r,0}=1,
\qquad
P_1^{r,1}=1+\delta,
\qquad
P_2^{r,1}=1-\delta,
$$

and set both returned terminal operators at index $2$ to $1$. These operators are predictable, bounded, round-start aligned, and have applied-index drift

$$
D^r=\frac{\delta^2}{2}.
$$

Set

$$
t:=1-\eta(1-\beta)\in(0,1).
$$

When $h^r=0$, a direct two-client calculation gives

$$
q^r=\frac12\left[(1+t)x^r-t\delta\right].
$$

Choose

$$
h^0=0,
\qquad
x^0=x_\delta:=\frac{t\delta}{1+t}>0.
$$

Then $q^0=0$, hence $h^1=0$ and $x^1=x^0$. Induction gives $q^r=h^{r+1}=0$ and $x^r=x_\delta$ for every round, although $\nabla f(x_\delta)\ne0$. The stepsizes can be chosen to satisfy every hypothesis of Theorem C.2, and $\delta$ can make the drift arbitrarily small but positive.

If $t\ge1/2$, then

$$
\frac1R\sum_rG^r=x_\delta^2
\ge\frac{\delta^2}{9}
=\frac29D_R\sigma_g^2.
$$

So an actual gradient floor can have the same order as $D_RB_\chi$: here $\chi=0$ and $B_0=\sigma_g^2$. Setting $\beta=0$ and $\gamma=\eta K$ also gives a FedSOA instance. Proposition D.2 further handles a fixed horizon-independent initialization and horizon-dependent stepsizes tending to zero.

## 6. Interpretation and source-fidelity notes

- **The former recursive-estimator presentation is obsolete.** Revised Appendix C uses the auxiliary iterate $z^r$, the exact momentum recursion, and Lemma C.1. Its Lemma C.1 and Theorem C.2 should not be confused with the differently numbered lemmas in the older appendix.
- **No unconditional heterogeneity-removal claim remains.** Heterogeneity appears in $V$, $B$, and $B_\chi$. The persistent term is $D_RB_\chi/m^2$, not a heterogeneity-free expression.
- **Alignment has a precise but limited benefit.** It makes $P_i^{r,0}=P^r$, eliminating FedSOA's initial-index correction. It does not imply zero drift at $k\ge1$ or unbiasedness of $q^r$.
- **Direction correction is averaging, not debiasing.** If each $q^r$ has a systematic component, the recursion $h^{r+1}=\beta h^r+(1-\beta)q^r$ can retain it. Proposition D.1 makes this obstruction explicit.
- **The upper bounds do not prove a uniform rate advantage over FedSOA.** Their constants, stepsize restrictions, and drift sequences differ. A smaller operator-level $D_R$ for FedPAC must be established separately; measurements of optimizer-state drift alone do not prove it.
- **Scope remains idealized.** The proof covers linear symmetric positive-definite applied operators. Practical SOAP, Sophia, and Muon features such as clipping, nonlinear transformations, internal momentum, or state rotations require additional analysis.
