# Proof 1: Geometry drift induces preconditioned disagreement

**Source:** Assumptions A.2–A.5 and Lemmas A.6–A.9 of the revised manuscript in [`../texts/taming_precond.txt`](../texts/taming_precond.txt).

**Role:** This is the common technical foundation for the FedSOA and FedPAC convergence proofs. It transfers the drift assumption to the operator indices actually used by the algorithms, bounds preconditioner disagreement without factoring random expectations incorrectly, and separates systematic bias from zero-mean noise.

## 1. Base notation and probability setup

Consider $N$ clients, indexed by $i\in\{1,\ldots,N\}$. Each client has a local objective $f_i:\mathbb R^d\to\mathbb R$, and the server minimizes the equally weighted global objective

$$
f(x):=\frac1N\sum_{i=1}^N f_i(x).
$$

For stochastic objectives, one can interpret $f_i(x)=\mathbb E_{\xi_i}[F_i(x;\xi_i)]$, where $F_i$ is client $i$'s loss on one sample or mini-batch and $f_i$ is its expected loss.

The basic quantities are:

- $x\in\mathbb R^d$ is a model-parameter vector, and $f^\star:=\inf_x f(x)>-\infty$ is its optimal objective value;
- $R$ is the number of communication rounds, indexed by $r=0,\ldots,R-1$;
- $K$ is the number of local steps in each round, indexed by $k=0,\ldots,K-1$ when a direction is applied;
- $x^r\in\mathbb R^d$ is the server model at the start of round $r$;
- $x_i^{r,k}\in\mathbb R^d$ is client $i$'s local model after $k$ local steps of round $r$, with $x_i^{r,0}=x^r$;
- $\mathcal S_r\subseteq\{1,\ldots,N\}$ is the set of participating clients, and $S:=|\mathcal S_r|$ is its fixed size, where $1\le S\le N$;
- $g_i^{r,k}$ is a stochastic estimate of $\nabla f_i(x_i^{r,k})$, constructed from the client's mini-batch sample $\xi_i^{r,k}$.

Unless an expectation is explicitly conditioned, $\mathbb E$ averages over client sampling, gradient samples, and all earlier randomness. The stochastic-gradient assumptions are conditional unbiasedness and bounded variance:

$$
\mathbb E\!\left[g_i^{r,k}\mid x_i^{r,k},\text{prior history}\right]
=\nabla f_i(x_i^{r,k}),
$$

$$
\mathbb E\!\left[
\left\|g_i^{r,k}-\nabla f_i(x_i^{r,k})\right\|^2
\mid x_i^{r,k},\text{prior history}
\right]
\le\sigma^2.
$$

Here "prior history" includes the information needed to make the current local model and any predictable preconditioner known, but not the current gradient sample. The filtration $\mathcal F_r$ denotes all information available at the start of round $r$, before $\mathcal S_r$ and the round's new gradient samples are drawn. In particular, $x^r$ and the round-start reference operator $P^r$ are $\mathcal F_r$-measurable.

Every $f_i$ is assumed $L$-smooth:

$$
\|\nabla f_i(x)-\nabla f_i(y)\|
\le L\|x-y\|
\qquad\text{for all }x,y.
$$

For vectors, $\|\cdot\|$ is the Euclidean norm; for matrices, it is the spectral/operator norm induced by the Euclidean vector norm. The matrix $I$ is the $d\times d$ identity, and $A\preceq B$ means that $B-A$ is positive semidefinite. "Almost surely" means that the stated pathwise inequality holds with probability one, not merely after taking expectations. Finally, an unqualified sum $\sum_{i,k}$ means $\sum_{i\in\mathcal S_r}\sum_{k=0}^{K-1}$.

## 2. Operator model and drift

At local step $(r,k)$, client $i$ applies a symmetric linear operator $P_i^{r,k}$ to its stochastic gradient. There is a round-start reference operator $P^r$, known before round-$r$ sampling, and constants $0<m\le M$ such that, almost surely,

$$
mI\preceq P_i^{r,k}\preceq MI,
\qquad
mI\preceq P^r\preceq MI.
$$

Unlike the earlier manuscript, the revised proof does not need a Lipschitz operator $P_\Theta(v)$ in an abstract preconditioner state $\Theta$, nor a uniform stochastic-gradient second-moment bound $G^2$. It works directly with matrix operator norms.

The drift assumption is stated at indices $k=1,\ldots,K$:

$$
d_+^r
:=
\frac{1}{SK}
\sum_{i\in\mathcal S_r}\sum_{k=1}^{K}
\left\|P_i^{r,k}-P^r\right\|^2
\le \widehat D^r
\quad\text{almost surely}.
$$

The updates, however, apply operators at $k=0,\ldots,K-1$. The corresponding quantity is

$$
d_-^r
:=
\frac{1}{SK}
\sum_{i\in\mathcal S_r}\sum_{k=0}^{K-1}
\left\|P_i^{r,k}-P^r\right\|^2.
$$

All drift bounds used below are **deterministic pathwise bounds**. This is stronger than a bound on $\mathbb E[d_\pm^r]$, and is essential when drift multiplies another random quantity.

## 3. Lemma A.6: Transfer to the applied indices

Define the initial and terminal discrepancies

$$
J_{r,0}
:=
\frac1S\sum_{i\in\mathcal S_r}
\left\|P_i^{r,0}-P^r\right\|^2,
\qquad
J_{r,K}
:=
\frac1S\sum_{i\in\mathcal S_r}
\left\|P_i^{r,K}-P^r\right\|^2.
$$

Canceling the common terms at $k=1,\ldots,K-1$ gives the exact identity

$$
d_-^r=d_+^r+\frac{J_{r,0}-J_{r,K}}{K}.
$$

Since $J_{r,K}\ge0$,

$$
d_-^r\le \widehat D^r+\frac{J_{r,0}}K.
$$

Consequently, one can use a deterministic applied-index bound $D^r$ as follows.

- **FedPAC:** round-start alignment gives $P_i^{r,0}=P^r$, hence $J_{r,0}=0$ and one may take
  $$D^r=\widehat D^r.$$
- **FedSOA:** no reset is imposed. If $C^r$ is a deterministic bound on $J_{r,0}$, one may take
  $$D^r=\widehat D^r+\frac{C^r}{K}.$$
  The spectral bounds always permit $C^r=(M-m)^2$.

Under only the uniform Assumption 5.5, with $\widehat D^r\le\bar D_P$, these choices become $D^r=\bar D_P$ for FedPAC and $D^r=\bar D_P+(M-m)^2/K$ for FedSOA. The initial-mismatch term for FedSOA cannot in general be discarded.

For a horizon $R$, define

$$
D_R:=\frac1R\sum_{r=0}^{R-1}D^r,
\qquad
\widehat D_R:=\frac1R\sum_{r=0}^{R-1}\widehat D^r,
\qquad
C_R:=\frac1R\sum_{r=0}^{R-1}C^r.
$$

Thus the default round-averaged choices are $D_R=\widehat D_R$ for FedPAC and $D_R=\widehat D_R+C_R/K$ for FedSOA.

## 4. Pathwise preconditioner-disagreement bound

For arbitrary vectors $u_i^{r,k}$, triangle and Cauchy–Schwarz inequalities give

$$
\boxed{
\begin{aligned}
&\left\|
\frac1{SK}\sum_{i,k}(P_i^{r,k}-P^r)u_i^{r,k}
\right\|^2\\
&\qquad\le
\left(
\frac1{SK}\sum_{i,k}\left\|P_i^{r,k}-P^r\right\|^2
\right)
\left(
\frac1{SK}\sum_{i,k}\left\|u_i^{r,k}\right\|^2
\right)\\
&\qquad\le
D^r\left(
\frac1{SK}\sum_{i,k}\left\|u_i^{r,k}\right\|^2
\right)
\quad\text{almost surely}.
\end{aligned}
}
$$

This is the revised replacement for the old state-Lipschitz disagreement lemma. Only after this pathwise inequality is established does the proof take expectations. In particular, it does **not** assert

$$
\mathbb E[XY]\le \mathbb E[X]\,\mathbb E[Y]
$$

for random drift $X$ and random gradient energy $Y$.

Even if every client uses the same vector $u$, different operators generally produce different directions. Conversely, identical operators eliminate this particular discrepancy, but do not eliminate disagreement caused by different local gradients or local trajectories.

## 5. Uniform client participation, sampling variance, and heterogeneity

### What "uniform without replacement" means

At the start of round $r$, condition on $\mathcal F_r$. The server chooses $\mathcal S_r$ uniformly from all $\binom NS$ subsets of exactly $S$ clients:

$$
\Pr(\mathcal S_r=\mathcal A\mid\mathcal F_r)
=\frac1{\binom NS}
\qquad
\text{for every }\mathcal A\subseteq\{1,\ldots,N\}
\text{ with }|\mathcal A|=S.
$$

"Uniform" therefore refers to the **client-selection probabilities**, not to the clients' datasets or gradients. "Without replacement" means that a client appears at most once in $\mathcal S_r$ within that round. Equivalently, every client has marginal participation probability $S/N$, but the $S$ selected clients are not independent draws: selecting one client changes the remaining pair-selection probabilities because there are no duplicates.

For example, with $N=4$ and $S=2$, each of the six subsets $\{1,2\},\{1,3\},\ldots,\{3,4\}$ has probability $1/6$. Each individual client participates with probability $1/2$, and each pair participates with probability $1/6$.

The selection distribution is the same whatever past history is revealed by $\mathcal F_r$. The proof uses this fresh one-round conditional selection directly; it does not need a separate cross-round independence argument or equal realized participation frequencies over the training run. Uniform probabilities do not imply that every client participates equally often in the realized sequence of rounds.

The wording **conditional on $\mathcal F_r$** matters. The model $x^r$, reference operator $P^r$, and vectors such as $\nabla f_i(x^r)$ can be random from the perspective of the entire training run, but they are treated as known constants when averaging over the new choice of $\mathcal S_r$.

### The finite-population sampling identity

Let $v_1,\ldots,v_N$ be $\mathcal F_r$-measurable vectors and define their full-client mean

$$
\bar v:=\frac1N\sum_{i=1}^N v_i.
$$

For example, the proof uses $v_i=d_i^r=\nabla f_i(x^r)-\nabla f(x^r)$. Uniform sampling is unbiased for the full-client mean:

$$
\mathbb E\!\left[
\frac1S\sum_{i\in\mathcal S_r}v_i\;\middle|\;\mathcal F_r
\right]=\bar v.
$$

Its exact mean-square fluctuation is

$$
\boxed{
\mathbb E\!\left[
\left\|\frac1S\sum_{i\in\mathcal S_r}v_i-\bar v\right\|^2
\;\middle|\;\mathcal F_r
\right]
=
\rho_S\frac1N\sum_{i=1}^N\|v_i-\bar v\|^2,
}
$$

where

$$
\rho_S=
\begin{cases}
\dfrac{N-S}{S(N-1)},&N>1,\\[4pt]
0,&N=1.
\end{cases}
$$

Taking another expectation and using the tower property gives the same identity for the unconditional expectations of square-integrable random vectors; this is the form used later in the proof.

### Why the factor $\rho_S$ appears

To make the finite-population calculation transparent, let $I_i:=\mathbf 1\{i\in\mathcal S_r\}$ and $w_i:=v_i-\bar v$, where $\mathbf 1\{\cdot\}$ equals one when its condition is true and zero otherwise. Then $\sum_{i=1}^N w_i=0$ and

$$
\frac1S\sum_{i\in\mathcal S_r}v_i-\bar v
=\frac1S\sum_{i=1}^N I_iw_i.
$$

Uniform participation without replacement gives

$$
\mathbb E[I_i\mid\mathcal F_r]=\Pr(i\in\mathcal S_r\mid\mathcal F_r)=\frac SN
$$

and, for $i\ne j$,

$$
\mathbb E[I_iI_j\mid\mathcal F_r]
=\Pr(i,j\in\mathcal S_r\mid\mathcal F_r)
=\frac{S(S-1)}{N(N-1)}.
$$

Consequently,

$$
\begin{aligned}
&\mathbb E\!\left[
\left\|\frac1S\sum_{i=1}^N I_iw_i\right\|^2
\;\middle|\;\mathcal F_r\right]\\
&\quad=\frac1{S^2}\left[
\frac SN\sum_{i=1}^N\|w_i\|^2
+\frac{S(S-1)}{N(N-1)}
\sum_{i\ne j}\langle w_i,w_j\rangle
\right].
\end{aligned}
$$

Since

$$
0=\left\|\sum_{i=1}^N w_i\right\|^2
=\sum_{i=1}^N\|w_i\|^2+
\sum_{i\ne j}\langle w_i,w_j\rangle,
$$

we have $\sum_{i\ne j}\langle w_i,w_j\rangle=-\sum_i\|w_i\|^2$. Substitution gives the coefficient $(N-S)/(SN(N-1))$ multiplying $\sum_i\|w_i\|^2$, which is exactly $\rho_S$ multiplying the full-population average $(1/N)\sum_i\|w_i\|^2$.

Two boundary cases provide a useful check:

- **Full participation, $S=N$:** every client is selected, so the sample mean equals $\bar v$ deterministically and $\rho_N=0$.
- **One participating client, $S=1<N$:** the selected client is uniform over the $N$ clients, the variance is the ordinary finite-population variance, and $\rho_1=1$.

This identity makes no independence assumption between client datasets, gradients, noise variables, or entire local trajectories. It uses only the joint probabilities of the selection indicators $I_i$ and the algebraic identity $\sum_iw_i=0$. In particular, it cannot automatically be applied to path-dependent quantities such as $\ell_i^{r,k}$ or $g_i^{r,k}$ after conditioning only on $\mathcal F_r$: those are not generally $\mathcal F_r$-measurable fixed vectors. The required local stochastic-noise averages are handled separately by conditional unbiasedness and martingale orthogonality.

The gradient-heterogeneity assumption is

$$
\frac1N\sum_{i=1}^N
\left\|\nabla f_i(x)-\nabla f(x)\right\|^2
\le\sigma_g^2.
$$

The revised proofs use the abbreviations

$$
V:=M^2\left(\frac{\sigma^2}{SK}+\rho_S\sigma_g^2\right),
\qquad
B:=\sigma^2+\sigma_g^2,
\qquad
B_\chi:=\sigma_g^2+\chi\sigma^2.
$$

Here $\sigma^2$ is the conditional stochastic-gradient variance. Set $\chi=0$ when every applied operator $P_i^{r,k}$ is fixed before its **current** gradient sample is revealed; set $\chi=1$ in the general current-sample-dependent case. Thus $B_0=\sigma_g^2$ and $B_1=\sigma_g^2+\sigma^2$.

## 6. Lemma A.9: Exact bias–noise decomposition

Define

$$
q^r:=\frac1{SK}\sum_{i,k}P_i^{r,k}g_i^{r,k},
\qquad
g^r:=\nabla f(x^r),
$$

and, for every local pair $(i,k)$,

$$
d_i^r:=\nabla f_i(x^r)-g^r,
$$

$$
\ell_i^{r,k}:=\nabla f_i(x_i^{r,k})-\nabla f_i(x^r),
\qquad
\varepsilon_i^{r,k}:=g_i^{r,k}-\nabla f_i(x_i^{r,k}).
$$

The stochastic gradient therefore satisfies the exact identity

$$
g_i^{r,k}=g^r+d_i^r+\ell_i^{r,k}+\varepsilon_i^{r,k}.
$$

Multiplication by $P_i^{r,k}$ and averaging give

$$
q^r=A^r g^r+b^r+c^r+s^r+w^r,
$$

where

$$
A^r:=\frac1{SK}\sum_{i,k}P_i^{r,k},
\qquad
mI\preceq A^r\preceq MI,
$$

$$
b^r:=\frac1{SK}\sum_{i,k}P_i^{r,k}\ell_i^{r,k},
\qquad
c^r:=\frac1{SK}\sum_{i,k}(P_i^{r,k}-P^r)d_i^r,
$$

$$
s^r:=P^r\frac1S\sum_{i\in\mathcal S_r}d_i^r,
\qquad
w^r:=\frac1{SK}\sum_{i,k}P_i^{r,k}\varepsilon_i^{r,k}.
$$

The local-trajectory term $b^r$ is explicit; there is no attempted cancellation between gradients evaluated at $x_i^{r,k}$ and $x^r$.

### Predictable operators: $\chi=0$

If $P_i^{r,k}$ is measurable before its current sample, set

$$
e^r:=b^r+c^r,
\qquad
n^r:=s^r+w^r.
$$

Conditional unbiasedness and martingale orthogonality imply $\mathbb E[n^r\mid\mathcal F_r]=0$ and $\mathbb E\|w^r\|^2\le M^2\sigma^2/(SK)$. No independence of the whole trajectory-dependent noise sequence is required.

### General operators: $\chi=1$

If the applied operator can depend on its current sample, split

$$
w^r=w_0^r+t^r,
$$

with

$$
w_0^r:=P^r\frac1{SK}\sum_{i,k}\varepsilon_i^{r,k},
\qquad
t^r:=\frac1{SK}\sum_{i,k}(P_i^{r,k}-P^r)\varepsilon_i^{r,k}.
$$

Now set

$$
e^r:=b^r+c^r+t^r,
\qquad
n^r:=s^r+w_0^r.
$$

Only the reference-preconditioned noise $w_0^r$ is declared zero-mean. The possibly systematic current-sample term $t^r$ remains in the bias.

### Resulting bounds

In either case,

$$
q^r=A^r\nabla f(x^r)+e^r+n^r,
$$

$$
\mathbb E[n^r\mid\mathcal F_r]=0,
\qquad
\mathbb E\|n^r\|^2\le V.
$$

Write

$$
G^r:=\mathbb E\|\nabla f(x^r)\|^2,
\qquad
U^r:=\mathbb E\left[
\frac1{SK}\sum_{i,k}\|x_i^{r,k}-x^r\|^2
\right],
\qquad
E_r:=\mathbb E\|e^r\|^2.
$$

Smoothness, the pathwise disagreement bound, and the sampling identities yield

$$
\boxed{
E_r\le4M^2L^2U^r+4D^rB_\chi.
}
$$

More sharply, the two cases separately give

$$
E_r\le2M^2L^2U^r+2D^r\sigma_g^2
\quad(\chi=0),
$$

$$
E_r\le3M^2L^2U^r+3D^r(\sigma_g^2+\sigma^2)
\quad(\chi=1).
$$

The common bound is simply a convenient relaxation. Finally,

$$
Q^r:=\mathbb E\|q^r\|^2
\le3M^2G^r+3E_r+3V.
$$

No cross term involving $A^r$ or $e^r$ is discarded on the grounds of independence, because neither need be independent of $n^r$.

## 7. What alignment does—and does not—imply

Round-start FedPAC alignment implies only $J_{r,0}=0$. It does not by itself imply $D^r=0$, because the operators may drift at later local steps.

If $P_i^{r,k}=P^r$ for every applied index, then $d_-^r=0$, so the disagreement terms $c^r$ and $t^r$ vanish. The local-trajectory term $b^r$, client-sampling fluctuation $s^r$, and legitimate stochastic noise remain. Thus exact operator alignment is not equivalent to an unbiased or heterogeneity-free averaged update.

The persistent bias $D^rB_\chi$ also explains why simply averaging a previous global direction cannot cancel arbitrary preconditioning bias. Appendix D of the revised manuscript supplies an explicit nonstationary example; see the [FedPAC proof](03-fedpac-convergence.md).

## Source-fidelity notes

- The revised manuscript removes the old Proposition F.1/Theorem F.2 presentation and replaces it with the direct matrix inequalities above. The earlier concern about factoring a product of random expectations is addressed by the **pathwise** drift assumption and Lemma A.6.
- Predictability is now stated explicitly. Boundedness of $P_i^{r,k}$ alone is not used to claim $\mathbb E[P_i^{r,k}\varepsilon_i^{r,k}]=0$.
- The difference between indices $1,\ldots,K$ in the drift assumption and $0,\ldots,K-1$ in the updates is now accounted for exactly, including FedSOA's possible initial mismatch.
- These results concern the idealized linear, symmetric positive-definite operator model. Synchronizing an optimizer's internal state need not synchronize its induced update operator, and the practical SOAP, Sophia, and Muon updates require separate verification before these bounds apply.
