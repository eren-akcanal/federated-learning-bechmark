# Research note: FedPAC_Muon under extreme label skew

**Status:** Diagnostic and theory-development note, **not an established convergence theorem**. It investigates the empirical observation that FedPAC_Muon can perform substantially worse than FedAvg, FedProx, and FedPAC_AdamW on CIFAR-10 when every client observes only 1–3 of the 10 classes.

**Source and scope:** The practical update follows FedPAC_Muon in Appendix H.2 of the [revised manuscript](../texts/taming_precond.txt). The exact FedPAC correction algebra is related to [Proof 3](03-fedpac-convergence.md), but the linear, symmetric positive-definite assumptions in the revised convergence theorem do not directly cover practical Muon. For the distinct FedMuon algorithm of Takezawa et al., which corrects momentum **before** applying the LMO, see the [comparative note](05-fedmuon-pre-lmo-correction-label-skew.md).

## 1. Question and limitations of the existing bound

The objective is to explain a failure observed specifically for **FedPAC_Muon**, including momentum synchronization and global-direction correction—not merely for local Muon with model averaging.

In the idealized FedPAC analysis, heterogeneity is summarized by

$$
\frac1N\sum_{i=1}^N
\|\nabla f_i(x)-\nabla f(x)\|^2
\le \sigma_g^2,
$$

and the convergence upper bound retains a possible drift–heterogeneity penalty

$$
\frac{D_RB_\chi}{m^2},
\qquad
B_\chi=\sigma_g^2+\chi\sigma^2.
$$

This suggests a general mechanism: heterogeneous client directions combined with preconditioner drift can create a systematic bias that need not vanish with the stepsize. It does **not** yet explain the observed Muon failure, for four reasons:

1. The idealized observation is $P_i^{r,k}g_i^{r,k}$, with a linear, symmetric positive-definite $P_i^{r,k}$. Muon uses momentum followed by a nonlinear matrix transformation.
2. A larger upper bound does not imply failure. A trajectory-specific argument or lower-bound construction is needed to establish nonstationarity or degradation.
3. Label skew does not mathematically guarantee a larger $\sigma_g^2$ without assumptions on the model and data. The uniform bound over all $x$ may also be very loose.
4. The theory bounds average expected stationarity of the training objective, not final test accuracy, class calibration, or a ranking between optimizers.

Thus simply substituting “1–3 classes per client” into $\sigma_g^2$ is not a sufficient explanation.

## 2. Practical FedPAC_Muon notation

Write $G_i^{r,k}$ for one matrix-shaped block of client $i$'s stochastic gradient. At round start, participating clients receive a common momentum reference:

$$
M_i^{r,0}=M_G^r.
$$

After computing the local gradient, the client updates momentum and applies $s$ Newton–Schulz iterations:

$$
M_i^{r,k+1}=\mu M_i^{r,k}+(1-\mu)G_i^{r,k},
$$

$$
U_i^{r,k}=\operatorname{NS}_s\!\left(M_i^{r,k+1}\right).
$$

Each matrix block is scaled and the blocks are assembled into a parameter-space direction $d_i^{r,k}$. Block indices are suppressed for readability. The local update is

$$
x_i^{r,k+1}
=x_i^{r,k}-\eta\left[(1-\beta)d_i^{r,k}+\beta h^r\right],
\qquad 0\le\beta<1.
$$

At round end, the server averages the terminal momentum matrices:

$$
M_G^{r+1}=\frac1S\sum_{i\in\mathcal S_r}M_i^{r,K}.
$$

Define the normalized average of the actual local directions:

$$
q_{\mathrm M}^r
:=\frac1{SK}\sum_{i\in\mathcal S_r}\sum_{k=0}^{K-1}d_i^{r,k}.
$$

Summing the local displacements gives the exact identities

$$
\boxed{h^{r+1}=\beta h^r+(1-\beta)q_{\mathrm M}^r,}
$$

and

$$
\boxed{x^{r+1}=x^r-\gamma h^{r+1},}
$$

with $\gamma=\eta K$ under direct averaging of returned displacements. A separately parameterized server update may use another $\gamma$. These identities follow from displacement bookkeeping and remain valid despite the nonlinearity of Muon.

## 3. What can—and cannot—be reused from FedPAC theory

The correction recursion can be unrolled from $h^0=0$ as

$$
h^{r+1}
=(1-\beta)\sum_{j=0}^{r}\beta^j q_{\mathrm M}^{r-j}.
$$

Therefore $h^{r+1}$ is an exponential average of earlier local-direction observations. It can attenuate zero-mean fluctuations, but it cannot generally remove a systematic direction error. If the observations were constant at $q_{\mathrm M}^r=q_{\mathrm b}$ for all retained history, the recursion would preserve that same bias:

$$
q_{\mathrm M}^r=q_{\mathrm b}
\quad\Longrightarrow\quad
h^{r+1}=\beta h^r+(1-\beta)q_{\mathrm b}.
$$

In particular, $h^r=q_{\mathrm b}$ is a fixed point of the direction recursion.

The auxiliary-iterate and telescoping algebra in Appendix C can potentially be reused after supplying estimates for the **actual** observation $q_{\mathrm M}^r$. What cannot be imported automatically is Lemma A.9's decomposition

$$
q^r=A^r\nabla f(x^r)+e^r+n^r,
\qquad mI\preceq A^r\preceq MI,
$$

because practical Muon does not generally provide such an SPD matrix $A^r$ or the associated coercivity and drift bounds.

Round-start momentum synchronization removes the initial **momentum-state mismatch**

$$
M_i^{r,0}-M_G^r=0.
$$

It does not imply that the effective local update operators agree after new gradients arrive, and it does not justify setting the ideal model's operator drift $D^r$ to zero.

## 4. Candidate mechanism: nonlinear normalized-direction bias

The essential algebraic issue is

$$
\boxed{
\frac1S\sum_{i\in\mathcal S_r}\operatorname{NS}_s(M_i)
\ne
\operatorname{NS}_s\!\left(\frac1S\sum_{i\in\mathcal S_r}M_i\right)
\quad\text{in general}.
}
$$

Consequently, averaging terminal momentum does not reproduce momentum whose transformation equals the average local direction. Under extreme label skew, client gradients and momenta can encode different class-specific directions; the nonlinear transformation can magnify the difference between these two aggregation orders.

There are two related hypotheses:

- **Nonlinear aggregation error:** averaging separately normalized local matrix directions differs substantially from normalizing the aggregate momentum.
- **Persistent magnitude near small aggregate gradients:** spectral normalization can keep directions appreciable even when raw global-gradient magnitudes are small. Small or cancelling gradients therefore need not lead to correspondingly small local updates.

These are hypotheses to test, not conclusions established by the revised manuscript.

### A toy nonzero-update example at zero aggregate gradient

A simple scalar example demonstrates the bookkeeping issue. Take three equally weighted clients, full participation, $K=1$, zero initial momentum, $\mu=0$, and no block scaling. Suppose the full-batch local gradients at the current common model are

$$
G_1=2a,\qquad G_2=G_3=-a,
\qquad a>0,
$$

so that

$$
\frac13(G_1+G_2+G_3)=0.
$$

For exact orthogonalization of a nonzero scalar, $\operatorname{Ortho}(z)=\operatorname{sign}(z)$. With $\mu=0$, the local normalized directions are therefore $\operatorname{sign}(G_i)$. The average actual direction is

$$
q_{\mathrm M}
=\frac13\left[\operatorname{sign}(2a)
+2\operatorname{sign}(-a)\right]
=-\frac13.
$$

If this is the first round and $h^0=0$, then

$$
h^1=-\frac{1-\beta}{3}\ne0,
\qquad
x^1=x^0+\frac{\gamma(1-\beta)}3.
$$

Thus the global model moves although the ordinary average gradient is zero. An unnormalized first-step full-participation FedSGD update would be zero in this toy setting. This is an existential counterexample to deriving coercive descent from ordinary average-gradient coercivity alone; it is not a model of CIFAR-10 or a proof that the empirical run fails for this reason.

The example also does **not** establish Muon's inferiority to AdamW: a zero-momentum coordinatewise normalizer can produce the same sign effect in one dimension. Any explanation of the observed ranking must compare their matrix-level and coordinatewise behavior in the actual network.

## 5. A possible Muon-specific analytical formulation

A useful starting point is to choose a reference global direction $d_{\mathrm{ref}}^r$ and decompose the actual observation as

$$
q_{\mathrm M}^r=d_{\mathrm{ref}}^r+e_{\mathrm M}^r+n_{\mathrm M}^r,
$$

where $n_{\mathrm M}^r$ is a genuinely conditional-zero-mean stochastic component and $e_{\mathrm M}^r$ contains all residual systematic errors.

For a convergence proof, one would need conditions such as

$$
\left\langle\nabla f(x^r),d_{\mathrm{ref}}^r\right\rangle
\ge c_0\|\nabla f(x^r)\|^2,
$$

$$
\|d_{\mathrm{ref}}^r\|\le C_0\|\nabla f(x^r)\|,
$$

together with explicit bounds on $e_{\mathrm M}^r$, $q_{\mathrm M}^r$, and local trajectories. Unlike coercivity of a bounded SPD operator, the first condition is not automatic for a Newton–Schulz-transformed global momentum direction.

The systematic error can be studied through blockwise components such as

$$
e_{\mathrm{het}}:\quad
\text{class-specific round-start momentum differences},
$$

$$
e_{\mathrm{traj}}:\quad
\text{errors induced by different local models and gradient histories},
$$

$$
e_{\mathrm{NS}}:\quad
\text{noncommutation of momentum averaging and Newton--Schulz normalization},
$$

and any additional sampling contribution. These labels describe a proposed decomposition, not four already-proved independent terms.

An upper bound on these errors would still provide only a sufficient convergence result. To explain actual failure, a matching lower-bound example or trajectory-specific nonzero-bias demonstration is needed.

## 6. Optimization failure versus evaluation failure

Before attributing the result to optimization bias, distinguish the server training objective from the evaluation target. Under equally client-weighted averaging,

$$
f(x)=\frac1N\sum_{i=1}^N f_i(x),
$$

classes do not necessarily receive equal weight when clients possess different class subsets and sample counts. Optimizing $f$ successfully therefore need not maximize class-balanced test accuracy.

Record both sets of quantities:

- global training loss over all training clients and classes, plus a full-data gradient norm when feasible;
- held-out overall accuracy, per-class recall, class-confusion matrices, and calibration;
- classifier-head losses separately from representation-layer losses;
- training and final-horizon update magnitudes.

If global training optimization is comparable but overall test accuracy is poor, class weighting, generalization, or calibration may be central. If global training loss and full-data stationarity are also worse, direction bias and ineffective optimization become stronger explanations.

## 7. Controlled experiments that identify the mechanism

### Reduce the mechanisms active in one round

Use full participation $S=N$, $K=1$, and $h^0=0$ as a controlled ablation. This removes client-sampling fluctuation, within-round local-trajectory drift, and initial momentum mismatch. It does not remove nonlinear differences between class-specific normalized directions.

Compare the following settings while reporting learning-rate sensitivity for each:

1. **$K=1$ versus the usual $K$:** recovery with one step implicates subsequent within-round trajectory and momentum drift.
2. **$\beta=0$ versus the usual $\beta$:** this retains momentum alignment but disables correction. Recovery at $\beta=0$ implicates propagation or reinforcement through $h^r$.
3. **No momentum alignment, with correction retained:** separates state synchronization from direction correction.
4. **Raw momentum instead of Newton–Schulz directions, with the same FedPAC synchronization and correction:** isolates the matrix normalization mechanism.
5. **Full-batch versus mini-batch gradients:** separates deterministic class heterogeneity from stochastic-gradient noise.

Ablation outcomes do not by themselves prove causality, but they sharply restrict possible explanations.

### Measure nonlinear direction error

For corresponding parameter blocks and local steps, measure

$$
\mathcal E_{\mathrm{NS}}
:=\left\|
\frac1S\sum_{i\in\mathcal S_r}\operatorname{NS}_s(M_i)
-\operatorname{NS}_s\!\left(\frac1S\sum_{i\in\mathcal S_r}M_i\right)
\right\|_F.
$$

Also record

$$
\left\|\mathbb E[q_{\mathrm M}^r\mid\mathcal F_r]\right\|,
\qquad
\|\nabla f(x^r)\|,
\qquad
\|h^r\|,
$$

and the directional alignment

$$
\left\langle\nabla f(x^r),
\mathbb E[q_{\mathrm M}^r\mid\mathcal F_r]\right\rangle.
$$

A large $\|q_{\mathrm M}^r\|$ or $\|h^r\|$ while $\|\nabla f(x^r)\|$ is small would be direct evidence of persistent direction error. Negative or near-zero alignment would challenge the descent interpretation. Cross-client direction cosines, singular spectra, momentum cosines, and classifier-versus-representation measurements would localize the effect further.

## 8. Interpreting the optimizer comparison

- **FedAvg with ordinary local SGD** has simpler aggregation of unnormalized local displacements. Its full-participation first step has no nonlinear-normalization mismatch, although later local steps can still suffer client drift.
- **FedProx** penalizes departure from the round-start model, which can limit local trajectory drift. Its observed advantage does not by itself identify which Muon error is controlled.
- **FedPAC_AdamW** uses coordinatewise diagonal normalization rather than whole-matrix spectral normalization. This may preserve averaging behavior differently, but standard AdamW also has momentum, nonlinear state dependence, and decoupled weight decay. Its better result does not make it covered by the idealized theorem or prove that normalization is harmless.
- **FedPAC_Muon** combines momentum-state aggregation, matrix nonlinear normalization, and direction correction. These components must be separated experimentally before assigning the failure to any one of them.

## 9. Immediate theoretical target

The first rigorous target is a small FedPAC_Muon example under label-skew structure showing that

$$
\nabla f(x^r)=0
\quad\text{does not imply}\quad
q_{\mathrm M}^r=0,
$$

and tracking the resulting nonzero correction through

$$
h^{r+1}=\beta h^r+(1-\beta)q_{\mathrm M}^r.
$$

The scalar construction above already demonstrates the abstract normalized-direction issue. A more relevant matrix example should then capture non-collinear class-specific gradient blocks and distinguish matrix spectral normalization from AdamW's coordinatewise normalization. Finally, the same setting should be tested on all compared algorithms; otherwise it cannot explain the empirical ranking.

The broad conclusion is therefore limited but precise:

> Existing FedPAC theory supplies exact bias-propagation algebra and a general warning that alignment need not remove systematic direction error. A new Muon-specific nonlinear-direction analysis is required to characterize the observed FedPAC_Muon failure under extreme label skew.
