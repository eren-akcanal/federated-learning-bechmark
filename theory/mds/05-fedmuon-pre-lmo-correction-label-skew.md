# Research note: Takezawa et al.'s FedMuon, its difference from FedPAC_Muon, and extreme label skew

**Status:** Comparative and diagnostic note. It explains results reported in [*FedMuon: Federated Learning with Bias Corrected LMO-Based Optimization*](../texts/fedmuon.txt) (Takezawa, Koloskova, Jiang, and Stich, arXiv:2509.26337v1) and relates them to the empirical FedPAC_Muon problem studied in the [companion note](04-fedpac-muon-label-skew.md). It does not transfer FedMuon's convergence guarantees to FedPAC_Muon.

## 1. Bottom line

The paper provides a **real and relevant clue**, but not a complete explanation of the observed CIFAR-10 ranking.

Its main insight is that local normalized directions can be systematically wrong under client heterogeneity:

$$
\frac1N\sum_{i=1}^N\operatorname{lmo}(M_i)
\ne
\operatorname{lmo}\!\left(\frac1N\sum_{i=1}^N M_i\right)
$$

in general. The paper proves that **LocalMuon**, which normalizes uncorrected client momenta and then averages the resulting local models, can remain stuck at a nonstationary point. It then proposes **FedMuon**, a different algorithm that applies SCAFFOLD-style client correction **before** the LMO:

$$
\boxed{
Z_i=M_i-C_i+C,
\qquad
D_i=\operatorname{lmo}(Z_i).
}
$$

By contrast, FedPAC_Muon first computes local Muon directions and then adds a shared global-direction correction **outside** the nonlinear transformation:

$$
\boxed{
d_i=\operatorname{NS}_s(M_i),
\qquad
\text{local correction}=(1-\beta)d_i+\beta h^r.
}
$$

These are not interchangeable corrections. The pre-LMO correction can make the inputs to clients' nonlinear transformations approximately represent a common global gradient. A shared post-normalization direction has no general way to undo client-specific bias already introduced by normalization.

There is also a precise, limited transfer of the paper's counterexample: with full participation, one local step, zero initial momentum, and **zero retention of old momentum** ($\mu=0$ in the FedPAC_Muon notation), FedPAC_Muon reduces to the same uncorrected normalized updates on the paper's example and remains stuck there for every $\beta$. For $\mu>0$, multiple local steps, or partial participation, that conclusion does not follow automatically.

Thus the paper:

- strongly supports investigating **nonlinear normalization bias** as a mechanism;
- directly proves a failure for LocalMuon and for one restricted FedPAC_Muon configuration;
- suggests a concrete alternative to test on the 1–3-class partition;
- does **not** prove that the usual FedPAC_Muon configuration must fail, does not analyze that algorithm, and does not explain why FedPAC_AdamW performs better.

## 2. LMO convention and the three different methods

For a matrix or vector $Z$, the paper defines

$$
\operatorname{lmo}(Z)
:=\operatorname*{arg\,min}_{\|Y\|\le1}\langle Z,Y\rangle,
$$

and writes the local parameter update with a plus sign:

$$
X\longleftarrow X+\eta\operatorname{lmo}(Z).
$$

For the spectral norm and nonzero $Z=U\Sigma V^\top$, the exact output is $-UV^\top$. Practical Muon instead uses a positive orthogonalized direction $UV^\top$ and subtracts it. Thus, apart from approximation and scaling, the sign correspondence is

$$
\operatorname{NS}(Z)\simeq-\operatorname{lmo}_{\mathrm{Muon}}(Z).
$$

In one dimension, $\operatorname{lmo}(z)=-\operatorname{sign}(z)$ for $z\ne0$.

### 2.1 LocalMuon: normalize each uncorrected client momentum

The paper's LocalMuon retains a separate momentum state for every client, including while that client is not sampled:

$$
M_i^{r,k+1}
=(1-\alpha)M_i^{r,k}+\alpha G_i^{r,k},
$$

$$
X_i^{r,k+1}
=X_i^{r,k}+\eta\operatorname{lmo}\!\left(M_i^{r,k+1}\right).
$$

The server averages returned models. There is no control variate, no common round-start momentum, and no FedPAC global-direction correction.

Section 3 and Theorem 1 of the FedMuon paper concern **this algorithm**, not FedPAC_Muon.

### 2.2 FedMuon: client-specific correction before the LMO

FedMuon also keeps persistent client-specific momenta, but adds a control variate $C_i^r$ for each client and a global variate $C^r$. Their intended roles are

$$
C_i^r\approx\text{client }i\text{'s historical local gradient/momentum},
\qquad
C^r\approx\text{the global gradient/momentum}.
$$

The corrected local input and update are

$$
Z_i^{r,k+1}
=M_i^{r,k+1}-C_i^r+C^r,
$$

$$
\boxed{
X_i^{r,k+1}
=X_i^{r,k}+\eta\operatorname{lmo}\!\left(Z_i^{r,k+1}\right).
}
$$

After a participating client finishes its local steps, the algorithm sets

$$
C_i^{r+1}=M_i^{r,K}.
$$

Unsampled clients retain their previous $M_i$ and $C_i$. The global variate is incrementally updated over **all** $N$ clients:

$$
C^{r+1}
=C^r+\frac1N\sum_{i\in\mathcal S_r}
\left(C_i^{r+1}-C_i^r\right).
$$

Consequently,

$$
C^r=\frac1N\sum_{i=1}^N C_i^r.
$$

The correction occurs **inside the argument of the LMO**. If $M_i\approx C_i$ and their average is represented by $C$, then $Z_i$ is close to a shared global direction rather than an unrelated class-specific local direction. The proof still has to control momentum error, local trajectory error, and staleness from partial participation; the heuristic equality is not assumed to hold exactly.

### 2.3 FedPAC_Muon: synchronized momentum and correction after normalization

Using the notation from [the FedPAC_Muon note](04-fedpac-muon-label-skew.md), participating clients instead begin with synchronized momentum

$$
M_i^{r,0}=M_G^r,
$$

compute

$$
M_i^{r,k+1}=\mu M_i^{r,k}+(1-\mu)G_i^{r,k},
\qquad
d_i^{r,k}=\operatorname{NS}_s\!\left(M_i^{r,k+1}\right),
$$

and update

$$
x_i^{r,k+1}
=x_i^{r,k}-\eta\left[(1-\beta)d_i^{r,k}+\beta h^r\right].
$$

The server averages terminal momenta to form $M_G^{r+1}$. With

$$
q_{\mathrm M}^r
=\frac1{SK}\sum_{i\in\mathcal S_r}\sum_{k=0}^{K-1}d_i^{r,k},
$$

the correction and model updates satisfy

$$
h^{r+1}=\beta h^r+(1-\beta)q_{\mathrm M}^r,
\qquad
x^{r+1}=x^r-\gamma h^{r+1}.
$$

There are no persistent client-specific $C_i$ variates, and $h^r$ is not subtracted from $M_i$ before Newton–Schulz normalization.

### 2.4 Structural comparison

| Feature | LocalMuon | FedMuon (Takezawa et al.) | FedPAC_Muon |
|---|---|---|---|
| Momentum state | Persistent per client | Persistent per client | Synchronized from a global average |
| Client-specific memory | Momentum only | Momentum and $C_i$ | No $C_i$ control variate |
| Correction before nonlinear normalization | No | **Yes: $M_i-C_i+C$** | No |
| Correction after nonlinear normalization | No | No | **Yes: $(1-\beta)d_i+\beta h$** |
| Purpose of global state | Model averaging only | Estimate a common global gradient | Average past normalized directions and momentum |
| Main result in the FedMuon paper | Nonconvergence counterexample | Convergence with exact or inexact LMO | Not analyzed |

The decisive distinction is therefore **pre-normalization client-specific correction versus post-normalization shared-direction correction**, not merely the presence or absence of something called “bias correction.”

## 3. Why pre-LMO correction can address normalization bias

Averaging after a nonlinear map is problematic because local normalized directions can have signs or matrix orientations that disagree even when their unnormalized momenta contain useful global information.

FedMuon does not make the LMO linear. Instead, it changes what is being normalized. Ideally, a freshly updated control variate captures the persistent client-specific part of $M_i$, leaving

$$
M_i-C_i+C
\approx C
\approx\text{a global direction}.
$$

The LMO then acts on approximately aligned global inputs. Its dual-norm property gives, for an exact LMO,

$$
\langle Z,\operatorname{lmo}(Z)\rangle=-\|Z\|_\star.
$$

This is a descent property **for the corrected input $Z$**, not automatically for each uncorrected $M_i$ and not automatically for the average of arbitrary local normalized outputs.

Under fixed extreme label skew, the client-specific part may be persistent: a client that always sees the same one to three classes can repeatedly produce a similar class-specific momentum direction. A per-client $C_i$ can retain information about that recurring direction across rounds. FedPAC_Muon's single shared $h^r$ contains no explicit client identity and is applied only after each client has normalized its own momentum. This makes the pre-LMO construction especially relevant to the observed setting, although it does not prove that it will improve accuracy.

The momentum-synchronization mechanisms are also different. FedPAC_Muon removes round-start momentum mismatch by assigning the same $M_G^r$ to every participating client. FedMuon intentionally retains each client's state and uses control variates to relate those different states to a global estimate. Replacing one mechanism by the other changes the algorithm; they should not be treated as equivalent implementations of SCAFFOLD.

## 4. The LocalMuon counterexample and its implications for FedPAC_Muon and FedPAC_AdamW

### 4.1 The paper's two-quadratic example

Theorem 1 uses two clients, one local step, full participation, one scalar parameter, zero initial momenta, and

$$
f_1(x)=\frac{x^2}{2},
\qquad
f_2(x)=\frac{(x+a)^2}{2},
\qquad a>0.
$$

The global objective and its unique minimizer are

$$
f(x)=\frac{f_1(x)+f_2(x)}2,
\qquad
x^\star=-\frac a2.
$$

Initialize

$$
x^0=-\frac a4,
\qquad M_1^0=M_2^0=0.
$$

The local gradients at $x^0$ are

$$
\nabla f_1(x^0)=-\frac a4,
\qquad
\nabla f_2(x^0)=\frac{3a}{4},
$$

so

$$
\nabla f(x^0)=\frac a4\ne0.
$$

After the first momentum update,

$$
M_1^1=-\frac{\alpha a}{4},
\qquad
M_2^1=\frac{3\alpha a}{4}.
$$

LocalMuon therefore applies opposite normalized directions:

$$
\operatorname{lmo}(M_1^1)=1,
\qquad
\operatorname{lmo}(M_2^1)=-1,
$$

and their average displacement is zero. Subsequent rounds preserve the signs, so $x^r=x^0$ for every round despite $\nabla f(x^r)=a/4$. This rigorously demonstrates a nonstationarity floor caused by normalized local updates in a heterogeneous problem.

The example uses heterogeneous quadratic losses, not a classification simulator. Label skew is one possible source of heterogeneous losses, but the theorem does not show that every label-skewed problem has this sign pattern.

### 4.2 Why FedMuon escapes this particular fixed point

Initially, $C_1^0=C_2^0=C^0=0$, so FedMuon also has zero displacement in its first round. It then stores

$$
C_1^1=-\frac{\alpha a}{4},
\qquad
C_2^1=\frac{3\alpha a}{4},
\qquad
C^1=\frac{\alpha a}{4}.
$$

If the model remained at $x^0$, the next uncorrected momenta would be

$$
M_1^2=-\frac{ca}{4},
\qquad
M_2^2=\frac{3ca}{4},
\qquad
c:=\alpha(2-\alpha).
$$

The corrected LMO inputs become

$$
\begin{aligned}
Z_1
&=M_1^2-C_1^1+C^1
=\frac{\alpha^2a}{4}>0,\\
Z_2
&=M_2^2-C_2^1+C^1
=\frac{\alpha(4-3\alpha)a}{4}>0.
\end{aligned}
$$

Both LMO outputs now point in the same, descent-consistent direction. For $\alpha=1$, in particular,

$$
Z_1=Z_2=\frac a4=\nabla f(x^0).
$$

This illustrates why the control variates are doing more than adding a common correction to already normalized directions: they change the signs of the inputs to the nonlinear operator.

The first-round zero displacement is also instructive. FedMuon is not claimed to eliminate every transient normalized-direction error from initialization. Its convergence bounds contain initialization-error terms controlled by $\sigma_0$; the guarantees concern the subsequent optimization process under appropriate stepsize choices.

### 4.3 Direct consequence for a restricted FedPAC_Muon configuration

Consider FedPAC_Muon on exactly the same example with

$$
S=N=2,
\qquad K=1,
\qquad h^0=0,
\qquad \mu=0.
$$

Here $\mu=0$ means that each new momentum equals the current gradient, so round-start momentum synchronization is overwritten immediately. The local normalized directions remain opposite at every round:

$$
q_{\mathrm M}^r
=\frac12\left[\operatorname{sign}\!\left(-\frac a4\right)
+\operatorname{sign}\!\left(\frac{3a}{4}\right)\right]=0.
$$

Therefore

$$
h^{r+1}=\beta h^r+(1-\beta)q_{\mathrm M}^r=0
$$

for every $\beta$, and the model remains at $x^0=-a/4$. In this restricted setting, the FedPAC correction never becomes active because the average normalized displacement that defines it is itself zero.

This is a **direct rigorous clue** for FedPAC_Muon, not merely an analogy. Its scope must nevertheless be stated exactly:

- it assumes no effective momentum memory ($\mu=0$);
- it uses full participation and one local step;
- it uses an exact scalar LMO/orthogonalization;
- it establishes existence of a bad heterogeneous problem, not failure of ordinary CIFAR-10 training;
- it does not cover $\mu>0$, where synchronized momentum can change subsequent local directions.

The companion note's separate three-client example shows a complementary possibility: normalized local directions can produce a **nonzero** update even at zero aggregate gradient. Together, the examples show that averaging normalized directions can cause both unwanted stagnation and unwanted movement.

### 4.4 FedPAC_AdamW with averaged momentum and second-moment states

Now consider FedPAC_AdamW under the requested assumption that **both AdamW state arrays are averaged** at the server and used to initialize every participating client in the next round. Write $b_1,b_2\in[0,1)$ for AdamW's momentum coefficients, reserving $\beta$ for FedPAC's correction coefficient. For each scalar coordinate,

$$
m_i^{r,k+1}
=b_1m_i^{r,k}+(1-b_1)g_i^{r,k},
$$

$$
v_i^{r,k+1}
=b_2v_i^{r,k}+(1-b_2)(g_i^{r,k})^2.
$$

Strictly, $v_i$ is an **uncentered second-moment accumulator**, not the centered statistical variance $\operatorname{Var}(g_i)$. At round start, the synchronized states are

$$
m_i^{r,0}=m_G^r,
\qquad
v_i^{r,0}=v_G^r,
$$

where $m_G^r$ and $v_G^r$ are the averages of the corresponding terminal states from the preceding round. With a common update counter $t$, the bias-corrected states and local direction are

$$
\widehat m_i=\frac{m_i}{1-b_1^t},
\qquad
\widehat v_i=\frac{v_i}{1-b_2^t},
$$

$$
\boxed{
d_{i,\mathrm A}
=\frac{\widehat m_i}{\sqrt{\widehat v_i}+\epsilon}.
}
$$

All nonlinear operations are coordinatewise. Ignoring decoupled weight decay for the moment, the FedPAC local update is

$$
x_i^{r,k+1}
=x_i^{r,k}-\eta\left[(1-\beta)d_{i,\mathrm A}^{r,k}+\beta h^r\right].
$$

Defining

$$
q_{\mathrm A}^r
:=\frac1{SK}\sum_{i\in\mathcal S_r}\sum_{k=0}^{K-1}d_{i,\mathrm A}^{r,k}
$$

gives the same exact bookkeeping identities as for Muon:

$$
h^{r+1}=\beta h^r+(1-\beta)q_{\mathrm A}^r,
\qquad
x^{r+1}=x^r-\gamma h^{r+1}.
$$

Averaging $m$ and $v$ does not make this direction linear in the local gradients. In general,

$$
\frac1S\sum_{i\in\mathcal S_r}
\frac{\widehat m_i}{\sqrt{\widehat v_i}+\epsilon}
\ne
\frac{\overline{\widehat m}}{\sqrt{\overline{\widehat v}}+\epsilon},
$$

where the bars denote averages over the selected clients. The current local gradient also changes both states after their round-start synchronization. Thus neither synchronization of both moments nor the outer FedPAC correction supplies an automatic stationarity guarantee.

### 4.5 FedPAC_AdamW on the same quadratic example

Use the same full-participation, one-local-step setting,

$$
S=N=2,
\qquad K=1,
\qquad h^0=0,
\qquad m_G^0=v_G^0=0,
$$

and initially set weight decay to zero. At the first AdamW update, bias correction is essential:

$$
\widehat m_i^1
=\frac{(1-b_1)g_i}{1-b_1}=g_i,
\qquad
\widehat v_i^1
=\frac{(1-b_2)g_i^2}{1-b_2}=g_i^2.
$$

Consequently, independently of $b_1$ and $b_2$,

$$
d_{i,\mathrm A}^1
=\frac{g_i}{|g_i|+\epsilon}.
$$

For $g_1=-a/4$ and $g_2=3a/4$, this gives

$$
d_{1,\mathrm A}^1=-\frac{a}{a+4\epsilon},
\qquad
d_{2,\mathrm A}^1=\frac{3a}{3a+4\epsilon}.
$$

There are two distinct cases.

**Case 1: $\epsilon=0$.** AdamW becomes exact sign normalization at the first step:

$$
d_{1,\mathrm A}^1=-1,
\qquad
d_{2,\mathrm A}^1=1,
\qquad
q_{\mathrm A}^0=0.
$$

Thus FedPAC_AdamW has exactly the same first-round cancellation as scalar FedPAC_Muon, despite averaging both moment and second-moment states. If additionally $b_1=b_2=0$, then every gradient update overwrites the synchronized states, the same cancellation occurs in every round, and

$$
q_{\mathrm A}^r=0,
\qquad
h^{r+1}=0,
\qquad
x^r=-\frac a4.
$$

Therefore coordinatewise AdamW normalization and averaging both optimizer states do **not** by themselves eliminate the paper's normalization-bias counterexample. The idealized FedPAC theorem does not rescue this case merely because AdamW's normalization is diagonal.

**Case 2: $\epsilon>0$.** Unequal gradient magnitudes no longer have equal normalized magnitudes. The average direction is

$$
\boxed{
\begin{aligned}
q_{\mathrm A}^0
&=\frac12\left(
-\frac{a}{a+4\epsilon}
+\frac{3a}{3a+4\epsilon}
\right)\\
&=\frac{4a\epsilon}{(a+4\epsilon)(3a+4\epsilon)}>0.
\end{aligned}
}
$$

It follows that

$$
h^1=(1-\beta)q_{\mathrm A}^0>0,
\qquad
x^1=-\frac a4-\gamma(1-\beta)q_{\mathrm A}^0.
$$

Because $\nabla f(x^0)=a/4>0$, this first displacement is in a descent-consistent direction whenever $\beta<1$ and $\gamma>0$. In this particular example, AdamW's positive numerical-stability constant breaks the exact sign symmetry that traps the $\epsilon=0$ method. For $\epsilon/a\longrightarrow0$, however,

$$
q_{\mathrm A}^0\sim\frac{4\epsilon}{3a},
$$

so the displacement can be extremely small. This calculation establishes a nonzero first step, not convergence to $x^\star$ or a general advantage on neural networks.

### 4.6 How averaging both AdamW states changes later rounds

The preceding $\epsilon=0$ permanent-stagnation statement uses $b_1=b_2=0$. With nonzero momentum coefficients, averaging the two states can break the cancellation in later rounds, even though it cannot undo the first-round cancellation.

For a concrete illustration, set $b_1=b_2=:b$, retain $\epsilon=0$ and zero weight decay, and use a shared bias-correction counter. After the zero-displacement first round, state averaging gives every client

$$
m_G^1=\frac{(1-b)a}{4},
\qquad
v_G^1=\frac{5(1-b)a^2}{16}.
$$

Applying the second local gradients and the second-step bias corrections yields

$$
d_{1,\mathrm A}^2
=-\frac{1-b}{\sqrt{(1+b)(5b+1)}},
\qquad
d_{2,\mathrm A}^2
=\frac{b+3}{\sqrt{(1+b)(5b+9)}}.
$$

Hence

$$
q_{\mathrm A}^1
=\frac12\left[
\frac{b+3}{\sqrt{(1+b)(5b+9)}}
-\frac{1-b}{\sqrt{(1+b)(5b+1)}}
\right]>0
\qquad\text{for }b>0.
$$

Indeed, $(3+b)/\sqrt{9+5b}$ is strictly increasing in $b$, whereas $(1-b)/\sqrt{1+5b}$ is strictly decreasing; they are equal at $b=0$. Thus, in this special shared-$b$ example, averaging both states breaks the tie in the second round and produces a descent-consistent update.

This is a useful distinction between the algorithms and between hyperparameter regimes:

- zero state retention produces exact repeated sign cancellation;
- zero-initialized AdamW has sign normalization on its first step for every $b_1,b_2$ when $\epsilon=0$;
- averaging both nonzero-memory states can change subsequent normalized magnitudes;
- positive $\epsilon$ can break the magnitude tie already in the first round.

None of these observations shows that standard $b_1\ne b_2$, partial participation, multiple local steps, or stochastic CIFAR-10 gradients will always produce a useful direction. They identify mechanisms worth measuring, not a general convergence theorem.

### 4.7 Decoupled weight decay is a separate effect

If AdamW uses decoupled weight decay $\lambda>0$, write the local update as

$$
x_i^{r,k+1}
=(1-\eta\lambda)x_i^{r,k}
-\eta\left[(1-\beta)d_{i,\mathrm A}^{r,k}+\beta h^r\right].
$$

In the one-step first-round example, this becomes

$$
x^1=(1-\eta\lambda)x^0-\gamma(1-\beta)q_{\mathrm A}^0.
$$

The additional $(1-\eta\lambda)x^0$ term can prevent exact numerical stagnation even when $q_{\mathrm A}^0=0$. It is not evidence that normalization bias has vanished: weight decay changes the optimization dynamics and can pull toward zero rather than toward the original objective's minimizer. Here $x^0=-a/4$ and $\nabla f(x^0)>0$, so the weight-decay contribution moves $x$ toward zero, opposite to the descent-consistent negative displacement. Any theoretical comparison should therefore begin with $\lambda=0$, then report weight decay separately.

### 4.8 Implications for the observed Muon–AdamW comparison

The common scalar example yields four limited but rigorous conclusions:

1. **AdamW is not automatically immune.** With $\epsilon=b_1=b_2=\lambda=0$, FedPAC_AdamW has the same nonstationary trajectory as restricted FedPAC_Muon.
2. **$\epsilon$ can matter structurally.** Positive $\epsilon$ breaks equal-magnitude sign cancellation here, although the resulting update tends to zero as $\epsilon\longrightarrow0$.
3. **Both-state averaging matters only after it survives into later normalized directions.** It does not fix the first step, and nonzero-memory averaging can break later ties without proving descent in general.
4. **This scalar example cannot identify the practical Muon–AdamW gap.** In scalar form, Muon's matrix spectral geometry disappears. A distinguishing matrix example must test whether singular-vector coupling across coordinates is more destructive under class-specific gradients than AdamW's independent coordinate denominators.

The empirical advantage of FedPAC_AdamW is therefore compatible with these calculations, but is not fully explained by them. Candidate contributors include positive $\epsilon$, nonzero-memory state averaging, different effective stepsizes, decoupled weight decay, and the absence of cross-coordinate singular-vector coupling. Their effects must be separated experimentally.

## 5. What FedMuon's positive convergence results establish

### 5.1 Exact LMO: Theorem 2

The main full-participation theorem assumes, for every client,

$$
\|\nabla f_i(X)-\nabla f_i(Y)\|_\star
\le L\|X-Y\|,
$$

unbiased stochastic gradients, and bounded Frobenius stochastic-gradient variance,

$$
\mathbb E\|G_i(X;\xi_i)-\nabla f_i(X)\|_F^2\le\sigma^2.
$$

With suitably chosen $\eta$ and $\alpha$, and with the stated control-variate initialization, the paper bounds the average expected gradient dual norm at its within-round averaged iterates. The dominant rate terms reported for full participation are

$$
O\!\left(\left(\frac{Lr_0\widetilde\sigma^2}{NRK}\right)^{1/4}\right),
\qquad
O\!\left(\left(\frac{Lr_0}{R}\right)^{1/2}\right),
$$

together with additional finite-horizon and initialization-error terms. Here $r_0=f(X^0)-f^\star$, and $\widetilde\sigma=\rho\sigma$ converts between Frobenius noise and the dual norm.

The paper also supplies a partial-participation version in Lemma 11. These are not claims that one fixed arbitrary learning rate works at every horizon: the theorem says that suitable $\eta$ and $\alpha$ exist, and the proof's choices depend on problem and horizon quantities.

Importantly, the final exact-LMO rate has no separate persistent $\sigma_g^2$ or $\zeta_\star^2$ stationarity floor. This differs from the revised idealized FedPAC bound, which retains a term proportional to $D_RB_\chi/m^2$. The absence of that term belongs to **FedMuon with pre-LMO control variates**; it cannot be used to remove the FedPAC bound's bias term or to infer a guarantee for FedPAC_Muon.

Nor does the absence of a uniform heterogeneity term imply that label skew is empirically irrelevant. Initialization error, stale control variates, stochastic noise, chosen stepsizes, finite training budgets, nonconvex trajectories, and test generalization can all depend on the data partition. A norm measured on the training objective also need not track class-balanced accuracy.

### 5.2 Inexact spectral LMO: Theorem 3

For Muon's spectral norm, the paper replaces the exact LMO with $T$ Newton–Schulz iterations and again reports convergence under suitably chosen parameters for every $T\ge0$. The stationarity measure is a Schatten $p$-norm:

$$
T=0\Longrightarrow p=2,
\qquad
T\longrightarrow\infty\Longrightarrow p\longrightarrow1
\quad\text{when }\kappa>0.
$$

The quantity $p$ depends on the iteration count and on a singular-value ratio $\kappa$ of the **corrected** matrices $M_i-C_i+C$. More iterations can move the guarantee from the Frobenius-like $p=2$ case toward the nuclear/trace norm $p=1$, but $\kappa$ can be close to zero and the guarantee can carry dimension-dependent constants.

This result is valuable because it addresses real finite Newton–Schulz computation rather than only ideal orthogonalization. It does not imply that five iterations have equal finite-time accuracy to exact orthogonalization, nor that increasing $T$ necessarily fixes label-skew failure.

For the present investigation, the crucial point is that even the approximate-LMO theorem analyzes

$$
\operatorname{NS}_T(M_i-C_i+C),
$$

not FedPAC_Muon's

$$
\operatorname{NS}_s(M_i)
$$

with a correction added afterward. The Newton–Schulz analysis therefore does not close the theoretical gap for FedPAC_Muon.

## 6. Does the paper's empirical evidence match the observed label-skew experiment?

The preprint reports CIFAR-10 experiments with ResNet-18, GroupNorm, $N=16$ clients, $S=8$ participants, and $K=5$ local steps. It uses Dirichlet label partitioning with concentration parameters $10.0$ and $0.1$. FedMuon performs better than LocalMuon in the heterogeneous setting and compares favorably with the reported FedAvg and SCAFFOLD variants.

That is supportive evidence for pre-LMO correction under heterogeneity, but it is not a replication of the current observation:

- Dirichlet concentration $0.1$ is not automatically identical to giving every client exactly 1–3 classes.
- The paper compares with FedAvg(Adam) and SCAFFOLD(Adam), not FedPAC_AdamW.
- It does not evaluate FedPAC_Muon or its specific momentum synchronization and post-LMO correction.
- The paper's Newton–Schulz ablation is reported on FashionMNIST with LeNet, not as a complete extreme-label-skew CIFAR-10 optimizer ranking.
- The reported curves and convergence theory do not distinguish optimization failure from class calibration or generalization failure.

Therefore, “FedMuon works in its experiments” is evidence that its design is promising, not an explanation by itself of why the current FedPAC_Muon run performs worse than FedAvg, FedProx, or FedPAC_AdamW.

## 7. What can be concluded about the current label-skew scenario?

### A mechanism now supported by a rigorous counterexample

The FedMuon paper establishes that the general phenomenon proposed in the companion note is not speculative: separately normalized local directions can fail to represent the global gradient and can produce exact nonconvergence on convex heterogeneous objectives.

Extreme label skew is a plausible setting in which client momenta encode persistent, class-specific directions. If local normalization turns those directions into poorly aligned or opposing updates, ordinary momentum averaging and a shared post-normalization correction need not recover the appropriate global direction.

### What remains unproved

The paper does not show that the CIFAR-10 clients actually develop the required gradient or momentum geometry. Section 4's scalar AdamW calculation shows that coordinatewise normalization can exhibit the same cancellation and that $\epsilon$ and two-state averaging can break it in special cases, but it does not compare matrix spectral geometry with coordinatewise normalization on a multidimensional matrix example. Consequently, it cannot yet explain the full ranking

$$
\text{FedPAC\_Muon}
\;<\;
\text{FedAvg/FedProx/FedPAC\_AdamW}.
$$

A rigorous explanation of that ranking requires either a trajectory-specific demonstration in the actual run or a lower-bound example on which the same comparison holds. FedMuon's positive upper bound is not a negative result for other correction schemes.

### A stronger actionable hypothesis

The paper suggests the following precise hypothesis:

> Under persistent class-specific client gradients, correcting the **input** to matrix normalization with per-client historical information may be more effective than averaging momenta, normalizing locally, and then applying a shared correction to the resulting directions.

This hypothesis is directly testable without asserting in advance that FedPAC_Muon is theoretically guaranteed to fail.

## 8. Experiments that would distinguish explanations

### 8.1 Reproduce the scalar mechanism before using CIFAR-10

Implement the two quadratic losses exactly as above and compare:

1. LocalMuon;
2. FedMuon with pre-LMO control variates;
3. FedPAC_Muon with $\mu=0$ and $\beta\in\{0,\text{usual value}\}$;
4. FedPAC_Muon with several nonzero $\mu$ values;
5. FedPAC_AdamW with averaged $m$ and $v$, sweeping $\epsilon$, $b_1,b_2$, and decoupled weight decay separately.

The first method and restricted FedPAC_Muon setting should remain at $-a/4$; FedMuon should leave that point after its control variates are initialized. Nonzero $\mu$ tests whether momentum synchronization alone removes this particular obstruction. FedPAC_AdamW with $\epsilon=b_1=b_2=\lambda=0$ should reproduce the same trap; positive $\epsilon$ or nonzero-memory two-state averaging should be checked against the exact first- and second-round predictions above.

Also test the first-round behavior explicitly, since FedMuon starts with $C_i=C=0$ and is not expected to correct the very first local normalized update.

### 8.2 Implement a clean pre-normalization correction ablation

On CIFAR-10, compare at least four systems using identical partitions, local gradient steps, layer scaling, communication schedules, and carefully retuned learning rates:

- uncorrected LocalMuon;
- FedMuon exactly as described by Takezawa et al.;
- FedPAC_Muon with $\beta=0$, retaining only momentum synchronization;
- ordinary FedPAC_Muon with its usual $\beta$.

A hybrid that uses both control variates and FedPAC's $h^r$ can be tested separately, but it should not be called FedMuon: adding the outer correction changes the analyzed algorithm and does not inherit Theorem 2 or Theorem 3 automatically.

To isolate the location of correction, avoid simultaneously changing unrelated components. In particular, persistent per-client momentum in FedMuon and synchronized global momentum in FedPAC_Muon are separate design choices.

### 8.3 Measure corrected-input alignment, not only update magnitudes

For FedMuon, record

$$
\overline Z=\frac1S\sum_{i\in\mathcal S_r}Z_i,
\qquad
\mathcal D_Z
=\frac1S\sum_{i\in\mathcal S_r}\|Z_i-\overline Z\|_F^2,
$$

and compare it with the analogous uncorrected momentum disagreement. For FedPAC_Muon, measure disagreement among $M_i$ before normalization and among $d_i$ after normalization.

Also record the alignment of the average applied server direction with the full-data gradient, plus $\|h^r\|$, the global full-data gradient norm, and the global training objective. These measurements distinguish:

- large heterogeneous corrected inputs;
- aligned corrected inputs but inaccurate finite-horizon optimization;
- persistent nonzero update directions near global stationarity;
- successful training-objective optimization accompanied by poor class-balanced test performance.

Finally, measure singular spectra and Newton–Schulz iteration sensitivity by layer. Near-rank-deficient corrected matrices can affect both practical directions and the constants in Theorem 3. Classifier heads and representation layers should be reported separately because matrix normalization may affect them differently.

## 9. Final assessment

The most useful conclusion from the FedMuon paper is not the broad statement that “Muon needs bias correction.” It is the more specific algorithmic distinction:

> **Correcting client momentum before nonlinear normalization has a convergence analysis and a precise failure-counterexample rationale. FedPAC_Muon's momentum synchronization and post-normalization global-direction correction are different operations and do not inherit that analysis.**

For the current extreme-label-skew problem, the paper supplies both a credible mechanism and a strong next ablation. It directly proves the restricted $\mu=0$, $K=1$, full-participation FedPAC_Muon counterexample described above. It does not yet characterize the usual FedPAC_Muon configuration or explain its empirical disadvantage relative to FedPAC_AdamW. Establishing that requires the proposed comparisons and measurements on the actual experiment.
