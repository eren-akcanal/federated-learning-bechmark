"""Preconditioner-drift tracking (FedPAC paper, Definition 1).

Delta_D quantifies how far each client's preconditioner-defining optimizer
state diverges, during local training, from the round-start global state
Theta^r the client warm-started from (Alg 2 line 3):

    Delta_D_r = 1 / sum_i K_i * sum_i sum_k (1/B) sum_b || P_i,b^{r,k} - P^r_b ||

where i ranges over the selected clients, k over local steps and b over the
parameter blocks. Per algorithm, P is the state the optimizer's preconditioner
is derived from (the paper's Fig. 3 / App. H.4 protocol):

    fedmuon   -> momentum_buffer of blocks with ndim >= 2 (the Newton-Schulz
                 input: update = M @ (M^T M)^(-1/2)). 4-D conv buffers are
                 viewed as (out, -1), exactly like muon_update in
                 optimizer/muon.py. Per-block distance = spectral norm of the
                 difference matrix. fedmuonbc (FedMuon, arXiv:2509.26337)
                 tracks the same state.
    fedadamw  -> exp_avg_sq, which defines diag(1/(sqrt(v)+eps)). Per-block
                 distance = max-abs of the elementwise difference (the spectral
                 norm of a diagonal block is its largest diagonal entry).
    fedsophia -> hessian, which defines the clamped inverse-curvature scaling.
                 Per-block distance = max-abs of the elementwise difference.

The tracker snapshots device clones of the tracked states right after the
warm-start (the warm-started tensors themselves are mutated in place by
optimizer.step()), then accumulates the block-mean distance after each
observed local step. The round scalar is drift_sum / drift_count aggregated
over clients by the server loop, which equals Definition 1 when every client
runs K steps.
"""

import torch


def _spectral_norm(mat):
    """Largest singular value of a 2-D matrix (spectral norm)."""
    return torch.linalg.matrix_norm(mat.float(), ord=2)


class PrecondDriftTracker:
    """Accumulates block-mean preconditioner drift for one client's local round.

    Built right after the optimizer's warm-start from Theta^r; call
    ``observe(local_step)`` immediately after every ``optimizer.step()``.
    ``drift_sum`` / ``drift_count`` then hold this client's contribution to the
    round scalar: the server computes sum(drift_sums) / sum(drift_counts).
    """

    def __init__(self, alg, net, optimizer, every=1):
        self.alg = alg
        self.every = max(1, int(every))
        self.optimizer = optimizer
        self.drift_sum = 0.0
        self.drift_count = 0

        names = {id(p): name for name, p in net.named_parameters()}
        # tracked: (param, state_name, reference_snapshot, param_name)
        self.tracked = []
        for group in optimizer.param_groups:
            for p in group['params']:
                state_name = self._state_name(p)
                if state_name is None or state_name not in optimizer.state.get(p, {}):
                    continue
                state = optimizer.state[p][state_name]
                # Private clone: optimizer.step() mutates the warm-started
                # tensor in place, so the reference needs its own copy.
                self.tracked.append((p, state_name, state.detach().clone(),
                                     names.get(id(p), '?')))

    def _state_name(self, p):
        """The preconditioner-defining optimizer state for parameter p."""
        if self.alg in ('fedmuon', 'fedmuonbc'):
            return 'momentum_buffer' if p.ndim >= 2 else None
        if self.alg == 'fedadamw':
            return 'exp_avg_sq'
        if self.alg == 'fedsophia':
            return 'hessian'
        return None

    def _block_distance(self, ref, cur):
        """Distance ||P_b - P^r_b|| for one parameter block."""
        if self.alg in ('fedmuon', 'fedmuonbc'):
            if cur.ndim == 4:
                # Same view as muon_update (optimizer/muon.py): conv filters
                # are orthogonalized as (out_channels, -1) matrices.
                cur = cur.view(len(cur), -1)
                ref = ref.view(len(ref), -1)
            return _spectral_norm(cur - ref).item()
        # Diagonal preconditioner states (exp_avg_sq / hessian): the spectral
        # norm of a diagonal matrix is its largest absolute entry.
        return (cur - ref).abs().max().item()

    def observe(self, local_step):
        """Accumulate the drift of one local step (1-based), if observed."""
        if (local_step - 1) % self.every != 0:
            return
        total, blocks = 0.0, 0
        for p, state_name, ref, _name in self.tracked:
            cur = self.optimizer.state[p][state_name]
            total += self._block_distance(ref, cur)
            blocks += 1
        if blocks:
            self.drift_sum += total / blocks
            self.drift_count += 1
