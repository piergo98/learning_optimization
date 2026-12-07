"""
Continuous-time constrained LQR with non-uniform time sampling (Gori et al., "Optimal Non-Uniform Time
Sampling in Continuous-Time Constrained LQR", Sec. II-IV), written for batched PyTorch training.

Problem (one initial state xi, N phases, piecewise-constant inputs, phase durations delta):

    J(xi, u, delta) = 1/2 sum_i int_0^{delta_i} (x' Q x + u_i' R u_i) ds + 1/2 x_N' E x_N
    x_{i+1} = Phi_i x_i + Gam_i u_i,   Phi_i = e^{A_i delta_i},  Gam_i = int_0^{delta_i} e^{A_i s} B_i ds
    u_lb <= u_i <= u_ub,   delta_min <= delta_i <= delta_max,   sum_i delta_i = T

Per-phase integrals come from one Van Loan block exponential, so the cost is exact (no quadrature).
The analytic gradient is the discrete adjoint (Report, Eq. 9), equivalent to Theorem 2 of the Paper:

    p_N = E x_N
    dJ/du_i     = M_i' x_i + (K_i + delta_i R) u_i + Gam_i' p_{i+1}
    dJ/ddelta_i = 1/2 (x_{i+1}' Q x_{i+1} + u_i' R u_i) + p_{i+1}' (A_i x_{i+1} + B_i u_i)
    p_i         = L_i x_i + M_i u_i + Phi_i' p_{i+1}

It needs no derivative of the matrix exponential, so it costs one forward and one backward sweep.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import scipy.linalg
import torch


# ============================================================================
# Problem definition
# ============================================================================

@dataclass
class CLQRProblem:
    """Data of the non-uniform-sampling CLQR. Mode i uses A[i % K], B[i % K] (fixed cyclic order)."""
    A: Sequence[np.ndarray]
    B: Sequence[np.ndarray]
    Q: np.ndarray
    R: np.ndarray
    E: np.ndarray
    T: float
    N: int
    u_lb: np.ndarray
    u_ub: np.ndarray
    delta_min: float
    delta_max: float
    name: str = "clqr"
    x0_ref: Optional[np.ndarray] = None
    x0_box: Optional[Tuple[np.ndarray, np.ndarray]] = None   # training distribution (not a constraint)
    state_lb: Optional[np.ndarray] = None                    # only used by the OCSLC baseline / checks
    state_ub: Optional[np.ndarray] = None
    terminal: str = "care"                                   # how E was chosen (label, see pannocchia_problem)
    K_term: Optional[np.ndarray] = None                      # terminal input law u = K_term x (m, n)
    terminal_alpha: Optional[float] = None                   # terminal set {x'Ex <= alpha}; None = no constraint

    def __post_init__(self):
        self.A = [np.atleast_2d(np.asarray(a, dtype=float)) for a in self.A]
        self.B = [np.atleast_2d(np.asarray(b, dtype=float)) for b in self.B]
        self.Q = np.atleast_2d(np.asarray(self.Q, dtype=float))
        self.R = np.atleast_2d(np.asarray(self.R, dtype=float))
        self.E = np.atleast_2d(np.asarray(self.E, dtype=float))
        self.u_lb = np.broadcast_to(np.asarray(self.u_lb, dtype=float), (self.m,)).copy()
        self.u_ub = np.broadcast_to(np.asarray(self.u_ub, dtype=float), (self.m,)).copy()
        if not (self.N * self.delta_min < self.T < self.N * self.delta_max):
            raise ValueError(f"Infeasible/degenerate duration box: need N*dmin < T < N*dmax "
                             f"({self.N * self.delta_min} < {self.T} < {self.N * self.delta_max})")

    @property
    def n(self) -> int:
        return self.A[0].shape[0]

    @property
    def m(self) -> int:
        return self.B[0].shape[1]

    def mode(self, i: int) -> int:
        return i % len(self.A)


TERMINAL_CHOICES = ("care", "lyapunov", "sampled")


def pannocchia_problem(N: int = 40, delta_max: Optional[float] = None, delta_min: float = 1e-8,
                       terminal: str = "care", u_max: float = 1.0,
                       x2_limit: Optional[float] = None) -> CLQRProblem:
    """Sec. V-C of the Paper, with the bounds used by OCSLC/examples/stable_sys_benchmark.py.

    Defaults reproduce the Paper / OCSLC problem. Options for the Working note (report.tex, decisions.md):
      delta_min: physical lower bound on the durations (Paper/OCSLC: 1e-8; Working note: e.g. 0.01).
      terminal:  'care'     -> E = continuous-time Riccati solution, K_term = -R^-1 B'E (Paper/OCSLC).
                              Does NOT satisfy the Working note's terminal condition for any delta > 0.
                 'lyapunov' -> E solves A'E + EA + Q = 0, K_term = 0. Valid because A is Hurwitz; satisfies
                              the terminal condition with equality for every delta (src/terminal.py).
                 'sampled'  -> (step 5.2) K_term, E from terminal.design_sampled_terminal: terminal condition
                              for every holding time in [delta_min, delta_max] (grid + strict margin), no
                              stability of A needed; terminal set level alpha from
                              terminal.terminal_level_continuous (state/input limits held in continuous time).
                              Cached in data/terminal_sampled_cache.json (first call ~15 s).
    delta_max defaults to T/10 (OCSLC). Note: with N <= 10 that box forces/blocks a uniform grid.
    Step 5 (decisions.md, 2026-12-04; our choice, not the Paper's): u_max = 10, x2_limit = 3.5 gives |u| <= 10
    and |x2| <= 3.5 (other states keep the never-active +-100 box). Defaults: |u| <= 1, +-100 box (Paper/OCSLC).
    """
    A = np.array([[-0.1, 0, 0], [0, -2, -6.25], [0, 4, 0]])
    B = np.array([[0.25], [2], [0]])
    Q = np.eye(3)
    R = 0.1 * np.eye(1)
    if terminal == "care":
        E = scipy.linalg.solve_continuous_are(A, B, Q, R)
        K_term = -np.linalg.solve(R, B.T @ E)
    elif terminal == "lyapunov":
        E = scipy.linalg.solve_continuous_lyapunov(A.T, -Q)
        E = 0.5 * (E + E.T)
        K_term = np.zeros((B.shape[1], A.shape[0]))
    elif terminal != "sampled":
        raise ValueError(f"terminal must be one of {TERMINAL_CHOICES}")
    T = 10.0
    state_ub = 100 * np.ones(3)
    if x2_limit is not None:
        state_ub[1] = x2_limit
    if terminal == "sampled":
        E = K_term = np.zeros((3, 3))                         # placeholders, set below
    prob = CLQRProblem(
        A=[A], B=[B], Q=Q, R=R, E=E, T=T, N=N,
        u_lb=-u_max, u_ub=u_max, delta_min=delta_min, delta_max=T / 10 if delta_max is None else delta_max,
        terminal=terminal, K_term=K_term,
        name="pannocchia",
        x0_ref=np.array([1.3440, -4.5850, 5.6470]),
        # Training distribution: axis-aligned box containing the Paper's x0 with margin (decisions.md).
        x0_box=(np.array([-2.0, -6.0, -6.0]), np.array([2.0, 6.0, 6.0])),
        state_lb=-state_ub, state_ub=state_ub,
    )
    if terminal == "sampled":
        prob.E, prob.K_term, prob.terminal_alpha = _sampled_terminal_cached(prob)
    return prob


def _sampled_terminal_cached(prob: CLQRProblem):
    """(E, K, alpha) of terminal='sampled', cached on disk keyed by the data they depend on."""
    import hashlib
    import json
    import os
    from src.terminal import design_sampled_terminal, terminal_level_continuous
    key_data = [np.round(np.asarray(a), 12).tolist() for a in (prob.A, prob.B, prob.Q, prob.R)]
    key_data += [prob.delta_min, prob.delta_max, prob.u_lb.tolist(), prob.u_ub.tolist(),
                 np.asarray(prob.state_lb).tolist(), np.asarray(prob.state_ub).tolist(), "v1"]
    key = hashlib.sha1(json.dumps(key_data).encode()).hexdigest()
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data",
                        "terminal_sampled_cache.json")
    cache = {}
    if os.path.exists(path):
        with open(path) as fh:
            cache = json.load(fh)
    if key not in cache:
        r = design_sampled_terminal(prob)
        lvl = terminal_level_continuous(prob, r["E"], r["K"])
        cache[key] = dict(E=r["E"].tolist(), K=r["K"].tolist(), alpha=lvl["alpha"], active=lvl["active"])
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as fh:
            json.dump(cache, fh, indent=1)
    c = cache[key]
    return np.array(c["E"]), np.array(c["K"]), float(c["alpha"])


# ============================================================================
# Exact NumPy reference (float64, scipy expm) — independent of the torch code
# ============================================================================

def phase_matrices_numpy(A, B, Q, delta):
    """Van Loan: returns Phi, Gam, L, M, K for one phase of length delta."""
    n, m = B.shape
    p = n + m
    Abar = np.zeros((p, p)); Abar[:n, :n] = A; Abar[:n, n:] = B
    Qbar = np.zeros((p, p)); Qbar[:n, :n] = Q
    C = np.zeros((2 * p, 2 * p)); C[:p, :p] = -Abar.T; C[:p, p:] = Qbar; C[p:, p:] = Abar
    H = scipy.linalg.expm(C * delta)
    F = H[p:, p:]                     # e^{Abar delta} = [[Phi, Gam], [0, I]]
    W = F.T @ H[:p, p:]               # int_0^delta e^{Abar' s} Qbar e^{Abar s} ds
    W = 0.5 * (W + W.T)
    return F[:n, :n], F[:n, n:], W[:n, :n], W[:n, n:], W[n:, n:]


def cost_numpy(prob: CLQRProblem, u, delta, x0) -> float:
    """Exact Paper cost J for one schedule. u: (N, m), delta: (N,), x0: (n,)."""
    u = np.asarray(u, float).reshape(prob.N, prob.m)
    delta = np.asarray(delta, float).reshape(prob.N)
    x = np.asarray(x0, float).reshape(prob.n)
    J = 0.0
    for i in range(prob.N):
        k = prob.mode(i)
        Phi, Gam, L, M, K = phase_matrices_numpy(prob.A[k], prob.B[k], prob.Q, delta[i])
        ui = u[i]
        J += 0.5 * x @ L @ x + x @ M @ ui + 0.5 * ui @ (K + delta[i] * prob.R) @ ui
        x = Phi @ x + Gam @ ui
    return float(J + 0.5 * x @ prob.E @ x)


def rollout_numpy(prob: CLQRProblem, u, delta, x0) -> np.ndarray:
    """States at the phase boundaries, shape (N+1, n)."""
    u = np.asarray(u, float).reshape(prob.N, prob.m)
    xs = [np.asarray(x0, float).reshape(prob.n)]
    for i in range(prob.N):
        k = prob.mode(i)
        Phi, Gam, *_ = phase_matrices_numpy(prob.A[k], prob.B[k], prob.Q, float(delta[i]))
        xs.append(Phi @ xs[-1] + Gam @ u[i])
    return np.array(xs)


# ============================================================================
# Batched torch implementation
# ============================================================================

class CLQRTorch:
    """Batched exact cost and analytic gradient on any device. Computations run in float64."""

    def __init__(self, prob: CLQRProblem, dtype: torch.dtype = torch.float64):
        self.prob = prob
        self.dtype = dtype
        self._cache: Dict[str, Dict[str, torch.Tensor]] = {}

    def tensors(self, device) -> Dict[str, torch.Tensor]:
        key = str(torch.device(device))
        if key not in self._cache:
            p, n, m, N = self.prob, self.prob.n, self.prob.m, self.prob.N
            t = lambda a: torch.as_tensor(np.asarray(a), dtype=self.dtype, device=device)
            A_seq = t(np.stack([p.A[p.mode(i)] for i in range(N)]))      # (N, n, n)
            B_seq = t(np.stack([p.B[p.mode(i)] for i in range(N)]))      # (N, n, m)
            q = n + m
            C = torch.zeros(N, 2 * q, 2 * q, dtype=self.dtype, device=device)
            C[:, :n, :n] = -A_seq.transpose(-1, -2)
            C[:, n:q, :n] = -B_seq.transpose(-1, -2)
            C[:, :n, q:q + n] = t(p.Q)
            C[:, q:q + n, q:q + n] = A_seq
            C[:, q:q + n, q + n:] = B_seq
            self._cache[key] = dict(A=A_seq, B=B_seq, C=C, Q=t(p.Q), R=t(p.R), E=t(p.E))
        return self._cache[key]

    # ---------------------------------------------------------------- matrices
    def phase_matrices(self, delta: torch.Tensor):
        """delta (Bt, N) -> Phi (Bt,N,n,n), Gam (Bt,N,n,m), L, M, K (Van Loan, one expm per phase)."""
        tt = self.tensors(delta.device)
        n, m = self.prob.n, self.prob.m
        q = n + m
        H = torch.linalg.matrix_exp(delta[..., None, None] * tt['C'])     # (Bt, N, 2q, 2q)
        F = H[..., q:, q:]
        W = F.transpose(-1, -2) @ H[..., :q, q:]
        W = 0.5 * (W + W.transpose(-1, -2))
        return F[..., :n, :n], F[..., :n, n:], W[..., :n, :n], W[..., :n, n:], W[..., n:, n:]

    def _prep(self, u, delta, x0):
        Bt = x0.shape[0]
        u = u.to(self.dtype).reshape(Bt, self.prob.N, self.prob.m)
        delta = delta.to(self.dtype).reshape(Bt, self.prob.N)
        x0 = x0.to(device=u.device, dtype=self.dtype).reshape(Bt, self.prob.n)
        return u, delta, x0

    # ---------------------------------------------------------------- forward
    def _forward(self, u, delta, x0):
        Phi, Gam, L, M, K = self.phase_matrices(delta)
        tt = self.tensors(u.device)
        xs = [x0]
        for i in range(self.prob.N):
            xs.append((Phi[:, i] @ xs[-1][..., None] + Gam[:, i] @ u[:, i, :, None])[..., 0])
        X = torch.stack(xs, dim=1)                                        # (Bt, N+1, n)
        x, xN = X[:, :-1], X[:, -1]
        stage = (0.5 * torch.einsum('bia,biac,bic->bi', x, L, x)
                 + torch.einsum('bia,biac,bic->bi', x, M, u)
                 + 0.5 * torch.einsum('bia,biac,bic->bi', u, K, u)
                 + 0.5 * delta * torch.einsum('bia,ac,bic->bi', u, tt['R'], u))
        J = stage.sum(1) + 0.5 * torch.einsum('ba,ac,bc->b', xN, tt['E'], xN)
        return J, (X, Phi, Gam, L, M, K)

    def cost(self, u, delta, x0) -> torch.Tensor:
        """J for each sample, shape (Bt,). Differentiable by autograd (through matrix_exp)."""
        u, delta, x0 = self._prep(u, delta, x0)
        return self._forward(u, delta, x0)[0]

    def rollout(self, u, delta, x0) -> torch.Tensor:
        u, delta, x0 = self._prep(u, delta, x0)
        return self._forward(u, delta, x0)[1][0]

    # ---------------------------------------------------------------- analytic gradient
    @torch.no_grad()
    def cost_and_grad(self, u, delta, x0, with_x0: bool = False):
        """Returns J (Bt,), dJ/du (Bt,N,m), dJ/ddelta (Bt,N) with the discrete adjoint
        (and dJ/dx0 (Bt,n) = initial costate, if with_x0)."""
        u, delta, x0 = self._prep(u, delta, x0)
        J, (X, Phi, Gam, L, M, K) = self._forward(u, delta, x0)
        tt = self.tensors(u.device)
        A, Bm, Q, R, E = tt['A'], tt['B'], tt['Q'], tt['R'], tt['E']
        N = self.prob.N
        gu = torch.empty_like(u)
        gd = torch.empty_like(delta)
        p = X[:, -1] @ E.T                                               # p_N = E x_N
        for i in range(N - 1, -1, -1):
            xi, xn, ui = X[:, i], X[:, i + 1], u[:, i]
            gu[:, i] = (torch.einsum('bac,ba->bc', M[:, i], xi)
                        + torch.einsum('bca,ba->bc', K[:, i], ui)
                        + delta[:, i, None] * ui @ R.T
                        + torch.einsum('bac,ba->bc', Gam[:, i], p))
            xdot = xn @ A[i].T + ui @ Bm[i].T
            gd[:, i] = (0.5 * ((xn @ Q) * xn).sum(-1) + 0.5 * ((ui @ R) * ui).sum(-1)
                        + (p * xdot).sum(-1))
            p = (torch.einsum('bca,ba->bc', L[:, i], xi)
                 + torch.einsum('bca,ba->bc', M[:, i], ui)
                 + torch.einsum('bac,ba->bc', Phi[:, i], p))
        if with_x0:
            return J, gu, gd, p
        return J, gu, gd


class _AnalyticCost(torch.autograd.Function):
    """J computed exactly; backward returns the analytic (adjoint) gradient w.r.t. u, delta (and x0 if it
    requires grad: the initial costate)."""

    @staticmethod
    def forward(ctx, u, delta, x0, ocp: CLQRTorch):
        J, gu, gd, gx = ocp.cost_and_grad(u.detach(), delta.detach(), x0.detach(), with_x0=True)
        ctx.save_for_backward(gu, gd, gx)
        ctx.u_shape, ctx.u_dtype, ctx.d_dtype = u.shape, u.dtype, delta.dtype
        ctx.x_shape, ctx.x_dtype = x0.shape, x0.dtype
        return J

    @staticmethod
    def backward(ctx, gJ):
        gu, gd, gx = ctx.saved_tensors
        gJ = gJ.to(gu.dtype)
        grad_u = (gJ[:, None, None] * gu).reshape(ctx.u_shape).to(ctx.u_dtype)
        grad_d = (gJ[:, None] * gd).to(ctx.d_dtype)
        grad_x = (gJ[:, None] * gx).reshape(ctx.x_shape).to(ctx.x_dtype) if ctx.needs_input_grad[2] else None
        return grad_u, grad_d, grad_x, None


def clqr_cost(ocp: CLQRTorch, u, delta, x0, gradient: str = 'analytic') -> torch.Tensor:
    """Per-sample cost, shape (Bt,). gradient='analytic' (adjoint) or 'autograd' (through expm)."""
    if gradient == 'analytic':
        return _AnalyticCost.apply(u, delta, x0, ocp)
    if gradient == 'autograd':
        return ocp.cost(u, delta, x0)
    raise ValueError("gradient must be 'analytic' or 'autograd'")


# ============================================================================
# Feasible decoder: network logits -> (u, delta) satisfying all input/duration constraints
# ============================================================================

class _BoxSimplexSigmoid(torch.autograd.Function):
    """delta_i = lo + (hi-lo) sigmoid(b_i + nu),  nu s.t. sum delta = T  (Report, Eq. 6 and Prop. 1).

    nu is found by bisection (sum is strictly increasing in nu). Backward uses the implicit Jacobian
    D_b delta = diag(w) - w w' / (1'w),  w_i = (hi-lo) s_i (1-s_i)   (Report, Eq. 10).
    """

    @staticmethod
    def forward(ctx, b, lo: float, hi: float, T: float, iters: int):
        b64 = b.detach().to(torch.float64)
        b64 = b64 - b64.mean(-1, keepdim=True)
        nu_lo = -b64.max(-1, keepdim=True).values - 40.0
        nu_hi = -b64.min(-1, keepdim=True).values + 40.0
        for _ in range(iters):
            nu = 0.5 * (nu_lo + nu_hi)
            tot = (lo + (hi - lo) * torch.sigmoid(b64 + nu)).sum(-1, keepdim=True)
            go_up = tot < T
            nu_lo = torch.where(go_up, nu, nu_lo)
            nu_hi = torch.where(go_up, nu_hi, nu)
        s = torch.sigmoid(b64 + 0.5 * (nu_lo + nu_hi))
        delta = lo + (hi - lo) * s
        w = (hi - lo) * s * (1 - s)
        ctx.save_for_backward(w)
        ctx.b_dtype = b.dtype
        return delta

    @staticmethod
    def backward(ctx, g):
        (w,) = ctx.saved_tensors
        g = g.to(w.dtype)
        denom = w.sum(-1, keepdim=True).clamp_min(torch.finfo(w.dtype).tiny)
        gb = w * g - w * (w * g).sum(-1, keepdim=True) / denom
        return gb.to(ctx.b_dtype), None, None, None, None


class _CappedSimplexProjection(torch.autograd.Function):
    """delta = Euclidean projection of b onto {lo <= delta_i <= hi, sum delta = T}:  delta_i = clip(b_i - nu, lo, hi),
    nu by bisection (the sum is non-increasing in nu). 1-Lipschitz in l2 (projection onto a convex set).
    Backward (implicit, a.e.): with F = free components (lo < delta_i < hi),
        D_b delta = diag(1_F) - 1_F 1_F' / |F|,   i.e.  g_b = 1_F (g - mean_F g);  clipped components get 0.
    """

    @staticmethod
    def forward(ctx, b, lo: float, hi: float, T: float, iters: int):
        b64 = b.detach().to(torch.float64)
        nu_lo = b64.min(-1, keepdim=True).values - hi - 1.0      # every component at hi: sum = N hi >= T
        nu_hi = b64.max(-1, keepdim=True).values - lo + 1.0      # every component at lo: sum = N lo <= T
        for _ in range(iters):
            nu = 0.5 * (nu_lo + nu_hi)
            tot = (b64 - nu).clamp(lo, hi).sum(-1, keepdim=True)
            too_big = tot > T
            nu_lo = torch.where(too_big, nu, nu_lo)
            nu_hi = torch.where(too_big, nu_hi, nu)
        nu = 0.5 * (nu_lo + nu_hi)
        y = b64 - nu
        free = ((y > lo) & (y < hi)).to(torch.float64)
        # exact on the free set: shift so that the sum is T to machine precision
        nF = free.sum(-1, keepdim=True)
        y = y + free * (T - y.clamp(lo, hi).sum(-1, keepdim=True)) / nF.clamp_min(1.0)
        delta = torch.where(free.bool(), y, y.clamp(lo, hi))
        ctx.save_for_backward(free)
        ctx.b_dtype = b.dtype
        return delta

    @staticmethod
    def backward(ctx, g):
        (free,) = ctx.saved_tensors
        g = g.to(free.dtype) * free
        gb = g - free * g.sum(-1, keepdim=True) / free.sum(-1, keepdim=True).clamp_min(1.0)
        return gb.to(ctx.b_dtype), None, None, None, None


def capped_simplex_raw(b: torch.Tensor, prob: CLQRProblem, iters: int = 100) -> torch.Tensor:
    """Raw values y = b - nu before clipping in the capped-simplex projection (nu detached), so that
    delta = clip(y, delta_min, delta_max). Used for the training term that revives clipped durations
    (relu(delta_min - y)): the projection's own gradient is zero for clipped components."""
    b64 = b.to(torch.float64)
    with torch.no_grad():
        delta = _CappedSimplexProjection.apply(b64, prob.delta_min, prob.delta_max, prob.T, iters)
        free = (delta > prob.delta_min) & (delta < prob.delta_max)
        # nu from any free component (delta_i = b_i - nu there); if none, from the bisection bracket midpoint
        nu = torch.where(free.any(-1, keepdim=True),
                         ((b64 - delta) * free).sum(-1, keepdim=True) / free.sum(-1, keepdim=True).clamp_min(1),
                         (b64 - delta).mean(-1, keepdim=True))
    return b64 - nu


DECODERS = ('tanh', 'clip')


def decode_schedule(logits: torch.Tensor, prob: CLQRProblem, iters: int = 100, kind: str = 'tanh'):
    """logits (Bt, N*m + N) -> u (Bt, N, m) float64 in [u_lb, u_ub], delta (Bt, N) float64 in the box/simplex.

    kind='tanh' (default, Report Eq. 6): u = tanh box, delta = sigmoid + bisection.
    kind='clip' (Working note Sec. 4, projection layer): u = clip(a, u_lb, u_ub), delta = projection onto the
    capped simplex. Both maps are 1-Lipschitz in l2, and with clip the raw output IS the plan wherever no bound is
    active, so a Lipschitz bound on the raw output is (almost) a bound on the plan. Price: zero gradient for
    components at their bounds.
    """
    if kind not in DECODERS:
        raise ValueError(f"decoder kind must be one of {DECODERS}")
    Bt, N, m = logits.shape[0], prob.N, prob.m
    a = logits[:, :N * m].to(torch.float64).reshape(Bt, N, m)
    b = logits[:, N * m:]
    lb = torch.as_tensor(prob.u_lb, dtype=torch.float64, device=logits.device)
    ub = torch.as_tensor(prob.u_ub, dtype=torch.float64, device=logits.device)
    if kind == 'tanh':
        u = 0.5 * (ub + lb) + 0.5 * (ub - lb) * torch.tanh(a)
        delta = _BoxSimplexSigmoid.apply(b, prob.delta_min, prob.delta_max, prob.T, iters)
    else:
        u = torch.maximum(torch.minimum(a, ub), lb)
        delta = _CappedSimplexProjection.apply(b, prob.delta_min, prob.delta_max, prob.T, iters)
    return u, delta


# ============================================================================
# Compatibility with upstream commit 2201a64 (author's version of this module)
# Same cost formula and decoder; kept so code written against that API keeps working.
# New code should use CLQRTorch / clqr_cost / decode_schedule above.
# ============================================================================

def matrix_exp(swi, matrix):
    """torch.matrix_exp, or OCSLC's truncated Taylor series if swi.exponential == 'ocslc'."""
    if getattr(swi, 'exponential', 'exact') == 'exact':
        return torch.linalg.matrix_exp(matrix)
    from math import factorial
    count = 100
    error = swi.time_horizon ** 6 / factorial(6)
    for k in range(7, 100):
        if error < 1e-6:
            count = k
            break
        error *= swi.time_horizon / k
    result = torch.eye(matrix.shape[-1], dtype=matrix.dtype, device=matrix.device).expand_as(matrix)
    term = result
    for k in range(1, count + 1):
        term = term @ matrix / k
        result = result + term
    return result


def evaluate_cost(swi, u, durations, x0, return_states=False):
    """Batched cost on a legacy SwiLin object; shapes (B,N,m), (B,N), (B,n). Autograd through expm."""
    batch, phases, inputs = u.shape
    n = swi.n_states
    if (phases, inputs) != (swi.n_phases, swi.n_inputs):
        raise ValueError("Control dimensions do not match system")
    d = durations.to(u).reshape(batch, phases)
    x = x0.to(u).reshape(batch, n, 1)
    Q, R, terminal = (v.to(u) for v in (swi.Q, swi.R, swi.E_term))
    cost = u.sum(dim=(1, 2)) * 0
    states = [x.squeeze(-1)]
    for i in range(phases):
        A = swi.A[i].to(u)
        B = swi.B[i].to(u) if inputs else u.new_zeros((n, 0))
        C = u.new_zeros((3 * n + inputs, 3 * n + inputs))
        C[:n, :n] = -A.T
        C[:n, n:2 * n] = torch.eye(n, dtype=u.dtype, device=u.device)
        C[n:2 * n, n:2 * n] = -A.T
        C[n:2 * n, 2 * n:3 * n] = Q
        C[2 * n:3 * n, 2 * n:3 * n] = A
        C[2 * n:3 * n, 3 * n:] = B
        H = matrix_exp(swi, d[:, i, None, None] * C)
        E = H[:, 2 * n:3 * n, 2 * n:3 * n]
        L = E.transpose(-1, -2) @ H[:, n:2 * n, 2 * n:3 * n]
        running = (x.transpose(-1, -2) @ L @ x).reshape(batch)
        if inputs:
            ui = u[:, i, :, None]
            M = E.transpose(-1, -2) @ H[:, n:2 * n, 3 * n:]
            K = B.T @ E.transpose(-1, -2) @ H[:, :n, 3 * n:]
            K = K + K.transpose(-1, -2)
            running = running + (2 * x.transpose(-1, -2) @ M @ ui + ui.transpose(-1, -2) @ K @ ui).reshape(batch)
            running = running + (ui.transpose(-1, -2) @ R @ ui).reshape(batch) * d[:, i]
            x = E @ x + H[:, 2 * n:3 * n, 3 * n:] @ ui
        else:
            x = E @ x
        cost = cost + 0.5 * running
        states.append(x.squeeze(-1))
    cost = cost + 0.5 * (x.transpose(-1, -2) @ terminal @ x).reshape(batch)
    return (cost, torch.stack(states, dim=1)) if return_states else cost


def bounded_durations(logits, horizon, lower, upper):
    """Upstream name for the box/simplex duration decoder (see _BoxSimplexSigmoid)."""
    n = logits.shape[-1]
    if abs(n * upper - horizon) < 1e-12 or abs(n * lower - horizon) < 1e-12:
        return torch.full_like(logits, horizon / n)
    return _BoxSimplexSigmoid.apply(logits, lower, upper, horizon, 100).to(logits.dtype)
