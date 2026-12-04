"""State limits along the whole horizon, in continuous time (step 5.1, decisions.md 2026-12-04).

For fixed durations delta every state is affine in (x0, u), so the limits lb_j <= x_j(t) <= ub_j for t in [0, T]
become linear rows in u. They are checked at `n_check` equally spaced points inside every phase, and a margin
covers what happens between points:

  * Curvature bound. Along any trajectory, x'' = A(Ax + Bu) (input constant inside a phase), so
        |x_j''| <= M_j := sum_k |(A^2)_jk| Y_k + sum_l |(AB)_jl| u_bound,
    with Y_k a bound on |x_k| over the sub-interval. For a coordinate without limit rows, Y_k = X_k bounds
    |x_k(t)| for every t >= 0, every x0 in the region box and every input |u| <= u_bound
    (`reachable_abs_bound`). For a LIMITED coordinate we use its own limit, Y_k = c_k = max(|lb_k|, |ub_k|).
    This is not circular (self-consistency argument): let S_k be the sup of |x_k| on the sub-interval and
    K = |A^2| restricted to the limited coordinates. The margins below are built with Y = c, so the bounds give
    S - c <= (tau^2/8) K (S - c) componentwise (interior sub-intervals; tau^2/2 for the Taylor one). K >= 0,
    so if the spectral radius of (tau^2/2) K is < 1 then (I - (tau^2/2)K)^{-1} >= 0 and S <= c. The
    constructor checks this condition for tau = delta_max / n_check (worst case). M_j is maximized over modes.
  * Interior sub-intervals [a, b] of length tau: a function with |f''| <= M satisfies
        f(t) <= max(f(a), f(b)) + M tau^2 / 8,
    so requiring both end points to satisfy f <= ub - M tau^2/8 (same for the lower limit) covers the interval.
    A check point shared by two sub-intervals gets the larger of the two margins.
  * First sub-interval of phase 0 starts at x0, which cannot be tightened. Taylor with remainder gives
        f(t) <= f(0) + t f'(0) + M t^2 / 2,   f'(0) = A_j x0 + B_j u_0,
    convex in t, so for t in [0, tau] it is enough that f(0) <= ub (x0 itself inside the limits: a
    precondition, checked by the membership test) and f(0) + tau f'(0) + M tau^2/2 <= ub. One extra row per
    limit and side, linear in u_0.

With the rows satisfied the limits hold at EVERY t in [0, T], provided X_k is a valid bound. X_k is computed
numerically (fine time grid + safety factor, see `reachable_abs_bound`), not with interval arithmetic: this is
the one non-rigorous ingredient, and it is stated as such.

Coordinates whose limit can never be reached from the region (X_k <= limit) get no rows (provably inactive).

Shapes (batch-first, float64): delta (B, N), x0 (B, n), u (B, N, m). Rows are returned as G (B, R, N*m) and
r (B, R) with the constraint G u_flat <= r. Memory: G has B * R * N * m doubles; with N = 40, n_check = 10 and
one limited coordinate R = 2 * (400 + 1) and B = 1024 this is ~ 260 MB: chunk large batches.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
import scipy.linalg as sl
import torch

from src.optimal_control import CLQRProblem


def reachable_abs_bound(prob: CLQRProblem, box: Optional[Tuple[np.ndarray, np.ndarray]] = None,
                        t_end: float = 200.0, dt: float = 1e-3, safety: float = 1.05) -> np.ndarray:
    """X_k >= sup |x_k(t)| over t in [0, t_end], x0 in `box` (default prob.x0_box), any input |u| <= u_bound.

    Single mode only (x(t) = e^{At} x0 + int_0^t e^{A(t-s)} B u(s) ds):
        |x_k(t)| <= max_{x0 in box} |e_k' e^{At} x0| + u_bound * int_0^t |e_k' e^{As} B|_1 ds,
    which is tight (attained by a bang-bang input). The sup over t and the integral are evaluated on a grid of
    step dt and multiplied by `safety`: numerical, not interval arithmetic. t_end must cover every trajectory the
    bound is used for (closed-loop runs included: any concatenation of plans from the box is one trajectory
    from the box with a bounded input, so a long t_end covers receding-horizon simulations up to t_end).
    """
    if len(prob.A) != 1:
        raise NotImplementedError("reachable_abs_bound is written for single-mode problems")
    A, B = prob.A[0], prob.B[0]
    lo, hi = prob.x0_box if box is None else box
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    u_bound = float(np.max(np.maximum(np.abs(prob.u_lb), np.abs(prob.u_ub))))
    n = A.shape[0]
    step = sl.expm(A * dt)
    Phi = np.eye(n)
    free = np.zeros(n)
    integral = np.zeros(n)
    prev = np.abs(Phi @ B).sum(1)
    for _ in range(int(np.ceil(t_end / dt))):
        # max over the box of |c'x0| for each row c of Phi: corners -> sum of max(|c_l lo_l|, |c_l hi_l|)
        free = np.maximum(free, np.maximum(np.abs(Phi * lo), np.abs(Phi * hi)).sum(1))
        Phi = step @ Phi
        cur = np.abs(Phi @ B).sum(1)
        integral += 0.5 * dt * (prev + cur)
        prev = cur
    return safety * (free + u_bound * integral)


class StateConstraints:
    """Rows G(delta, x0) u <= r(delta, x0) for continuous-time state limits (see module docstring)."""

    def __init__(self, prob: CLQRProblem, n_check: int = 10, coords: Optional[Sequence[int]] = None,
                 region_box: Optional[Tuple[np.ndarray, np.ndarray]] = None, t_end: float = 200.0):
        if prob.state_lb is None or prob.state_ub is None:
            raise ValueError("problem has no state limits")
        self.prob = prob
        self.n_check = int(n_check)
        self.X = reachable_abs_bound(prob, region_box, t_end=t_end)
        lb, ub = np.asarray(prob.state_lb, float), np.asarray(prob.state_ub, float)
        if coords is None:   # only limits that some trajectory from the region could reach
            coords = [k for k in range(prob.n) if self.X[k] > min(-lb[k], ub[k])]
        self.coords = list(coords)
        self.lb, self.ub = lb[self.coords], ub[self.coords]
        u_bound = float(np.max(np.maximum(np.abs(prob.u_lb), np.abs(prob.u_ub))))
        Y = self.X.copy()
        c_lim = np.maximum(np.abs(self.lb), np.abs(self.ub))
        Y[self.coords] = np.minimum(Y[self.coords], c_lim)          # self-consistent bound (docstring)
        M = np.zeros(prob.n)
        K = np.zeros((len(self.coords), len(self.coords)))
        for A, B in zip(prob.A, prob.B):
            A2 = np.abs(A @ A)
            M = np.maximum(M, A2 @ Y + np.abs(A @ B).sum(1) * u_bound)
            K = np.maximum(K, A2[np.ix_(self.coords, self.coords)])
        tau_max = prob.delta_max / self.n_check
        rho = float(np.max(np.abs(np.linalg.eigvals(K)))) if len(self.coords) else 0.0
        if rho * tau_max ** 2 / 2 >= 1:
            raise ValueError(f"n_check too small for the self-consistent curvature bound "
                             f"(rho tau^2/2 = {rho * tau_max ** 2 / 2:.3f} >= 1)")
        self.self_consistency = rho * tau_max ** 2 / 2
        self.M = M[self.coords]                       # curvature bounds of the limited coordinates
        self._mats = {}

    # ------------------------------------------------------------------ helpers
    @property
    def n_rows(self) -> int:
        return 2 * len(self.coords) * (self.prob.N * self.n_check + 1)

    def _AB(self, device):
        key = str(device)
        if key not in self._mats:
            p = self.prob
            n, m = p.n, p.m
            aug = []
            for A, B in zip(p.A, p.B):
                Z = np.zeros((n + m, n + m))
                Z[:n, :n], Z[:n, n:] = A, B
                aug.append(Z)
            t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float64, device=device)
            self._mats[key] = dict(aug=t(np.array(aug)), A=t(np.array(p.A)), B=t(np.array(p.B)),
                                   M=t(self.M), lb=t(self.lb), ub=t(self.ub),
                                   sel=torch.as_tensor(self.coords, device=device))
        return self._mats[key]

    def _sub_exps(self, delta, d):
        """Phi, Gam at s * delta_i / n_check, s = 1..n_check: shapes (B, N, ns, n, n) and (B, N, ns, n, m)."""
        p, ns = self.prob, self.n_check
        n = p.n
        frac = torch.arange(1, ns + 1, dtype=torch.float64, device=delta.device) / ns
        t = delta[:, :, None] * frac                                     # (B, N, ns)
        modes = torch.as_tensor([p.mode(i) for i in range(p.N)], device=delta.device)
        aug = d['aug'][modes]                                            # (N, n+m, n+m)
        E = torch.linalg.matrix_exp(t[..., None, None] * aug[None, :, None])
        return E[..., :n, :n], E[..., :n, n:]

    def _margins(self, delta):
        """Margins at the check points (B, N, ns, c) and Taylor terms for the first sub-interval (B, c)."""
        d = self._AB(delta.device)
        tau = delta / self.n_check                                        # (B, N)
        m_int = tau[..., None] ** 2 / 8.0 * d['M']                        # (B, N, c) interval margins
        B_, N, ns = delta.shape[0], delta.shape[1], self.n_check
        left = m_int[:, :, None, :].expand(B_, N, ns, -1).clone()
        left[:, 0, 0, :] = 0.0                                            # I_{0,1} handled by Taylor row
        right = torch.empty_like(left)
        if ns > 1:
            right[:, :, :-1, :] = m_int[:, :, None, :]
        right[:, :-1, -1, :] = m_int[:, 1:, :]
        right[:, -1, -1, :] = 0.0
        return torch.maximum(left, right), tau[:, 0]

    # ------------------------------------------------------------------ main API
    def check_states(self, u, delta, x0):
        """States at the check points, shape (B, N, ns, n) (cheap rollout, no rows)."""
        d = self._AB(delta.device)
        Phi, Gam = self._sub_exps(delta, d)
        x = x0.to(torch.float64)
        out = []
        for i in range(self.prob.N):
            xs = torch.einsum('bsij,bj->bsi', Phi[:, i], x) + torch.einsum('bsij,bj->bsi', Gam[:, i], u[:, i])
            out.append(xs)
            x = xs[:, -1]
        return torch.stack(out, 1)

    def violation(self, u, delta, x0):
        """Values G u - r (B, R) without forming G; <= 0 everywhere means the plan meets the limits for all t.

        Row order: [upper rows, lower rows], each = [check points (phase-major), Taylor row] per coordinate.
        """
        u = u.to(torch.float64)
        delta = delta.to(torch.float64)
        x0 = x0.to(torch.float64)
        d = self._AB(delta.device)
        xs = self.check_states(u, delta, x0)[..., d['sel']]               # (B, N, ns, c)
        marg, tau0 = self._margins(delta)
        A0, B0 = d['A'][self.prob.mode(0)], d['B'][self.prob.mode(0)]
        fdot0 = (x0 @ A0.T + u[:, 0] @ B0.T)[:, d['sel']]                 # (B, c)
        x00 = x0[:, d['sel']]
        quad = 0.5 * d['M'] * tau0[:, None] ** 2
        Bt = xs.shape[0]
        up = torch.cat([(xs + marg - d['ub']).reshape(Bt, -1, xs.shape[-1]),
                        (x00 + tau0[:, None] * fdot0 + quad - d['ub'])[:, None]], 1)
        lo = torch.cat([(-xs + marg + d['lb']).reshape(Bt, -1, xs.shape[-1]),
                        (-x00 - tau0[:, None] * fdot0 + quad + d['lb'])[:, None]], 1)
        # (B, rows_per_coord, c) -> coordinate-major
        return torch.cat([up.transpose(1, 2).reshape(Bt, -1), lo.transpose(1, 2).reshape(Bt, -1)], 1)

    def rows(self, delta, x0):
        """G (B, R, N*m), r (B, R): the plan meets the limits for all t if G @ u.reshape(B, -1) <= r.

        Same row order as `violation`. Differentiable in delta and x0 (torch autograd through matrix_exp).
        """
        p = self.prob
        delta = delta.to(torch.float64)
        x0 = x0.to(torch.float64)
        d = self._AB(delta.device)
        Phi, Gam = self._sub_exps(delta, d)
        Bt, N, ns, n, m = delta.shape[0], p.N, self.n_check, p.n, p.m
        sel = d['sel']
        c = len(self.coords)
        P = torch.eye(n, dtype=torch.float64, device=delta.device).expand(Bt, n, n)
        Qm = torch.zeros(Bt, n, N * m, dtype=torch.float64, device=delta.device)
        Gs, offs = [], []
        for i in range(N):
            Pc = torch.einsum('bsij,bjk->bsik', Phi[:, i], P)                 # (B, ns, n, n)
            Qc = torch.einsum('bsij,bjk->bsik', Phi[:, i], Qm)                # (B, ns, n, N*m)
            Qc = torch.cat([Qc[..., :i * m], Qc[..., i * m:(i + 1) * m] + Gam[:, i], Qc[..., (i + 1) * m:]], -1)
            Gs.append(Qc[:, :, sel])                                          # (B, ns, c, N*m)
            offs.append(torch.einsum('bsck,bk->bsc', Pc[:, :, sel], x0))
            P, Qm = Pc[:, -1], Qc[:, -1]
        G = torch.stack(Gs, 1)                                                # (B, N, ns, c, N*m)
        off = torch.stack(offs, 1)                                            # (B, N, ns, c)
        marg, tau0 = self._margins(delta)
        A0, B0 = d['A'][p.mode(0)], d['B'][p.mode(0)]
        x00 = x0[:, sel]
        # Taylor row: x0_j + tau0 (A_j x0 + B_j u_0) + M tau0^2/2 <= ub
        Gt = torch.zeros(Bt, c, N * m, dtype=torch.float64, device=delta.device)
        Gt = torch.cat([tau0[:, None, None] * B0[sel][None], Gt[..., m:]], -1)
        offt = x00 + tau0[:, None] * (x0 @ A0.T)[:, sel]
        quad = 0.5 * d['M'] * tau0[:, None] ** 2
        Gpts = G.permute(0, 3, 1, 2, 4).reshape(Bt, c, N * ns, N * m)
        Gup = torch.cat([Gpts, Gt[:, :, None]], 2)                             # (B, c, N*ns+1, N*m)
        rup = torch.cat([(d['ub'] - marg - off).permute(0, 3, 1, 2).reshape(Bt, c, N * ns),
                         (d['ub'] - quad - offt)[:, :, None]], 2)
        rlo = torch.cat([(-d['lb'] - marg + off).permute(0, 3, 1, 2).reshape(Bt, c, N * ns),
                         (-d['lb'] - quad + offt)[:, :, None]], 2)
        G_all = torch.cat([Gup.reshape(Bt, -1, N * m), -Gup.reshape(Bt, -1, N * m)], 1)
        r_all = torch.cat([rup.reshape(Bt, -1), rlo.reshape(Bt, -1)], 1)
        return G_all, r_all


# ---------------------------------------------------------------------------------------------------------------
# Starting states for which a valid plan exists (dataset of step 5: "only states where the solution exists")
# ---------------------------------------------------------------------------------------------------------------

def uniform_grid(prob: CLQRProblem) -> np.ndarray:
    """Reference durations delta_c = T/N (the certified grid used by the duration guard)."""
    return np.full(prob.N, prob.T / prob.N)


def feasible_on_grid(sc: StateConstraints, x0s: np.ndarray, delta: Optional[np.ndarray] = None,
                     chunk: int = 256) -> np.ndarray:
    """Boolean (B,): True if some |u| <= u_bound meets every limit row (margins included) with durations `delta`
    (default: uniform grid), and x0 itself is inside the limits. One linear program per state (HiGHS).

    Sufficient for "a valid plan exists" (other durations may work where the grid does not), and exactly the
    condition the duration guard needs (lambda = 0 always works for these states).
    """
    from scipy.optimize import linprog
    prob = sc.prob
    x0s = np.atleast_2d(np.asarray(x0s, float))
    delta = uniform_grid(prob) if delta is None else np.asarray(delta, float)
    bounds = [(float(l), float(h)) for _ in range(prob.N) for l, h in zip(prob.u_lb, prob.u_ub)]   # u flat = (N, m)
    out = np.zeros(len(x0s), dtype=bool)
    lb_all, ub_all = np.asarray(prob.state_lb, float), np.asarray(prob.state_ub, float)
    for s in range(0, len(x0s), chunk):
        xb = x0s[s:s + chunk]
        G, r = sc.rows(torch.tensor(np.broadcast_to(delta, (len(xb), prob.N)).copy()), torch.tensor(xb))
        G, r = G.numpy(), r.numpy()
        for k, x0 in enumerate(xb):
            if np.any(x0 < lb_all) or np.any(x0 > ub_all):
                continue
            res = linprog(np.zeros(prob.N * prob.m), A_ub=G[k], b_ub=r[k], bounds=bounds, method="highs")
            out[s + k] = res.status == 0
    return out


def sample_feasible_states(sc: StateConstraints, n: int, rng: np.random.Generator,
                           box: Optional[Tuple[np.ndarray, np.ndarray]] = None, batch: int = 512):
    """n states uniform on box ∩ X0 (rejection sampling with `feasible_on_grid`). Returns (states, acceptance)."""
    lo, hi = sc.prob.x0_box if box is None else box
    kept, tried = [], 0
    while sum(len(k) for k in kept) < n:
        cand = rng.uniform(lo, hi, (batch, len(lo)))
        kept.append(cand[feasible_on_grid(sc, cand)])
        tried += batch
    states = np.concatenate(kept)[:n]
    return states, sum(len(k) for k in kept) / tried
