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
    S - c <= (tau^2/8) K (S - c) componentwise. K >= 0, so if the spectral radius of (tau^2/8) K is < 1 then
    (I - (tau^2/8)K)^{-1} >= 0 and S <= c. The constructor checks this for tau = delta_max / n_check (worst
    case). M_j is maximized over modes.
  * Every sub-interval [a, b] (length tau = delta_i / n_check, margin m_i = M tau^2 / 8): a function with
    |f''| <= M satisfies f(t) <= max(f(a), f(b)) + M tau^2 / 8, so both end points must satisfy
    f <= ub - m_i (and f >= lb + m_i). A check point shared by two sub-intervals gets the larger margin.
    The first point is x0 itself: its row x0_j + m_0 <= ub does not depend on u, only on delta_0 (a
    requirement on the starting state and the first duration).

Why one rule everywhere (and not a separate rule for the first sub-interval): the tightened problem must be
shift-invariant for recursive feasibility. The tail of a valid plan, started from its node x_1, meets the new
rows exactly: x_1 had margin max(m_0, m_1) >= m_1 (its new first margin), every later point keeps its margin,
and the appended terminal phase is covered by `terminal_level` (rows with margins for every holding time).
(A first version used a Taylor row with margin M tau^2/2 for the first sub-interval: not shift-invariant.)

With the rows satisfied the limits hold at EVERY t in [0, T], provided X_k is a valid bound. Two choices:
  * default: X_k computed numerically (fine time grid + safety factor, see `reachable_abs_bound`), not with
    interval arithmetic: not rigorous, and it needs a stable A for a finite bound over long times;
  * `cost_level=W` (rigorous, any stabilizable system; decisions.md 2026-12-08): X_k from the cost, valid along
    every plan whose cost is at most W (`cost_state_bound`). In the closed loop with the acceptance rule every
    applied plan has cost <= the first one, so the starting region must be restricted to cost <= W.

Coordinates whose limit can never be reached from the region (X_k <= limit) get no rows (provably inactive).

Shapes (batch-first, float64): delta (B, N), x0 (B, n), u (B, N, m). Rows are returned as G (B, R, N*m) and
r (B, R) with the constraint G u_flat <= r. Row order: [upper block, lower block], each coordinate-major with
[N*n_check check points (phase-major), x0 row]. Memory: G has B * R * N * m doubles; with N = 40, n_check = 10
and one limited coordinate R = 2 * (400 + 1) and B = 1024 this is ~ 260 MB: chunk large batches.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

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


def cost_state_bound(prob: CLQRProblem, cost_level: float) -> np.ndarray:
    """X_k with |x_k(t)| <= X_k at every time t of every plan (any |u|, any durations) whose cost J <= cost_level.

    Rigorous (up to floating point). The cost still to come from time t is
        1/2 int_t^T (x'Qx + u'Ru) ds + 1/2 x(T)'E x(T) >= 1/2 x(t)' P(T - t) x(t),
    the value of the unconstrained continuous-input LQ problem over the remaining time, where P solves the
    Riccati equation backward from P(0) = E. If E >= P_inf (stabilizing algebraic Riccati solution), the
    comparison principle for the Riccati flow gives P(s) >= P_inf for all s >= 0. Hence x(t)'P_inf x(t) <= 2 J
    and |x_k(t)| <= sqrt(2 J (P_inf^-1)_kk) (max of a coordinate over an ellipsoid). Raises if E >= P_inf fails.
    """
    if len(prob.A) != 1:
        raise NotImplementedError("cost_state_bound is written for single-mode problems")
    P = sl.solve_continuous_are(prob.A[0], prob.B[0], prob.Q, prob.R)
    gap = float(np.linalg.eigvalsh(0.5 * (prob.E - P + (prob.E - P).T)).min())
    if gap < 0:
        raise ValueError(f"cost_state_bound needs E >= P_inf (min eigenvalue of E - P_inf = {gap:.3e})")
    return np.sqrt(2.0 * float(cost_level) * np.diag(np.linalg.inv(P)))


class StateConstraints:
    """Rows G(delta, x0) u <= r(delta, x0) for continuous-time state limits (see module docstring)."""

    def __init__(self, prob: CLQRProblem, n_check: int = 10, coords: Optional[Sequence[int]] = None,
                 region_box: Optional[Tuple[np.ndarray, np.ndarray]] = None, t_end: float = 200.0,
                 cost_level: Optional[float] = None):
        if prob.state_lb is None or prob.state_ub is None:
            raise ValueError("problem has no state limits")
        self.prob = prob
        self.n_check = int(n_check)
        self.cost_level = None if cost_level is None else float(cost_level)
        if cost_level is None:
            self.X = reachable_abs_bound(prob, region_box, t_end=t_end)
        else:
            self.X = cost_state_bound(prob, cost_level)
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
        if rho * tau_max ** 2 / 8 >= 1:
            raise ValueError(f"n_check too small for the self-consistent curvature bound "
                             f"(rho tau^2/8 = {rho * tau_max ** 2 / 8:.3f} >= 1)")
        self.self_consistency = rho * tau_max ** 2 / 8
        self.M = M[self.coords]                       # curvature bounds of the limited coordinates
        self._mats = {}
        # terminal set level consistent with the rows (None if the problem has no terminal constraint)
        self.terminal_alpha = None
        if prob.terminal_alpha is not None and prob.K_term is not None:
            self.terminal_alpha = self.terminal_level(prob.E, prob.K_term)['alpha']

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
                                   sel=torch.as_tensor(self.coords, device=device, dtype=torch.long))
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
        """Margins at the check points (B, N, ns, c) and at x0 (B, c); interval margins m_i (B, N, c)."""
        d = self._AB(delta.device)
        m_int = (delta / self.n_check)[..., None] ** 2 / 8.0 * d['M']      # (B, N, c)
        B_, N, ns = delta.shape[0], delta.shape[1], self.n_check
        left = m_int[:, :, None, :].expand(B_, N, ns, -1)
        right = torch.empty(B_, N, ns, m_int.shape[-1], dtype=delta.dtype, device=delta.device)
        if ns > 1:
            right[:, :, :-1, :] = m_int[:, :, None, :]
        right[:, :-1, -1, :] = m_int[:, 1:, :]
        right[:, -1, -1, :] = 0.0
        return torch.maximum(left, right), m_int[:, 0], m_int

    def _dmargins(self, delta):
        """d margin / d delta: points (B, c, N*ns, N) and x0 row (B, c, N) (closed form, see _margins)."""
        d = self._AB(delta.device)
        Bt, N, ns = delta.shape[0], self.prob.N, self.n_check
        c = len(self.coords)
        m_int = (delta / ns)[..., None] ** 2 / 8.0 * d['M']
        dm = (delta / (4.0 * ns ** 2))[..., None] * d['M']                       # dm_k / ddelta_k (B, N, c)
        dmarg = torch.zeros(Bt, N, ns, c, N, dtype=torch.float64, device=delta.device)
        ar = torch.arange(N, device=delta.device)
        dmarg[:, ar, :, :, ar] = dm.permute(1, 0, 2)[:, :, None, :].expand(N, Bt, ns, c)
        if N > 1:   # last point of phase i < N-1: max(m_i, m_{i+1}) (ties: derivative of m_i)
            nxt = m_int[:, 1:] > m_int[:, :-1]
            i_idx = torch.arange(N - 1, device=delta.device)
            last = dmarg[:, :-1, -1]
            last.zero_()
            last[:, i_idx, :, i_idx] = torch.where(nxt, 0.0, dm[:, :-1]).permute(1, 0, 2)
            last[:, i_idx, :, i_idx + 1] = torch.where(nxt, dm[:, 1:], 0.0).permute(1, 0, 2)
        d0 = torch.zeros(Bt, c, N, dtype=torch.float64, device=delta.device)
        d0[:, :, 0] = dm[:, 0]
        return dmarg.permute(0, 3, 1, 2, 4).reshape(Bt, c, N * ns, N), d0

    def _propagate(self, u, delta, x0, want_G: bool, want_D: bool):
        """One pass over the phases: check-point values of the limited coordinates (B, c, N*ns) if u is given,
        their u-columns G (B, c, N*ns, N*m) and offsets (B, c, N*ns) if want_G, delta-derivatives (B, c, N*ns, N)
        if want_D (needs u), and the end-state map x_N = PN x0 + QN u."""
        p = self.prob
        d = self._AB(delta.device)
        Phi, Gam = self._sub_exps(delta, d)
        Bt, N, ns, n, m = delta.shape[0], p.N, self.n_check, p.n, p.m
        sel = d['sel']
        frac = torch.arange(1, ns + 1, dtype=torch.float64, device=delta.device) / ns
        P = torch.eye(n, dtype=torch.float64, device=delta.device).expand(Bt, n, n)
        Qm = torch.zeros(Bt, n, N * m, dtype=torch.float64, device=delta.device)
        D = torch.zeros(Bt, n, N, dtype=torch.float64, device=delta.device)
        x = x0
        Xs, Gs, Os, Ds = [], [], [], []
        for i in range(N):
            k = p.mode(i)
            if u is not None:
                xs = torch.einsum('bsij,bj->bsi', Phi[:, i], x) + torch.einsum('bsij,bj->bsi', Gam[:, i], u[:, i])
                Xs.append(xs[:, :, sel])
            if want_G:
                Pc = torch.einsum('bsij,bjk->bsik', Phi[:, i], P)
                Qc = torch.einsum('bsij,bjk->bsik', Phi[:, i], Qm)
                Qc = torch.cat([Qc[..., :i * m], Qc[..., i * m:(i + 1) * m] + Gam[:, i], Qc[..., (i + 1) * m:]], -1)
                Gs.append(Qc[:, :, sel])
                Os.append(torch.einsum('bsck,bk->bsc', Pc[:, :, sel], x0))
                P, Qm = Pc[:, -1], Qc[:, -1]
            if want_D:
                Dc = torch.einsum('bsij,bjk->bsik', Phi[:, i], D)
                xdot = xs @ d['A'][k].T + (u[:, i] @ d['B'][k].T)[:, None]
                Dc = torch.cat([Dc[..., :i], Dc[..., i:i + 1] + (frac[None, :, None] * xdot)[..., None],
                                Dc[..., i + 1:]], -1)
                Ds.append(Dc[:, :, sel])
                D = Dc[:, -1]
            if u is not None:
                x = xs[:, -1]
        c = len(self.coords)
        out = {}
        if u is not None:
            out['X'] = torch.stack(Xs, 1).permute(0, 3, 1, 2).reshape(Bt, c, N * ns)
            out['xN'] = x
        if want_G:
            out['G'] = torch.stack(Gs, 1).permute(0, 3, 1, 2, 4).reshape(Bt, c, N * ns, N * m)
            out['off'] = torch.stack(Os, 1).permute(0, 3, 1, 2).reshape(Bt, c, N * ns)
            out['PN'], out['QN'] = P, Qm
        if want_D:
            out['D'] = torch.stack(Ds, 1).permute(0, 3, 1, 2, 4).reshape(Bt, c, N * ns, N)
        return out

    @staticmethod
    def _cat_rows(pts_up, x0_up, pts_lo, x0_lo):
        """[upper: (c, N*ns + 1) rows, lower: same], flattened coordinate-major. Inputs (B, c, N*ns, ...)."""
        Bt = pts_up.shape[0]
        up = torch.cat([pts_up, x0_up[:, :, None]], 2)
        lo = torch.cat([pts_lo, x0_lo[:, :, None]], 2)
        tail = up.shape[3:]
        return torch.cat([up.reshape(Bt, -1, *tail), lo.reshape(Bt, -1, *tail)], 1)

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
        """Values G u - r (B, R) without forming G; <= 0 everywhere means the plan meets the limits for all t."""
        u, delta, x0 = u.to(torch.float64), delta.to(torch.float64), x0.to(torch.float64)
        d = self._AB(delta.device)
        o = self._propagate(u, delta, x0, want_G=False, want_D=False)
        marg, m0, _ = self._margins(delta)
        Bt, c = delta.shape[0], len(self.coords)
        marg = marg.permute(0, 3, 1, 2).reshape(Bt, c, -1)
        x00 = x0[:, d['sel']]
        ub, lb = d['ub'][None, :, None], d['lb'][None, :, None]
        return self._cat_rows(o['X'] + marg - ub, x00 + m0 - d['ub'], -o['X'] + marg + lb, -x00 + m0 + d['lb'])

    def rows(self, delta, x0):
        """G (B, R, N*m), r (B, R): the plan meets the limits for all t if G @ u.reshape(B, -1) <= r.
        Differentiable in delta and x0 (torch autograd through matrix_exp)."""
        delta, x0 = delta.to(torch.float64), x0.to(torch.float64)
        d = self._AB(delta.device)
        o = self._propagate(None, delta, x0, want_G=True, want_D=False)
        marg, m0, _ = self._margins(delta)
        Bt, c, Nm = delta.shape[0], len(self.coords), self.prob.N * self.prob.m
        marg = marg.permute(0, 3, 1, 2).reshape(Bt, c, -1)
        x00 = x0[:, d['sel']]
        zero = torch.zeros(Bt, c, Nm, dtype=torch.float64, device=delta.device)
        ub, lb = d['ub'][None, :, None], d['lb'][None, :, None]
        G = self._cat_rows(o['G'], zero, -o['G'], zero)
        r = self._cat_rows(ub - marg - o['off'], d['ub'] - m0 - x00, -lb - marg + o['off'], -d['lb'] - m0 + x00)
        return G, r

    def violation_and_jacobians(self, u, delta, x0):
        """v = G u - r (B, R), Ju = dv/du = G (B, R, N*m), Jd = dv/ddelta (B, R, N): analytic, one pass.

        Moving the end of phase k by d delta_k shifts every later state by Psi * xdot, where xdot = A x_{k+1} +
        B u_k is the velocity at the end of phase k and Psi the state transition to the later time (the same
        matrices that carry the input columns G). Inside phase i, the check point at s/ns * delta_i moves with
        delta_i at rate s/ns, giving (s/ns)(A x + B u_i). Margins: closed form (`_dmargins`).
        """
        u, delta, x0 = u.to(torch.float64), delta.to(torch.float64), x0.to(torch.float64)
        d = self._AB(delta.device)
        o = self._propagate(u, delta, x0, want_G=True, want_D=True)
        marg, m0, _ = self._margins(delta)
        dmarg, dm0 = self._dmargins(delta)
        Bt, c, Nm = delta.shape[0], len(self.coords), self.prob.N * self.prob.m
        marg = marg.permute(0, 3, 1, 2).reshape(Bt, c, -1)
        x00 = x0[:, d['sel']]
        ub, lb = d['ub'][None, :, None], d['lb'][None, :, None]
        v = self._cat_rows(o['X'] + marg - ub, x00 + m0 - d['ub'], -o['X'] + marg + lb, -x00 + m0 + d['lb'])
        zero = torch.zeros(Bt, c, Nm, dtype=torch.float64, device=delta.device)
        Ju = self._cat_rows(o['G'], zero, -o['G'], zero)
        Jd = self._cat_rows(o['D'] + dmarg, dm0, -o['D'] + dmarg, dm0)
        return v, Ju, Jd

    def rows_and_end_map(self, delta, x0):
        """rows() and end_map() from one pass: (G, r, off, Q)."""
        delta, x0 = delta.to(torch.float64), x0.to(torch.float64)
        d = self._AB(delta.device)
        o = self._propagate(None, delta, x0, want_G=True, want_D=False)
        marg, m0, _ = self._margins(delta)
        Bt, c, Nm = delta.shape[0], len(self.coords), self.prob.N * self.prob.m
        marg = marg.permute(0, 3, 1, 2).reshape(Bt, c, -1)
        x00 = x0[:, d['sel']]
        zero = torch.zeros(Bt, c, Nm, dtype=torch.float64, device=delta.device)
        ub, lb = d['ub'][None, :, None], d['lb'][None, :, None]
        G = self._cat_rows(o['G'], zero, -o['G'], zero)
        r = self._cat_rows(ub - marg - o['off'], d['ub'] - m0 - x00, -lb - marg + o['off'], -d['lb'] - m0 + x00)
        return G, r, torch.einsum('bij,bj->bi', o['PN'], x0), o['QN']

    def end_map(self, delta, x0):
        """x_N = off + Q u: returns off (B, n), Q (B, n, N*m)."""
        delta, x0 = delta.to(torch.float64), x0.to(torch.float64)
        o = self._propagate(None, delta, x0, want_G=True, want_D=False)
        return torch.einsum('bij,bj->bi', o['PN'], x0), o['QN']

    def terminal_level(self, E: np.ndarray, K: np.ndarray, n_delta: int = 400, safety: float = 0.99) -> Dict:
        """Largest alpha such that from every x with x'Ex <= alpha, the terminal law u = Kx held for ANY
        delta in [delta_min, delta_max] meets this object's rows (x and every check point of the phase inside
        the limits tightened by the margin m(delta)) and the input box. With the terminal condition the set is
        invariant, so the shifted plan's appended phase is always valid (recursive feasibility). Uses
        max_{x'Ex <= alpha} c'x = sqrt(alpha c'E^-1 c) (exact); the holding times are a grid of n_delta values
        and alpha is multiplied by `safety` (numerical)."""
        p = self.prob
        A, B = p.A[0], p.B[0]
        n, m = p.n, p.m
        Einv = np.linalg.inv(E)
        ulim = np.minimum(np.abs(p.u_lb), np.abs(p.u_ub))
        roots = {}
        for i in range(m):
            q = K[i] @ Einv @ K[i]
            if q > 0:
                roots[f'u{i + 1}'] = ulim[i] / np.sqrt(q)
        Z = np.zeros((n + m, n + m))
        Z[:n, :n], Z[:n, n:] = A, B
        for jj, j in enumerate(self.coords):
            lim = min(-self.lb[jj], self.ub[jj])
            best = np.inf
            for dl in np.linspace(p.delta_min, p.delta_max, n_delta):
                marg = self.M[jj] * (dl / self.n_check) ** 2 / 8.0
                w = 0.0
                for s in range(self.n_check + 1):
                    Mt = sl.expm(Z * dl * s / self.n_check)
                    cvec = (Mt[:n, :n] + Mt[:n, n:] @ K)[j]                 # row j of Phi_K(t)
                    w = max(w, np.sqrt(cvec @ Einv @ cvec))
                best = min(best, (lim - marg) / w)
            roots[f'x{j + 1}'] = best
        which = min(roots, key=roots.get)
        return dict(alpha=safety * float(roots[which]) ** 2, active=which,
                    **{f'alpha_{k}': float(v) ** 2 for k, v in roots.items()})


# ---------------------------------------------------------------------------------------------------------------
# Starting states for which a valid plan exists (dataset of step 5: "only states where the solution exists")
# ---------------------------------------------------------------------------------------------------------------

def uniform_grid(prob: CLQRProblem) -> np.ndarray:
    """Reference durations delta_c = T/N (the certified grid used by the duration guard)."""
    return np.full(prob.N, prob.T / prob.N)


def inscribed_box(E: np.ndarray, alpha: float) -> np.ndarray:
    """Half-widths h of a box inside {x'Ex <= alpha}: h_i = c / sqrt(E_ii), c^2 1'D|E|D 1 = alpha."""
    dd = 1.0 / np.sqrt(np.diag(E))
    return np.sqrt(alpha / (dd @ np.abs(E) @ dd)) * dd


def feasible_on_grid(sc: StateConstraints, x0s: np.ndarray, delta: Optional[np.ndarray] = None,
                     chunk: int = 256) -> np.ndarray:
    """Boolean (B,): True if some |u| <= u_bound meets every limit row (margins included) with durations `delta`
    (default: uniform grid), and, if the problem has a terminal set, ends in a box inscribed in it (linear,
    conservative). One linear program per state (HiGHS).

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
    h = inscribed_box(prob.E, sc.terminal_alpha) if sc.terminal_alpha is not None else None
    for s in range(0, len(x0s), chunk):
        xb = x0s[s:s + chunk]
        dt = torch.tensor(np.broadcast_to(delta, (len(xb), prob.N)).copy())
        G, r = sc.rows(dt, torch.tensor(xb))
        G, r = G.numpy(), r.numpy()
        if h is not None:
            off, QN = sc.end_map(dt, torch.tensor(xb))
            off, QN = off.numpy(), QN.numpy()
        for k, x0 in enumerate(xb):
            if np.any(x0 < lb_all) or np.any(x0 > ub_all):
                continue
            A_ub, b_ub = G[k], r[k]
            if h is not None:
                A_ub = np.vstack([A_ub, QN[k], -QN[k]])
                b_ub = np.r_[b_ub, h - off[k], h + off[k]]
            res = linprog(np.zeros(prob.N * prob.m), A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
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
