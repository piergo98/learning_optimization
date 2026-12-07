"""Certificates over the continuum of phase lengths for the terminal ingredients of Theorem 1 (point 4a,
decisions.md 2026-12-08). Single-mode problems.

With the terminal law u = K x held for t seconds, x(t) = Psi(t) x, Psi(t) = e^{At} + Gam(t) K, and
    Psi'(t) = e^{At} F,  Psi''(t) = e^{At} A F,  F = A + B K.
The terminal condition of report.tex (Assumption 2) is D(delta) <= 0 for every delta in [delta_min, delta_max], with
    D(delta) = Psi(delta)' E Psi(delta) - E + int_0^delta (Psi' Q Psi + K' R K) dt,
    D''(delta) = 2 Psi'' E Psi' ... (closed form in `_d2_bound`).

Interval lemma (the same one used for the state-limit margins). For delta = (1-th) a + th b and any unit v,
f(delta) = v' D(delta) v is a scalar function with |f''| <= sup ||D''||, so
    f(delta) <= (1-th) f(a) + th f(b) + (b-a)^2/8 sup ||D''|| <= max(lmax D(a), lmax D(b)) + (b-a)^2/8 sup ||D''||.
Maximizing over v: lmax D(delta) <= max(lmax D(a), lmax D(b)) + (b-a)^2/8 sup_[a,b] ||D''||.
sup ||D''|| on [a, b] is bounded with ||e^{At}|| <= ||e^{Aa}|| e^{||A|| (t-a)} style bounds (below). Intervals that
fail are bisected. Everything is evaluated in float64: rigorous up to rounding errors (~1e-15 relative), which are
far below the margins certified here; not interval arithmetic.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import scipy.linalg as sl

from src.optimal_control import CLQRProblem, phase_matrices_numpy


def _single_mode(prob: CLQRProblem):
    if len(prob.A) != 1:
        raise NotImplementedError("certificates are written for single-mode problems")
    return prob.A[0], prob.B[0]


def _psi(A, B, Q, K, t):
    Phi, Gam = phase_matrices_numpy(A, B, Q, float(t))[:2]
    return Phi + Gam @ K, Phi


def terminal_matrix(prob: CLQRProblem, E: np.ndarray, K: np.ndarray, delta: float) -> np.ndarray:
    """D(delta) (same quantity as terminal.terminal_condition_eigs, written through Psi)."""
    from src.terminal import stage_matrix
    A, B = _single_mode(prob)
    PK, _ = _psi(A, B, prob.Q, K, delta)
    IK = np.vstack([np.eye(A.shape[0]), K])
    D = PK.T @ E @ PK - E + IK.T @ stage_matrix(prob, delta) @ IK
    return 0.5 * (D + D.T)


def terminal_matrix_d2(prob: CLQRProblem, E: np.ndarray, K: np.ndarray, delta: float) -> np.ndarray:
    """D''(delta) in closed form (for tests): 2 Psi1'E Psi1 + Psi'E Psi2 + Psi2'E Psi + Psi1'Q Psi + Psi'Q Psi1."""
    A, B = _single_mode(prob)
    PK, Phi = _psi(A, B, prob.Q, K, delta)
    F = A + B @ K
    P1, P2 = Phi @ F, Phi @ A @ F
    E_, Q = E, prob.Q
    return 2 * P1.T @ E_ @ P1 + PK.T @ E_ @ P2 + P2.T @ E_ @ PK + P1.T @ Q @ PK + PK.T @ Q @ P1


def _d2_bound(A, B, Q, E, K, a, b, nA):
    """Upper bound of ||D''(t)||_2 for t in [a, b]. With h = b - a and g = e^{||A|| h} >= ||e^{A(t-a)}||:
    ||Psi'(t)|| <= g ||e^{Aa} F||, ||Psi''(t)|| <= g ||e^{Aa} A F||, ||Psi(t)|| <= ||Psi(a)|| + h sup||Psi'||."""
    h = b - a
    g = np.exp(nA * h)
    PK, Phi = _psi(A, B, Q, K, a)
    F = A + B @ K
    s1 = g * np.linalg.norm(Phi @ F, 2)
    s2 = g * np.linalg.norm(Phi @ A @ F, 2)
    s0 = np.linalg.norm(PK, 2) + h * s1
    nE, nQ = np.linalg.norm(E, 2), np.linalg.norm(Q, 2)
    return 2 * nE * s1 ** 2 + 2 * nE * s0 * s2 + 2 * nQ * s1 * s0


def terminal_condition_certificate(prob: CLQRProblem, E=None, K=None, n_init: int = 200,
                                   max_intervals: int = 200000) -> Dict[str, object]:
    """Certify lmax D(delta) <= 0 for every delta in [delta_min, delta_max] by adaptive bisection.

    Returns ok, number of intervals, the certified upper bound of lmax D over the continuum (worst interval),
    the worst value at grid points, and the interval where the bound is tightest. ok = False means "not
    certified" (either the condition fails somewhere, or max_intervals was reached)."""
    A, B = _single_mode(prob)
    E = prob.E if E is None else np.asarray(E, float)
    K = prob.K_term if K is None else np.asarray(K, float)
    nA = np.linalg.norm(A, 2)
    lmax = {}

    def lm(d):
        if d not in lmax:
            lmax[d] = float(np.linalg.eigvalsh(terminal_matrix(prob, E, K, d)).max())
        return lmax[d]

    edges = list(np.geomspace(prob.delta_min, prob.delta_max, n_init + 1))
    stack = [(edges[i], edges[i + 1]) for i in range(n_init)][::-1]
    done, worst, worst_int = 0, -np.inf, None
    while stack:
        a, b = stack.pop()
        ub = max(lm(a), lm(b)) + (b - a) ** 2 / 8 * _d2_bound(A, B, prob.Q, E, K, a, b, nA)
        if ub <= 0:
            done += 1
            if ub > worst:
                worst, worst_int = ub, (a, b)
            continue
        if max(lm(a), lm(b)) > 0 or done + len(stack) >= max_intervals:
            return dict(ok=False, intervals=done + len(stack) + 1, failed_at=(a, b), lmax_a=lm(a), lmax_b=lm(b),
                        bound=ub)
        m = 0.5 * (a + b)
        stack += [(m, b), (a, m)]
    return dict(ok=True, intervals=done, certified_max=worst, tightest_interval=worst_int,
                worst_grid_value=max(lmax.values()))


def terminal_level_certificate(sc, E=None, K=None, n_delta: int = 4000) -> Dict[str, object]:
    """Certified lower bound of the terminal level of StateConstraints.terminal_level (same definition, without
    the 0.99 safety), valid for EVERY holding time delta in [delta_min, delta_max], compared with the level in use.

    Requirement, for each limited coordinate j, each check point s = 0..n_check and each delta:
        sqrt(alpha) w_s(delta) + m(delta) <= lim_j,  w_s(delta) = ||E^-1/2 Psi(s delta / n)' e_j||,
        m(delta) = M_j (delta / n)^2 / 8 (non-decreasing in delta).
    On [d_i, d_{i+1}] (h = d_{i+1} - d_i): w_s(delta) <= w_s(d_i) + (s/n) h ||E^-1/2|| sup_{t <= delta_max} ||Psi'(t)||
    (since d/dt Psi(t) = e^{At} F, and sup ||e^{At} F|| is bounded on [0, delta_max] by the same interval rule as
    in `_d2_bound`, on a grid), and m(delta) <= m(d_{i+1}). The input inclusion K X_f in U is exact (closed form).
    """
    p = sc.prob
    A, B = _single_mode(p)
    E = p.E if E is None else np.asarray(E, float)
    K = p.K_term if K is None else np.asarray(K, float)
    n = p.n
    Einv = np.linalg.inv(E)
    Eis = np.linalg.cholesky(Einv)                       # Einv = Eis Eis'  ->  ||E^-1/2 c|| = ||Eis' c||
    nEis = np.linalg.norm(Eis, 2)
    F = A + B @ K
    nA = np.linalg.norm(A, 2)
    # sup_{t in [0, delta_max]} ||e^{At} F||, bounded on a grid of step hs
    ts = np.linspace(0, p.delta_max, 2001)
    hs = ts[1] - ts[0]
    sup_dpsi = max(np.linalg.norm(sl.expm(A * t) @ F, 2) for t in ts) * np.exp(nA * hs)
    roots = {}
    ulim = np.minimum(np.abs(p.u_lb), np.abs(p.u_ub))
    for i in range(p.m):
        q = K[i] @ Einv @ K[i]
        if q > 0:
            roots[f'u{i + 1}'] = ulim[i] / np.sqrt(q)
    grid = np.linspace(p.delta_min, p.delta_max, n_delta + 1)
    nc = sc.n_check
    for jj, j in enumerate(sc.coords):
        lim = min(-sc.lb[jj], sc.ub[jj])
        W = np.zeros((len(grid), nc + 1))
        for gi, dl in enumerate(grid):
            for s in range(nc + 1):
                PK, _ = _psi(A, B, p.Q, K, dl * s / nc)
                W[gi, s] = np.linalg.norm(Eis.T @ PK[j], 2)
        h = grid[1] - grid[0]
        slope = (np.arange(nc + 1) / nc) * h * nEis * sup_dpsi
        wmax = (W[:-1] + slope[None]).max(1)
        marg = sc.M[jj] * (grid[1:] / nc) ** 2 / 8.0
        roots[f'x{j + 1}'] = float(np.min((lim - marg) / wmax))
    which = min(roots, key=roots.get)
    alpha_cert = float(roots[which]) ** 2
    return dict(ok=bool(sc.terminal_alpha is None or sc.terminal_alpha <= alpha_cert), alpha_certified=alpha_cert,
                alpha_used=sc.terminal_alpha, active=which, sup_dpsi=float(sup_dpsi))


def cost_bound_certificate(prob: CLQRProblem) -> Dict[str, float]:
    """E >= P_inf, the hypothesis of constraints.cost_state_bound (one eigenvalue computation, exact)."""
    A, B = _single_mode(prob)
    P = sl.solve_continuous_are(A, B, prob.Q, prob.R)
    gap = float(np.linalg.eigvalsh(0.5 * (prob.E - P + (prob.E - P).T)).min())
    return dict(ok=gap >= 0, min_eig_E_minus_Pinf=gap)


def certify_all(prob: CLQRProblem, sc) -> Dict[str, object]:
    """All deterministic ingredients of Theorem 1 that depend on the problem only (not on the network)."""
    from src.terminal import decrease_rate
    out = dict(terminal_condition=terminal_condition_certificate(prob),
               terminal_level=terminal_level_certificate(sc),
               cost_bound=cost_bound_certificate(prob),
               decrease_rate_c=decrease_rate(prob),        # exact: S(delta) non-decreasing in delta
               curvature_M=sc.M.tolist(), cost_level=sc.cost_level,
               state_bound=np.asarray(sc.X).tolist(), self_consistency=sc.self_consistency)
    out['ok'] = bool(out['terminal_condition']['ok'] and out['terminal_level']['ok'] and out['cost_bound']['ok']
                     and sc.cost_level is not None)
    return out


if __name__ == "__main__":
    import argparse
    import json

    from src.constraints import StateConstraints
    from src.optimal_control import pannocchia_problem

    ap = argparse.ArgumentParser()
    ap.add_argument('--cost-level', type=float, default=25.0)
    ap.add_argument('--n-check', type=int, default=10)
    args = ap.parse_args()
    prob = pannocchia_problem(40, delta_min=0.01, terminal="sampled", u_max=10, x2_limit=3.5)
    sc = StateConstraints(prob, n_check=args.n_check, cost_level=args.cost_level)
    print(json.dumps(certify_all(prob, sc), indent=1, default=str))
