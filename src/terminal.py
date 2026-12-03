"""Terminal ingredients and decrease rate of the Working note (report.tex, Sec. 3), for single-mode problems.

Notation (report.tex): one interval of length delta with constant input u has stage cost
    l(x, u, delta) = 1/2 [x; u]' Tt(delta) [x; u],   Tt = [[L, M], [M', Lam + delta R]],
with L, M, Lam the Van Loan integrals (phase_matrices_numpy). The terminal condition (Assumption 2) is
    Phi_K' E Phi_K - E + [I; K]' Tt [I; K] <= 0   for all delta in [delta_min, delta_max],
    Phi_K = e^{A delta} + Gam(delta) K.
The decrease rate is c = min_delta lambda_min(S(delta)), S = L - M (Lam + delta R)^-1 M' (= min over u of l).

What is exact and what is only checked on a grid is stated in each function. Nothing here is a certificate for
the continuum of delta unless the docstring says so.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from src.optimal_control import CLQRProblem, phase_matrices_numpy


def _single_mode(prob: CLQRProblem):
    if len(prob.A) != 1:
        raise NotImplementedError("Terminal ingredients are written for single-mode problems")
    return prob.A[0], prob.B[0]


def stage_matrix(prob: CLQRProblem, delta: float) -> np.ndarray:
    """Tt(delta), shape (n+m, n+m), symmetric."""
    A, B = _single_mode(prob)
    _, _, L, M, Lam = phase_matrices_numpy(A, B, prob.Q, delta)
    Tt = np.block([[L, M], [M.T, Lam + delta * prob.R]])
    return 0.5 * (Tt + Tt.T)


def terminal_condition_eigs(prob: CLQRProblem, deltas, E: Optional[np.ndarray] = None,
                            K: Optional[np.ndarray] = None) -> np.ndarray:
    """Largest eigenvalue of Phi_K'E Phi_K - E + [I;K]'Tt[I;K] at each delta (<= 0 means satisfied there).

    Grid check only: a value <= 0 at every grid point does not prove the condition between grid points.
    """
    A, B = _single_mode(prob)
    E = prob.E if E is None else E
    K = prob.K_term if K is None else K
    n = A.shape[0]
    IK = np.vstack([np.eye(n), K])
    out = []
    for d in np.atleast_1d(deltas):
        Phi, Gam = phase_matrices_numpy(A, B, prob.Q, d)[:2]
        PK = Phi + Gam @ K
        S = PK.T @ E @ PK - E + IK.T @ stage_matrix(prob, d) @ IK
        out.append(np.linalg.eigvalsh(0.5 * (S + S.T)).max())
    return np.array(out)


def lyapunov_terminal_is_exact(prob: CLQRProblem, tol: float = 1e-9) -> bool:
    """True if K_term = 0 and A'E + EA + Q = 0 (up to tol).

    Then the terminal condition holds with EQUALITY for every delta > 0 (exact, not a grid check):
    Phi'E Phi - E + L(delta) = 0 because L(delta) = int_0^delta e^{A's} Q e^{As} ds = E - e^{A'delta} E e^{A delta}.
    """
    A, _ = _single_mode(prob)
    E = prob.E
    return bool(np.allclose(prob.K_term, 0) and
                np.abs(A.T @ E + E @ A + prob.Q).max() <= tol * max(1.0, np.abs(prob.Q).max()))


def schur_stage(prob: CLQRProblem, delta: float) -> np.ndarray:
    """S(delta) = L - M (Lam + delta R)^-1 M', so that min_u l(x, u, delta) = 1/2 x' S x."""
    Tt = stage_matrix(prob, delta)
    n = prob.n
    L, M, W = Tt[:n, :n], Tt[:n, n:], Tt[n:, n:]
    S = L - M @ np.linalg.solve(W, M.T)
    return 0.5 * (S + S.T)


def decrease_rate(prob: CLQRProblem) -> float:
    """c = min over delta in [delta_min, delta_max] of lambda_min(S(delta)) = lambda_min(S(delta_min)).

    Exact (not a grid check): S(delta) is non-decreasing in delta (Loewner order), because for every fixed u the
    integral int_0^delta (x'Qx + u'Ru) dt is non-decreasing in delta, hence so is its minimum over u.
    So the minimum over the interval is attained at delta_min. c is O(delta_min): with delta_min = 1e-8 it is ~1e-8.
    """
    return float(np.linalg.eigvalsh(schur_stage(prob, prob.delta_min)).min())


def terminal_level_max(prob: CLQRProblem, E: Optional[np.ndarray] = None,
                       K: Optional[np.ndarray] = None) -> float:
    """Largest alpha with X_f = {x'Ex <= alpha} inside the state box and K X_f inside the input box (exact).

    Uses max_{x'Ex<=alpha} a'x = sqrt(alpha a'E^-1 a). Assumes symmetric boxes around 0 (true for our problems).
    """
    E = prob.E if E is None else E
    K = prob.K_term if K is None else K
    Einv = np.linalg.inv(E)
    alphas = [np.inf]
    if prob.state_ub is not None:
        lim = np.minimum(np.abs(prob.state_lb), np.abs(prob.state_ub))
        alphas += list(lim ** 2 / np.diag(Einv))
    uK = np.einsum('ij,jk,ik->i', K, Einv, K)
    ulim = np.minimum(np.abs(prob.u_lb), np.abs(prob.u_ub))
    alphas += [ulim[i] ** 2 / uK[i] for i in range(len(uK)) if uK[i] > 0]
    return float(min(alphas))


def reachable_E_radius(prob: CLQRProblem) -> Dict[str, float]:
    """Bound on ||x(t)||_E = sqrt(x'Ex) for every t >= 0, every x0 in prob.x0_box and every input |u| <= u_bound
    (any durations). Requires A'E + EA <= -Q with Q > 0 (true for terminal='lyapunov').

    Rigorous: x(t) = e^{At}x0 + int e^{A(t-s)}B u(s) ds and ||e^{As}||_E <= e^{-lam s},
    lam = lambda_min(Q) / (2 lambda_max(E)), give
        ||x(t)||_E <= max_{x0 in box} ||x0||_E + ||E^{1/2} B||_2 * sqrt(m) * u_bound / lam.
    """
    A, B = _single_mode(prob)
    E, Q = prob.E, prob.Q
    lyap = A.T @ E + E @ A + Q
    if np.linalg.eigvalsh(0.5 * (lyap + lyap.T)).max() > 1e-9:
        raise ValueError("Needs A'E + EA + Q <= 0 (use terminal='lyapunov')")
    lam = np.linalg.eigvalsh(Q).min() / (2 * np.linalg.eigvalsh(E).max())
    Eh = np.linalg.cholesky(E).T                              # E = Eh' Eh
    u_bound = float(np.max(np.maximum(np.abs(prob.u_lb), np.abs(prob.u_ub))))
    forced = np.linalg.norm(Eh @ B, 2) * np.sqrt(prob.m) * u_bound / lam
    lo, hi = prob.x0_box
    corners = np.array(np.meshgrid(*[[l, h] for l, h in zip(lo, hi)])).reshape(prob.n, -1).T
    free = float(np.sqrt(np.max(np.einsum('ij,jk,ik->i', corners, E, corners))))   # convex -> max at a corner
    return dict(free=free, forced=float(forced), radius=free + float(forced), decay_rate=float(lam))


def summary(prob: CLQRProblem, n_grid: int = 200) -> Dict[str, object]:
    deltas = np.linspace(prob.delta_min, prob.delta_max, n_grid)
    eigs = terminal_condition_eigs(prob, deltas)
    out = dict(terminal=prob.terminal, delta_min=prob.delta_min, delta_max=prob.delta_max,
               E_eigs=np.linalg.eigvalsh(prob.E).tolist(),
               terminal_condition_max_eig_on_grid=float(eigs.max()),
               terminal_condition_worst_delta=float(deltas[eigs.argmax()]),
               terminal_condition_exact=lyapunov_terminal_is_exact(prob),
               decrease_rate_c=decrease_rate(prob),
               alpha_max=terminal_level_max(prob))
    try:
        r = reachable_E_radius(prob)
        out['reachable_E_radius'] = r
        out['reachable_inside_Xf'] = bool(r['radius'] ** 2 <= out['alpha_max'])
    except ValueError as e:
        out['reachable_E_radius'] = str(e)
    return out


if __name__ == "__main__":
    import json
    import argparse
    from src.optimal_control import pannocchia_problem
    ap = argparse.ArgumentParser(description="Terminal ingredients of the Working note for Pannocchia's system")
    ap.add_argument('--delta-min', type=float, default=0.01)
    ap.add_argument('--terminal', default='lyapunov', choices=['care', 'lyapunov'])
    a = ap.parse_args()
    print(json.dumps(summary(pannocchia_problem(40, delta_min=a.delta_min, terminal=a.terminal)), indent=2))
