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
    ap.add_argument('--terminal', default='lyapunov', choices=['care', 'lyapunov', 'sampled'])
    a = ap.parse_args()
    print(json.dumps(summary(pannocchia_problem(40, delta_min=a.delta_min, terminal=a.terminal)), indent=2))


# ---------------------------------------------------------------------------------------------------------------
# Step 5.2: terminal ingredients that do not rely on A being stable (decisions.md, 2026-12-04)
# ---------------------------------------------------------------------------------------------------------------

def _lmi_barrier(F0s, Fis, c, t0=1.0, mu=8.0, tol=1e-9, max_newton=200):
    """Minimize c'v subject to F_j(v) = F0s[j] + sum_i v_i Fis[j][i] > 0 (positive definite), j = 1..J.

    Small dense barrier (interior-point) method: phase I finds a strictly feasible point by minimizing s with
    F_j(v) + s I > 0, then the central path t c'v - sum_j log det F_j(v) is followed with damped Newton steps
    (gradient -tr(F^-1 F_i), Hessian tr(F^-1 F_i F^-1 F_k), exact). Duality gap <= J_dim / t at the end.
    Written for a handful of variables (here ~15) and ~60 blocks of size ~13.
    """
    nv = len(c)

    def newton(v, obj, t, F0s_, Fis_):
        nv = len(v)
        for _ in range(max_newton):
            g = t * obj.copy()
            H = np.zeros((nv, nv))
            for F0, Fi in zip(F0s_, Fis_):
                F = F0 + np.tensordot(v, Fi, 1)
                Finv = np.linalg.inv(F)
                FiF = np.einsum('ab,ibc->iac', Finv, Fi)          # F^-1 F_i
                g -= np.einsum('iaa->i', FiF)
                H += np.einsum('iab,kba->ik', FiF, FiF)
            step = -np.linalg.solve(H + 1e-14 * np.eye(nv), g)
            dec = float(-g @ step)
            if dec / 2 < 1e-10:
                return v
            s = 1.0
            def ok(w):
                try:
                    for F0, Fi in zip(F0s_, Fis_):
                        np.linalg.cholesky(F0 + np.tensordot(w, Fi, 1))
                    return True
                except np.linalg.LinAlgError:
                    return False
            def phi(w):
                val = t * obj @ w
                for F0, Fi in zip(F0s_, Fis_):
                    val -= np.linalg.slogdet(F0 + np.tensordot(w, Fi, 1))[1]
                return val
            f0 = phi(v)
            while not ok(v + s * step) or phi(v + s * step) > f0 - 0.25 * s * dec:
                s *= 0.5
                if s < 1e-14:
                    return v
            v = v + s * step
        return v

    # phase I: variables (v, s), F_j(v) + s I > 0, minimize s; start v = 0, s large
    J_dim = sum(F0.shape[0] for F0 in F0s)
    s0 = 1.0 + max(-np.linalg.eigvalsh(F0).min() for F0 in F0s)
    F0p = list(F0s) + [np.eye(1) * 1e6]                          # keeps s bounded above (s < 1e6)
    Fip = [np.concatenate([Fi, np.eye(F0.shape[0])[None]], 0) for F0, Fi in zip(F0s, Fis)]
    Fip.append(np.concatenate([np.zeros((nv, 1, 1)), -np.ones((1, 1, 1))], 0))
    w = np.r_[np.zeros(nv), s0]
    objp = np.r_[np.zeros(nv), 1.0]
    t = 1.0
    while True:
        w = newton(w, objp, t, F0p, Fip)
        if w[-1] < -1e-6:
            break
        if J_dim / t < 1e-9:
            raise RuntimeError(f"LMI infeasible on the grid (phase I stopped at s = {w[-1]:.3e})")
        t *= mu
    v = w[:nv]
    t = t0
    while J_dim / t > tol:
        v = newton(v, c, t, F0s, Fis)
        t *= mu
    return v


def design_sampled_terminal(prob: CLQRProblem, n_grid: int = 60, rel_margin: float = 1e-4) -> Dict[str, object]:
    """Terminal gain K and terminal cost E such that, on a grid of holding times delta in [delta_min, delta_max],
        Phi_K' E Phi_K - E + [I; K]' Tt(delta) [I; K] <= -rel_margin * delta * I,   Phi_K = e^{A delta} + Gam K
    (the Working note's terminal condition with a small strict margin), minimizing trace(E).

    Needs no stability of A. Convex reformulation (standard): W = E^-1, Y = K W, Z = Phi W + Gam Y, V = [W; Y],
    Tt = L_T L_T'. Congruence with W and a Schur complement turn the condition into the LMI
        [[W, Z', V' L_T, sqrt(eps) W], [Z, W, 0, 0], [L_T' V, 0, I, 0], [sqrt(eps) W, 0, 0, I]] > 0,
    eps = rel_margin * delta (the margin term W (eps I) W of the congruence), linear in (W, Y); trace(E) = trace(W^-1) is minimized through X with
    [[X, I], [I, W]] > 0, minimize trace(X). Solved by `_lmi_barrier`. Grid: geometric near delta_min, then
    linear. The caller must re-check on a fine grid (`terminal_condition_eigs`): a grid check, not a proof for
    the continuum; the strict margin is there to cover the gaps.
    """
    A, B = _single_mode(prob)
    n, m = A.shape[0], B.shape[1]
    grid = np.unique(np.r_[np.geomspace(prob.delta_min, prob.delta_max, n_grid // 2),
                           np.linspace(prob.delta_min, prob.delta_max, n_grid - n_grid // 2)])
    # variable vector: W (sym n), Y (m x n), X (sym n)
    sym_idx = [(i, j) for i in range(n) for j in range(i + 1)]
    ns = len(sym_idx)
    nv = 2 * ns + m * n

    def basis_sym(k):
        Bm = np.zeros((n, n))
        i, j = sym_idx[k]
        Bm[i, j] = Bm[j, i] = 1.0
        return Bm

    def unpack(v):
        W = sum(v[k] * basis_sym(k) for k in range(ns))
        Y = v[ns:ns + m * n].reshape(m, n)
        X = sum(v[ns + m * n + k] * basis_sym(k) for k in range(ns))
        return W, Y, X

    def block(W, Y, d, with_const):
        Phi, Gam = phase_matrices_numpy(A, B, prob.Q, d)[:2]
        LT = np.linalg.cholesky(stage_matrix(prob, d))
        Z = Phi @ W + Gam @ Y
        V = np.vstack([W, Y])
        se = np.sqrt(rel_margin * d)
        p = n + m
        size = 3 * n + p
        F = np.zeros((size, size))
        F[:n, :n] = W
        F[n:2 * n, :n] = Z
        F[:n, n:2 * n] = Z.T
        F[n:2 * n, n:2 * n] = W
        F[2 * n:2 * n + p, :n] = LT.T @ V
        F[:n, 2 * n:2 * n + p] = V.T @ LT
        F[2 * n + p:, :n] = se * W
        F[:n, 2 * n + p:] = se * W
        if with_const:
            F[2 * n:, 2 * n:] += np.eye(n + p)
        return F

    F0s, Fis = [], []
    zero = np.zeros(nv)
    for d in grid:
        F0s.append(block(*unpack(zero)[:2], d, True))
        Fis.append(np.array([block(*unpack(np.eye(nv)[i])[:2], d, False) for i in range(nv)]))
    # [[X, I], [I, W]] > 0
    def xblock(v, const):
        W, _, X = unpack(v)
        F = np.zeros((2 * n, 2 * n))
        F[:n, :n], F[n:, n:] = X, W
        if const:
            F[:n, n:] = F[n:, :n] = np.eye(n)
        return F
    F0s.append(xblock(zero, True))
    Fis.append(np.array([xblock(np.eye(nv)[i], False) for i in range(nv)]))
    c = np.zeros(nv)
    for k, (i, j) in enumerate(sym_idx):
        if i == j:
            c[ns + m * n + k] = 1.0                                 # trace(X)
    v = _lmi_barrier(F0s, Fis, c)
    W, Y, _ = unpack(v)
    E = np.linalg.inv(W)
    return dict(E=0.5 * (E + E.T), K=Y @ np.linalg.inv(W), grid=grid)


def terminal_level_continuous(prob: CLQRProblem, E: np.ndarray, K: np.ndarray, dt: float = 1e-3,
                              safety: float = 0.99) -> Dict[str, float]:
    """Largest alpha such that from every x with x'Ex <= alpha, holding u = Kx for any t in [0, delta_max]
    keeps every state inside the state box (continuous time, not only at the end of the phase) and Kx inside the
    input box. max_{x'Ex <= alpha} c'x = sqrt(alpha c'E^-1 c) is exact; the sup over t is taken on a grid of step
    dt and alpha is multiplied by `safety` (numerical). With the terminal condition, x'Ex is non-increasing at
    the ends of the phases, so the terminal set is invariant under the terminal law for any holding times.
    """
    A, B = _single_mode(prob)
    n, m = A.shape[0], B.shape[1]
    Einv = np.linalg.inv(E)
    alphas = {}
    ulim = np.minimum(np.abs(prob.u_lb), np.abs(prob.u_ub))
    for i in range(m):
        q = K[i] @ Einv @ K[i]
        if q > 0:
            alphas[f'u{i + 1}'] = ulim[i] ** 2 / q
    if prob.state_ub is not None:
        lim = np.minimum(np.abs(prob.state_lb), np.abs(prob.state_ub))
        Z = np.zeros((n + m, n + m))
        Z[:n, :n], Z[:n, n:] = A, B
        step = scipy_expm(Z * dt)
        Mt = np.eye(n + m)
        worst = np.zeros(n)
        for _ in range(int(np.ceil(prob.delta_max / dt)) + 1):
            PK = Mt[:n, :n] + Mt[:n, n:] @ K                      # x(t) = PK x for u = Kx held
            worst = np.maximum(worst, np.einsum('ji,jk,ki->i', PK.T, Einv, PK.T))
            Mt = step @ Mt
        for k in range(n):
            alphas[f'x{k + 1}'] = lim[k] ** 2 / worst[k]
    which = min(alphas, key=alphas.get)
    return dict(alpha=safety * float(alphas[which]), active=which, **{f'alpha_{k}': float(v) for k, v in alphas.items()})


def scipy_expm(Mx):
    import scipy.linalg as sl
    return sl.expm(Mx)
