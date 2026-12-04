"""Solver baseline for the step-5 problem (decisions.md, 2026-12-04): same constraints as the network.

    min_{u, delta} J(x0, u, delta)   (exact cost, src/optimal_control.py)
    s.t. u_lb <= u_i <= u_ub, delta_min <= delta_i <= delta_max, sum delta = T,
         state-limit rows of src/constraints.StateConstraints (continuous time, with margin) <= 0,
         x_N' E x_N <= alpha (terminal set, if prob.terminal_alpha is set).

Two stages:
  1. `uniform_qp`: durations fixed to the uniform grid; convex quadratic program in u (qpOASES via CasADi),
     with the terminal ellipsoid replaced by an inscribed box (linear, conservative). Gives a feasible start
     for every x0 in X0 (the dataset of step 5), and the reference plan of the duration guard.
  2. `solve`: joint (u, delta) by sequential quadratic programming (scipy SLSQP), analytic gradients:
     cost by the adjoint (CLQRTorch.cost_and_grad), constraint rows by StateConstraints.violation_and_jacobians.
     Local method (the problem is non-convex in delta): the result depends on the start; reported as such.
     The solution is re-checked for feasibility (`check_plan`) independently of the solver's own report.
"""
from __future__ import annotations

import time
from typing import Dict, Optional

import casadi as ca
import numpy as np
import torch
from scipy.optimize import minimize

from src.constraints import StateConstraints, inscribed_box, uniform_grid
from src.optimal_control import CLQRProblem, CLQRTorch
from src.terminal import stage_matrix


def condensed(prob: CLQRProblem, delta: np.ndarray):
    """For fixed durations (single mode): node maps x_k = Fn[k] x0 + Gn[k] u (k = 0..N) and the cost
    J = 1/2 u'Hu + x0'C u + 1/2 x0' c0 x0. u flat (N*m)."""
    import scipy.linalg as sl
    A, B = prob.A[0], prob.B[0]
    n, m, N = prob.n, prob.m, prob.N
    Fn, Gn = [np.eye(n)], [np.zeros((n, N * m))]
    for i in range(N):
        M = sl.expm(np.block([[A, B], [np.zeros((m, n + m))]]) * delta[i])
        Phi, Gam = M[:n, :n], M[:n, n:]
        G = Phi @ Gn[-1]
        G[:, i * m:(i + 1) * m] += Gam
        Fn.append(Phi @ Fn[-1])
        Gn.append(G)
    Fn, Gn = np.array(Fn), np.array(Gn)
    dim = n + N * m
    Hf = np.zeros((dim, dim))
    for i in range(N):
        P = np.zeros((n + m, dim))
        P[:n, :n], P[:n, n:] = Fn[i], Gn[i]
        P[n:, n + i * m:n + (i + 1) * m] = np.eye(m)
        Hf += P.T @ stage_matrix(prob, float(delta[i])) @ P
    P = np.hstack([Fn[N], Gn[N]])
    Hf += P.T @ prob.E @ P
    return Fn, Gn, Hf[n:, n:], Hf[:n, n:], Hf[:n, :n]


class ConstrainedSolver:
    def __init__(self, prob: CLQRProblem, n_check: int = 10, sc: Optional[StateConstraints] = None):
        self.prob = prob
        self.sc = sc if sc is not None else StateConstraints(prob, n_check=n_check)
        self.ocp = CLQRTorch(prob)
        self.N, self.m = prob.N, prob.m
        self._qp = None

    # ------------------------------------------------------------------ checks
    def check_plan(self, u, delta, x0, tol: float = 1e-7) -> Dict[str, float]:
        """Independent feasibility check of one plan: worst violation of each constraint group (<= tol = ok)."""
        p = self.prob
        u = np.asarray(u, float).reshape(self.N, self.m)
        delta = np.asarray(delta, float).reshape(self.N)
        out = dict(u=float(max(np.max(u - p.u_ub), np.max(p.u_lb - u), 0.0)),
                   delta=float(max(np.max(delta - p.delta_max), np.max(p.delta_min - delta), 0.0)),
                   sum=float(abs(delta.sum() - p.T)))
        if self.sc.coords:
            v = self.sc.violation(torch.tensor(u[None]), torch.tensor(delta[None]),
                                  torch.tensor(np.asarray(x0)[None]))
            out['state'] = float(max(v.max().item(), 0.0))
        if self.sc.terminal_alpha is not None:
            xN = self.ocp.rollout(torch.tensor(u[None]), torch.tensor(delta[None]),
                                  torch.tensor(np.asarray(x0)[None]))[0, -1].numpy()
            out['terminal'] = float(max(xN @ p.E @ xN - self.sc.terminal_alpha, 0.0))
        out['ok'] = all(val <= tol for key, val in out.items() if key != 'ok')
        return out

    # ------------------------------------------------------------------ stage 1
    def uniform_qp(self, x0: np.ndarray, delta: Optional[np.ndarray] = None):
        """Optimal u on fixed durations (default uniform grid), terminal set replaced by an inscribed box.
        Returns (u (N, m), delta, success)."""
        p = self.prob
        delta = uniform_grid(p) if delta is None else np.asarray(delta, float)
        x0 = np.asarray(x0, float)
        Fn, Gn, H, C, _ = condensed(p, delta)
        if self.sc.coords:
            G, r = self.sc.rows(torch.tensor(delta[None]), torch.tensor(x0[None]))
            A_rows, ub_rows = G[0].numpy(), r[0].numpy()
        else:
            A_rows, ub_rows = np.zeros((0, self.N * self.m)), np.zeros(0)
        lb_rows = -np.inf * np.ones_like(ub_rows)
        if self.sc.terminal_alpha is not None:
            h = inscribed_box(p.E, self.sc.terminal_alpha)
            A_rows = np.vstack([A_rows, Gn[-1]])
            off = Fn[-1] @ x0
            lb_rows = np.r_[lb_rows, -h - off]
            ub_rows = np.r_[ub_rows, h - off]
        solver = ca.conic('qp', 'qpoases', {'h': ca.DM(H).sparsity(), 'a': ca.DM(A_rows).sparsity()},
                          {'printLevel': 'none'})
        res = solver(h=H, g=C.T @ x0, a=A_rows, lba=lb_rows, uba=ub_rows,
                     lbx=np.tile(p.u_lb, self.N), ubx=np.tile(p.u_ub, self.N))
        return np.array(res['x']).reshape(self.N, self.m), delta, bool(solver.stats()['success'])

    # ------------------------------------------------------------------ stage 2
    def solve(self, x0: np.ndarray, u_init=None, d_init=None, maxiter: int = 1000, ftol: float = 1e-10) -> Dict:
        """Joint (u, delta) by SLSQP from (u_init, d_init) (default: uniform_qp). Returns a dict with the plan,
        exact cost, independent feasibility check and timing."""
        p = self.prob
        N, m = self.N, self.m
        x0 = np.asarray(x0, float)
        t0 = time.perf_counter()
        if u_init is None:
            u_init, d_init, ok_qp = self.uniform_qp(x0)
        else:
            ok_qp = None
        t_qp = time.perf_counter() - t0
        x0t = torch.tensor(x0[None])

        def split(z):
            return (torch.tensor(z[:N * m].reshape(1, N, m)), torch.tensor(z[N * m:].reshape(1, N)))

        def fun(z):
            u, d = split(z)
            J, gu, gd = self.ocp.cost_and_grad(u, d, x0t)
            return float(J[0]), np.r_[gu[0].reshape(-1).numpy(), gd[0].numpy()]

        cache = {}

        def state_eval(z):
            key = z.tobytes()
            if key not in cache:
                cache.clear()
                u, d = split(z)
                v, Ju, Jd = self.sc.violation_and_jacobians(u, d, x0t)
                cache[key] = (-v[0].numpy(), -np.hstack([Ju[0].numpy(), Jd[0].numpy()]))
            return cache[key]

        cons = [dict(type='eq', fun=lambda z: np.array([z[N * m:].sum() - p.T]),
                     jac=lambda z: np.r_[np.zeros(N * m), np.ones(N)][None]),
                ]
        if self.sc.coords:
            cons.append(dict(type='ineq', fun=lambda z: state_eval(z)[0], jac=lambda z: state_eval(z)[1]))
        if self.sc.terminal_alpha is not None:
            Et = torch.tensor(p.E)

            def term(z):
                u, d = split(z)
                xN = self.ocp.rollout(u, d, x0t)[0, -1]
                return xN, float(self.sc.terminal_alpha - xN @ Et @ xN)

            def term_jac(z):
                u, d = split(z)
                u, d = u.requires_grad_(True), d.requires_grad_(True)
                xN = self.ocp.rollout(u, d, x0t)[0, -1]
                val = -(xN @ Et @ xN)
                gu, gd = torch.autograd.grad(val, (u, d))
                return np.r_[gu.reshape(-1).numpy(), gd.reshape(-1).numpy()][None]

            cons.append(dict(type='ineq', fun=lambda z: np.array([term(z)[1]]), jac=term_jac))
        bounds = [(float(p.u_lb[k]), float(p.u_ub[k])) for _ in range(N) for k in range(m)]
        bounds += [(p.delta_min, p.delta_max)] * N
        z0 = np.r_[np.asarray(u_init).reshape(-1), np.asarray(d_init).reshape(-1)]
        res = minimize(fun, z0, jac=True, method='SLSQP', bounds=bounds, constraints=cons,
                       options=dict(maxiter=maxiter, ftol=ftol))
        u, d = res.x[:N * m].reshape(N, m), res.x[N * m:]
        J = float(self.ocp.cost(torch.tensor(u[None]), torch.tensor(d[None]), x0t)[0])
        J0 = float(self.ocp.cost(torch.tensor(np.asarray(u_init).reshape(1, N, m)),
                                 torch.tensor(np.asarray(d_init).reshape(1, N)), x0t)[0])
        return dict(u=u, delta=d, J=J, J_start=J0, check=self.check_plan(u, d, x0), success=bool(res.success),
                    message=res.message, nit=int(res.nit), time=time.perf_counter() - t0, time_qp=t_qp,
                    qp_success=ok_qp)
