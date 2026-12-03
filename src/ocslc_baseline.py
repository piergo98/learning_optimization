"""
Model-based baseline: the Paper's solver (OCSLC + CasADi/IPOPT), set up exactly as
OCSLC/examples/stable_sys_benchmark.py (bounds, LQR warm start, IPOPT options), with timing split into
offline (build) and online (solve) parts.

- 'ms' (multiple shooting): x0 is an NLP parameter -> the NLP is built ONCE offline; online = solve only.
- 'ss' (single shooting): OCSLC bakes the numeric x0 into the cost -> the NLP must be rebuilt for every x0;
  online = precompute + setup + solve (this is the "total time" of Fig. 5 in the Paper).
"""
from __future__ import annotations

import contextlib
import io
import os
import time
from typing import Dict, Optional, Tuple

import numpy as np
import scipy.linalg

from src.optimal_control import CLQRProblem, cost_numpy, rollout_numpy

with contextlib.redirect_stdout(io.StringIO()):           # OCSLC prints an ASCII banner on import
    import casadi as ca
    from ocslc.switched_linear_mpc import SwitchedLinearMPC


@contextlib.contextmanager
def _quiet():
    """Silence C-level stdout (IPOPT/OCSLC prints) without affecting Python exceptions."""
    fd = os.dup(1)
    with open(os.devnull, 'w') as dn:
        os.dup2(dn.fileno(), 1)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                yield
        finally:
            os.dup2(fd, 1)
            os.close(fd)


class OCSLCSolver:
    def __init__(self, prob: CLQRProblem, shooting: str = 'ms', propagation: str = 'exp',
                 tol: float = 1e-8, max_iter: int = 5000, x0_build: Optional[np.ndarray] = None):
        if len(prob.A) != 1:
            raise NotImplementedError("Baseline written for the single-mode Paper benchmark")
        self.prob = prob
        self.shooting = shooting
        self.propagation = propagation
        self.ipopt_opts = dict(tol=tol, max_iter=max_iter, print_level=0, print_time=False)
        self.offline_time = None
        self._mpc = None
        if shooting == 'ms':
            t0 = time.perf_counter()
            self._mpc = self._build(prob.x0_ref if x0_build is None else x0_build)
            self.offline_time = time.perf_counter() - t0

    # ------------------------------------------------------------------ build
    def _build(self, x0):
        p = self.prob
        with _quiet():
            mpc = SwitchedLinearMPC({'A': list(p.A), 'B': list(p.B)}, p.N, p.T, auto=False, x0=x0,
                                    multiple_shooting=(self.shooting == 'ms'),
                                    propagation=self.propagation, plot='none')
            mpc.precompute_matrices(x0, p.Q, p.R, p.E)
            mpc.set_bounds(p.u_lb, p.u_ub, p.state_lb, p.state_ub)
            if mpc.multiple_shooting:
                mpc.multiple_shooting_constraints(x0)
            mpc.set_cost_function(p.Q, p.R, x0, p.E)
            mpc.set_initial_guess(x0)
            mpc.create_solver('ipopt', **self.ipopt_opts)
        # OCSLC hard-codes the duration box [1e-8, T/10] (switched_linear_mpc.py); IPOPT reads lbx/ubx from
        # these arrays at solve time, so overwrite them with our problem's box (e.g. delta_min = 0.01).
        mpc.lb_opt_var[mpc.shift - 1::mpc.shift] = p.delta_min
        mpc.ub_opt_var[mpc.shift - 1::mpc.shift] = p.delta_max
        return mpc

    # ------------------------------------------------------------------ warm starts
    def lqr_warm_start(self, mpc, x0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exactly the initial guess of OCSLC/examples/stable_sys_benchmark.py (uniform grid, LQR-like rollout)."""
        p = self.prob
        A, B = p.A[0], p.B[0]
        deltas = np.full(p.N, p.T / p.N)
        # The Paper code builds this gain from its E, which is the CARE solution. Keep using the CARE solution
        # even when the problem's terminal cost is different, so the warm start stays the Paper's.
        P = scipy.linalg.solve_continuous_are(A, B, p.Q, p.R)
        K = np.linalg.inv(p.R + B.T @ P @ B) @ (B.T @ P @ A)
        xk = np.asarray(x0, float).copy()
        xs, us = [xk.flatten()], []
        for i in range(p.N):
            uk = ca.DM(-K @ xk)
            xk = mpc.autonomous_evol[i](deltas[i]) @ xk + mpc.forced_evol[i](uk, deltas[i])
            xk = xk.full().flatten()
            xs.append(xk); us.append(np.asarray(uk).flatten())
        return np.array(xs), np.array(us).reshape(p.N, p.m), deltas

    def schedule_warm_start(self, x0, u, delta):
        """Warm start from a given schedule (e.g. the NN prediction); states by exact propagation."""
        u = np.asarray(u, float).reshape(self.prob.N, self.prob.m)
        delta = np.asarray(delta, float).reshape(self.prob.N)
        return rollout_numpy(self.prob, u, delta, x0), u, delta

    # ------------------------------------------------------------------ solve
    def solve(self, x0, warm: str | Tuple[np.ndarray, np.ndarray] = 'lqr') -> Dict:
        """Solve for one x0. warm='lqr' (Paper code) or a (u, delta) tuple. Returns solution + timings."""
        x0 = np.asarray(x0, float).reshape(self.prob.n)
        t_build = 0.0
        if self.shooting == 'ms':
            mpc = self._mpc
        else:
            t0 = time.perf_counter()
            mpc = self._build(x0)
            t_build = time.perf_counter() - t0
        t0 = time.perf_counter()
        xs, us, ds = (self.lqr_warm_start(mpc, x0) if isinstance(warm, str)
                      else self.schedule_warm_start(x0, *warm))
        mpc.set_initial_guess(x0, initial_state_trajectory=xs, initial_control_inputs=us,
                              initial_phases_duration=ds)
        t_guess = time.perf_counter() - t0
        t0 = time.perf_counter()
        with _quiet():
            if self.shooting == 'ms':
                u_opt, d_opt, _ = mpc.solve(x0=x0)
            else:
                u_opt, d_opt, _ = mpc.solve()
        t_solve = time.perf_counter() - t0
        stats = mpc.solver.stats()
        u_opt = np.asarray(u_opt, float).reshape(self.prob.N, self.prob.m)
        d_opt = np.asarray(d_opt, float).reshape(self.prob.N)
        return dict(
            u=u_opt, delta=d_opt,
            J_ipopt=float(np.asarray(mpc.opt_cost).flat[0]),           # includes OCSLC's log barrier (MS)
            J=cost_numpy(self.prob, u_opt, d_opt, x0),                   # exact Paper cost
            success=bool(stats.get('success', False)), status=stats.get('return_status', ''),
            iters=int(stats.get('iter_count', -1)),
            t_solve=t_solve, t_guess=t_guess, t_build=t_build,
            t_online=t_build + t_guess + t_solve,
        )
