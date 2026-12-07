"""Quantities of the approximation proposition (report.tex, Prop. "Approximation of valid policies", point A of
decisions.md 2026-12-08): normalized constraints of the valid input set S(x0, delta), interior (Slater) slack,
and the modulus of continuity of the constraints in delta. Used to illustrate and test the lemmas of the proof.

Normalized constraint functions (S = {u : g(u) <= 0}; dividing by positive constants does not change S):
    rows      (G u - r) / xbar        (state units / limit; x0 rows do not depend on u)
    box       (|u_j| - ubar) / ubar
    terminal  (q(u) - alpha) / alpha,  q(u) = y'E y, y = off + Q u  (end state)
All are convex in u. Slack of u: s(u) = -max_i g_i(u); the Slater slack of S is max_u s(u).
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
from scipy.optimize import linprog, minimize


def constraint_data(sc, x0: np.ndarray, delta: np.ndarray) -> Dict[str, np.ndarray]:
    G, r, off, Q = sc.rows_and_end_map(torch.tensor(np.asarray(delta, float)[None]),
                                        torch.tensor(np.asarray(x0, float)[None]))
    p = sc.prob
    xbar = np.repeat(np.minimum(-sc.lb, sc.ub), G.shape[1] // max(len(sc.coords), 1))
    return dict(G=G[0].numpy(), r=r[0].numpy(), off=off[0].numpy(), Q=Q[0].numpy(), xbar=xbar,
                ubar=float(p.u_ub[0]), alpha=float(sc.terminal_alpha), E=p.E)


def normalized_values(d: Dict[str, np.ndarray], u: np.ndarray) -> np.ndarray:
    u = np.asarray(u, float).reshape(-1)
    rows = (d['G'] @ u - d['r']) / d['xbar']
    box = (np.abs(u) - d['ubar']) / d['ubar']
    y = d['off'] + d['Q'] @ u
    term = (y @ d['E'] @ y - d['alpha']) / d['alpha']
    return np.r_[rows, box, term]


def slater_slack(sc, x0: np.ndarray, delta: np.ndarray) -> Tuple[float, np.ndarray]:
    """max_u min_i (-g_i(u)) and a maximizer u (interior point of S with that slack). Linear part by a linear
    program, then the terminal constraint added (SLSQP from the LP point) if the LP point does not meet it with the
    same slack. Returns s <= 0 if S has no interior point (or is empty)."""
    d = constraint_data(sc, x0, delta)
    n = d['G'].shape[1]
    ub = d['ubar']
    # variables (u, s): maximize s;  G u + xbar s <= r;  +-u + ubar s <= ubar
    A = np.vstack([np.c_[d['G'], d['xbar']], np.c_[np.eye(n), np.full(n, ub)], np.c_[-np.eye(n), np.full(n, ub)]])
    b = np.r_[d['r'], np.full(2 * n, ub)]
    c = np.r_[np.zeros(n), -1.0]
    res = linprog(c, A_ub=A, b_ub=b, bounds=[(None, None)] * n + [(None, 1.0)], method='highs')
    if res.status != 0:
        return -np.inf, np.full(n, np.nan)
    u, s = res.x[:n], res.x[n]
    if -normalized_values(d, u)[-1] >= s - 1e-12:
        return float(s), u
    cons = [dict(type='ineq', fun=lambda z: b - A @ z, jac=lambda z: -A),
            dict(type='ineq', fun=lambda z: -normalized_values(d, z[:n])[-1] - z[n],
                 jac=lambda z: np.r_[-2 * (d['Q'].T @ d['E'] @ (d['off'] + d['Q'] @ z[:n])) / d['alpha'], -1.0])]
    z0 = np.r_[u, min(s, -normalized_values(d, u)[-1])]
    r2 = minimize(lambda z: -z[n], z0, jac=lambda z: np.r_[np.zeros(n), -1.0], constraints=cons, method='SLSQP',
                  options=dict(maxiter=500, ftol=1e-12))
    u2 = r2.x[:n]
    return float(-normalized_values(d, u2).max()), u2


def perturbation_modulus(sc, x0: np.ndarray, delta: np.ndarray, delta2: np.ndarray) -> float:
    """omega >= max_i sup_{u in U^N} |g_i(u; delta2) - g_i(u; delta)| (normalized), x0 fixed.

    Rows: sup over the box of |dG u - dr| = sum_j |dG_ij| ubar + |dr_i| (exact). Box: 0. Terminal:
    |q2 - q1| = |(y2 - y1)'E(y2 + y1)| <= lmax(E) ||y2 - y1|| ||y2 + y1|| with ||y|| <= ||off|| + ||Q||_2 ubar sqrt(n)
    on the box (upper bound)."""
    d1, d2 = constraint_data(sc, x0, delta), constraint_data(sc, x0, delta2)
    ub = d1['ubar']
    rows = (np.abs(d2['G'] - d1['G']).sum(1) * ub + np.abs(d2['r'] - d1['r'])) / d1['xbar']
    rad = ub * np.sqrt(d1['G'].shape[1])
    dy = np.linalg.norm(d2['off'] - d1['off']) + np.linalg.norm(d2['Q'] - d1['Q'], 2) * rad
    sy = np.linalg.norm(d2['off'] + d1['off']) + np.linalg.norm(d2['Q'] + d1['Q'], 2) * rad
    term = np.linalg.eigvalsh(d1['E']).max() * dy * sy / d1['alpha']
    return float(max(rows.max(), term))
