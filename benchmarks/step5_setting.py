"""Step 5.0: choose the input limit and state limits for Pannocchia's system (decisions.md, 2026-12-04).

Everything here uses the uniform reference grid (N phases of T/N), on which the problem in u is a convex
quadratic program. This is a proxy for the true (u, delta) problem, used only to pick the setting:
  1. Corner test: for fixed durations the set of starting states from which the limits can be met is convex
     (constraints linear in (x0, u)), so the whole box is valid iff its 2^n corners are. For each input limit
     we compute the smallest symmetric limit on x2, x3 (each alone, and both with the same value) that every
     corner can meet, with the limits checked at `n_check` points inside every phase.
  2. Binding share: fraction of sampled starting states for which the input-limited optimum (no state limit)
     violates the state limit at a check point, and the relative cost increase when the limit is imposed.
  3. Terminal set: with K = 0 the terminal set is {x'Ex <= alpha}, alpha = largest level inside the state
     limits; we report how often the constrained optimum ends outside it (i.e. whether it would be active).

The check points are not yet backed by a between-points margin (step 5.1); `--n-check` controls their density.

    env -u PYTHONPATH venv/bin/python -m benchmarks.step5_setting --umax 3 5 10
"""
from __future__ import annotations

import argparse
import itertools
import json
import os

import casadi as ca
import numpy as np
import scipy.linalg as sl
from scipy.optimize import linprog

from src.optimal_control import cost_numpy, pannocchia_problem
from src.terminal import stage_matrix


def condensed(prob, delta, n_check):
    """Affine maps for a fixed duration vector (single mode).

    Returns (Fn, Gn) node states x_k = Fn[k] x0 + Gn[k] u (k = 0..N), (Fc, Gc) states at the check points
    (n_check per phase, the last one is the phase end), and (H, C, c0) with
    J = 1/2 u'Hu + x0'C u + 1/2 x0' c0 x0.
    """
    A, B = prob.A[0], prob.B[0]
    n, m, N = prob.n, prob.m, prob.N
    Fn = [np.eye(n)]
    Gn = [np.zeros((n, N * m))]
    Fc, Gc = [], []
    for i in range(N):
        for s in range(1, n_check + 1):
            M = sl.expm(np.block([[A, B], [np.zeros((m, n + m))]]) * delta[i] * s / n_check)
            Phi, Gam = M[:n, :n], M[:n, n:]
            Fs = Phi @ Fn[-1]
            Gs = Phi @ Gn[-1]
            Gs[:, i * m:(i + 1) * m] += Gam
            Fc.append(Fs)
            Gc.append(Gs)
        Fn.append(Fs)
        Gn.append(Gs)
    Fn, Gn, Fc, Gc = map(np.array, (Fn, Gn, Fc, Gc))
    # cost: sum_i 1/2 [x_i; u_i]' Tt_i [x_i; u_i] + 1/2 x_N' E x_N, with [x_i; u_i] = P_i [x0; u]
    dim = n + N * m
    Hfull = np.zeros((dim, dim))
    for i in range(N):
        Tt = stage_matrix(prob, float(delta[i]))
        P = np.zeros((n + m, dim))
        P[:n, :n] = Fn[i]
        P[:n, n:] = Gn[i]
        P[n:, n + i * m:n + (i + 1) * m] = np.eye(m)
        Hfull += P.T @ Tt @ P
    P = np.hstack([Fn[N], Gn[N]])
    Hfull += P.T @ prob.E @ P
    return Fn, Gn, Fc, Gc, Hfull[n:, n:], Hfull[:n, n:], Hfull[:n, :n]


def min_peak(Fc, Gc, x0, idx, umax, N):
    """Smallest s such that some |u| <= umax keeps |x_j| <= s at all check points for all j in idx (LP)."""
    rows_a, rows_g = [], []
    for j in idx:
        rows_a.append(Fc[:, j, :] @ x0)
        rows_g.append(Gc[:, j, :])
    a = np.concatenate(rows_a)
    g = np.vstack(rows_g)
    one = np.ones((len(a), 1))
    r = linprog(np.r_[np.zeros(N), 1.0], A_ub=np.block([[g, -one], [-g, -one]]), b_ub=np.r_[-a, a],
                bounds=[(-umax, umax)] * N + [(0, None)], method="highs")
    assert r.status == 0, r.message
    return r.fun


class QP:
    """min 1/2 u'Hu + (C'x0)'u  s.t. |u| <= umax, |x_j(check)| <= lim_j (qpOASES via CasADi)."""

    def __init__(self, H, Fc, Gc, idx):
        self.H, self.Fc, self.Gc, self.idx = H, Fc, Gc, idx
        Arows = np.vstack([Gc[:, j, :] for j in idx]) if idx else np.zeros((0, H.shape[0]))
        self.Arows = Arows
        self.solver = ca.conic("qp", "qpoases", {"h": ca.DM(H).sparsity(), "a": ca.DM(Arows).sparsity()},
                               {"printLevel": "none"})

    def solve(self, f, x0, umax, lims):
        N = self.H.shape[0]
        if self.idx:
            a = np.concatenate([self.Fc[:, j, :] @ x0 for j in self.idx])
            lim = np.concatenate([np.full(self.Fc.shape[0], lims[j]) for j in self.idx])
            lba, uba = -lim - a, lim - a
        else:
            lba = uba = np.zeros(0)
        r = self.solver(h=self.H, g=f, a=self.Arows, lba=lba, uba=uba, lbx=-umax * np.ones(N),
                        ubx=umax * np.ones(N))
        return np.array(r["x"]).ravel(), self.solver.stats()["success"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--umax", type=float, nargs="+", default=[1, 3, 5, 10])
    ap.add_argument("--n-check", type=int, default=10)
    ap.add_argument("--n-samples", type=int, default=500)
    ap.add_argument("--slack", type=float, default=0.25,
                    help="state limit = corner minimum + slack (room for the between-points margin)")
    ap.add_argument("--out", default="benchmarks/results/step5_setting")
    args = ap.parse_args(argv)

    prob = pannocchia_problem(40, delta_min=0.01, terminal="lyapunov")
    N, n = prob.N, prob.n
    delta = np.full(N, prob.T / N)
    Fn, Gn, Fc, Gc, H, C, c0 = condensed(prob, delta, args.n_check)
    # sanity: condensed cost equals the exact reference cost
    rng = np.random.default_rng(0)
    x0t, ut = rng.normal(size=n), rng.uniform(-1, 1, N)
    Jc = 0.5 * ut @ H @ ut + x0t @ C @ ut + 0.5 * x0t @ c0 @ x0t
    assert abs(Jc - cost_numpy(prob, ut, delta, x0t)) < 1e-8 * max(1, abs(Jc)), "condensed cost mismatch"

    lo, hi = prob.x0_box
    corners = [np.array(c) for c in itertools.product(*zip(lo, hi))]
    X0 = rng.uniform(lo, hi, (args.n_samples, n))
    Einv = np.linalg.inv(prob.E)
    configs = {"x3": [2], "x2": [1], "x2+x3": [1, 2]}
    results = []
    for umax in args.umax:
        for name, idx in configs.items():
            cmin = max(min_peak(Fc, Gc, c, idx, umax, N) for c in corners)
            lim_val = cmin + args.slack
            lims = {j: lim_val for j in idx}
            qp_free, qp_lim = QP(H, Fc, Gc, []), QP(H, Fc, Gc, idx)
            # terminal level: largest alpha with {x'Ex <= alpha} inside the limited coordinates
            alpha = min(lim_val ** 2 / Einv[j, j] for j in idx)
            bind, rel, term_out, fails = 0, [], 0, 0
            for x0 in X0:
                f = C.T @ x0
                J0 = 0.5 * x0 @ c0 @ x0
                u0, ok0 = qp_free.solve(f, x0, umax, lims)
                xs = Fc @ x0 + Gc @ u0
                if np.any(np.abs(xs[:, idx]) > lim_val + 1e-9):
                    bind += 1
                    u1, ok1 = qp_lim.solve(f, x0, umax, lims)
                    fails += (not ok1) + (not ok0)
                    Ja = 0.5 * u0 @ H @ u0 + f @ u0 + J0
                    Jb = 0.5 * u1 @ H @ u1 + f @ u1 + J0
                    rel.append((Jb - Ja) / Ja)
                else:
                    u1 = u0
                xN = Fn[N] @ x0 + Gn[N] @ u1
                term_out += float(xN @ prob.E @ xN > alpha)
            row = dict(umax=umax, limited=name, corner_min=round(cmin, 4), limit=round(lim_val, 4),
                       binding_share=bind / len(X0),
                       rel_cost_increase_median=float(np.median(rel)) if rel else 0.0,
                       rel_cost_increase_max=float(np.max(rel)) if rel else 0.0,
                       terminal_alpha=round(alpha, 3), terminal_outside_share=term_out / len(X0),
                       qp_failures=fails)
            results.append(row)
            print(json.dumps(row))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "setting.json"), "w") as fh:
        json.dump(dict(args=vars(args), results=results), fh, indent=1)


if __name__ == "__main__":
    main()
