"""Step 5: receding-horizon closed loop with the constrained SOLVER as controller (baseline for the network).

At every step: shifted previous plan (valid by recursive feasibility) -> warm start of ConstrainedSolver.solve
-> the solver plan is applied only if the independent check passes and its cost is <= the shifted plan's cost
(otherwise the shifted plan: the stability filter). The first phase is applied exactly and also sampled densely,
so the plotted x2(t) is the continuous-time trajectory, not only the switching instants.

Variants: 'limit' (|u| <= 10, |x2| <= 3.5, terminal='sampled') and 'no_limit' (same without the x2 limit),
from the same initial states.

    env -u PYTHONPATH MPLBACKEND=Agg venv/bin/python -m benchmarks.step5_closed_loop --t-final 6
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings

import numpy as np
import scipy.linalg as sl
import torch

from src.closed_loop import shift_plan
from src.constrained_solver import ConstrainedSolver
from src.optimal_control import pannocchia_problem
from src.terminal import stage_matrix

DEFAULT_X0 = [[0.55, -2.76, -5.51], [-0.80, -0.93, -5.66], [0.46, -1.40, 5.97]]


def run(cs: ConstrainedSolver, x0, t_final: float, dense: int = 20, maxiter: int = 1000):
    p = cs.prob
    A, B = p.A[0], p.B[0]
    x = np.asarray(x0, float)
    t, prev = 0.0, None
    log = dict(t=[], x=[], u0=[], d0=[], W=[], ell=[], accepted=[], solver_time=[], nit=[], J_shift=[])
    dense_t, dense_x = [0.0], [x.copy()]
    while t < t_final:
        if prev is None:
            r = cs.solve(x, maxiter=maxiter)
            ok = r['check']['ok']
            if not ok:
                raise RuntimeError(f"no valid initial plan at x0 = {x}")
            u, d, W, acc, J_shift = r['u'], r['delta'], r['J'], True, np.nan
        else:
            us, ds = shift_plan(p, cs.ocp, torch.tensor(prev[2][None]), torch.tensor(prev[0][None]),
                                torch.tensor(prev[1][None]))
            us, ds = us[0].numpy(), ds[0].numpy()
            J_shift = float(cs.ocp.cost(torch.tensor(us[None]), torch.tensor(ds[None]), torch.tensor(x[None]))[0])
            r = cs.solve(x, u_init=us, d_init=ds, maxiter=maxiter)
            acc = bool(r['check']['ok'] and r['J'] <= J_shift + 1e-12)
            u, d, W = (r['u'], r['delta'], r['J']) if acc else (us, ds, J_shift)
        d0, u0 = float(d[0]), u[0]
        z = np.r_[x, u0]
        ell = 0.5 * z @ stage_matrix(p, d0) @ z
        for k, v in (('t', t), ('x', x.copy()), ('u0', u0.copy()), ('d0', d0), ('W', W), ('ell', ell),
                     ('accepted', acc), ('solver_time', r['time']), ('nit', r['nit']), ('J_shift', J_shift)):
            log[k].append(v)
        Z = np.zeros((4, 4))
        Z[:3, :3], Z[:3, 3:] = A, B
        for s in range(1, dense + 1):
            Mt = sl.expm(Z * d0 * s / dense)
            dense_t.append(t + d0 * s / dense)
            dense_x.append(Mt[:3, :3] @ x + Mt[:3, 3:] @ u0)
        prev = (u, d, x.copy())
        x = dense_x[-1].copy()
        t += d0
    out = {k: np.array(v) for k, v in log.items()}
    out['dense_t'], out['dense_x'] = np.array(dense_t), np.array(dense_x)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--t-final', type=float, default=6.0)
    ap.add_argument('--n-check', type=int, default=10)
    ap.add_argument('--out', default='benchmarks/results/step5_closed_loop')
    ap.add_argument('--x0', type=float, nargs='+', default=None, help='flat list of initial states (3 each)')
    args = ap.parse_args(argv)
    warnings.filterwarnings('ignore')
    X0 = np.array(args.x0).reshape(-1, 3) if args.x0 else np.array(DEFAULT_X0)
    os.makedirs(args.out, exist_ok=True)
    summary = []
    for variant, lim in (('limit', 3.5), ('no_limit', None)):
        prob = pannocchia_problem(40, delta_min=0.01, terminal='sampled', u_max=10, x2_limit=lim)
        cs = ConstrainedSolver(prob, n_check=args.n_check)
        for i, x0 in enumerate(X0):
            t0 = time.perf_counter()
            res = run(cs, x0, args.t_final)
            np.savez(os.path.join(args.out, f'{variant}_x{i}.npz'), **res)
            W, ell = res['W'], res['ell']
            dec = W[1:] - (W[:-1] - ell[:-1])
            row = dict(variant=variant, x0=x0.tolist(), steps=len(W), wall=time.perf_counter() - t0,
                       max_abs_x2_dense=float(np.abs(res['dense_x'][:, 1]).max()),
                       realized_cost=float(ell.sum()), W0=float(W[0]),
                       accepted_share=float(res['accepted'].mean()),
                       max_decrease_violation=float(dec.max()) if len(dec) else 0.0,
                       solver_time_mean=float(res['solver_time'][1:].mean()) if len(W) > 1 else float('nan'),
                       nit_mean=float(res['nit'][1:].mean()) if len(W) > 1 else float('nan'),
                       min_d0=float(res['d0'].min()))
            summary.append(row)
            print(json.dumps(row), flush=True)
    with open(os.path.join(args.out, 'summary.json'), 'w') as fh:
        json.dump(dict(args=vars(args), runs=summary), fh, indent=1)


if __name__ == '__main__':
    main()
