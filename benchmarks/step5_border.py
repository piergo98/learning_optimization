"""Step 5: networks on starting states at the border of X0 (where a valid plan barely exists).

Border states: from test states x, along the ray lambda * x (lambda >= 1), bisection on the membership test
(`feasible_on_grid`: a valid input exists on the uniform grid) up to 1e-4 in lambda; the last member is kept if it
lies in the training box (rays leaving the box first are skipped). There the valid input set S(x0, delta) is thin,
so the network's durations often leave it empty and the duration guard has to act.

Reports per network: share of valid plans, guard activations, cost relative to the solver (SLSQP from the
uniform grid) on the first --n-solve border states.

    env -u PYTHONPATH venv/bin/python -m benchmarks.step5_border --models models/s5_proj.pt --n 200 --n-solve 20
"""
import argparse
import json
import os
import warnings

import numpy as np
import torch

from benchmarks.step5_eval import candidate_fn, load
from src.constrained_solver import ConstrainedSolver
from src.constraints import feasible_on_grid

OUT = 'benchmarks/results/step5_border'


def border_states(sc, X, lam_max=3.0, tol=1e-4):
    lo_box, hi_box = sc.prob.x0_box
    lo = np.ones(len(X))
    hi = np.full(len(X), lam_max)
    ok_hi = feasible_on_grid(sc, X * hi[:, None])
    keep = ~ok_hi                                  # the border must be crossed before lam_max
    while np.max(hi - lo) > tol:
        mid = 0.5 * (lo + hi)
        f = feasible_on_grid(sc, X * mid[:, None])
        lo = np.where(f, mid, lo)
        hi = np.where(f, hi, mid)
    B = X * lo[:, None]
    inside = np.all((B >= lo_box) & (B <= hi_box), 1)
    return B[keep & inside], lo[keep & inside]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', required=True)
    ap.add_argument('--n', type=int, default=200, help='test states used to build border states')
    ap.add_argument('--n-solve', type=int, default=20)
    ap.add_argument('--threads', type=int, default=2)
    args = ap.parse_args(argv)
    warnings.filterwarnings('ignore')
    torch.set_num_threads(args.threads)
    os.makedirs(OUT, exist_ok=True)
    X = np.load('data/step5/states.npz')['test'][:args.n]
    net0, meta0 = load(args.models[0])
    cs = ConstrainedSolver(net0.problem, n_check=meta0['n_check'])
    f_states = os.path.join(OUT, 'border_states.npz')
    if os.path.exists(f_states):
        d = np.load(f_states)
        Bs, lam = d['B'], d['lam']
    else:
        Bs, lam = border_states(cs.sc, X)
        np.savez(f_states, B=Bs, lam=lam)
    print(f'{len(Bs)} border states (from {len(X)} rays), lambda median {np.median(lam):.3f}', flush=True)
    f_solver = os.path.join(OUT, 'solver.npz')
    if os.path.exists(f_solver):
        Js = np.load(f_solver)['J']
    else:
        Js = np.array([cs.solve(x)['J'] for x in Bs[:args.n_solve]])
        np.savez(f_solver, J=Js)
    res = {}
    for path in args.models:
        net, meta = load(path)
        f = candidate_fn(net, cs.sc, meta['step5_layer'])
        ok, J, guard = [], [], []
        for x in Bs:
            u, d, info = f(x)
            fin = bool(np.all(np.isfinite(u)))
            ok.append(fin and cs.check_plan(u, d, x, tol=1e-8)['ok'])
            J.append(float(cs.ocp.cost(torch.tensor(u[None]), torch.tensor(d[None]), torch.tensor(x[None]))[0])
                     if fin else np.nan)
            guard.append(info.get('guard_moved', 0))
        ok, J = np.array(ok), np.array(J)
        gap = (J[:len(Js)] - Js) / Js
        name = os.path.splitext(os.path.basename(path))[0]
        res[name] = dict(n=len(Bs), valid_share=float(ok.mean()), guard_moved=int(np.sum(guard)),
                         gap_median=float(np.nanmedian(gap)), gap_max=float(np.nanmax(gap)),
                         gap_min=float(np.nanmin(gap)), n_gap=int(np.isfinite(gap).sum()))
        print(name, json.dumps(res[name]), flush=True)
    with open(os.path.join(OUT, 'results.json'), 'w') as fh:
        json.dump(res, fh, indent=1)


if __name__ == '__main__':
    main()
