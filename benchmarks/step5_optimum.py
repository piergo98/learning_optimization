"""Step 5: best known open-loop optimum for given starting states, by multi-start of the constrained solver.

SLSQP is local (the problem is not convex in the durations), so the solver is started from: the uniform-grid
quadratic program (the default reference), the plans of the trained networks, and random duration vectors
(input from the uniform-grid program on those durations). The lowest-cost valid result is the "best known
optimum". It is NOT certified global.

    env -u PYTHONPATH venv/bin/python -m benchmarks.step5_optimum --index 0 \
        --models models/s5_proj.pt models/s5_gauge.pt models/s5_pen.pt
Output: benchmarks/results/step5_eval/optimum_x<index>.npz
"""
import argparse
import json
import os
import warnings

import numpy as np
import torch

from benchmarks.step5_eval import candidate_fn, load
from src.constrained_solver import ConstrainedSolver

SOLVER = 'benchmarks/results/step5_closed_loop'


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--index', type=int, required=True, help='starting state of the solver closed loop')
    ap.add_argument('--models', nargs='+', required=True)
    ap.add_argument('--n-random', type=int, default=4)
    ap.add_argument('--out', default='benchmarks/results/step5_eval')
    args = ap.parse_args(argv)
    warnings.filterwarnings('ignore')
    torch.set_num_threads(2)
    with open(os.path.join(SOLVER, 'summary.json')) as fh:
        x0 = np.array([r for r in json.load(fh)['runs'] if r['variant'] == 'limit'][args.index]['x0'])
    starts = {'uniform grid': (None, None)}
    net_plans = {}
    cs = None
    for path in args.models:
        net, meta = load(path)
        cs = cs or ConstrainedSolver(net.problem, n_check=meta['n_check'])
        u, d, _ = candidate_fn(net, cs.sc, meta['step5_layer'])(x0)
        name = os.path.splitext(os.path.basename(path))[0]
        net_plans[name] = (u, d)
        starts[f'network {name}'] = (u, d)
    p = cs.prob
    rng = np.random.default_rng(args.index)
    for k in range(args.n_random):
        d = p.delta_min + (p.T - p.N * p.delta_min) * rng.dirichlet(np.ones(p.N) * 2)
        d = np.clip(d, p.delta_min, p.delta_max)
        d = d * p.T / d.sum()
        u, _, ok = cs.uniform_qp(x0, delta=d)
        if ok:
            starts[f'random {k}'] = (u, d)
    res = {}
    for name, (u0, d0) in starts.items():
        r = cs.solve(x0, u_init=u0, d_init=d0)
        res[name] = r
        print(f"{name:22s} J={r['J']:.5f} valid={r['check']['ok']} success={r['success']} {r['time']:.1f}s", flush=True)
    valid = {k: r for k, r in res.items() if r['check']['ok']}
    best = min(valid, key=lambda k: valid[k]['J'])
    print('best:', best, valid[best]['J'])
    out = dict(x0=x0, best_name=best, best_u=valid[best]['u'], best_delta=valid[best]['delta'],
               best_J=valid[best]['J'], uniform_u=res['uniform grid']['u'], uniform_delta=res['uniform grid']['delta'],
               uniform_J=res['uniform grid']['J'], names=np.array(list(res)),
               J_all=np.array([res[k]['J'] for k in res]), valid_all=np.array([res[k]['check']['ok'] for k in res]))
    for name, (u, d) in net_plans.items():
        out[f'net_{name}_u'], out[f'net_{name}_delta'] = u, d
        out[f'net_{name}_J'] = float(cs.ocp.cost(torch.tensor(u[None]), torch.tensor(d[None]),
                                                 torch.tensor(x0[None]))[0])
    np.savez(os.path.join(args.out, f'optimum_x{args.index}.npz'), **out)


if __name__ == '__main__':
    main()
