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
from src.constraints import StateConstraints

SOLVER = 'benchmarks/results/step5_closed_loop'


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--index', type=int, default=None, help='starting state of the solver closed loop')
    ap.add_argument('--test-range', type=int, nargs=2, default=None,
                    help='instead: test states [a, b) of data/step5/states.npz; writes optimum_test_<a>_<b>.npz')
    ap.add_argument('--models', nargs='+', required=True)
    ap.add_argument('--n-random', type=int, default=4)
    ap.add_argument('--out', default='benchmarks/results/step5_eval')
    ap.add_argument('--cost-level', type=float, default=None,
                    help='rows with the rigorous margin for plans with cost <= this (final configuration: 25)')
    ap.add_argument('--extra-starts', default=None,
                    help='npz of an earlier run (optimum_test_<a>_<b>.npz): its best plans are added as starts')
    args = ap.parse_args(argv)
    warnings.filterwarnings('ignore')
    torch.set_num_threads(2)
    if args.test_range is not None:
        X = np.load('data/step5/states.npz')['test'][args.test_range[0]:args.test_range[1]]
        extra = None
        if args.extra_starts:
            e = np.load(args.extra_starts, allow_pickle=True)
            plans = {tuple(np.round(x, 12)): (u, d) for x, u, d in zip(e['x0'], e['best_u'], e['best_delta'])}
            extra = [plans[tuple(np.round(x, 12))] for x in X]   # every state must be in the earlier file
        a = args.test_range[0]
        recs = [best_known(x, args, a + k, None if extra is None else extra[k]) for k, x in enumerate(X)]
        keys = recs[0].keys()
        np.savez(os.path.join(args.out, 'optimum_test_%d_%d.npz' % tuple(args.test_range)),
                 **{k: np.array([r[k] for r in recs]) for k in keys})
        return
    with open(os.path.join(SOLVER, 'summary.json')) as fh:
        x0 = np.array([r for r in json.load(fh)['runs'] if r['variant'] == 'limit'][args.index]['x0'])
    np.savez(os.path.join(args.out, f'optimum_x{args.index}.npz'), **best_known(x0, args, args.index))


_CACHE = {}


def best_known(x0, args, seed, extra=None):
    """Multi-start solver at x0. Returns a dict of arrays/scalars (best plan, uniform-start plan, network plans).
    extra: an additional start (u, delta), e.g. the best plan of an earlier run with other rows."""
    if 'nets' not in _CACHE:
        nets = []
        for path in args.models:
            net, meta = load(path)
            nets.append((os.path.splitext(os.path.basename(path))[0], net, meta))
        _CACHE['nets'] = nets
        p0, nc = nets[0][1].problem, nets[0][2]['n_check']
        sc = StateConstraints(p0, n_check=nc, cost_level=getattr(args, 'cost_level', None))
        _CACHE['cs'] = ConstrainedSolver(p0, n_check=nc, sc=sc)
    cs = _CACHE['cs']
    starts = {'uniform grid': (None, None)}
    net_plans = {}
    for name, net, meta in _CACHE['nets']:
        u, d, _ = candidate_fn(net, cs.sc, meta['step5_layer'])(x0)
        net_plans[name] = (u, d)
        if np.all(np.isfinite(u)):
            starts[f'network {name}'] = (u, d)
    p = cs.prob
    rng = np.random.default_rng(seed)
    for k in range(args.n_random):
        d = p.delta_min + (p.T - p.N * p.delta_min) * rng.dirichlet(np.ones(p.N) * 2)
        d = np.clip(d, p.delta_min, p.delta_max)
        d = d * p.T / d.sum()
        try:
            u, _, ok = cs.uniform_qp(x0, delta=d)
        except RuntimeError:            # qpOASES raises when these durations admit no valid input
            ok = False
        if ok:
            starts[f'random {k}'] = (u, d)
    if extra is not None:
        starts['earlier best'] = extra
    res = {}
    for name, (u0, d0) in starts.items():
        r = cs.solve(x0, u_init=u0, d_init=d0)
        res[name] = r
        print(f"{name:22s} J={r['J']:.5f} valid={r['check']['ok']} success={r['success']} {r['time']:.1f}s", flush=True)
    valid = {k: r for k, r in res.items() if r['check']['ok']}
    best = min(valid, key=lambda k: valid[k]['J'])
    print('best:', best, valid[best]['J'], flush=True)
    out = dict(x0=x0, best_name=best, best_u=valid[best]['u'], best_delta=valid[best]['delta'],
               best_J=valid[best]['J'], uniform_u=res['uniform grid']['u'], uniform_delta=res['uniform grid']['delta'],
               uniform_J=res['uniform grid']['J'])
    for name, (u, d) in net_plans.items():
        out[f'net_{name}_u'], out[f'net_{name}_delta'] = u, d
        out[f'net_{name}_J'] = float(cs.ocp.cost(torch.tensor(u[None]), torch.tensor(d[None]),
                                                 torch.tensor(x0[None]))[0]) if np.all(np.isfinite(u)) else np.nan
        out[f'net_{name}_valid'] = bool(np.all(np.isfinite(u))) and cs.check_plan(u, d, x0, tol=1e-8)['ok']
    return out


if __name__ == '__main__':
    main()
