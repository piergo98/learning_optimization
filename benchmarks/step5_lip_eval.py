"""Part B (Lipschitz study): open-loop comparison of step-5 projection networks with and without a Lipschitz bound.

Per network, on the first 100 test states (where the best known optimum is stored, results/step5_eval_rev):
gap to the best known optimum (multi-start solver, not certified global; computed with the default rows, used here
only as a common reference), validity, raw-output slope (spectral norm of the Jacobian w.r.t. the scaled state,
autograd) and plan slope (finite differences through the layer, 2 random directions per state), and the time per
plan (network + layer, one thread; run it alone for clean timing). Rows with cost level 25 (point 4a).

    env -u PYTHONPATH venv/bin/python -m benchmarks.step5_lip_eval --models models/s5_proj_rev01.pt ...
Output: benchmarks/results/step5_lip/open_loop.json
"""
import argparse
import glob
import json
import os
import time
import warnings

import numpy as np
import torch

from benchmarks.step5_eval import candidate_fn, load
from src.constrained_solver import ConstrainedSolver
from src.constraints import StateConstraints

OUT = 'benchmarks/results/step5_lip'


def q(v):
    v = np.asarray(v, float)
    return dict(median=float(np.median(v)), p90=float(np.quantile(v, 0.9)), max=float(np.max(v)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', required=True)
    ap.add_argument('--cost-level', type=float, default=25.0)
    ap.add_argument('--out', default=os.path.join(OUT, 'open_loop.json'))
    args = ap.parse_args(argv)
    warnings.filterwarnings('ignore')
    torch.set_num_threads(1)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    opt = [dict(np.load(f, allow_pickle=True)) for f in
           sorted(glob.glob('benchmarks/results/step5_eval_rev/optimum_test_*.npz'), key=lambda s: int(s.split('_')[-2]))]
    X = np.concatenate([o['x0'] for o in opt])
    best = np.concatenate([o['best_J'] for o in opt])
    res = {}
    for path in args.models:
        net, meta = load(path)
        p = net.problem
        sc = StateConstraints(p, n_check=meta['n_check'], cost_level=args.cost_level)
        cs = ConstrainedSolver(p, n_check=meta['n_check'], sc=sc)
        f = candidate_fn(net, sc, meta['step5_layer'])
        f(X[0])                                                   # warm-up (solver instance creation)
        lo, hi = p.x0_box
        s = (hi - lo) / 2
        st = torch.tensor(s, dtype=torch.float32)
        J, ok, tt, raw, pu, pd = [], [], [], [], [], []
        rng = np.random.default_rng(0)
        for x in X:
            t0 = time.perf_counter()
            u, d, _ = f(x)
            tt.append(time.perf_counter() - t0)
            v = bool(np.all(np.isfinite(u))) and cs.check_plan(u, d, x, tol=1e-8)['ok']
            ok.append(v)
            J.append(float(cs.ocp.cost(torch.tensor(u[None]), torch.tensor(d[None]), torch.tensor(x[None]))[0]))
            z = torch.tensor(x / s, dtype=torch.float32)
            Jm = torch.autograd.functional.jacobian(lambda zz: net((zz * st)[None])[0][0], z)
            raw.append(torch.linalg.matrix_norm(Jm, 2).item())
            for _ in range(2):
                dv = rng.normal(size=3)
                dv /= np.linalg.norm(dv)
                h = 1e-3
                u1, d1, _ = f(x + h * dv * s)
                pu.append(np.linalg.norm(u1 - u) / h)
                pd.append(np.linalg.norm(d1 - d) / h)
        gap = (np.array(J) - best) / best
        name = os.path.splitext(os.path.basename(path))[0]
        res[name] = dict(gamma=meta.get('lipschitz_gamma'), valid=int(np.sum(ok)), gap=q(gap),
                         gap_mean=float(np.mean(gap)), gap_min=float(np.min(gap)), within_1pct=float(np.mean(gap <= 0.01)),
                         raw_slope=q(raw), plan_slope_u=q(pu), plan_slope_delta=q(pd),
                         time_ms=dict(mean=1e3 * float(np.mean(tt)), max=1e3 * float(np.max(tt))))
        print(name, json.dumps(res[name]), flush=True)
    with open(args.out, 'w') as fh:
        json.dump(res, fh, indent=1)


if __name__ == '__main__':
    main()
