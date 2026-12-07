"""Numbers for the approximation proposition (report.tex, point A of decisions.md 2026-12-08).

1. Interior (Slater) slack of S(x0, delta) (src/approximation.slater_slack, normalized constraints) on test states
   and border states, for the uniform grid (hypothesis of the corollary) and for the durations of the network.
2. Corollary, empirically: cost of the network plan vs the exact uniform-grid optimum (convex program on the
   uniform grid; solved with the terminal ellipsoid replaced by an inscribed box, which is exact when the box is
   inactive at the solution: then the solution is optimal for the larger set as well). Rows with cost level 25.

    env -u PYTHONPATH venv/bin/python -m benchmarks.step5_approx --model models/s5_proj_rev01.pt
Output: benchmarks/results/step5_approx/results.json
"""
import argparse
import json
import os
import warnings

import numpy as np
import torch

from benchmarks.step5_eval import candidate_fn, load
from src.approximation import slater_slack
from src.constrained_solver import ConstrainedSolver
from src.constraints import StateConstraints, inscribed_box, uniform_grid

OUT = 'benchmarks/results/step5_approx'


def quant(v):
    v = np.asarray(v, float)
    return dict(n=int(len(v)), min=float(np.min(v)), p01=float(np.quantile(v, 0.01)),
                median=float(np.median(v)), max=float(np.max(v)), positive=int(np.sum(v > 0)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='models/s5_proj_rev01.pt')
    ap.add_argument('--cost-level', type=float, default=25.0)
    ap.add_argument('--n', type=int, default=500)
    args = ap.parse_args(argv)
    warnings.filterwarnings('ignore')
    torch.set_num_threads(2)
    os.makedirs(OUT, exist_ok=True)
    net, meta = load(args.model)
    p = net.problem
    sc = StateConstraints(p, n_check=meta['n_check'], cost_level=args.cost_level)
    cs = ConstrainedSolver(p, n_check=meta['n_check'], sc=sc)
    f = candidate_fn(net, sc, meta['step5_layer'])
    dbar = uniform_grid(p)
    h = inscribed_box(p.E, sc.terminal_alpha)
    sets = dict(test=np.load('data/step5/states.npz')['test'][:args.n],
                border=np.load('benchmarks/results/step5_border/border_states.npz')['B'])
    res = {}
    for name, X in sets.items():
        s_uni, s_net, J_net, J_uni, box_active, valid = [], [], [], [], [], []
        for x in X:
            s_uni.append(slater_slack(sc, x, dbar)[0])
            u, d, _ = f(x)
            ok = bool(np.all(np.isfinite(u))) and cs.check_plan(u, d, x, tol=1e-8)['ok']
            valid.append(ok)
            s_net.append(slater_slack(sc, x, d)[0] if ok else np.nan)
            J_net.append(float(cs.ocp.cost(torch.tensor(u[None]), torch.tensor(d[None]), torch.tensor(x[None]))[0])
                         if ok else np.nan)
            uu, _, okq = cs.uniform_qp(x)
            xN = cs.ocp.rollout(torch.tensor(uu[None]), torch.tensor(dbar[None]), torch.tensor(x[None]))[0, -1].numpy()
            box_active.append(bool(np.any(np.abs(xN) >= h * (1 - 1e-9))))
            J_uni.append(float(cs.ocp.cost(torch.tensor(uu[None]), torch.tensor(dbar[None]),
                                           torch.tensor(x[None]))[0]) if okq else np.nan)
        J_net, J_uni = np.array(J_net), np.array(J_uni)
        gap = (J_net - J_uni) / J_uni
        res[name] = dict(slack_uniform=quant(s_uni), slack_network=quant(np.array(s_net)[np.isfinite(s_net)]),
                         network_valid=int(np.sum(valid)), terminal_box_active=int(np.sum(box_active)),
                         network_minus_uniform_opt=dict(median=float(np.nanmedian(gap)), max=float(np.nanmax(gap)),
                                                        min=float(np.nanmin(gap)),
                                                        share_not_worse=float(np.nanmean(gap <= 1e-12))))
        print(name, json.dumps(res[name]), flush=True)
    with open(os.path.join(OUT, 'results.json'), 'w') as fh:
        json.dump(res, fh, indent=1)


if __name__ == '__main__':
    main()
