"""Step 5.6: evaluation of trained networks on the constrained problem.

  open loop  : test states (data/step5/states.npz): share of valid plans (rows with margins + terminal set,
               independent check), mean relative cost, gap to the solver on the states it solved
               (data/step5/solver_test.npz).
  closed loop: network (+ layer + duration guard) as candidate, outer filter: the candidate is applied iff it
               passes the independent validity check and J(candidate) <= J(shifted previous plan); otherwise
               the shifted plan (valid by recursive feasibility). At k = 0 an invalid candidate is replaced by
               the uniform-grid quadratic program (exists for every state of the dataset).
               Logs: acceptance, max |x2| in continuous time (20 points per applied phase), decrease
               W_{k+1} <= W_k - l_k, realized cost, wall time per step of the candidate (network + layer).

    OMP_NUM_THREADS=4 env -u PYTHONPATH venv/bin/python -m benchmarks.step5_eval --models models/a.pt models/b.pt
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
from src.terminal import stage_matrix
from src.train_step5 import build, plan


def load(path):
    with open(os.path.splitext(path)[0] + '.json') as fh:
        meta = json.load(fh)
    net = build(meta['layer_sizes'][1:-1])
    net.load_state_dict(torch.load(path))
    net.eval()
    return net, meta


def candidate_fn(net, sc, layer):
    def f(x):
        with torch.no_grad():
            u, d, info = plan(net, sc, torch.as_tensor(x[None], dtype=torch.float64), layer, elastic=False)
        return u[0].numpy(), d[0].numpy(), info
    return f


def open_loop(net, layer, cs, X, solver=None):
    rows = []
    f = candidate_fn(net, cs.sc, layer)
    t_all = []
    for i, x0 in enumerate(X):
        t0 = time.perf_counter()
        u, d, info = f(x0)
        t_all.append(time.perf_counter() - t0)
        ok = bool(np.all(np.isfinite(u))) and cs.check_plan(u, d, x0, tol=1e-8)['ok']
        J = float(cs.ocp.cost(torch.tensor(u[None]), torch.tensor(d[None]), torch.tensor(x0[None]))[0]) \
            if np.all(np.isfinite(u)) else np.nan
        rows.append((ok, J, info.get('guard_moved', 0)))
    ok = np.array([r[0] for r in rows])
    J = np.array([r[1] for r in rows])
    out = dict(valid_share=float(ok.mean()), J_mean=float(np.nanmean(J)), guard_moved=int(sum(r[2] for r in rows)),
               time_mean=float(np.mean(t_all)), time_p99=float(np.quantile(t_all, 0.99)))
    if solver is not None:
        n = len(solver['J'])
        Js, okS = solver['J'], solver['ok'].astype(bool)
        gap = (J[:n] - Js) / Js
        m = okS & np.isfinite(gap)
        out.update(gap_mean=float(gap[m].mean()), gap_median=float(np.median(gap[m])), gap_max=float(gap[m].max()),
                   gap_min=float(gap[m].min()), n_gap=int(m.sum()),
                   valid_where_gap=float(ok[:n][m].mean()))
    return out


def closed_loop(net, layer, cs, x0, t_final, dense=20):
    p = cs.prob
    A, B = p.A[0], p.B[0]
    f = candidate_fn(net, cs.sc, layer)
    x, t, prev = np.asarray(x0, float), 0.0, None
    log = dict(W=[], ell=[], acc=[], tc=[], d0=[])
    peak = abs(x[1])
    traj_t, traj_x, traj_u = [0.0], [x.copy()], []
    Z = np.zeros((4, 4))
    Z[:3, :3], Z[:3, 3:] = A, B
    while t < t_final:
        t0 = time.perf_counter()
        u, d, info = f(x)
        tc = time.perf_counter() - t0
        valid = bool(np.all(np.isfinite(u))) and cs.check_plan(u, d, x, tol=1e-8)['ok']
        Jc = float(cs.ocp.cost(torch.tensor(u[None]), torch.tensor(d[None]), torch.tensor(x[None]))[0]) \
            if valid else np.inf
        if prev is None:
            if valid:
                acc = True
            else:
                u, d, ok = cs.uniform_qp(x)
                Jc = float(cs.ocp.cost(torch.tensor(u[None]), torch.tensor(d[None]), torch.tensor(x[None]))[0])
                acc = False
            W = Jc
        else:
            us, ds = shift_plan(p, cs.ocp, torch.tensor(prev[2][None]), torch.tensor(prev[0][None]),
                                torch.tensor(prev[1][None]))
            us, ds = us[0].numpy(), ds[0].numpy()
            Js = float(cs.ocp.cost(torch.tensor(us[None]), torch.tensor(ds[None]), torch.tensor(x[None]))[0])
            acc = valid and Jc <= Js + 1e-12
            if not acc:
                u, d = us, ds
            W = Jc if acc else Js
        d0, u0 = float(d[0]), np.asarray(u[0]).reshape(-1)
        z = np.r_[x, u0]
        log['W'].append(W)
        log['ell'].append(0.5 * z @ stage_matrix(p, d0) @ z)
        log['acc'].append(acc)
        log['tc'].append(tc)
        log['d0'].append(d0)
        for s in range(1, dense + 1):
            Mt = sl.expm(Z * d0 * s / dense)
            xs = Mt[:3, :3] @ x + Mt[:3, 3:] @ u0
            peak = max(peak, abs(xs[1]))
            traj_t.append(t + d0 * s / dense)
            traj_x.append(xs.copy())
        traj_u.append((t, t + d0, float(u0[0])))
        prev = (np.asarray(u).reshape(p.N, p.m), np.asarray(d), x.copy())
        x = xs
        t += d0
    W, ell = np.array(log['W']), np.array(log['ell'])
    dec = W[1:] - (W[:-1] - ell[:-1])
    return dict(steps=len(W), max_abs_x2=float(peak), realized=float(ell.sum()), W0=float(W[0]),
                accepted=float(np.mean(log['acc'])), first_accepted=bool(log['acc'][0]),
                max_decrease_violation=float(dec.max()) if len(dec) else 0.0,
                t_candidate_mean=float(np.mean(log['tc'])), t_candidate_max=float(np.max(log['tc'])),
                final_norm=float(np.linalg.norm(x)),
                traj=dict(t=np.array(traj_t), x=np.array(traj_x), u=np.array(traj_u), acc=np.array(log['acc']),
                          W=W, ell=ell))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--models', nargs='+', required=True)
    ap.add_argument('--n-open', type=int, default=500)
    ap.add_argument('--n-closed', type=int, default=30)
    ap.add_argument('--t-final', type=float, default=8.0)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--out', default='benchmarks/results/step5_eval')
    ap.add_argument('--layer-override', default=None, help='evaluate a model with another output layer')
    args = ap.parse_args(argv)
    warnings.filterwarnings('ignore')
    torch.set_num_threads(args.threads)
    data = np.load('data/step5/states.npz')
    X = data['test']
    solver = dict(np.load('data/step5/solver_test.npz')) if os.path.exists('data/step5/solver_test.npz') else None
    os.makedirs(args.out, exist_ok=True)
    results = {}
    for path in args.models:
        net, meta = load(path)
        layer = args.layer_override or meta['step5_layer']
        cs = ConstrainedSolver(net.problem, n_check=meta['n_check'])
        name = os.path.splitext(os.path.basename(path))[0] + ('' if not args.layer_override else f'@{layer}')
        ol = open_loop(net, layer, cs, X[:args.n_open], solver)
        print(name, 'open loop', json.dumps(ol), flush=True)
        cl = [closed_loop(net, layer, cs, x0, args.t_final) for x0 in X[:args.n_closed]]
        trajs = [c.pop('traj') for c in cl]
        np.savez(os.path.join(args.out, f'traj_{name}.npz'), X=X[:args.n_closed],
                 **{f'{k}_{i}': v for i, tr in enumerate(trajs) for k, v in tr.items()})
        agg = {k: [c[k] for c in cl] for k in cl[0]}
        cls = dict(n=len(cl), max_abs_x2=float(np.max(agg['max_abs_x2'])),
                   accepted_mean=float(np.mean(agg['accepted'])), accepted_min=float(np.min(agg['accepted'])),
                   first_accepted=float(np.mean(agg['first_accepted'])),
                   max_decrease_violation=float(np.max(agg['max_decrease_violation'])),
                   realized_over_W0_max=float(np.max(np.array(agg['realized']) / np.array(agg['W0']))),
                   t_candidate_mean=float(np.mean(agg['t_candidate_mean'])),
                   t_candidate_max=float(np.max(agg['t_candidate_max'])),
                   final_norm_max=float(np.max(agg['final_norm'])))
        print(name, 'closed loop', json.dumps(cls), flush=True)
        results[name] = dict(layer=layer, open_loop=ol, closed_loop=cls, closed_loop_runs=cl)
        with open(os.path.join(args.out, 'results.json'), 'w') as fh:
            json.dump(results, fh, indent=1)


if __name__ == '__main__':
    main()
