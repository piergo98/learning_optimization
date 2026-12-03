"""Compare network variants on the Working-note problem (open loop + closed loop with the filter).

Open loop: the 51 states of benchmarks/results/<ref-run> (solver costs reused, J_best = best successful solver
run) plus n_near states close to the origin (x0 = s v, v uniform in the box, s log-uniform in [0.01, 0.3]),
for which the single-shooting solver (Paper warm start) is run once and cached in <out>/near_origin_solver.json.
Closed loop: network + filter and network alone, t_final seconds, on the 51 states.

    env -u PYTHONPATH venv/bin/python -m benchmarks.variant_eval --models models/a.pt models/b.pt
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from src.closed_loop import simulate
from src.optimal_control import cost_numpy
from src.training import load_trained

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))


def near_origin_states(prob, n, seed=777):
    rng = np.random.default_rng(seed)
    lo, hi = prob.x0_box
    v = lo + (hi - lo) * rng.random((n, prob.n))
    s = 10 ** rng.uniform(-2, np.log10(0.3), n)
    return v * s[:, None]


def solver_costs(prob, x0s, cache):
    if os.path.exists(cache):
        c = json.load(open(cache))
        if np.allclose(np.array(c['x0']), x0s):
            return np.array(c['J']), c['status']
    from src.ocslc_baseline import OCSLCSolver
    sol = OCSLCSolver(prob, 'ss', 'exp')
    J, st = [], []
    for x in x0s:
        r = sol.solve(x)
        J.append(r['J'] if r['success'] else np.nan); st.append(r['status'])
    json.dump(dict(x0=x0s.tolist(), J=J, status=st), open(cache, 'w'))
    return np.array(J), st


def accept_by_level(out):
    W, acc = out['W'], out['accepted']
    fin = ~np.isnan(W)
    res = {}
    for lo_, hi_ in [(1, np.inf), (0.1, 1), (1e-2, 0.1), (1e-3, 1e-2), (0, 1e-3)]:
        m = fin & (W >= lo_) & (W < hi_)
        res[f'[{lo_:g},{hi_:g})'] = (int(m.sum()), float(acc[m].mean()) if m.sum() else None)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', required=True)
    ap.add_argument('--ref-run', default='working_note_step1')
    ap.add_argument('--n-near', type=int, default=20)
    ap.add_argument('--t-final', type=float, default=20.0)
    ap.add_argument('--out', default=os.path.join(ROOT, 'benchmarks', 'results', 'working_note_variants'))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(1)

    rows = json.load(open(os.path.join(ROOT, 'benchmarks', 'results', a.ref_run, 'per_state.json')))
    summ = json.load(open(os.path.join(ROOT, 'benchmarks', 'results', a.ref_run, 'summary.json')))
    solver_labels = [m for m in summ['methods'] if not m.startswith('NN')]
    x0s = np.array([r['x0'] for r in rows])
    J_best = np.array([min([r[l]['J'] for l in solver_labels if r[l]['success']] or [np.nan]) for r in rows])

    results = {}
    prob = None
    for path in a.models:
        net, meta = load_trained(path, 'cpu')
        if prob is None:
            prob = net.problem
            x_near = near_origin_states(prob, a.n_near)
            J_near, st_near = solver_costs(prob, x_near, os.path.join(a.out, 'near_origin_solver.json'))
        assert (net.problem.terminal, net.problem.delta_min) == (prob.terminal, prob.delta_min)
        name = os.path.splitext(os.path.basename(path))[0]
        with torch.no_grad():
            u, d = net.policy(torch.as_tensor(x0s, dtype=torch.float32))
            un, dn = net.policy(torch.as_tensor(x_near, dtype=torch.float32))
            u0, d0 = net.policy(torch.zeros(1, prob.n))
        J = np.array([cost_numpy(prob, u[i].numpy(), d[i].numpy(), x0s[i]) for i in range(len(x0s))])
        Jn = np.array([cost_numpy(prob, un[i].numpy(), dn[i].numpy(), x_near[i]) for i in range(len(x_near))])
        gap = 100 * (J - J_best) / J_best
        gap_n = 100 * (Jn - J_near) / J_near
        res = dict(meta={k: meta.get(k) for k in ('zero_u_at_origin', 'loss_type', 'best_val_loss', 'epochs_run')},
                   gap_51=dict(mean=float(np.nanmean(gap)), median=float(np.nanmedian(gap)), max=float(np.nanmax(gap))),
                   gap_paper_x0=float(gap[0]),
                   gap_near_origin=dict(mean=float(np.nanmean(gap_n)), median=float(np.nanmedian(gap_n)),
                                        max=float(np.nanmax(gap_n))),
                   u_at_origin_max=float(u0.abs().max()), cost_at_origin=float(cost_numpy(prob, u0[0].numpy(), d0[0].numpy(), np.zeros(prob.n))))

        def cand(x):
            with torch.no_grad():
                return net.policy(x.float())
        for label, filt in (('filter', True), ('alone', False)):
            out = simulate(prob, x0s, cand, a.t_final, use_filter=filt)
            W, l = out['W'], out['l']
            ok = ~np.isnan(W[1:]) & ~np.isnan(W[:-1])
            last = np.array([out['x'][np.where(~np.isnan(out['x'][:, b, 0]))[0][-1], b] for b in range(len(x0s))])
            res[f'closed_loop_{label}'] = dict(
                cost_mean=float(np.nansum(l, 0).mean()),
                acceptance=float(out['accepted'][~np.isnan(W)].mean()),
                accept_by_W=accept_by_level(out) if filt else None,
                decrease_violations=int(((W[1:] > W[:-1] - l[:-1] + 1e-9) & ok).sum()), steps=int(ok.sum()),
                final_norm_max=float(np.linalg.norm(last, axis=1).max()))
        results[name] = res
        c, f = res['closed_loop_filter'], res['closed_loop_alone']
        print(f"\n== {name}  {res['meta']}")
        print(f"  open loop gap 51 states mean/med/max {res['gap_51']['mean']:.3f}/{res['gap_51']['median']:.3f}/"
              f"{res['gap_51']['max']:.3f} %   near origin mean/med/max {res['gap_near_origin']['mean']:.2f}/"
              f"{res['gap_near_origin']['median']:.2f}/{res['gap_near_origin']['max']:.2f} %   "
              f"u(0) max {res['u_at_origin_max']:.3g}")
        print(f"  closed loop + filter: cost {c['cost_mean']:.4f}  accepted {100 * c['acceptance']:.1f} %  "
              f"by W {c['accept_by_W']}  final |x| {c['final_norm_max']:.1e}")
        print(f"  network alone: cost {f['cost_mean']:.4f}  decrease violated {f['decrease_violations']}/{f['steps']}  "
              f"final |x| {f['final_norm_max']:.1e}")
    results['_near_origin_solver_status'] = st_near
    json.dump(results, open(os.path.join(a.out, 'variants.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
