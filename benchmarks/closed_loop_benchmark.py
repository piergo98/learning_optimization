"""Closed-loop benchmark (Working note, step 2): network with / without the stability filter, solver-based
receding horizon (optional, slow), and the uncontrolled system, on the same initial states as the open-loop
benchmark (Paper x0 + n_test uniform in the training box, seed 12345).

    env -u PYTHONPATH venv/bin/python -m benchmarks.closed_loop_benchmark \
        --model models/<name>.pt --t-final 20 --solver-states 3

Closed-loop cost = sum of exact stage costs of the applied intervals up to t_final. All Lyapunov inequalities
are measured at every step (W_{k+1} <= W_k - l_k, W_k <= 1/2 x_k'E x_k) and violations are counted.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from src.closed_loop import simulate
from src.optimal_control import decode_schedule
from src.training import load_trained

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))


def lyapunov_stats(out, tol=1e-9):
    W, l, Wb = out['W'], out['l'], out['W_bound']
    ok = ~np.isnan(W[1:]) & ~np.isnan(W[:-1])
    dec_viol = (W[1:] > W[:-1] - l[:-1] + tol) & ok
    fin = ~np.isnan(W)
    return dict(decrease_violations=int(dec_viol.sum()), steps_checked=int(ok.sum()),
                states_with_violation=int(dec_viol.any(0).sum()),
                upper_bound_violations=int(((W > Wb + tol) & fin).sum()))


def summarize(out):
    l = np.nan_to_num(out['l'])
    x = out['x']
    last = np.array([x[np.where(~np.isnan(x[:, b, 0]))[0][-1], b] for b in range(x.shape[1])])
    acc = out['accepted'][~np.isnan(out['W'])]
    d0 = out['delta0'][~np.isnan(out['delta0'])]
    return dict(closed_loop_cost=l.sum(0).tolist(), W0=out['W'][0].tolist(),
                final_state_norm=np.linalg.norm(last, axis=1).tolist(),
                steps_per_state=(~np.isnan(out['W'])).sum(0).tolist(),
                acceptance_rate=float(acc.mean()) if acc.size else None,
                delta0=dict(min=float(d0.min()), median=float(np.median(d0)), max=float(d0.max())),
                t_candidate_per_step=out['t_candidate_per_step'], t_filter_per_step=out['t_filter_per_step'],
                lyapunov=lyapunov_stats(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--n-test', type=int, default=50)
    ap.add_argument('--seed', type=int, default=12345)
    ap.add_argument('--t-final', type=float, default=20.0)
    ap.add_argument('--solver-states', type=int, default=0, help='how many states (from the first) for the '
                    'solver-based receding horizon (slow: one solve per step)')
    ap.add_argument('--solver-max-iter', type=int, default=500)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    torch.set_num_threads(1)

    net, meta = load_trained(args.model, 'cpu')
    prob = net.problem
    if prob.terminal != 'lyapunov':
        raise SystemExit("The filter guarantee needs the Working-note terminal ingredients (terminal='lyapunov')")
    rng = np.random.default_rng(args.seed)
    lo, hi = prob.x0_box
    x0s = np.vstack([prob.x0_ref, lo + (hi - lo) * rng.random((args.n_test, prob.n))])

    def nn_candidate(x):
        with torch.no_grad():
            return net.policy(x.float())

    res = dict(model=args.model, meta=meta, t_final=args.t_final, x0=x0s.tolist(), methods={})
    runs = [('network + filter', nn_candidate, True), ('network alone', nn_candidate, False),
            ('uncontrolled (u = 0)', None, True)]
    for name, cand, filt in runs:
        t0 = time.time()
        out = simulate(prob, x0s, cand, args.t_final, use_filter=filt)
        res['methods'][name] = summarize(out)
        s = res['methods'][name]
        print(f"{name:22s} cost mean {np.mean(s['closed_loop_cost']):.4f}  acc {s['acceptance_rate']}  "
              f"lyap {s['lyapunov']}  ({time.time() - t0:.1f} s)")

    if args.solver_states > 0:
        from src.ocslc_baseline import OCSLCSolver
        solver = OCSLCSolver(prob, 'ms', 'exp', max_iter=args.solver_max_iter)
        stats = dict(success=0, calls=0, t_solve=[])

        def solver_candidate(x):
            us, ds = [], []
            for xi in x.numpy():
                with torch.no_grad():                      # warm start from the network plan
                    u_w, d_w = net.policy(torch.as_tensor(xi[None], dtype=torch.float32))
                r = solver.solve(xi, warm=(u_w[0].numpy(), d_w[0].numpy()))
                stats['calls'] += 1; stats['success'] += int(r['success']); stats['t_solve'].append(r['t_solve'])
                # a failed solve is still usable if it is a feasible plan; the filter then compares costs.
                # If IPOPT returns an infeasible point (beyond rounding), use the network plan instead.
                u, d = r['u'], r['delta']
                feas = (np.all(u >= prob.u_lb - 1e-9) and np.all(u <= prob.u_ub + 1e-9)
                        and np.all(d >= prob.delta_min - 1e-9) and np.all(d <= prob.delta_max + 1e-9)
                        and abs(d.sum() - prob.T) < 1e-6)
                if not feas:
                    stats['infeasible'] = stats.get('infeasible', 0) + 1
                    u, d = u_w[0].numpy(), d_w[0].numpy()
                us.append(np.clip(u, prob.u_lb, prob.u_ub)); ds.append(np.clip(d, prob.delta_min, prob.delta_max))
            return (torch.as_tensor(np.array(us), dtype=torch.float64),
                    torch.as_tensor(np.array(ds), dtype=torch.float64))

        k = args.solver_states
        t0 = time.time()
        out = simulate(prob, x0s[:k], solver_candidate, args.t_final, use_filter=True)
        s = summarize(out)
        s.update(solver_calls=stats['calls'], solver_success=stats['success'],
                 solver_infeasible_returns=stats.get('infeasible', 0),
                 solver_t_solve_median=float(np.median(stats['t_solve'])))
        res['methods'][f'solver (multiple shooting) + filter, first {k} states'] = s
        print(f"solver: cost {s['closed_loop_cost']}  success {stats['success']}/{stats['calls']}  "
              f"({time.time() - t0:.1f} s)")
        out = simulate(prob, x0s[:k], nn_candidate, args.t_final, use_filter=True)
        res['methods'][f'network + filter, first {k} states'] = summarize(out)

    out_dir = args.out or os.path.join(ROOT, 'benchmarks', 'results', 'closed_loop_' + time.strftime('%Y%m%d_%H%M%S'))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'closed_loop.json'), 'w') as fh:
        json.dump(res, fh, indent=1)
    print('saved', out_dir)


if __name__ == '__main__':
    main()
