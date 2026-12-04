"""
Benchmark: NN trained with the analytic gradient vs the Paper's model-based solver (OCSLC + IPOPT),
on the Paper Sec. V-C problem (Pannocchia's system, N = 40, T = 10, |u| <= 1, delta in [1e-8, T/10]).

Protocol (decisions.md, "Benchmark protocol"):
  * Test set: the Paper's x0 + n_test x0 drawn uniformly (fixed seed) from the training box.
  * Methods, all scored with the SAME exact float64 cost (optimal_control.cost_numpy):
      NN            : one forward pass + feasible decoder (no solver).
      SS-Exp (LQR)  : OCSLC single shooting, matrix exponential, Paper-code LQR warm start. Rebuilt per x0
                      (x0 is baked into the cost by OCSLC), so online time = build + solve (Paper Fig. 5 "total").
      MS-Exp (LQR)  : OCSLC multiple shooting, x0 as NLP parameter: built once offline, online = solve.
      SS-Exp (NN)   : SS-Exp warm-started with the NN schedule (Report Sec. 4.3: second initial guess).
  * A solver run counts only if IPOPT reports success. J_best(x0) = min over successful solver runs.
  * Timing: wall clock, single-threaded CPU for every method (torch.set_num_threads(1)); NN also on GPU.

Usage:
  env -u PYTHONPATH venv/bin/python -m benchmarks.benchmark_nn_vs_ocslc --models models/a.pt models/b.pt
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import time

import numpy as np
import torch

from src.optimal_control import cost_numpy, pannocchia_problem, rollout_numpy
from src.ocslc_baseline import OCSLCSolver
from src.training import load_trained

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))


def time_nn(net, x0s, device, reps=200):
    """Median single-sample latency (forward + decode) and batched latency for all x0s."""
    net = net.to(device)
    xs = torch.tensor(x0s, dtype=torch.float32, device=device)
    sync = (lambda: torch.cuda.synchronize()) if device == 'cuda' else (lambda: None)
    with torch.no_grad():
        for _ in range(10):
            net.policy(xs[:1]); sync()
        single = []
        for r in range(reps):
            x = xs[r % len(xs)][None]
            sync(); t0 = time.perf_counter()
            net.policy(x); sync()
            single.append(time.perf_counter() - t0)
        batched = []
        for _ in range(20):
            sync(); t0 = time.perf_counter()
            net.policy(xs); sync()
            batched.append(time.perf_counter() - t0)
    return float(np.median(single)), float(np.percentile(single, 90)), float(np.median(batched))


def stats(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return dict(n=0)
    return dict(n=int(a.size), mean=float(a.mean()), median=float(np.median(a)),
                p90=float(np.percentile(a, 90)), min=float(a.min()), max=float(a.max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', required=True)
    ap.add_argument('--n-test', type=int, default=50)
    ap.add_argument('--seed', type=int, default=12345)
    ap.add_argument('--ms-max-iter', type=int, default=5000, help='OCSLC default is 5000')
    ap.add_argument('--skip-ms', action='store_true')
    ap.add_argument('--out', default=None)
    ap.add_argument('--delta-min', type=float, default=1e-8, help='Paper: 1e-8; Working note: 0.01')
    ap.add_argument('--terminal', default='care', choices=['care', 'lyapunov', 'sampled'])
    args = ap.parse_args()

    torch.set_num_threads(1)
    prob = pannocchia_problem(40, delta_min=args.delta_min, terminal=args.terminal)
    rng = np.random.default_rng(args.seed)
    lo, hi = prob.x0_box
    x0s = np.vstack([prob.x0_ref, lo + (hi - lo) * rng.random((args.n_test, prob.n))])
    n = len(x0s)
    out = args.out or os.path.join(ROOT, 'benchmarks', 'results', time.strftime('%Y%m%d_%H%M%S'))
    os.makedirs(out, exist_ok=True)
    rows = [dict(idx=i, x0=x0s[i].tolist(), is_paper_x0=(i == 0)) for i in range(n)]
    summary = dict(problem=f'Paper Sec. V-C (Pannocchia), N=40, T=10, |u|<=1, '
                           f'delta in [{prob.delta_min:g}, {prob.delta_max:g}], terminal={prob.terminal}',
                   delta_min=prob.delta_min, terminal=prob.terminal,
                   n_states_tested=n, seed=args.seed, x0_box=[lo.tolist(), hi.tolist()],
                   machine=dict(cpu=platform.processor() or platform.machine(),
                                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                                torch=torch.__version__),
                   methods={})

    # ---------------------------------------------------------------- NN(s)
    nets = {}
    for path in args.models:
        net, meta = load_trained(path, 'cpu')
        assert meta['N'] == prob.N
        # A network must be scored on the problem it was trained for.
        assert (meta.get('terminal', 'care'), meta.get('delta_min', 1e-8)) == (prob.terminal, prob.delta_min), \
            f"{path} was trained with terminal={meta.get('terminal', 'care')}, delta_min={meta.get('delta_min')}"
        name = 'NN ' + os.path.splitext(os.path.basename(path))[0]
        nets[name] = net
        with torch.no_grad():
            u, d = net.policy(torch.tensor(x0s, dtype=torch.float32))
        u, d = u.numpy(), d.numpy()
        t_cpu, t_cpu90, t_cpu_batch = time_nn(net, x0s, 'cpu')
        t_gpu = t_gpu90 = t_gpu_batch = None
        if torch.cuda.is_available():
            t_gpu, t_gpu90, t_gpu_batch = time_nn(net, x0s, 'cuda')
            net.to('cpu')
        for i in range(n):
            xs = rollout_numpy(prob, u[i], d[i], x0s[i])
            rows[i][name] = dict(J=cost_numpy(prob, u[i], d[i], x0s[i]), u=u[i].ravel().tolist(),
                                 delta=d[i].tolist(),
                                 feasible=bool(np.all(np.abs(u[i]) <= 1 + 1e-12)
                                               and np.all(d[i] >= prob.delta_min - 1e-12)
                                               and np.all(d[i] <= prob.delta_max + 1e-12)
                                               and abs(d[i].sum() - prob.T) < 1e-8
                                               and np.all(np.abs(xs) <= 100)))
        summary['methods'][name] = dict(
            meta=meta, params=int(sum(p.numel() for p in net.parameters())),
            t_cpu_single_median=t_cpu, t_cpu_single_p90=t_cpu90, t_cpu_batch_all=t_cpu_batch,
            t_gpu_single_median=t_gpu, t_gpu_single_p90=t_gpu90, t_gpu_batch_all=t_gpu_batch)
        print(f"{name}: CPU {1e3 * t_cpu:.3f} ms/x0, GPU {1e3 * (t_gpu or 0):.3f} ms/x0")

    # ---------------------------------------------------------------- OCSLC
    solvers = [('SS-Exp (LQR)', OCSLCSolver(prob, 'ss', 'exp'), 'lqr')]
    if not args.skip_ms:
        ms = OCSLCSolver(prob, 'ms', 'exp', max_iter=args.ms_max_iter)
        solvers.append(('MS-Exp (LQR)', ms, 'lqr'))
        summary['methods']['MS-Exp (LQR)'] = dict(offline_build_time=ms.offline_time)
    best_nn = list(nets)[0]
    solvers.append((f'SS-Exp (NN warm start)', OCSLCSolver(prob, 'ss', 'exp'), 'nn'))

    for label, solver, warm in solvers:
        t_start = time.time()
        for i in range(n):
            w = 'lqr' if warm == 'lqr' else (np.array(rows[i][best_nn]['u']), np.array(rows[i][best_nn]['delta']))
            r = solver.solve(x0s[i], warm=w)
            rows[i][label] = dict(J=r['J'], J_ipopt=r['J_ipopt'], success=r['success'], status=r['status'],
                                  iters=r['iters'], t_solve=r['t_solve'], t_online=r['t_online'],
                                  t_build=r['t_build'], u=r['u'].ravel().tolist(), delta=r['delta'].tolist())
            print(f"  {label} [{i + 1}/{n}] J={r['J']:.6f} {r['status']} it={r['iters']} "
                  f"t={r['t_online']:.3f}s", flush=True)
        summary['methods'].setdefault(label, {})['wall_time_all'] = time.time() - t_start

    # ---------------------------------------------------------------- metrics
    solver_labels = [l for l, _, _ in solvers]
    for i in range(n):
        ok = [rows[i][l]['J'] for l in solver_labels if rows[i][l]['success']]
        rows[i]['J_best_solver'] = min(ok) if ok else np.nan
    paper = 'SS-Exp (LQR)'
    for name in list(nets) + solver_labels:
        J = np.array([rows[i][name]['J'] for i in range(n)])
        Jp = np.array([rows[i][paper]['J'] if rows[i][paper]['success'] else np.nan for i in range(n)])
        Jb = np.array([rows[i]['J_best_solver'] for i in range(n)])
        m = summary['methods'].setdefault(name, {})
        m['J_paper_x0'] = float(J[0])
        m['gap_vs_paper_solver_pct'] = stats(100 * (J - Jp) / Jp)
        m['gap_vs_best_solver_pct'] = stats(100 * (J - Jb) / Jb)
        m['better_than_paper_solver'] = int(np.nansum((J < Jp * (1 - 1e-6))))
        m['better_than_best_solver'] = int(np.nansum((J < Jb * (1 - 1e-6))))
        if name in solver_labels:
            m['success'] = int(sum(rows[i][name]['success'] for i in range(n)))
            m['t_online'] = stats([rows[i][name]['t_online'] for i in range(n)])
            m['t_solve'] = stats([rows[i][name]['t_solve'] for i in range(n)])
            m['iters'] = stats([rows[i][name]['iters'] for i in range(n)])
        else:
            m['feasible'] = int(sum(rows[i][name]['feasible'] for i in range(n)))

    with open(os.path.join(out, 'per_state.json'), 'w') as fh:
        json.dump(rows, fh)
    with open(os.path.join(out, 'summary.json'), 'w') as fh:
        json.dump(summary, fh, indent=2)
    with open(os.path.join(out, 'per_state.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        labels = list(nets) + solver_labels
        w.writerow(['idx', 'x1', 'x2', 'x3'] + [f'J[{l}]' for l in labels] + [f't_online[{l}]' for l in solver_labels]
                   + [f'success[{l}]' for l in solver_labels])
        for i in range(n):
            w.writerow([i, *x0s[i]] + [rows[i][l]['J'] for l in labels]
                       + [rows[i][l]['t_online'] for l in solver_labels]
                       + [rows[i][l]['success'] for l in solver_labels])
    print(json.dumps(summary['methods'], indent=1, default=str)[:6000])
    print(f"\nResults in {out}")


if __name__ == '__main__':
    main()
