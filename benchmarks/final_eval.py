"""Final validation on Pannocchia's system, in the final configuration only (report, Sec. "Validation").

Configuration: network s5_proj_rev01 with the projection layer, rows with cost level 25 (rigorous margins, point
4a), duration guard anchored at the shifted durations. Four controllers from the same starting states (first n test
states of data/step5/states.npz, all in X0(25)), over [0, t_final]:

  solver    : receding horizon with optimized sampling, solved online by SLSQP warm-started from the shifted plan,
              applied iff valid and not more expensive than the shifted plan (benchmarks.step5_closed_loop.run);
  uniform   : receding horizon on the fixed uniform grid (T/N = 0.25 s): the convex program in u is solved at every
              sampling instant, first phase applied (classical fixed-sampling constrained LQR);
  net_rule  : network + acceptance rule (Theorem 2; benchmarks.step5_eval.closed_loop);
  net_alone : network alone (Theorem 3 scheme; switch to u = Kx when x'Ex <= 1e-4, then held 0.25 s per phase).

Per run: realized cost = sum of exact stage costs of the applied phases up to t_final + 1/2 x'Ex at the end (the
same terminal weight as in the plans; every run ends deep inside X_f), max |x2| on a dense grid (20 points per
applied phase), number of sampling instants, compute time per instant (one thread; pin with taskset for timing).

    env -u PYTHONPATH venv/bin/python -m benchmarks.final_eval --controllers solver uniform --part 0 --n-parts 3
    env -u PYTHONPATH venv/bin/python -m benchmarks.final_eval --controllers net_rule net_alone
    env -u PYTHONPATH venv/bin/python -m benchmarks.final_eval --merge
Output: benchmarks/results/final_eval/<controller>_part<i>.json (+ traj_<controller>_part<i>.npz, not committed),
summary.json after --merge.
"""
import argparse
import glob
import json
import os
import time
import warnings

import numpy as np
import scipy.linalg as sl
import torch

from benchmarks.step5_closed_loop import run as solver_run
from benchmarks.step5_eval import candidate_fn, closed_loop, load
from src.constrained_solver import ConstrainedSolver
from src.constraints import StateConstraints
from src.terminal import stage_matrix

OUT = 'benchmarks/results/final_eval'
CONTROLLERS = ('solver', 'uniform', 'net_rule', 'net_alone')


def _cost(cs, u, d, x):
    T = lambda a: torch.tensor(np.asarray(a)[None])
    return float(cs.ocp.cost(T(u), T(d), T(x))[0])


class _Sim:
    """Applies phases exactly and records the dense trajectory, inputs, stage costs."""

    def __init__(self, cs, x0, dense=20):
        p = cs.prob
        self.p, self.dense = p, dense
        self.Z = np.zeros((p.n + p.m, p.n + p.m))
        self.Z[: p.n, : p.n], self.Z[: p.n, p.n :] = p.A[0], p.B[0]
        self.x, self.t = np.asarray(x0, float), 0.0
        self.tt, self.xx, self.uu, self.ell, self.d0, self.tc = [0.0], [self.x.copy()], [], [], [], []

    def apply(self, u0, d0, tc):
        p = self.p
        u0 = np.asarray(u0, float).reshape(-1)
        z = np.r_[self.x, u0]
        self.ell.append(0.5 * z @ stage_matrix(p, d0) @ z)
        for s in range(1, self.dense + 1):
            M = sl.expm(self.Z * d0 * s / self.dense)
            xs = M[: p.n, : p.n] @ self.x + M[: p.n, p.n :] @ u0
            self.tt.append(self.t + d0 * s / self.dense)
            self.xx.append(xs)
        self.uu.append((self.t, self.t + d0, float(u0[0])))
        self.d0.append(d0)
        self.tc.append(tc)
        self.x, self.t = self.xx[-1].copy(), self.t + d0

    def result(self, extra=None):
        E = self.p.E
        xx = np.array(self.xx)
        r = dict(
            steps=len(self.ell),
            realized=float(np.sum(self.ell) + 0.5 * self.x @ E @ self.x),
            max_abs_x2=float(np.abs(xx[:, 1]).max()),
            final_xEx=float(self.x @ E @ self.x),
            min_d0=float(np.min(self.d0)),
            t_mean=float(np.mean(self.tc[1:])),
            t_p99=float(np.quantile(self.tc[1:], 0.99)),
            t_max=float(np.max(self.tc[1:])),
            t_first=float(self.tc[0]),
            over_budget=float(np.mean(np.array(self.tc[1:]) > self.p.delta_min)),
        )
        r.update(extra or {})
        traj = dict(t=np.array(self.tt), x=xx, u=np.array(self.uu), d0=np.array(self.d0), tc=np.array(self.tc))
        return r, traj


def run_uniform(cs, x0, t_final):
    """Fixed sampling: convex program in u on the uniform grid at every instant (fallback: shifted plan)."""
    p = cs.prob
    sim, prev, fallbacks, bad = _Sim(cs, x0), None, 0, 0
    while sim.t < t_final:
        t0 = time.perf_counter()
        try:
            u, d, ok = cs.uniform_qp(sim.x)
        except RuntimeError:
            ok = False
        tc = time.perf_counter() - t0
        if not ok:
            if prev is None:
                raise RuntimeError('starting state outside X0')
            u_p, d_p, xN_p = prev
            u, d = np.vstack([u_p[1:], (p.K_term @ xN_p)[None]]), d_p
            fallbacks += 1
        bad += int(not cs.check_plan(u, d, sim.x, tol=1e-7)['ok'])
        xN = cs.ocp.rollout(torch.tensor(u[None]), torch.tensor(d[None]), torch.tensor(sim.x[None]))[0, -1].numpy()
        sim.apply(u[0], float(d[0]), tc)
        prev = (u, d, xN)
    return sim.result(dict(fallbacks=fallbacks, check_failures=bad))


def run_solver(cs, x0, t_final):
    res = solver_run(cs, x0, t_final)
    p = cs.prob
    sim = _Sim(cs, x0)
    sim.tt, sim.xx = list(res['dense_t']), list(res['dense_x'])
    sim.ell, sim.d0, sim.tc = list(res['ell']), list(res['d0']), list(res['solver_time'])
    sim.uu = [(t, t + d, float(np.asarray(u).reshape(-1)[0])) for t, d, u in zip(res['t'], res['d0'], res['u0'])]
    sim.x = np.asarray(res['dense_x'][-1])
    W, ell = res['W'], res['ell']
    dec = W[1:] - (W[:-1] - ell[:-1])
    return sim.result(
        dict(
            accepted=float(res['accepted'].mean()),
            max_decrease_violation=float(dec.max()) if len(dec) else 0.0,
            nit_mean=float(res['nit'][1:].mean()),
        )
    )


def run_net_rule(net, meta, cs, x0, t_final):
    r = closed_loop(net, meta['step5_layer'], cs, x0, t_final)
    tr = r.pop('traj')
    p = cs.prob
    sim = _Sim(cs, x0)
    sim.tt, sim.xx = list(tr['t']), list(tr['x'])
    sim.ell, sim.d0 = list(tr['ell']), list(tr['d0'])
    sim.tc = list(tr['tc'] + tr['tf'])  # whole step: network + layer + acceptance check
    sim.uu = [tuple(row) for row in tr['u']]
    sim.x = np.asarray(tr['x'][-1])
    keep = (
        'accepted', 'first_accepted', 'verify_failures', 'guard_steps', 'candidate_failed',
        'max_decrease_violation', 'terminal_plan_used', 'max_W_minus_terminal_bound', 'J_ref', 'W0',
    )
    return sim.result({k: r[k] for k in keep})


def run_net_alone(f, cs, x0, t_final, switch_level=1e-4):
    p = cs.prob
    E = p.E
    sim, prev_d, W, bad, guard, failed, t_switch = _Sim(cs, x0), None, [], 0, 0, 0, np.nan
    while sim.t < t_final:
        if float(sim.x @ E @ sim.x) <= switch_level:  # terminal law, held for 0.25 s (any holding time in [dmin, dmax])
            if np.isnan(t_switch):
                t_switch = sim.t
            t0 = time.perf_counter()
            u0 = p.K_term @ sim.x
            sim.apply(u0, p.T / p.N, time.perf_counter() - t0)
            continue
        t0 = time.perf_counter()
        anchor = None if prev_d is None else np.r_[prev_d[1:], prev_d[0]]
        u, d, info = f(sim.x, anchor)
        tc = time.perf_counter() - t0
        if not np.all(np.isfinite(u)):
            failed += 1
            break
        guard += int(info.get('guard_moved', 0))
        bad += int(not cs.check_plan(u, d, sim.x, tol=1e-7)['ok'])
        W.append(_cost(cs, u, d, sim.x))
        sim.apply(u[0], float(d[0]), tc)
        prev_d = np.asarray(d)
    W = np.array(W)
    ell = np.array(sim.ell[: len(W)])
    a_k = (W[:-1] - W[1:]) / np.maximum(ell[:-1], 1e-300)
    sim.tc = sim.tc[: len(W)] if len(W) > 1 else sim.tc  # timing over network steps only
    return sim.result(
        dict(
            W0=float(W[0]), check_failures=bad, guard_steps=guard, candidate_failed=failed,
            alpha_min=float(a_k.min()) if len(a_k) else np.inf, t_switch=float(t_switch),
        )
    )


def merge(out):
    S = {}
    for c in CONTROLLERS:
        R = []
        for fn in sorted(glob.glob(os.path.join(out, f'{c}_part*.json'))):
            with open(fn) as fh:
                R += json.load(fh)['runs']
        if R:
            S[c] = R
    if 'solver' not in S:
        return
    idx = {r['index']: r['realized'] for r in S['solver']}
    summ = {}
    for c, R in S.items():
        rel = np.array([r['realized'] / idx[r['index']] - 1 for r in R if r['index'] in idx])
        q = lambda k: dict(
            median=float(np.median([r[k] for r in R])), max=float(np.max([r[k] for r in R]))
        )
        summ[c] = dict(
            n=len(R),
            realized_vs_solver=dict(
                median=float(np.median(rel)), min=float(rel.min()), max=float(rel.max()),
                share_cheaper=float(np.mean(rel < 0)),
            ) if len(rel) else None,
            max_abs_x2=float(np.max([r['max_abs_x2'] for r in R])),
            steps=q('steps'),
            t_mean=q('t_mean'),
            t_p99=q('t_p99'),
            t_max=q('t_max'),
            over_budget_mean=float(np.mean([r['over_budget'] for r in R])),
            min_d0=float(np.min([r['min_d0'] for r in R])),
        )
        for k in ('check_failures', 'verify_failures', 'fallbacks', 'guard_steps', 'candidate_failed'):
            if k in R[0]:
                summ[c][k] = int(np.sum([r[k] for r in R]))
        for k in ('accepted', 'max_decrease_violation', 'alpha_min'):
            if k in R[0]:
                v = np.array([r[k] for r in R])
                summ[c][k] = dict(min=float(v.min()), median=float(np.median(v)), max=float(v.max()))
    with open(os.path.join(out, 'summary.json'), 'w') as fh:
        json.dump(summ, fh, indent=1)
    print(json.dumps(summ, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='models/s5_proj_rev01.pt')
    ap.add_argument('--controllers', nargs='+', default=list(CONTROLLERS), choices=CONTROLLERS)
    ap.add_argument('--n', type=int, default=60, help='first n test states')
    ap.add_argument('--part', type=int, default=0)
    ap.add_argument('--n-parts', type=int, default=1)
    ap.add_argument('--t-final', type=float, default=10.0)
    ap.add_argument('--cost-level', type=float, default=25.0)
    ap.add_argument('--merge', action='store_true')
    ap.add_argument('--out', default=OUT)
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    if args.merge:
        merge(args.out)
        return
    warnings.filterwarnings('ignore')
    torch.set_num_threads(1)
    net, meta = load(args.model)
    sc = StateConstraints(net.problem, n_check=meta['n_check'], cost_level=args.cost_level)
    cs = ConstrainedSolver(net.problem, n_check=meta['n_check'], sc=sc)
    f = candidate_fn(net, sc, meta['step5_layer'])
    f(np.load('data/step5/states.npz')['test'][0])  # warm-up (solver instance creation)
    X = np.load('data/step5/states.npz')['test'][: args.n]
    idx = list(range(args.part, args.n, args.n_parts))
    for c in args.controllers:
        runs, trajs = [], {}
        for i in idx:
            t0 = time.perf_counter()
            if c == 'solver':
                r, tr = run_solver(cs, X[i], args.t_final)
            elif c == 'uniform':
                r, tr = run_uniform(cs, X[i], args.t_final)
            elif c == 'net_rule':
                r, tr = run_net_rule(net, meta, cs, X[i], args.t_final)
            else:
                r, tr = run_net_alone(f, cs, X[i], args.t_final)
            r.update(index=i, x0=X[i].tolist(), wall=time.perf_counter() - t0)
            runs.append(r)
            trajs.update({f'{i}_{k}': v for k, v in tr.items()})
            print(c, i, json.dumps({k: r[k] for k in ('realized', 'max_abs_x2', 'steps', 't_mean', 'wall')}), flush=True)
        with open(os.path.join(args.out, f'{c}_part{args.part}.json'), 'w') as fh:
            json.dump(dict(args=vars(args), runs=runs), fh, indent=1)
        np.savez(os.path.join(args.out, f'traj_{c}_part{args.part}.npz'), **trajs)


if __name__ == '__main__':
    main()
