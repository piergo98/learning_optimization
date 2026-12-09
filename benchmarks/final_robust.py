"""Perfect model vs perturbed plant, final configuration (report, Sec. "Validation", robustness).
NOT covered by the theorems (they are nominal): we measure how much cost and constraint satisfaction degrade.

Controllers (same starting states as benchmarks/final_eval.py: first n test states of data/step5/states.npz):
  net_rule  : network + acceptance rule, every quantity evaluated at the measured state (benchmarks.step5_robust);
  net_alone : network alone, switch to u = K x_hat held T/N once x_hat'E x_hat <= 1e-4 (as in final_eval);
  uniform   : fixed sampling (0.25 s): convex program on the uniform grid at the measured state at every instant;
              if infeasible, the shifted previous plan is applied;
  open_loop : the best known open-loop optimum (benchmarks/results/final_eval/optimum, computed at the exact x0 on
              the nominal model) applied without feedback for its whole horizon T = 10 s. It uses no
              measurement, so measurement noise does not affect it; it is run only on the model perturbations.

Perturbations (controller always plans with the nominal model):
  nominal ; noise1 / noise3: measured state x + sigma * box half-widths * N(0, I) at every instant, sigma = 1 % / 3 %;
  gain90: input gain -10 % (B_p = 0.9 B); fast105: A_p = 1.05 A; param5: every nonzero entry of A and B multiplied by
  (1 + 0.05 * N(0,1)), one draw per starting state (seed 1000 + index); combo: param5 and noise1 together.
Realized cost: true stage costs of the applied phases over [0, t_final] + 1/2 x'Ex at the end (as in final_eval).

    env -u PYTHONPATH venv/bin/python -m benchmarks.final_robust --part 0 --n-parts 3
    env -u PYTHONPATH venv/bin/python -m benchmarks.final_robust --merge
    env -u PYTHONPATH MPLBACKEND=Agg venv/bin/python -m benchmarks.final_robust --plot 4
Output: benchmarks/results/final_robust/part<i>.json, traj_part<i>.npz (recorded states only), summary.json.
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

from benchmarks.step5_eval import candidate_fn, load
from benchmarks.step5_robust import run as net_run
from src.constrained_solver import ConstrainedSolver
from src.constraints import StateConstraints
from src.optimal_control import phase_matrices_numpy

OUT = 'benchmarks/results/final_robust'
OPT = 'benchmarks/results/final_eval/optimum'
CONFIGS = dict(
    nominal={},
    noise1=dict(sigma=0.01),
    noise3=dict(sigma=0.03),
    gain90=dict(b_scale=0.9),
    fast105=dict(a_scale=1.05),
    param5=dict(param=0.05),
    combo=dict(param=0.05, sigma=0.01),
)
CONTROLLERS = ('net_rule', 'net_alone', 'uniform', 'open_loop')


def plant(p, cfg, i):
    A, B = p.A[0].copy(), p.B[0].copy()
    if 'param' in cfg:
        rng = np.random.default_rng(1000 + i)
        A = A * (1 + cfg['param'] * rng.normal(size=A.shape))
        B = B * (1 + cfg['param'] * rng.normal(size=B.shape))
    return A * cfg.get('a_scale', 1.0), B * cfg.get('b_scale', 1.0)


class _Plant:
    """True plant: exact phases, true stage costs, dense trajectory (20 points per phase)."""

    def __init__(self, p, Ap, Bp, x0, record, t_final=10.0):
        self.p, self.Ap, self.Bp, self.record, self.t_final = p, Ap, Bp, record, t_final
        self.Z = np.zeros((p.n + p.m, p.n + p.m))
        self.Z[: p.n, : p.n], self.Z[: p.n, p.n :] = Ap, Bp
        self.x, self.t, self.cost = np.asarray(x0, float), 0.0, 0.0
        self.peak = abs(self.x[1])
        self.tt, self.xx, self.uu, self.dd = [0.0], [self.x.copy()], [], []

    def apply(self, u0, d0):
        p = self.p
        u0 = np.asarray(u0, float).reshape(-1)
        Phi, Gam, Lm, Mm, Km = phase_matrices_numpy(self.Ap, self.Bp, p.Q, d0)
        self.cost += 0.5 * self.x @ Lm @ self.x + self.x @ Mm @ u0 + 0.5 * u0 @ (Km + d0 * p.R) @ u0
        for s in range(1, 21):
            M = sl.expm(self.Z * d0 * s / 20)
            xs = M[: p.n, : p.n] @ self.x + M[: p.n, p.n :] @ u0
            self.peak = max(self.peak, abs(xs[1]))
            if self.record:
                self.tt.append(self.t + d0 * s / 20)
                self.xx.append(xs)
        self.uu.append((self.t, self.t + d0, float(u0[0])))
        self.dd.append(d0)
        self.x, self.t = Phi @ self.x + Gam @ u0, self.t + d0

    def result(self, extra):
        E = self.p.E
        r = dict(
            peak=float(self.peak),
            violation=float(max(0.0, self.peak - 3.5)),
            realized_terminal=float(self.cost + 0.5 * self.x @ E @ self.x),
            steps=len(self.dd),
            final_norm=float(np.linalg.norm(self.x)),
            d0_median=float(np.median(self.dd)),
            completed=bool(self.t >= self.t_final - 1e-9),
        )
        r.update(extra)
        tr = dict(
            t=np.array(self.tt), x=np.array(self.xx), u=np.array(self.uu), d0=np.array(self.dd)
        )
        return r, tr


def run_uniform(cs, x0, t_final, Ap, Bp, sigma, seed, record):
    p = cs.prob
    half = (p.x0_box[1] - p.x0_box[0]) / 2
    rng = np.random.default_rng(seed)
    P, prev, fallbacks = _Plant(p, Ap, Bp, x0, record, t_final), None, 0
    while P.t < t_final:
        xh = P.x + sigma * half * rng.normal(size=p.n)
        try:
            u, d, ok = cs.uniform_qp(xh)
        except RuntimeError:
            ok = False
        if not ok:
            if prev is None:
                raise RuntimeError('starting state outside X0')
            u_p, d_p, xN_p = prev
            u, d = np.vstack([u_p[1:], (p.K_term @ xN_p)[None]]), d_p
            fallbacks += 1
        xN = cs.ocp.rollout(torch.tensor(u[None]), torch.tensor(d[None]), torch.tensor(xh[None]))[
            0, -1
        ].numpy()
        P.apply(u[0], float(d[0]))
        prev = (u, d, xN)
    return P.result(dict(fallbacks=fallbacks))


def run_open_loop(p, x0, u, d, Ap, Bp, record):
    P = _Plant(p, Ap, Bp, x0, record)
    for k in range(len(d)):
        P.apply(u[k], float(d[k]))
    return P.result({})


def load_optimum():
    O = {}
    for fn in glob.glob(os.path.join(OPT, 'optimum_test_*.npz')):
        z = np.load(fn)
        a = int(os.path.basename(fn).split('_')[2])
        for j in range(len(z['best_J'])):
            O[a + j] = (z['x0'][j], z['best_u'][j], z['best_delta'][j], float(z['best_J'][j]))
    return O


def merge(out):
    R = []
    for fn in sorted(glob.glob(os.path.join(out, 'part*.json'))):
        R += json.load(open(fn))['runs']
    nom = {
        (r['controller'], r['index']): r['realized_terminal'] for r in R if r['config'] == 'nominal'
    }
    S = {}
    for c in CONTROLLERS:
        for cfg in CONFIGS:
            rs = [r for r in R if r['controller'] == c and r['config'] == cfg]
            if not rs:
                continue
            rel = np.array([r['realized_terminal'] / nom[(c, r['index'])] - 1 for r in rs])
            v = np.array([r['violation'] for r in rs])
            S[f'{c}/{cfg}'] = dict(
                n=len(rs),
                cost_vs_own_nominal=dict(
                    median=float(np.median(rel)),
                    p90=float(np.quantile(rel, 0.9)),
                    max=float(rel.max()),
                    min=float(rel.min()),
                ),
                runs_violating=int(np.sum(v > 1e-9)),
                max_violation=float(v.max()),
                max_peak=float(np.max([r['peak'] for r in rs])),
                final_norm=dict(
                    median=float(np.median([r['final_norm'] for r in rs])),
                    max=float(np.max([r['final_norm'] for r in rs])),
                ),
                steps_median=float(np.median([r['steps'] for r in rs])),
                d0_median=float(np.median([r['d0_median'] for r in rs])),
            )
            for k in ('accepted',):
                if k in rs[0]:
                    S[f'{c}/{cfg}'][k] = float(np.median([r[k] for r in rs]))
            S[f'{c}/{cfg}']['incomplete_runs'] = int(sum(not r.get('completed', True) for r in rs))
            for k in (
                'infeasible',
                'fallbacks',
                'no_plan',
                'cand_invalid',
                'fallback_used',
                'steps',
            ):
                if k in rs[0]:
                    S[f'{c}/{cfg}'][k + '_total'] = int(np.sum([r[k] for r in rs]))
                    S[f'{c}/{cfg}'][k + '_runs'] = int(np.sum([r[k] > 0 for r in rs]))
    # excess over the rigorous lower bound of the TRUE plant, 1/2 x0'P_inf(A_p, B_p) x0 (report, lemma lb), valid
    # when E >= P_inf(A_p, B_p): separates the controller's loss from the change of the plant itself
    from benchmarks.final_extra import problem

    p = problem()
    X = {r['index']: np.asarray(r['x0'] if 'x0' in r else load_optimum()[r['index']][0]) for r in R}
    LB, Eok = {}, {}
    for cfg in CONFIGS:
        for i in X:
            Ap, Bp = plant(p, CONFIGS[cfg], i)
            P = sl.solve_continuous_are(Ap, Bp, p.Q, p.R)
            LB[(cfg, i)] = 0.5 * X[i] @ P @ X[i]
            Eok[(cfg, i)] = bool(np.linalg.eigvalsh(p.E - P).min() >= 0)
    for key, s in S.items():
        c, cfg = key.split('/')
        rs = [r for r in R if r['controller'] == c and r['config'] == cfg]
        ex = np.array([r['realized_terminal'] / LB[(cfg, r['index'])] - 1 for r in rs])
        s['excess_over_true_lower_bound'] = dict(
            median=float(np.median(ex)),
            p90=float(np.quantile(ex, 0.9)),
            max=float(ex.max()),
            min=float(ex.min()),
        )
        s['E_geq_Pinf_true_fails'] = int(sum(not Eok[(cfg, r['index'])] for r in rs))
    # every controller relative to the nominal open-loop optimum J*(x0) (same horizon, same terminal weight)
    O = load_optimum()
    for key, s in S.items():
        c, cfg = key.split('/')
        rel = np.array(
            [
                r['realized_terminal'] / O[r['index']][3] - 1
                for r in R
                if r['controller'] == c and r['config'] == cfg
            ]
        )
        s['cost_vs_nominal_optimum'] = dict(
            median=float(np.median(rel)),
            p90=float(np.quantile(rel, 0.9)),
            max=float(rel.max()),
            min=float(rel.min()),
        )
    with open(os.path.join(out, 'summary.json'), 'w') as fh:
        json.dump(S, fh, indent=1)
    for k, s in S.items():
        print(
            f"{k:22s} vs own nominal median {100 * s['cost_vs_own_nominal']['median']:+6.2f}% "
            f"max {100 * s['cost_vs_own_nominal']['max']:+6.2f}% | viol {s['runs_violating']:2d} "
            f"max {s['max_violation']:.3f} | above true LB median {100 * s['excess_over_true_lower_bound']['median']:5.2f}% "
            f"p90 {100 * s['excess_over_true_lower_bound']['p90']:5.2f}% (E>=P fails {s['E_geq_Pinf_true_fails']})"
        )


CCOL = dict(net_rule='#0072B2', net_alone='#009E73', uniform='#E69F00', open_loop='#CC79A7')
CLAB = dict(
    net_rule='network + rule',
    net_alone='network alone',
    uniform='fixed sampling',
    open_loop='open-loop optimum (no feedback)',
)
CFGLAB = dict(
    nominal='nominal',
    noise1='noise 1 %',
    noise3='noise 3 %',
    gain90='input gain\n-10 %',
    fast105='plant 5 %\nfaster',
    param5='random 5 %\nparameters',
    combo='random 5 %\n+ noise 1 %',
)


def plot(out, state):
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            'font.size': 8,
            'axes.spines.top': False,
            'axes.spines.right': False,
            'axes.grid': True,
            'grid.alpha': 0.25,
            'lines.linewidth': 1.2,
        }
    )
    pdir = os.path.join(out, 'plots')
    os.makedirs(pdir, exist_ok=True)
    R = []
    for fn in sorted(glob.glob(os.path.join(out, 'part*.json'))):
        R += json.load(open(fn))['runs']
    Tr = {}
    for fn in glob.glob(os.path.join(out, 'traj_part*.npz')):
        Tr.update(dict(np.load(fn)))
    from benchmarks.final_extra import problem

    p = problem()
    O = load_optimum()
    LB, ok = {}, {}
    for cfg in CONFIGS:
        for i in {r['index'] for r in R}:
            Ap, Bp = plant(p, CONFIGS[cfg], i)
            P = sl.solve_continuous_are(Ap, Bp, p.Q, p.R)
            LB[(cfg, i)] = 0.5 * O[i][0] @ P @ O[i][0]
            ok[(cfg, i)] = bool(
                np.linalg.eigvalsh(p.E - P).min() >= 0
            )  # the lower bound is rigorous only then
    cfgs = list(CONFIGS)
    ctrl = ('net_rule', 'net_alone', 'uniform', 'open_loop')
    # statistics
    fig, ax = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True)
    w = 0.2
    for k, cfg in enumerate(cfgs):
        for j, c in enumerate(ctrl):
            rs = [r for r in R if r['controller'] == c and r['config'] == cfg]
            if not rs:
                continue
            x = k + (j - 1.5) * w
            rel = np.array(
                [
                    100 * (r['realized_terminal'] / LB[(cfg, r['index'])] - 1)
                    for r in rs
                    if ok[(cfg, r['index'])]
                ]
            )
            ax[0].plot(
                x + 0.03 * np.random.default_rng(k * 4 + j).standard_normal(len(rel)),
                rel,
                '.',
                ms=2.5,
                alpha=0.6,
                color=CCOL[c],
                label=CLAB[c] if k == 0 else None,
            )
            ax[0].plot([x - 0.08, x + 0.08], [np.median(rel)] * 2, color='#000000', lw=1.2)
            v = np.array([r['violation'] for r in rs])
            ax[1].bar(x, np.sum(v > 1e-9), width=w * 0.9, color=CCOL[c])
            if v.max() > 1e-9:
                ax[1].text(
                    x,
                    np.sum(v > 1e-9) + 0.5,
                    f'{v.max():.2f}',
                    ha='center',
                    va='bottom',
                    fontsize=5.5,
                    rotation=90,
                )
    ax[0].set_ylim(0, 100)
    ax[0].set_yscale('symlog', linthresh=0.1, linscale=0.6)
    ax[0].set_yticks([0, 0.1, 1, 10, 100])
    ax[0].set_yticklabels(['0', '0.1', '1', '10', '100'])
    ax[0].set_ylabel('cost above the lower bound\nof the true plant [%]')
    ax[0].legend(fontsize=6.5, frameon=False, ncol=4, loc='lower center', bbox_to_anchor=(0.5, 1.0))
    ax[1].set_ylabel('runs exceeding $|x_2|=3.5$\n(of 60; label: largest excess)')
    ax[1].set_xticks(range(len(cfgs)), [CFGLAB[c] for c in cfgs])
    ax[1].set_ylim(0, 60)
    fig.tight_layout()
    fig.savefig(os.path.join(pdir, 'robust_stats.png'), dpi=200)
    # trajectories from one state, first 3 s
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 4.4), sharex=True)
    groups = [
        [
            ('net_rule', 'nominal', '#000000', '-'),
            ('net_rule', 'noise1', CCOL['net_rule'], '-'),
            ('net_rule', 'noise3', '#56B4E9', '-'),
            ('uniform', 'noise3', CCOL['uniform'], '-'),
        ],
        [
            ('net_rule', 'nominal', '#000000', '-'),
            ('net_rule', 'gain90', CCOL['net_rule'], '-'),
            ('net_rule', 'param5', '#56B4E9', '-'),
            ('open_loop', 'gain90', CCOL['open_loop'], '--'),
            ('open_loop', 'param5', '#CC79A7', ':'),
        ],
    ]
    for j, G in enumerate(groups):
        for c, cfg, col, ls in G:
            key = f'{c}/{cfg}/{state}/'
            if key + 't' not in Tr:
                continue
            t, x, u = Tr[key + 't'], Tr[key + 'x'], Tr[key + 'u']
            m = t <= 3
            lab = f"{CLAB[c]}, {CFGLAB[cfg].replace(chr(10), ' ')}"
            ax[0, j].plot(t[m], x[m, 1], color=col, ls=ls, label=lab)
            ts, us = np.r_[u[:, 0], u[-1, 1]], np.r_[u[:, 2], u[-1, 2]]
            mm = ts <= 3
            ax[1, j].step(ts[mm], us[mm], where='post', color=col, ls=ls)
        ax[0, j].axhline(3.5, color='#888888', ls='--', lw=0.8)
        ax[0, j].legend(fontsize=6, frameon=False, loc='lower right')
        ax[1, j].set_xlabel('t [s]')
    ax[0, 0].set_title('measurement noise', fontsize=9)
    ax[0, 1].set_title('model error', fontsize=9)
    ax[0, 0].set_ylabel('$x_2$ (true)')
    ax[1, 0].set_ylabel('$u$')
    fig.tight_layout()
    fig.savefig(os.path.join(pdir, 'robust_traj.png'), dpi=200)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='models/s5_proj_rev01.pt')
    ap.add_argument('--n', type=int, default=60)
    ap.add_argument('--part', type=int, default=0)
    ap.add_argument('--n-parts', type=int, default=1)
    ap.add_argument('--t-final', type=float, default=10.0)
    ap.add_argument('--cost-level', type=float, default=25.0)
    ap.add_argument('--configs', nargs='+', default=list(CONFIGS), choices=list(CONFIGS))
    ap.add_argument('--controllers', nargs='+', default=list(CONTROLLERS), choices=CONTROLLERS)
    ap.add_argument(
        '--record',
        type=int,
        nargs='*',
        default=[4, 20, 36],
        help='states whose trajectories are saved',
    )
    ap.add_argument('--merge', action='store_true')
    ap.add_argument(
        '--plot', type=int, default=None, help='make the figures; trajectories of this state'
    )
    ap.add_argument('--out', default=OUT)
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    if args.merge:
        merge(args.out)
        return
    if args.plot is not None:
        plot(args.out, args.plot)
        return
    warnings.filterwarnings('ignore')
    torch.set_num_threads(1)
    net, meta = load(args.model)
    p = net.problem
    sc = StateConstraints(p, n_check=meta['n_check'], cost_level=args.cost_level)
    cs = ConstrainedSolver(p, n_check=meta['n_check'], sc=sc)
    f = candidate_fn(net, sc, meta['step5_layer'])
    X = np.load('data/step5/states.npz')['test'][: args.n]
    O = load_optimum()
    runs, trajs = [], {}
    for i in range(args.part, args.n, args.n_parts):
        assert np.allclose(O[i][0], X[i])
        for cfg in args.configs:
            C = CONFIGS[cfg]
            Ap, Bp = plant(p, C, i)
            sigma = C.get('sigma', 0.0)
            rec = i in args.record
            for c in args.controllers:
                if c == 'open_loop' and sigma > 0:
                    continue
                t0 = time.perf_counter()
                if c in ('net_rule', 'net_alone'):
                    out = net_run(
                        net,
                        meta['step5_layer'],
                        cs,
                        X[i],
                        args.t_final,
                        'filter' if c == 'net_rule' else 'alone',
                        sigma=sigma,
                        seed=i,
                        Ap=Ap,
                        Bp=Bp,
                        record=True,
                        f=f,
                        switch_level=1e-4 if c == 'net_alone' else None,
                    )
                elif c == 'uniform':
                    out = run_uniform(cs, X[i], args.t_final, Ap, Bp, sigma, i, rec)
                else:
                    out = run_open_loop(p, X[i], O[i][1], O[i][2], Ap, Bp, rec)
                r, tr = out
                r.update(index=i, config=cfg, controller=c, wall=time.perf_counter() - t0)
                runs.append(r)
                if rec:
                    trajs.update({f'{c}/{cfg}/{i}/{k}': v for k, v in tr.items()})
                print(
                    i,
                    cfg,
                    c,
                    json.dumps(
                        {
                            k: (round(r[k], 4) if isinstance(r[k], float) else r[k])
                            for k in ('realized_terminal', 'peak', 'steps', 'wall')
                        }
                    ),
                    flush=True,
                )
        with open(
            os.path.join(args.out, f'part{args.part}.json'), 'w'
        ) as fh:  # saved after every state
            json.dump(dict(args=vars(args), runs=runs), fh, indent=1)
        np.savez(os.path.join(args.out, f'traj_part{args.part}.npz'), **trajs)


if __name__ == '__main__':
    main()
