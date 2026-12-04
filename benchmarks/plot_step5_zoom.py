"""Step 5 plots zoomed on the transient, for the three starting states of the solver closed loop.

  open_loop_zoom.png  : first plan applied without replanning: best known optimum (multi-start solver,
                        benchmarks/step5_optimum.py), solver from the uniform grid (the Paper's approach as set up
                        here), projection network.
  closed_loop_zoom.png: receding horizon: projection network (with outer filter), solver with the state limit,
                        solver without it.

    env -u PYTHONPATH MPLBACKEND=Agg venv/bin/python -m benchmarks.plot_step5_zoom --model models/s5_proj.pt
"""
import argparse
import json
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg as sl
import torch

from benchmarks.step5_eval import closed_loop, load
from src.constrained_solver import ConstrainedSolver

SOLVER = 'benchmarks/results/step5_closed_loop'
RES = 'benchmarks/results/step5_eval'
BLUE, ORANGE, GREEN = '#257de0', '#f47230', '#2a9d6e'       # categorical slots 1-3, fixed order
INK, MUTED, GRID = '#1f1f1f', '#6b6b6b', '#e6e6e6'


def dense_rollout(A, B, x0, u, d, per_phase=30):
    Z = np.zeros((4, 4))
    Z[:3, :3], Z[:3, 3:] = A, B
    t, x, ts, xs = 0.0, np.asarray(x0, float), [0.0], [np.asarray(x0, float)]
    for ui, di in zip(np.asarray(u).reshape(len(d), -1), d):
        for s in range(1, per_phase + 1):
            M = sl.expm(Z * di * s / per_phase)
            ts.append(t + di * s / per_phase)
            xs.append(M[:3, :3] @ x + M[:3, 3:] @ ui)
        x = xs[-1]
        t += di
    return np.array(ts), np.array(xs)


def style(axes, t_max):
    for ax in axes.ravel():
        ax.set_xlim(0, t_max)
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        for sp in ('left', 'bottom'):
            ax.spines[sp].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelsize=8)
    for ax in axes[0]:
        for s in (3.5, -3.5):
            ax.axhline(s, color=MUTED, lw=1, ls='--')
    for ax in axes[-1]:
        ax.set_xlabel('time [s]', color=INK)
    axes[0, 0].set_ylabel('x2(t)', color=INK)
    axes[1, 0].set_ylabel('input u', color=INK)


def autoscale_y(ax, curves, t_max, pad=0.08):
    lo = min(np.min(y[t <= t_max]) for t, y in curves)
    hi = max(np.max(y[t <= t_max]) for t, y in curves)
    r = hi - lo
    ax.set_ylim(lo - pad * r, hi + pad * r)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='models/s5_proj.pt')
    ap.add_argument('--t-open', type=float, default=3.0)
    ap.add_argument('--t-closed', type=float, default=2.5)
    args = ap.parse_args(argv)
    warnings.filterwarnings('ignore')
    torch.set_num_threads(4)
    net, meta = load(args.model)
    cs = ConstrainedSolver(net.problem, n_check=meta['n_check'])
    A, B = cs.prob.A[0], cs.prob.B[0]
    name = os.path.splitext(os.path.basename(args.model))[0]
    n = 3
    os.makedirs(os.path.join(RES, 'plots'), exist_ok=True)
    table = []

    # open loop
    fig, axes = plt.subplots(2, n, figsize=(4.8 * n, 6.2), sharex='col', squeeze=False)
    for i in range(n):
        o = np.load(os.path.join(RES, f'optimum_x{i}.npz'))
        x0 = o['x0']
        plans = [(f"best known optimum, J = {float(o['best_J']):.3f}", o['best_u'], o['best_delta'], BLUE, '-', 2.2),
                 (f"solver from uniform grid, J = {float(o['uniform_J']):.3f}", o['uniform_u'], o['uniform_delta'],
                  ORANGE, '-', 1.6),
                 (f"network (projection), J = {float(o[f'net_{name}_J']):.3f}", o[f'net_{name}_u'],
                  o[f'net_{name}_delta'], GREEN, '--', 1.8)]
        cx, cu = [], []
        for lab, u, d, c, ls, lw in plans:
            t, x = dense_rollout(A, B, x0, u, d)
            axes[0, i].plot(t, x[:, 1], color=c, ls=ls, lw=lw, label=lab)
            te = np.r_[0, np.cumsum(d)]
            axes[1, i].stairs(np.asarray(u).reshape(-1), te, color=c, ls=ls, lw=lw, baseline=None, label=lab)
            cx.append((t, x[:, 1]))
            cu.append((np.repeat(te, 2)[1:-1], np.repeat(np.asarray(u).reshape(-1), 2)))
        axes[0, i].legend(frameon=False, fontsize=7.5, loc='best')
        axes[0, i].set_title(f'x0 = ({x0[0]:.2f}, {x0[1]:.2f}, {x0[2]:.2f})', color=INK, fontsize=10)
        autoscale_y(axes[1, i], cu, args.t_open)
        table.append(dict(x0=x0.tolist(), best=float(o['best_J']), best_from=str(o['best_name']),
                          uniform=float(o['uniform_J']),
                          networks={k[4:-2]: float(o[k]) for k in o.files if k.startswith('net_') and k.endswith('_J')}))
    style(axes, args.t_open)
    fig.suptitle('Open loop (first plan, no replanning), zoom on the first %.1f s of the 10 s horizon' % args.t_open,
                 color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, 'plots', 'open_loop_zoom.png'), dpi=130)

    # closed loop
    with open(os.path.join(SOLVER, 'summary.json')) as fh:
        sruns = json.load(fh)['runs']
    fig, axes = plt.subplots(2, n, figsize=(4.8 * n, 6.2), sharex='col', squeeze=False)
    for i in range(n):
        x0 = np.array([r for r in sruns if r['variant'] == 'limit'][i]['x0'])
        res = closed_loop(net, meta['step5_layer'], cs, x0, args.t_closed + 0.5)
        tr = res.pop('traj')
        curves = []
        for v, lab, c, ls, lw in (('limit', 'solver, |x2| ≤ 3.5', BLUE, '-', 2.2),
                                  ('no_limit', 'solver, no state limit', ORANGE, ':', 1.6)):
            r = np.load(os.path.join(SOLVER, f'{v}_x{i}.npz'))
            J = [s for s in sruns if s['variant'] == v][i]['realized_cost']
            axes[0, i].plot(r['dense_t'], r['dense_x'][:, 1], color=c, ls=ls, lw=lw, label=f'{lab}, cost {J:.3f}')
            te = np.r_[r['t'], r['t'][-1] + r['d0'][-1]]
            axes[1, i].stairs(r['u0'][:, 0], te, color=c, ls=ls, lw=lw, baseline=None)
            curves.append((np.repeat(te, 2)[1:-1], np.repeat(r['u0'][:, 0], 2)))
        cl8 = json.load(open(os.path.join(RES, 'compare.json')))['networks'].get(name, {}).get('runs', [{}])[i]
        lab = 'network (projection) + filter' + (f", cost {cl8['realized']:.3f}" if 'realized' in cl8 else '')
        axes[0, i].plot(tr['t'], tr['x'][:, 1], color=GREEN, ls='--', lw=1.8, label=lab)
        u = tr['u']
        axes[1, i].stairs(u[:, 2], np.r_[u[:, 0], u[-1, 1]], color=GREEN, ls='--', lw=1.8, baseline=None)
        curves.append((np.repeat(np.r_[u[:, 0], u[-1, 1]], 2)[1:-1], np.repeat(u[:, 2], 2)))
        autoscale_y(axes[1, i], curves, args.t_closed)
        axes[0, i].legend(frameon=False, fontsize=7.5, loc='best')
        axes[0, i].set_title(f'x0 = ({x0[0]:.2f}, {x0[1]:.2f}, {x0[2]:.2f})', color=INK, fontsize=10)
    style(axes, args.t_closed)
    fig.suptitle('Closed loop (replanning at every first phase), zoom on the first %.1f s; cost = realized over 8 s'
                 % args.t_closed, color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, 'plots', 'closed_loop_zoom.png'), dpi=130)
    with open(os.path.join(RES, 'optimum_table.json'), 'w') as fh:
        json.dump(table, fh, indent=1)
    print(json.dumps(table, indent=1))


if __name__ == '__main__':
    main()
