"""Step 5: closed loop of the trained networks (projection / gauge / penalty, each with the outer filter of
benchmarks/step5_eval.py) from the three starting states of benchmarks/step5_closed_loop.py, overlaid on the
solver closed loop (with and without the state limit). Writes compare.json and plots/compare.png.

    env -u PYTHONPATH MPLBACKEND=Agg venv/bin/python -m benchmarks.plot_step5_compare \
        --models models/s5_proj.pt models/s5_gauge.pt models/s5_pen.pt
"""
import argparse
import json
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import torch

from benchmarks.step5_eval import closed_loop, load
from src.constrained_solver import ConstrainedSolver

SOLVER = 'benchmarks/results/step5_closed_loop'
# categorical slots in fixed order: solver (limit), solver (no limit), then networks
COLORS = ['#257de0', '#f47230', '#2a9d6e', '#9b59d0', '#c9a227']
INK, MUTED, GRID = '#1f1f1f', '#6b6b6b', '#e6e6e6'


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', required=True)
    ap.add_argument('--t-final', type=float, default=8.0)
    ap.add_argument('--out', default='benchmarks/results/step5_eval')
    args = ap.parse_args(argv)
    warnings.filterwarnings('ignore')
    torch.set_num_threads(4)
    with open(os.path.join(SOLVER, 'summary.json')) as fh:
        sruns = [r for r in json.load(fh)['runs'] if r['variant'] == 'limit']
    X = [np.array(r['x0']) for r in sruns]
    series = []           # (label, list of (t, x2, t_u, u)) per starting state, summary per state
    for v, lab in (('limit', 'solver, |x2| ≤ 3.5'), ('no_limit', 'solver, no state limit')):
        runs = []
        for i in range(len(X)):
            r = np.load(os.path.join(SOLVER, f'{v}_x{i}.npz'))
            te = np.r_[r['t'], r['t'][-1] + r['d0'][-1]]
            runs.append(dict(t=r['dense_t'], x2=r['dense_x'][:, 1], te=te, u=r['u0'][:, 0]))
        series.append((lab, runs))
    summary = {}
    for path in args.models:
        net, meta = load(path)
        layer = meta['step5_layer']
        cs = ConstrainedSolver(net.problem, n_check=meta['n_check'])
        runs, stats = [], []
        for x0 in X:
            res = closed_loop(net, layer, cs, x0, args.t_final)
            tr = res.pop('traj')
            u = tr['u']
            runs.append(dict(t=tr['t'], x2=tr['x'][:, 1], te=np.r_[u[:, 0], u[-1, 1]], u=u[:, 2]))
            stats.append(res)
        name = os.path.splitext(os.path.basename(path))[0]
        summary[name] = dict(layer=layer, runs=stats)
        series.append((f'network, {layer}', runs))
        print(name, json.dumps([{k: round(v, 4) if isinstance(v, float) else v for k, v in s.items()}
                                for s in stats]), flush=True)
    for name, s in summary.items():
        for st, sr in zip(s['runs'], sruns):
            st['realized_over_solver'] = st['realized'] / sr['realized_cost']
    os.makedirs(os.path.join(args.out, 'plots'), exist_ok=True)
    with open(os.path.join(args.out, 'compare.json'), 'w') as fh:
        json.dump(dict(x0=[x.tolist() for x in X], solver=sruns, networks=summary), fh, indent=1)

    fig, axes = plt.subplots(2, len(X), figsize=(4.8 * len(X), 6.4), sharex='col', squeeze=False)
    for k, (lab, runs) in enumerate(series):
        c = COLORS[k % len(COLORS)]
        ls = '-' if k != 1 else ':'
        for i, r in enumerate(runs):
            axes[0, i].plot(r['t'], r['x2'], color=c, lw=2 if k != 1 else 1.5, ls=ls, label=lab)
            axes[1, i].stairs(r['u'], r['te'], color=c, lw=1.5, ls=ls, baseline=None, label=lab)
    for i, x0 in enumerate(X):
        axes[0, i].set_title(f'x0 = ({x0[0]:.2f}, {x0[1]:.2f}, {x0[2]:.2f})', color=INK, fontsize=10)
        for s in (3.5, -3.5):
            axes[0, i].axhline(s, color=MUTED, lw=1, ls='--')
    axes[0, 0].set_ylabel('x2(t)  (continuous time)', color=INK)
    axes[1, 0].set_ylabel('input u', color=INK)
    for ax in axes.ravel():
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        for sp in ('left', 'bottom'):
            ax.spines[sp].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelsize=8)
    for ax in axes[-1]:
        ax.set_xlabel('time [s]', color=INK)
    axes[0, 0].legend(frameon=False, fontsize=8, loc='lower right')
    fig.suptitle('Closed loop: trained networks vs solver (dashed grey: limit |x2| = 3.5)', color=INK, fontsize=10)
    fig.tight_layout()
    f = os.path.join(args.out, 'plots', 'compare.png')
    fig.savefig(f, dpi=130)
    print(f)


if __name__ == '__main__':
    main()
