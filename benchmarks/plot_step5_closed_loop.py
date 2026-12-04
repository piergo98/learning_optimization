"""Plots for benchmarks/step5_closed_loop.py: x2(t) (continuous time), input, and first-phase lengths.

    env -u PYTHONPATH MPLBACKEND=Agg venv/bin/python -m benchmarks.plot_step5_closed_loop benchmarks/results/step5_closed_loop
"""
import glob
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

COLORS = {'limit': '#257de0', 'no_limit': '#f47230'}          # categorical slots 1, 2 (fixed order)
LABELS = {'limit': 'with |x2| ≤ 3.5', 'no_limit': 'no state limit'}
INK, MUTED, GRID = '#1f1f1f', '#6b6b6b', '#e6e6e6'


def main(folder):
    with open(os.path.join(folder, 'summary.json')) as fh:
        runs = json.load(fh)['runs']
    n_x0 = len({tuple(r['x0']) for r in runs})
    fig, axes = plt.subplots(3, n_x0, figsize=(4.6 * n_x0, 8.2), sharex='col', squeeze=False)
    for i in range(n_x0):
        for variant in ('no_limit', 'limit'):
            f = os.path.join(folder, f'{variant}_x{i}.npz')
            if not os.path.exists(f):
                continue
            r = np.load(f)
            c = COLORS[variant]
            axes[0, i].plot(r['dense_t'], r['dense_x'][:, 1], color=c, lw=2, label=LABELS[variant])
            t_edges = np.r_[r['t'], r['t'][-1] + r['d0'][-1]]
            axes[1, i].stairs(r['u0'][:, 0], t_edges, color=c, lw=2, baseline=None, label=LABELS[variant])
            axes[2, i].plot(r['t'], r['d0'], 'o', ms=4, color=c, mec='white', mew=0.8, label=LABELS[variant])
        x0 = [r for r in runs if r['variant'] == 'limit'][i]['x0']
        axes[0, i].set_title(f"x0 = ({x0[0]:.2f}, {x0[1]:.2f}, {x0[2]:.2f})", color=INK, fontsize=10)
        for s in (3.5, -3.5):
            axes[0, i].axhline(s, color=MUTED, lw=1, ls='--')
        axes[0, i].text(axes[0, i].get_xlim()[1], 3.5, ' limit ±3.5', va='bottom', ha='right', color=MUTED, fontsize=8)
    for row, lab in enumerate(('x2(t)  (continuous time)', 'input u', 'first-phase length δ0 [s]')):
        axes[row, 0].set_ylabel(lab, color=INK)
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
    fig.suptitle('Closed loop, constrained solver as controller\n(Pannocchia, |u| ≤ 10, sampled terminal ingredients)', color=INK, fontsize=10)
    fig.tight_layout()
    out = os.path.join(folder, 'plots')
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, 'closed_loop.png'), dpi=130)
    print(os.path.join(out, 'closed_loop.png'))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'benchmarks/results/step5_closed_loop')
