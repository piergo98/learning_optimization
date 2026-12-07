"""Summary of benchmarks/step5_optimum.py --test-range runs: open-loop cost of each network and of the solver from
the uniform grid relative to the best known optimum (multi-start, not certified global), validity, and which start
gave the best result. Optionally a histogram plot.

    env -u PYTHONPATH MPLBACKEND=Agg venv/bin/python -m benchmarks.step5_optimum_summary benchmarks/results/step5_eval_rev
"""
import glob
import json
import os
import sys
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np

COLORS = ['#2a9d6e', '#257de0', '#9b59d0', '#c9a227', '#f47230']
INK, MUTED, GRID = '#1f1f1f', '#6b6b6b', '#e6e6e6'


def main(folder):
    files = sorted(glob.glob(os.path.join(folder, 'optimum_test_*.npz')))
    data = [dict(np.load(f, allow_pickle=True)) for f in files]
    D = {k: np.concatenate([d[k] if np.ndim(d[k]) else [d[k]] for d in data]) for k in data[0]}
    best = D['best_J']
    nets = sorted({k[4:-2] for k in D if k.startswith('net_') and k.endswith('_J')})
    out = dict(n=int(len(best)), best_from=dict(Counter(str(s).split(' ')[-1] if 'network' in str(s) else
                                                        str(s).split(' ')[0] for s in D['best_name'])))
    series = {}
    for name in ['uniform'] + nets:
        J = D['uniform_J'] if name == 'uniform' else D[f'net_{name}_J']
        g = (J - best) / best
        valid = np.ones(len(g), bool) if name == 'uniform' else D[f'net_{name}_valid'].astype(bool)
        series[name] = g
        q = np.nanquantile(g, [0.5, 0.9, 0.99])
        out[name] = dict(valid=int(valid.sum()), mean=float(np.nanmean(g)), median=float(q[0]), p90=float(q[1]),
                         p99=float(q[2]), max=float(np.nanmax(g)), share_within_1pct=float(np.mean(g <= 0.01)))
    print(json.dumps(out, indent=1))
    with open(os.path.join(folder, 'optimum_summary.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    labels = {'uniform': 'solver from uniform grid'}
    fig, ax = plt.subplots(figsize=(7.5, 4))
    order = [n for n in ['s5_proj_rev01', 'uniform', 's5_gauge', 's5_pen', 's5_proj'] if n in series]
    bins = np.linspace(0, max(0.12, np.nanquantile(np.concatenate([series[n] for n in order]), 0.98)), 41) * 100
    for k, name in enumerate(order[:4]):
        ax.hist(np.clip(series[name] * 100, bins[0], bins[-1]), bins=bins, histtype='step', lw=2, color=COLORS[k],
                label=f"{labels.get(name, 'network ' + name)} (median {np.nanmedian(series[name]) * 100:.2f} %)")
    ax.set_xlabel('open-loop cost above best known optimum [%]', color=INK)
    ax.set_ylabel('number of test states', color=INK)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title(f'{len(best)} test states (last bin includes larger values)', color=INK, fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.join(folder, 'plots'), exist_ok=True)
    fig.savefig(os.path.join(folder, 'plots', 'gap_to_best_known.png'), dpi=130)


if __name__ == '__main__':
    main(sys.argv[1])
