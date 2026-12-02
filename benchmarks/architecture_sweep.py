"""
Network-size study: how depth, width and activation affect cost gap and evaluation time.

Trains one network per configuration with src.training.train_pannocchia (analytic gradient, same settings as
the main benchmark), then scores it on the SAME test states as benchmarks/results/main, reusing the solver
costs stored there (no solver runs needed). Results: benchmarks/results/arch_sweep/{results.csv, plots/}.

Planned in decisions.md ("Network-size study"); NOT launched yet. Usage:
    # quick pass (~1-2 h on the RTX 4070): 2 depths x 3 widths x 2 activations x 1 seed
    env -u PYTHONPATH venv/bin/python -m benchmarks.architecture_sweep --preset quick
    # full grid (~4-6 h): 4 depths x 4 widths x 3 activations, then 3 seeds for the best 4
    env -u PYTHONPATH venv/bin/python -m benchmarks.architecture_sweep --preset full
Resumable: configurations whose checkpoint already exists in models/sweep/ are not retrained.
"""
import argparse
import csv
import itertools
import json
import os
import time

import numpy as np
import torch

from src.optimal_control import cost_numpy, pannocchia_problem
from src.training import load_trained, train_pannocchia

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
PRESETS = {
    'quick': dict(depths=[2, 3], widths=[64, 128, 256], activations=['relu', 'tanh'], seeds=[0]),
    'full': dict(depths=[1, 2, 3, 4], widths=[32, 64, 128, 256], activations=['relu', 'tanh', 'elu'], seeds=[0]),
}


def evaluate(path, rows, prob):
    net, meta = load_trained(path, 'cpu')
    x0s = np.array([r['x0'] for r in rows])
    with torch.no_grad():
        u, d = net.policy(torch.tensor(x0s, dtype=torch.float32))
    J = np.array([cost_numpy(prob, u[i].numpy(), d[i].numpy(), x0s[i]) for i in range(len(rows))])
    Jb = np.array([r['J_best_solver'] for r in rows])
    gap = 100 * (J - Jb) / Jb
    torch.set_num_threads(1)
    x = torch.tensor(x0s[:1], dtype=torch.float32)
    with torch.no_grad():
        for _ in range(10):
            net.policy(x)
        ts = []
        for _ in range(100):
            t0 = time.perf_counter(); net.policy(x); ts.append(time.perf_counter() - t0)
    return dict(params=int(sum(p.numel() for p in net.parameters())), gap_mean=gap.mean(),
                gap_median=float(np.median(gap)), gap_p90=float(np.percentile(gap, 90)), gap_max=gap.max(),
                J_paper_x0=J[0], t_cpu_ms=1e3 * float(np.median(ts)), train_time_s=meta.get('train_time_s'),
                best_val_loss=meta.get('best_val_loss'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preset', choices=list(PRESETS), default='quick')
    ap.add_argument('--epochs', type=int, default=300)
    ap.add_argument('--reference', default=os.path.join(ROOT, 'benchmarks', 'results', 'main', 'per_state.json'))
    ap.add_argument('--top-k-seeds', type=int, default=4, help='re-train the best k configs with 2 more seeds')
    a = ap.parse_args()
    cfg = PRESETS[a.preset]
    rows = json.load(open(a.reference))
    prob = pannocchia_problem(40)
    out = os.path.join(ROOT, 'benchmarks', 'results', 'arch_sweep'); os.makedirs(out, exist_ok=True)
    mdir = os.path.join(ROOT, 'models', 'sweep'); os.makedirs(mdir, exist_ok=True)

    def run(depth, width, act, seed):
        tag = f"sweep/pannocchia_N40_{act}_{'x'.join([str(width)] * depth)}_s{seed}"
        path = os.path.join(ROOT, 'models', tag + '.pt')
        if not os.path.exists(path):
            train_pannocchia(hidden=[width] * depth, activation=act, n_epochs=a.epochs, seed=seed, tag=tag)
        res = evaluate(path, rows, prob)
        res.update(depth=depth, width=width, activation=act, seed=seed, model=path)
        print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in res.items()}, flush=True)
        return res

    results = [run(d, w, act, s) for d, w, act, s in
               itertools.product(cfg['depths'], cfg['widths'], cfg['activations'], cfg['seeds'])]
    best = sorted(results, key=lambda r: r['gap_mean'])[:a.top_k_seeds]
    for r in best:
        for s in (1, 2):
            results.append(run(r['depth'], r['width'], r['activation'], s))

    keys = ['depth', 'width', 'activation', 'seed', 'params', 'gap_mean', 'gap_median', 'gap_p90', 'gap_max',
            'J_paper_x0', 't_cpu_ms', 'train_time_s', 'best_val_loss', 'model']
    with open(os.path.join(out, 'results.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader()
        for r in results:
            w.writerow({k: r[k] for k in keys})
    plot(results, os.path.join(out, 'plots'))


def plot(results, out):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    os.makedirs(out, exist_ok=True)
    palette = {'relu': '#257de0', 'tanh': '#f47230', 'elu': '#00b894', 'sigmoid': '#f2a600'}
    markers = {1: 'v', 2: 'o', 3: 's', 4: 'D'}
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
    for r in results:
        kw = dict(color=palette[r['activation']], marker=markers[r['depth']], s=40, edgecolor='white', lw=0.8)
        axs[0].scatter(r['params'], r['gap_mean'], **kw)
        axs[1].scatter(r['t_cpu_ms'], r['gap_mean'], **kw)
    for ax, xl in zip(axs, ['number of network parameters', 'evaluation time, 1 state, 1 CPU thread [ms]']):
        ax.set_xscale('log'); ax.set_xlabel(xl); ax.set_ylabel('mean cost above best solver [%]')
        ax.grid(alpha=.4)
    handles = [plt.Line2D([], [], color=c, marker='o', ls='', label=a) for a, c in palette.items()
               if any(r['activation'] == a for r in results)]
    handles += [plt.Line2D([], [], color='#666', marker=m, ls='', label=f'{d} hidden layer(s)')
                for d, m in markers.items() if any(r['depth'] == d for r in results)]
    axs[1].legend(handles=handles, fontsize=8, frameon=False)
    fig.suptitle('Network-size study (each point = one trained network)')
    fig.tight_layout(); fig.savefig(os.path.join(out, 'gap_vs_size_and_time.png'), dpi=160); plt.close(fig)


if __name__ == '__main__':
    main()
