"""Figures of the final validation (report, Sec. "Validation"). Colours: Okabe-Ito (colour-blind safe).

    env -u PYTHONPATH MPLBACKEND=Agg venv/bin/python -m benchmarks.plot_final [--stat] [--closed]
Output: benchmarks/results/final_eval/plots/*.png
"""
import argparse
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np

OUT = 'benchmarks/results/final_eval/plots'
COL = dict(solver='#000000', uniform='#E69F00', net_rule='#0072B2', net_alone='#009E73')
LAB = dict(solver='online solver (optimized sampling)', uniform='fixed sampling (0.25 s)',
           net_rule='network + acceptance rule', net_alone='network alone')
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.alpha': 0.25, 'lines.linewidth': 1.4})


def stat():
    P = [dict(np.load(f)) for f in sorted(glob.glob('benchmarks/results/step5_stat/part*.npz'))]
    am = np.concatenate([p['alpha_min'] for p in P])
    tr = np.concatenate([p['t_reach'] for p in P])
    am = am[np.isfinite(am)]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    am = np.minimum(am, 1.02)                      # ratios above 1.02 shown in the last bin
    bins = np.linspace(0.6, 1.02, 85)
    ax[0].hist(am, bins=bins, color='#0072B2', edgecolor='white', linewidth=0.3)
    ax[0].set_yscale('log')
    for a, ls in ((0.5, ':'), (0.95, '--'), (1.0, '-')):
        if a >= bins[0]:
            ax[0].axvline(a, color='#555555', ls=ls, lw=1)
    ax[0].text(0.948, ax[0].get_ylim()[1] * 0.5, 'a = 0.95', ha='right', va='top', fontsize=8)
    ax[0].set_xlabel(r'smallest ratio $(W_k-W_{k+1})/\ell_k$ along the trajectory')
    ax[0].set_ylabel('trajectories (of 15 000)')
    ax[1].hist(tr, bins=50, color='#009E73', edgecolor='white', linewidth=0.3)
    ax[1].set_xlabel(r'time to reach $x^\top E x\leq 10^{-4}$ [s]')
    ax[1].set_ylabel('trajectories')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'stat.png'), dpi=200)


def load_runs(c):
    R, T = [], {}
    for fn in sorted(glob.glob(f'benchmarks/results/final_eval/{c}_part*.json')):
        R += json.load(open(fn))['runs']
        T.update(dict(np.load(fn.replace(f'{c}_part', f'traj_{c}_part').replace('.json', '.npz'))))
    return {r['index']: r for r in R}, T


def closed(states):
    data = {c: load_runs(c) for c in COL}
    fig, ax = plt.subplots(3, len(states), figsize=(7.2, 5.6), sharex=True, squeeze=False)
    for j, i in enumerate(states):
        for c in COL:
            R, T = data[c]
            if i not in R:
                continue
            t, x, u, d0 = T[f'{i}_t'], T[f'{i}_x'], T[f'{i}_u'], T[f'{i}_d0']
            m = t <= 3.0
            ax[0, j].plot(t[m], x[m, 1], color=COL[c], label=LAB[c])
            ts = np.r_[u[:, 0], u[-1, 1]]
            us = np.r_[u[:, 2], u[-1, 2]]
            mm = ts <= 3.0
            ax[1, j].step(ts[mm], us[mm], where='post', color=COL[c])
            ax[2, j].plot(u[:, 0][u[:, 0] <= 3.0], d0[u[:, 0] <= 3.0], '.', ms=3, color=COL[c])
        ax[0, j].axhline(3.5, color='#888888', ls='--', lw=1)
        ax[0, j].axhline(-3.5, color='#888888', ls='--', lw=1)
        ax[0, j].set_title(r'$x_0=(%.2f,\ %.2f,\ %.2f)$' % tuple(data['solver'][0][i]['x0']), fontsize=9)
        ax[2, j].set_yscale('log')
        ax[2, j].set_xlabel('t [s]')
    ax[0, 0].set_ylabel(r'$x_2$')
    ax[1, 0].set_ylabel(r'$u$')
    ax[2, 0].set_ylabel('applied phase length [s]')
    ax[0, 0].legend(loc='lower right', fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'closed_loop.png'), dpi=200)

    # realized cost relative to the solver, and compute time per sampling instant
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    Rs = data['solver'][0]
    for k, c in enumerate(('uniform', 'net_rule', 'net_alone')):
        R = data[c][0]
        rel = np.array([100 * (R[i]['realized'] / Rs[i]['realized'] - 1) for i in sorted(R) if i in Rs])
        ax[0].plot(k + 0.12 * np.random.default_rng(k).standard_normal(len(rel)), rel, 'o', ms=3, alpha=0.7,
                   color=COL[c])
    ax[0].axhline(0, color='#000000', lw=1)
    ax[0].set_xticks([0, 1, 2], ['fixed\nsampling', 'network +\nrule', 'network\nalone'])
    ax[0].set_ylabel('realized cost vs online solver [%]')
    for k, c in enumerate(COL):
        tc = np.concatenate([data[c][1][key][1:] for key in data[c][1] if key.endswith('_tc')])
        ax[1].boxplot([1e3 * tc], positions=[k], widths=0.5, whis=(1, 99), showfliers=False,
                      medianprops=dict(color=COL[c]), boxprops=dict(color=COL[c]),
                      whiskerprops=dict(color=COL[c]), capprops=dict(color=COL[c]))
    ax[1].axhline(10, color='#888888', ls='--', lw=1)
    ax[1].text(3.4, 11, r'$\delta_{\min}=10$ ms', ha='right', fontsize=8)
    ax[1].set_yscale('log')
    ax[1].set_xticks(range(4), ['online\nsolver', 'fixed\nsampling', 'network +\nrule', 'network\nalone'])
    ax[1].set_ylabel('time per sampling instant [ms]')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'cost_time.png'), dpi=200)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stat', action='store_true')
    ap.add_argument('--closed', type=int, nargs='*', default=None, help='indices of the states to plot')
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.stat:
        stat()
    if a.closed is not None:
        closed(a.closed)
