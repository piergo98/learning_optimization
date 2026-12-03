"""
Plots for the network-vs-solver benchmark. Reads benchmarks/results/<run>/{summary,per_state}.json.

Usage:
    env -u PYTHONPATH MPLBACKEND=Agg venv/bin/python -m benchmarks.plot_results benchmarks/results/main
"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from src.optimal_control import pannocchia_problem, phase_matrices_numpy

# Default validated categorical palette (dataviz skill, light mode), fixed order, never cycled.
PALETTE = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac']
TEXT, GRID = '#1f1f1f', '#e6e6e6'

plt.rcParams.update({
    'axes.edgecolor': '#bdbdbd', 'axes.labelcolor': TEXT, 'xtick.color': TEXT, 'ytick.color': TEXT,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True,
    'font.size': 10, 'axes.titlesize': 11, 'axes.spines.top': False, 'axes.spines.right': False,
})


def readable(name):
    """Method keys -> plain-language labels."""
    if name.startswith('NN '):
        n = name[3:]
        arch = n.replace('pannocchia_N40_', '').replace('_', ' ').replace('x', '×')
        return f"Network ({arch})"
    return {
        'SS-Exp (LQR)': "Solver: single shooting\n(Paper's warm start)",
        'MS-Exp (LQR)': "Solver: multiple shooting\n(Paper's warm start)",
        'SS-Exp (NN warm start)': "Solver: single shooting\n(warm start from network)",
    }.get(name, name)


def main(run_dir):
    S = json.load(open(os.path.join(run_dir, 'summary.json')))
    rows = json.load(open(os.path.join(run_dir, 'per_state.json')))
    methods = list(S['methods'])
    nets = [m for m in methods if m.startswith('NN ')]
    solvers = [m for m in methods if not m.startswith('NN ')]
    color = {m: PALETTE[i] for i, m in enumerate(nets + solvers)}
    n = len(rows)
    out = os.path.join(run_dir, 'plots'); os.makedirs(out, exist_ok=True)

    # ------------------------------------------------------------------ 1. cost gap per state
    fig, ax = plt.subplots(figsize=(9, 4.8))
    rng = np.random.default_rng(0)
    for k, m in enumerate(nets + solvers):
        g = np.array([100 * (r[m]['J'] - r['J_best_solver']) / r['J_best_solver'] for r in rows])
        if m in solvers:
            g = np.where([r[m]['success'] for r in rows], g, np.nan)
        ok = np.isfinite(g)
        ax.boxplot(g[ok], positions=[k], widths=0.5, showfliers=False,
                   medianprops=dict(color=TEXT, lw=1.5), boxprops=dict(color='#9c9c9c'),
                   whiskerprops=dict(color='#9c9c9c'), capprops=dict(color='#9c9c9c'))
        ax.scatter(k + rng.uniform(-0.18, 0.18, ok.sum()), g[ok], s=22, color=color[m],
                   edgecolor='white', linewidth=0.8, zorder=3)
        ax.text(k, 1.02, f"median {np.median(g[ok]):.3g} %\nconverged {ok.sum()}/{n}", ha='center',
                va='bottom', fontsize=8, color=TEXT, transform=ax.get_xaxis_transform())
    ax.set_yscale('symlog', linthresh=1e-3)
    ax.set_xticks(range(len(nets + solvers)), [readable(m) for m in nets + solvers], fontsize=8)
    ax.set_ylabel('Cost above best solver solution [%]\n(0 = as good as the best solver run)')
    ax.set_title(f'Optimal cost: each dot is one initial state ({n} states)', pad=34)
    fig.tight_layout(); fig.savefig(os.path.join(out, 'cost_gap_per_state.png'), dpi=160); plt.close(fig)

    # ------------------------------------------------------------------ 2. time per state
    entries = []
    for m in nets:
        M = S['methods'][m]
        entries.append((readable(m) + ', CPU, 1 state', M['t_cpu_single_median'], color[m]))
        if M.get('t_gpu_single_median'):
            entries.append((readable(m) + ', GPU, 1 state', M['t_gpu_single_median'], color[m]))
            entries.append((readable(m) + f', GPU, all {n} states at once', M['t_gpu_batch_all'] / n, color[m]))
    for m in solvers:
        M = S['methods'][m]
        lab = readable(m).replace('\n', ' ')
        if m.startswith('SS'):
            entries.append((lab + ', rebuild + solve', M['t_online']['median'], color[m]))
        entries.append((lab + ', solve only', M['t_solve']['median'], color[m]))
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(entries) + 1.2))
    y = np.arange(len(entries))[::-1]
    for yi, (lab, t, c) in zip(y, entries):
        ax.barh(yi, t, color=c, height=0.62)
        txt = f"{1e3 * t:.3g} ms" if t < 1 else f"{t:.3g} s"
        ax.text(t * 1.15, yi, txt, va='center', fontsize=8, color=TEXT)
    ax.set_yticks(y, [e[0] for e in entries], fontsize=8)
    ax.set_xscale('log'); ax.set_xlabel('Median time per initial state [s] (log scale)')
    ax.set_xlim(right=max(e[1] for e in entries) * 8)
    ax.set_title('Online computation time per initial state\n(single CPU thread unless GPU is stated)')
    ax.grid(axis='y', visible=False)
    fig.tight_layout(); fig.savefig(os.path.join(out, 'time_per_state.png'), dpi=160); plt.close(fig)

    # ------------------------------------------------------------------ 3. network gap vs problem size
    ref = 'SS-Exp (LQR)'
    fig, ax = plt.subplots(figsize=(7, 4.4))
    Jref = np.array([r[ref]['J'] for r in rows])
    for m in nets:
        g = 100 * (np.array([r[m]['J'] for r in rows]) - Jref) / Jref
        ax.scatter(Jref, g, s=26, color=color[m], edgecolor='white', lw=0.8, label=readable(m), zorder=3)
    ax.axhline(0, color='#9c9c9c', lw=1, ls='--', label="same cost as the solver")
    ax.set_xlabel("Optimal cost found by the solver (Paper's method)")
    ax.set_ylabel('Network cost above solver [%]')
    ax.set_title('Network vs solver on the same initial state\n(below the dashed line = network is better)')
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(out, 'network_vs_solver_cost.png'), dpi=160); plt.close(fig)

    # ------------------------------------------------------------------ 4. schedule at the Paper's x0
    # Old runs have no 'terminal'/'delta_min' keys: they used the Paper problem.
    prob = pannocchia_problem(40, delta_min=S.get('delta_min', 1e-8), terminal=S.get('terminal', 'care'))
    r0 = rows[0]; x0 = np.array(r0['x0'])
    show = [nets[0], ref]
    fig, axs = plt.subplots(3, 1, figsize=(9, 9), sharex=False)
    for m in show:
        u = np.array(r0[m]['u']).reshape(-1); d = np.array(r0[m]['delta'])
        tk = np.concatenate([[0], np.cumsum(d)])
        lab = readable(m).replace('\n', ' ') + f"  (cost {r0[m]['J']:.5f})"
        axs[0].step(tk, np.append(u, u[-1]), where='post', color=color[m], lw=2, label=lab)
        axs[1].plot(np.arange(1, len(d) + 1), d, 'o-', color=color[m], lw=2, ms=4, label=readable(m).replace('\n', ' '))
        # exact state trajectory on a fine grid
        t_all, x_all, x, t = [], [], x0.copy(), 0.0
        for i in range(prob.N):
            for s in np.linspace(0, d[i], 12, endpoint=False):
                Phi, Gam, *_ = phase_matrices_numpy(prob.A[0], prob.B[0], prob.Q, s)
                t_all.append(t + s); x_all.append(Phi @ x + Gam @ u[i:i + 1])
            Phi, Gam, *_ = phase_matrices_numpy(prob.A[0], prob.B[0], prob.Q, d[i])
            x, t = Phi @ x + Gam @ u[i:i + 1], t + d[i]
        x_all = np.array(x_all)
        for j, ls in enumerate(['-', '--', ':']):
            axs[2].plot(t_all, x_all[:, j], color=color[m], ls=ls, lw=1.8,
                        label=f"{readable(m).splitlines()[0]}, x{j + 1}")
    axs[0].set_ylabel('input u'); axs[0].set_xlabel('time [s]'); axs[0].legend(fontsize=8, frameon=False)
    axs[1].set_ylabel('duration of interval [s]'); axs[1].set_xlabel('interval number')
    axs[1].legend(fontsize=8, frameon=False)
    axs[2].set_ylabel('states'); axs[2].set_xlabel('time [s]'); axs[2].legend(fontsize=7, ncol=2, frameon=False)
    fig.suptitle(f"Paper's initial state x0 = {np.round(x0, 3).tolist()}: network vs solver")
    fig.tight_layout(); fig.savefig(os.path.join(out, 'paper_x0_schedule.png'), dpi=160); plt.close(fig)
    # ------------------------------------------------------------------ 5. all methods, open-loop simulation
    gaps = [100 * (r[nets[0]]['J'] - r['J_best_solver']) / r['J_best_solver'] for r in rows]
    worst = int(np.argmax(gaps))
    for idx, fname in ((0, 'all_methods_paper_x0.png'), (worst, 'all_methods_worst_network_state.png')):
        plot_all_methods(rows[idx], nets + solvers, color, prob, os.path.join(out, fname),
                         'Paper\'s initial state' if idx == 0 else 'state where the best network is worst')
    print('Plots written to', out)


def simulate(prob, u, d, x0, pts=12):
    """Exact open-loop state trajectory of a schedule on a fine time grid."""
    t_all, x_all, x, t = [], [], np.asarray(x0, float), 0.0
    for i in range(prob.N):
        for s in np.linspace(0, d[i], pts, endpoint=False):
            Phi, Gam, *_ = phase_matrices_numpy(prob.A[0], prob.B[0], prob.Q, s)
            t_all.append(t + s); x_all.append(Phi @ x + Gam @ u[i:i + 1])
        Phi, Gam, *_ = phase_matrices_numpy(prob.A[0], prob.B[0], prob.Q, d[i])
        x, t = Phi @ x + Gam @ u[i:i + 1], t + d[i]
    t_all.append(t); x_all.append(x)
    return np.array(t_all), np.array(x_all)


def plot_all_methods(r, methods, color, prob, path, what):
    x0 = np.array(r['x0'])
    fig, axs = plt.subplots(5, 1, figsize=(10, 14))
    Jb = r['J_best_solver']
    for m in methods:
        if m in r and not r[m].get('success', True):
            continue
        u = np.array(r[m]['u']).reshape(-1); d = np.array(r[m]['delta'])
        tk = np.concatenate([[0], np.cumsum(d)])
        lab = readable(m).replace('\n', ' ') + f"   cost {r[m]['J']:.5f} (+{100 * (r[m]['J'] - Jb) / Jb:.3f} %)"
        axs[0].step(tk, np.append(u, u[-1]), where='post', color=color[m], lw=1.6, label=lab)
        axs[1].plot(tk[1:], np.arange(1, len(d) + 1), 'o', color=color[m], ms=3.5)
        t, xs = simulate(prob, u, d, x0)
        for j in range(3):
            axs[2 + j].plot(t, xs[:, j], color=color[m], lw=1.6)
    axs[0].set_ylabel('input u')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, frameon=False, loc='upper center', bbox_to_anchor=(0.5, 0.955), ncol=2)
    axs[1].set_ylabel('interval number'); axs[1].set_title('Sampling instants (end of each interval)', fontsize=9)
    for j in range(3):
        axs[2 + j].set_ylabel(f'state x{j + 1}')
    for ax in axs:
        ax.set_xlabel('time [s]'); ax.set_xlim(0, prob.T)
    fig.suptitle(f"Open-loop simulation of each method's optimal schedule\n{what}: x0 = {np.round(x0, 3).tolist()}"
                 "  (non-converged solver runs omitted)", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(path, dpi=150); plt.close(fig)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'benchmarks/results/main')
