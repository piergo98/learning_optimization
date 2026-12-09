"""Extra results of the final validation (report, Sec. "Validation"), from stored runs only (no new simulation):

  1. closed loop vs open-loop optimum: realized closed-loop cost of the four controllers of benchmarks/final_eval.py
     (60 states) relative to the best known open-loop optimum J*(x0) (benchmarks/step5_optimum.py, same horizon
     T = 10 s, same terminal weight E). Rigorous lower bound for ANY controller on the same cost (any input, any
     sampling, with or without constraints): 1/2 x0'P_inf x0, because E >= P_inf (certified, src/certify.py):
     the cost over [0, T] with terminal weight P_inf is at least its unconstrained minimum 1/2 x0'P_inf x0
     (P_inf is a fixed point of the Riccati equation).
  2. phases: the 40 durations of the network's first plan vs the best known optimum (first 100 test states), and
     the phase lengths applied in closed loop.

    env -u PYTHONPATH MPLBACKEND=Agg venv/bin/python -m benchmarks.final_extra
Output: benchmarks/results/final_eval/extra.json, plots/{cl_vs_opt,cl_vs_opt_cost,phases,phase_examples}.png
"""

import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg as sl

from benchmarks.plot_final import COL, LAB, load_runs
from src.optimal_control import cost_numpy

OUT = 'benchmarks/results/final_eval'
PLOTS = os.path.join(OUT, 'plots')
NET = 'net_s5_proj_rev01'
COL_OPT, COL_NETPLAN = '#CC79A7', '#56B4E9'
SHORT = dict(
    solver='online solver',
    uniform='fixed sampling',
    net_rule='network + rule',
    net_alone='network alone',
)


def problem():
    from benchmarks.step5_eval import load

    return load('models/s5_proj_rev01.pt')[0].problem


def load_opt():
    Z = {}
    for fn in sorted(glob.glob(os.path.join(OUT, 'optimum', 'optimum_test_*.npz'))):
        z = dict(np.load(fn))
        a = int(os.path.basename(fn).split('_')[2])
        for j in range(len(z['best_J'])):
            Z[a + j] = {k: v[j] for k, v in z.items()}
    return Z


def plan_traj(p, x0, u, d, n=20):
    Zm = np.zeros((p.n + p.m, p.n + p.m))
    Zm[: p.n, : p.n], Zm[: p.n, p.n :] = p.A[0], p.B[0]
    x, t, tt, xx = np.asarray(x0, float), 0.0, [0.0], [np.asarray(x0, float)]
    for uk, dk in zip(u, d):
        uk = np.asarray(uk).reshape(-1)
        for s in range(1, n + 1):
            M = sl.expm(Zm * dk * s / n)
            tt.append(t + dk * s / n)
            xx.append(M[: p.n, : p.n] @ x + M[: p.n, p.n :] @ uk)
        x, t = xx[-1], t + dk
    return np.array(tt), np.array(xx)


def numbers(p, O, data):
    P = sl.solve_continuous_are(p.A[0], p.B[0], p.Q, p.R)
    res = {}
    idx = sorted(data['solver'][0])
    Js = np.array([O[i]['best_J'] for i in idx])
    lb = np.array([0.5 * O[i]['x0'] @ P @ O[i]['x0'] for i in idx])
    res['lower_bound_vs_Jstar'] = dict(
        median=float(np.median(lb / Js - 1)),
        min=float(np.min(lb / Js - 1)),
        max=float(np.max(lb / Js - 1)),
    )
    LB = dict(zip(idx, lb))
    q = lambda r: dict(
        median=float(np.median(r)),
        p90=float(np.quantile(r, 0.9)),
        max=float(r.max()),
        min=float(r.min()),
    )
    res['above_lower_bound'] = dict(
        best_known=q(np.array([O[i]['best_J'] / LB[i] - 1 for i in idx])),
        network_first_plan=q(np.array([O[i][f'{NET}_J'] / LB[i] - 1 for i in idx])),
        **{
            f'closed_loop_{c}': q(np.array([data[c][0][i]['realized'] / LB[i] - 1 for i in idx]))
            for c in COL
        },
    )
    # where the bound is loose: the states where the state limit is active
    gap = np.array([O[i]['best_J'] / LB[i] - 1 for i in idx])
    act = np.array([data['solver'][0][i]['max_abs_x2'] > 3.45 for i in idx])
    res['lower_bound_gap_by_activity'] = dict(
        n_limit_near_active=int(act.sum()),
        gap_median_active=float(np.median(gap[act])) if act.any() else None,
        gap_median_inactive=float(np.median(gap[~act])),
        gap_max_inactive=float(gap[~act].max()),
    )
    for c in COL:
        R = data[c][0]
        rel = np.array([R[i]['realized'] / O[i]['best_J'] - 1 for i in idx])
        res[f'closed_loop_{c}_vs_Jstar'] = dict(
            median=float(np.median(rel)),
            p10=float(np.quantile(rel, 0.1)),
            p90=float(np.quantile(rel, 0.9)),
            min=float(rel.min()),
            max=float(rel.max()),
            share_below=float(np.mean(rel < 0)),
        )
    # network closed loop vs its own first-plan cost W0 (decrease => realized <= W0 for the rule scheme)
    R = data['net_rule'][0]
    res['net_rule_realized_vs_W0'] = dict(
        median=float(np.median([R[i]['realized'] / R[i]['W0'] - 1 for i in idx])),
        max=float(np.max([R[i]['realized'] / R[i]['W0'] - 1 for i in idx])),
    )
    # phases of the first plan (100 states)
    ids = sorted(O)
    dmin, dmax = p.delta_min, p.T / 10
    Dn = np.array([O[i][f'{NET}_delta'] for i in ids])
    Do = np.array([O[i]['best_delta'] for i in ids])
    Un = np.array([O[i][f'{NET}_u'][:, 0] for i in ids])
    Uo = np.array([O[i]['best_u'][:, 0] for i in ids])
    sw = lambda D: np.cumsum(D, axis=1)[:, :-1]
    res['phases'] = dict(
        n_states=len(ids),
        at_dmin_net=dict(
            median=float(np.median(np.sum(Dn <= dmin + 1e-6, 1))),
            max=int(np.max(np.sum(Dn <= dmin + 1e-6, 1))),
        ),
        at_dmin_opt=dict(
            median=float(np.median(np.sum(Do <= dmin + 1e-6, 1))),
            max=int(np.max(np.sum(Do <= dmin + 1e-6, 1))),
        ),
        at_cap_net=dict(
            median=float(np.median(np.sum(Dn >= dmax - 1e-6, 1))),
            max=int(np.max(np.sum(Dn >= dmax - 1e-6, 1))),
        ),
        at_cap_opt=dict(
            median=float(np.median(np.sum(Do >= dmax - 1e-6, 1))),
            max=int(np.max(np.sum(Do >= dmax - 1e-6, 1))),
        ),
        shorter_than_0p1_net=float(np.median(np.sum(Dn < 0.1, 1))),
        shorter_than_0p1_opt=float(np.median(np.sum(Do < 0.1, 1))),
        first_phase_net=dict(
            median=float(np.median(Dn[:, 0])), min=float(Dn[:, 0].min()), max=float(Dn[:, 0].max())
        ),
        first_phase_opt=dict(
            median=float(np.median(Do[:, 0])), min=float(Do[:, 0].min()), max=float(Do[:, 0].max())
        ),
        time_to_10_phases_net=float(np.median(np.cumsum(Dn, 1)[:, 9])),
        time_to_10_phases_opt=float(np.median(np.cumsum(Do, 1)[:, 9])),
        time_to_20_phases_net=float(np.median(np.cumsum(Dn, 1)[:, 19])),
        time_to_20_phases_opt=float(np.median(np.cumsum(Do, 1)[:, 19])),
        switch_time_diff_max_per_state=dict(
            median=float(np.median(np.abs(sw(Dn) - sw(Do)).max(1))),
            max=float(np.abs(sw(Dn) - sw(Do)).max()),
        ),
        switch_time_diff_first2s=float(
            np.median(
                [np.abs(sw(Dn)[k] - sw(Do)[k])[sw(Do)[k] <= 2].max() for k in range(len(ids))]
            )
        ),
        saturated_inputs_net=float(np.median(np.sum(np.abs(Un) >= 10 - 1e-6, 1))),
        saturated_inputs_opt=float(np.median(np.sum(np.abs(Uo) >= 10 - 1e-6, 1))),
    )
    # applied phase lengths in closed loop
    for c in COL:
        d = np.concatenate([v for k, v in data[c][1].items() if k.endswith('_d0')])
        res['phases'][f'closed_loop_applied_{c}'] = dict(
            median=float(np.median(d)),
            p10=float(np.quantile(d, 0.1)),
            p90=float(np.quantile(d, 0.9)),
            min=float(d.min()),
            share_at_dmin=float(np.mean(d <= dmin + 1e-6)),
        )
    return res


def fig_cl_vs_opt(p, O, data, states, t_end=4.0):
    fig, ax = plt.subplots(3, len(states), figsize=(7.2, 5.8), sharex=True, squeeze=False)
    for j, i in enumerate(states):
        o = O[i]
        for key, col, lab, ls in (
            ('best', COL_OPT, 'best known open-loop optimum', '-'),
            (NET, COL_NETPLAN, 'network: first plan (open loop)', ':'),
        ):
            u, d = o[f'{key}_u'], o[f'{key}_delta']
            tt, xx = plan_traj(p, o['x0'], u, d)
            m = tt <= t_end
            ax[0, j].plot(tt[m], xx[m, 1], color=col, ls=ls, label=lab)
            ts = np.r_[0, np.cumsum(d)]
            mm = ts <= t_end
            ax[1, j].step(ts[mm], np.r_[u[:, 0], u[-1, 0]][mm], where='post', color=col, ls=ls)
            ax[2, j].plot(
                ts[:-1][ts[:-1] <= t_end],
                d[ts[:-1] <= t_end],
                'o' if key == 'best' else 'x',
                ms=3.5,
                color=col,
                mfc='none' if key == 'best' else None,
            )
        for c in ('net_rule', 'solver'):
            R, T = data[c]
            t, x, u, d0 = T[f'{i}_t'], T[f'{i}_x'], T[f'{i}_u'], T[f'{i}_d0']
            m = t <= t_end
            ax[0, j].plot(t[m], x[m, 1], color=COL[c], lw=1.0, label=LAB[c] + ' (closed loop)')
            ts = np.r_[u[:, 0], u[-1, 1]]
            us = np.r_[u[:, 2], u[-1, 2]]
            mm = ts <= t_end
            ax[1, j].step(ts[mm], us[mm], where='post', color=COL[c], lw=1.0)
            ax[2, j].plot(u[:, 0][u[:, 0] <= t_end], d0[u[:, 0] <= t_end], '.', ms=2, color=COL[c])
        for s in (3.5, -3.5):
            ax[0, j].axhline(s, color='#888888', ls='--', lw=1)
        ax[0, j].set_title(r'$x_0=(%.2f,\ %.2f,\ %.2f)$' % tuple(o['x0']), fontsize=9)
        ax[2, j].set_yscale('log')
        ax[2, j].set_xlabel('t [s]')
    ax[0, 0].set_ylabel(r'$x_2$')
    ax[1, 0].set_ylabel(r'$u$')
    ax[2, 0].set_ylabel('phase length [s]')
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=2, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(PLOTS, 'cl_vs_opt.png'), dpi=200)


def fig_cost(p, O, data):
    """Cost above the rigorous lower bound 1/2 x0'P_inf x0 (every value is >= 0 by the bound)."""
    P = sl.solve_continuous_are(p.A[0], p.B[0], p.Q, p.R)
    idx = sorted(data['solver'][0])
    lb = {i: 0.5 * O[i]['x0'] @ P @ O[i]['x0'] for i in idx}
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    cols = [
        ('best', COL_OPT, 'best known\nopen-loop\noptimum', 's'),
        (NET, COL_NETPLAN, 'network\nfirst plan\n(open loop)', 'x'),
    ]
    for k, (key, col, _, mk) in enumerate(cols):
        rel = np.array([100 * (O[i][f'{key}_J'] / lb[i] - 1) for i in idx])
        ax.plot(
            k + 0.1 * np.random.default_rng(k + 7).standard_normal(len(rel)),
            rel,
            mk,
            ms=3.5,
            alpha=0.8,
            color=col,
            mfc='none' if mk == 's' else None,
        )
    for k, c in enumerate(COL):
        R = data[c][0]
        rel = np.array([100 * (R[i]['realized'] / lb[i] - 1) for i in idx])
        ax.plot(
            k + 2 + 0.1 * np.random.default_rng(k).standard_normal(len(rel)),
            rel,
            'o',
            ms=3,
            alpha=0.7,
            color=COL[c],
        )
    ax.axvline(1.5, color='#888888', lw=0.8)
    ax.text(0.5, 40, 'open loop', ha='center', fontsize=8)
    ax.text(3.5, 40, 'closed loop (realized over 10 s)', ha='center', fontsize=8)
    ax.set_xticks(
        range(6),
        [c[2] for c in cols]
        + ['online\nsolver', 'fixed\nsampling', 'network +\nrule', 'network\nalone'],
    )
    ax.set_yscale('symlog', linthresh=0.1, linscale=0.6)
    ax.set_ylim(0, 70)
    ax.set_yticks([0, 0.05, 0.1, 1, 10])
    ax.set_yticklabels(['0', '0.05', '0.1', '1', '10'])
    ax.set_ylabel(r'cost above $\frac{1}{2}x_0^\top P_\infty x_0$ [%]')
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, 'cl_vs_opt_cost.png'), dpi=200)


def fig_phases(p, O, data):
    ids = sorted(O)
    Dn = np.array([O[i][f'{NET}_delta'] for i in ids])
    Do = np.array([O[i]['best_delta'] for i in ids])
    Du = np.array([O[i]['uniform_delta'] for i in ids])
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.7))
    k = np.arange(1, p.N + 1)
    for D, col, lab, mk in (
        (Do, COL_OPT, 'best known optimum', 'o'),
        (Dn, COL_NETPLAN, 'network', 'x'),
    ):
        ax[0].fill_between(
            k, np.quantile(D, 0.1, 0), np.quantile(D, 0.9, 0), color=col, alpha=0.2, lw=0
        )
        ax[0].plot(
            k,
            np.median(D, 0),
            marker=mk,
            ms=3,
            color=col,
            label=lab,
            mfc='none' if mk == 'o' else None,
        )
    ax[0].plot(
        k, np.median(Du, 0), color='#000000', lw=0.9, label='solver from uniform grid (local)'
    )
    ax[0].axhline(p.T / p.N, color=COL['uniform'], lw=1.2, label='uniform grid (0.25 s)')
    for y in (p.delta_min, p.T / 10):
        ax[0].axhline(y, color='#888888', ls='--', lw=0.8)
    ax[0].set_yscale('log')
    ax[0].set_xlabel('phase index i')
    ax[0].set_ylabel(r'duration $\delta_i$ [s]')
    ax[0].legend(fontsize=6.5, frameon=False, loc='upper left')
    # length of the phase in progress at time t: the two schedules compared at the same time, not by
    # phase index (a phase inserted early shifts every later index)
    tg = np.geomspace(1e-3, p.T * 0.999, 1500)

    def local(D):
        k = np.array([np.searchsorted(np.cumsum(d), tg, side='right') for d in D])
        return np.take_along_axis(D, np.minimum(k, p.N - 1), 1)

    for D, col, lab in ((Do, COL_OPT, 'best known optimum'), (Dn, COL_NETPLAN, 'network')):
        L = local(D)
        ax[1].fill_between(
            tg, np.quantile(L, 0.1, 0), np.quantile(L, 0.9, 0), color=col, alpha=0.2, lw=0
        )
        ax[1].plot(tg, np.median(L, 0), color=col, lw=1.2, label=lab)
    pw = os.path.join(OUT, 'phases_why.json')  # from benchmarks/final_phases_why.py, if run
    if os.path.exists(pw):
        with open(pw) as fh:
            ax[1].axvline(json.load(fh)['t99_opt']['median'], color='#888888', ls=':', lw=0.8)
    ax[1].set_xscale('log')
    ax[1].set_yscale('log')
    ax[1].set_xlabel('time t [s]')
    ax[1].set_ylabel('length of the phase at t [s]')
    ax[1].legend(fontsize=6.5, frameon=False, loc='upper left')
    # applied phase lengths in closed loop
    bins = np.logspace(np.log10(0.009), np.log10(1.05), 40)
    for c in COL:
        d = np.concatenate([v for kk, v in data[c][1].items() if kk.endswith('_d0')])
        ax[2].hist(
            d,
            bins=bins,
            histtype='step',
            color=COL[c],
            density=False,
            lw=1.2,
            weights=np.full(len(d), 1.0 / len(data[c][0])),
            label=SHORT[c],
        )
    ax[2].legend(fontsize=6.5, frameon=False, loc='upper right')
    ax[2].set_xscale('log')
    ax[2].set_xlabel('applied phase length [s]')
    ax[2].set_ylabel('phases per run')
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, 'phases.png'), dpi=200)


def fig_phase_examples(p, O, states):
    fig, ax = plt.subplots(2, len(states), figsize=(7.2, 3.6), sharex=True, squeeze=False)
    for j, i in enumerate(states):
        o = O[i]
        for k, (key, col, lab) in enumerate(
            (('best', COL_OPT, 'best known optimum'), (NET, COL_NETPLAN, 'network (first plan)'))
        ):
            d, u = o[f'{key}_delta'], o[f'{key}_u'][:, 0]
            ts = np.r_[0, np.cumsum(d)]
            ax[k, j].bar(
                ts[:-1], u, width=d, align='edge', color=col, edgecolor='white', linewidth=0.3
            )
            ax[k, j].set_ylim(-10.5, 10.5)
            ax[k, j].set_xscale('symlog', linthresh=0.5, linscale=1.5)
            ax[k, j].set_xlim(0, 10)
            ax[k, j].set_xticks([0, 0.25, 0.5, 1, 2, 5, 10])
            ax[k, j].set_xticklabels(['0', '0.25', '0.5', '1', '2', '5', '10'])
            if j == 0:
                ax[k, j].set_ylabel(lab + '\n' + r'$u_i$ (bar width $=\delta_i$)', fontsize=7)
        ax[0, j].set_title(r'$x_0=(%.2f,\ %.2f,\ %.2f)$' % tuple(o['x0']), fontsize=8)
        ax[1, j].set_xlabel('t [s] (linear to 0.5 s, then log)')
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, 'phase_examples.png'), dpi=200)


def main():
    plt.rcParams.update({'font.size': 8})
    os.makedirs(PLOTS, exist_ok=True)
    p = problem()
    O = load_opt()
    data = {c: load_runs(c) for c in COL}
    for i in O:  # the stored plans must reproduce their stored costs
        assert abs(
            cost_numpy(p, O[i]['best_u'], O[i]['best_delta'], O[i]['x0']) - O[i]['best_J']
        ) < 1e-8 * max(1, O[i]['best_J'])
    res = numbers(p, O, data)
    with open(os.path.join(OUT, 'extra.json'), 'w') as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))
    fig_cl_vs_opt(p, O, data, [4, 20], t_end=2.0)
    fig_cost(p, O, data)
    fig_phases(p, O, data)
    fig_phase_examples(p, O, [4, 20, 0])


if __name__ == '__main__':
    main()
