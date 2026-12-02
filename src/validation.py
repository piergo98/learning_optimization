"""
Validation of a trained SwiLinNN against the Paper's model-based solver (OCSLC + IPOPT) at given initial states.

All schedules are decoded with the same feasible decoder used in training (SwiLinNN.policy) and scored with
the exact Paper cost (optimal_control.cost_numpy).

Usage:
    env -u PYTHONPATH venv/bin/python -m src.validation --model models/<name>.pt [--x0 1.344 -4.585 5.647]
"""
from __future__ import annotations

import argparse
import os
from typing import Dict, Optional

import numpy as np
import torch

from src.optimal_control import cost_numpy, rollout_numpy, phase_matrices_numpy
from src.training import SwiLinNN, load_trained


class ModelValidator:
    def __init__(self, model: SwiLinNN, device: Optional[str] = None):
        self.model = model.eval()
        self.prob = model.problem
        self.device = device or next(model.parameters()).device

    def predict(self, x0):
        """Feasible NN schedule for one x0: u (N, m), delta (N,) as numpy."""
        with torch.no_grad():
            u, d = self.model.policy(torch.as_tensor(np.asarray(x0), dtype=torch.float32,
                                                     device=self.device).reshape(1, -1))
        return u[0].cpu().numpy(), d[0].cpu().numpy()

    def validate_on_cost_function(self, x0, shooting: str = 'ss') -> Dict:
        """NN cost vs OCSLC (Paper code: exp propagation, LQR warm start) at x0."""
        from src.ocslc_baseline import OCSLCSolver
        u, d = self.predict(x0)
        J_nn = cost_numpy(self.prob, u, d, x0)
        ref = OCSLCSolver(self.prob, shooting=shooting).solve(x0)
        return dict(J_nn=J_nn, J_ocslc=ref['J'], ocslc_status=ref['status'], ocslc_time=ref['t_online'],
                    rel_gap=(J_nn - ref['J']) / ref['J'], u_ocslc=ref['u'], delta_ocslc=ref['delta'],
                    u_nn=u, delta_nn=d)

    def check_constraints(self, x0, verbose: bool = True) -> Dict:
        p = self.prob
        u, d = self.predict(x0)
        xs = rollout_numpy(p, u, d, x0)
        res = dict(
            u_min=float(u.min()), u_max=float(u.max()),
            u_ok=bool(np.all(u >= p.u_lb - 1e-12) and np.all(u <= p.u_ub + 1e-12)),
            delta_min=float(d.min()), delta_max=float(d.max()),
            delta_ok=bool(np.all(d >= p.delta_min - 1e-12) and np.all(d <= p.delta_max + 1e-12)),
            sum_delta=float(d.sum()), sum_ok=bool(abs(d.sum() - p.T) < 1e-8),
            state_ok=bool(p.state_lb is None or (np.all(xs >= p.state_lb) and np.all(xs <= p.state_ub))),
        )
        res['all_ok'] = res['u_ok'] and res['delta_ok'] and res['sum_ok'] and res['state_ok']
        if verbose:
            print(f"u in [{res['u_min']:.4f}, {res['u_max']:.4f}] (bounds {p.u_lb}, {p.u_ub}): {res['u_ok']}")
            print(f"delta in [{res['delta_min']:.2e}, {res['delta_max']:.4f}] (box [{p.delta_min}, {p.delta_max}]): "
                  f"{res['delta_ok']}")
            print(f"sum delta = {res['sum_delta']:.12f} (T = {p.T}): {res['sum_ok']}")
            print(f"state box at phase boundaries: {res['state_ok']}")
        return res

    def dense_trajectory(self, u, d, x0, pts_per_phase: int = 20):
        """Exact state trajectory on a fine grid (piecewise-constant u)."""
        p = self.prob
        t_all, x_all = [], []
        x, t = np.asarray(x0, float), 0.0
        for i in range(p.N):
            k = p.mode(i)
            for s in np.linspace(0, d[i], pts_per_phase, endpoint=False):
                Phi, Gam, *_ = phase_matrices_numpy(p.A[k], p.B[k], p.Q, s)
                t_all.append(t + s); x_all.append(Phi @ x + Gam @ u[i])
            Phi, Gam, *_ = phase_matrices_numpy(p.A[k], p.B[k], p.Q, d[i])
            x, t = Phi @ x + Gam @ u[i], t + d[i]
        t_all.append(t); x_all.append(x)
        return np.array(t_all), np.array(x_all)

    def plot_comparison(self, x0, result: Dict, save_path: Optional[str] = None, show: bool = False):
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(3, 1, figsize=(9, 9))
        for lab, u, d, c in (('NN', result['u_nn'], result['delta_nn'], 'C0'),
                             ('OCSLC', result['u_ocslc'], result['delta_ocslc'], 'C1')):
            tk = np.concatenate([[0], np.cumsum(d)])
            ax[0].step(tk, np.append(u[:, 0], u[-1, 0]), where='post', color=c,
                       label=f"{lab}  J={cost_numpy(self.prob, u, d, x0):.5f}")
            ax[1].plot(np.arange(len(d)), d, 'o-', color=c, ms=3, label=lab)
            t, xs = self.dense_trajectory(u, d, x0)
            for j in range(xs.shape[1]):
                ax[2].plot(t, xs[:, j], color=c, ls=['-', '--', ':'][j % 3], label=f"{lab} x{j + 1}")
        ax[0].set_ylabel('u'); ax[0].legend(); ax[0].grid(alpha=.3)
        ax[1].set_ylabel('phase duration δ_i'); ax[1].set_xlabel('phase i'); ax[1].legend(); ax[1].grid(alpha=.3)
        ax[2].set_ylabel('x'); ax[2].set_xlabel('t [s]'); ax[2].legend(ncol=2, fontsize=8); ax[2].grid(alpha=.3)
        fig.suptitle(f"x0 = {np.round(x0, 3)}")
        fig.tight_layout()
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            fig.savefig(save_path, dpi=150)
            print(f"Plot saved to {save_path}")
        if show:
            plt.show()
        plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, help='checkpoint saved by src.training (needs the .json next to it)')
    ap.add_argument('--x0', type=float, nargs='+', default=None, help="default: the Paper's x0")
    a = ap.parse_args()
    net, meta = load_trained(a.model, 'cpu')
    v = ModelValidator(net)
    x0 = np.array(a.x0) if a.x0 else net.problem.x0_ref
    print("=" * 60 + "\nCONSTRAINTS\n" + "=" * 60)
    v.check_constraints(x0)
    print("=" * 60 + "\nCOST vs OCSLC (SS-Exp, Paper code)\n" + "=" * 60)
    r = v.validate_on_cost_function(x0)
    print(f"J_NN = {r['J_nn']:.6f}   J_OCSLC = {r['J_ocslc']:.6f} ({r['ocslc_status']}, {r['ocslc_time']:.2f} s)")
    print(f"relative gap = {100 * r['rel_gap']:.3f} %")
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    v.plot_comparison(x0, r, save_path=os.path.join(root, 'images', 'validation_' + os.path.splitext(
        os.path.basename(a.model))[0] + '.png'))
