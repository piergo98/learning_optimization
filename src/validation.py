"""Validation of the actual decoded policy and its configured OCP constraints."""
from typing import Callable, Optional
import numpy as np
import torch
import matplotlib.pyplot as plt
from .training import evaluate_cost_functional_batch


class ModelValidator:
    def __init__(self, model, device: Optional[str] = None):
        self.model = model.to(device or next(model.parameters()).device)
        self.device = next(model.parameters()).device
        self.n_inputs = model.sys.n_inputs
        self.n_phases = model.n_phases

    def load_data(self, filename):
        from data.data_loader import load_data
        data = load_data(filename)
        if int(np.asarray(data['n_phases']).squeeze()) != self.n_phases or data['n_inputs'] != self.n_inputs:
            raise ValueError("Reference data dimensions do not match the model")
        self.controls_gt = torch.as_tensor(data['controls']).reshape(self.n_inputs, self.n_phases)
        self.phases_duration_gt = torch.as_tensor(data['phases_duration']).reshape(self.n_phases)

    def _predict(self, x0):
        parameter = next(self.model.parameters())
        x = torch.as_tensor(x0, dtype=parameter.dtype, device=parameter.device).reshape(-1, self.model.sys.n_states)
        with torch.no_grad():
            u, d = self.model.policy(x)
        return x, u, d

    def validate_on_data(self, x0, criterion: Callable):
        _, u, d = self._predict(x0)
        target_u = self.controls_gt.T.to(u).unsqueeze(0).expand_as(u)
        target_d = self.phases_duration_gt.to(d).unsqueeze(0).expand_as(d)
        return (criterion(u, target_u) + criterion(d, target_d)).item()

    def validate_on_cost_function(self, x0):
        """Return (reference-data OCSLC cost, predicted policy Torch cost).

        This legacy pair compares two different plans, so it is not an
        implementation-equivalence test or a certified optimality gap.
        """
        from ocslc.switched_linear import SwiLin as Original
        swi = self.model.sys
        x, u, d = self._predict(x0)
        if len(x) != 1:
            raise ValueError("Expected one initial state")
        original = Original(swi.n_phases, swi.n_states, swi.n_inputs,
                            swi.time_horizon, auto=swi.auto, propagation='exp', plot='none')
        original.load_model({'A': [a.cpu().numpy() for a in swi.A[:swi.n_modes]],
                             'B': [b.cpu().numpy() for b in swi.B[:swi.n_modes]]})
        Q, R, E = (v.cpu().numpy() for v in (swi.Q, swi.R, swi.E_term))
        initial = x[0].cpu().numpy()
        original.precompute_matrices(initial, Q, R, E)
        cost = original.cost_function(R, initial)
        controls = self.controls_gt.T.cpu().numpy()
        durations = self.phases_duration_gt.cpu().numpy()
        args = ([] if swi.auto else list(controls)) + list(durations)
        return float(cost(*args)), float(evaluate_cost_functional_batch(swi, u, d, x)[0])

    def check_constraints(self, x0, u_min=None, u_max=None, verbose=True):
        _, u, d = self._predict(x0)
        lo = self.model.control_bounds[0] if u_min is None else u_min
        hi = self.model.control_bounds[1] if u_max is None else u_max
        u_lower = torch.as_tensor(lo).to(u)
        u_upper = torch.as_tensor(hi).to(u)
        control_violation = max(float((u_lower-u).clamp_min(0).max()) if u.numel() else 0.,
                                float((u-u_upper).clamp_min(0).max()) if u.numel() else 0.)
        d_lo, d_hi = self.model.duration_bounds
        duration_violation = max(float((d_lo-d).clamp_min(0).max()), float((d-d_hi).clamp_min(0).max()))
        sum_error = (d.sum(-1)-self.model.time_horizon).abs()
        finite = bool(torch.isfinite(u).all() and torch.isfinite(d).all())
        tolerance = max(1e-8, 10*torch.finfo(d.dtype).eps*self.model.time_horizon)
        result = {
            'controls_in_bounds': control_violation <= tolerance and finite,
            'durations_in_bounds': duration_violation <= tolerance and finite,
            'sum_constraint': bool((sum_error <= tolerance).all()) and finite,
            'control_max_violation': control_violation,
            'duration_max_violation': duration_violation,
            'duration_sum_error': float(sum_error.max()),
            'duration_sum': d.sum(-1).cpu().tolist(),
            'time_horizon': self.model.time_horizon,
            'checked_constraints': 'control bounds, duration bounds and duration sum; no state constraints',
        }
        result['all_constraints_satisfied'] = all(result[k] for k in ('controls_in_bounds','durations_in_bounds','sum_constraint'))
        if verbose:
            print(result)
        return result

    def plot_network_output(self, x0, save_path=None, show_ground_truth=True):
        _, u, d = self._predict(x0)
        if len(u) != 1:
            raise ValueError("Plot requires one initial state")
        fig, axes = plt.subplots(2, 1, squeeze=False)
        axes[0, 0].plot(u[0].cpu().numpy(), label='NN')
        axes[1, 0].plot(d[0].cpu().numpy(), label='NN')
        if show_ground_truth and hasattr(self, 'controls_gt'):
            axes[0, 0].plot(self.controls_gt.T.numpy(), linestyle='--', label='Reference')
            axes[1, 0].plot(self.phases_duration_gt.numpy(), linestyle='--', label='Reference')
        axes[0, 0].set_ylabel('Control')
        axes[1, 0].set_ylabel('Duration')
        for ax in axes[:, 0]:
            ax.legend()
        if save_path:
            fig.savefig(save_path)
        else:
            plt.show()
        plt.close(fig)

    def plot_piecewise_constant_control(self, x0, save_path=None, show_ground_truth=True):
        _, u, d = self._predict(x0)
        if len(u) != 1:
            raise ValueError("Plot requires one initial state")
        fig, ax = plt.subplots()
        t = np.r_[0., d[0].cpu().numpy().cumsum()]
        values = u[0].cpu().numpy()
        for k in range(self.n_inputs):
            ax.stairs(values[:, k], t, label=f'NN u{k}')
            if show_ground_truth and hasattr(self, 'controls_gt'):
                ax.stairs(self.controls_gt[k].numpy(), np.r_[0., self.phases_duration_gt.numpy().cumsum()], label=f'Reference u{k}', linestyle='--')
        ax.legend()
        ax.set_xlabel('Time')
        ax.set_ylabel('Control')
        if save_path:
            fig.savefig(save_path)
        else:
            plt.show()
        plt.close(fig)
