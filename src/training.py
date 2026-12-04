"""
Neural Network Training with Custom Optimizers

This module provides utilities for training neural networks using the custom
optimizers (SGD, Adam, RMSProp) with PyTorch implementations.

Features:
- Simple feedforward neural network implementation
- Support for custom gradient-based optimizers
- Training utilities and helper functions
- Integration with PyTorch for GPU acceleration
"""
import numpy as np
import os, subprocess, sys
import scipy.io
from scipy.linalg import solve_continuous_are
import time
from typing import Optional, Callable, Tuple, Dict, List
import warnings
import json

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.nn.utils import parametrize
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    warnings.warn("PyTorch not available. GPU training will not be available.")
    
from src.switched_linear_torch import SwiLin
from src.optimal_control import (
    CLQRProblem, CLQRTorch, pannocchia_problem, clqr_cost, decode_schedule,
)


# ============================================================================
# Weight Constraints
# ============================================================================

class NonNegative(nn.Module):
    """
    Parametrization to enforce non-negative weights.
    
    This can be registered on any parameter to ensure it stays non-negative
    during training. Uses exponential mapping to enforce positivity while
    maintaining differentiability.
    """
    def forward(self, X):
        """Apply non-negative constraint using exponential."""
        return torch.abs(X)  # Alternative: torch.exp(X) or F.relu(X)
    
    def right_inverse(self, X):
        """Initialize from non-negative values."""
        return X  # For abs(), identity works. For exp(), use torch.log(X)


# ============================================================================
# PyTorch Implementation
# ============================================================================

if TORCH_AVAILABLE:
    from torch.utils.tensorboard import SummaryWriter
    
    class SwiLinNN(nn.Module):
        """
        Simple feedforward neural network using PyTorch to solve a switched linear optimal control problem.
        
        This implementation is compatible with PyTorch GPU optimizers.
        
        Parameters
        ----------
        layer_sizes : list of int
            Number of units in each layer.
        n_phases : int, optional
            Number of phases in the switched linear system. Default is 80.
        activation : str
            Activation function: 'relu', 'tanh', 'sigmoid'.
        output_activation : str
            Output layer activation: 'softmax', 'sigmoid', 'linear'.
        nonnegative_weights : list of int, optional
            Indices of layers whose weights should be constrained to be non-negative.
            For example, [0, 2] will constrain the first and third layers.
            If None, no constraints are applied.
        """
        
        def __init__(
            self,
            layer_sizes: List[int],
            n_phases: int = 40,
            activation: str = 'relu',
            output_activation: str = 'linear',
            nonnegative_weights: Optional[List[int]] = None,
            problem: Optional[CLQRProblem] = None,
            zero_u_at_origin: bool = False,
            lipschitz_gamma: Optional[float] = None,
            decoder: str = 'tanh',
        ):
            super(SwiLinNN, self).__init__()
            
            # OCP solved by the network (default: Paper Sec. V-C, Pannocchia's system)
            self.problem = problem if problem is not None else pannocchia_problem(n_phases)
            self.n_phases = self.problem.N
            if layer_sizes[-1] != self.problem.N * (self.problem.m + 1):
                raise ValueError(f"Last layer must have N*(m+1) = {self.problem.N * (self.problem.m + 1)} outputs")
            self.ocp = CLQRTorch(self.problem)
            # Legacy SwiLin object (used by the simulator for A, B)
            self.sys = self.switched_problem(self.n_phases)
            
            self.layer_sizes = layer_sizes
            self.activation = activation
            self.output_activation = output_activation
            # If True, the input logits are f(x) - f(0): with a symmetric input box, u(0) = tanh(0) = 0 exactly,
            # so the plan at the origin is u = 0 (an equilibrium). Duration logits are left free.
            self.zero_u_at_origin = zero_u_at_origin
            self.decoder = decoder
            if zero_u_at_origin and not np.allclose(self.problem.u_lb, -self.problem.u_ub):
                raise ValueError("zero_u_at_origin needs a symmetric input box")

            # Build layers. With lipschitz_gamma the network is a sandwich MLP (src/lipschitz.py) with
            # ||out(x_a) - out(x_b)||_2 <= gamma ||(x_a - x_b) / s||_2, s = half-widths of problem.x0_box.
            self.lipschitz_gamma = lipschitz_gamma
            self.layers = nn.ModuleList()
            self.lip = None
            if lipschitz_gamma is not None:
                from src.lipschitz import LipschitzMLP
                if activation not in ('tanh', 'relu'):
                    raise ValueError("Lipschitz network needs an activation slope-restricted in [0, 1]")
                lo, hi = self.problem.x0_box
                self.lip = LipschitzMLP(layer_sizes[0], layer_sizes[1:-1], layer_sizes[-1], lipschitz_gamma,
                                        torch.as_tensor((hi - lo) / 2, dtype=torch.float32), activation)
            else:
                for i in range(len(layer_sizes) - 1):
                    self.layers.append(nn.Linear(layer_sizes[i], layer_sizes[i + 1]))
            
            # Apply non-negative weight constraints to specified layers
            if nonnegative_weights is not None:
                for layer_idx in nonnegative_weights:
                    if layer_idx < 0 or layer_idx >= len(self.layers):
                        raise ValueError(f"Invalid layer index {layer_idx}. Must be in [0, {len(self.layers)-1}]")
                    parametrize.register_parametrization(
                        self.layers[layer_idx],
                        "weight",
                        NonNegative()
                    )
                
        def switched_problem(self, n_phases: int):
            """Define switched linear problem."""
            model = {'A': list(self.problem.A), 'B': list(self.problem.B)}


            n_states = model['A'][0].shape[0]
            n_inputs = model['B'][0].shape[1]

            self.time_horizon = self.problem.T
            
            swi_lin = SwiLin(
                n_phases, 
                n_states,
                n_inputs,
                self.time_horizon, 
                auto=False, 
            )
            
            # Load model
            swi_lin.load_model(model)

            swi_lin.load_weights(self.problem.Q, self.problem.R, self.problem.E)
            
            # Store the cost function (now returns a callable)
            # self.cost_func = swi_lin.cost_function(R, sym_x0=True)
            # self.R = R
            
            return swi_lin
        
        def forward(self, x):
            """Forward pass. Returns (output, activations); see zero_u_at_origin."""
            out, acts = self._forward_raw(x)
            if self.zero_u_at_origin:
                out0, _ = self._forward_raw(torch.zeros(1, x.shape[-1], dtype=x.dtype, device=x.device))
                nu = self.problem.N * self.problem.m
                out = torch.cat([out[..., :nu] - out0[..., :nu], out[..., nu:]], dim=-1)
            return out, acts

        def _forward_raw(self, x):
            if self.lip is not None:
                return self.lip(x), []
            acts = []
            for i, layer in enumerate(self.layers):
                x = layer(x)
                acts.append(x)
                
                if i < len(self.layers) - 1:
                    # Hidden layers
                    if self.activation == 'relu':
                        x = F.relu(x)
                        acts.append(x)
                    elif self.activation == 'tanh':
                        x = torch.tanh(x)
                        acts.append(x)
                    elif self.activation == 'sigmoid':
                        x = torch.sigmoid(x)
                        acts.append(x)
                    elif self.activation == 'elu':
                        x = torch.nn.ELU()(x)
                        acts.append(x)
                else:
                    # Output layer
                    if self.output_activation == 'softmax':
                        x = F.softmax(x, dim=-1)
                    elif self.output_activation == 'sigmoid':
                        x = torch.sigmoid(x)
                    elif self.output_activation == 'linear':
                        pass  # No activation
            
            return x, acts
        
        def decode(self, output: torch.Tensor):
            """Raw network output -> feasible (u (B,N,m), delta (B,N)), float64. See optimal_control.decode_schedule."""
            return decode_schedule(output, self.problem, kind=self.decoder)

        def policy(self, x0: torch.Tensor):
            """x0 (B,n) -> (u, delta) feasible schedule."""
            out, _ = self(x0.to(next(self.parameters()).dtype))
            return self.decode(out)

        def get_flat_params(self):
            """Get flattened network parameters."""
            params = []
            for param in self.parameters():
                params.append(param.data.view(-1))
            return torch.cat(params)
        
        def set_flat_params(self, flat_params):
            """Set network parameters from flattened vector."""
            idx = 0
            for param in self.parameters():
                numel = param.numel()
                param.data = flat_params[idx:idx + numel].view(param.shape)
                idx += numel

        def save(self, path: str) -> None:
            """Save the network parameters (state_dict) to `path`.

            Args:
                path: filesystem path where to save the state_dict (e.g. 'model.pt').
            """
            # Ensure parent directory exists
            os.makedirs(os.path.dirname(path), exist_ok=True)
            torch.save(self.state_dict(), path)
    
    def evaluate_cost_functional(swi: SwiLin, u_all: torch.Tensor, delta_all: torch.Tensor, x0: torch.Tensor) -> torch.Tensor:
        """
        Pure functional evaluation of the LQR-style cost.
        Args:
        swi: SwiLin instance (used only for A,B,Q,R and helper functions)
        u_all: tensor shape (n_phases, n_inputs)
        delta_all: tensor shape (n_phases,) or (n_phases,1)
        x0: tensor shape (n_states,) or (n_states,1)
        Returns:
        J: scalar tensor (dtype/device consistent with inputs)
        """
        device = u_all.device if torch.is_tensor(u_all) else swi.device
        dtype = u_all.dtype if torch.is_tensor(u_all) else swi.dtype

        n_ph = swi.n_phases
        n_x = swi.n_states
        n_u = swi.n_inputs

        # ensure shapes
        u_all = u_all.to(device=device, dtype=dtype)
        delta_all = delta_all.view(n_ph).to(device=device, dtype=dtype)
        x = x0.to(device=device, dtype=dtype).reshape(n_x, 1)  # column

        # Local container for Ei, phi_f_i, Li, Mi, Ri, Hi if needed
        Es = []
        phi_fs = []
        Lis = []
        Mis = []
        Ris = []

        for i in range(n_ph):
            u_i = u_all[i].reshape(-1) if n_u > 0 else None
            delta_i = delta_all[i]

            # mat_exp_prop returns different tuples depending on auto; adapt:
            out = swi.mat_exp_prop(i, u_i, delta_i)
            # for 'exp' non-autonomous our implementation returns (Ei, phi_f_i, Hi, Li, Mi, Ri)
            if not swi.auto:
                Ei, phi_f_i, Hi, Li, Mi, Ri = out
                # phi_f_i returned as column vector (n_x x 1) in the file; ensure shape
                phi_f_i = phi_f_i.reshape(n_x, 1)
            else:
                Ei, Li = out
                phi_f_i = torch.zeros((n_x, 1), device=device, dtype=dtype)
                Mi = torch.zeros((n_x, n_u), device=device, dtype=dtype) if n_u > 0 else None
                Ri = torch.zeros((n_u, n_u), device=device, dtype=dtype) if n_u > 0 else None

            Es.append(Ei)
            phi_fs.append(phi_f_i)
            Lis.append(Li)
            Mis.append(Mi)
            Ris.append(Ri)

        # Backward pass to compute S_0 (local, no mutation):
        # Terminal cost augmentation
        Eterm = swi.E_term.to(device=device, dtype=dtype)
        S_prev = torch.block_diag(Eterm, torch.zeros(1, 1, device=device, dtype=dtype))  # S_N = E_hat

        for i in range(n_ph - 1, -1, -1):
            Ei = Es[i]
            phi_f_i = phi_fs[i]
            Li = Lis[i]
            Mi = Mis[i]
            Ri = Ris[i]

            # build S_int like in _S_matrix_exp
            S_int = torch.zeros((n_x + 1, n_x + 1), device=device, dtype=dtype)
            S_int[:n_x, :n_x] = Li
            if n_u > 0:
                ui_col = u_all[i].reshape(-1, 1)
                Mi_ui = Mi @ ui_col
                S_int[:n_x, n_x:] = Mi_ui
                S_int[n_x:, :n_x] = Mi_ui.T
                S_int[n_x:, n_x:] = ui_col.T @ Ri @ ui_col

            # transition matrix phi (n_x+1 x n_x+1)
            phi_i = swi.transition_matrix(Ei, phi_f_i)

            S_curr = S_int + (phi_i.T @ S_prev @ phi_i)
            S_prev = S_curr

        S0 = S_prev  # S at time 0

        # Forward propagate states locally (to compute state-dependent term)
        x_curr = x
        for i in range(n_ph):
            Ei = Es[i]
            phi_f_i = phi_fs[i]
            if n_u > 0:
                ui_col = u_all[i].reshape(-1, 1)
                x_next = Ei @ x_curr + (phi_f_i)  # phi_f_i already includes multiplication by u in mat_exp_prop
            else:
                x_next = Ei @ x_curr
            x_curr = x_next

        x0_aug = torch.cat([x.reshape(-1, 1), torch.ones(1, 1, device=device, dtype=dtype)], dim=0)

        # Control cost G
        if n_u > 0:
            # per-phase u^T R u * delta
            G_terms = []
            Rmat = swi.R.to(device=device, dtype=dtype)
            for i in range(n_ph):
                ui = u_all[i].reshape(-1, 1)
                G_terms.append(0.5 * (ui.T @ Rmat @ ui) * delta_all[i])
            G0 = sum(G_terms)
        else:
            G0 = torch.tensor(0.0, device=device, dtype=dtype)

        J = 0.5 * (x0_aug.T @ S0 @ x0_aug) + G0
        # Return scalar tensor
        return J.squeeze()
    
    def evaluate_cost_functional_batch(
        swi: SwiLin,
        u_all_batch: torch.Tensor,
        delta_all_batch: torch.Tensor,
        x0_batch: torch.Tensor,
    ) -> torch.Tensor:
        """
        Vectorized evaluation of the LQR-style cost over a batch.

        Args:
            swi: SwiLin instance (used for model matrices and helpers)
            u_all_batch: tensor shape (B, n_phases, n_inputs)
            delta_all_batch: tensor shape (B, n_phases)
            x0_batch: tensor shape (B, n_states)

        Returns:
            J_batch: tensor shape (B,) with per-sample costs
        """
        device = u_all_batch.device if torch.is_tensor(u_all_batch) else swi.device
        dtype = u_all_batch.dtype if torch.is_tensor(u_all_batch) else swi.dtype

        B = u_all_batch.shape[0]
        n_ph = swi.n_phases
        n_x = swi.n_states
        n_u = swi.n_inputs

        # Ensure tensors on correct device/dtype
        u_all_batch = u_all_batch.to(device=device, dtype=dtype)
        delta_all_batch = delta_all_batch.to(device=device, dtype=dtype).view(B, n_ph)
        x0_batch = x0_batch.to(device=device, dtype=dtype).view(B, n_x)

        # Containers per phase (each element will be batch-shaped)
        Es = [None] * n_ph
        phi_fs = [None] * n_ph
        Lis = [None] * n_ph
        Mis = [None] * n_ph
        Ris = [None] * n_ph

        # Useful constants
        Q = swi.Q.to(dtype=dtype, device=device)
        R = swi.R.to(dtype=dtype, device=device) if n_u > 0 else None
        Eterm = swi.E_term.to(dtype=dtype, device=device)

        # For each phase compute batched matrices
        for i in range(n_ph):
            A = swi.A[i].to(dtype=dtype, device=device)
            Bmat = swi.B[i].to(dtype=dtype, device=device) if n_u > 0 else None

            # Build big C matrix once (same across batch) as in _mat_exp_prop_exp
            if not swi.auto:
                m = n_u
                Mdim = 3 * n_x + m
                C_base = torch.zeros((Mdim, Mdim), dtype=dtype, device=device)
                C_base[:n_x, :n_x] = -A.T
                C_base[:n_x, n_x:2*n_x] = torch.eye(n_x, dtype=dtype, device=device)
                C_base[n_x:2*n_x, n_x:2*n_x] = -A.T
                C_base[n_x:2*n_x, 2*n_x:3*n_x] = Q
                C_base[2*n_x:3*n_x, 2*n_x:3*n_x] = A
                C_base[2*n_x:3*n_x, 3*n_x:] = Bmat

                # Create batch of C scaled by delta
                deltas_i = delta_all_batch[:, i].view(B, 1, 1)
                C_batch = C_base.unsqueeze(0) * deltas_i

                # Batched matrix exponential
                exp_C = torch.linalg.matrix_exp(C_batch)

                # Extract pieces
                F3 = exp_C[:, 2*n_x:3*n_x, 2*n_x:3*n_x]  # (B, n_x, n_x)
                G2 = exp_C[:, n_x:2*n_x, 2*n_x:3*n_x]  # (B, n_x, n_x)
                G3 = exp_C[:, 2*n_x:3*n_x, 3*n_x:]      # (B, n_x, m)
                H2 = exp_C[:, n_x:2*n_x, 3*n_x:]       # (B, n_x, m)
                K1 = exp_C[:, :n_x, 3*n_x:]            # (B, n_x, m)

                Ei_batch = F3
                Li_batch = torch.matmul(F3.transpose(-1, -2), G2)

                # phi_f_i = phi_f_i_ @ ui for each sample
                ui_batch = u_all_batch[:, i, :].view(B, n_u, 1) if n_u > 0 else None
                if n_u > 0:
                    phi_f_i_ = G3  # (B, n_x, m)
                    # phi_f: (B, n_x, 1)
                    phi_f_batch = torch.matmul(phi_f_i_, ui_batch)

                    # Mi = F3.T @ H2 -> (B, n_x, m)
                    Mi_batch = torch.matmul(F3.transpose(-1, -2), H2)

                    # Ri: temp = B.T @ F3.T @ K1  -> (B, m, m)
                    # compute F3.T @ K1 -> (B, n_x, m)
                    tmp = torch.matmul(F3.transpose(-1, -2), K1)
                    # Bmat.T (m,n_x) @ tmp (B, n_x, m) -> (B, m, m)
                    temp = torch.matmul(Bmat.T.unsqueeze(0), tmp)
                    Ri_batch = temp + temp.transpose(-1, -2)
                else:
                    phi_f_batch = torch.zeros((B, n_x, 1), device=device, dtype=dtype)
                    Mi_batch = torch.zeros((B, n_x, 0), device=device, dtype=dtype)
                    Ri_batch = torch.zeros((B, 0, 0), device=device, dtype=dtype)

                Es[i] = Ei_batch
                phi_fs[i] = phi_f_batch
                Lis[i] = Li_batch
                Mis[i] = Mi_batch
                Ris[i] = Ri_batch
            else:
                # Autonomous case: simpler (Ei depends only on delta)
                deltas_i = delta_all_batch[:, i].view(B, 1, 1)
                Ei_batch = torch.linalg.matrix_exp(A.unsqueeze(0) * deltas_i)
                Li_batch = torch.zeros((B, n_x, n_x), device=device, dtype=dtype)
                Es[i] = Ei_batch
                phi_fs[i] = torch.zeros((B, n_x, 1), device=device, dtype=dtype)
                Lis[i] = Li_batch
                Mis[i] = torch.zeros((B, n_x, 0), device=device, dtype=dtype)
                Ris[i] = torch.zeros((B, 0, 0), device=device, dtype=dtype)

        # Backward recursion to compute S0 per sample
        # Initialize S_prev as (B, n_x+1, n_x+1)
        E_aug = torch.zeros((n_x+1, n_x+1), device=device, dtype=dtype)
        E_aug[:n_x, :n_x] = Eterm
        S_prev = E_aug.unsqueeze(0).expand(B, n_x+1, n_x+1).clone()  # Paper Prop. 1: S_N = E_hat

        for i in range(n_ph-1, -1, -1):
            Ei_b = Es[i]
            phi_f_b = phi_fs[i]
            Li_b = Lis[i]
            Mi_b = Mis[i]
            Ri_b = Ris[i]

            # Build S_int batch
            S_int = torch.zeros((B, n_x+1, n_x+1), device=device, dtype=dtype)
            S_int[:, :n_x, :n_x] = Li_b

            if n_u > 0:
                ui_col = u_all_batch[:, i, :].view(B, n_u, 1)
                # Mi_b: (B, n_x, n_u) -> Mi_ui: (B, n_x, 1)
                Mi_ui = torch.matmul(Mi_b, ui_col)
                S_int[:, :n_x, n_x:] = Mi_ui
                S_int[:, n_x:, :n_x] = Mi_ui.transpose(-1, -2)
                # scalar term: ui^T Ri ui -> (B,1,1)
                tmp = torch.matmul(Ri_b, ui_col)  # (B, n_u, 1)
                uiRiui = torch.matmul(ui_col.transpose(-1, -2), tmp)  # (B,1,1)
                S_int[:, n_x:, n_x:] = uiRiui

            # Build phi batch (B, n_x+1, n_x+1)
            phi = torch.zeros((B, n_x+1, n_x+1), device=device, dtype=dtype)
            phi[:, :n_x, :n_x] = Ei_b
            phi[:, :n_x, n_x:n_x+1] = phi_f_b
            phi[:, -1, -1] = 1.0

            # Paper Prop. 1: S_j = T_j + Phi' S_{j+1} Phi  (T_j = S_int; a previous extra 0.5 here was a bug)
            S_curr = S_int + torch.matmul(phi.transpose(-1, -2), torch.matmul(S_prev, phi))
            S_prev = S_curr

        S0_batch = S_prev

        # # Forward propagate states for each sample
        # x_curr = x0_batch.view(B, n_x, 1)
        # for i in range(n_ph):
        #     Ei_b = Es[i]
        #     phi_f_b = phi_fs[i]
        #     if n_u > 0:
        #         # Ei_b: (B,n_x,n_x), x_curr: (B,n_x,1) -> (B,n_x,1)
        #         x_next = torch.matmul(Ei_b, x_curr) + phi_f_b
        #     else:
        #         x_next = torch.matmul(Ei_b, x_curr)
        #     x_curr = x_next

        # Augment x0 for bilinear form
        x0_aug = torch.cat([x0_batch.view(B, n_x, 1), torch.ones((B, 1, 1), device=device, dtype=dtype)], dim=1)

        # Compute quadratic term: 0.5 * x0_aug^T * S0 * x0_aug -> (B,1,1)
        quad = torch.matmul(x0_aug.transpose(-1, -2), torch.matmul(S0_batch, x0_aug)).squeeze(-1).squeeze(-1)

        # Compute G per sample
        if n_u > 0:
            # u_all_batch: (B, n_ph, n_u)
            per_phase_terms = []
            for i in range(n_ph):
                u_b = u_all_batch[:, i, :]  # (B, n_u)
                # (B, n_u) @ (n_u,n_u) -> (B, n_u)
                uR = torch.matmul(u_b, R)
                per = (uR * u_b).sum(dim=1)  # (B,)
                per_phase_terms.append(0.5 * per * delta_all_batch[:, i])

            G0 = torch.stack(per_phase_terms, dim=1).sum(dim=1)  # (B,)
        else:
            G0 = torch.zeros(B, device=device, dtype=dtype)

        J_batch = 0.5 * quad + G0
        return J_batch
    
    def problem_from_swilin(swi: SwiLin) -> CLQRProblem:
        """Build a CLQRProblem from a legacy SwiLin object (no bounds: they are not used for cost/gradient)."""
        to_np = lambda t: t.detach().cpu().double().numpy() if torch.is_tensor(t) else np.asarray(t, float)
        K = swi.n_modes
        return CLQRProblem(
            A=[to_np(swi.A[k]) for k in range(K)], B=[to_np(swi.B[k]) for k in range(K)],
            Q=to_np(swi.Q), R=to_np(swi.R), E=to_np(swi.E_term), T=swi.time_horizon, N=swi.n_phases,
            u_lb=-np.inf, u_ub=np.inf, delta_min=0.0, delta_max=np.inf,
        )

    def evaluate_gradient_batch(
        swi: SwiLin,
        u_all_batch: torch.Tensor,
        delta_all_batch: torch.Tensor,
        x0_batch: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Analytic gradient of the Paper cost w.r.t. controls and phase durations (discrete adjoint,
        equivalent to Theorem 2 of the Paper). Replaces a previous placeholder implementation that was wrong.

        Returns grad_u (B, N, m) and grad_delta (B, N) in float64.
        """
        ocp = CLQRTorch(problem_from_swilin(swi))
        _, gu, gd = ocp.cost_and_grad(u_all_batch, delta_all_batch, x0_batch)
        return gu, gd

    def compute_jacobian_singular_values(
        network: SwiLinNN,
        X_sample: torch.Tensor,
        top_k: Optional[int] = None,
        device: str = 'cpu'
    ) -> Dict[str, float]:
        """
        Compute singular values of the Jacobian of network outputs w.r.t. parameters.
        
        The Jacobian is a matrix of shape (n_outputs, n_params) where each element
        J[i, j] = ∂output_i / ∂param_j for a given input sample.
        
        Parameters
        ----------
        network : SwiLinNN
            The neural network model.
        X_sample : torch.Tensor, shape (batch_size, n_features) or (n_features,)
            Input sample(s) to evaluate the Jacobian at. If multiple samples provided,
            computes the average Jacobian across the batch.
        top_k : int, optional
            If provided, only return the top k singular values (for efficiency).
            If None, returns all singular values.
        device : str
            Device to compute on ('cpu' or 'cuda').
            
        Returns
        -------
        sv_stats : dict
            Dictionary containing singular value statistics:
            - 'sv_max': largest singular value
            - 'sv_min': smallest singular value  
            - 'sv_nonzero': nonzero singular values count
            - 'condition_number': ratio of max to min singular value
            - 'sv_all': all singular values (if top_k is None or small enough)
        """
        network.eval()  # Set to evaluation mode
        
        # Ensure X_sample has batch dimension
        if X_sample.dim() == 1:
            X_sample = X_sample.unsqueeze(0)
        
        X_sample = X_sample.to(device)
        batch_size = X_sample.shape[0]
        
        # Get network output dimension
        with torch.no_grad():
            output_sample, _ = network(X_sample[0:1])
            n_outputs = output_sample.numel()
        
        # Collect all parameters into a single vector
        params = []
        for param in network.parameters():
            params.append(param.view(-1))
        params_flat = torch.cat(params)
        n_params = params_flat.numel()
        
        # Compute Jacobian matrix: J[i,j] = ∂output_i / ∂param_j
        # We'll compute this row by row (for each output dimension)
        jacobian_rows = []
        
        for sample_idx in range(batch_size):
            X_single = X_sample[sample_idx:sample_idx+1]
            
            # Forward pass with gradient tracking
            network.zero_grad()
            output, _ = network(X_single)
            output_flat = output.view(-1)
            
            # Compute gradient of each output w.r.t. parameters
            sample_jacobian = []
            for i in range(n_outputs):
                # Zero previous gradients
                network.zero_grad()
                
                # Compute gradient of output[i] w.r.t. all parameters
                if output_flat[i].requires_grad:
                    output_flat[i].backward(retain_graph=True if i < n_outputs - 1 else False)
                    
                    # Collect gradients
                    grads = []
                    for param in network.parameters():
                        if param.grad is not None:
                            grads.append(param.grad.view(-1).detach().clone())
                        else:
                            grads.append(torch.zeros_like(param.view(-1)))
                    
                    grad_flat = torch.cat(grads)
                    sample_jacobian.append(grad_flat)
                else:
                    sample_jacobian.append(torch.zeros(n_params, device=device))
            
            jacobian_rows.append(torch.stack(sample_jacobian))
        
        # Average Jacobian across batch
        jacobian = torch.stack(jacobian_rows).mean(dim=0)  # Shape: (n_outputs, n_params)
        
        # Compute singular values
        # For large matrices, we can use torch.svd with compute_uv=False for efficiency
        try:
            if top_k is not None and top_k < min(jacobian.shape):
                # For very large Jacobians, only compute top-k singular values
                # PyTorch doesn't have built-in truncated SVD, so we compute full SVD
                # and take top k (or use iterative methods for extreme cases)
                U, S, V = torch.svd(jacobian, compute_uv=False)
                singular_values = S[:top_k]
            else:
                # Compute all singular values
                U, S, V = torch.svd(jacobian, compute_uv=False)
                singular_values = S
        except RuntimeError as e:
            # Fallback if SVD fails (e.g., for very ill-conditioned matrices)
            warnings.warn(f"SVD computation failed: {e}. Returning NaN values.")
            return {
                'sv_max': float('nan'),
                'sv_min': float('nan'),
                'sv_nonzero': float('nan'),
                'condition_number': float('nan'),
                'sv_all': []
            }
        
        # Compute statistics
        sv_stats = {
            'sv_max': singular_values[0].item() if len(singular_values) > 0 else float('nan'),
            'sv_min': singular_values[-1].item() if len(singular_values) > 0 else float('nan'),
            'sv_nonzero': np.count_nonzero(singular_values.cpu().numpy()) if len(singular_values) > 0 else float('nan'),
        }
        
        # Condition number (ratio of largest to smallest singular value)
        if len(singular_values) > 0 and singular_values[-1].item() > 1e-10:
            sv_stats['condition_number'] = (singular_values[0] / singular_values[-1]).item()
        else:
            sv_stats['condition_number'] = float('inf')
        
        # Store all singular values if requested
        if top_k is None or top_k >= min(n_outputs, n_params):
            sv_stats['sv_all'] = singular_values.cpu().numpy().tolist()
        else:
            sv_stats['sv_all'] = singular_values.cpu().numpy().tolist()
        
        network.train()  # Set back to training mode
        return sv_stats
    
    def train_neural_network(
        network: SwiLinNN,
        X_train: torch.Tensor,
        y_train: Optional[torch.Tensor] = None,
        X_val: Optional[torch.Tensor] = None,
        y_val: Optional[torch.Tensor] = None,
        optimizer: str = 'adam',
        learning_rate: float = 0.001,
        weight_decay: float = 1e-4,
        n_epochs: int = 100,
        batch_size: int = 32,
        device: str = 'cpu',
        # Resampling options: regenerate new random samples every N epochs
        resample_every: Optional[int] = None,
        resample_fn: Optional[Callable[[int], torch.Tensor]] = None,
        resample_val: bool = False,
        verbose: bool = True,
        tensorboard_logdir: Optional[str] = None,
        log_histograms: bool = False,
        # Jacobian singular value tracking
        track_jacobian_sv: bool = False,
        jacobian_sv_every: int = 10,
        jacobian_sv_sample_size: int = 1,
        jacobian_sv_top_k: Optional[int] = 20,
        save_history: bool = False,
        save_history_path: Optional[str] = None,
        save_model: bool = False,
        loss_type: str = 'absolute',
        save_model_path: Optional[str] = None,
        early_stopping: bool = False,
        early_stopping_patience: int = 20,
        early_stopping_min_delta: float = 1e-6,
        early_stopping_monitor: str = 'val_loss',
        gradient: str = 'analytic',
        decrease_weight: float = 0.0,
        decrease_margin: float = 0.0,
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Train neural network using PyTorch GPU optimizers.
        
        Parameters
        ----------
        network : NeuralNetworkPyTorch
            Neural network instance.
        X_train : torch.Tensor, shape (n_samples, n_features)
            Training data.
        y_train : torch.Tensor, shape (n_samples,)
            Training labels.
        X_val : torch.Tensor, optional
            Validation data.
        y_val : torch.Tensor, optional
            Validation labels.
        optimizer : str
            Optimizer name: 'sgd', 'adam', 'rmsprop'.
        learning_rate : float
            Learning rate.
        weight_decay : float
            L2 regularization weight decay.
        n_epochs : int
            Number of training epochs.
        batch_size : int
            Mini-batch size.
        device : str
            Device: 'cpu' or 'cuda'.
        resample_every : int or None
            If provided, regenerate training samples every `resample_every` epochs.
            Set to `None` to disable automatic resampling.
        resample_fn : callable or None
            Function called to generate new samples. It should accept the current
            epoch (int) and return either a new `X_train` tensor or a tuple
            `(X_train, X_val)`. If `None` a default uniform sampler between the
            observed min/max of `X_train` is used.
        resample_val : bool
            If True and `resample_fn` returns validation samples, replace `X_val`
            as well when resampling.
        verbose : bool
            Print training progress.
        tensorboard_logdir : str, optional
            Directory for TensorBoard logs.
        log_histograms : bool
            Whether to log parameter histograms to TensorBoard.
        track_jacobian_sv : bool
            Whether to track singular values of the Jacobian of NN outputs w.r.t. parameters.
        jacobian_sv_every : int
            Compute Jacobian singular values every N epochs (default: 10).
        jacobian_sv_sample_size : int
            Number of samples to use for computing the Jacobian (default: 1).
            Using multiple samples averages the Jacobian across inputs.
        jacobian_sv_top_k : int or None
            Number of top singular values to track. If None, tracks all singular values.
            For large networks, tracking only top-k can be more efficient (default: 20).
        gradient : str
            'analytic' (default): exact cost with the analytic adjoint gradient w.r.t. (u, delta)
            (src/optimal_control.py). 'autograd': same cost differentiated by autograd through expm.
        save_history : bool
            Whether to save training history to JSON.
        save_history_path : str, optional
            Path to save training history JSON file.
        save_model : bool
            Whether to save the trained model.
        save_model_path : str, optional
            Path to save the trained model.
        early_stopping : bool
            Whether to use early stopping.
        early_stopping_patience : int
            Number of epochs with no improvement after which training will be stopped.
        early_stopping_min_delta : float
            Minimum change in monitored quantity to qualify as an improvement.
        early_stopping_monitor : str
            Metric to monitor for early stopping: 'val_loss' or 'train_loss'.
            
        Returns
        -------
        params_optimized : torch.Tensor
            Optimized network parameters.
        history : dict
            Training history.
        """
        
        network = network.to(device)
        X_train = X_train.to(device)
        
        if X_val is not None:
            X_val = X_val.to(device)

        # Setup a default resampling function if requested but none provided.
        # Default resampler draws uniformly between observed min/max of X_train
        if resample_every is not None and resample_every > 0 and resample_fn is None:
            try:
                # x_min = float(X_train.min().item())
                x_min = -5.0
                # x_max = float(X_train.max().item())
                x_max = 5.0
            except Exception:
                x_min, x_max = -1.0, 1.0

            def _default_resample_fn(epoch, shape=X_train.shape, dtype=X_train.dtype, device_str=device, xmin=x_min, xmax=x_max):
                # create tensor on correct device/dtype
                dev = device_str
                out = torch.empty(shape, dtype=dtype, device=dev).uniform_(xmin, xmax)
                return out

            resample_fn = _default_resample_fn
        
        n_samples = X_train.shape[0]
        n_inputs = network.sys.n_inputs
        
        # Initialize PyTorch optimizer
        if optimizer.lower() == 'adam':
            torch_optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate, weight_decay=weight_decay)
        elif optimizer.lower() == 'sgd':
            torch_optimizer = torch.optim.SGD(network.parameters(), lr=learning_rate, weight_decay=weight_decay)
        elif optimizer.lower() == 'rmsprop':
            torch_optimizer = torch.optim.RMSprop(network.parameters(), lr=learning_rate, weight_decay=weight_decay)
        else:
            raise ValueError(f"Unknown optimizer '{optimizer}'. Supported: 'adam', 'sgd', 'rmsprop'")
        
        # Learning rate scheduler
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            torch_optimizer,
            mode='min',
            factor=0.5,
            patience=10,
        )
        
        # Training history
        history = {
            'train_loss': [],
            'val_loss': [] if X_val is not None else None,
            'epochs': [],
            'epoch_time': [],
            'gradient': gradient,
        }
        
        # Add Jacobian tracking to history if enabled
        if track_jacobian_sv:
            history['jacobian_sv_max'] = []
            history['jacobian_sv_min'] = []
            history['jacobian_sv_nonzero'] = []
            history['jacobian_condition_number'] = []
            history['jacobian_epochs'] = []
            
            if verbose:
                print(f"Jacobian singular value tracking enabled: computing every {jacobian_sv_every} epochs")
        
        # Early stopping setup
        if early_stopping:
            if early_stopping_monitor == 'val_loss' and X_val is None:
                warnings.warn("Early stopping monitor is 'val_loss' but no validation data provided. Switching to 'train_loss'.")
                early_stopping_monitor = 'train_loss'
            
            best_loss = float('inf')
            best_epoch = 0
            patience_counter = 0
            best_model_state = None
            
            if verbose:
                print(f"Early stopping enabled: monitoring '{early_stopping_monitor}' with patience={early_stopping_patience}, min_delta={early_stopping_min_delta}")
        
        # Setup TensorBoard writer if requested
        writer = SummaryWriter(log_dir=tensorboard_logdir) if tensorboard_logdir is not None else None

        # Determine history save path
        if save_history:
            if save_history_path is None:
                if tensorboard_logdir is not None:
                    save_history_path = os.path.join(tensorboard_logdir, 'history.json')
                else:
                    save_history_path = os.path.join(os.getcwd(), 'training_history.json')


        # Training loop
        for epoch in range(n_epochs):
            epoch_t0 = time.time()
            epoch_loss = 0.0
            n_batches = 0
            
            # Optionally resample training (and validation) data every `resample_every` epochs
            if resample_every is not None and resample_every > 0 and epoch > 0 and (epoch % resample_every) == 0:
                if resample_fn is None:
                    warnings.warn("resample_every set but resample_fn is None; skipping resampling.")
                else:
                    try:
                        new_data = resample_fn(epoch)
                        # support returning either X_train or (X_train, X_val)
                        if isinstance(new_data, (list, tuple)) and len(new_data) == 2:
                            new_X_train, new_X_val = new_data
                        else:
                            new_X_train, new_X_val = new_data, None

                        if not torch.is_tensor(new_X_train):
                            new_X_train = torch.as_tensor(new_X_train)
                        X_train = new_X_train.to(device)
                        n_samples = X_train.shape[0]

                        if resample_val and new_X_val is not None:
                            if not torch.is_tensor(new_X_val):
                                new_X_val = torch.as_tensor(new_X_val)
                            X_val = new_X_val.to(device)

                        if verbose and resample_every > 1:
                            print(f"Resampled training data at epoch {epoch + 1}")
                    except Exception as e:
                        warnings.warn(f"Resampling failed at epoch {epoch + 1}: {e}")

            # Create random batches
            indices = torch.randperm(n_samples, device=device)
            
            for start_idx in range(0, n_samples, batch_size):
                end_idx = min(start_idx + batch_size, n_samples)
                batch_indices = indices[start_idx:end_idx]
                
                X_batch = X_train[batch_indices]
                current_batch_size = X_batch.shape[0]
                
                # Zero gradients
                torch_optimizer.zero_grad()
                
                # Forward pass
                output, _ = network(X_batch)
                
                # Decode to a feasible schedule (|u|<=bounds, delta in box, sum delta = T) and
                # evaluate the exact Paper cost; backward uses the analytic adjoint gradient by default.
                controls_reshaped, deltas_batch = network.decode(output)
                J_batch = clqr_cost(network.ocp, controls_reshaped, deltas_batch, X_batch, gradient=gradient)
                loss = _loss_from_cost(network, J_batch, X_batch, loss_type)
                if decrease_weight > 0:
                    pen, _ = _decrease_penalty(network, X_batch, controls_reshaped, deltas_batch, J_batch,
                                               decrease_margin, gradient)
                    loss = loss + decrease_weight * pen
                
                # Backward pass
                loss.backward()
                # Compute gradient norm for logging
                grad_norm = None
                if writer is not None:
                    tot = torch.tensor(0.0, device=device)
                    for p in network.parameters():
                        if p.grad is not None:
                            tot = tot + p.grad.detach().to(device).pow(2).sum()
                    grad_norm = torch.sqrt(tot).item()

                # Optimizer step
                torch_optimizer.step()

                # Log per-batch stats to TensorBoard (optional)
                if writer is not None:
                    global_step = epoch * max(1, n_samples // batch_size) + n_batches
                    writer.add_scalar('train/batch_loss', loss.item(), global_step)
                    if grad_norm is not None:
                        writer.add_scalar('train/batch_grad_norm', grad_norm, global_step)
                
                epoch_loss += loss.item()
                n_batches += 1
            
            # Average loss for the epoch
            avg_train_loss = epoch_loss / n_batches
            history['train_loss'].append(avg_train_loss)
            history['epochs'].append(epoch)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            history['epoch_time'].append(time.time() - epoch_t0)
            
            # Validation loss
            if X_val is not None:
                with torch.no_grad():
                    val_output, _ = network(X_val)
                    
                    val_controls, val_deltas = network.decode(val_output)
                    J_val = network.ocp.cost(val_controls, val_deltas, X_val)
                    avg_val_loss = _loss_from_cost(network, J_val, X_val, loss_type).item()
                    if decrease_weight > 0:
                        # monitored loss = cost + penalty (early stopping / scheduler see both)
                        pen_v, frac_v = _decrease_penalty(network, X_val, val_controls, val_deltas, J_val,
                                                          decrease_margin, 'autograd')
                        history.setdefault('val_cost', []).append(avg_val_loss)
                        history.setdefault('val_penalty', []).append(pen_v.item())
                        history.setdefault('val_violation_frac', []).append(frac_v)
                        avg_val_loss = avg_val_loss + decrease_weight * pen_v.item()
                    history['val_loss'].append(avg_val_loss)
            
            # Compute Jacobian singular values if enabled
            if track_jacobian_sv and (epoch % jacobian_sv_every == 0 or epoch == n_epochs - 1):
                try:
                    # Select random samples for Jacobian computation
                    n_available = X_train.shape[0]
                    sample_size = min(jacobian_sv_sample_size, n_available)
                    sample_indices = torch.randperm(n_available, device=device)[:sample_size]
                    X_jacobian_sample = X_train[sample_indices]
                    
                    # Compute Jacobian singular values
                    sv_stats = compute_jacobian_singular_values(
                        network=network,
                        X_sample=X_jacobian_sample,
                        top_k=jacobian_sv_top_k,
                        device=device
                    )
                    
                    # Store in history
                    history['jacobian_sv_max'].append(sv_stats['sv_max'])
                    history['jacobian_sv_min'].append(sv_stats['sv_min'])
                    history['jacobian_sv_nonzero'].append(sv_stats['sv_nonzero'])
                    history['jacobian_condition_number'].append(sv_stats['condition_number'])
                    history['jacobian_epochs'].append(epoch)
                    
                    # Log to TensorBoard
                    if writer is not None:
                        writer.add_scalar('jacobian/sv_max', sv_stats['sv_max'], epoch)
                        writer.add_scalar('jacobian/sv_min', sv_stats['sv_min'], epoch)
                        writer.add_scalar('jacobian/sv_nonzero', sv_stats['sv_nonzero'], epoch)
                        writer.add_scalar('jacobian/condition_number', sv_stats['condition_number'], epoch)
                        
                        # Optionally log full distribution of singular values
                        if len(sv_stats.get('sv_all', [])) > 0:
                            writer.add_histogram('jacobian/singular_values', 
                                                np.array(sv_stats['sv_all']), epoch)
                    
                    if verbose and (epoch % max(1, n_epochs // 10) == 0 or epoch == 0):
                        print(f"  → Jacobian: σ_max={sv_stats['sv_max']:.2e}, "
                              f"σ_min={sv_stats['sv_min']:.2e}, "
                              f"cond={sv_stats['condition_number']:.2e}")
                        
                except Exception as e:
                    warnings.warn(f"Failed to compute Jacobian singular values at epoch {epoch}: {e}")
            
            # Step the learning rate scheduler
            if X_val is not None:
                scheduler.step(avg_val_loss)
            else:
                scheduler.step(avg_train_loss)

            # Write epoch-level scalars to TensorBoard
            if writer is not None:
                writer.add_scalar('train/epoch_loss', avg_train_loss, epoch)
                writer.add_scalar('train/learning_rate', torch_optimizer.param_groups[0]['lr'], epoch)
                if X_val is not None:
                    writer.add_scalar('val/epoch_loss', avg_val_loss, epoch)
                # Optionally log parameter histograms once per epoch
                if log_histograms:
                    for name, param in network.named_parameters():
                        writer.add_histogram(f'params/{name}', param.detach().cpu().numpy(), epoch)

            # Save history to disk each epoch if requested
            if save_history:
                try:
                    serial = {}
                    for k, v in history.items():
                        if v is None:
                            serial[k] = None
                        elif isinstance(v, list):
                            serial[k] = [float(x) for x in v]
                        else:
                            serial[k] = v
                    # Ensure directory exists
                    os.makedirs(os.path.dirname(save_history_path), exist_ok=True)
                    with open(save_history_path, 'w') as fh:
                        json.dump(serial, fh, indent=2)
                except Exception:
                    # Don't interrupt training on save failure; warn instead
                    warnings.warn(f"Failed to save training history to {save_history_path}")
            
            # Print progress
            if verbose and (epoch + 1) % max(1, n_epochs // 10) == 0:
                if X_val is not None:
                    print(f"Epoch {epoch + 1}/{n_epochs} - Train Loss: {avg_train_loss:.6f} - Val Loss: {avg_val_loss:.6f}")
                else:
                    print(f"Epoch {epoch + 1}/{n_epochs} - Train Loss: {avg_train_loss:.6f}")
            
            # Early stopping check
            if early_stopping:
                # Determine which loss to monitor
                current_loss = avg_val_loss if early_stopping_monitor == 'val_loss' else avg_train_loss
                
                # Check if there's improvement
                if current_loss < best_loss - early_stopping_min_delta:
                    best_loss = current_loss
                    best_epoch = epoch
                    patience_counter = 0
                    # Save best model state
                    best_model_state = {k: v.cpu().clone() for k, v in network.state_dict().items()}
                    if verbose and epoch > 0:
                        print(f"  → New best {early_stopping_monitor}: {best_loss:.6f}")
                else:
                    patience_counter += 1
                    if verbose and patience_counter > 0 and (epoch + 1) % max(1, n_epochs // 10) == 0:
                        print(f"  → No improvement for {patience_counter} epoch(s)")
                
                # Check if we should stop
                if patience_counter >= early_stopping_patience:
                    if verbose:
                        print(f"\nEarly stopping triggered after {epoch + 1} epochs")
                        print(f"Best {early_stopping_monitor}: {best_loss:.6f} at epoch {best_epoch + 1}")
                    
                    # Restore best model state
                    if best_model_state is not None:
                        network.load_state_dict(best_model_state)
                        if verbose:
                            print("Restored best model weights")
                    
                    break
        
        # Get final parameters
        params_optimized = network.get_flat_params()
        
        # Optionally save the trained model parameters
        if save_model:
            if save_model_path is None:
                if tensorboard_logdir is not None:
                    save_model_path = os.path.join(tensorboard_logdir, 'model_state_dict.pt')
                else:
                    save_model_path = os.path.join(os.getcwd(), 'model_state_dict.pt')
            try:
                network.save(save_model_path)
                if verbose:
                    print(f"Saved model state_dict to: {save_model_path}")
            except Exception:
                warnings.warn(f"Failed to save model to {save_model_path}")

        # Add early stopping info to history
        if early_stopping:
            history['early_stopping'] = {
                'triggered': patience_counter >= early_stopping_patience,
                'best_epoch': best_epoch,
                'best_loss': best_loss,
                'monitored_metric': early_stopping_monitor,
                'patience': early_stopping_patience,
                'final_epoch': epoch
            }

        # Print final losses
        if verbose:
            print(f"\nFinal Training Loss: {history['train_loss'][-1]:.6f}")
            if X_val is not None and history['val_loss']:
                print(f"Final Validation Loss: {history['val_loss'][-1]:.6f}")
            if early_stopping and history.get('early_stopping', {}).get('triggered', False):
                print(f"\nEarly stopping was triggered:")
                print(f"  Best {early_stopping_monitor}: {best_loss:.6f} at epoch {best_epoch + 1}")
                print(f"  Training stopped at epoch {epoch + 1}")

        return params_optimized, history
    

# ============================================================================
# Example Usage
# ============================================================================


def _loss_from_cost(network, J, X, loss_type: str) -> torch.Tensor:
    """'absolute': mean J. 'relative': mean J / (1/2 x0'E x0), the cost relative to the zero-input plan when E
    is the Lyapunov terminal cost (then the ratio is in (0, 1] for the optimum); weights states near the origin
    as much as far ones."""
    if loss_type == 'absolute':
        return J.mean()
    if loss_type == 'relative':
        E = torch.as_tensor(network.problem.E, dtype=J.dtype, device=J.device)
        Xd = X.to(J.dtype)
        ref = 0.5 * torch.einsum('bi,ij,bj->b', Xd, E, Xd).clamp_min(1e-12)
        return (J / ref).mean()
    raise ValueError("loss_type must be 'absolute' or 'relative'")


def _decrease_penalty(network, X, u, d, J0, margin: float, gradient: str):
    """Penalty for violating the one-step decrease W(x+) <= W(x) - l(x, u0, d0) (plan phase B, decisions.md).

    x+ = F(x, u0, d0) (exact first interval). With K_term = 0 and the Lyapunov E, the shifted plan is
    (u_1..u_{N-1}, 0), (d_1..d_{N-1}, d_0) and J(shifted; x+) = J0 - l exactly, so the condition reads
    J(net(x+); x+) <= J(shifted; x+). Returns (mean relu(J1 - J_shift + margin J0) / (1/2 x'Ex), fraction of
    samples with J1 > J_shift). Gradients flow through x+, the network at x+ and the shifted plan.
    """
    prob, ocp = network.problem, network.ocp
    if not np.allclose(prob.K_term, 0):
        raise NotImplementedError("decrease penalty implemented for K_term = 0 (Lyapunov terminal cost)")
    X64 = X.to(torch.float64)
    Phi, Gam = ocp.phase_matrices(d[:, :1])[:2]
    x1 = (Phi[:, 0] @ X64[..., None] + Gam[:, 0] @ u[:, 0, :, None])[..., 0]
    u_s = torch.cat([u[:, 1:], torch.zeros_like(u[:, :1])], dim=1)
    d_s = torch.cat([d[:, 1:], d[:, :1]], dim=1)
    J_shift = clqr_cost(ocp, u_s, d_s, x1, gradient=gradient)
    out1, _ = network(x1.to(next(network.parameters()).dtype))
    u1, d1 = network.decode(out1)
    J1 = clqr_cost(ocp, u1, d1, x1, gradient=gradient)
    E = torch.as_tensor(prob.E, dtype=torch.float64, device=X.device)
    ref = 0.5 * torch.einsum('bi,ij,bj->b', X64, E, X64).clamp_min(1e-12)
    viol = torch.relu(J1 - J_shift + margin * J0) / ref
    return viol.mean(), float((J1 > J_shift).double().mean())


def build_network(meta: Dict) -> "SwiLinNN":
    """Rebuild a SwiLinNN from the metadata saved next to a checkpoint (see train_pannocchia)."""
    # Old checkpoints have no 'terminal' key: they were trained on the Paper problem (CARE terminal cost).
    prob = pannocchia_problem(meta['N'], delta_max=meta.get('delta_max'),
                              delta_min=meta.get('delta_min', 1e-8), terminal=meta.get('terminal', 'care'),
                              u_max=meta.get('u_max', 1.0), x2_limit=meta.get('x2_limit'))
    return SwiLinNN(layer_sizes=meta['layer_sizes'], n_phases=meta['N'], activation=meta['activation'],
                    problem=prob, zero_u_at_origin=meta.get('zero_u_at_origin', False),
                    lipschitz_gamma=meta.get('lipschitz_gamma'), decoder=meta.get('decoder_kind', 'tanh'))


def load_trained(path: str, device: str = 'cpu') -> Tuple["SwiLinNN", Dict]:
    """Load a checkpoint saved by train_pannocchia (reads <path>.json for architecture/problem)."""
    with open(os.path.splitext(path)[0] + '.json') as fh:
        meta = json.load(fh)
    net = build_network(meta)
    net.load_state_dict(torch.load(path, map_location=device))
    return net.to(device).eval(), meta


def train_pannocchia(
    N: int = 40,
    hidden: List[int] = (128, 128),
    activation: str = 'relu',
    n_epochs: int = 1000,
    samples_per_epoch: int = 32768,
    batch_size: int = 1024,
    n_val: int = 1024,
    learning_rate: float = 1e-3,
    weight_decay: float = 0.0,
    gradient: str = 'analytic',
    seed: int = 0,
    tag: Optional[str] = None,
    device: Optional[str] = None,
    early_stopping_patience: int = 100,
    delta_min: float = 1e-8,
    terminal: str = 'care',
    zero_u_at_origin: bool = False,
    loss_type: str = 'absolute',
    lipschitz_gamma: Optional[float] = None,
    decoder: str = 'tanh',
    decrease_weight: float = 0.0,
    decrease_margin: float = 0.0,
    init_from: Optional[str] = None,
):
    """Train a SwiLinNN on the Paper Sec. V-C problem (Pannocchia's system) with the analytic gradient.

    x0 is drawn uniformly from problem.x0_box, re-sampled every epoch (fresh data, no fixed training set);
    a fixed validation set from the same box drives the LR scheduler and early stopping.
    Saves models/<name>.pt (state_dict) + models/<name>.json (metadata) + logs/<name>/ (TensorBoard, history).
    """
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(seed); np.random.seed(seed)
    prob = pannocchia_problem(N, delta_min=delta_min, terminal=terminal)
    layer_sizes = [prob.n, *hidden, N * (prob.m + 1)]
    net = SwiLinNN(layer_sizes=layer_sizes, n_phases=N, activation=activation, problem=prob,
                   zero_u_at_origin=zero_u_at_origin, lipschitz_gamma=lipschitz_gamma, decoder=decoder)
    if init_from is not None:          # fine-tuning: same architecture required
        net.load_state_dict(torch.load(init_from, map_location='cpu'))

    lo = torch.tensor(prob.x0_box[0], dtype=torch.float32)
    hi = torch.tensor(prob.x0_box[1], dtype=torch.float32)
    sample = lambda k, g=None: lo + (hi - lo) * torch.rand(k, prob.n, generator=g)
    X_val = sample(n_val, torch.Generator().manual_seed(10_000 + seed))
    X_train = sample(samples_per_epoch)

    date = time.strftime('%Y%m%d_%H%M%S')
    variant = '' if (terminal == 'care' and delta_min == 1e-8) else f"_{terminal}_dmin{delta_min:g}"
    name = tag or f"pannocchia_N{N}{variant}_{'x'.join(map(str, hidden))}_{activation}_{gradient}_{date}"
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    model_path = os.path.join(root, 'models', name + '.pt')
    logdir = os.path.join(root, 'logs', name)
    meta = dict(problem=prob.name, N=N, T=prob.T, layer_sizes=layer_sizes, activation=activation,
                decoder=('u=tanh box; delta=sigmoid+bisection box-simplex' if decoder == 'tanh' else
                         'u=clip box; delta=projection onto capped simplex') + ' (optimal_control.decode_schedule)',
                decoder_kind=decoder, decrease_weight=decrease_weight, decrease_margin=decrease_margin,
                init_from=None if init_from is None else os.path.basename(init_from),
                delta_min=prob.delta_min, delta_max=prob.delta_max, terminal=prob.terminal, zero_u_at_origin=zero_u_at_origin, loss_type=loss_type, lipschitz_gamma=lipschitz_gamma, u_lb=prob.u_lb.tolist(),
                u_ub=prob.u_ub.tolist(), x0_box=[b.tolist() for b in prob.x0_box], gradient=gradient,
                n_epochs=n_epochs, samples_per_epoch=samples_per_epoch, batch_size=batch_size,
                learning_rate=learning_rate, weight_decay=weight_decay, seed=seed, created=date)

    t0 = time.time()
    _, history = train_neural_network(
        network=net, X_train=X_train, X_val=X_val, optimizer='adam', learning_rate=learning_rate,
        weight_decay=weight_decay, n_epochs=n_epochs, batch_size=batch_size, device=device,
        resample_every=1, resample_fn=lambda epoch: sample(samples_per_epoch), verbose=True,
        tensorboard_logdir=logdir, save_history=True, early_stopping=True,
        early_stopping_patience=early_stopping_patience, early_stopping_min_delta=1e-6,
        gradient=gradient, loss_type=loss_type,
        decrease_weight=decrease_weight, decrease_margin=decrease_margin,
    )
    meta['train_time_s'] = time.time() - t0
    meta['best_val_loss'] = float(min(history['val_loss']))
    meta['epochs_run'] = len(history['train_loss'])
    net.save(model_path)
    with open(os.path.splitext(model_path)[0] + '.json', 'w') as fh:
        json.dump(meta, fh, indent=2)
    print(f"Saved {model_path} (+ .json). Training time {meta['train_time_s']:.1f} s")
    return net, history, model_path


def load_data(filename):
    """
    Load data from file <filename>, which has to be in the data folder.
    The function loads both csv or mat files
    """
    data_folder = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data'))
    file_path = os.path.join(data_folder, filename)

    if filename.endswith('.csv'):
        loaded_data = np.loadtxt(file_path, delimiter=',')
    elif filename.endswith('.mat'):
        loaded_data = scipy.io.loadmat(file_path)
    else:
        raise ValueError("Unsupported file format. Use .csv or .mat files.")
    
    # Handle data after loading
    keys_to_keep = ['n_phases', 'controls', 'phases_duration']

    data = {k: loaded_data[k] for k in keys_to_keep}
    # Normalize and reshape controls into shape (n_inputs, n_phases)
    controls = np.asarray(data['controls']).ravel()
    n_phases = int(np.squeeze(np.asarray(data['n_phases'])))
    if controls.size % n_phases != 0:
        raise ValueError(f"Controls length ({controls.size}) is not divisible by n_phases ({n_phases}).")
    n_inputs = controls.size // n_phases
    controls = controls.reshape((n_inputs, n_phases))
    data['n_inputs'] = n_inputs

    # Ensure phases_duration is a 1D array
    data['phases_duration'] = np.asarray(data['phases_duration']).ravel()

    return data


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Train the NN on the Paper Sec. V-C problem")
    ap.add_argument('--N', type=int, default=40)
    ap.add_argument('--hidden', type=int, nargs='+', default=[128, 128])
    ap.add_argument('--activation', default='relu', choices=['relu', 'tanh', 'elu', 'sigmoid'])
    ap.add_argument('--epochs', type=int, default=1000)
    ap.add_argument('--samples-per-epoch', type=int, default=32768)
    ap.add_argument('--batch-size', type=int, default=1024)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--gradient', default='analytic', choices=['analytic', 'autograd'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tag', default=None)
    ap.add_argument('--patience', type=int, default=100)
    ap.add_argument('--delta-min', type=float, default=1e-8, help='Paper/OCSLC: 1e-8; Working note: 0.01')
    ap.add_argument('--terminal', default='care', choices=['care', 'lyapunov', 'sampled'])
    ap.add_argument('--zero-u-at-origin', action='store_true', help='input logits f(x) - f(0)')
    ap.add_argument('--loss', default='absolute', choices=['absolute', 'relative'])
    ap.add_argument('--decoder', default='tanh', choices=['tanh', 'clip'])
    ap.add_argument('--lipschitz', type=float, default=None,
                    help='guaranteed Lipschitz bound gamma (sandwich layers, normalized state)')
    ap.add_argument('--decrease-weight', type=float, default=0.0,
                    help='weight of the one-step decrease penalty W(x+) <= W(x) - l (needs --terminal lyapunov)')
    ap.add_argument('--decrease-margin', type=float, default=0.0, help='required margin, relative to W(x)')
    ap.add_argument('--init-from', default=None, help='checkpoint to fine-tune (same architecture)')
    a = ap.parse_args()
    train_pannocchia(N=a.N, hidden=a.hidden, activation=a.activation, n_epochs=a.epochs,
                     samples_per_epoch=a.samples_per_epoch, batch_size=a.batch_size, learning_rate=a.lr,
                     gradient=a.gradient, seed=a.seed, tag=a.tag, early_stopping_patience=a.patience,
                     delta_min=a.delta_min, terminal=a.terminal, zero_u_at_origin=a.zero_u_at_origin,
                     loss_type=a.loss, lipschitz_gamma=a.lipschitz,
                     decoder=a.decoder, decrease_weight=a.decrease_weight, decrease_margin=a.decrease_margin,
                     init_from=a.init_from)
