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
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        SummaryWriter = None
    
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
            n_phases: int = 80,
            activation: str = 'relu',
            output_activation: str = 'linear',
            nonnegative_weights: Optional[List[int]] = None,
            system: Optional[SwiLin] = None,
            control_bounds=(-1.0, 1.0),
            duration_bounds=None
        ):
            super(SwiLinNN, self).__init__()
            
            # Build switched linear problem
            self.n_phases = n_phases
            self.sys = system if system is not None else self.switched_problem(self.n_phases)
            if self.sys.n_phases != n_phases:
                raise ValueError("system.n_phases must equal n_phases")
            self.time_horizon = self.sys.time_horizon
            self.control_bounds = control_bounds
            self.duration_bounds = duration_bounds or (1e-8, self.time_horizon / 10)
            lo, hi = self.duration_bounds
            if lo < 0 or hi < lo or n_phases * lo > self.time_horizon or n_phases * hi < self.time_horizon:
                raise ValueError("Infeasible duration bounds: require N*lower <= T <= N*upper")
            if len(layer_sizes) < 2 or layer_sizes[0] != self.sys.n_states or layer_sizes[-1] != n_phases * (self.sys.n_inputs + 1):
                raise ValueError("layer_sizes must match the system state and decision dimensions")
            if activation not in ('relu', 'tanh', 'sigmoid', 'elu'):
                raise ValueError("Unsupported hidden activation")
            if output_activation != 'linear':
                raise ValueError("Policy outputs must be linear logits; decode applies constraints")
            
            self.layer_sizes = layer_sizes
            self.activation = activation
            self.output_activation = output_activation

            # Build layers
            self.layers = nn.ModuleList()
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
            model = {
                'A': [np.array([[-0.1, 0, 0], [0, -2, -6.25], [0, 4, 0]])],
                'B': [np.array([[0.25], [2], [0]])],
                # 'A': [np.array([[1]]), np.array([[-3]])],
                # 'B': [np.array([[2]]), np.array([[-1]])],
            }


            n_states = model['A'][0].shape[0]
            n_inputs = model['B'][0].shape[1]

            self.time_horizon = 10.0
            
            xr = np.array([1, -3])
            
            swi_lin = SwiLin(
                n_phases, 
                n_states,
                n_inputs,
                self.time_horizon, 
                auto=False, 
            )
            
            # Load model
            swi_lin.load_model(model)

            Q = 1. * np.eye(n_states)
            R = 0.1 * np.eye(n_inputs)
            # Solve the Algebraic Riccati Equation
            E = np.array(solve_continuous_are(model['A'][0], model['B'][0], Q, R))

            swi_lin.load_weights(Q, R, E)
            
            # Store the cost function (now returns a callable)
            # self.cost_func = swi_lin.cost_function(R, sym_x0=True)
            # self.R = R
            
            return swi_lin
        
        def forward(self, x):
            """Forward pass."""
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
        
        def decode(self, output):
            """Map logits to the same control/duration bounds as the OCSLC OCP."""
            from .optimal_control import bounded_durations
            count = self.n_phases * self.sys.n_inputs
            lower = torch.as_tensor(self.control_bounds[0], dtype=output.dtype, device=output.device)
            upper = torch.as_tensor(self.control_bounds[1], dtype=output.dtype, device=output.device)
            if torch.any(upper <= lower):
                raise ValueError("Control upper bounds must exceed lower bounds")
            controls = output[..., :count].reshape(*output.shape[:-1], self.n_phases, self.sys.n_inputs)
            controls = (upper + lower) / 2 + (upper - lower) / 2 * torch.tanh(controls)
            durations = bounded_durations(output[..., count:], self.time_horizon, *self.duration_bounds)
            return controls, durations

        def policy(self, x):
            return self.decode(self(x)[0])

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
            os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
            torch.save(self.state_dict(), path)
    
    def evaluate_cost_functional(swi, u_all, delta_all, x0):
        """Single-sample OCSLC objective, sharing the batched implementation."""
        from .optimal_control import evaluate_cost
        return evaluate_cost(swi, u_all.reshape(1, swi.n_phases, swi.n_inputs),
                             delta_all.reshape(1, swi.n_phases), x0.reshape(1, swi.n_states))[0]

    def evaluate_cost_functional_batch(swi, u_all_batch, delta_all_batch, x0_batch):
        from .optimal_control import evaluate_cost
        return evaluate_cost(swi, u_all_batch, delta_all_batch, x0_batch)

    def evaluate_gradient_batch(swi, u_all_batch, delta_all_batch, x0_batch):
        """Exact derivatives of the implemented cost (not a quadrature approximation)."""
        with torch.enable_grad():
            u = u_all_batch if u_all_batch.requires_grad else u_all_batch.detach().requires_grad_(True)
            d = delta_all_batch if delta_all_batch.requires_grad else delta_all_batch.detach().requires_grad_(True)
            J = evaluate_cost_functional_batch(swi, u, d, x0_batch)
            grads = torch.autograd.grad(J.sum(), (u, d), create_graph=True, allow_unused=True)
            return tuple(torch.zeros_like(v) if g is None else g for g, v in zip(grads, (u, d)))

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
        save_model_path: Optional[str] = None,
        early_stopping: bool = False,
        early_stopping_patience: int = 20,
        early_stopping_min_delta: float = 1e-6,
        early_stopping_monitor: str = 'val_loss',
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
        X_train = X_train.to(device=device, dtype=next(network.parameters()).dtype)
        
        if X_val is not None:
            X_val = X_val.to(device=device, dtype=next(network.parameters()).dtype)

        # Setup a default resampling function if requested but none provided.
        # Default resampler draws uniformly between observed min/max of X_train
        if resample_every is not None and resample_every > 0 and resample_fn is None:
            try:
                # x_min = float(X_train.min().item())
                x_min = X_train.amin(dim=0)
                # x_max = float(X_train.max().item())
                x_max = X_train.amax(dim=0)
            except Exception:
                x_min, x_max = -1.0, 1.0

            def _default_resample_fn(epoch, shape=X_train.shape, dtype=X_train.dtype, device_str=device, xmin=x_min, xmax=x_max):
                # create tensor on correct device/dtype
                dev = device_str
                out = xmin + (xmax - xmin) * torch.rand(shape, dtype=dtype, device=dev)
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
            'epochs': []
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
        if tensorboard_logdir is not None and SummaryWriter is None:
            raise ImportError("Install tensorboard to request TensorBoard logging")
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

                        if verbose:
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
                
                controls_reshaped, deltas_batch = network.decode(output)
                x0_batch = X_batch

                J_batch = evaluate_cost_functional_batch(network.sys, controls_reshaped, deltas_batch, x0_batch)
                loss = J_batch.mean()
                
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
                
                epoch_loss += loss.item() * current_batch_size
                n_batches += 1
            
            # Average loss for the epoch
            avg_train_loss = epoch_loss / n_samples
            history['train_loss'].append(avg_train_loss)
            history['epochs'].append(epoch)
            
            # Validation loss
            if X_val is not None:
                with torch.no_grad():
                    val_output, _ = network(X_val)
                    
                    val_controls, val_deltas = network.decode(val_output)
                    J_val = evaluate_cost_functional_batch(network.sys, val_controls, val_deltas, X_val)
                    avg_val_loss = J_val.mean().item()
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


def example_torch():
    """
    Example: Train neural network on NAHS example using PyTorch optimizer.
    """
    if not TORCH_AVAILABLE:
        print("PyTorch not available. Skipping GPU example.")
        return
    
    print("=" * 70)
    print("Example: Neural Network Training")
    print("=" * 70)
    
    # Generate synthetic data
    torch.manual_seed(42)
    n_samples_train = 100000
    n_samples_val = 1000
    n_phases = 10
    n_control_inputs = 1
    n_NN_inputs = 3
    n_NN_outputs = n_phases * (n_control_inputs + 1)
    
    X_train = torch.empty(n_samples_train, n_NN_inputs).uniform_(-1.0, 1.0)
    
    
    X_val = torch.empty(n_samples_val, n_NN_inputs).uniform_(-1.0, 1.0)
    
    # Create network
    network = SwiLinNN(
        layer_sizes=[n_NN_inputs, 50, 50, n_NN_outputs],
        n_phases=n_phases,
        activation='relu',
        output_activation='linear'
    )
    
    # Train
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Store the path where the script is located
    script_dir = os.path.dirname(os.path.abspath(__file__))
    date = subprocess.check_output(['date', '+%Y%m%d_%H%M%S']).decode('utf-8').strip()
    tensorboard_logdir = os.path.join(script_dir, "..", "logs", date)
    model_name = f"pannocchia_50_50_torch_{date}.pt"
    models_dir = os.path.join(script_dir, "..", "models", model_name)
    
    params_opt, history = train_neural_network(
        network=network,
        X_train=X_train,
        # y_train=None,
        X_val=X_val,
        # y_val=None,
        optimizer='adam',
        learning_rate=0.001,
        weight_decay=1e-4,
        n_epochs=400,
        resample_every=None,
        resample_fn=None,
        resample_val=False,
        early_stopping=True,
        early_stopping_patience=30,
        early_stopping_min_delta=1e-4,
        batch_size=n_samples_train,
        device=device,
        verbose=True,
        tensorboard_logdir=tensorboard_logdir,
        log_histograms=False,
        track_jacobian_sv=True,
        save_model=True,
        save_model_path=models_dir
        
    )
    
    print("\nTraining complete!")
    
def load_data(filename):
    """Compatibility alias for the shared schedule loader."""
    from data.data_loader import load_data as loader
    return loader(filename)


if __name__ == "__main__":
    # print("\n" + "=" * 70 + "\n")
    # data_file = 'optimal_params.mat'
    # data = load_data(data_file)
    
    # Run PyTorch example
    start = time.time()
    example_torch()
    end = time.time()
    print(f"PyTorch example took {end - start:.2f} seconds")
