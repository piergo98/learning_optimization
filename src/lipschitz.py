"""Lipschitz-bounded MLP by direct parameterization ("sandwich" layers, Wang & Manchester, ICML 2023; the
fully connected case of LipKernel, Pauli et al.). Working note, Sec. 4.

Layer (1-Lipschitz in l2 for any parameter values, for activations slope-restricted in [0, 1], e.g. ReLU, tanh):
    h_out = sqrt(2) A' Psi sigma( sqrt(2) Psi^-1 B h_in + b ),   [A; B]' rows of Q = Cayley(W)   (Q'Q = I),
    Psi = diag(exp(psi)).
Last layer: y = B h (+ bias), with B a block of an orthogonal Q, so ||B|| <= 1.
Network: x -> sqrt(gamma) * (first layer) ... last layer scaled by sqrt(gamma): Lip(f) <= gamma (l2 -> l2).

Here the input is the normalized state x~ = x / s (s = half-widths of the training box), so
    ||f(x_a) - f(x_b)||_2 <= gamma ||(x_a - x_b) / s||_2     for every parameter value (proof: the papers above).
The tests (tests/test_lipschitz.py) can only falsify this bound (sampled and adversarial slopes), not prove it.
"""
from __future__ import annotations

import math
from typing import List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def cayley(W: torch.Tensor) -> torch.Tensor:
    """W (cout, cin) -> Q (cout, cin) with orthonormal columns (cout >= cin) or rows (cout < cin)."""
    cout, cin = W.shape
    if cin > cout:
        return cayley(W.T).T
    U, V = W[:cin], W[cin:]
    I = torch.eye(cin, dtype=W.dtype, device=W.device)
    A = U - U.T + V.T @ V
    iIpA = torch.linalg.inv(I + A)
    return torch.cat([iIpA @ (I - A), -2 * V @ iIpA], dim=0)


class _CachedQ(nn.Module):
    """Caches Q = Cayley(alpha W / ||W||) for inference: only in eval mode with gradients disabled, cleared at every
    train()/eval() switch and when parameters are loaded. Training and any gradient computation recompute Q."""

    _cache = None

    def _q(self):
        if not self.training and not torch.is_grad_enabled():
            if self._cache is None:
                self._cache = cayley(self.alpha * self.weight / self.weight.norm()).detach()
            return self._cache
        return cayley(self.alpha * self.weight / self.weight.norm())

    def train(self, mode: bool = True):
        self._cache = None
        return super().train(mode)

    def _load_from_state_dict(self, *args, **kwargs):
        self._cache = None
        return super()._load_from_state_dict(*args, **kwargs)


class SandwichFc(_CachedQ):
    """1-Lipschitz layer h -> sqrt(2) A' Psi sigma(sqrt(2) Psi^-1 B h + b) (times `scale` on the input)."""

    def __init__(self, fin: int, fout: int, activation: str = 'tanh', scale: float = 1.0):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(fout, fin + fout))
        nn.init.xavier_normal_(self.weight)
        self.alpha = nn.Parameter(self.weight.detach().norm().reshape(1).clone())
        self.psi = nn.Parameter(torch.zeros(fout))
        self.bias = nn.Parameter(torch.zeros(fout))
        self.act = {'tanh': torch.tanh, 'relu': F.relu}[activation]
        self.scale = scale
        self.fout = fout

    def forward(self, x):
        Q = self._q()                                                     # (fout, fin + fout)
        A, B = Q[:, :self.fout], Q[:, self.fout:]
        z = F.linear(self.scale * x, B) * torch.exp(-self.psi) * math.sqrt(2) + self.bias
        z = self.act(z) * torch.exp(self.psi)
        return math.sqrt(2) * F.linear(z, A.T)


class SandwichLin(_CachedQ):
    """Linear layer y = scale * B x + bias with ||B||_2 <= 1."""

    def __init__(self, fin: int, fout: int, scale: float = 1.0):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(fout, fin + fout))
        nn.init.xavier_normal_(self.weight)
        self.alpha = nn.Parameter(self.weight.detach().norm().reshape(1).clone())
        self.bias = nn.Parameter(torch.zeros(fout))
        self.scale = scale
        self.fout = fout

    def forward(self, x):
        Q = self._q()
        return F.linear(self.scale * x, Q[:, self.fout:]) + self.bias


class LipschitzMLP(nn.Module):
    """f(x) with ||f(x_a) - f(x_b)||_2 <= gamma ||(x_a - x_b) / input_scale||_2 for all parameters."""

    def __init__(self, n_in: int, hidden: Sequence[int], n_out: int, gamma: float,
                 input_scale: torch.Tensor, activation: str = 'tanh'):
        super().__init__()
        self.gamma = float(gamma)
        self.register_buffer('input_scale', torch.as_tensor(input_scale, dtype=torch.float32))
        sizes: List[int] = [n_in, *hidden]
        layers = [SandwichFc(sizes[i], sizes[i + 1], activation, scale=math.sqrt(gamma) if i == 0 else 1.0)
                  for i in range(len(hidden))]
        layers.append(SandwichLin(sizes[-1], n_out, scale=math.sqrt(gamma)))
        self.layers = nn.ModuleList(layers)

    def forward(self, x):
        h = x / self.input_scale
        for layer in self.layers:
            h = layer(h)
        return h
