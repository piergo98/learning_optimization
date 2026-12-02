"""
Tests for the neural network training module (src/training.py).
"""
import numpy as np
import pytest
import torch

from src.training import (
    SwiLinNN,
    train_neural_network,
    evaluate_cost_functional,
    evaluate_cost_functional_batch,
    evaluate_gradient_batch,
)
from src.optimal_control import cost_numpy

N_PHASES = 20
N_INPUTS = 1
N_STATES = 3
N_OUT = N_PHASES * (N_INPUTS + 1)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


@pytest.fixture(scope="module")
def network():
    torch.manual_seed(0)
    net = SwiLinNN(layer_sizes=[N_STATES, 16, 16, N_OUT], n_phases=N_PHASES)
    return net.to(DEVICE)


def random_schedule(net, B, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = torch.randn(B, N_OUT, generator=g, dtype=torch.float64)
    return net.decode(out.to(DEVICE))


def test_forward_returns_output_and_activations(network):
    x = torch.randn(5, N_STATES, device=DEVICE)
    out, acts = network(x)
    assert out.shape == (5, N_OUT)
    assert isinstance(acts, list) and len(acts) > 0


def test_problem_is_paper_sec_VC(network):
    p = network.problem
    assert p.N == N_PHASES and p.n == 3 and p.m == 1
    assert p.T == pytest.approx(10.0)
    assert np.allclose(p.R, 0.1) and np.allclose(p.Q, np.eye(3))
    assert (p.u_lb, p.u_ub, p.delta_min, p.delta_max) == (-1.0, 1.0, 1e-8, 1.0)
    assert network.sys.time_horizon == pytest.approx(10.0)


def test_policy_is_feasible(network):
    u, d = network.policy(torch.randn(32, N_STATES, device=DEVICE) * 5)
    assert u.shape == (32, N_PHASES, 1) and d.shape == (32, N_PHASES)
    assert (u.abs() <= 1).all()
    assert (d >= 1e-8).all() and (d <= 1.0).all()
    assert torch.allclose(d.sum(-1), torch.full_like(d[:, 0], 10.0), atol=1e-9)


def test_wrong_output_size_rejected():
    with pytest.raises(ValueError):
        SwiLinNN(layer_sizes=[N_STATES, 8, 7], n_phases=N_PHASES)


def test_nonnegative_weights():
    net = SwiLinNN(layer_sizes=[N_STATES, 8, N_OUT], n_phases=N_PHASES, nonnegative_weights=[0])
    assert torch.all(net.layers[0].weight >= 0)
    with pytest.raises(ValueError):
        SwiLinNN(layer_sizes=[N_STATES, 8, N_OUT], n_phases=N_PHASES, nonnegative_weights=[5])


def test_all_cost_implementations_agree_with_paper_cost(network):
    """Regression test for the old factor-1/2 bug: legacy functions, SwiLin and CLQRTorch must agree."""
    u, d = random_schedule(network, 3, seed=1)
    x0 = torch.tensor(np.random.default_rng(0).uniform(-5, 5, (3, N_STATES)), device=DEVICE)
    J_ref = np.array([cost_numpy(network.problem, u[b].cpu().numpy(), d[b].cpu().numpy(), x0[b].cpu().numpy())
                      for b in range(3)])
    J_new = network.ocp.cost(u, d, x0).cpu().numpy()
    swi = network.sys
    J_batch = evaluate_cost_functional_batch(swi, u.float(), d.float(), x0.float()).cpu().numpy()
    J_single = np.array([evaluate_cost_functional(swi, u[b].float(), d[b].float(), x0[b].float()).item()
                         for b in range(3)])
    J_swilin = np.array([swi.cost_function(u[b].float(), d[b].float(), x0[b].float()).item() for b in range(3)])
    assert np.allclose(J_new, J_ref, rtol=1e-10)
    for J in (J_batch, J_single, J_swilin):      # float32 legacy code
        assert np.allclose(J, J_ref, rtol=2e-3)


def test_legacy_gradient_function_is_analytic_adjoint(network):
    u, d = random_schedule(network, 2, seed=2)
    x0 = torch.randn(2, N_STATES, device=DEVICE, dtype=torch.float64)
    gu, gd = evaluate_gradient_batch(network.sys, u, d, x0)
    ua, da = u.clone().requires_grad_(), d.clone().requires_grad_()
    network.ocp.cost(ua, da, x0).sum().backward()
    assert torch.allclose(gu.to(DEVICE), ua.grad, rtol=1e-4, atol=1e-6)   # legacy SwiLin matrices are float32
    assert torch.allclose(gd.to(DEVICE), da.grad, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("gradient", ["analytic", "autograd"])
def test_short_training_reduces_loss(gradient):
    torch.manual_seed(0)
    net = SwiLinNN(layer_sizes=[N_STATES, 16, 16, N_OUT], n_phases=N_PHASES)
    X_train = torch.empty(256, N_STATES).uniform_(-1.0, 1.0)
    _, history = train_neural_network(
        network=net, X_train=X_train, optimizer='adam', learning_rate=1e-2,
        n_epochs=15, batch_size=256, device=DEVICE, verbose=False, gradient=gradient,
    )
    losses = history['train_loss']
    assert len(losses) == 15 and np.all(np.isfinite(losses))
    assert losses[-1] < losses[0]


def test_analytic_and_autograd_training_steps_match():
    """One optimizer step with each gradient mode from identical weights gives identical weights."""
    X = torch.empty(64, N_STATES).uniform_(-2.0, 2.0)
    params = {}
    for mode in ("analytic", "autograd"):
        torch.manual_seed(3)
        net = SwiLinNN(layer_sizes=[N_STATES, 16, N_OUT], n_phases=N_PHASES)
        train_neural_network(network=net, X_train=X.clone(), optimizer='sgd', learning_rate=1e-3,
                             weight_decay=0.0, n_epochs=1, batch_size=64, device=DEVICE,
                             verbose=False, gradient=mode)
        params[mode] = net.get_flat_params().cpu()
    assert torch.allclose(params['analytic'], params['autograd'], rtol=1e-5, atol=1e-7)
