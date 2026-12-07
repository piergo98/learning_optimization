"""Falsification tests for the Lipschitz bound of src/lipschitz.py and of the decoder (they cannot prove it)."""
import numpy as np
import torch
from torch.func import jacrev, vmap

from src.lipschitz import LipschitzMLP, cayley
from src.optimal_control import decode_schedule, pannocchia_problem
from src.training import SwiLinNN

PROB = pannocchia_problem(40, delta_min=0.01, terminal="lyapunov")
S = torch.tensor((PROB.x0_box[1] - PROB.x0_box[0]) / 2, dtype=torch.float32)


def _scramble(net, seed, mag=3.0):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(mag * torch.randn(p.shape, generator=g))


def _jac_norm_normalized(f, x):
    """Spectral norm of d f / d x~ with x = S x~."""
    J = vmap(jacrev(lambda xx: f(xx[None])[0]))(x)          # (B, out, n)
    return torch.linalg.matrix_norm(J * S, ord=2)


def test_cayley_is_orthogonal():
    W = torch.randn(7, 12, dtype=torch.float64)
    Q = cayley(W)
    assert torch.allclose(Q @ Q.T, torch.eye(7, dtype=torch.float64), atol=1e-10)
    W = torch.randn(12, 7, dtype=torch.float64)
    Q = cayley(W)
    assert torch.allclose(Q.T @ Q, torch.eye(7, dtype=torch.float64), atol=1e-10)


def test_bound_holds_on_samples_for_random_parameters():
    torch.manual_seed(0)
    for act in ('tanh', 'relu'):
        for gamma in (1.0, 10.0):
            for seed in range(3):
                net = LipschitzMLP(3, [64, 64], 80, gamma, S, act)
                _scramble(net, seed)
                x = (torch.rand(512, 3) * 2 - 1) * S * 2
                assert _jac_norm_normalized(net, x).max() <= gamma * (1 + 1e-4)
                xa, xb = x[:256], x[256:]
                ratio = (net(xa) - net(xb)).norm(dim=1) / ((xa - xb) / S).norm(dim=1)
                assert ratio.max() <= gamma * (1 + 1e-4)


def test_bound_holds_against_adversarial_search():
    torch.manual_seed(1)
    gamma = 5.0
    net = LipschitzMLP(3, [32, 32], 20, gamma, S, 'tanh')
    _scramble(net, 7, mag=5.0)
    x = ((torch.rand(64, 3) * 2 - 1) * S).requires_grad_(True)
    v = torch.randn(64, 3, requires_grad=True)
    opt = torch.optim.Adam([x, v], lr=0.05)
    best = 0.0
    for _ in range(300):
        d = v / v.norm(dim=1, keepdim=True) * S * 1e-3     # small step in normalized units 1e-3
        ratio = (net(x + d) - net(x)).norm(dim=1) / 1e-3
        best = max(best, ratio.max().item())
        opt.zero_grad(); (-ratio.sum()).backward(); opt.step()
    assert best <= gamma * (1 + 1e-3)
    assert best > 0.2 * gamma            # the search found steep points: the test is not vacuous


def test_decoder_is_nonexpansive():
    """||(u, delta)_a - (u, delta)_b|| <= ||logits_a - logits_b|| (tanh: 1, durations: (dmax-dmin)/4 < 1)."""
    g = torch.Generator().manual_seed(3)
    la = 4 * torch.randn(500, 80, generator=g, dtype=torch.float64)
    lb = la + 0.5 * torch.randn(500, 80, generator=g, dtype=torch.float64)
    ua, da = decode_schedule(la, PROB); ub, db = decode_schedule(lb, PROB)
    dz = torch.cat([(ua - ub).reshape(500, -1), da - db], 1).norm(dim=1)
    assert torch.all(dz <= (la - lb).norm(dim=1) * (1 + 1e-9))


def test_network_with_bound_and_zero_input_at_origin():
    torch.manual_seed(2)
    net = SwiLinNN([3, 64, 64, 80], activation='tanh', problem=PROB, zero_u_at_origin=True, lipschitz_gamma=10.0)
    _scramble(net, 4)
    u, d = net.policy(torch.zeros(1, 3))
    assert torch.all(u == 0)
    x = (torch.rand(400, 3) * 2 - 1) * S
    with torch.no_grad():
        ua, da = net.policy(x[:200]); ub, db = net.policy(x[200:])
    dz = torch.cat([(ua - ub).reshape(200, -1), da - db], 1).norm(dim=1)
    dx = ((x[:200] - x[200:]) / S).norm(dim=1).double()
    assert torch.all(dz <= 10.0 * dx * (1 + 1e-4))


# ---------------------------------------------------------------- clipping decoder (projection layer)

def _random_logits(n, seed, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    u = 2 * scale * torch.randn(n, 40, generator=g, dtype=torch.float64)
    b = 0.25 + scale * 0.6 * torch.randn(n, 40, generator=g, dtype=torch.float64)   # around T/N
    return torch.cat([u, b], 1)


def test_clip_decoder_is_feasible_and_is_the_projection():
    lg = _random_logits(300, 5)
    u, d = decode_schedule(lg, PROB, kind='clip')
    assert torch.all(u.abs() <= 1) and torch.allclose(u[(lg[:, :40].abs() < 1)[..., None].expand_as(u)],
                                                       lg[:, :40][lg[:, :40].abs() < 1])
    assert torch.allclose(d.sum(1), torch.full((300,), PROB.T, dtype=torch.float64), atol=1e-12)
    assert torch.all(d >= PROB.delta_min - 1e-12) and torch.all(d <= PROB.delta_max + 1e-12)
    # optimality (KKT) of the Euclidean projection: b - delta is the same constant nu on free components,
    # >= nu where delta = hi, <= nu where delta = lo
    b = lg[:, 40:]
    r = b - d
    free = (d > PROB.delta_min + 1e-9) & (d < PROB.delta_max - 1e-9)
    for i in range(300):
        nu = r[i][free[i]]
        assert free[i].any() and (nu.max() - nu.min()) < 1e-10
        nu = nu.mean()
        assert torch.all(r[i][d[i] >= PROB.delta_max - 1e-9] >= nu - 1e-10)
        assert torch.all(r[i][d[i] <= PROB.delta_min + 1e-9] <= nu + 1e-10)
    # a feasible input is left unchanged
    d2 = decode_schedule(torch.cat([lg[:, :40].clamp(-1, 1), d], 1), PROB, kind='clip')[1]
    assert torch.allclose(d2, d, atol=1e-12)


def test_clip_decoder_gradient_matches_finite_differences():
    lg = _random_logits(4, 6).requires_grad_(True)
    w = torch.randn(4, 80, dtype=torch.float64)
    f = lambda z: (torch.cat([t.reshape(4, -1) for t in decode_schedule(z, PROB, kind='clip')], 1) * w).sum()
    f(lg).backward()
    eps = 1e-6
    for j in list(range(0, 40, 7)) + list(range(40, 80, 5)):
        e = torch.zeros_like(lg); e[:, j] = eps
        fd = (f(lg.detach() + e) - f(lg.detach() - e)) / (2 * eps)
        # the sum over rows equals the sum of per-row directional derivatives
        assert abs(fd.item() - lg.grad[:, j].sum().item()) < 1e-6


def test_clip_decoder_is_nonexpansive():
    la = _random_logits(500, 8, scale=2.0)
    lb = la + 0.3 * _random_logits(500, 9) - 0.3 * 0.25
    ua, da = decode_schedule(la, PROB, kind='clip'); ub, db = decode_schedule(lb, PROB, kind='clip')
    dz = torch.cat([(ua - ub).reshape(500, -1), da - db], 1).norm(dim=1)
    assert torch.all(dz <= (la - lb).norm(dim=1) * (1 + 1e-9))


def test_network_with_clip_decoder():
    torch.manual_seed(3)
    net = SwiLinNN([3, 64, 64, 80], activation='tanh', problem=PROB, zero_u_at_origin=True,
                   lipschitz_gamma=10.0, decoder='clip')
    _scramble(net, 5)
    u, d = net.policy(torch.zeros(1, 3))
    assert torch.all(u == 0) and abs(d.sum().item() - PROB.T) < 1e-9
    x = (torch.rand(400, 3) * 2 - 1) * S
    with torch.no_grad():
        ua, da = net.policy(x[:200]); ub, db = net.policy(x[200:])
    dz = torch.cat([(ua - ub).reshape(200, -1), da - db], 1).norm(dim=1)
    dx = ((x[:200] - x[200:]) / S).norm(dim=1).double()
    assert torch.all(dz <= 10.0 * dx * (1 + 1e-4))


def test_cached_inference_matches_and_is_invalidated():
    """The eval-mode cache of the sandwich matrices gives the same output, and is cleared by train()/eval() and by
    load_state_dict (a stale cache would silently use old weights)."""
    import torch
    from src.lipschitz import LipschitzMLP
    torch.manual_seed(0)
    net = LipschitzMLP(3, [16, 16], 5, 10.0, torch.ones(3))
    x = torch.randn(7, 3)
    net.eval()
    with torch.no_grad():
        y_ref = net(x)
        y_cached = net(net.input_scale * 0 + x)                 # second call uses the cache
    assert torch.allclose(y_ref, y_cached)
    other = LipschitzMLP(3, [16, 16], 5, 10.0, torch.ones(3))
    net.load_state_dict(other.state_dict())
    with torch.no_grad():
        assert torch.allclose(net(x), other.eval()(x))
    net.train()
    opt = torch.optim.SGD(net.parameters(), lr=0.1)
    net(x).sum().backward()
    opt.step()
    net.eval()
    with torch.no_grad():
        y_new = net(x)
    net.train()
    assert torch.allclose(y_new, net(x).detach(), atol=1e-6)    # uncached training-mode output agrees
