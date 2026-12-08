"""Tests for src/step5_layers.py: validity, identity / boundary properties, implicit derivatives vs finite
differences."""
import warnings

import numpy as np
import pytest
import torch

from src.constrained_solver import ConstrainedSolver
from src.optimal_control import pannocchia_problem
from src.step5_layers import SliceData, feasible, gauge, guard, project

warnings.filterwarnings('ignore')
X = np.array([[0.55, -2.76, -5.51], [-0.8, -0.93, -5.66], [1.0, 1.0, 1.0]])


@pytest.fixture(scope="module")
def cs():
    return ConstrainedSolver(pannocchia_problem(40, delta_min=0.01, terminal='sampled', u_max=10, x2_limit=3.5))


def _delta(B, seed=0):
    rng = np.random.default_rng(seed)
    d = 0.01 + (10 - 0.4) * rng.dirichlet(np.ones(40) * 8, B)
    return torch.tensor(d)


def test_projection_valid_identity_and_optimal(cs):
    x0, d = torch.tensor(X), _delta(len(X))
    sd = SliceData(cs.sc, d, x0)
    a = torch.tensor(np.random.default_rng(1).uniform(-12, 12, (len(X), 40)))
    u, info = project(a, sd)
    assert bool(info['ok'].all())
    for b in range(len(X)):
        assert cs.check_plan(u[b].detach().numpy(), d[b].numpy(), X[b], tol=1e-8)['ok']
    # identity on valid inputs
    u2, _ = project(u.detach(), sd)
    assert float((u2 - u).abs().max()) < 1e-8
    # optimality: moving toward a along any valid direction cannot reduce the distance (spot check vs random
    # valid points: none is closer to a)
    rng = np.random.default_rng(2)
    for b in range(len(X)):
        for _ in range(20):
            cand = u[b].detach() + 0.05 * torch.tensor(rng.normal(size=40))
            ok = cs.check_plan(cand.numpy(), d[b].numpy(), X[b], tol=0)['ok']
            if ok:
                assert float((cand - a[b]).norm()) >= float((u[b] - a[b]).norm()) - 1e-9


def test_gauge_valid_centre_and_boundary(cs):
    x0, d = torch.tensor(X), _delta(len(X), 3)
    sd = SliceData(cs.sc, d, x0)
    z = torch.tensor(np.random.default_rng(4).uniform(-1, 1, (len(X), 40)))
    u, info = gauge(z, sd)
    assert bool(info['ok'].all())
    for b in range(len(X)):
        assert cs.check_plan(u[b].detach().numpy(), d[b].numpy(), X[b], tol=1e-9)['ok']
    z[:, 7] = -1.0                                                   # on the cube boundary -> on the edge of S
    u, _ = gauge(z, sd)
    for b in range(len(X)):
        v = cs.sc.violation(u[b:b + 1].detach().reshape(1, 40, 1), d[b:b + 1], x0[b:b + 1]).max().item()
        at_box = float(u[b].abs().max()) >= 10 - 1e-9
        q = float(SliceData(cs.sc, d[b:b + 1], x0[b:b + 1]).q(u[b:b + 1].detach())[0])
        at_terminal = abs(q - cs.sc.terminal_alpha) < 1e-9 * cs.sc.terminal_alpha
        assert abs(v) < 1e-9 or at_box or at_terminal


@pytest.mark.parametrize("layer", ["projection", "gauge"])
def test_layer_gradients_match_finite_differences(cs, layer):
    """d loss / d(raw output, durations) by the implicit step vs central finite differences."""
    x0 = torch.tensor(X[:2])
    d0 = _delta(2, 5)
    rng = np.random.default_rng(6)
    a0 = torch.tensor(rng.uniform(-12, 12, (2, 40)) if layer == "projection" else rng.uniform(-0.9, 0.9, (2, 40)))
    w = torch.tensor(rng.normal(size=(2, 40)))
    fn = project if layer == "projection" else gauge

    def loss(a, d):
        u, _ = fn(a, SliceData(cs.sc, d, x0))
        return (u * w).sum()

    a = a0.clone().requires_grad_(True)
    d = d0.clone().requires_grad_(True)
    loss(a, d).backward()
    eps = 1e-6
    for (tensor, grad, idxs) in ((a0, a.grad, [(0, 3), (1, 20), (0, 39)]), (d0, d.grad, [(0, 0), (1, 10), (0, 30)])):
        for idx in idxs:
            tp, tm = tensor.clone(), tensor.clone()
            tp[idx] += eps
            tm[idx] -= eps
            args_p = (tp, d0) if tensor is a0 else (a0, tp)
            args_m = (tm, d0) if tensor is a0 else (a0, tm)
            fd = (loss(*args_p) - loss(*args_m)).item() / (2 * eps)
            assert abs(fd - grad[idx].item()) <= 1e-4 * max(1.0, abs(fd)), (layer, idx, fd, grad[idx].item())


def test_guard_restores_feasibility(cs):
    """A duration vector with a very long first phase starting right next to the x2 limit is infeasible (x0 row
    margin); the guard pulls it toward the uniform grid until valid."""
    x0 = torch.tensor([[0.0, 3.45, 0.0]])
    d = torch.full((1, 40), (10 - 1.0) / 39, dtype=torch.float64)
    d[0, 0] = 1.0
    assert not bool(feasible(cs.sc, d, x0, need_interior=False)[0])
    dg, lam = guard(cs.sc, d, x0, need_interior=False)
    assert 0 <= float(lam[0]) < 1 and bool(feasible(cs.sc, dg, x0, need_interior=False)[0])
    assert abs(float(dg.sum()) - 10) < 1e-9


# A state reached in closed loop (border state 16 of benchmarks/results/step5_border, one step of the solver's
# plan) where the uniform grid admits NO valid input (x2 = 3.49 next to the limit), but the shifted durations of
# that plan do (shift invariance of the rows). Found by search on 2026-12-08; values copied to full precision.
_X1 = np.array([0.3677844331058112, 3.491898696822089, -3.147591061390304])
_ANCHOR = np.array([
    0.13674330586348915, 0.05801514245553272, 0.05252044746431865, 0.05232313868184292, 0.055195211475165824,
    0.06146544776609858, 0.0735404321458625, 0.10066952044767441, 0.3420661975928418, 0.052257059130335085,
    0.05525823523542988, 0.05998925644736548, 0.06735458697779638, 0.0855324253514082, 0.11894285997980834,
    0.3843118585914802, 0.2934444480234191, 0.36171333413031986, 0.33451725551359185, 0.3135387719162102,
    0.35319805165194124, 0.3799363516961028, 0.35439844506269774, 0.3476043248768741, 0.34224087346714105,
    0.3432268562970505, 0.35007322019439546, 0.36910416380073785, 0.34254731143588607, 0.35807650704632593,
    0.3506512251167541, 0.3817195284804049, 0.38027554056243845, 0.3765797925979896, 0.3875708378186749,
    0.34638006596880966, 0.36938599737853617, 0.3763981112527432, 0.3934469458052986, 0.03778691429920563])


def test_guard_anchored_at_shifted_durations(cs):
    """Closed-loop path of the guard (lemma on the network alone): where the uniform grid fails, the guard
    without an anchor must refuse, and the guard anchored at the shifted durations must return durations that
    sum to T and admit a valid input; the projection on them gives a plan that passes the independent check."""
    from src.constraints import uniform_grid
    x = torch.tensor(_X1[None])
    uni = torch.tensor(uniform_grid(cs.prob)[None])
    anchor = torch.tensor(_ANCHOR[None])
    assert abs(float(anchor.sum()) - cs.prob.T) < 1e-9
    assert not bool(feasible(cs.sc, uni, x, need_interior=False)[0])          # uniform grid fails here
    assert bool(feasible(cs.sc, anchor, x, need_interior=False)[0])           # shifted durations do not
    with pytest.raises(RuntimeError):
        guard(cs.sc, uni, x, need_interior=False)                             # default anchor = uniform grid
    for d in (uni, _delta(1, seed=3)):                                       # network-like durations
        dg, lam = guard(cs.sc, d, x, need_interior=False, anchor=anchor)
        assert 0 <= float(lam[0]) <= 1 and abs(float(dg.sum()) - cs.prob.T) < 1e-9
        assert bool(feasible(cs.sc, dg, x, need_interior=False)[0])
        a = torch.tensor(np.random.default_rng(0).uniform(-12, 12, (1, 40)))
        u, info = project(a, SliceData(cs.sc, dg, x))
        assert bool(info['ok'].all())
        assert cs.check_plan(u[0].detach().numpy(), dg[0].numpy(), _X1, tol=1e-8)['ok']
