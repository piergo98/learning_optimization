"""Step 5.5: training on the constrained Pannocchia problem (|u| <= 10, |x2| <= 3.5, terminal='sampled').

One network outputs the whole plan: raw output (a, b) -> delta = capped-simplex projection of b (clip decoder),
u from `a` by one of:
  --layer penalty    : u = clip(a, -10, 10); loss adds penalties on the state rows and the terminal set
                       (baseline: validity NOT guaranteed by the network).
  --layer projection : u = projection of a onto S(x0, delta) (elastic in training: slack t, loss adds w_t * t).
  --layer gauge      : u = gauge map of z = a / u_max onto S(x0, delta); samples whose S has no interior get the
                       duration guard (no gradient through it) and are counted.
Loss: mean J / (1/2 x0'E x0) (relative cost) over x0 from the fixed training set (data/step5/states.npz:
box ∩ X0, i.e. only states where a valid plan exists). Analytic cost gradient (adjoint); layer derivatives by
implicit differentiation (src/step5_layers.py). CPU (the GPU is unavailable in this session, decisions.md).

    OMP_NUM_THREADS=4 env -u PYTHONPATH venv/bin/python -m src.train_step5 --layer penalty --epochs 400
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings

import numpy as np
import torch

from src.constraints import StateConstraints
from src.optimal_control import capped_simplex_raw, clqr_cost, decode_schedule, pannocchia_problem
from src.step5_layers import SliceData, gauge, guard, project
from src.training import SwiLinNN

STEP5 = dict(N=40, delta_min=0.01, terminal='sampled', u_max=10.0, x2_limit=3.5)


def step5_problem():
    return pannocchia_problem(STEP5['N'], delta_min=STEP5['delta_min'], terminal=STEP5['terminal'],
                              u_max=STEP5['u_max'], x2_limit=STEP5['x2_limit'])


def build(hidden, activation='tanh', lipschitz_gamma=None):
    """lipschitz_gamma: sandwich network (src/lipschitz.py) with ||raw(x_a) - raw(x_b)|| <= gamma ||(x_a - x_b)/s||,
    s = half-widths of the starting box (bound on the raw output, before the layer)."""
    prob = step5_problem()
    return SwiLinNN([prob.n] + list(hidden) + [prob.N * (prob.m + 1)], n_phases=prob.N, activation=activation,
                    problem=prob, zero_u_at_origin=True, decoder='clip', lipschitz_gamma=lipschitz_gamma)


def plan(net, sc, x0, layer, elastic=True, with_guard=True, anchor=None):
    """x0 (B, n) float64 -> (u (B, N, m), delta (B, N), info). The network part runs in float32."""
    prob = net.problem
    N, m = prob.N, prob.m
    out, _ = net(x0.float())
    out = out.double()
    a = out[:, :N * m]
    _, delta = decode_schedule(out, prob, kind='clip')
    info = {}
    if layer == 'penalty':
        u = a.clamp(float(prob.u_lb[0]), float(prob.u_ub[0]))
        return u.reshape(-1, N, m), delta, info
    fn = project if layer == 'projection' else gauge
    kw = dict(elastic=elastic) if layer == 'projection' else {}
    a_in = a if layer == 'projection' else a / float(prob.u_ub[0])
    sd = SliceData(sc, delta, x0)
    u, li = fn(a_in, sd, **kw)
    info['guard_moved'] = 0
    if with_guard and not bool(li['ok'].all()):
        # duration guard only where the layer failed (S empty / no interior): pull delta toward the uniform grid
        bad = torch.nonzero(~li['ok']).flatten()
        dg, lam = guard(sc, delta[bad].detach(), x0[bad], need_interior=layer == 'gauge',
                        anchor=None if anchor is None else torch.as_tensor(anchor, dtype=torch.float64)[bad])
        u_b, li_b = fn(a_in[bad], SliceData(sc, dg, x0[bad]), **kw)
        u = u.index_put((bad,), u_b)
        delta = delta.index_put((bad,), dg)
        li['ok'] = li['ok'].index_put((bad,), li_b['ok'])
        if 't' in li:
            li['t'] = li['t'].index_put((bad,), li_b['t'])
        info['guard_moved'] = int((lam < 1).sum())
        sd = SliceData(sc, delta.detach(), x0)
    with torch.no_grad():
        # residuals of the constraint rows for the returned plan (reused by the closed-loop acceptance check,
        # so the rows are not recomputed): worst row/box violation, terminal function q, end state
        w = u.detach()
        viol = (torch.einsum('brj,bj->br', sd.G.detach(), w) - sd.r.detach()).amax(1)
        if sd.r_const.shape[1]:
            viol = torch.maximum(viol, (-sd.r_const.detach()).amax(1))
        viol = torch.maximum(viol, torch.maximum(w - sd.ub, sd.lb - w).amax(1))
        info['row_viol'] = viol
        if sd.alpha is not None:
            info['xN'] = sd.off.detach() + torch.einsum('bij,bj->bi', sd.Q.detach(), w)
            info['q'] = sd.q(w)
    if layer == 'projection':
        info['t'] = li['t']
    info['ok'] = li['ok']
    return u.reshape(-1, N, m), delta, info


def penalties(sc, u, delta, x0):
    """Mean of sum relu(rows) / limit and relu(q - alpha) / alpha (penalty baseline and diagnostics)."""
    v = sc.violation(u, delta, x0)
    pen = torch.relu(v).sum(1) / float(sc.ub.max())
    xN = net_rollout_end(sc, u, delta, x0)
    E = torch.as_tensor(sc.prob.E, dtype=torch.float64)
    q = torch.einsum('bi,ij,bj->b', xN, E, xN)
    pen = pen + torch.relu(q - sc.terminal_alpha) / sc.terminal_alpha
    return pen, v.amax(1), q


def net_rollout_end(sc, u, delta, x0):
    from src.optimal_control import CLQRTorch
    if not hasattr(sc, '_ocp'):
        sc._ocp = CLQRTorch(sc.prob)
    return sc._ocp.rollout(u, delta, x0)[:, -1]


def evaluate(net, sc, X, layer, chunk=500):
    """Relative and absolute cost, validity (rows, terminal) on states X (no grad)."""
    rel, J_all, vmax, qmax, ok_all, dead = [], [], [], [], [], []
    E = torch.as_tensor(net.problem.E, dtype=torch.float64)
    with torch.no_grad():
        for s in range(0, len(X), chunk):
            x0 = torch.as_tensor(X[s:s + chunk], dtype=torch.float64)
            u, d, info = plan(net, sc, x0, layer, elastic=False)
            J = net.ocp.cost(u, d, x0)
            ref = 0.5 * torch.einsum('bi,ij,bj->b', x0, E, x0).clamp_min(1e-12)
            _, v, q = penalties(sc, u, d, x0)
            rel.append(J / ref); J_all.append(J); vmax.append(v); qmax.append(q)
            dead.append((d <= net.problem.delta_min * (1 + 1e-9)).double().sum(1))
    rel, J_all, vmax, qmax = map(torch.cat, (rel, J_all, vmax, qmax))
    valid = (vmax <= 1e-8) & (qmax <= sc.terminal_alpha * (1 + 1e-8))
    return dict(rel=float(rel[torch.isfinite(rel)].mean()), J=J_all.numpy(), valid_share=float(valid.double().mean()),
                max_row=float(vmax.max()), nan=int((~torch.isfinite(J_all)).sum()),
                dead=float(torch.cat(dead).mean()))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--layer', choices=['penalty', 'projection', 'gauge'], default='penalty')
    ap.add_argument('--hidden', type=int, nargs='+', default=[256, 256, 256])
    ap.add_argument('--epochs', type=int, default=400)
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--per-epoch', type=int, default=20000, help='training states used per epoch (random subset)')
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--pen-weight', type=float, default=10.0, help='penalty baseline: weight of the violation term')
    ap.add_argument('--slack-weight', type=float, default=10.0, help='projection: weight of the elastic slack')
    ap.add_argument('--revive-weight', type=float, default=0.0,
                    help='weight of mean sum relu(delta_min - y) (y = raw duration before clipping): revives '
                         'durations stuck at delta_min (zero gradient through the clip)')
    ap.add_argument('--init-from', default=None)
    ap.add_argument('--n-val', type=int, default=500)
    ap.add_argument('--val-every', type=int, default=10)
    ap.add_argument('--name', required=True)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--data', default='data/step5/states.npz')
    ap.add_argument('--lipschitz', type=float, default=None, help='Lipschitz bound gamma of the raw output')
    args = ap.parse_args(argv)
    warnings.filterwarnings('ignore')
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    data = np.load(args.data)
    Xtr, Xval = data['train'], data['val'][:args.n_val]
    net = build(args.hidden, lipschitz_gamma=args.lipschitz)
    if args.init_from:
        net.load_state_dict(torch.load(args.init_from))
    sc = StateConstraints(net.problem, n_check=int(data['n_check']))
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.01)
    E = torch.as_tensor(net.problem.E, dtype=torch.float64)
    meta = dict(N=40, delta_min=STEP5['delta_min'], terminal=STEP5['terminal'], u_max=STEP5['u_max'],
                x2_limit=STEP5['x2_limit'], layer_sizes=net.layer_sizes, activation='tanh', zero_u_at_origin=True,
                decoder_kind='clip', step5_layer=args.layer, lipschitz_gamma=args.lipschitz, n_check=int(data['n_check']), args=vars(args))
    os.makedirs('models', exist_ok=True)
    os.makedirs(f'logs/{args.name}', exist_ok=True)
    hist, best = [], np.inf
    t_start = time.perf_counter()
    for ep in range(args.epochs):
        net.train()
        idx = rng.permutation(len(Xtr))[:args.per_epoch]
        stats = dict(loss=0.0, rel=0.0, pen=0.0, t=0.0, rev=0.0, guard=0, n=0)
        for s in range(0, len(idx), args.batch):
            x0 = torch.as_tensor(Xtr[idx[s:s + args.batch]], dtype=torch.float64)
            u, d, info = plan(net, sc, x0, args.layer, with_guard=args.layer == 'gauge')
            rev = None
            if args.revive_weight > 0:
                out_raw, _ = net(x0.float())
                y = capped_simplex_raw(out_raw[:, net.problem.N * net.problem.m:], net.problem)
                rev = torch.relu(net.problem.delta_min - y).sum(1).mean()
            okm = info['ok'] if 'ok' in info else torch.ones(len(x0), dtype=torch.bool)
            J = clqr_cost(net.ocp, u[okm], d[okm], x0[okm], gradient='analytic')
            ref = 0.5 * torch.einsum('bi,ij,bj->b', x0[okm], E, x0[okm]).clamp_min(1e-12)
            rel = (J / ref).mean()
            loss = rel
            if args.layer == 'penalty' and args.pen_weight > 0:
                pen, _, _ = penalties(sc, u, d, x0)
                loss = loss + args.pen_weight * pen.mean()
                stats['pen'] += float(pen.mean()) * len(x0)
            elif args.layer == 'projection':
                tt = info['t'][okm]                 # elastic slack, differentiable (implicit step)
                loss = loss + args.slack_weight * tt.mean()
                stats['t'] += float(tt.detach().sum())
            if rev is not None:
                loss = loss + args.revive_weight * rev
                stats['rev'] += float(rev) * len(x0)
            stats['guard'] += info.get('guard_moved', 0)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            opt.step()
            stats['loss'] += float(loss) * len(x0)
            stats['rel'] += float(rel) * len(x0)
            stats['n'] += len(x0)
        sched.step()
        row = dict(epoch=ep, loss=stats['loss'] / stats['n'], rel=stats['rel'] / stats['n'],
                   pen=stats['pen'] / stats['n'], rev=stats['rev'] / stats['n'], slack_sum=stats['t'], guard=stats['guard'],
                   time=time.perf_counter() - t_start)
        if ep % args.val_every == 0 or ep == args.epochs - 1:
            net.eval()
            ev = evaluate(net, sc, Xval, args.layer)
            row.update(val_rel=ev['rel'], val_valid=ev['valid_share'], val_max_row=ev['max_row'], val_nan=ev['nan'],
                       val_dead=ev['dead'])
            # selection: lowest validation cost among checkpoints with every validation plan valid (for the
            # penalty baseline: lowest cost + 100 * invalid share)
            score = ev['rel'] + (0.0 if args.layer != 'penalty' else 100.0 * (1 - ev['valid_share']))
            if args.layer != 'penalty' and ev['valid_share'] < 1:
                score = np.inf
            if score < best:
                best = score
                torch.save(net.state_dict(), f'models/{args.name}.pt')
                meta['best_epoch'] = ep
                meta['best_val'] = ev
                meta['best_val'].pop('J')
                with open(f'models/{args.name}.json', 'w') as fh:
                    json.dump(meta, fh, indent=1)
        hist.append(row)
        print(json.dumps(row), flush=True)
        with open(f'logs/{args.name}/history.json', 'w') as fh:
            json.dump(hist, fh)


if __name__ == '__main__':
    main()
