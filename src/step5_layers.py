"""Step 5.4: output layers that make the network's plan valid by construction (decisions.md, 2026-12-04).

For fixed durations delta (from the network, after the capped-simplex projection) the valid inputs form the
convex set
    S(x0, delta) = { u : G u <= r  (state-limit rows, src/constraints.py),  u_lb <= u <= u_ub,
                         q(u) = (off + Q u)' E (off + Q u) <= alpha  (terminal set, x_N = off + Q u) }.
Two maps from the network's raw input output `a` to S, to be compared:

  * `project`: u = argmin_{u in S} 1/2 ||u - a||^2 (predictive safety filter inside the network). Identity on S.
    Solved per sample with qpOASES (CasADi); the terminal ellipsoid, if violated by the linear-constraint
    projection, is enforced exactly by bisection on its multiplier mu (the QP with Hessian I + mu Q'EQ).
    `elastic=True` (training): one slack t >= 0 on all rows, cost rho t + eps/2 t^2, so the layer is defined
    even when S is empty (t > 0 then; penalize t in the loss).
  * `gauge`: u = c + (||z||_inf / gamma(z)) z, z = clip(a, -1, 1), c = analytic centre of S (minimizer of
    -sum log slacks, batched damped Newton from a Chebyshev-type start), gamma the gauge of S - c (closed form:
    max of row ratios, box ratios and the ellipsoid root). One-to-one from the cube onto S if S has an interior.

Derivatives (both): exact implicit differentiation by the "one Newton step" identity: with z* solving
F(z*; theta) = 0 (optimality / centring conditions) computed without gradients, z_out = z* - J^+ F(z*; theta)
(J = dF/dz detached) has value z* and derivative -J^+ dF/dtheta, the implicit-function derivative. theta = (a,
rows, r, off, Q), which carry autograd from the network and from delta (rows and end map are differentiable in
delta). J^+ (pseudo-inverse) handles weakly active, linearly dependent rows (adjacent check points).

`guard`: if S(x0, delta) is empty (or has no interior, for the gauge), move delta toward the uniform grid,
delta = delta_c + lam (delta - delta_c), largest lam in [0, 1] found by bisection (lam = 0 works for every
x0 in X0 by construction of the dataset). No gradient through lam.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import casadi as ca
import numpy as np
import torch

from src.constraints import StateConstraints, uniform_grid


# ----------------------------------------------------------------------------------------------- constraint data
class SliceData:
    """Constraint data of S(x0, delta) for a batch, as torch tensors (with autograd from delta, x0)."""

    def __init__(self, sc: StateConstraints, delta: torch.Tensor, x0: torch.Tensor):
        p = sc.prob
        self.sc, self.N, self.m = sc, p.N, p.m
        G, r, off, Q = sc.rows_and_end_map(delta, x0)
        nz = G.detach().abs().amax((0, 2)) > 0                       # rows that depend on u (all but x0 rows)
        self.G, self.r = G[:, nz], r[:, nz]
        self.r_const = r[:, ~nz]                                      # x0 rows: need r_const >= 0
        self.lb = torch.as_tensor(np.tile(p.u_lb, p.N), dtype=torch.float64)
        self.ub = torch.as_tensor(np.tile(p.u_ub, p.N), dtype=torch.float64)
        self.alpha = sc.terminal_alpha
        if self.alpha is not None:
            self.off, self.Q = off, Q
            self.E = torch.as_tensor(p.E, dtype=torch.float64)

    def q(self, u, b=None):
        """Terminal function q(u) for sample b (or the batch)."""
        off, Q = (self.off, self.Q) if b is None else (self.off[b], self.Q[b])
        y = off + (Q @ u[..., None])[..., 0] if b is None else off + Q @ u
        return (y @ self.E * y).sum(-1)

    def const_ok(self):
        return (self.r_const.detach() >= -1e-12).all(1)


_QP_CACHE: Dict[Tuple, object] = {}


def _qp(nv: int, nrows: int):
    key = (nv, nrows)
    if key not in _QP_CACHE:
        _QP_CACHE[key] = ca.conic('qp', 'qpoases', {'h': ca.DM.ones(nv, nv).sparsity(),
                                                     'a': ca.DM.ones(nrows, nv).sparsity()},
                                  {'printLevel': 'none', 'error_on_fail': False})
    return _QP_CACHE[key]


# ----------------------------------------------------------------------------------------------- projection
def _project_one(a, G, r, lb, ub, r_const, term, elastic, rho, eps):
    """Numpy, one sample. Returns dict(w, lam_rows, lam_box, mu, ok, t)."""
    nu = len(a)
    if elastic:
        nv = nu + 1
        H = np.diag(np.r_[np.ones(nu), eps])
        g = np.r_[-a, rho]
        A = np.vstack([np.hstack([G, -np.ones((len(r), 1))]),
                       np.hstack([np.zeros((len(r_const), nu)), -np.ones((len(r_const), 1))])])
        uba = np.r_[r, r_const]
        lbx, ubx = np.r_[lb, 0.0], np.r_[ub, np.inf]
    else:
        if np.any(r_const < -1e-12):
            return dict(ok=False)
        nv, H, g, A, uba, lbx, ubx = nu, np.eye(nu), -a, G, r, lb, ub
    lba = -np.inf * np.ones_like(uba)
    solver = _qp(nv, A.shape[0])

    def solve(Hm, gm):
        res = solver(h=Hm, g=gm, a=A, lba=lba, uba=uba, lbx=lbx, ubx=ubx)
        return (np.array(res['x']).ravel(), np.array(res['lam_a']).ravel(), np.array(res['lam_x']).ravel(),
                bool(solver.stats()['success']))

    w, la, lx, ok = solve(H, g)
    mu = 0.0
    if ok and term is not None:
        off, Q, E, alpha = term
        qf = lambda w_: float((off + Q @ w_[:nu]) @ E @ (off + Q @ w_[:nu]))
        if qf(w) > alpha * (1 + 1e-10):
            HQ = np.zeros((nv, nv))
            HQ[:nu, :nu] = Q.T @ E @ Q
            gQ = np.zeros(nv)
            gQ[:nu] = Q.T @ E @ off
            # bracket mu, then regula falsi (Illinois) on f(mu) = q(u(mu)) - alpha (decreasing in mu)
            lo_mu, f_lo = 0.0, qf(w) - alpha
            hi_mu = 1.0
            while True:
                w2, *_ok = solve(H + hi_mu * HQ, g + hi_mu * gQ)
                f_hi = qf(w2) - alpha
                if _ok[-1] and f_hi <= 0:
                    break
                lo_mu, f_lo = hi_mu, f_hi
                hi_mu *= 4.0
                if hi_mu > 1e12:
                    return dict(ok=False)
            side = 0
            for _ in range(60):
                mid = (lo_mu * f_hi - hi_mu * f_lo) / (f_hi - f_lo)
                w2, *_r = solve(H + mid * HQ, g + mid * gQ)
                fm = qf(w2) - alpha
                if fm > 0:
                    lo_mu, f_lo = mid, fm
                    if side == -1:
                        f_hi *= 0.5
                    side = -1
                else:
                    hi_mu, f_hi = mid, fm
                    if side == 1:
                        f_lo *= 0.5
                    side = 1
                if -1e-10 * alpha <= f_hi <= 0 or hi_mu - lo_mu < 1e-12 * max(1.0, hi_mu):
                    break
            w, la, lx, ok = solve(H + hi_mu * HQ, g + hi_mu * gQ)
            mu = hi_mu
    t = float(w[nu]) if elastic else 0.0
    return dict(w=w, lam_rows=la, lam_box=lx, mu=mu, ok=ok, t=t)


def project(a: torch.Tensor, sd: SliceData, elastic: bool = False, rho: float = 1e4, eps: float = 1.0,
            act_tol: float = 1e-9):
    """a (B, N*m) raw inputs -> (u (B, N*m), info). Differentiable in a and in sd's tensors (implicit)."""
    B, nu = a.shape
    outs, ok, tvals = [], [], []
    with torch.no_grad():
        # exact shortcut: a strictly inside S -> projection = a, derivative = identity (no quadratic program)
        ad = a.detach().double()
        inside = (torch.einsum('brj,bj->br', sd.G.detach(), ad) - sd.r.detach()).amax(1) < 0
        inside &= ((ad - sd.ub).amax(1) < 0) & ((sd.lb - ad).amax(1) < 0)
        if sd.r_const.shape[1]:
            inside &= (sd.r_const.detach() >= 0).all(1)
        if sd.alpha is not None:
            inside &= sd.q(ad) < sd.alpha
    for b in range(B):
        if bool(inside[b]):
            outs.append(a[b].double())
            ok.append(True)
            tvals.append(torch.zeros((), dtype=torch.float64) + 0.0 * a[b].sum())
            continue
        term = None
        if sd.alpha is not None:
            term = (sd.off[b].detach().numpy(), sd.Q[b].detach().numpy(), sd.E.numpy(), sd.alpha)
        s = _project_one(a[b].detach().double().numpy(), sd.G[b].detach().numpy(), sd.r[b].detach().numpy(),
                         sd.lb.numpy(), sd.ub.numpy(), sd.r_const[b].detach().numpy(), term, elastic, rho, eps)
        if not s.get('ok', False):
            outs.append(torch.full((nu,), float('nan'), dtype=torch.float64))
            ok.append(False)
            tvals.append(float('nan'))
            continue
        w = _implicit_projection(a[b], sd, b, s, elastic, rho, eps, act_tol)
        outs.append(w[:nu])
        ok.append(True)
        tvals.append(w[nu] if elastic else torch.zeros((), dtype=torch.float64))
    if elastic:
        t = torch.stack([tv if torch.is_tensor(tv) else torch.tensor(tv, dtype=torch.float64) for tv in tvals])
    else:
        t = torch.tensor([0.0 if not torch.is_tensor(tv) and np.isnan(tv) else 0.0 for tv in tvals],
                         dtype=torch.float64)
    return torch.stack(outs), dict(ok=torch.tensor(ok), t=t)


def _implicit_projection(a_b, sd, b, s, elastic, rho, eps, act_tol):
    """One Newton step on the KKT conditions of the (elastic) projection, with autograd (see module docstring)."""
    nu = a_b.shape[0]
    w = torch.as_tensor(s['w'], dtype=torch.float64)
    nv = w.shape[0]
    G, r = sd.G[b], sd.r[b]
    rows = np.flatnonzero(np.abs(s['lam_rows']) > act_tol)
    nrow_G = G.shape[0]
    rows_G = rows[rows < nrow_G]
    rows_c = rows[rows >= nrow_G] - nrow_G
    # active rows as tensors: [G_act, -1 (elastic)] w <= r_act
    A_list, r_list = [], []
    if len(rows_G):
        Ga = G[rows_G]
        if elastic:
            Ga = torch.cat([Ga, -torch.ones(len(rows_G), 1, dtype=torch.float64)], 1)
        A_list.append(Ga)
        r_list.append(r[rows_G])
    if elastic and len(rows_c):
        Ac = torch.zeros(len(rows_c), nv, dtype=torch.float64)
        Ac[:, -1] = -1.0
        A_list.append(Ac)
        r_list.append(sd.r_const[b][rows_c])
    A_act = torch.cat(A_list, 0) if A_list else torch.zeros(0, nv, dtype=torch.float64)
    r_act = torch.cat(r_list, 0) if r_list else torch.zeros(0, dtype=torch.float64)
    lam = torch.as_tensor(s['lam_rows'][rows], dtype=torch.float64)
    box = np.flatnonzero(np.abs(s['lam_box']) > act_tol)
    nu_box = torch.as_tensor(s['lam_box'][box], dtype=torch.float64)
    lbx = torch.cat([sd.lb, torch.zeros(1, dtype=torch.float64)]) if elastic else sd.lb
    ubx = torch.cat([sd.ub, torch.full((1,), np.inf, dtype=torch.float64)]) if elastic else sd.ub
    bound = torch.where(torch.as_tensor(s['lam_box'][box] > 0), ubx[box], lbx[box])
    Hdiag = torch.ones(nv, dtype=torch.float64)
    if elastic:
        Hdiag[-1] = eps
    c = torch.cat([-a_b.double(), torch.full((1,), rho, dtype=torch.float64)]) if elastic else -a_b.double()
    mu = 0.5 * s['mu']            # QP term mu/2 q(u)  ->  multiplier of q(u) <= alpha is mu/2
    use_term = sd.alpha is not None and mu > 0

    def F(wv, lamv, nuv, muv, c_, A_, r_, off, Q):
        stat = Hdiag * wv + c_ + A_.T @ lamv
        if len(box):
            stat = stat.index_add(0, torch.as_tensor(box), nuv)
        parts_extra = []
        if use_term:
            y = off + Q @ wv[:nu]
            gq = torch.zeros(nv, dtype=torch.float64)
            gq = torch.cat([2 * Q.T @ (sd.E @ y), gq[nu:]])
            stat = stat + muv * gq
            parts_extra.append((y @ sd.E @ y - sd.alpha)[None])
        return torch.cat([stat, A_ @ wv - r_, wv[box] - bound] + parts_extra)

    zs = [w, lam, nu_box] + ([torch.tensor([mu], dtype=torch.float64)] if use_term else [])
    sizes = [z.shape[0] for z in zs]
    z0 = torch.cat(zs)
    off_b = sd.off[b] if use_term else None
    Q_b = sd.Q[b] if use_term else None

    def F_of_z(z, c_, A_, r_, off, Q):
        parts = torch.split(z, sizes)
        muv = parts[3][0] if use_term else 0.0
        return F(parts[0], parts[1], parts[2], muv, c_, A_, r_, off, Q)

    # J = dF/dz (detached), written out: [[H + mu Hq, A', S', gq], [A, 0, 0, 0], [S, 0, 0, 0], [gq', 0, 0, 0]]
    nz = z0.shape[0]
    Jn = np.zeros((nz, nz))
    Jn[:nv, :nv] = np.diag(Hdiag.numpy())
    na, nb = A_act.shape[0], len(box)
    An = A_act.detach().numpy()
    Jn[:nv, nv:nv + na] = An.T
    Jn[nv:nv + na, :nv] = An
    for k, i in enumerate(box):
        Jn[i, nv + na + k] = 1.0
        Jn[nv + na + k, i] = 1.0
    if use_term:
        Qn, En = Q_b.detach().numpy(), sd.E.numpy()
        y = off_b.detach().numpy() + Qn @ s['w'][:nu]
        gq = np.zeros(nv)
        gq[:nu] = 2 * Qn.T @ En @ y
        Jn[:nu, :nu] += mu * 2 * Qn.T @ En @ Qn
        Jn[:nv, -1] = gq
        Jn[-1, :nv] = gq
    Jp = torch.as_tensor(np.linalg.pinv(Jn), dtype=torch.float64)
    Fval = F_of_z(z0, c, A_act, r_act, off_b, Q_b)
    step = Jp @ Fval
    z_out = z0 - step
    return z_out[:nv]                      # u (and the elastic slack t, with its derivative)


# ----------------------------------------------------------------------------------------------- gauge
def _chebyshev_start(G, r, lb, ub, term_box, smax=1.0):
    """max s s.t. G_j u + s ||G_j|| <= r_j, lb + s <= u <= ub - s, (terminal inscribed box). Numpy, one sample."""
    nu = G.shape[1]
    norms = np.linalg.norm(G, axis=1)
    rows = [np.hstack([G, norms[:, None]])]
    ub_rows = [r]
    if term_box is not None:
        off, Q, h = term_box
        qn = np.linalg.norm(Q, axis=1)
        rows += [np.hstack([Q, qn[:, None]]), np.hstack([-Q, qn[:, None]])]
        ub_rows += [h - off, h + off]
    A = np.vstack(rows + [np.hstack([np.eye(nu), np.ones((nu, 1))]), np.hstack([-np.eye(nu), np.ones((nu, 1))])])
    uba = np.concatenate(ub_rows + [ub, -lb])
    solver = _qp(nu + 1, A.shape[0])
    H = 1e-9 * np.eye(nu + 1)
    res = solver(h=H, g=np.r_[np.zeros(nu), -1.0], a=A, lba=-np.inf * np.ones_like(uba), uba=uba,
                 lbx=np.r_[lb, -np.inf], ubx=np.r_[ub, smax])
    x = np.array(res['x']).ravel()
    return x[:nu], float(x[nu]), bool(solver.stats()['success'])


def _barrier_parts(u, G, r, lb, ub, term):
    """phi(u) = -sum log(r - Gu) - sum log(ub - u) - sum log(u - lb) - log(alpha - q(u)); returns slacks."""
    s_r = r - (G @ u[..., None])[..., 0]
    s_u, s_l = ub - u, u - lb
    s_t = None
    if term is not None:
        off, Q, E, alpha = term
        y = off + (Q @ u[..., None])[..., 0]
        s_t = alpha - (y @ E * y).sum(-1)
    return s_r, s_u, s_l, s_t


def _phi(u, G, r, lb, ub, term):
    s_r, s_u, s_l, s_t = _barrier_parts(u, G, r, lb, ub, term)
    val = -(torch.log(s_r).sum(-1) + torch.log(s_u).sum(-1) + torch.log(s_l).sum(-1))
    if s_t is not None:
        val = val - torch.log(s_t)
    return val


def _grad_hess(u, G, r, lb, ub, term):
    s_r, s_u, s_l, s_t = _barrier_parts(u, G, r, lb, ub, term)
    g = (G / s_r[..., None]).sum(-2) + 1 / s_u - 1 / s_l
    H = torch.einsum('bri,br,brj->bij', G, 1 / s_r ** 2, G) + torch.diag_embed(1 / s_u ** 2 + 1 / s_l ** 2)
    if term is not None:
        off, Q, E, alpha = term
        y = off + (Q @ u[..., None])[..., 0]
        gq = 2 * torch.einsum('bki,kl,bl->bi', Q, E, y)
        g = g + gq / s_t[..., None]
        H = H + torch.einsum('bi,bj->bij', gq, gq) / s_t[..., None, None] ** 2 \
            + 2 * torch.einsum('bki,kl,blj->bij', Q, E, Q) / s_t[..., None, None]
    return g, H


def analytic_centre(sd: SliceData, idx: torch.Tensor, start: torch.Tensor, iters: int = 60, tol: float = 1e-11):
    """Damped Newton (batched, no grad) for the analytic centre of S for samples idx, from strictly feasible
    `start` (B', N*m). Returns the centre (B', N*m)."""
    G, r = sd.G[idx].detach(), sd.r[idx].detach()
    lb, ub = sd.lb, sd.ub
    term = None
    if sd.alpha is not None:
        term = (sd.off[idx].detach(), sd.Q[idx].detach(), sd.E, sd.alpha)
    u = start.clone()
    for _ in range(iters):
        g, H = _grad_hess(u, G, r, lb, ub, term)
        step = -torch.linalg.solve(H, g[..., None])[..., 0]
        dec = -(g * step).sum(-1)
        if float(dec.max()) < tol:
            break
        t = torch.ones(u.shape[0], dtype=torch.float64)
        phi0 = _phi(u, G, r, lb, ub, term)
        for _ls in range(50):
            cand = u + t[:, None] * step
            s_r, s_u, s_l, s_t = _barrier_parts(cand, G, r, lb, ub, term)
            feas = (s_r > 0).all(-1) & (s_u > 0).all(-1) & (s_l > 0).all(-1)
            if s_t is not None:
                feas = feas & (s_t > 0)
            phic = torch.where(feas, _phi(torch.where(feas[:, None], cand, u), G, r, lb, ub, term),
                               torch.full_like(phi0, np.inf))
            good = feas & (phic <= phi0 - 0.25 * t * dec)
            if bool(good.all()):
                break
            t = torch.where(good, t, 0.5 * t)
        u = u + t[:, None] * step
    return u


def gauge(a: torch.Tensor, sd: SliceData, s_min: float = 1e-7):
    """a (B, N*m) raw -> u (B, N*m) in S, info. Samples whose S has no interior (Chebyshev s <= s_min) get NaN and
    ok = False (to be handled by the guard). Differentiable in a and sd's tensors (implicit centre)."""
    B, nu = a.shape
    lb, ub = sd.lb.numpy(), sd.ub.numpy()
    starts, ok, svals = [], [], []
    h = None
    if sd.alpha is not None:
        from src.constraints import inscribed_box
        h = inscribed_box(sd.E.numpy(), sd.alpha)
    for b in range(B):
        if not bool(sd.const_ok()[b]):
            starts.append(np.zeros(nu)); ok.append(False); svals.append(-np.inf)
            continue
        tb = None if h is None else (sd.off[b].detach().numpy(), sd.Q[b].detach().numpy(), h)
        u0, s, succ = _chebyshev_start(sd.G[b].detach().numpy(), sd.r[b].detach().numpy(), lb, ub, tb)
        starts.append(u0); ok.append(succ and s > s_min); svals.append(s)
    ok = torch.tensor(ok)
    u_out = torch.full((B, nu), float('nan'), dtype=torch.float64)
    idx = torch.nonzero(ok).flatten()
    if len(idx) == 0:
        return u_out, dict(ok=ok, s=torch.tensor(svals))
    c_star = analytic_centre(sd, idx, torch.as_tensor(np.array(starts), dtype=torch.float64)[idx])
    # implicit centre: c = c* - H^-1 grad phi(c*; theta), grad with autograd in theta
    G, r = sd.G[idx], sd.r[idx]
    term = None if sd.alpha is None else (sd.off[idx], sd.Q[idx], sd.E, sd.alpha)
    term_d = None if sd.alpha is None else (sd.off[idx].detach(), sd.Q[idx].detach(), sd.E, sd.alpha)
    with torch.no_grad():
        _, H = _grad_hess(c_star, G.detach(), r.detach(), sd.lb, sd.ub, term_d)
    g, _ = _grad_hess(c_star, G, r, sd.lb, sd.ub, term)
    c = c_star - torch.linalg.solve(H, g[..., None])[..., 0]
    # gauge of S - c in direction z
    z = a[idx].double().clamp(-1.0, 1.0)
    s_r, s_u, s_l, s_t = _barrier_parts(c, G, r, sd.lb, sd.ub, term)
    Gz = (G @ z[..., None])[..., 0]
    ratios = [Gz / s_r, z / s_u, -z / s_l]
    gam = torch.cat(ratios, -1).amax(-1)
    if term is not None:
        off, Q, E, alpha = term
        y = off + (Q @ c[..., None])[..., 0]
        Qz = (Q @ z[..., None])[..., 0]
        aa = (Qz @ E * Qz).sum(-1)
        bb = 2 * (y @ E * Qz).sum(-1)
        cc = -s_t                                                      # q(c) - alpha < 0
        root = (-bb + torch.sqrt(bb ** 2 - 4 * aa * cc)) / (2 * aa).clamp_min(1e-300)
        gam = torch.maximum(gam, torch.where(aa > 0, 1 / root, torch.zeros_like(gam)))
    zinf = z.abs().amax(-1)
    scale = torch.where(zinf > 0, zinf / gam.clamp_min(1e-300), torch.zeros_like(zinf))
    u_out = u_out.index_put((idx,), c + scale[:, None] * z)
    return u_out, dict(ok=ok, s=torch.tensor(svals))


# ----------------------------------------------------------------------------------------------- guard
def feasible(sc: StateConstraints, delta: torch.Tensor, x0: torch.Tensor, need_interior: bool,
             s_min: float = 1e-7) -> torch.Tensor:
    """Bool (B,): S(x0, delta) non-empty (projection) / has an interior (gauge). No grad."""
    with torch.no_grad():
        sd = SliceData(sc, delta, x0)
        B, nu = delta.shape[0], sd.G.shape[2]
        out = []
        h = None
        if sd.alpha is not None:
            from src.constraints import inscribed_box
            h = inscribed_box(sd.E.numpy(), sd.alpha)
        for b in range(B):
            if not bool(sd.const_ok()[b]):
                out.append(False)
                continue
            if need_interior:
                tb = None if h is None else (sd.off[b].numpy(), sd.Q[b].numpy(), h)
                _, s, succ = _chebyshev_start(sd.G[b].numpy(), sd.r[b].numpy(), sd.lb.numpy(), sd.ub.numpy(), tb)
                out.append(succ and s > s_min)
            else:
                term = None if sd.alpha is None else (sd.off[b].numpy(), sd.Q[b].numpy(), sd.E.numpy(), sd.alpha)
                s = _project_one(np.zeros(nu), sd.G[b].numpy(), sd.r[b].numpy(), sd.lb.numpy(), sd.ub.numpy(),
                                 sd.r_const[b].numpy(), term, False, 0.0, 0.0)
                out.append(bool(s.get('ok', False)))
        return torch.tensor(out)


def guard(sc: StateConstraints, delta: torch.Tensor, x0: torch.Tensor, need_interior: bool, iters: int = 10,
          anchor: torch.Tensor = None):
    """Durations with a valid (interior) input set: unchanged where feasible, else pulled toward an anchor by
    bisection on lam. Returns (delta_g, lam (B,)). No gradient through the pulled rows.

    anchor (B, N): durations known to admit a valid input for each state. Default: the uniform grid, valid for
    starting states in X0 (by construction of X0) but NOT in general for states reached in closed loop; there pass
    the shifted previous durations, which admit the shifted inputs (shift invariance of the rows)."""
    ok = feasible(sc, delta, x0, need_interior)
    lam = torch.ones(delta.shape[0], dtype=torch.float64)
    if bool(ok.all()):
        return delta, lam
    bad = torch.nonzero(~ok).flatten()
    if anchor is None:
        dc = torch.as_tensor(uniform_grid(sc.prob), dtype=torch.float64).expand(len(bad), -1)
    else:
        dc = torch.as_tensor(anchor, dtype=torch.float64)[bad]
    lo = torch.zeros(len(bad), dtype=torch.float64)
    hi = torch.ones(len(bad), dtype=torch.float64)
    d_bad = delta[bad].detach()
    x_bad = x0[bad].detach()
    if not bool(feasible(sc, dc, x_bad, need_interior).all()):
        raise RuntimeError("guard anchor infeasible for a state passed to the guard (uniform grid outside X0?)")
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        f = feasible(sc, dc + mid[:, None] * (d_bad - dc), x_bad, need_interior)
        lo = torch.where(f, mid, lo)
        hi = torch.where(f, hi, mid)
    lam[bad] = lo
    out = delta.clone()
    out[bad] = dc + lo[:, None] * (d_bad - dc)
    return out, lam
