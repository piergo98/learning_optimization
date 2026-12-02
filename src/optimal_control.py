"""Shared differentiable OCSLC objective and feasible policy parameterization.

The objective is 1/2 integral(x'Qx + u'Ru) dt + 1/2 x(T)'E x(T).
The fixed mode order cycles through the loaded model. No state constraints or
reference tracking are implied. ``exponential='ocslc'`` reproduces the external
package's finite Taylor approximation; ``exact`` uses torch.matrix_exp.
"""
import torch


def matrix_exp(swi, matrix):
    if swi.exponential == 'exact':
        return torch.linalg.matrix_exp(matrix)
    # Deliberately mirror OCSLC's term count, including its horizon-only bound.
    from math import factorial
    count = 100
    error = swi.time_horizon ** 6 / factorial(6)
    for k in range(7, 100):
        if error < 1e-6:
            count = k
            break
        error *= swi.time_horizon / k
    result = torch.eye(matrix.shape[-1], dtype=matrix.dtype, device=matrix.device).expand_as(matrix)
    term = result
    for k in range(1, count + 1):
        term = term @ matrix / k
        result = result + term
    return result


def evaluate_cost(swi, u, durations, x0, return_states=False):
    """Batched cost; arguments have shapes (B,N,m), (B,N), (B,n)."""
    if swi.propagation != 'exp':
        raise NotImplementedError("The differentiable OCP supports propagation='exp' only")
    batch, phases, inputs = u.shape
    n = swi.n_states
    if (phases, inputs) != (swi.n_phases, swi.n_inputs):
        raise ValueError("Control dimensions do not match system")
    d = durations.to(u).reshape(batch, phases)
    x = x0.to(u).reshape(batch, n, 1)
    Q, R, terminal = (v.to(u) for v in (swi.Q, swi.R, swi.E_term))
    cost = u.sum(dim=(1, 2)) * 0  # retain an empty-input derivative for autonomous systems
    states = [x.squeeze(-1)]
    for i in range(phases):
        A = swi.A[i].to(u)
        B = swi.B[i].to(u) if inputs else u.new_zeros((n, 0))
        C = u.new_zeros((3*n + inputs, 3*n + inputs))
        C[:n, :n] = -A.T
        C[:n, n:2*n] = torch.eye(n, dtype=u.dtype, device=u.device)
        C[n:2*n, n:2*n] = -A.T
        C[n:2*n, 2*n:3*n] = Q
        C[2*n:3*n, 2*n:3*n] = A
        C[2*n:3*n, 3*n:] = B
        exp = matrix_exp(swi, d[:, i, None, None] * C)
        E = exp[:, 2*n:3*n, 2*n:3*n]
        L = E.transpose(-1, -2) @ exp[:, n:2*n, 2*n:3*n]
        running = (x.transpose(-1, -2) @ L @ x).reshape(batch)
        if inputs:
            ui = u[:, i, :, None]
            M = E.transpose(-1, -2) @ exp[:, n:2*n, 3*n:]
            K = B.T @ E.transpose(-1, -2) @ exp[:, :n, 3*n:]
            K = K + K.transpose(-1, -2)
            running = running + (2*x.transpose(-1, -2) @ M @ ui + ui.transpose(-1, -2) @ K @ ui).reshape(batch)
            running = running + (ui.transpose(-1, -2) @ R @ ui).reshape(batch) * d[:, i]
            x = E @ x + exp[:, 2*n:3*n, 3*n:] @ ui
        else:
            x = E @ x
        cost = cost + 0.5 * running
        states.append(x.squeeze(-1))
    cost = cost + 0.5 * (x.transpose(-1, -2) @ terminal @ x).reshape(batch)
    return (cost, torch.stack(states, dim=1)) if return_states else cost


class _BoundedDurations(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, horizon, lower, upper):
        n = logits.shape[-1]
        if abs(n * upper - horizon) < 1e-12 or abs(n * lower - horizon) < 1e-12:
            result = torch.full_like(logits, horizon/n)
            ctx.save_for_backward(torch.zeros_like(logits))
            return result
        # Solve sum lower+(upper-lower)*sigmoid(logit+shift) = T.
        centered = logits - logits.mean(dim=-1, keepdim=True)
        left = -centered.amax(dim=-1, keepdim=True) - 80
        right = -centered.amin(dim=-1, keepdim=True) + 80
        for _ in range(80):
            mid = (left + right) / 2
            total = (lower + (upper-lower) * torch.sigmoid(centered + mid)).sum(dim=-1, keepdim=True)
            left = torch.where(total < horizon, mid, left)
            right = torch.where(total < horizon, right, mid)
        sig = torch.sigmoid(centered + (left+right)/2)
        ctx.save_for_backward((upper-lower)*sig*(1-sig))
        return lower + (upper-lower)*sig

    @staticmethod
    def backward(ctx, grad):
        (weight,) = ctx.saved_tensors
        denom = weight.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(weight.dtype).tiny)
        return weight * (grad - (grad*weight).sum(dim=-1, keepdim=True)/denom), None, None, None


def bounded_durations(logits, horizon, lower, upper):
    return _BoundedDurations.apply(logits, horizon, lower, upper)
