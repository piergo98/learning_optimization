# Numerical check of the closed-form CLQR cost with non-uniform ZOH grid
# and of the gradient formulas of Gori et al. (Theorem 2), with a NON-diagonal R.
import numpy as np
from scipy.linalg import expm
rng = np.random.default_rng(0)
n, m, N, T = 3, 2, 5, 2.0
A = rng.normal(size=(n, n)); B = rng.normal(size=(n, m))
Q = np.eye(n); E = 2*np.eye(n)
R = np.array([[1.0, 0.4], [0.4, 0.8]])          # non-diagonal, R > 0
x0 = rng.normal(size=n)
u = rng.normal(size=(N, m)); d = rng.dirichlet(np.ones(N))*T

def interval(x, uj, dj):
    """exact x(dj) and exact 0.5*int_0^dj (x'Qx + u'Ru) dt via Van Loan"""
    Ah = np.zeros((n+1, n+1)); Ah[:n, :n] = A; Ah[:n, n] = B@uj
    Qh = np.zeros((n+1, n+1)); Qh[:n, :n] = Q
    Z = np.block([[-Ah.T, Qh], [np.zeros_like(Ah), Ah]])
    eZ = expm(Z*dj); Phi = eZ[n+1:, n+1:]; Gram = Phi.T @ eZ[:n+1, n+1:]
    xh = np.append(x, 1.0)
    return (Phi@xh)[:n], 0.5*xh@Gram@xh + 0.5*uj@R@uj*dj, Phi, Ah

def J(u, d):
    x, c = x0.copy(), 0.0
    for j in range(N):
        x, cj, _, _ = interval(x, u[j], d[j]); c += cj
    return c + 0.5*x@E@x

# closed-form gradient w.r.t. delta_j (Gori eq. 24): 0.5 u'Ru + xh_{j+1}' C_j xh_{j+1}
def grad_delta():
    # backward recursion S_j  (S_N = 0.5*Eh)
    xs, Phis, Ahs = [x0.copy()], [], []
    for j in range(N):
        x, _, P, Ah = interval(xs[-1], u[j], d[j]); xs.append(x); Phis.append(P); Ahs.append(Ah)
    S = [None]*(N+1); Eh = np.zeros((n+1, n+1)); Eh[:n, :n] = E; S[N] = 0.5*Eh
    for j in reversed(range(N)):
        # S_j = T_j + Phi' S_{j+1} Phi ; T_j from Van Loan
        Qh = np.zeros((n+1, n+1)); Qh[:n, :n] = Q
        Z = np.block([[-Ahs[j].T, Qh], [np.zeros_like(Ahs[j]), Ahs[j]]]); eZ = expm(Z*d[j])
        Tj = 0.5*Phis[j].T @ eZ[:n+1, n+1:]
        S[j] = Tj + Phis[j].T@S[j+1]@Phis[j]
    Qh = np.zeros((n+1, n+1)); Qh[:n, :n] = Q
    g = []
    for j in range(N):
        C = 0.5*Qh + Ahs[j].T@S[j+1] + S[j+1]@Ahs[j]     # Gamma_j = Ah_j
        xh = np.append(xs[j+1], 1.0)
        g.append(0.5*u[j]@R@u[j] + xh@C@xh)
    return np.array(g), S

eps = 1e-6
gd_fd = np.array([(J(u, d+eps*np.eye(N)[j]) - J(u, d-eps*np.eye(N)[j]))/(2*eps) for j in range(N)])
gd_cf, S = grad_delta()
print("closed-form J  (G0 + xh0'S0xh0):", 0.5*sum(u[j]@R@u[j]*d[j] for j in range(N)) + np.append(x0,1)@S[0]@np.append(x0,1))
print("simulated   J                 :", J(u, d))
print("dJ/ddelta  max abs err (eq.24):", np.max(np.abs(gd_fd-gd_cf)))

# input-energy part of dJ/du_jk: Gori write u_jk R_kk delta_j ; correct term is (R u_j)_k delta_j
def Ju_energy(u): return 0.5*sum(u[j]@R@u[j]*d[j] for j in range(N))
fd = np.array([[(Ju_energy(u+eps*np.eye(N*m)[j*m+k].reshape(N,m)) - Ju_energy(u-eps*np.eye(N*m)[j*m+k].reshape(N,m)))/(2*eps) for k in range(m)] for j in range(N)])
gori = np.array([[u[j,k]*R[k,k]*d[j] for k in range(m)] for j in range(N)])
corr = np.array([(R@u[j])*d[j] for j in range(N)])
print("energy-term grad err, Gori u_jk R_kk delta_j :", np.max(np.abs(fd-gori)))
print("energy-term grad err, (R u_j)_k delta_j       :", np.max(np.abs(fd-corr)))
