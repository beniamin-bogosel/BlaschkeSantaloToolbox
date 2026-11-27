"""Projection F(x) = c with subgradient (piece) information, on the toy.

Toy outputs are minima of smooth pieces:
  a = min_{i in I, j in J} h_i / h_j,   b = min_{j in J} mean(h) / h_j
with I, J the near-arg-min / near-arg-max sets (relative tolerance tau).
Linear model of output c: y_c(d) = min_k (v_k + g_k . d).
Step (trust region |d|_inf <= Delta, box bounds):
  min_{d,t} sum_c (t_c - c_c)^2 + mu |d|^2
  s.t. output must increase (c_c > y_c):  v_k + g_k.d >= t_c   for all pieces k
       output must decrease:              t_c = v_k* + g_k*.d  (current arg-min piece)
A small convex QP per sample; accepted if the true residual decreases.
"""
import numpy as np
from scipy.optimize import minimize

LO = 0.1


def pieces(h, tau):
    """Values and gradients of the near-active pieces of a and b."""
    n = len(h)
    mx, mn = h.max(), h.min()
    I = np.flatnonzero(h <= mn * (1 + tau))
    J = np.flatnonzero(h >= mx * (1 - tau))
    m = h.mean()
    Pa = []
    for i in I:
        for j in J:
            g = np.zeros(n); g[i] += 1 / h[j]; g[j] -= h[i] / h[j] ** 2
            Pa.append((h[i] / h[j], g))
    Pb = []
    for j in J:
        g = np.full(n, 1 / (n * h[j])); g[j] -= m / h[j] ** 2
        Pb.append((m / h[j], g))
    return Pa, Pb


def F(h):
    return np.array([h.min() / h.max(), h.mean() / h.max()])


def step(h, c, Delta, tau, mu=1e-8):
    n = len(h)
    y = F(h)
    P = pieces(h, tau)
    cons = []
    for comp in range(2):
        Pc = P[comp]
        if c[comp] > y[comp]:                      # increase: all pieces
            for v, g in Pc:
                cons.append({"type": "ineq",
                             "fun": lambda z, v=v, g=g, comp=comp: v + g @ z[:n] - z[n + comp],
                             "jac": lambda z, g=g, comp=comp: np.r_[g, -np.eye(2)[comp]]})
        else:                                       # decrease: the active piece
            v, g = min(Pc, key=lambda vg: vg[0])
            cons.append({"type": "eq",
                         "fun": lambda z, v=v, g=g, comp=comp: v + g @ z[:n] - z[n + comp],
                         "jac": lambda z, g=g, comp=comp: np.r_[g, -np.eye(2)[comp]]})
    sc = 1.0 / max(np.sum((y - c) ** 2), 1e-24)      # scale: objective O(1)
    obj = lambda z: sc * (np.sum((z[n:] - c) ** 2) + mu * z[:n] @ z[:n])
    jac = lambda z: sc * np.r_[2 * mu * z[:n], 2 * (z[n:] - c)]
    lo = np.maximum(-Delta, LO - h)
    hi = np.minimum(Delta, 1.0 - h)
    z0 = np.r_[np.zeros(n), y]
    r = minimize(obj, z0, jac=jac, constraints=cons, method="SLSQP",
                 bounds=list(zip(lo, hi)) + [(None, None)] * 2, options=dict(maxiter=200, ftol=1e-16))
    return r.x[:n]


def project_bundle(h0, c, maxit=100, tau=0.02, Delta0=0.1):
    h, Delta = h0.copy(), Delta0
    res = np.linalg.norm(F(h) - c)
    for _ in range(maxit):
        d = step(h, c, Delta, tau)
        hn = np.clip(h + d, LO, 1.0)
        rn = np.linalg.norm(F(hn) - c)
        if rn < res:
            h, res = hn, rn
            Delta = min(2 * Delta, 0.5)
        else:
            Delta *= 0.25
        if res < 1e-10 or Delta < 1e-12:
            break
    return h, res
