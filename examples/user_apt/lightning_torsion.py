"""Torsion of a convex polygon by the lightning method (numpy only).

    -Delta w = 1 in K,  w = 0 on the boundary,   T = int_K w.

Write w = u - v with v = eta^2/2, eta the coordinate across the narrowest
direction of the polygon (Delta v = 1 and |v| <= width^2/8 on the boundary,
so thin polygons do not suffer from cancellation), u harmonic with u = v on
the boundary, and approximate u = Re f by a rational function (Gopal &
Trefethen, 2019)

    f(z) = sum_j c_j / (z - p_j) + polynomial(z),

the polynomial in the Vandermonde-with-Arnoldi basis (Brubeck, Nakatsukasa &
Trefethen, 2021). The poles are
  - clustered exponentially at each corner, on the outward bisector, at
    distances l * exp(-4 (sqrt(N) - sqrt(j))), j = 1..N, l the longer
    adjacent edge (tapered);
  - "shadow" poles for thin polygons: across a narrow part, a corner
    influences the opposite side over the local width l, so a geometric
    cluster of poles is placed outside the edge hit by the inward bisector,
    at distances l * [0.05, 50] (when l < half the adjacent edges).
The real coefficients come from a least-squares fit of the boundary data at
points clustered at the corners and at the shadow points.

From the coefficients, without quadrature error:
    T = Re (1/2i) oint conj(z) f(z) dz - (1/2) int eta^2 dA
(Green's formula; for each pole the edge integral has a closed form, the
polynomial part is integrated exactly by Gauss-Legendre). The gradient with
respect to the vertices is Hadamard's formula
    dT = oint (d_n w)^2 V.n ds,     grad w = conj(f'(z)) - grad v,
with composite Gauss quadrature on each edge, graded towards the corners
(where d_n w vanishes) and the shadow points.

Error control: by the maximum principle, |T_exact - T| <= A max_boundary
|Re f - v|. The residual is measured between the sample points and the
bound A * residual / T is returned; the fits of LEVELS (8, 16, 40 poles per
corner) are tried until the bound is below tol (default 1e-4, the accuracy
of a typical FEM computation).

Typical cost with the default tol: 10-30 ms for hulls of 12 points, 0.1 s
for 24-gons; true relative error of T 1e-9..1e-6.
"""
import numpy as np

# Error bound (relative, A * residual / T) at which the fit is accepted;
# the bound is pessimistic: at N = 8 it reads 1e-5..3e-4 while the true
# relative error of T is 1e-9..7e-7 (gradient <= 2e-6) on hulls, 12- and
# 24-gons, thin rectangles and triangles. Pass tol=1e-9 for reference values.
TOL = 1e-4
LEVELS = [dict(N=8, shadow=(0.05, 50, 10)),     # fits tried in this order
          dict(N=16, shadow=(0.05, 50, 16)),
          dict(N=40, shadow=(0.02, 100, 24))]
SIGMA = 4.0                                  # tapering of the corner poles
SHADOW_RATIO = 0.5                           # thin: local width < ratio * edge


def _arnoldi(Z, n):
    """Vandermonde with Arnoldi on the points Z: basis values Q, Hessenberg H."""
    M = len(Z)
    Q = np.zeros((M, n + 1), complex)
    H = np.zeros((n + 1, n), complex)
    Q[:, 0] = 1
    for k in range(n):
        q = Z * Q[:, k]
        for j in range(k + 1):
            H[j, k] = Q[:, j].conj() @ q / M
            q = q - H[j, k] * Q[:, j]
        H[k + 1, k] = np.linalg.norm(q) / np.sqrt(M)
        Q[:, k + 1] = q / H[k + 1, k]
    return Q, H


def _polyval(H, Z, deriv=False):
    """The Arnoldi basis (and its derivative) at the points Z."""
    n = H.shape[1]
    W = np.zeros((len(Z), n + 1), complex)
    D = np.zeros((len(Z), n + 1), complex) if deriv else None
    W[:, 0] = 1
    for k in range(n):
        w = Z * W[:, k]
        for j in range(k + 1):
            w = w - H[j, k] * W[:, j]
        W[:, k + 1] = w / H[k + 1, k]
        if deriv:
            d = Z * D[:, k] + W[:, k]
            for j in range(k + 1):
                d = d - H[j, k] * D[:, j]
            D[:, k + 1] = d / H[k + 1, k]
    return (W, D) if deriv else W


class Lightning:
    """Lightning fit of the torsion problem on the convex polygon with
    complex vertices z (counter-clockwise, normalized to radius ~1)."""

    def __init__(self, z, N=24, shadow=(0.05, 50, 16), sigma=SIGMA, deg=None, over=3):
        self.z = z
        k = len(z)
        zn, zp = np.roll(z, -1), np.roll(z, 1)
        D = zn - z
        Ln, Lp = np.abs(D), np.abs(zp - z)
        self.nrm = nrm = -1j * D / Ln                       # outward normals
        # particular solution v = eta^2/2 across the narrowest direction
        wid = [np.max(((z[i] - z) * nrm[i].conj()).real) for i in range(k)]
        i0 = int(np.argmin(wid))
        self.nv = nrm[i0]
        self.zc = z[i0] - wid[i0] / 2 * self.nv
        # corner poles on the outward bisectors
        b = -(D / Ln + (zp - z) / Lp)
        flat = np.abs(b) < 1e-12
        b[flat] = nrm[flat]
        b = b / np.abs(b)
        loc = np.maximum(Ln, Lp)
        dist = np.exp(sigma * (np.sqrt(np.arange(1, N + 1)) - np.sqrt(N)))
        poles = [(z[:, None] + loc[:, None] * dist[None, :] * b[:, None]).ravel()]
        # shadow poles (thin polygons) and matching sample points / panels
        cos = (-b[:, None] * nrm[None, :].conj()).real      # inward bisector . n_j
        gap = -((z[:, None] - z[None, :]) * nrm[None, :].conj()).real
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.where(cos > 1e-14, gap / cos, np.inf)
        idx = np.arange(k)
        s[idx, idx] = s[idx, (idx - 1) % k] = np.inf         # not the adjacent edges
        j = np.argmin(s, axis=1)
        ell = s[idx, j]
        self.tshadow = [[] for _ in range(k)]                # sample parameters
        self.pshadow = [[] for _ in range(k)]                # panel breakpoints
        for i in np.flatnonzero(ell < SHADOW_RATIO * loc):
            q = z[i] - ell[i] * b[i]
            poles.append(q + ell[i] * np.geomspace(*shadow) * nrm[j[i]])
            tq = ((q - z[j[i]]) / D[j[i]]).real
            g = ell[i] / Ln[j[i]] * np.geomspace(shadow[0] / 4, shadow[1], 2 * over * shadow[2])
            tt = np.r_[tq, tq - g, tq + g]
            self.tshadow[j[i]].append(tt[(tt > 0) & (tt < 1)])
            g = ell[i] / Ln[j[i]] * np.geomspace(shadow[0] / 4, shadow[1], 12)
            tt = np.r_[tq, tq - g, tq + g]
            self.pshadow[j[i]].append(tt[(tt > 0) & (tt < 1)])
        self.poles = np.concatenate(poles)
        self.deg = deg = deg if deg is not None else max(10, int(np.ceil(1.5 * np.sqrt(k * N))))
        # boundary points: clustered at both ends of each edge and at the
        # shadow points; check points in between
        m = int(np.ceil(over * (N * k + deg + 1) / k))
        Zs, Zc = [], []
        for i in range(k):
            t = np.geomspace(min(dist[0] / 3 * loc[i] / Ln[i], 0.1), 0.5, m)
            t = np.unique(np.r_[0, t, 1 - t, 1, *self.tshadow[i]])
            Zs.append(z[i] + t[1:-1] * D[i])
            Zc.append(z[i] + (t[1:] + t[:-1]) / 2 * D[i])
        Zb, Zc = np.concatenate(Zs), np.concatenate(Zc)
        Q, self.H = _arnoldi(Zb, deg)
        B = np.hstack([1 / (Zb[:, None] - self.poles[None, :]), Q])
        A = np.hstack([B.real, -B.imag])                    # Re(c B) = a Re B - b Im B
        sc = np.linalg.norm(A, axis=0)
        sc[sc == 0] = 1
        sol = np.linalg.lstsq(A / sc, self.v(Zb), rcond=None)[0] / sc
        self.coef = sol[:B.shape[1]] + 1j * sol[B.shape[1]:]
        self.residual = np.abs(self.f(Zc).real - self.v(Zc)).max()
        self.area = 0.5 * np.sum(z.real * zn.imag - zn.real * z.imag)

    def eta(self, Z):
        return ((Z - self.zc) * self.nv.conj()).real

    def v(self, Z):
        return self.eta(Z) ** 2 / 2

    def f(self, Z, deriv=False):
        R = 1 / (Z[:, None] - self.poles[None, :])
        if deriv:
            W, Dw = _polyval(self.H, Z, True)
            return np.hstack([R, W]) @ self.coef, np.hstack([-R ** 2, Dw]) @ self.coef
        return np.hstack([R, _polyval(self.H, Z)]) @ self.coef

    def T(self):
        z, zn = self.z, np.roll(self.z, -1)
        D = zn - z
        Bz = D.conj() / D                                   # conj(z) = Az + Bz z on the edge
        Az = z.conj() - Bz * z
        P = self.poles[None, :]
        lg = np.log((zn[:, None] - P) / (z[:, None] - P))   # |arg| < pi: p is off the segment
        Ipole = ((Az[:, None] + Bz[:, None] * P) * lg + (Bz * D)[:, None]).sum(0)
        xg, wg = np.polynomial.legendre.leggauss(self.deg // 2 + 2)
        Zg = z[:, None] + (xg + 1)[None, :] / 2 * D[:, None]
        W = _polyval(self.H, Zg.ravel()).reshape(len(z), len(xg), -1)
        Ipoly = np.einsum("et,etm->m", (wg / 2)[None, :] * Zg.conj() * D[:, None], W)
        int_f = ((np.r_[Ipole, Ipoly] @ self.coef) / 2j).real
        r = (z - self.zc) * self.nv.conj()                  # eta = Re r
        x, y = r.real, r.imag
        xn, yn = np.roll(x, -1), np.roll(y, -1)
        int_eta2 = np.sum((x * yn - xn * y) * (x * x + x * xn + xn * xn)) / 12
        return int_f - int_eta2 / 2

    def grad(self, nq=10, levels=16):
        """dT/d(vertex) as complex numbers gx + i gy."""
        z, zn = self.z, np.roll(self.z, -1)
        D = zn - z
        L = np.abs(D)
        xg, wg = np.polynomial.legendre.leggauss(nq)
        g = 0.5 * 2.0 ** -np.arange(levels, 0, -1)
        G0 = np.zeros(len(z), complex)
        G1 = np.zeros(len(z), complex)
        for i in range(len(z)):
            br = np.unique(np.r_[0, g, 0.5, 1 - g, 1, *self.pshadow[i]])
            a, c = br[:-1], br[1:]
            t = (a[:, None] + (c - a)[:, None] * (xg + 1)[None, :] / 2).ravel()
            w = ((c - a)[:, None] / 2 * wg[None, :]).ravel()
            Z = z[i] + t * D[i]
            gw = self.f(Z, True)[1].conj() - self.eta(Z) * self.nv   # grad w
            q = (gw * self.nrm[i].conj()).real ** 2 * L[i] * w      # (d_n w)^2 ds
            G0[i] = (q * (1 - t)).sum() * self.nrm[i]
            G1[i] = (q * t).sum() * self.nrm[i]
        return G0 + np.roll(G1, 1)


def torsion(V, tol=TOL):
    """T of the convex polygon V (k, 2) (counter-clockwise), its gradient
    (k, 2) with respect to the vertices and an estimate of the relative
    error of T."""
    V = np.asarray(V, float)
    c = V.mean(0)
    s = np.linalg.norm(V - c, axis=1).max()
    z = ((V[:, 0] - c[0]) + 1j * (V[:, 1] - c[1])) / s
    for kw in LEVELS:
        L = Lightning(z, **kw)
        T = L.T()
        err = L.area * L.residual / T if T > 0 else np.inf
        if err <= tol:
            break
    G = L.grad()
    return T * s ** 4, np.c_[G.real, G.imag] * s ** 3, err
