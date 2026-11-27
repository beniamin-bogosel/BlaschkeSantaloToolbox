"""What can hulls of 12 points reach near the lower curve? min y s.t. x = x0
(SLSQP on the smoothed map from 16 random starts, values re-evaluated exactly).
Needs the adr_X_*.npy files written by exp_adr.py."""
import os, sys, numpy as np
from multiprocessing import Pool
from scipy.optimize import minimize
import adr_smooth as S
from adr import y_lower, y_upper

def solve(args):
    x0, seed, p = args
    rng = np.random.default_rng(seed)
    z0 = rng.uniform(-1, 1, 24)
    f = lambda z: S.adr_s(z, p)
    def safe(z):
        try: return f(z)
        except Exception: return np.array([np.nan, np.nan]), np.zeros((2, 24))
    cons = {"type": "eq", "fun": lambda z: safe(z)[0][0] - x0, "jac": lambda z: safe(z)[1][0]}
    try:
        r = minimize(lambda z: safe(z)[0][1], z0, jac=lambda z: safe(z)[1][1], constraints=[cons],
                     bounds=[(-1, 1)] * 24, method="SLSQP", options=dict(maxiter=500))
        ye = S.adr_exact(r.x)[0]
        return x0, ye[0], ye[1]
    except Exception:
        return x0, np.nan, np.nan

if __name__ == "__main__":
    xs = [0.3, 0.5, 0.7, 0.85]
    jobs = [(x0, s, p) for x0 in xs for s in range(16) for p in (300, 3000)]
    with Pool(12) as pool:
        out = np.array(pool.map(solve, jobs))
    Xr = {k: np.array([S.adr_exact(x)[0] for x in np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "nonsmooth", f"adr_X_{k}.npy"))]) for k in ["exact", "p200", "p1000"]}
    for x0 in xs:
        o = out[(out[:, 0] == x0) & (np.abs(out[:, 1] - x0) < 5e-3)]
        best = o[np.argmin(o[:, 2])] if len(o) else [np.nan] * 3
        line = f"x={x0}: y_lower={float(y_lower(x0)):.4f}  best 12-pt hull y={best[2]:.4f} (x={best[1]:.4f}, {len(o)} feasible)"
        for k, Y in Xr.items():
            near = Y[np.abs(Y[:, 0] - x0) < 0.02]
            line += f" | {k} min y {near[:, 1].min():.4f}" if len(near) else f" | {k} -"
        print(line)
