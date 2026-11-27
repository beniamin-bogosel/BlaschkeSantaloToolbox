"""(A,D,r), hulls of 12 points: exact vs smoothed F (images re-evaluated exactly).

    python examples/nonsmooth/exp_adr.py exact        # exact map, standard strategy
    python examples/nonsmooth/exp_adr.py p200         # smoothing=200 (exact final images)
    python examples/nonsmooth/exp_adr.py tie100+eco   # exact values, tie-weighted Jacobian,
                                                      # economical strategy
Writes adr_X_<spec>.npy next to this script and prints a RESULT line.
About 30-40 min per standard run with 4 processes, 5-6 min economical.
"""
import json, os, sys, time
import numpy as np
from shapely.geometry import Polygon
import bscvt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
OUT = os.path.join(HERE, '..', '..', 'results', 'nonsmooth'); os.makedirs(OUT, exist_ok=True)
import adr_smooth as S
from adr import y_lower, y_upper


def metrics(Y):
    t = np.linspace(1e-6, 1 - 1e-9, 2000)
    exact = np.vstack([np.c_[t, y_upper(t)], np.c_[t[::-1], y_lower(t[::-1])]])
    b = bscvt.extract_boundary(Y)
    d = bscvt.distance_to_curve(b.loops[0], exact)
    Pe, Pb = Polygon(exact), Polygon(b.loops[0])
    xs = Y[:, 0]
    inside = (Y[:, 1] <= y_upper(xs) + 1e-9) & (Y[:, 1] >= y_lower(xs) - 1e-9)
    return dict(M=len(Y), inside=int(inside.sum()), coverage=Pb.intersection(Pe).area / Pe.area,
                hausdorff=d["hausdorff"], mean_dist=d["mean"], spacing=b.spacing)


if __name__ == "__main__":
    spec = sys.argv[1]
    eco = spec.endswith("+eco")
    spec0 = spec.replace("+eco", "")
    kw = {}
    if spec0 == "exact":
        f = S.adr_exact
    elif spec0.startswith("tie"):
        assert int(spec0[3:]) == S.P_TIE, "adr_tie uses adr_smooth.P_TIE"
        f = S.adr_tie
    else:
        f, kw = S.adr_s, dict(smoothing=int(spec0[1:]))   # optional smoothing
    p = bscvt.UserFunction(f, n=24, lb=-1.0, ub=1.0, box=(-0.1, 1.1, -0.1, 1.1), n_jobs=4, **kw)
    t0 = time.perf_counter()
    res = bscvt.run(p, M0=20, nref=2, method="delaunay", alg2_iters=300, seed=0,
                    strategy="economical" if eco else "standard", verbose=1)
    wall = time.perf_counter() - t0
    st = dict(p.stats); p.close()
    Y = np.array([S.adr_exact(x)[0] for x in res.X])      # = res.Y with smoothing
    m = metrics(Y)
    m.update(spec=spec, wall=wall, evaluations=st["evaluations"], batches=st["batches"],
             failures=st["failures"], stages=[(s["M"], str(s.get("alg2_message"))[:12]) for s in res.stages])
    np.save(os.path.join(OUT, f"adr_X_{spec}.npy"), res.X)
    print("RESULT", json.dumps(m), flush=True)
