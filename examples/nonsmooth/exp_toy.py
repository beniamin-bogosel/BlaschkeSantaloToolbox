"""Toy non-smooth diagram (toy.py): Algorithm 3 with several variants.

    python examples/nonsmooth/exp_toy.py 12 exact,p320,cont20-80-320,tie80 2 [--wolfe] [--eco]

arguments: n, comma-separated variants, number of refinements.
  exact        exact min/max (Jacobian of the arg-min / arg-max piece)
  p<k>         power means with exponent k (smoothed map)
  cont<a-b-c>  one exponent per level (continuation)
  tie<k>       exact values, Jacobian of the power-mean map
  --wolfe      weak Wolfe line search in Algorithm 2 (optim_wolfe.py)
  --eco        economical strategy
The images are always re-evaluated with the exact F; prints coverage of the
exact image, Hausdorff / mean distance of the extracted boundary, evaluations.
"""
import json
import os
import sys
import time

import numpy as np

import bscvt
from bscvt.user import Counted
from toy import Toy, ToyTieJac, metrics

n = int(sys.argv[1]) if len(sys.argv) > 1 else 12
WOLFE = "--wolfe" in sys.argv
ECO = "--eco" in sys.argv
sys.argv = [a for a in sys.argv if a != "--eco"]
sys.argv = [a for a in sys.argv if a != "--wolfe"]
variants = sys.argv[2].split(",") if len(sys.argv) > 2 else ["exact"]
nref = int(sys.argv[3]) if len(sys.argv) > 3 else 2
seed = 0
exact = Toy(n)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "results", "nonsmooth")      # git-ignored
os.makedirs(OUT, exist_ok=True)



def schedule(spec):
    """'exact' | 'p40' | 'cont10-40-160' (one p per level, continuation)."""
    if spec == "exact" or spec.startswith("tie"):
        return [None] * (nref + 1)
    if spec.startswith("cont"):
        ps = [int(v) for v in spec[4:].split("-")]
        return (ps + [ps[-1]] * nref)[: nref + 1]
    return [int(spec[1:])] * (nref + 1)


from bscvt.multigrid import optimize
import bscvt.multigrid as _mg
if WOLFE:
    from optim_wolfe import active_set_lbfgs_wolfe
    _mg.active_set_lbfgs = active_set_lbfgs_wolfe
from bscvt.projection import recenter
from bscvt.refine import refine_spheres


def levels(probs, M0=30, seed=0, alg2_iters=1000, log=None):
    """Algorithm 3 with one problem per level (continuation)."""
    box = exact.box
    X = probs[0].sample(M0, seed)
    msgs = []
    for lev, p in enumerate(probs):
        if lev > 0:
            if ECO:
                from bscvt.economical import recenter_batched
                X, _ = recenter_batched(p, X)
                X, _ = refine_spheres(p, X, nadd=5, factor=0.25, proj_maxit=6)
            else:
                X, _ = recenter(p, X)
                X, _ = refine_spheres(p, X, nadd=5, factor=0.25)
            Y = p.F(X)
            ok = (Y[:, 0] > box[0]) & (Y[:, 0] < box[1]) & (Y[:, 1] > box[2]) & (Y[:, 1] < box[3])
            X = X[ok]
        X, info = optimize(p, X, box, 50, alg2_iters, strategy='economical' if ECO else 'standard')
        msgs.append((len(X), info["alg2_nit"], info["alg2_message"][:20]))
    return X, msgs


out = {}
for spec in variants:
    ps = schedule(spec)
    t0 = time.perf_counter()
    probs = ([Counted(ToyTieJac(n, int(spec[3:])))] * (nref + 1) if spec.startswith("tie")
             else [Counted(Toy(n, p)) for p in ps])
    X, msgs = levels(probs, seed=seed)
    nev = sum(p.stats["evaluations"] for p in probs)
    Y = exact.F(X)
    m = metrics(Y, n)
    E = bscvt.CVTObjective(exact, len(X), exact.box).energy(X.ravel())
    m.update(spec=spec + ('+wolfe' if WOLFE else '') + ('+eco' if ECO else ''), batches=sum(p.stats['batches'] for p in probs), evaluations=nev, time=time.perf_counter() - t0, E_exact=E)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                      for k, v in m.items()}), msgs, flush=True)
    np.save(f"{OUT}/X_{n}_{spec}_{nref}{'_wolfe' if WOLFE else ''}{'_eco' if ECO else ''}.npy", X)
