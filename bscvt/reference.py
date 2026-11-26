"""Reference data from the original MATLAB implementation (optional).

The MATLAB code and its saved results are not distributed with this package.
If available, they are looked up in the directory given by the environment
variable BSCVT_REFERENCE_DIR, or in ./reference_code relative to the
repository root.
"""
import os
from pathlib import Path

import numpy as np

from .matrices import BOXES, TrDet

# Table 1 of arXiv:2302.00603: energy (2.4) after 1000 iterations, M = 200
TABLE1 = {2: (19.249278, 19.246159),
          3: (218.595970, 218.479052),
          4: (2359.898079, 2356.123844)}


def reference_dir():
    env = os.environ.get("BSCVT_REFERENCE_DIR")
    if env:
        return Path(env)
    return Path(__file__).resolve().parent.parent / "reference_code"


def has_reference():
    return (reference_dir() / "CvtMat2.mat").is_file()


def _load_struct(path, name):
    import scipy.io as sio
    return sio.loadmat(path, squeeze_me=True, struct_as_record=False)[name]


def load_paper(d):
    """Initial and final samples of the paper's Algorithm 2 run (M = 200).

    Returns (X0, Xfinal, box) with X0, Xfinal of shape (M, n).
    """
    s = _load_struct(reference_dir() / f"CvtMat{d}.mat", f"CvtMat{d}")
    bb = np.asarray(s.bbox, float)
    box = (bb[:, 0].min(), bb[:, 0].max(), bb[:, 1].min(), bb[:, 1].max())
    return s.init.T.copy(), s.cells.T.copy(), box


def load_paper_lloyd(d):
    """Final samples of the paper's Algorithm 1 (Lloyd) run (M = 200)."""
    s = _load_struct(reference_dir() / f"LloydMat{d}.mat", f"LloydMat{d}")
    return s.cells.T.copy()


def initial_samples(d, M=200, seed=None):
    """Paper's initial samples if seed is None and reference data exist,
    otherwise uniform random samples in [-1, 1]."""
    if seed is None and has_reference():
        X0, _, box = load_paper(d)
        return X0, box
    rng = np.random.default_rng(seed)
    return rng.uniform(-1.0, 1.0, (M, TrDet(d).n)), BOXES[d]
