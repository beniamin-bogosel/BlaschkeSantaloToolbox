"""bscvt: Blaschke-Santalo diagrams via (variational) Centroidal Voronoi Tessellations.

    import bscvt
    from bscvt.problems import TrDet, ConvexShapes
    res = bscvt.run(TrDet(3))

New problems: subclass bscvt.Problem (see bscvt.problem) or wrap functions
with bscvt.FunctionProblem.
"""
from .voronoi import clipped_voronoi, cvt_energy
from .problem import (Problem, FunctionProblem, ScaledProblem, check_jacobian,
                      estimate_box)
from .matrices import TrDet, BOXES
from .objective import CVTObjective
from .optim import active_set_lbfgs
from .lloyd import lloyd
from .multigrid import multigrid, optimize
from .api import run, Result
from .boundary import extract_boundary, distance_to_curve
from .user import UserFunction
from .diagnose import diagnose

__version__ = "0.2.0"
__all__ = ["run", "Result", "Problem", "FunctionProblem", "ScaledProblem", "check_jacobian",
           "estimate_box", "clipped_voronoi", "cvt_energy", "CVTObjective",
           "active_set_lbfgs", "lloyd", "multigrid", "optimize", "TrDet", "BOXES",
           "extract_boundary", "distance_to_curve", "UserFunction", "diagnose"]
