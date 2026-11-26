"""bscvt: Blaschke-Santalo diagrams via (variational) Centroidal Voronoi Tessellations."""
from .voronoi import clipped_voronoi, cvt_energy
from .matrices import TrDet, BOXES
from .objective import CVTObjective
from .optim import active_set_lbfgs

__version__ = "0.1.0"
__all__ = ["clipped_voronoi", "cvt_energy", "TrDet", "BOXES", "CVTObjective",
           "active_set_lbfgs"]
