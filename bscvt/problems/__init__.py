"""Example problems.

TrDet(d)            (tr A, det A) for symmetric d x d matrices with entries in [-1, 1]
ConvexShapes(n)     (100 A/P^2, A^2/W) for convex sets with two axes of symmetry
FinslerHadwiger()   (Q/p^2, 12 sqrt(3) S/p^2) for triangles, arXiv:2508.06285
"""
from ..matrices import TrDet
from .convex import ConvexShapes
from .triangles import FinslerHadwiger

__all__ = ["TrDet", "ConvexShapes", "FinslerHadwiger"]
