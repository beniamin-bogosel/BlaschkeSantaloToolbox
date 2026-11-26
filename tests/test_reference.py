"""Checks against the original MATLAB results (skipped if not available)."""
import pytest

from bscvt import CVTObjective, TrDet
from bscvt.reference import TABLE1, has_reference, load_paper, load_paper_lloyd

pytestmark = pytest.mark.skipif(not has_reference(),
                                reason="MATLAB reference data not available")


@pytest.mark.parametrize("d", [2, 3, 4])
def test_table1_energies(d):
    X0, Xp, box = load_paper(d)
    obj = CVTObjective(TrDet(d), X0.shape[0], box)
    assert obj.energy(load_paper_lloyd(d).ravel()) == pytest.approx(TABLE1[d][0], abs=1e-6)
    assert obj.energy(Xp.ravel()) == pytest.approx(TABLE1[d][1], abs=1e-6)
