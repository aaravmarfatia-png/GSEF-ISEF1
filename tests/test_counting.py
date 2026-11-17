"""Contamination = Chlorella / (Arthrospira + Chlorella), with a safe zero total."""

import pytest

from bioscan.counting import CellCounts, contamination_ratio, is_critical, status_for
from bioscan.detector import Detection


def test_ratio_basic():
    assert contamination_ratio(target=95, contaminant=5) == pytest.approx(0.05)


def test_zero_total_is_safe():
    assert contamination_ratio(0, 0) == 0.0
    assert status_for(0, 0) == "no cells"


def test_negative_counts_rejected():
    with pytest.raises(ValueError):
        contamination_ratio(-1, 0)


@pytest.mark.parametrize("target,contaminant,expected", [
    (99, 1, "okay"),        # 1.00 %
    (50, 1, "okay"),        # 1.96 %
    (49, 1, "critical"),    # exactly 2.00 %
    (98, 2, "critical"),    # exactly 2.00 %
    (97, 3, "critical"),    # 3.00 %
])
def test_threshold_boundary_at_two_percent(target, contaminant, expected):
    assert status_for(target, contaminant) == expected


def test_is_critical_is_inclusive():
    assert is_critical(0.02) and not is_critical(0.0199999)


def test_cell_counts_accumulate():
    c = CellCounts()
    c.add([Detection(0, 0, 1, 1, 0, 0.9)] * 3 + [Detection(0, 0, 1, 1, 1, 0.9)] + [Detection(0, 0, 1, 1, 7, 0.9)])
    assert (c.target, c.contaminant, c.other, c.total) == (3, 1, 1, 4)
    assert c.ratio == pytest.approx(0.25)
