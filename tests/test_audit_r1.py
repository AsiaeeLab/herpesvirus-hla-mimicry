#!/usr/bin/env python3
"""Unit tests for Audit Round 1 invariants (pure math + portable checks)."""
from __future__ import annotations

import numpy as np


def test_partial_identification_difference_bounds_formula():
    """Verify valid between-cohort difference bounds [lo_A - hi_B, hi_A - lo_B]."""
    lo_a, hi_a = 0.2468, 0.3221
    lo_b, hi_b = 0.2462, 0.3609
    diff_lo = lo_a - hi_b
    diff_hi = hi_a - lo_b
    assert diff_lo < 0 < diff_hi
    # Naive difference of lower bounds (lo_a - lo_b = +0.0006) does NOT bound the difference!
    assert diff_lo <= (lo_a - lo_b) <= diff_hi


def test_unrounded_attenuation_arithmetic():
    """Verify attenuation percentages match 7-decimal ratios."""
    r1, r3 = 0.9271608, 0.9928728
    d1, d3 = 1.0 - r1, 1.0 - r3
    atten = (d1 - d3) / d1 * 100.0
    assert round(atten, 1) == 90.2


def test_sas_a0201_carriage_rounding():
    """33/489 rounds to 6.7%, whereas 6.8% has no integer numerator for n=489."""
    assert round(33 / 489 * 100.0, 1) == 6.7
    attainable = {round(k / 489 * 100.0, 1) for k in range(490)}
    assert 6.7 in attainable
    assert 6.8 not in attainable
