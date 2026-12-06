from __future__ import annotations

import warnings

import numpy as np
import pytest

from peakcomb.analysis import half_max_fwhm
from peakcomb.kernel import pseudo_voigt


def test_half_max_fwhm_handles_all_nan_endpoints_without_warnings():
    x = np.linspace(2.20, 2.40, 201, dtype=np.float64)
    y_clean = 25.0 + pseudo_voigt(x, height=200.0, center=2.30, hwhm=0.010, shape=0.4)
    y = y_clean.copy()
    y[0] = np.nan
    y[-1] = np.nan

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fwhm = half_max_fwhm(x, y)

    assert not caught
    assert np.isfinite(fwhm) and abs(fwhm - 0.020) < 0.0025
    np.testing.assert_allclose(fwhm, half_max_fwhm(x, y_clean), rtol=0.15)


def test_half_max_fwhm_handles_all_nan_y_cleanly():
    x = np.linspace(2.20, 2.40, 11, dtype=np.float64)
    y = np.full_like(x, np.nan)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="positive peak"):
            half_max_fwhm(x, y)

    assert not caught


def test_half_max_fwhm_handles_single_point_peak_and_descending_x():
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    y = np.array([0.0, 0.0, 10.0, 0.0, 0.0], dtype=np.float64)
    fwhm_single = half_max_fwhm(x, y)
    assert np.isfinite(fwhm_single) and fwhm_single > 0.0
    np.testing.assert_allclose(fwhm_single, 1.0, rtol=1e-12)

    x_asc = np.linspace(2.20, 2.40, 101, dtype=np.float64)
    y_asc = 10.0 + pseudo_voigt(x_asc, height=150.0, center=2.30, hwhm=0.008, shape=0.5)
    fwhm_asc = half_max_fwhm(x_asc, y_asc)
    fwhm_desc = half_max_fwhm(x_asc[::-1], y_asc[::-1])
    assert fwhm_desc > 0.0
    np.testing.assert_allclose(fwhm_desc, fwhm_asc, rtol=1e-12)


def test_half_max_fwhm_rejects_degenerate_x_and_non_positive_peak():
    x_const = np.ones(5, dtype=np.float64)
    y_peak = np.array([0.0, 0.0, 10.0, 0.0, 0.0], dtype=np.float64)
    with pytest.raises(ValueError):
        half_max_fwhm(x_const, y_peak)

    x_ok = np.linspace(2.2, 2.4, 9, dtype=np.float64)
    with pytest.raises(ValueError, match="positive peak"):
        half_max_fwhm(x_ok, np.zeros_like(x_ok))


def test_half_max_fwhm_handles_unsorted_x_nan_x0_and_duplicate_x_peak():
    x_clean = np.linspace(2.20, 2.40, 101, dtype=np.float64)
    y_clean = 10.0 + pseudo_voigt(x_clean, height=150.0, center=2.30, hwhm=0.008, shape=0.5)
    ref_fwhm = half_max_fwhm(x_clean, y_clean)

    # Unsorted x where raw y[0] and y[-1] sit near peak maximum
    peak_idx = int(np.argmax(y_clean))
    perm = np.arange(x_clean.size)
    perm[0], perm[peak_idx] = perm[peak_idx], perm[0]
    perm[-1], perm[peak_idx - 1] = perm[peak_idx - 1], perm[-1]
    np.testing.assert_allclose(half_max_fwhm(x_clean[perm], y_clean[perm]), ref_fwhm, rtol=1e-12)

    # x[0] = NaN with finite y[0] = 160.0 must not poison endpoint baseline
    x_nan0 = x_clean.copy()
    y_nan0 = y_clean.copy()
    x_nan0[0] = np.nan
    y_nan0[0] = 160.0
    np.testing.assert_allclose(half_max_fwhm(x_nan0, y_nan0), ref_fwhm, rtol=1e-3)

    # Duplicate x at the peak maximum triggers crossing / median dx fallback instead of ValueError
    x_dup = np.array([0.0, 1.0, 2.0, 2.0, 3.0, 4.0], dtype=np.float64)
    y_dup = np.array([0.0, 0.0, 10.0, 10.0, 0.0, 0.0], dtype=np.float64)
    fwhm_dup = half_max_fwhm(x_dup, y_dup)
    assert np.isfinite(fwhm_dup) and fwhm_dup > 0.0
    np.testing.assert_allclose(fwhm_dup, 1.0, rtol=1e-12)
