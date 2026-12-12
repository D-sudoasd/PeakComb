import numpy as np
import pytest

from peakcomb.analysis import half_max_fwhm
from peakcomb.io import load_spectrum
from peakcomb.models import PeakSeed, Session
from peakcomb.pipeline import preview_fit


def test_half_max_follows_strongest_connected_lobe():
    x = np.arange(11.0)
    y = np.array([0, 2, 8, 10, 6, 0, 0, 0, 9, 0, 0])
    # The main lobe crosses half height at 1.5 and 4 + 1/6.
    assert half_max_fwhm(x, y) == pytest.approx(4 + 1 / 6 - 1.5)


def test_truncated_peak_requires_both_crossings():
    with pytest.raises(ValueError, match="crossing"):
        half_max_fwhm(np.arange(6.0), np.array([10, 9, 8, 4, 2, 0]))


@pytest.mark.parametrize("delimiter", [",", "\t", ";"])
def test_empty_intensity_never_becomes_sigma(tmp_path, delimiter):
    path = tmp_path / "data.csv"
    path.write_text(
        "x,y,sigma\n2.30,1,1\n2.31,,1000\n2.32,11,2\n2.33,NaN,0\n2.34,3,3\n".replace(",", delimiter),
        encoding="utf-8",
    )
    spectrum = load_spectrum(path)
    np.testing.assert_array_equal(spectrum.x, [2.30, 2.32, 2.34])
    np.testing.assert_array_equal(spectrum.y, [1, 11, 3])
    np.testing.assert_array_equal(spectrum.sigma, [1, 2, 3])


def test_incomplete_sigma_keeps_intensities_and_reports_unweighted_qc(tmp_path):
    path = tmp_path / "data.xye"
    path.write_text("2.30 1 2\n2.31 5\n2.32 11 3\n2.33 5 2\n2.34 1 1\n", encoding="utf-8")
    spectrum = load_spectrum(path)
    assert spectrum.sigma is None
    session = Session(n_peaks=1, peaks=[PeakSeed(2.32)], background="none")
    result = preview_fit(session, spectrum, device="cpu")
    np.testing.assert_array_equal(result.y_obs, [1, 5, 11, 5, 1])
    assert result.qc.wssr == pytest.approx(np.sum(result.residual ** 2))
    assert any("sigma" in warning and "unweighted" in warning for warning in result.qc.warnings)
