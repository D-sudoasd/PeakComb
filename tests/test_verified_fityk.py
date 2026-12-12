"""Verification of solver evidence without requiring a local Fityk installation."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

from peakcomb import fityk_runtime as runtime
from peakcomb import pipeline
from peakcomb.analysis import two_theta_deg_from_d
from peakcomb.export import export_run
from peakcomb.gpu import single_basis_device
from peakcomb.io import SpectrumLoadError, load_spectrum, write_xy
from peakcomb.kernel import pseudo_voigt
from peakcomb.limits import MAX_PREVIEW_POINTS
from peakcomb.models import BackgroundKind, PeakSeed, Session, Spectrum

PEAK = "%_2 PseudoVoigt 2.32 100 2 0.014 100 2.32 0.007 0.5"
LINE = "%_1 Bg1 x x x x 30 -2\n"
DONE = "FIT_OK\twssr=3.25\tn_peaks=1\n"


def _sample(points=401):
    x = np.linspace(2.22, 2.42, points)
    y = pseudo_voigt(x, height=100, center=2.32, hwhm=0.007, shape=0.5)
    return Spectrum(x=x, y=y + 30 - 2 * (x - 2.32), sigma=np.full_like(x, 2.0))


def _session(**kwargs):
    return Session(n_peaks=1, peaks=[PeakSeed(2.32, 101)], xmin=2.22, xmax=2.42, **kwargs)


def _mock_solver(monkeypatch, text=LINE + PEAK, log=DONE):
    def run(script_path, **kwargs):
        assert script_path.name == "fit.lua"
        assert (script_path.parent / "input.xy").is_file()
        assert not script_path.with_suffix(".peaks").exists()
        if text is not None:
            script_path.with_suffix(".peaks").write_text(text, encoding="utf-8")
            script_path.with_suffix(".log").write_text(log, encoding="utf-8")
            script_path.with_suffix(".fit").write_bytes(b"tested solver state")
            script_path.with_suffix(".peaks_err").write_bytes(b"solver uncertainties")

    monkeypatch.setattr(pipeline, "detect_cfityk", lambda *_: Path("cfityk"))
    monkeypatch.setattr(pipeline, "run_cfityk", run)


@pytest.mark.parametrize(("kind", "row", "coeff"), [
    (BackgroundKind.NONE, "", []),
    (BackgroundKind.CONSTANT, "%_1 Bg0 x x x x 32\n", [32]),
    (BackgroundKind.LINEAR, LINE, [30, -2]),
    (BackgroundKind.QUADRATIC, "%_1 Bg2 x x x x 30 -2 1.5\n", [30, -2, 1.5]),
])
def test_full_model_uses_fitted_background_and_width(tmp_path, monkeypatch, kind, row, coeff):
    _mock_solver(monkeypatch, row + PEAK)
    monkeypatch.setattr(pipeline, "nnls_preview", lambda *a, **kw: pytest.fail("unnecessary preview"))
    data = _sample(MAX_PREVIEW_POINTS + 7)
    session = _session(background=kind, refine_shared_fwhm=True)
    result = pipeline.official_fit(session, data, tmp_path, device="cpu")
    assert result.fitter == "fityk"
    assert result.fit_state == b"tested solver state"
    assert result.fit_errors == b"solver uncertainties"
    assert "set numeric_format" in result.lua_text
    expected = sum(c * (data.x - 2.32) ** i for i, c in enumerate(coeff))
    np.testing.assert_allclose(result.y_bkg, expected, atol=2e-14)
    np.testing.assert_allclose(result.y_fit, data.y - 30 + 2 * (data.x - 2.32) + expected, atol=2e-14)
    np.testing.assert_array_equal(result.residual, result.y_obs - result.y_fit)
    assert result.components[0].fwhm == 0.014
    assert result.qc.shared_fwhm_ok
    assert result.qc.solver_wssr == 3.25
    assert result.qc.wssr == pytest.approx(np.sum((result.residual / data.sigma) ** 2))
    assert not list(tmp_path.glob(".peakcomb-*"))


@pytest.mark.parametrize(("text", "log"), [
    (None, DONE), (LINE + PEAK, ""), (LINE + PEAK, DONE.replace("3.25", "nan")),
    (LINE + PEAK, DONE.replace("=1", "=2")), (LINE + PEAK, DONE.replace("3.25", "-1")),
    (LINE, DONE), (PEAK, DONE), (LINE + LINE + PEAK, DONE),
    (LINE + PEAK + "\n%_9 Gaussian 2.32 1 2 0.01 1 2.32 0.005", DONE),
    (LINE.replace("-2", "nan") + PEAK, DONE), (LINE + PEAK.replace("0.007", "0.006"), DONE),
])
def test_bad_solver_evidence_cannot_admit_old_peaks(tmp_path, monkeypatch, text, log):
    _mock_solver(monkeypatch, text, log)
    old = tmp_path / "fit.peaks"
    old.write_text(LINE + PEAK, encoding="utf-8")
    data = _sample(MAX_PREVIEW_POINTS + 7)
    result = pipeline.official_fit(_session(), data, tmp_path, device="cpu")
    assert result.fitter == result.qc.fitter == "nnls_fallback"
    assert result.qc.solver_wssr is None
    assert result.qc.warnings[-1].startswith("Fityk failed")
    assert old.read_text(encoding="utf-8") == LINE + PEAK
    assert not result.peaks_text
    np.testing.assert_array_equal(result.x, data.x)


@pytest.mark.parametrize("second", [
    PEAK,
    PEAK.replace("%_2", "%_3").replace("0.014", "0.012").replace("0.007", "0.006"),
    PEAK.replace("%_2", "%_3").replace("0.5", "0.7"),
])
def test_mismatched_model_is_not_averaged(second):
    peaks = runtime.parse_peaks_text(PEAK + "\n" + second)
    with pytest.raises(runtime.FitykRuntimeError):
        runtime.components_from_peaks(_session(), peaks, [PeakSeed(2.32), PeakSeed(2.33)])


@pytest.mark.parametrize(("settings", "row", "field"), [
    ({}, PEAK.replace("2.32", "2.324201"), "center"),
    ({"mode": "distribution"}, PEAK.replace("2.32", "2.32001"), "center"),
    ({}, PEAK.replace("100", "-1"), "height"),
    ({}, PEAK.replace("100", "1.01e12"), "height"),
    ({}, PEAK.replace("0.5", "0.5001"), "shape"),
    ({"refine_shared_shape": True}, PEAK.replace("0.5", "1.0001"), "shape"),
    ({"refine_shared_fwhm": False}, PEAK, "hwhm"),
    ({}, PEAK.replace("0.014", "0.049").replace("0.007", "0.0245"), "hwhm"),
    ({}, PEAK.replace("0.014", "0.002").replace("0.007", "0.001"), "hwhm"),
])
def test_well_formed_peaks_must_still_match_the_lua_bounds(settings, row, field):
    session = _session(**{"refine_shared_fwhm": True, **settings})
    with pytest.raises(runtime.FitykConstraintError, match=field):
        runtime.components_from_peaks(session, runtime.parse_peaks_text(row), session.peaks)


def test_constraints_use_script_precision_and_original_function_order():
    session = _session(mode="distribution", refine_shared_fwhm=True)
    seed = PeakSeed(2.320012345678, label="one")
    row = PEAK.replace("2.32", "2.32001234568")
    result = runtime.components_from_peaks(session, runtime.parse_peaks_text(row), [seed])
    assert result[0].center == 2.32001234568
    # Fityk reports functions in model order. Nearby domains can change rank.
    session = _session(refine_shared_fwhm=True)
    second = PEAK.replace("%_2", "%_3").replace("2.32", "2.3199")
    seeds = [PeakSeed(2.319, label="left"), PeakSeed(2.321, visible=False, label="right")]
    result = runtime.components_from_peaks(session, runtime.parse_peaks_text(PEAK + "\n" + second), seeds)
    assert [(c.label, c.visible) for c in result] == [("right", False), ("left", True)]
    with pytest.raises(runtime.FitykConstraintError, match="center"):
        runtime.components_from_peaks(session, runtime.parse_peaks_text(
            PEAK.replace("2.32", "2.34") + "\n" + second
        ), [PeakSeed(2.32), PeakSeed(2.34)])


def test_lm_constraint_retry_is_fresh_and_records_the_solver(tmp_path, monkeypatch):
    _mock_solver(monkeypatch)
    successful_run = pipeline.run_cfityk
    calls = []

    def run(script, **kwargs):
        calls.append(script.parent)
        assert not script.with_suffix(".peaks").exists()
        successful_run(script, **kwargs)
        if len(calls) == 1:
            assert "fitting_method = levenberg_marquardt" in script.read_text()
            script.with_suffix(".peaks").write_text(LINE + PEAK.replace("2.32", "2.34"))
        else:
            assert "fitting_method = mpfit" in script.read_text()

    monkeypatch.setattr(pipeline, "run_cfityk", run)
    session = _session(refine_shared_fwhm=True)
    result = pipeline.official_fit(session, _sample(), tmp_path, device="cpu")
    assert len(calls) == len(set(calls)) == 2
    assert all(not folder.exists() for folder in calls)
    assert result.fitter == "fityk"
    assert result.session.fitting_method == "mpfit"
    assert session.fitting_method == "levenberg_marquardt"
    assert (tmp_path / "fit.peaks").read_text() == LINE + PEAK
    assert "fitting_method = mpfit" in result.lua_text
    assert any("center" in msg and "mpfit" in msg for msg in result.qc.warnings)
    bundle = export_run(result, tmp_path, session)
    assert yaml.safe_load((bundle.output_dir / "session.yaml").read_text("utf-8"))["fitting_method"] == "mpfit"


@pytest.mark.parametrize(("method", "row", "attempts"), [
    ("levenberg_marquardt", PEAK.replace("100", "-1"), 2),
    ("mpfit", PEAK.replace("100", "-1"), 1),
    ("levenberg_marquardt", PEAK.replace("0.007", "0.006"), 1),
    ("levenberg_marquardt", PEAK + "\n%_3 PseudoVoigt invalid", 1),
])
def test_never_accept_invalid_retry_or_retry_malformed_evidence(tmp_path, monkeypatch, method, row, attempts):
    _mock_solver(monkeypatch, LINE + row)
    run = pipeline.run_cfityk
    commands = []
    monkeypatch.setattr(pipeline, "run_cfityk", lambda script, **kw: (
        commands.append(script.read_text()), run(script, **kw)
    ))
    data = _sample(MAX_PREVIEW_POINTS + 3)
    session = _session(fitting_method=method, refine_shared_fwhm=True)
    result = pipeline.official_fit(session, data, tmp_path, device="cpu")
    assert len(commands) == attempts
    assert result.fitter == "nnls_fallback" and result.qc.solver_wssr is None
    assert not (tmp_path / "fit.peaks").exists()
    np.testing.assert_array_equal(result.x, data.x)
    if attempts == 2:
        assert "mpfit" in result.qc.warnings[-1] and "height" in result.qc.warnings[-1]


def test_timeout_is_a_runtime_failure(tmp_path, monkeypatch):
    def timeout(cmd, **kwargs):
        assert cmd[-1] == "fit.lua"
        assert kwargs["cwd"] == str(tmp_path)
        assert "-n" in cmd
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    monkeypatch.setattr(runtime, "detect_cfityk", lambda *_: tmp_path / "cfityk")
    monkeypatch.setattr(runtime.subprocess, "run", timeout)
    with pytest.raises(runtime.FitykRuntimeError, match="timed out"):
        runtime.run_cfityk(tmp_path / "fit.lua", timeout=1)


def test_protect_input_even_without_session_path(tmp_path, monkeypatch):
    _mock_solver(monkeypatch)
    data = _sample()
    data.path = tmp_path / "input.xy"
    data.path.write_bytes(b"immutable input")
    with pytest.raises(ValueError, match="overwrite"):
        pipeline.official_fit(_session(), data, tmp_path, device="cpu")
    assert data.path.read_bytes() == b"immutable input"
    other = tmp_path / "other"
    other.mkdir()
    source = other / "curves.csv"
    data.path = source
    source.write_bytes(b"raw csv")
    result = pipeline.preview_fit(_session(), data, device="cpu")
    with pytest.raises(ValueError, match="overwrite"):
        export_run(result, other)
    assert source.read_bytes() == b"raw csv"


def test_fallback_export_keeps_earlier_solver_evidence(tmp_path):
    artifact = tmp_path / "fit.fit"
    artifact.write_bytes(b"previous fit")
    result = pipeline.official_fit(_session(compute_stress=False), _sample(), tmp_path, force_nnls=True, device="cpu")
    bundle = export_run(result, tmp_path)
    assert bundle.output_dir.parent == tmp_path
    assert (bundle.output_dir / "curves.csv").exists()
    assert not (bundle.output_dir / "fit.fit").exists()
    assert artifact.read_bytes() == b"previous fit"
    qc = json.loads((bundle.output_dir / "qc.json").read_text(encoding="utf-8"))
    assert qc["mechanics"]["mean_stress_mpa"] is None


def test_xy_roundtrip_and_invalid_beam_settings(tmp_path):
    spec = _sample()
    xy = write_xy(tmp_path / "data.xy", spec.x, spec.y)
    read = load_spectrum(xy)
    np.testing.assert_array_equal(read.x, spec.x)
    np.testing.assert_array_equal(read.y, spec.y)
    for key in ("wavelength_a", "energy_kev"):
        for value in (0.0, -3.0, float("inf"), float("nan")):
            with pytest.raises(SpectrumLoadError):
                load_spectrum(xy, **{key: value})
    assert two_theta_deg_from_d(0.0, 1.0) is None


def test_small_auto_preview_preserves_explicit_device():
    assert single_basis_device("auto", 401, 5) == "cpu"
    assert single_basis_device("cpu", 4096, 90) == "cpu"
    assert single_basis_device("cuda", 401, 5) == "cupy"
