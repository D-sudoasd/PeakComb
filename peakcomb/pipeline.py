"""Orchestrate seeding, NNLS preview, optional Fityk fit, and analysis."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .analysis import r_metrics, slice_window
from .fityk_runtime import (
    FitykConstraintError,
    FitykRuntimeError,
    components_from_peaks,
    detect_cfityk,
    fit_objective,
    fitted_background,
    parse_peaks_text,
    run_cfityk,
)
from .gpu import normalize_device_request, single_basis_device
from .io import protect_spectrum, write_xy
from .kernel import background_columns, peak_design_matrix
from .limits import MAX_PREVIEW_POINTS
from .lua import render_fit_lua
from .models import FitMode, FitResult, PeakSeed, Session, Spectrum
from .preview import _assemble_design_matrix, _background_kind, _safe_analyze_components, nnls_preview
from .qc import build_qc, design_condition
from .seed import seed_peaks


DISTRIBUTION_FITYK_PEAK_LIMIT = 30


def ensure_seeds(session: Session, spectrum: Spectrum) -> list[PeakSeed]:
    if session.peaks:
        xmin, xmax = session.window(spectrum)
        kept = [peak for peak in session.peaks if xmin <= peak.center <= xmax]
        if kept:
            session.peaks = kept
            session.n_peaks = len(kept)
            return kept
    return seed_peaks(session, spectrum)


def preview_fit(session: Session, spectrum: Spectrum, *, device: str = "auto") -> FitResult:
    seeds = ensure_seeds(session, spectrum)
    return nnls_preview(session, spectrum, seeds, device=device)


def _align_background(
    x_full: np.ndarray,
    preview_x: np.ndarray,
    preview_bkg: np.ndarray,
    *,
    kind: str,
    x_mid: float,
) -> np.ndarray:
    """Align a possibly downsampled NNLS preview background to the full fit x grid."""
    if preview_bkg.shape == x_full.shape:
        return preview_bkg
    if kind in {"none", None}:
        return np.zeros_like(x_full, dtype=float)
    cols_prev = background_columns(preview_x, kind, x_mid=x_mid)
    cols_full = background_columns(x_full, kind, x_mid=x_mid)
    if cols_prev is not None and cols_full is not None and preview_x.size >= cols_prev.shape[1]:
        coeff, *_ = np.linalg.lstsq(cols_prev, preview_bkg, rcond=None)
        return cols_full @ coeff
    order = np.argsort(preview_x)
    return np.interp(x_full, preview_x[order], preview_bkg[order])


def _should_try_fityk(session: Session, seeds: list[PeakSeed], cfityk_path: str | None) -> bool:
    if detect_cfityk(cfityk_path or session.cfityk_path or None) is None:
        return False
    if session.mode is FitMode.DISTRIBUTION and len(seeds) > DISTRIBUTION_FITYK_PEAK_LIMIT:
        return False
    return True


_RUN_FILES = ("input.xy", "fit.lua", "fit.peaks", "fit.peaks_err", "fit.fit", "fit.log")


def _read_fityk_result(
    stage: Path,
    session: Session,
    seeds: list[PeakSeed],
    x: np.ndarray,
    y: np.ndarray,
    sigma: np.ndarray | None,
    x_mid: float,
    device: str,
) -> FitResult:
    """Reconstruct the solver's own final model, including its fitted baseline."""
    peaks_text = (stage / "fit.peaks").read_text(encoding="utf-8")
    log_text = (stage / "fit.log").read_text(encoding="utf-8")
    objective = fit_objective(log_text, len(seeds))
    fit_state = (stage / "fit.fit").read_bytes()
    fit_errors = (stage / "fit.peaks_err").read_bytes()
    bg_coeff = fitted_background(peaks_text, session.background)
    components = components_from_peaks(session, parse_peaks_text(peaks_text, strict=True), seeds)
    columns = background_columns(x, _background_kind(session), x_mid=x_mid)
    y_bkg = np.zeros_like(x) if columns is None else columns @ bg_coeff
    basis = peak_design_matrix(
        x, np.asarray([c.center for c in components]), hwhm=components[0].hwhm,
        shape=components[0].shape, device=single_basis_device(device, x.size, len(components)),
    )
    # Retain the preview's diagnostic budget, using the fitted centers and width.
    stride = max(1, int(np.ceil(x.size / MAX_PREVIEW_POINTS)))
    design, _ = _assemble_design_matrix(basis[::stride], None if columns is None else columns[::stride])
    condition = design_condition(design)
    peak_curves = (basis * [c.height for c in components]).T
    y_fit = y_bkg + peak_curves.sum(axis=0)
    if not np.isfinite(y_fit).all():
        raise FitykRuntimeError("Non-finite Fityk model.")
    qc = build_qc(
        components, r_metrics(y, y_fit, sigma), fitter="fityk",
        design_cond=condition, empty_area_frac=session.empty_area_frac,
        expected_fwhm=components[0].fwhm if session.refine_shared_fwhm else session.fwhm,
    )
    qc.solver_wssr = objective
    return FitResult(
        components=components, x=x, y_obs=y, y_bkg=y_bkg, y_fit=y_fit,
        residual=y - y_fit, peak_curves=peak_curves, qc=qc, fitter="fityk", session=session,
        peaks_text=peaks_text, log_text=log_text, mechanics=_safe_analyze_components(components, session),
        fit_state=fit_state, fit_errors=fit_errors,
    )


def _nnls_result(
    session: Session, spectrum: Spectrum, seeds: list[PeakSeed], work: Path,
    device: str, *, fallback: bool, reason: str | None = None,
) -> FitResult:
    # A final fallback is exported on the full grid, including for a failed
    # external fit. Only the interactive preview may be downsampled.
    result = nnls_preview(
        session, spectrum, seeds, device=device,
        refine_hwhm=bool(session.refine_shared_fwhm), downsample=False,
    )
    if fallback:
        result.fitter = result.qc.fitter = "nnls_fallback"
        result.qc.warnings.append(reason or "Fityk fit was not used; result is the NNLS fallback.")
    result.work_dir = work
    return result


def official_fit(
    session: Session,
    spectrum: Spectrum,
    work_dir: str | Path,
    *,
    force_nnls: bool = False,
    device: str = "auto",
) -> FitResult:
    device = normalize_device_request(device)
    seeds = ensure_seeds(session, spectrum)
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    if force_nnls or not _should_try_fityk(session, seeds, session.cfityk_path):
        return _nnls_result(
            session, spectrum, seeds, work, device,
            fallback=force_nnls or detect_cfityk(session.cfityk_path or None) is None,
        )

    xmin, xmax = session.window(spectrum)
    x, y, sigma = slice_window(spectrum, xmin, xmax)
    if not x.size:
        raise ValueError("No spectrum points fall within the fit window.")
    protect_spectrum(session.input_path, work, _RUN_FILES)
    protect_spectrum(spectrum.path, work, _RUN_FILES)
    # Classic LM can ignore box constraints. Retry only a well-formed,
    # out-of-bounds LM result, in a fresh directory with the original seeds.
    attempt = session
    retry_notice = ""
    while True:
        lua_text = render_fit_lua(
            attempt, seeds, input_xy="input.xy", output_prefix="fit", xmin=xmin, xmax=xmax,
        )
        with TemporaryDirectory(prefix=".peakcomb-", dir=work) as folder:
            stage = Path(folder)
            write_xy(stage / "input.xy", x, y)
            script_path = stage / "fit.lua"
            script_path.write_text(lua_text, encoding="utf-8")
            try:
                run_cfityk(script_path, cfityk_path=attempt.cfityk_path or None)
                result = _read_fityk_result(stage, attempt, seeds, x, y, sigma, 0.5 * (xmin + xmax), device)
            except (FitykRuntimeError, OSError, UnicodeError) as exc:
                if isinstance(exc, FitykConstraintError) and attempt.fitting_method == "levenberg_marquardt":
                    retry_notice = f"levenberg_marquardt violated a constraint: {exc} Retried with mpfit."
                    attempt = replace(session, fitting_method="mpfit")
                    continue
                return _nnls_result(
                    session, spectrum, seeds, work, device, fallback=True,
                    reason=f"Fityk failed: {retry_notice} {attempt.fitting_method}: {exc}",
                )
            for name in _RUN_FILES:
                (stage / name).replace(work / name)
            break
    if retry_notice:
        result.qc.warnings.append(retry_notice)
    result.source_path = spectrum.path
    result.qc.warnings.extend(spectrum.input_warnings)
    result.lua_text = lua_text
    result.work_dir = work
    return result
