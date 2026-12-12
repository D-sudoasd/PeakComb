"""Non-negative least-squares preview with a frozen shared FWHM."""

from __future__ import annotations

import numpy as np

from .analysis import components_from_arrays, r_metrics, slice_window
from .gpu import (
    SharedHwhmSearchResult,
    normalize_device_request,
    search_shared_hwhm_nnls,
    solve_nnls_gpu,
    single_basis_device,
)
from .kernel import background_columns, peak_design_matrix
from .limits import MAX_PREVIEW_POINTS
from .models import FitResult, PeakSeed, Session, Spectrum
from .mechanics import analyze_components, valid_spacing
from .qc import build_qc, design_condition


def _background_kind(session: Session) -> str:
    return session.background.value if hasattr(session.background, "value") else str(session.background)


def _assemble_design_matrix(peak_g: np.ndarray, bkg_g: np.ndarray | None) -> tuple[np.ndarray, int]:
    if bkg_g is None:
        return peak_g, 0
    return np.column_stack([peak_g, bkg_g]), int(bkg_g.shape[1])


def _safe_analyze_components(components: list, session: Session):
    has_live = any(item.area_frac > 0.0 and valid_spacing(item.d_a) for item in components)
    if not has_live:
        return None
    return analyze_components(components, session)


def _downsample(x: np.ndarray, y: np.ndarray, sigma: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    if x.size <= MAX_PREVIEW_POINTS:
        return x, y, sigma
    stride = int(np.ceil(x.size / MAX_PREVIEW_POINTS))
    sl = slice(None, None, stride)
    return x[sl], y[sl], None if sigma is None else sigma[sl]


def nnls_preview(
    session: Session,
    spectrum: Spectrum,
    seeds: list[PeakSeed] | None = None,
    *,
    device: str = "auto",
    refine_hwhm: bool = False,
    downsample: bool = True,
) -> FitResult:
    normalize_device_request(device)
    used_seeds = seeds if seeds is not None else list(session.peaks)
    if not used_seeds:
        raise ValueError("No peak seeds. Run seeding first.")
    xmin, xmax = session.window(spectrum)
    x, y, sigma = slice_window(spectrum, xmin, xmax)
    if x.size == 0:
        raise ValueError("No spectrum points fall within the fit window.")
    if downsample:
        x, y, sigma = _downsample(x, y, sigma)
    centers = np.array([seed.center for seed in used_seeds], dtype=float)
    bkg_g = background_columns(x, _background_kind(session), x_mid=0.5 * (xmin + xmax))

    used_hwhm = session.hwhm
    if refine_hwhm:
        lo = max(used_hwhm * 0.25, 1e-8)
        hi = used_hwhm * 4.0
        search_res = search_shared_hwhm_nnls(
            x,
            y,
            centers,
            shape=session.shape,
            hwhm_min=lo,
            hwhm_max=hi,
            bkg_columns=bkg_g,
            sigma=None,
            device=device,
        )
        used_hwhm = search_res.best_hwhm
        coeff = search_res.coefficients
        peak_g = peak_design_matrix(x, centers, hwhm=used_hwhm, shape=session.shape, device=device)
        design, n_bkg = _assemble_design_matrix(peak_g, bkg_g)
    else:
        device = single_basis_device(device, x.size, centers.size)
        peak_g = peak_design_matrix(x, centers, hwhm=used_hwhm, shape=session.shape, device=device)
        design, n_bkg = _assemble_design_matrix(peak_g, bkg_g)
        coeff, _residual = solve_nnls_gpu(design, y, device=device)

    used_fwhm = 2.0 * used_hwhm
    heights = coeff[: len(used_seeds)]
    bkg_coeff = coeff[len(used_seeds) :]
    y_bkg = np.zeros_like(x) if n_bkg == 0 else bkg_g @ bkg_coeff
    peak_curves = (peak_g * heights).T
    y_fit = peak_curves.sum(axis=0) + y_bkg
    metrics = r_metrics(y, y_fit, sigma)
    components = components_from_arrays(session, used_seeds, heights, fwhm=used_fwhm, shape=session.shape)
    cond = design_condition(design)
    qc = build_qc(
        components,
        metrics,
        fitter="preview_nnls",
        design_cond=cond,
        empty_area_frac=session.empty_area_frac,
        expected_fwhm=used_fwhm,
        extra_warnings=list(spectrum.input_warnings),
    )
    return FitResult(
        components=components,
        x=x,
        y_obs=y,
        y_bkg=y_bkg,
        y_fit=y_fit,
        residual=y - y_fit,
        peak_curves=peak_curves,
        qc=qc,
        fitter="preview_nnls",
        session=session,
        source_path=spectrum.path,
        mechanics=_safe_analyze_components(components, session),
    )


def refine_shared_hwhm_nnls(
    session: Session,
    spectrum: Spectrum,
    seeds: list[PeakSeed] | None = None,
    *,
    hwhm_min: float | None = None,
    hwhm_max: float | None = None,
    n_grid: int = 24,
    golden_iters: int = 14,
    device: str = "auto",
) -> tuple[FitResult, SharedHwhmSearchResult]:
    """Optimize shared `$hwhm` on GPU via batched grid + golden-section NNLS and return `(FitResult, SearchResult)`."""
    normalize_device_request(device)
    used_seeds = seeds if seeds is not None else list(session.peaks)
    if not used_seeds:
        raise ValueError("No peak seeds. Run seeding first.")
    xmin, xmax = session.window(spectrum)
    x, y, sigma = slice_window(spectrum, xmin, xmax)
    if x.size == 0:
        raise ValueError("No spectrum points fall within the fit window.")
    centers = np.array([seed.center for seed in used_seeds], dtype=float)
    bkg_g = background_columns(x, _background_kind(session), x_mid=0.5 * (xmin + xmax))
    lo = max(session.hwhm * 0.25, 1e-8) if hwhm_min is None else float(hwhm_min)
    hi = (session.hwhm * 4.0) if hwhm_max is None else float(hwhm_max)
    search_res = search_shared_hwhm_nnls(
        x,
        y,
        centers,
        shape=session.shape,
        hwhm_min=lo,
        hwhm_max=hi,
        bkg_columns=bkg_g,
        sigma=sigma,
        n_grid=n_grid,
        golden_iters=golden_iters,
        device=device,
    )
    session.fwhm = search_res.best_fwhm
    fit_res = nnls_preview(session, spectrum, used_seeds, device=device, refine_hwhm=False, downsample=False)
    return fit_res, search_res
