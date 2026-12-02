from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import nnls as scipy_nnls

from peakcomb import gpu as pc_gpu
from peakcomb.kernel import background_columns, peak_design_matrix, peak_design_matrix_batch
from peakcomb.models import BackgroundKind, FitMode, PeakSeed, SeedMethod, Session, Spectrum
from peakcomb.pipeline import official_fit
from peakcomb.preview import nnls_preview, refine_shared_hwhm_nnls


@dataclass
class _FakeDev:
    name: str
    vendor_id: int
    global_mem_size: int
    host_unified_memory: int
    max_compute_units: int
    extensions: str = "cl_khr_fp64"
    double_fp_config: int = 63


@dataclass
class _FakePlat:
    name: str
    devices: list[_FakeDev]

    def get_devices(self, device_type=None):
        return list(self.devices)


def test_discrete_nvidia_opencl_beats_36gb_gfx1036_and_env_fallback(monkeypatch):
    amd = _FakePlat(
        "AMD Accelerated Parallel Processing",
        [_FakeDev("gfx1036", 0x1002, int(36.03 * 1024**3), 1, 1)],
    )
    nvidia = _FakePlat(
        "NVIDIA CUDA",
        [_FakeDev("NVIDIA GeForce RTX 5060 Ti", 0x10DE, int(15.90 * 1024**3), 0, 36)],
    )
    chosen = pc_gpu.select_opencl_device([amd, nvidia], require_fp64=True)
    assert chosen is not None
    p_idx, d_idx, plat, dev = chosen
    assert (p_idx, d_idx) == (1, 0)
    assert "NVIDIA" in plat.name
    assert "RTX 5060 Ti" in dev.name
    assert pc_gpu.select_opencl_device([amd], require_fp64=True, allow_integrated_fallback=False) is None

    pc_gpu.clear_gpu_cache()
    monkeypatch.delenv("PEAKCOMB_DEVICE", raising=False)
    monkeypatch.delenv("PEAKCOMB_GPU", raising=False)
    auto_info = pc_gpu.get_gpu_backend("auto", refresh=True)
    if auto_info.backend != "cpu":
        assert auto_info.is_discrete is True
        assert "gfx1036" not in auto_info.device_name.lower()

    monkeypatch.setenv("PEAKCOMB_GPU", "0")
    assert pc_gpu.get_gpu_backend("auto", refresh=True).backend == "cpu"
    monkeypatch.delenv("PEAKCOMB_GPU", raising=False)
    pc_gpu.clear_gpu_cache()


@pytest.mark.parametrize("device", ["auto", "cupy", "opencl", "cpu"])
def test_gpu_basis_and_dense_comb_nnls_match_scipy_to_1e_10(device: str):
    info = pc_gpu.get_gpu_backend(device, refresh=True)
    if device in ("cupy", "opencl") and info.backend != device:
        pytest.skip(f"{device} backend unavailable on this host")

    rng = np.random.default_rng(2026)
    x = np.linspace(2.10, 2.55, 1600, dtype=np.float64)
    centers = np.linspace(2.14, 2.51, 120, dtype=np.float64)  # spacing ~ 0.34 * FWHM (realistic dense comb)
    true_hwhm = 0.0045
    shape = 0.42

    basis_cpu = peak_design_matrix(x, centers, hwhm=true_hwhm, shape=shape, device="cpu")
    basis_dev = peak_design_matrix(x, centers, hwhm=true_hwhm, shape=shape, device=device)
    np.testing.assert_allclose(basis_dev, basis_cpu, rtol=1e-13, atol=1e-13)

    hwhms = np.array([0.003, 0.0045, 0.007], dtype=np.float64)
    batch_cpu = peak_design_matrix_batch(x, centers, hwhms, shape=shape, device="cpu")
    batch_dev = peak_design_matrix_batch(x, centers, hwhms, shape=shape, device=device)
    np.testing.assert_allclose(batch_dev, batch_cpu, rtol=1e-13, atol=1e-13)

    # Dense 120-peak distribution envelope + linear background + noise
    env_weights = 180.0 * np.exp(-0.5 * ((centers - 2.315) / 0.025) ** 2) + 75.0 * np.exp(
        -0.5 * ((centers - 2.365) / 0.018) ** 2
    )
    bkg = background_columns(x, "linear", x_mid=2.325)
    assert bkg is not None
    y = basis_cpu @ env_weights + bkg @ np.array([15.0, 2.5]) + rng.normal(0.0, 0.35, size=x.size)

    design = np.column_stack([basis_dev, bkg])
    ref_coeff, ref_rnorm = scipy_nnls(design, y)
    gpu_coeff, gpu_rnorm = pc_gpu.solve_nnls_gpu(design, y, device=device)

    assert np.all(gpu_coeff >= 0.0)
    np.testing.assert_allclose(gpu_rnorm, ref_rnorm, rtol=1e-12, atol=1e-11)
    np.testing.assert_allclose(design @ gpu_coeff, design @ ref_coeff, rtol=1e-12, atol=1e-11)
    np.testing.assert_allclose(gpu_coeff, ref_coeff, rtol=1e-11, atol=1e-11)


def test_batched_hwhm_search_and_gt30_distribution_comb_stay_on_nnls(tmp_path: Path):
    x = np.linspace(2.22, 2.42, 1200, dtype=np.float64)
    centers = np.linspace(2.26, 2.38, 64, dtype=np.float64)  # > 30 peaks -> stays on NNLS
    true_fwhm = 0.011
    true_hwhm = 0.5 * true_fwhm
    shape = 0.35
    weights = 150.0 * np.exp(-0.5 * ((centers - 2.32) / 0.018) ** 2)
    basis_true = peak_design_matrix(x, centers, hwhm=true_hwhm, shape=shape, device="cpu")
    y = 12.0 + basis_true @ weights

    spectrum = Spectrum(x=x, y=y, axis="d_a")
    seeds = [PeakSeed(center=float(c), height=10.0, label=f"P{i+1}") for i, c in enumerate(centers)]
    session = Session(
        axis="d_a",
        xmin=2.22,
        xmax=2.42,
        mode=FitMode.DISTRIBUTION,
        fwhm=0.020,  # intentionally off by ~82% before GPU $hwhm search
        refine_shared_fwhm=True,
        shape=shape,
        background=BackgroundKind.CONSTANT,
        n_peaks=len(seeds),
        seed_method=SeedMethod.MANUAL,
        peaks=seeds,
    )

    fit_res, search_res = refine_shared_hwhm_nnls(session, spectrum, seeds, device="auto")
    assert abs(search_res.best_fwhm - true_fwhm) < 5e-4
    assert fit_res.qc.rwp < 1e-3

    # Also verify official_fit keeps >30 peak distribution combs on NNLS (never Fityk)
    session.fwhm = 0.018
    official = official_fit(session, spectrum, tmp_path / "work", device="auto")
    assert official.fitter in {"preview_nnls", "nnls_fallback"}
    assert len(official.components) == 64
    assert abs(official.components[0].fwhm - true_fwhm) < 5e-4

    # CPU fallback matches GPU preview
    res_gpu = nnls_preview(session, spectrum, seeds, device="auto")
    res_cpu = nnls_preview(session, spectrum, seeds, device="cpu")
    np.testing.assert_allclose(res_gpu.y_fit, res_cpu.y_fit, rtol=1e-11, atol=1e-11)
