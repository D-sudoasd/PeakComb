from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.optimize import nnls as scipy_nnls

from peakcomb import gpu as pc_gpu
from peakcomb.kernel import background_columns, peak_design_matrix, peak_design_matrix_batch
from peakcomb.lua import render_fit_lua
from peakcomb.models import BackgroundKind, FitMode, PeakSeed, SeedMethod, Session, Spectrum
from peakcomb.pipeline import _align_background, official_fit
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


def test_opencl_platform_slot_indexing_and_synrad_env(monkeypatch):
    pyopencl = pytest.importorskip("pyopencl")

    @dataclass
    class _TypedDev(_FakeDev):
        type: int = 0

    mixed_plat = _FakePlat(
        "Mixed Platform",
        [
            _TypedDev("Host CPU", 0x1022, int(64 * 1024**3), 1, 16, type=int(pyopencl.device_type.CPU)),
            _TypedDev(
                "NVIDIA GeForce RTX 5060 Ti",
                0x10DE,
                int(16 * 1024**3),
                0,
                36,
                type=int(pyopencl.device_type.GPU),
            ),
        ],
    )
    selected = pc_gpu.select_opencl_device([mixed_plat], require_fp64=True)
    assert selected is not None
    assert (selected[0], selected[1]) == (0, 1)

    pc_gpu.clear_gpu_cache()
    monkeypatch.delenv("PEAKCOMB_DEVICE", raising=False)
    monkeypatch.delenv("PEAKCOMB_GPU", raising=False)
    monkeypatch.setenv("SYNRAD_GPU", "0")
    assert pc_gpu.get_gpu_backend("auto", refresh=True).backend == "cpu"

    monkeypatch.setenv("PEAKCOMB_GPU", "1")
    explicit = pc_gpu.get_gpu_backend("auto", refresh=True)
    assert explicit.fallback_reason != "explicit_cpu"
    monkeypatch.delenv("SYNRAD_GPU", raising=False)
    monkeypatch.delenv("PEAKCOMB_GPU", raising=False)
    pc_gpu.clear_gpu_cache()


@pytest.mark.parametrize("token", ["0", "false", "off", "no"])
def test_synrad_gpu_disable_tokens_and_clear_cache_without_importing_cupy(monkeypatch, token: str):
    monkeypatch.delenv("PEAKCOMB_GPU", raising=False)
    monkeypatch.delenv("PEAKCOMB_DEVICE", raising=False)
    monkeypatch.setenv("SYNRAD_GPU", token)
    pc_gpu.clear_gpu_cache()
    assert pc_gpu.get_gpu_backend("auto", refresh=True).backend == "cpu"

    monkeypatch.setenv("PEAKCOMB_DEVICE", "auto")
    assert pc_gpu.get_gpu_backend(None, refresh=True).backend == "cpu"
    assert pc_gpu.get_gpu_backend("auto", refresh=True).backend == "cpu"

    saved_cupy = sys.modules.pop("cupy", None)
    try:
        pc_gpu.clear_gpu_cache()
        assert "cupy" not in sys.modules
    finally:
        if saved_cupy is not None:
            sys.modules["cupy"] = saved_cupy


@pytest.mark.parametrize("explicit_dev", ["cupy", "cuda", "opencl", "cl"])
def test_explicit_device_reraises_non_oom_runtime_errors(monkeypatch, explicit_dev: str):
    norm = pc_gpu.normalize_device_request(explicit_dev)
    fake_info = pc_gpu.GPUDeviceInfo(
        backend=norm,
        device_name="Mock Discrete GPU",
        platform_name="Mock",
        is_discrete=True,
        supports_fp64=True,
        free_bytes=4 * 1024**3,
        total_bytes=4 * 1024**3,
        opencl_target=(0, 0) if norm == "opencl" else None,
        cupy_device_id=0 if norm == "cupy" else None,
    )
    monkeypatch.setattr(pc_gpu, "get_gpu_backend", lambda device="auto", refresh=False: fake_info)

    def _boom(*args, **kwargs):
        raise RuntimeError("synthetic kernel fault")

    if norm == "cupy":
        import cupy as cp

        monkeypatch.setattr(pc_gpu, "_get_cupy_pv_kernel", _boom)
        monkeypatch.setattr(cp.linalg, "qr", _boom)
    else:
        monkeypatch.setattr(pc_gpu, "_get_opencl_runtime", _boom)

    x = np.linspace(2.2, 2.4, 32, dtype=np.float64)
    centers = np.array([2.28, 2.32], dtype=np.float64)
    hwhms = np.array([0.005, 0.008], dtype=np.float64)
    with pytest.raises(RuntimeError, match="synthetic kernel fault"):
        pc_gpu.peak_design_matrix_batch_gpu(x, centers, hwhms, shape=0.5, device=explicit_dev)

    design = peak_design_matrix(x, centers, hwhm=0.005, shape=0.5, device="cpu")
    y = design @ np.array([10.0, 20.0])
    with pytest.raises(RuntimeError, match="synthetic kernel fault"):
        pc_gpu.solve_nnls_gpu(design, y, device=explicit_dev)

    if norm == "cupy":
        with pytest.raises(RuntimeError, match="synthetic kernel fault"):
            pc_gpu.search_shared_hwhm_nnls(
                x, y, centers, shape=0.5, hwhm_min=0.003, hwhm_max=0.01, n_grid=5, golden_iters=0, device=explicit_dev
            )


@pytest.mark.parametrize("fallback_dev", ["auto", "gpu"])
def test_auto_and_gpu_fallback_to_cpu_on_non_oom_runtime_errors(monkeypatch, fallback_dev: str):
    fake_info = pc_gpu.GPUDeviceInfo(
        backend="opencl",
        device_name="Mock Discrete GPU",
        platform_name="Mock",
        is_discrete=True,
        supports_fp64=True,
        free_bytes=4 * 1024**3,
        total_bytes=4 * 1024**3,
        opencl_target=(0, 0),
    )
    monkeypatch.setattr(pc_gpu, "get_gpu_backend", lambda device="auto", refresh=False: fake_info)

    def _boom(*args, **kwargs):
        raise RuntimeError("transient runtime fault")

    monkeypatch.setattr(pc_gpu, "_get_opencl_runtime", _boom)

    x = np.linspace(2.2, 2.4, 32, dtype=np.float64)
    centers = np.array([2.28, 2.32], dtype=np.float64)
    hwhms = np.array([0.005, 0.008], dtype=np.float64)

    batch_fb = pc_gpu.peak_design_matrix_batch_gpu(x, centers, hwhms, shape=0.5, device=fallback_dev)
    batch_cpu = pc_gpu.peak_design_matrix_batch_gpu(x, centers, hwhms, shape=0.5, device="cpu")
    np.testing.assert_allclose(batch_fb, batch_cpu, rtol=1e-13, atol=1e-13)

    design = batch_cpu[0]
    y = design @ np.array([10.0, 20.0])
    coeff_fb, res_fb = pc_gpu.solve_nnls_gpu(design, y, device=fallback_dev)
    coeff_ref, res_ref = scipy_nnls(design, y)
    np.testing.assert_allclose(coeff_fb, coeff_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res_fb, res_ref, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("device", ["auto", "cupy", "opencl", "cpu"])
def test_adversarial_edge_cases_collinear_nnls_and_readonly_views(device: str):
    info = pc_gpu.get_gpu_backend(device, refresh=True)
    if device in ("cupy", "opencl") and info.backend != device:
        pytest.skip(f"{device} backend unavailable on this host")

    # Empty x & empty NNLS
    empty_basis = peak_design_matrix(np.array([]), np.array([2.3]), hwhm=0.01, shape=0.5, device=device)
    assert empty_basis.shape == (0, 1)
    assert background_columns(np.array([]), "linear").shape == (0, 2)
    c0, r0 = pc_gpu.solve_nnls_gpu(np.empty((0, 3)), np.empty((0,)), device=device)
    assert c0.shape == (3,) and np.all(c0 == 0.0) and r0 == 0.0
    c_zero_k, r_zero_k = pc_gpu.solve_nnls_gpu(np.empty((5, 0)), np.ones(5), device=device)
    assert c_zero_k.shape == (0,) and np.isclose(r_zero_k, np.sqrt(5.0))

    # 1-point, non-contiguous negative-stride, and read-only views
    x_ro = np.linspace(2.2, 2.4, 81, dtype=np.float64)[::-1]
    x_ro.flags.writeable = False
    c_ro = np.array([2.30], dtype=np.float64)
    c_ro.flags.writeable = False
    b_ro = peak_design_matrix(x_ro, c_ro, hwhm=0.01, shape=0.4, device=device)
    b_ref = peak_design_matrix(x_ro.copy(), c_ro.copy(), hwhm=0.01, shape=0.4, device="cpu")
    np.testing.assert_allclose(b_ro, b_ref, rtol=1e-13, atol=1e-13)

    b_1pt = peak_design_matrix(np.array([2.3]), np.array([2.3]), hwhm=0.01, shape=0.5, device=device)
    np.testing.assert_allclose(b_1pt, [[1.0]], rtol=1e-13)

    # Collinear / duplicate columns and underdetermined M < K NNLS (active-set cycling guard)
    x_col = np.linspace(2.2, 2.4, 60, dtype=np.float64)
    dup_centers = np.array([2.28, 2.28, 2.30, 2.32, 2.32, 2.35], dtype=np.float64)
    A_dup = peak_design_matrix(x_col, dup_centers, hwhm=0.012, shape=0.5, device=device)
    y_dup = A_dup @ np.array([10.0, 20.0, 5.0, 0.0, 35.0, 12.0])
    w_ref, r_ref = scipy_nnls(A_dup, y_dup)
    w_dev, r_dev = pc_gpu.solve_nnls_gpu(A_dup, y_dup, device=device)
    np.testing.assert_allclose(r_dev, r_ref, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(A_dup @ w_dev, A_dup @ w_ref, rtol=1e-11, atol=1e-11)

    A_under = peak_design_matrix(np.linspace(2.25, 2.35, 6), np.linspace(2.24, 2.36, 12), hwhm=0.01, shape=0.5, device=device)
    y_under = np.array([5.0, 12.0, 40.0, 38.0, 14.0, 6.0], dtype=np.float64)
    wu_ref, ru_ref = scipy_nnls(A_under, y_under)
    wu_dev, ru_dev = pc_gpu.solve_nnls_gpu(A_under, y_under, device=device)
    np.testing.assert_allclose(ru_dev, ru_ref, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(A_under @ wu_dev, A_under @ wu_ref, rtol=1e-11, atol=1e-11)

    # 1-peak comb, all-zero, and all-negative intensity spectra stay well-behaved (no mechanics crash!)
    for y_edge in (np.zeros_like(x_col), -25.0 * np.ones_like(x_col)):
        spec = Spectrum(x=x_col, y=y_edge, axis="d_a")
        sess = Session(
            axis="d_a",
            xmin=2.2,
            xmax=2.4,
            mode=FitMode.DOMAIN,
            fwhm=0.015,
            shape=0.5,
            background=BackgroundKind.NONE,
            n_peaks=1,
            seed_method=SeedMethod.MANUAL,
            peaks=[PeakSeed(center=2.3, height=1.0, label="P1")],
        )
        res = nnls_preview(sess, spec, device=device)
        assert len(res.components) == 1
        assert res.components[0].height == 0.0
        assert res.mechanics is None
        assert np.all(np.isfinite(res.y_fit))


def test_validation_errors_not_swallowed_and_fityk_background_alignment(tmp_path: Path):
    with pytest.raises(ValueError, match="Unsupported PeakComb device"):
        pc_gpu.peak_design_matrix_batch_gpu(np.array([]), np.array([2.3]), np.array([0.01]), shape=0.5, device="bogus")
    with pytest.raises(ValueError, match="Unsupported PeakComb device"):
        pc_gpu.solve_nnls_gpu(np.empty((0, 0)), np.array([]), device="bogus")
    with pytest.raises(ValueError, match="finite"):
        pc_gpu.solve_nnls_gpu(np.array([[1.0, np.nan], [0.5, 1.0]]), np.array([1.0, 2.0]), device="auto")
    with pytest.raises(ValueError, match="finite"):
        pc_gpu.search_shared_hwhm_nnls(
            np.linspace(2.2, 2.4, 20),
            np.full(20, np.nan),
            np.array([2.3]),
            shape=0.5,
            hwhm_min=0.005,
            hwhm_max=0.02,
            device="auto",
        )
    with pytest.raises(ValueError, match="No spectrum points"):
        spec = Spectrum(x=np.linspace(1.0, 1.5, 20), y=np.ones(20), axis="d_a")
        sess = Session(
            axis="d_a",
            xmin=2.0,
            xmax=2.5,
            peaks=[PeakSeed(center=2.25, height=1.0)],
        )
        nnls_preview(sess, spec, device="auto")

    # Downsampled background alignment recovers exact polynomial on full grid (> MAX_PREVIEW_POINTS)
    x_full = np.linspace(2.2, 2.4, 3600, dtype=np.float64)
    x_mid = 2.3
    true_bkg = 14.0 - 8.5 * (x_full - x_mid) + 32.0 * (x_full - x_mid) ** 2
    x_sub = x_full[::2]
    bkg_sub = true_bkg[::2]
    aligned = _align_background(x_full, x_sub, bkg_sub, kind="quadratic", x_mid=x_mid)
    np.testing.assert_allclose(aligned, true_bkg, rtol=1e-13, atol=1e-13)

    # Verify official Fityk Lua contract keeps single shared $hwhm
    seeds = [PeakSeed(center=2.28, height=50.0), PeakSeed(center=2.32, height=80.0)]
    sess = Session(axis="d_a", xmin=2.2, xmax=2.4, mode=FitMode.DOMAIN, fwhm=0.012, peaks=seeds)
    lua_txt = render_fit_lua(sess, seeds, input_xy=tmp_path / "in.xy", output_prefix=tmp_path / "fit", xmin=2.2, xmax=2.4)
    assert "$hwhm =" in lua_txt
    assert lua_txt.count("$hwhm, $shape)") == 2


def test_multithreaded_gpu_opencl_and_cupy_concurrency():
    x = np.linspace(2.20, 2.40, 400, dtype=np.float64)
    centers = np.linspace(2.24, 2.36, 16, dtype=np.float64)
    hwhms = np.array([0.005, 0.008, 0.012], dtype=np.float64)
    true_w = np.linspace(10.0, 80.0, centers.size)
    basis_ref = peak_design_matrix(x, centers, hwhm=0.008, shape=0.4, device="cpu")
    y_base = basis_ref @ true_w + 5.0

    backends = ["cpu"]
    for cand in ("cupy", "opencl"):
        if pc_gpu.get_gpu_backend(cand, refresh=True).backend == cand:
            backends.append(cand)

    for dev in backends:
        def _worker(tid: int, backend_name: str = dev) -> None:
            scale = 1.0 + 0.05 * tid
            batch = peak_design_matrix_batch(x, centers, hwhms * (1.0 + 0.01 * tid), shape=0.4, device=backend_name)
            batch_cpu = peak_design_matrix_batch(x, centers, hwhms * (1.0 + 0.01 * tid), shape=0.4, device="cpu")
            np.testing.assert_allclose(batch, batch_cpu, rtol=1e-13, atol=1e-13)

            A_t = batch[1]
            y_t = y_base * scale
            c_dev, r_dev = pc_gpu.solve_nnls_gpu(A_t, y_t, device=backend_name)
            c_ref, r_ref = scipy_nnls(A_t, y_t)
            np.testing.assert_allclose(r_dev, r_ref, rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(c_dev, c_ref, rtol=1e-10, atol=1e-10)

        with ThreadPoolExecutor(max_workers=8) as pool:
            for fut in [pool.submit(_worker, idx) for idx in range(16)]:
                fut.result()


@pytest.mark.parametrize("token", ["no", "disable", "disabled", "off", "false", "0", "cpu", "none"])
def test_peakcomb_device_disable_tokens_override_peakcomb_gpu_flag(monkeypatch, token: str):
    monkeypatch.delenv("SYNRAD_GPU", raising=False)
    monkeypatch.setenv("PEAKCOMB_DEVICE", token)
    for gpu_flag in ("", "1"):
        if gpu_flag:
            monkeypatch.setenv("PEAKCOMB_GPU", gpu_flag)
        else:
            monkeypatch.delenv("PEAKCOMB_GPU", raising=False)
        assert pc_gpu.normalize_device_request(None) == "cpu"
        assert pc_gpu.normalize_device_request("auto") == "cpu"
        assert pc_gpu.get_gpu_backend(None, refresh=True).backend == "cpu"

    monkeypatch.setenv("PEAKCOMB_DEVICE", "auto")
    monkeypatch.setenv("PEAKCOMB_GPU", "1")
    monkeypatch.setenv("SYNRAD_GPU", "0")
    assert pc_gpu.normalize_device_request(None) == "auto"
    assert pc_gpu.normalize_device_request("auto") == "auto"
