"""End-to-end GPU (CuPy CUDA / PyOpenCL fp64) vs CPU benchmark & parity check for PeakComb."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
import tempfile
import time
from typing import TYPE_CHECKING, Any, Callable

import numpy as np
from scipy.optimize import nnls as scipy_nnls

if TYPE_CHECKING:
    from peakcomb import gpu as pc_gpu
    from peakcomb.models import PeakSeed, Session, Spectrum

ROOT = Path(__file__).resolve().parent.parent


def _measure_vram_cupy(fn: Callable[[], Any]) -> tuple[Any, float, float]:
    import cupy as cp

    pool = cp.get_default_memory_pool()
    pool.free_all_blocks()
    free_before, total_b = cp.cuda.runtime.memGetInfo()
    t0 = time.perf_counter()
    res = fn()
    cp.cuda.Stream.null.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    free_after, _ = cp.cuda.runtime.memGetInfo()
    pool_peak_mb = max(pool.total_bytes(), pool.used_bytes()) / (1024.0 * 1024.0)
    mem_delta_mb = max(0, int(free_before) - int(free_after)) / (1024.0 * 1024.0)
    peak_vram_mb = max(pool_peak_mb, mem_delta_mb)
    _ = total_b
    return res, elapsed_ms, peak_vram_mb


def _measure_call(backend: str, fn: Callable[[], Any]) -> tuple[Any, float, float]:
    if backend == "cupy":
        return _measure_vram_cupy(fn)
    t0 = time.perf_counter()
    res = fn()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return res, elapsed_ms, 0.0


def _benchmark_op(
    name: str,
    backends: list[str],
    make_fn: Callable[[str], Callable[[], Any]],
    *,
    repeats: int,
    extract_compare: Callable[[Any], list[np.ndarray]],
    tol: float = 1e-10,
    rtol: float | None = None,
    vram_hint_mb: float = 0.0,
) -> dict[str, Any]:
    from peakcomb import gpu as pc_gpu

    results: dict[str, Any] = {"name": name, "backends": {}}
    ref_arrays: list[np.ndarray] | None = None

    for dev in backends:
        pc_gpu.clear_gpu_cache()
        info = pc_gpu.get_gpu_backend(dev, refresh=True)
        fn = make_fn(dev)
        cold_out, cold_ms, cold_vram = _measure_call(dev, fn)
        warm_times: list[float] = []
        peak_vram = cold_vram
        last_out = cold_out
        for _ in range(repeats):
            out, dt_ms, vram_mb = _measure_call(dev, fn)
            warm_times.append(dt_ms)
            peak_vram = max(peak_vram, vram_mb)
            last_out = out

        if dev == "opencl" and peak_vram == 0.0:
            peak_vram = vram_hint_mb

        arrays = extract_compare(last_out)
        if dev == "cpu":
            ref_arrays = arrays
            max_abs_diff = 0.0
            max_rel_diff = 0.0
        else:
            assert ref_arrays is not None
            max_abs_diff = max(
                float(np.max(np.abs(a - b))) if a.size else 0.0
                for a, b in zip(arrays, ref_arrays, strict=True)
            )
            max_rel_diff = max(
                float(np.max(np.abs(a - b) / np.maximum(1.0, np.abs(b)))) if a.size else 0.0
                for a, b in zip(arrays, ref_arrays, strict=True)
            )
            if rtol is not None:
                if max_rel_diff > rtol and max_abs_diff > tol:
                    raise AssertionError(
                        f"Parity violation in {name} ({dev}): max_abs_diff={max_abs_diff:.3e}, max_rel_diff={max_rel_diff:.3e} > rtol={rtol:.1e}"
                    )
            elif max_abs_diff > tol:
                raise AssertionError(
                    f"Parity violation in {name} ({dev}): max_abs_diff={max_abs_diff:.3e} > {tol:.1e}"
                )

        warm_med = float(statistics.median(warm_times))
        results["backends"][dev] = {
            "device_name": info.device_name,
            "cold_ms": cold_ms,
            "warm_median_ms": warm_med,
            "warm_min_ms": float(min(warm_times)),
            "warm_max_ms": float(max(warm_times)),
            "peak_vram_mb": peak_vram,
            "max_abs_diff": max_abs_diff,
            "max_rel_diff": max_rel_diff,
        }

    cpu_med = results["backends"]["cpu"]["warm_median_ms"]
    for dev, entry in results["backends"].items():
        entry["speedup_vs_cpu"] = (cpu_med / entry["warm_median_ms"]) if entry["warm_median_ms"] > 0 else 0.0
        print(
            f"  [{name}] {dev}: cold={entry['cold_ms']:.1f} ms, "
            f"warm_med={entry['warm_median_ms']:.1f} ms ({entry['speedup_vs_cpu']:.2f}x), "
            f"vram={entry['peak_vram_mb']:.1f} MB, max_abs={entry['max_abs_diff']:.2e}",
            flush=True,
        )
    return results


def _verify_discrete_gpus() -> dict[str, pc_gpu.GPUDeviceInfo]:
    from peakcomb import gpu as pc_gpu

    verified: dict[str, pc_gpu.GPUDeviceInfo] = {}
    for dev in ("cupy", "opencl"):
        pc_gpu.clear_gpu_cache()
        info = pc_gpu.get_gpu_backend(dev, refresh=True)
        if info.backend != dev:
            raise RuntimeError(f"Required backend {dev!r} unavailable (resolved to {info.backend!r}: {info.fallback_reason}).")
        if not info.is_discrete:
            raise RuntimeError(f"Backend {dev!r} resolved to non-discrete device {info.device_name!r}.")
        if "gfx1036" in info.device_name.lower():
            raise RuntimeError(f"Backend {dev!r} resolved to integrated gfx1036: {info.device_name!r}.")
        if "rtx 5060 ti" not in info.device_name.lower():
            raise RuntimeError(f"Expected NVIDIA GeForce RTX 5060 Ti for {dev!r}, got {info.device_name!r}.")
        verified[dev] = info
    return verified


def _make_dense_comb_problem(n_x: int, n_peaks: int) -> tuple[Spectrum, Session, list[PeakSeed], np.ndarray, np.ndarray, np.ndarray]:
    from peakcomb.kernel import background_columns, peak_design_matrix
    from peakcomb.models import BackgroundKind, FitMode, PeakSeed, SeedMethod, Session, Spectrum

    rng = np.random.default_rng(2026 + n_x + n_peaks)
    true_hwhm = 0.0045
    shape = 0.42
    # Keep realistic dense-comb spacing (~0.345 * FWHM, matching test_gpu_nnls_and_hwhm_search.py)
    step = (2.51 - 2.14) / 119.0
    span = (n_peaks - 1) * step
    mid = 2.325
    x = np.linspace(mid - 0.5 * span - 0.04, mid + 0.5 * span + 0.04, n_x, dtype=np.float64)
    centers = np.linspace(mid - 0.5 * span, mid + 0.5 * span, n_peaks, dtype=np.float64)
    basis_true = peak_design_matrix(x, centers, hwhm=true_hwhm, shape=shape, device="cpu")
    env_weights = 180.0 * np.exp(-0.5 * ((centers - 2.315) / 0.025) ** 2) + 75.0 * np.exp(
        -0.5 * ((centers - 2.365) / 0.018) ** 2
    )
    bkg = background_columns(x, "linear", x_mid=mid)
    assert bkg is not None
    y = basis_true @ env_weights + bkg @ np.array([15.0, 2.5]) + rng.normal(0.0, 0.35, size=x.size)

    seeds = [PeakSeed(center=float(c), height=10.0, label=f"P{i + 1}") for i, c in enumerate(centers)]
    session = Session(
        axis="d_a",
        xmin=float(x.min()),
        xmax=float(x.max()),
        mode=FitMode.DISTRIBUTION,
        fwhm=2.0 * true_hwhm,
        shape=shape,
        background=BackgroundKind.LINEAR,
        n_peaks=n_peaks,
        seed_method=SeedMethod.MANUAL,
        peaks=seeds,
    )
    spectrum = Spectrum(x=x, y=y, axis="d_a")
    design = np.column_stack([basis_true, bkg])
    return spectrum, session, seeds, centers, design, y


def _print_table(records: list[dict[str, Any]]) -> None:
    print()
    print(
        f"{'Benchmark':42s} | {'Backend':7s} | {'Cold ms':9s} | {'Warm ms':9s} | "
        f"{'Speedup':7s} | {'VRAM MB':8s} | {'MaxAbs':10s} | {'MaxRel':10s}"
    )
    print("-" * 124)
    for rec in records:
        for dev, stats in rec["backends"].items():
            print(
                f"{rec['name'][:42]:42s} | {dev:7s} | "
                f"{stats['cold_ms']:9.2f} | {stats['warm_median_ms']:9.2f} | "
                f"{stats['speedup_vs_cpu']:6.2f}x | {stats['peak_vram_mb']:8.2f} | "
                f"{stats['max_abs_diff']:10.2e} | {stats['max_rel_diff']:10.2e}"
            )


def run_benchmark(
    *,
    repeats: int = 5,
    include_official_fit: bool = True,
    json_out: Path | None = None,
) -> dict[str, Any]:
    if repeats < 5:
        raise ValueError("repeats must be >= 5 for warm steady-state median.")
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    from peakcomb import gpu as pc_gpu
    from peakcomb.fityk_runtime import detect_cfityk
    from peakcomb.io import load_spectrum
    from peakcomb.kernel import peak_design_matrix_batch
    from peakcomb.models import BackgroundKind, FitMode, SeedMethod, Session
    from peakcomb.pipeline import official_fit
    from peakcomb.preview import nnls_preview, refine_shared_hwhm_nnls
    from peakcomb.seed import seed_peaks

    gpu_info = _verify_discrete_gpus()
    print("Verified discrete GPU devices:")
    for dev, info in gpu_info.items():
        print(f"  - {dev}: {info.device_name} (platform={info.platform_name}, free={info.free_bytes / (1024**3):.2f} GiB)")

    backends = ["cpu", "cupy", "opencl"]
    records: list[dict[str, Any]] = []

    # 1. Repo fixtures: synthetic_domain.xy & synthetic_distribution.xy
    domain_path = ROOT / "examples" / "synthetic_domain.xy"
    dist_path = ROOT / "examples" / "synthetic_distribution.xy"
    domain_spec = load_spectrum(domain_path, axis="d_a", energy_kev=83.0)
    dist_spec = load_spectrum(dist_path, axis="d_a", energy_kev=83.0)

    domain_sess = Session(
        input_path=str(domain_path),
        axis="d_a",
        xmin=2.22,
        xmax=2.42,
        mode=FitMode.DOMAIN,
        fwhm=0.012,
        shape=0.5,
        background=BackgroundKind.LINEAR,
        n_peaks=5,
        seed_method=SeedMethod.EQUAL,
    )
    domain_seeds = seed_peaks(domain_sess, domain_spec)

    records.append(
        _benchmark_op(
            "fixture/synthetic_domain nnls_preview",
            backends,
            lambda dev: lambda: nnls_preview(domain_sess, domain_spec, domain_seeds, device=dev, downsample=False),
            repeats=repeats,
            extract_compare=lambda res: [res.y_fit, np.array([c.height for c in res.components], dtype=np.float64)],
        )
    )

    dist_sess = Session(
        input_path=str(dist_path),
        axis="d_a",
        xmin=2.24,
        xmax=2.40,
        mode=FitMode.DISTRIBUTION,
        fwhm=0.010,
        shape=0.5,
        background=BackgroundKind.CONSTANT,
        spacing_factor=0.45,
        seed_method=SeedMethod.GRID,
    )
    dist_seeds = seed_peaks(dist_sess, dist_spec)

    records.append(
        _benchmark_op(
            "fixture/synthetic_distribution nnls_preview",
            backends,
            lambda dev: lambda: nnls_preview(dist_sess, dist_spec, dist_seeds, device=dev, downsample=False),
            repeats=repeats,
            extract_compare=lambda res: [res.y_fit, np.array([c.height for c in res.components], dtype=np.float64)],
        )
    )

    def _run_dist_refine(dev: str):
        def _call():
            sess_copy = Session(**{**dist_sess.__dict__, "fwhm": 0.018, "peaks": list(dist_seeds)})
            return refine_shared_hwhm_nnls(
                sess_copy,
                dist_spec,
                dist_seeds,
                hwhm_min=0.0025,
                hwhm_max=0.012,
                n_grid=48,
                golden_iters=14,
                device=dev,
            )

        return _call

    records.append(
        _benchmark_op(
            "fixture/synthetic_dist refine_hwhm(48)",
            backends,
            _run_dist_refine,
            repeats=repeats,
            extract_compare=lambda res: [
                res[1].grid_wssrs,
            ],
            tol=1e-10,
            rtol=1e-11,
        )
    )

    # 2. Scaled dense-comb matrices
    for n_x, n_peaks in ((1600, 120), (4096, 256), (8192, 512)):
        spec, sess, seeds, centers, design, y_vec = _make_dense_comb_problem(n_x, n_peaks)
        hwhms = np.geomspace(0.0025, 0.0090, 48, dtype=np.float64)
        batch_mb = (48 * n_x * n_peaks * 8) / (1024.0 * 1024.0)

        records.append(
            _benchmark_op(
                f"batch({n_x},{n_peaks},48) peak_design_matrix",
                backends,
                lambda dev, x=spec.x, c=centers, h=hwhms: lambda: peak_design_matrix_batch(
                    x, c, h, shape=0.42, device=dev
                ),
                repeats=repeats,
                extract_compare=lambda arr: [arr],
                vram_hint_mb=batch_mb,
            )
        )

        # Verify solve_nnls_gpu vs scipy.optimize.nnls reference (y_fit & residual <= 1e-10 abs; coeff <= 1e-10 rtol/atol)
        ref_coeff, ref_rnorm = scipy_nnls(design, y_vec)
        ref_yfit = design @ ref_coeff
        for dev in ("cupy", "opencl"):
            gpu_coeff, gpu_rnorm = pc_gpu.solve_nnls_gpu(design, y_vec, device=dev)
            y_diff = float(np.max(np.abs(design @ gpu_coeff - ref_yfit)))
            r_diff = abs(float(gpu_rnorm) - float(ref_rnorm))
            c_abs = float(np.max(np.abs(gpu_coeff - ref_coeff)))
            c_rel = float(np.max(np.abs(gpu_coeff - ref_coeff) / np.maximum(1.0, np.abs(ref_coeff))))
            if y_diff > 1e-10 or r_diff > 1e-10 or (c_abs > 1e-10 and c_rel > 1e-10):
                raise AssertionError(
                    f"solve_nnls_gpu parity failed for ({n_x},{n_peaks}) on {dev}: "
                    f"y_diff={y_diff:.3e}, r_diff={r_diff:.3e}, c_abs={c_abs:.3e}, c_rel={c_rel:.3e}"
                )

        records.append(
            _benchmark_op(
                f"comb({n_x},{n_peaks}) nnls_preview",
                backends,
                lambda dev, s=sess, sp=spec, sd=seeds: lambda: nnls_preview(
                    s, sp, sd, device=dev, downsample=False
                ),
                repeats=repeats,
                extract_compare=lambda res: [
                    res.y_fit,
                    np.array([c.height for c in res.components], dtype=np.float64),
                ],
                tol=1e-10,
                rtol=1e-10,
                vram_hint_mb=(n_x * (n_peaks + 2) * 8) / (1024.0 * 1024.0),
            )
        )

        # refine_shared_hwhm_nnls (n_hwhm=48) across cpu, cupy, opencl
        # For (8192, 512), run CPU 1x reference or full repeats? Check repeats=repeats for <=4096 and >=5 for batch/preview.
        # Actually run refine_shared_hwhm_nnls for all 3 sizes with n_grid=48!
        def _make_refine_fn(dev: str, s=sess, sp=spec, sd=seeds):
            def _call():
                s_copy = Session(**{**s.__dict__, "fwhm": 0.015, "peaks": list(sd)})
                return refine_shared_hwhm_nnls(
                    s_copy,
                    sp,
                    sd,
                    hwhm_min=0.0025,
                    hwhm_max=0.0090,
                    n_grid=48,
                    golden_iters=14,
                    device=dev,
                )

            return _call

        records.append(
            _benchmark_op(
                f"comb({n_x},{n_peaks}) refine_hwhm(48)",
                backends,
                _make_refine_fn,
                repeats=repeats,
                extract_compare=lambda res: [
                    res[1].grid_wssrs,
                ],
                tol=1e-10,
                rtol=1e-11,
                vram_hint_mb=batch_mb,
            )
        )

    _print_table(records)

    # 3. Optional single official_fit round-trip timing if cfityk.exe is present
    cfityk_exe = detect_cfityk()
    cfityk_info: dict[str, Any] = {"present": cfityk_exe is not None, "attempted": False}
    if include_official_fit and cfityk_exe is not None:
        with tempfile.TemporaryDirectory() as tmpdir:
            t0 = time.perf_counter()
            fit_res = official_fit(domain_sess, domain_spec, Path(tmpdir) / "cfityk_roundtrip", device="cupy")
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
        cfityk_info.update({
            "attempted": True,
            "cfityk_path": str(cfityk_exe),
            "fitter": fit_res.fitter,
            "requested_method": domain_sess.fitting_method,
            "accepted_method": fit_res.session.fitting_method if fit_res.fitter == "fityk" else None,
            "warnings": fit_res.qc.warnings,
            "rwp": float(fit_res.qc.rwp),
            "n_components": len(fit_res.components),
            "elapsed_ms": elapsed_ms,
        })
        print(
            f"\nOptional official_fit round-trip: fitter={fit_res.fitter}, "
            f"cfityk={cfityk_exe}, rwp={fit_res.qc.rwp:.4g}, elapsed={elapsed_ms:.1f} ms"
        )
        for warning in fit_res.qc.warnings:
            print(f"  QC: {warning}")

    payload = {
        "devices": {k: {"device_name": v.device_name, "platform_name": v.platform_name} for k, v in gpu_info.items()},
        "repeats": repeats,
        "benchmarks": records,
        "official_fit": cfityk_info,
    }
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark PeakComb GPU (CuPy/OpenCL) vs CPU.")
    parser.add_argument("--repeats", type=int, default=5, help="Warm steady-state repeats (>= 5).")
    parser.add_argument("--skip-official-fit", action="store_true", help="Skip optional cfityk.exe round-trip.")
    parser.add_argument("--json", type=Path, default=None, help="Optional JSON report output path.")
    args = parser.parse_args(argv)
    run_benchmark(
        repeats=args.repeats,
        include_official_fit=not args.skip_official_fit,
        json_out=args.json,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
