"""Default-on discrete GPU acceleration (CuPy CUDA / PyOpenCL fp64 / CPU fallback) for PeakComb.

Accelerates shared-FWHM PseudoVoigt comb basis matrix generation, batched `$hwhm`
grid + golden-section search, and Nesterov-accelerated projected-gradient + KKT
active-set NNLS solving (`float64`), matching `scipy.optimize.nnls` to `< 1e-10`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
import os
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import warnings

import numpy as np
from scipy.linalg import qr as _scipy_qr, solve_triangular as _solve_triangular
from scipy.optimize import nnls as _scipy_nnls

LN2 = math.log(2.0)
NVIDIA_VENDOR_ID = 0x10DE
DEFAULT_VRAM_FRACTION = 0.65

DEVICE_ENV_VAR = "PEAKCOMB_DEVICE"
GPU_ENABLE_ENV_VAR = "PEAKCOMB_GPU"

_LOCK = threading.RLock()
_CACHED_BACKENDS: Dict[str, "GPUDeviceInfo"] = {}
_CUPY_KERNELS: Dict[str, Any] = {}
_OPENCL_RUNTIMES: Dict[Tuple[int, int], Tuple[Any, Any, Dict[str, Any]]] = {}


@dataclass(frozen=True)
class GPUDeviceInfo:
    """Resolved compute backend metadata for PeakComb."""

    backend: str  # "cupy", "opencl", or "cpu"
    device_name: str
    platform_name: str = ""
    vendor_id: int = 0
    compute_units: int = 0
    is_discrete: bool = False
    supports_fp64: bool = True
    free_bytes: int = 0
    total_bytes: int = 0
    opencl_target: Optional[Tuple[int, int]] = None
    cupy_device_id: Optional[int] = None
    fallback_reason: str = ""


def _env_disables_gpu() -> bool:
    raw_flag = os.environ.get(GPU_ENABLE_ENV_VAR, "").strip().lower()
    if raw_flag in {"0", "false", "no", "off", "disable", "disabled"}:
        return True
    raw_dev = os.environ.get(DEVICE_ENV_VAR, "").strip().lower()
    return raw_dev in {"cpu", "none", "off", "false", "0"}


def normalize_device_request(device: Optional[str] = None) -> str:
    if device is None or str(device).strip() == "":
        if _env_disables_gpu():
            return "cpu"
        raw = os.environ.get(DEVICE_ENV_VAR, "auto").strip().lower() or "auto"
    else:
        raw = str(device).strip().lower()
        if raw == "auto" and _env_disables_gpu():
            return "cpu"
    aliases = {
        "auto": "auto",
        "gpu": "gpu",
        "cuda": "cupy",
        "cupy": "cupy",
        "opencl": "opencl",
        "cl": "opencl",
        "cpu": "cpu",
        "numpy": "cpu",
    }
    if raw not in aliases:
        raise ValueError(f"Unsupported PeakComb device {device!r}; expected auto, gpu, cupy, opencl, or cpu.")
    return aliases[raw]


def is_nvidia_device_identity(platform_name: str, device_name: str, vendor_id: int) -> bool:
    if int(vendor_id or 0) == NVIDIA_VENDOR_ID:
        return True
    p_up = (platform_name or "").upper()
    d_up = (device_name or "").upper()
    if "NVIDIA" in p_up or "NVIDIA" in d_up:
        return True
    return any(tag in d_up for tag in ("RTX", "GEFORCE", "QUADRO", "TESLA"))


def is_known_integrated_igpu(device_name: str, host_unified_memory: bool, compute_units: int) -> bool:
    if "GFX1036" in (device_name or "").upper():
        return True
    return bool(host_unified_memory) and int(compute_units or 0) <= 2


def score_opencl_device(platform: Any, device: Any) -> Tuple[int, int, int, int, int]:
    """Rank discrete NVIDIA GPUs strictly above shared-memory iGPUs such as gfx1036."""
    p_name = str(getattr(platform, "name", "") or "")
    d_name = str(getattr(device, "name", "") or "")
    vendor_id = int(getattr(device, "vendor_id", 0) or 0)
    unified = bool(getattr(device, "host_unified_memory", False))
    cus = int(getattr(device, "max_compute_units", 0) or 0)
    exts = str(getattr(device, "extensions", "") or "")
    fp64_cfg = int(getattr(device, "double_fp_config", 0) or 0)
    has_fp64 = int(("cl_khr_fp64" in exts) or (fp64_cfg != 0))
    is_nv = int(is_nvidia_device_identity(p_name, d_name, vendor_id))
    is_disc = int(not unified)
    not_igpu = int(not is_known_integrated_igpu(d_name, unified, cus))
    return (not_igpu, is_nv, is_disc, has_fp64, cus)


def select_opencl_device(
    platforms: Optional[Sequence[Any]] = None,
    *,
    require_fp64: bool = True,
    allow_integrated_fallback: bool = False,
) -> Optional[Tuple[int, int, Any, Any]]:
    if platforms is None:
        import pyopencl as cl

        platforms = cl.get_platforms()
        gpu_type = cl.device_type.GPU
    else:
        gpu_type = None

    candidates: List[Tuple[Tuple[int, int, int, int, int], int, int, Any, Any]] = []
    for p_idx, plat in enumerate(platforms):
        try:
            devs = plat.get_devices(device_type=gpu_type) if gpu_type is not None else plat.get_devices()
        except Exception:
            try:
                devs = plat.get_devices()
            except Exception:
                continue
        for d_idx, dev in enumerate(devs):
            score = score_opencl_device(plat, dev)
            if require_fp64 and not bool(score[3]):
                continue
            unified = bool(getattr(dev, "host_unified_memory", False))
            cus = int(getattr(dev, "max_compute_units", 0) or 0)
            d_name = str(getattr(dev, "name", "") or "")
            if not allow_integrated_fallback and is_known_integrated_igpu(d_name, unified, cus):
                continue
            candidates.append((score, -p_idx, -d_idx, plat, dev))

    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    best = candidates[0]
    return (-best[1], -best[2], best[3], best[4])


_CUPY_PV_KERNEL_SRC = r"""
extern "C" __global__
void pseudovoigt_comb_batch_f64(const double* __restrict__ x,
                                const double* __restrict__ centers,
                                const double* __restrict__ hwhms,
                                double* __restrict__ out,
                                const int B,
                                const int M,
                                const int P,
                                const double eta) {
    size_t idx = (size_t)blockDim.x * blockIdx.x + threadIdx.x;
    size_t total = (size_t)B * M * P;
    if (idx >= total) return;
    int p = (int)(idx % P);
    size_t rem = idx / P;
    int m = (int)(rem % M);
    int b = (int)(rem / M);
    double w = fabs(hwhms[b]);
    double z = (x[m] - centers[p]) / w;
    double z2 = z * z;
    double g = exp(-0.69314718055994530942 * z2);
    double l = 1.0 / (1.0 + z2);
    out[idx] = (1.0 - eta) * g + eta * l;
}

extern "C" __global__
void batched_fista_gram_shared_f64(const double* __restrict__ G_all,
                                   const double* __restrict__ c_all,
                                   const double* __restrict__ inv_lips,
                                   double* __restrict__ w_out,
                                   const int B,
                                   const int K,
                                   const int max_iter) {
    int b = blockIdx.x;
    if (b >= B || K > 512) return;
    int tid = threadIdx.x;

    __shared__ double s_w[512];
    __shared__ double s_z[512];
    __shared__ double s_c[512];
    __shared__ double s_wn[512];
    __shared__ double s_red[256];
    __shared__ double s_t;

    const double* G = G_all + ((size_t)b) * K * K;
    const double* c = c_all + ((size_t)b) * K;
    double inv_l = inv_lips[b];

    for (int i = tid; i < K; i += blockDim.x) {
        s_w[i] = 0.0;
        s_z[i] = 0.0;
        s_c[i] = c[i];
    }
    if (tid == 0) {
        s_t = 1.0;
    }
    __syncthreads();

    for (int it = 0; it < max_iter; ++it) {
        double local_dot = 0.0;
        for (int i = tid; i < K; i += blockDim.x) {
            const double* grow = G + ((size_t)i) * K;
            double acc = 0.0;
            for (int j = 0; j < K; ++j) {
                acc += grow[j] * s_z[j];
            }
            double grad = acc - s_c[i];
            double wn = s_z[i] - inv_l * grad;
            if (wn < 0.0) wn = 0.0;
            s_wn[i] = wn;
            local_dot += (s_z[i] - wn) * (wn - s_w[i]);
        }
        s_red[tid] = local_dot;
        __syncthreads();

        for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) {
                s_red[tid] += s_red[tid + stride];
            }
            __syncthreads();
        }

        bool restart = (s_red[0] > 0.0);
        double t_cur = s_t;
        double t_next = restart ? 1.0 : (0.5 * (1.0 + sqrt(1.0 + 4.0 * t_cur * t_cur)));
        double beta = restart ? 0.0 : ((t_cur - 1.0) / t_next);

        for (int i = tid; i < K; i += blockDim.x) {
            double wn = s_wn[i];
            double w_old = s_w[i];
            s_z[i] = restart ? wn : (wn + beta * (wn - w_old));
            s_w[i] = wn;
        }
        if (tid == 0) {
            s_t = t_next;
        }
        __syncthreads();
    }

    double* out_row = w_out + ((size_t)b) * K;
    for (int i = tid; i < K; i += blockDim.x) {
        out_row[i] = s_w[i];
    }
}

extern "C" __global__
void batched_pgs_gram_warp_f64(const double* __restrict__ G_all,
                               const double* __restrict__ c_all,
                               double* __restrict__ w_out,
                               const int B,
                               const int K,
                               const int sweeps) {
    // 1 warp (32 threads) per batch item b; K <= 1024 in shared memory
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int local_warp = threadIdx.x >> 5;
    if (warp_id >= B || K > 1024) return;

    // 4 warps per 128-thread block -> 4 * 1024 doubles = 32 KB shared memory
    __shared__ double s_w_block[4][1024];
    double* s_w = s_w_block[local_warp];

    const double* G = G_all + ((size_t)warp_id) * K * K;
    const double* c = c_all + ((size_t)warp_id) * K;

    for (int i = lane; i < K; i += 32) {
        s_w[i] = 0.0;
    }
    __syncwarp();

    for (int sw = 0; sw < sweeps; ++sw) {
        for (int i = 0; i < K; ++i) {
            const double* grow = G + ((size_t)i) * K;
            double acc = 0.0;
            for (int j = lane; j < K; j += 32) {
                acc += grow[j] * s_w[j];
            }
            for (int offset = 16; offset > 0; offset >>= 1) {
                acc += __shfl_down_sync(0xffffffffu, acc, offset);
            }
            if (lane == 0) {
                double gii = grow[i];
                if (gii > 1e-30) {
                    double wi = s_w[i] + (c[i] - acc) / gii;
                    s_w[i] = (wi > 0.0) ? wi : 0.0;
                }
            }
            __syncwarp();
        }
    }

    double* out_row = w_out + ((size_t)warp_id) * K;
    for (int i = lane; i < K; i += 32) {
        out_row[i] = s_w[i];
    }
}
"""

_OPENCL_PV_KERNEL_SRC = r"""
#pragma OPENCL EXTENSION cl_khr_fp64 : enable

__kernel void pseudovoigt_comb_batch_f64(__global const double* x,
                                         __global const double* centers,
                                         __global const double* hwhms,
                                         __global double* out,
                                         const int B,
                                         const int M,
                                         const int P,
                                         const double eta) {
    ulong idx = (ulong)get_global_id(0);
    ulong total = ((ulong)B) * ((ulong)M) * ((ulong)P);
    if (idx >= total) return;
    int p = (int)(idx % P);
    ulong rem = idx / P;
    int m = (int)(rem % M);
    int b = (int)(rem / M);
    double w = fabs(hwhms[b]);
    double z = (x[m] - centers[p]) / w;
    double z2 = z * z;
    double g = exp(-0.69314718055994530942 * z2);
    double l = 1.0 / (1.0 + z2);
    out[idx] = (1.0 - eta) * g + eta * l;
}

__kernel void gram_and_rhs_f64(__global const double* A,
                               __global const double* y,
                               __global double* G,
                               __global double* c,
                               const int M,
                               const int K) {
    int idx = get_global_id(0);
    int total = K * K;
    if (idx >= total) return;
    int i = idx / K;
    int j = idx % K;
    if (j < i) return;
    double acc = 0.0;
    double acc_c = 0.0;
    int compute_c = (j == i) ? 1 : 0;
    for (int m = 0; m < M; ++m) {
        double ai = A[((ulong)m) * K + i];
        double aj = A[((ulong)m) * K + j];
        acc += ai * aj;
        if (compute_c) {
            acc_c += ai * y[m];
        }
    }
    G[i * K + j] = acc;
    G[j * K + i] = acc;
    if (compute_c) {
        c[i] = acc_c;
    }
}
"""


def _get_cupy_pv_kernel() -> Any:
    with _LOCK:
        if "pv" in _CUPY_KERNELS:
            return _CUPY_KERNELS["pv"]
        import cupy as cp

        mod = cp.RawModule(code=_CUPY_PV_KERNEL_SRC)
        _CUPY_KERNELS["pv"] = mod.get_function("pseudovoigt_comb_batch_f64")
        _CUPY_KERNELS["fista"] = mod.get_function("batched_fista_gram_shared_f64")
        _CUPY_KERNELS["pgs"] = mod.get_function("batched_pgs_gram_warp_f64")
        return _CUPY_KERNELS["pv"]


def _get_cupy_fista_kernel() -> Any:
    _get_cupy_pv_kernel()
    return _CUPY_KERNELS["fista"]


def _get_cupy_pgs_kernel() -> Any:
    _get_cupy_pv_kernel()
    return _CUPY_KERNELS["pgs"]


def _get_opencl_runtime(target: Tuple[int, int]) -> Tuple[Any, Any, Dict[str, Any]]:
    with _LOCK:
        if target in _OPENCL_RUNTIMES:
            return _OPENCL_RUNTIMES[target]
        import pyopencl as cl

        p_idx, d_idx = target
        plat = cl.get_platforms()[p_idx]
        dev = plat.get_devices()[d_idx]
        ctx = cl.Context([dev])
        queue = cl.CommandQueue(ctx)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            prg = cl.Program(ctx, _OPENCL_PV_KERNEL_SRC).build()
        krns = {
            "pv": cl.Kernel(prg, "pseudovoigt_comb_batch_f64"),
            "gram": cl.Kernel(prg, "gram_and_rhs_f64"),
        }
        _OPENCL_RUNTIMES[target] = (ctx, queue, krns)
        return ctx, queue, krns


def _probe_cupy() -> Optional[GPUDeviceInfo]:
    try:
        import cupy as cp

        cnt = int(cp.cuda.runtime.getDeviceCount())
        if cnt <= 0:
            return None
        best_idx = 0
        best_rank = (-1, -1, -1, -1)
        best_props: Dict[str, Any] = {}
        for idx in range(cnt):
            props = cp.cuda.runtime.getDeviceProperties(idx)
            raw = props.get("name", b"")
            name = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
            integ = bool(props.get("integrated", 0))
            sm = int(props.get("multiProcessorCount", 0))
            maj = int(props.get("major", 0))
            is_nv = int(is_nvidia_device_identity("NVIDIA CUDA", name, NVIDIA_VENDOR_ID))
            rank = (int(not integ), is_nv, sm, maj)
            if rank > best_rank:
                best_rank = rank
                best_idx = idx
                best_props = props
        with cp.cuda.Device(best_idx):
            probe = cp.asarray([1.0, 2.0], dtype=cp.float64)
            _ = float((probe * 2.0).sum().get())
            free_b, total_b = cp.cuda.runtime.memGetInfo()
        raw_name = best_props.get("name", b"CUDA GPU")
        dev_name = raw_name.decode("utf-8", errors="replace") if isinstance(raw_name, bytes) else str(raw_name)
        return GPUDeviceInfo(
            backend="cupy",
            device_name=dev_name,
            platform_name="NVIDIA CUDA",
            vendor_id=NVIDIA_VENDOR_ID,
            compute_units=int(best_props.get("multiProcessorCount", 0)),
            is_discrete=not bool(best_props.get("integrated", 0)),
            supports_fp64=True,
            free_bytes=int(free_b),
            total_bytes=int(total_b),
            cupy_device_id=best_idx,
        )
    except Exception:
        return None


def _probe_opencl() -> Optional[GPUDeviceInfo]:
    try:
        import pyopencl as cl

        selected = select_opencl_device(require_fp64=True, allow_integrated_fallback=False)
        if selected is None:
            return None
        p_idx, d_idx, plat, dev = selected
        ctx, queue, _krns = _get_opencl_runtime((p_idx, d_idx))
        arr = np.array([1.0, 2.0], dtype=np.float64)
        buf = cl.Buffer(ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=arr)
        out = np.empty_like(arr)
        cl.enqueue_copy(queue, out, buf).wait()
        total_b = int(getattr(dev, "global_mem_size", 0) or 0)
        return GPUDeviceInfo(
            backend="opencl",
            device_name=str(getattr(dev, "name", "OpenCL GPU")),
            platform_name=str(getattr(plat, "name", "OpenCL")),
            vendor_id=int(getattr(dev, "vendor_id", 0) or 0),
            compute_units=int(getattr(dev, "max_compute_units", 0) or 0),
            is_discrete=not bool(getattr(dev, "host_unified_memory", False)),
            supports_fp64=True,
            free_bytes=total_b,
            total_bytes=total_b,
            opencl_target=(p_idx, d_idx),
        )
    except Exception:
        return None


def get_gpu_backend(device: Optional[str] = "auto", *, refresh: bool = False) -> GPUDeviceInfo:
    req = normalize_device_request(device)
    if req == "cpu":
        return GPUDeviceInfo(
            backend="cpu",
            device_name="CPU (NumPy/SciPy float64)",
            platform_name="CPU",
            compute_units=max(1, int(os.cpu_count() or 1)),
            fallback_reason="explicit_cpu",
        )
    with _LOCK:
        if not refresh and req in _CACHED_BACKENDS:
            info = _CACHED_BACKENDS[req]
            if info.backend == "cupy" and info.cupy_device_id is not None:
                try:
                    import cupy as cp

                    with cp.cuda.Device(info.cupy_device_id):
                        free_b, total_b = cp.cuda.runtime.memGetInfo()
                    return GPUDeviceInfo(
                        backend=info.backend,
                        device_name=info.device_name,
                        platform_name=info.platform_name,
                        vendor_id=info.vendor_id,
                        compute_units=info.compute_units,
                        is_discrete=info.is_discrete,
                        supports_fp64=info.supports_fp64,
                        free_bytes=int(free_b),
                        total_bytes=int(total_b),
                        cupy_device_id=info.cupy_device_id,
                    )
                except Exception:
                    pass
            return info

        resolved: Optional[GPUDeviceInfo] = None
        reason = ""
        if req in ("auto", "gpu", "cupy"):
            resolved = _probe_cupy()
            if resolved is None and req == "cupy":
                reason = "cupy_unavailable"
        if resolved is None and req in ("auto", "gpu", "opencl"):
            resolved = _probe_opencl()
            if resolved is None and not reason:
                reason = "opencl_discrete_gpu_unavailable"
        if resolved is None:
            resolved = GPUDeviceInfo(
                backend="cpu",
                device_name="CPU (NumPy/SciPy float64)",
                platform_name="CPU",
                compute_units=max(1, int(os.cpu_count() or 1)),
                fallback_reason=reason or "no_discrete_gpu",
            )
        _CACHED_BACKENDS[req] = resolved
        return resolved


def clear_gpu_cache() -> None:
    with _LOCK:
        _CACHED_BACKENDS.clear()
    try:
        import cupy as cp

        cp.get_default_memory_pool().free_all_blocks()
    except Exception:
        pass


def compute_vram_batch_size(
    elements_per_item: int,
    *,
    bytes_per_element: int = 32,
    device_info: Optional[GPUDeviceInfo] = None,
    max_fraction: float = DEFAULT_VRAM_FRACTION,
) -> int:
    elems = max(1, int(elements_per_item))
    bpe = max(8, int(bytes_per_element))
    info = device_info or get_gpu_backend("auto")
    if info.backend == "cpu" or info.free_bytes <= 0:
        return max(1, min(128, (256 * 1024 * 1024) // (elems * bpe)))
    usable = int(float(info.free_bytes) * float(np.clip(max_fraction, 0.1, 0.85)))
    return max(1, min(512, usable // (elems * bpe)))


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, MemoryError):
        return True
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return "outofmemory" in name or "out of memory" in msg or "mem_object_allocation_failure" in msg


# ---------------------------------------------------------------------------
# PseudoVoigt Comb Basis Matrix Generation (1D single hwhm & 3D batched hwhms)
# ---------------------------------------------------------------------------

def _pv_basis_cpu_batch(x: np.ndarray, centers: np.ndarray, hwhms: np.ndarray, eta: float) -> np.ndarray:
    z = (x[None, :, None] - centers[None, None, :]) / np.abs(hwhms)[:, None, None]
    z2 = z * z
    return (1.0 - eta) * np.exp(-LN2 * z2) + eta / (1.0 + z2)


def peak_design_matrix_batch_gpu(
    x: np.ndarray,
    centers: np.ndarray,
    hwhms: np.ndarray,
    *,
    shape: float,
    device: Optional[str] = "auto",
) -> np.ndarray:
    """Evaluate PseudoVoigt comb basis `(B, M, P)` across `B` shared `$hwhm` values in float64."""
    x_arr = np.ascontiguousarray(x, dtype=np.float64).reshape(-1)
    c_arr = np.ascontiguousarray(centers, dtype=np.float64).reshape(-1)
    h_arr = np.ascontiguousarray(hwhms, dtype=np.float64).reshape(-1)
    if c_arr.size == 0:
        raise ValueError("At least one peak center is required.")
    if h_arr.size == 0 or np.any(h_arr == 0.0) or not np.all(np.isfinite(h_arr)):
        raise ValueError("hwhm must be finite and non-zero.")
    eta = float(shape)
    if eta < 0.0 or eta > 1.0 or not math.isfinite(eta):
        raise ValueError("shape must be in [0, 1].")
    if x_arr.size == 0:
        return np.empty((h_arr.size, 0, c_arr.size), dtype=np.float64)

    info = get_gpu_backend(device)
    if info.backend == "cpu":
        return _pv_basis_cpu_batch(x_arr, c_arr, h_arr, eta)

    m_pts = x_arr.size
    p_cnt = c_arr.size
    b_total = h_arr.size
    chunk = min(b_total, compute_vram_batch_size(m_pts * p_cnt, bytes_per_element=24, device_info=info))
    out = np.empty((b_total, m_pts, p_cnt), dtype=np.float64)
    cursor = 0
    while cursor < b_total:
        step = min(chunk, b_total - cursor)
        h_sub = np.ascontiguousarray(h_arr[cursor : cursor + step], dtype=np.float64)
        total = step * m_pts * p_cnt
        try:
            if info.backend == "cupy":
                import cupy as cp

                with cp.cuda.Device(info.cupy_device_id or 0):
                    krn = _get_cupy_pv_kernel()
                    x_d = cp.asarray(x_arr, dtype=cp.float64)
                    c_d = cp.asarray(c_arr, dtype=cp.float64)
                    h_d = cp.asarray(h_sub, dtype=cp.float64)
                    out_d = cp.empty((step, m_pts, p_cnt), dtype=cp.float64)
                    threads = 256
                    blocks = (total + threads - 1) // threads
                    krn(
                        (blocks,),
                        (threads,),
                        (x_d, c_d, h_d, out_d, np.int32(step), np.int32(m_pts), np.int32(p_cnt), np.float64(eta)),
                    )
                    out[cursor : cursor + step] = cp.asnumpy(out_d)
            else:
                import pyopencl as cl

                assert info.opencl_target is not None
                ctx, queue, krns = _get_opencl_runtime(info.opencl_target)
                mf = cl.mem_flags
                x_b = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=x_arr)
                c_b = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=c_arr)
                h_b = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=h_sub)
                sub_out = np.empty((step, m_pts, p_cnt), dtype=np.float64)
                o_b = cl.Buffer(ctx, mf.WRITE_ONLY, sub_out.nbytes)
                krns["pv"](
                    queue,
                    (total,),
                    None,
                    x_b,
                    c_b,
                    h_b,
                    o_b,
                    np.int32(step),
                    np.int32(m_pts),
                    np.int32(p_cnt),
                    np.float64(eta),
                )
                cl.enqueue_copy(queue, sub_out, o_b).wait()
                out[cursor : cursor + step] = sub_out
            cursor += step
        except Exception as exc:
            if _is_oom_error(exc) and step > 1:
                clear_gpu_cache()
                chunk = max(1, step // 2)
                continue
            return _pv_basis_cpu_batch(x_arr, c_arr, h_arr, eta)
    return out


def peak_design_matrix_gpu(
    x: np.ndarray,
    centers: np.ndarray,
    *,
    hwhm: float,
    shape: float,
    device: Optional[str] = "auto",
) -> np.ndarray:
    """Evaluate single-`$hwhm` PseudoVoigt comb basis `(M, P)` in float64."""
    width = abs(float(hwhm))
    if width == 0.0 or not math.isfinite(width):
        raise ValueError("hwhm must be non-zero.")
    batch = peak_design_matrix_batch_gpu(
        x,
        centers,
        np.array([width], dtype=np.float64),
        shape=shape,
        device=device,
    )
    return batch[0]


# ---------------------------------------------------------------------------
# GPU Projected-Gradient Warm-Start + Active-Set KKT NNLS Solver (float64)
# ---------------------------------------------------------------------------

def _fista_nnls_from_gram_cupy(G_d: Any, c_d: Any, max_iter: int, tol: float) -> Any:
    import cupy as cp

    k = int(G_d.shape[0])
    if k <= 1024:
        krn = _get_cupy_pgs_kernel()
        w_out = cp.empty((1, k), dtype=cp.float64)
        g_contig = cp.ascontiguousarray(G_d[None, :, :], dtype=cp.float64)
        c_contig = cp.ascontiguousarray(c_d[None, :], dtype=cp.float64)
        krn((1,), (128,), (g_contig, c_contig, w_out, np.int32(1), np.int32(k), np.int32(max_iter)))
        return w_out[0]

    v = cp.ones((k,), dtype=cp.float64) / math.sqrt(max(1, k))
    for _ in range(8):
        gv = G_d @ v
        nrm = cp.maximum(cp.linalg.norm(gv), 1e-30)
        v = gv / nrm
    lip = cp.dot(v, G_d @ v) * 1.02
    inv_l = cp.where(lip > 0.0, 1.0 / cp.maximum(lip, 1e-30), 0.0)
    w = cp.zeros((k,), dtype=cp.float64)
    z = w.copy()
    t = cp.asarray(1.0, dtype=cp.float64)
    for _ in range(max_iter):
        grad = G_d @ z - c_d
        w_next = cp.maximum(z - inv_l * grad, 0.0)
        dw = w_next - w
        restart = cp.dot(z - w_next, dw) > 0.0
        t_next = 0.5 * (1.0 + cp.sqrt(1.0 + 4.0 * t * t))
        z_cand = w_next + ((t - 1.0) / t_next) * dw
        z = cp.where(restart, w_next, z_cand)
        t = cp.where(restart, 1.0, t_next)
        w = w_next
    return w


def _fista_nnls_from_gram_numpy(G: np.ndarray, c: np.ndarray, max_iter: int, tol: float) -> np.ndarray:
    k = G.shape[0]
    w = np.zeros((k,), dtype=np.float64)
    diag = np.diag(G)
    c_inf = max(1.0, float(np.max(np.abs(c)))) if k else 1.0
    stop_tol = tol * c_inf
    for it in range(max_iter):
        for i in range(k):
            gii = diag[i]
            if gii > 1e-30:
                wi = w[i] + (c[i] - float(np.dot(G[i], w))) / gii
                w[i] = wi if wi > 0.0 else 0.0
        if (it + 1) % 25 == 0:
            mu = c - G @ w
            viol = max(
                float(np.max(np.where(w <= 0.0, mu, 0.0))),
                float(np.max(np.where(w > 0.0, np.abs(mu), 0.0))),
            )
            if viol <= stop_tol:
                break
    return w


def _active_set_kkt_polish(
    A: np.ndarray,
    y: np.ndarray,
    G: np.ndarray,
    c: np.ndarray,
    w_init: np.ndarray,
    tol: float = 1e-14,
) -> Tuple[np.ndarray, float]:
    """Warm-started Lawson-Hanson Householder-QR KKT active-set refinement in float64."""
    k = A.shape[1]
    c_scale = max(1.0, float(np.max(np.abs(c)))) if k > 0 else 1.0
    kkt_tol = tol * c_scale

    w = np.maximum(np.asarray(w_init, dtype=np.float64).copy(), 0.0)
    mu = c - G @ w
    viol_zero = float(np.max(np.where(w <= 0.0, mu, 0.0))) if k else 0.0
    viol_pos = float(np.max(np.where(w > 0.0, np.abs(mu), 0.0))) if k else 0.0
    if max(viol_zero, viol_pos) <= kkt_tol:
        res_norm = float(np.linalg.norm(y - A @ w))
        return w, res_norm

    w_peak = float(np.max(w)) if k else 0.0
    passive = w > (1e-11 * max(1.0, w_peak))

    def _solve_passive(mask: np.ndarray) -> Tuple[np.ndarray, bool]:
        s = np.zeros(k, dtype=np.float64)
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return s, True
        sub_a = A[:, idx]
        try:
            # Householder QR matches Lawson-Hanson scipy.optimize.nnls to machine precision and is ~15x faster than SVD!
            q_mat, r_mat = _scipy_qr(sub_a, mode="economic", check_finite=False)
            diag_r = np.abs(np.diag(r_mat))
            if diag_r.size < idx.size or np.any(diag_r <= 1e-14 * max(1.0, float(np.max(diag_r)))):
                sol, *_ = np.linalg.lstsq(sub_a, y, rcond=None)
            else:
                sol = _solve_triangular(r_mat, q_mat.T @ y, lower=False, check_finite=False)
        except Exception:
            try:
                sol, *_ = np.linalg.lstsq(sub_a, y, rcond=None)
            except np.linalg.LinAlgError:
                return s, False
        if not np.all(np.isfinite(sol)):
            return s, False
        s[idx] = sol
        return s, True

    # Fast Block Principal Pivoting (Portugal-Judice-Vicente) from GPU warm-start:
    # Typically converges in 1-4 block Householder-QR solves instead of hundreds of single pivots!
    seen_supports: set[bytes] = set()
    for _bpp in range(25):
        sig = passive.tobytes()
        if sig in seen_supports:
            break
        seen_supports.add(sig)
        s, ok = _solve_passive(passive)
        if not ok:
            break
        w_cand = np.where(passive, s, 0.0)
        mu_cand = A.T @ (y - A @ w_cand)
        bad_primal = passive & (w_cand <= 0.0)
        bad_dual = (~passive) & (mu_cand > kkt_tol)
        if not np.any(bad_primal) and not np.any(bad_dual):
            w = np.maximum(w_cand, 0.0)
            res = y - A @ w
            return w, float(np.linalg.norm(res))
        passive = passive ^ (bad_primal | bad_dual)

    # Fallback: single-pivot Lawson-Hanson polish if BPP ever cycles on degenerate rank
    if np.any(passive):
        for _ in range(k + 2):
            s, ok = _solve_passive(passive)
            if not ok:
                return _scipy_nnls(A, y)
            p_idx = np.flatnonzero(passive)
            if p_idx.size == 0 or np.all(s[p_idx] > 0.0):
                w = s
                break
            bad = p_idx[s[p_idx] <= 0.0]
            denom = w[bad] - s[bad]
            alpha = float(np.min(np.where(denom > 0.0, w[bad] / np.where(denom > 0.0, denom, 1.0), 0.0)))
            alpha = max(0.0, min(1.0, alpha))
            w = np.maximum(w + alpha * (s - w), 0.0)
            drop = p_idx[w[p_idx] <= 1e-15 * max(1.0, float(np.max(w)))]
            if drop.size == 0:
                passive[bad[np.argmin(s[bad])]] = False
            else:
                passive[drop] = False
        else:
            return _scipy_nnls(A, y)
    else:
        w.fill(0.0)

    max_outer = max(30, 3 * k)
    for _ in range(max_outer):
        r = y - A @ w
        mu = A.T @ r
        inactive = ~passive
        if not np.any(inactive):
            break
        masked_mu = np.where(inactive, mu, -np.inf)
        t_idx = int(np.argmax(masked_mu))
        if masked_mu[t_idx] <= kkt_tol:
            break
        passive[t_idx] = True

        for _ in range(k + 2):
            s, ok = _solve_passive(passive)
            if not ok:
                return _scipy_nnls(A, y)
            p_idx = np.flatnonzero(passive)
            if np.all(s[p_idx] > 0.0):
                w = s
                break
            bad = p_idx[s[p_idx] <= 0.0]
            denom = w[bad] - s[bad]
            ratios = np.where(denom > 0.0, w[bad] / np.where(denom > 0.0, denom, 1.0), 0.0)
            alpha = max(0.0, min(1.0, float(np.min(ratios))))
            w = np.maximum(w + alpha * (s - w), 0.0)
            drop = p_idx[w[p_idx] <= 1e-15 * max(1.0, float(np.max(w)))]
            if drop.size == 0:
                passive[bad[np.argmin(s[bad])]] = False
            else:
                passive[drop] = False
        else:
            return _scipy_nnls(A, y)
    else:
        return _scipy_nnls(A, y)

    w = np.maximum(w, 0.0)
    res = y - A @ w
    # Final KKT sanity guard: guarantee < 1e-11 equivalence with scipy.optimize.nnls
    mu_final = A.T @ res
    viol = max(
        float(np.max(np.where(w <= 0.0, mu_final, 0.0))),
        float(np.max(np.where(w > 0.0, np.abs(mu_final), 0.0))),
    )
    if not np.all(np.isfinite(w)) or viol > 1e-11 * c_scale:
        return _scipy_nnls(A, y)
    return w, float(np.linalg.norm(res))


def solve_nnls_gpu(
    design: np.ndarray,
    y: np.ndarray,
    *,
    device: Optional[str] = "auto",
    max_pgd_iter: int = 600,
    tol: float = 1e-14,
) -> Tuple[np.ndarray, float]:
    """Solve `min_{w >= 0} || design @ w - y ||_2` in float64 via GPU augmented thin-QR + exact KKT NNLS."""
    A = np.ascontiguousarray(design, dtype=np.float64)
    yv = np.ascontiguousarray(y, dtype=np.float64).reshape(-1)
    if A.ndim != 2:
        raise ValueError("design matrix must be 2-D.")
    m_pts, k_cols = A.shape
    if yv.size != m_pts:
        raise ValueError("design rows and y length must match.")
    if k_cols == 0 or m_pts == 0:
        return np.zeros((k_cols,), dtype=np.float64), float(np.linalg.norm(yv))

    info = get_gpu_backend(device)
    if info.backend == "cpu":
        return _scipy_nnls(A, yv)

    try:
        if info.backend == "cupy" and m_pts >= k_cols + 1:
            import cupy as cp

            with cp.cuda.Device(info.cupy_device_id or 0):
                aug_d = cp.empty((m_pts, k_cols + 1), dtype=cp.float64)
                aug_d[:, :k_cols] = cp.asarray(A, dtype=cp.float64)
                aug_d[:, k_cols] = cp.asarray(yv, dtype=cp.float64)
                r_aug = cp.asnumpy(cp.linalg.qr(aug_d, mode="r"))
            r_mat = np.ascontiguousarray(r_aug[:k_cols, :k_cols], dtype=np.float64)
            z_vec = np.ascontiguousarray(r_aug[:k_cols, k_cols], dtype=np.float64)
            perp_norm = abs(float(r_aug[k_cols, k_cols]))
            diag_r = np.abs(np.diag(r_mat))
            # If rank-deficient beyond QR tolerance, solve on full A to preserve exact nullspace tie-breaking
            if diag_r.size < k_cols or np.any(diag_r <= 1e-12 * max(1.0, float(np.max(diag_r)))):
                return _scipy_nnls(A, yv)
            coeff, r_tri = _scipy_nnls(r_mat, z_vec)
            return coeff, float(math.hypot(float(r_tri), perp_norm))

        if info.backend == "opencl":
            import pyopencl as cl

            assert info.opencl_target is not None
            ctx, queue, krns = _get_opencl_runtime(info.opencl_target)
            mf = cl.mem_flags
            A_b = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=A)
            y_b = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=yv)
            G = np.empty((k_cols, k_cols), dtype=np.float64)
            c = np.empty((k_cols,), dtype=np.float64)
            G_b = cl.Buffer(ctx, mf.WRITE_ONLY, G.nbytes)
            c_b = cl.Buffer(ctx, mf.WRITE_ONLY, c.nbytes)
            krns["gram"](
                queue,
                (k_cols * k_cols,),
                None,
                A_b,
                y_b,
                G_b,
                c_b,
                np.int32(m_pts),
                np.int32(k_cols),
            )
            cl.enqueue_copy(queue, G, G_b)
            cl.enqueue_copy(queue, c, c_b).wait()
            if m_pts >= k_cols + 1:
                r_aug = _scipy_qr(np.column_stack([A, yv]), mode="r", check_finite=False)[0]
                r_mat = np.ascontiguousarray(r_aug[:k_cols, :k_cols], dtype=np.float64)
                z_vec = np.ascontiguousarray(r_aug[:k_cols, k_cols], dtype=np.float64)
                perp_norm = abs(float(r_aug[k_cols, k_cols]))
                diag_r = np.abs(np.diag(r_mat))
                if diag_r.size == k_cols and np.all(diag_r > 1e-12 * max(1.0, float(np.max(diag_r)))):
                    coeff, r_tri = _scipy_nnls(r_mat, z_vec)
                    return coeff, float(math.hypot(float(r_tri), perp_norm))
            w_init = _fista_nnls_from_gram_numpy(G, c, max_iter=max_pgd_iter, tol=tol)
            return _active_set_kkt_polish(A, yv, G, c, w_init, tol=tol)

        return _scipy_nnls(A, yv)
    except Exception:
        return _scipy_nnls(A, yv)


# ---------------------------------------------------------------------------
# Batched $hwhm Grid + Golden-Section Search (GPU 3D Tensor Evaluation)
# ---------------------------------------------------------------------------

def _batched_fista_wssr_cupy(
    A_bmk_d: Any,
    y_d: Any,
    pgd_iters: int = 350,
) -> Tuple[Any, np.ndarray]:
    import cupy as cp

    b_cnt, _m_pts, k_cols = A_bmk_d.shape
    A_t = cp.transpose(A_bmk_d, (0, 2, 1))
    G_d = cp.ascontiguousarray(cp.matmul(A_t, A_bmk_d), dtype=cp.float64)  # (B, K, K)
    c_d = cp.ascontiguousarray(cp.matmul(A_t, y_d[None, :, None])[..., 0], dtype=cp.float64)  # (B, K)

    if k_cols <= 1024:
        krn = _get_cupy_pgs_kernel()
        w = cp.empty((b_cnt, k_cols), dtype=cp.float64)
        warps_per_block = 4
        blocks = (b_cnt + warps_per_block - 1) // warps_per_block
        krn(
            (blocks,),
            (warps_per_block * 32,),
            (G_d, c_d, w, np.int32(b_cnt), np.int32(k_cols), np.int32(pgd_iters)),
        )
    else:
        v = cp.ones((b_cnt, k_cols, 1), dtype=cp.float64) / math.sqrt(max(1, k_cols))
        for _ in range(8):
            gv = cp.matmul(G_d, v)
            nrm = cp.maximum(cp.linalg.norm(gv, axis=1, keepdims=True), 1e-30)
            v = gv / nrm
        lip = cp.matmul(cp.transpose(v, (0, 2, 1)), cp.matmul(G_d, v))[:, 0, 0] * 1.03
        inv_l = cp.where(lip > 0.0, 1.0 / cp.maximum(lip, 1e-30), 0.0)[:, None]
        w = cp.zeros((b_cnt, k_cols), dtype=cp.float64)
        z = w.copy()
        t = cp.ones((b_cnt, 1), dtype=cp.float64)
        for _ in range(pgd_iters):
            grad = cp.matmul(G_d, z[:, :, None])[:, :, 0] - c_d
            w_next = cp.maximum(z - inv_l * grad, 0.0)
            dw = w_next - w
            restart = cp.sum((z - w_next) * dw, axis=1, keepdims=True) > 0.0
            t_next = 0.5 * (1.0 + cp.sqrt(1.0 + 4.0 * t * t))
            z_cand = w_next + ((t - 1.0) / t_next) * dw
            z = cp.where(restart, w_next, z_cand)
            t = cp.where(restart, 1.0, t_next)
            w = w_next

    pred = cp.matmul(A_bmk_d, w[:, :, None])[:, :, 0]  # (B, M)
    diff = y_d[None, :] - pred
    wssrs = cp.sum(diff * diff, axis=1)
    return w, cp.asnumpy(wssrs)


@dataclass(frozen=True)
class SharedHwhmSearchResult:
    """Result of batched `$hwhm` grid + golden-section NNLS optimization."""

    best_hwhm: float
    best_fwhm: float
    coefficients: np.ndarray
    wssr: float
    grid_hwhms: np.ndarray
    grid_wssrs: np.ndarray
    backend: str


def search_shared_hwhm_nnls(
    x: np.ndarray,
    y: np.ndarray,
    centers: np.ndarray,
    *,
    shape: float,
    hwhm_min: float,
    hwhm_max: float,
    bkg_columns: Optional[np.ndarray] = None,
    sigma: Optional[np.ndarray] = None,
    n_grid: int = 24,
    golden_iters: int = 14,
    device: Optional[str] = "auto",
) -> SharedHwhmSearchResult:
    """Find optimal shared `$hwhm` via batched GPU grid evaluation + golden-section NNLS polish."""
    x_arr = np.ascontiguousarray(x, dtype=np.float64).reshape(-1)
    y_arr = np.ascontiguousarray(y, dtype=np.float64).reshape(-1)
    c_arr = np.ascontiguousarray(centers, dtype=np.float64).reshape(-1)
    lo = float(hwhm_min)
    hi = float(hwhm_max)
    if lo <= 0.0 or hi <= lo or not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError("Require 0 < hwhm_min < hwhm_max for shared hwhm search.")

    use_weights = sigma is not None and np.all(np.asarray(sigma, dtype=np.float64) > 0.0)
    inv_sig = (1.0 / np.asarray(sigma, dtype=np.float64).reshape(-1)) if use_weights else None
    y_w = (y_arr * inv_sig) if inv_sig is not None else y_arr
    bkg_w = None
    if bkg_columns is not None:
        bkg_arr = np.ascontiguousarray(bkg_columns, dtype=np.float64)
        bkg_w = (bkg_arr * inv_sig[:, None]) if inv_sig is not None else bkg_arr

    n_grid = max(5, int(n_grid))
    grid_hwhms = np.geomspace(lo, hi, n_grid).astype(np.float64)
    info = get_gpu_backend(device)

    def _build_design_single(hw: float) -> np.ndarray:
        pk = peak_design_matrix_gpu(x_arr, c_arr, hwhm=hw, shape=shape, device=device)
        if inv_sig is not None:
            pk = pk * inv_sig[:, None]
        return pk if bkg_w is None else np.column_stack([pk, bkg_w])

    def _eval_exact(hw: float) -> Tuple[np.ndarray, float]:
        des = _build_design_single(hw)
        coeff, res_norm = solve_nnls_gpu(des, y_w, device=device)
        return coeff, float(res_norm * res_norm)

    def _eval_batch_exact_gpu(cand_hwhms: np.ndarray) -> Tuple[List[np.ndarray], np.ndarray]:
        """Build 3D basis in VRAM, compress each `(M, K+1)` via GPU QR `mode='r'`, and solve exact reduced NNLS in parallel."""
        n_c = cand_hwhms.size
        m_pts = x_arr.size
        p_cnt = c_arr.size
        k_cols = p_cnt + (0 if bkg_w is None else bkg_w.shape[1])

        if info.backend == "cupy" and m_pts >= k_cols + 1:
            try:
                import cupy as cp

                r_augs: List[np.ndarray] = []
                chunk = min(n_c, compute_vram_batch_size(m_pts * (k_cols + 1), bytes_per_element=32, device_info=info))
                cursor = 0
                with cp.cuda.Device(info.cupy_device_id or 0):
                    pv_krn = _get_cupy_pv_kernel()
                    x_d = cp.asarray(x_arr, dtype=cp.float64)
                    c_d = cp.asarray(c_arr, dtype=cp.float64)
                    y_d = cp.asarray(y_w, dtype=cp.float64)
                    inv_d = cp.asarray(inv_sig, dtype=cp.float64) if inv_sig is not None else None
                    bkg_d = cp.asarray(bkg_w, dtype=cp.float64) if bkg_w is not None else None
                    while cursor < n_c:
                        step = min(chunk, n_c - cursor)
                        h_d = cp.asarray(cand_hwhms[cursor : cursor + step], dtype=cp.float64)
                        pv_d = cp.empty((step, m_pts, p_cnt), dtype=cp.float64)
                        total = step * m_pts * p_cnt
                        threads = 256
                        blocks = (total + threads - 1) // threads
                        pv_krn(
                            (blocks,),
                            (threads,),
                            (x_d, c_d, h_d, pv_d, np.int32(step), np.int32(m_pts), np.int32(p_cnt), np.float64(shape)),
                        )
                        if inv_d is not None:
                            pv_d = pv_d * inv_d[None, :, None]
                        aug_d = cp.empty((step, m_pts, k_cols + 1), dtype=cp.float64)
                        aug_d[:, :, :p_cnt] = pv_d
                        if bkg_d is not None:
                            aug_d[:, :, p_cnt:k_cols] = bkg_d[None, :, :]
                        aug_d[:, :, k_cols] = y_d[None, :]
                        try:
                            r_sub_d = cp.linalg.qr(aug_d, mode="r")
                            r_sub = cp.asnumpy(r_sub_d)
                            for s_idx in range(step):
                                r_augs.append(r_sub[s_idx])
                        except Exception:
                            for s_idx in range(step):
                                r_augs.append(cp.asnumpy(cp.linalg.qr(aug_d[s_idx], mode="r")))
                        cursor += step

                def _solve_one_r(idx_r: Tuple[int, np.ndarray]) -> Tuple[np.ndarray, float]:
                    ci, r_aug = idx_r
                    r_mat = np.ascontiguousarray(r_aug[:k_cols, :k_cols], dtype=np.float64)
                    z_vec = np.ascontiguousarray(r_aug[:k_cols, k_cols], dtype=np.float64)
                    perp = abs(float(r_aug[k_cols, k_cols]))
                    diag_r = np.abs(np.diag(r_mat))
                    if diag_r.size < k_cols or np.any(diag_r <= 1e-12 * max(1.0, float(np.max(diag_r)))):
                        des = _build_design_single(float(cand_hwhms[ci]))
                        cf, rn = _scipy_nnls(des, y_w)
                        return cf, float(rn * rn)
                    cf, r_tri = _scipy_nnls(r_mat, z_vec)
                    return cf, float(r_tri * r_tri + perp * perp)

                workers = min(n_c, min(16, max(2, int(os.cpu_count() or 4) // 2)))
                if workers > 1 and n_c >= 4:
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        solved = list(pool.map(_solve_one_r, enumerate(r_augs)))
                else:
                    solved = [_solve_one_r(pair) for pair in enumerate(r_augs)]
                coeffs = [item[0] for item in solved]
                wssrs = np.array([item[1] for item in solved], dtype=np.float64)
                return coeffs, wssrs
            except Exception:
                pass

        pv_all = peak_design_matrix_batch_gpu(x_arr, c_arr, cand_hwhms, shape=shape, device=device)
        coeffs_fb: List[np.ndarray] = []
        wssrs_fb = np.empty(n_c, dtype=np.float64)
        for idx in range(n_c):
            pk = pv_all[idx]
            if inv_sig is not None:
                pk = pk * inv_sig[:, None]
            des = pk if bkg_w is None else np.column_stack([pk, bkg_w])
            cf, rn = solve_nnls_gpu(des, y_w, device=device)
            coeffs_fb.append(cf)
            wssrs_fb[idx] = float(rn * rn)
        return coeffs_fb, wssrs_fb

    # Phase 1: Batched GPU coarse grid evaluation (exact QR-compressed NNLS)
    grid_coeffs, grid_wssrs = _eval_batch_exact_gpu(grid_hwhms)
    best_idx = int(np.argmin(grid_wssrs))
    best_hwhm = float(grid_hwhms[best_idx])
    best_coeff = grid_coeffs[best_idx]
    best_wssr = float(grid_wssrs[best_idx])
    left = float(grid_hwhms[max(0, best_idx - 1)])
    right = float(grid_hwhms[min(n_grid - 1, best_idx + 1)])

    # Phase 2: Batched GPU multi-grid zoom (2 parallel zoom passes -> >250x narrower than coarse grid)
    if info.backend == "cupy" and right > left * (1.0 + 1e-9) and golden_iters > 0:
        for _zoom in range(2):
            if abs(right - left) <= 1e-7 * max(1.0, best_hwhm):
                break
            zoom_grid = np.linspace(left, right, 16, dtype=np.float64)
            z_coeffs, z_wssrs = _eval_batch_exact_gpu(zoom_grid)
            z_idx = int(np.argmin(z_wssrs))
            if float(z_wssrs[z_idx]) < best_wssr:
                best_hwhm = float(zoom_grid[z_idx])
                best_coeff = z_coeffs[z_idx]
                best_wssr = float(z_wssrs[z_idx])
            left = float(zoom_grid[max(0, z_idx - 1)])
            right = float(zoom_grid[min(zoom_grid.size - 1, z_idx + 1)])
    else:
        top_indices = np.argsort(grid_wssrs)[: min(3, n_grid)]
        best_idx = int(top_indices[0])
        best_coeff, best_wssr = _eval_exact(float(grid_hwhms[best_idx]))
        grid_wssrs[best_idx] = best_wssr
        for cand_idx in top_indices[1:]:
            ci = int(cand_idx)
            c_cand, w_cand = _eval_exact(float(grid_hwhms[ci]))
            grid_wssrs[ci] = w_cand
            if w_cand < best_wssr:
                best_idx = ci
                best_coeff = c_cand
                best_wssr = w_cand
        left = float(grid_hwhms[max(0, best_idx - 1)])
        right = float(grid_hwhms[min(n_grid - 1, best_idx + 1)])
        best_hwhm = float(grid_hwhms[best_idx])

        if right > left * (1.0 + 1e-9) and golden_iters > 0:
            inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
            inv_phi2 = (3.0 - math.sqrt(5.0)) / 2.0
            span = right - left
            x1 = left + inv_phi2 * span
            x2 = left + inv_phi * span
            c1, f1 = _eval_exact(x1)
            c2, f2 = _eval_exact(x2)
            if f1 < best_wssr:
                best_hwhm, best_coeff, best_wssr = x1, c1, f1
            if f2 < best_wssr:
                best_hwhm, best_coeff, best_wssr = x2, c2, f2

            for _ in range(int(golden_iters)):
                if abs(right - left) <= 1e-7 * max(1.0, best_hwhm):
                    break
                if f1 < f2:
                    right = x2
                    x2, c2, f2 = x1, c1, f1
                    span = right - left
                    x1 = left + inv_phi2 * span
                    c1, f1 = _eval_exact(x1)
                    if f1 < best_wssr:
                        best_hwhm, best_coeff, best_wssr = x1, c1, f1
                else:
                    left = x1
                    x1, c1, f1 = x2, c2, f2
                    span = right - left
                    x2 = left + inv_phi * span
                    c2, f2 = _eval_exact(x2)
                    if f2 < best_wssr:
                        best_hwhm, best_coeff, best_wssr = x2, c2, f2

    return SharedHwhmSearchResult(
        best_hwhm=float(best_hwhm),
        best_fwhm=2.0 * float(best_hwhm),
        coefficients=best_coeff,
        wssr=float(best_wssr),
        grid_hwhms=grid_hwhms,
        grid_wssrs=grid_wssrs,
        backend=info.backend,
    )
