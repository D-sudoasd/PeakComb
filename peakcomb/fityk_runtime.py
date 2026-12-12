"""Locate cfityk, run a Lua script, and parse Fityk .peaks output."""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .models import BackgroundKind, Component, PeakSeed, Session
from .analysis import components_from_arrays
from .lua import center_bounds, hwhm_bounds

PEAKCOMB_CFITYK_ENV = "PEAKCOMB_CFITYK"
PEAKTRACE_CFITYK_ENV = "FITYK_FLOW_CFITYK"
RAW_ID_RE = re.compile(r"^%_(\S+)$")
PEAKTRACE_ROOT = Path(__file__).resolve().parent.parent.parent / "PeakTrace"


class FitykRuntimeError(RuntimeError):
    """Raised when cfityk cannot be run or its output cannot be parsed."""


class FitykConstraintError(FitykRuntimeError):
    """Returned parameters are consistent but outside the generated model."""


@dataclass
class ParsedPeak:
    raw_id: str
    peak_type: str
    center: float
    height: float
    area: float
    fwhm: float
    parameters: list[float]


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _candidate_paths(explicit: str | None = None) -> list[Path]:
    roots = [_project_root()]
    if PEAKTRACE_ROOT.exists():
        roots.append(PEAKTRACE_ROOT)
    bundled: list[Path] = []
    for root in roots:
        bundled.extend(
            [
                root / "Fityk" / "cfityk.exe",
                root / "Fityk" / "bin" / "cfityk.exe",
            ]
        )
    env_paths = [
        explicit,
        os.environ.get(PEAKCOMB_CFITYK_ENV),
        os.environ.get(PEAKTRACE_CFITYK_ENV),
        shutil.which("cfityk"),
        shutil.which("cfityk.exe"),
    ]
    system: list[Path] = []
    for env_name in ("ProgramFiles", "ProgramFiles(x86)"):
        root = os.environ.get(env_name)
        if root:
            system.append(Path(root) / "Fityk" / "cfityk.exe")
    paths: list[Path] = []
    for item in [*env_paths, *bundled, *system]:
        if not item:
            continue
        paths.append(Path(item))
    return paths


def detect_cfityk(explicit: str | None = None) -> Path | None:
    for candidate in _candidate_paths(explicit):
        if candidate.is_file():
            return candidate
        resolved = shutil.which(str(candidate))
        if resolved:
            return Path(resolved)
    return None


def parse_peaks_text(text: str, *, strict: bool = False) -> list[ParsedPeak]:
    peaks: list[ParsedPeak] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split()
        if strict and len(parts) >= 2 and parts[1] == "PseudoVoigt" and len(parts) != 10:
            raise FitykRuntimeError("Incomplete Fityk PseudoVoigt row.")
        if len(parts) < 6:
            continue
        if parts[1] not in {"PseudoVoigt", "PseudoVoigtA"}:
            continue
        match = RAW_ID_RE.match(parts[0])
        raw_id = match.group(1) if match else parts[0].lstrip("%_")
        try:
            parameters = [float(value) for value in parts[6:]]
            peaks.append(
                ParsedPeak(
                    raw_id=raw_id,
                    peak_type=parts[1],
                    center=float(parts[2]),
                    height=float(parts[3]),
                    area=float(parts[4]),
                    fwhm=float(parts[5]),
                    parameters=parameters,
                )
            )
        except ValueError as exc:
            if strict:
                raise FitykRuntimeError("Unreadable Fityk PseudoVoigt row.") from exc
            continue
    return peaks


def fitted_background(text: str, kind: BackgroundKind) -> list[float]:
    """Read the polynomial in the coordinate system declared by render_fit_lua."""
    expected = {
        BackgroundKind.NONE: None,
        BackgroundKind.CONSTANT: "Bg0",
        BackgroundKind.LINEAR: "Bg1",
        BackgroundKind.QUADRATIC: "Bg2",
    }[kind]
    rows = []
    for line in text.splitlines():
        parts = line.split()
        if not parts or parts[0].startswith("#"):
            continue
        if len(parts) < 2 or not parts[0].startswith("%"):
            raise FitykRuntimeError("Malformed Fityk model row.")
        if parts[1].startswith("Bg"):
            rows.append(parts)
        elif parts[1] != "PseudoVoigt":
            raise FitykRuntimeError("Unexpected term in the fitted Fityk model.")
    if expected is None and not rows:
        return []
    if len(rows) != 1 or rows[0][1] != expected:
        raise FitykRuntimeError(f"Missing or unexpected Fityk background (expected {kind.value}).")
    try:
        coefficients = [float(token) for token in rows[0][6:]]
    except ValueError as exc:
        raise FitykRuntimeError("Unreadable Fityk background coefficients.") from exc
    if len(coefficients) != int(expected[-1]) + 1 or not all(map(math.isfinite, coefficients)):
        raise FitykRuntimeError("Invalid Fityk background coefficients.")
    return coefficients


def fit_objective(text: str, count: int) -> float:
    """Return cfityk's own weighted objective, separate from the data-space residual."""
    match = re.fullmatch(r"FIT_OK\s+wssr=(\S+)\s+n_peaks=(\d+)", text.strip())
    if not match or int(match[2]) != count:
        raise FitykRuntimeError("Missing or inconsistent Fityk completion record.")
    try:
        value = float(match[1])
    except ValueError as exc:
        raise FitykRuntimeError("Invalid Fityk objective.") from exc
    if not math.isfinite(value) or value < 0:
        raise FitykRuntimeError("Invalid Fityk objective.")
    return value


def _validate_model(parsed: list[ParsedPeak], count: int) -> None:
    if not parsed or len(parsed) != count or len({p.raw_id for p in parsed}) != count:
        raise FitykRuntimeError("Missing, repeated or unexpected Fityk peaks.")
    for peak in parsed:
        values = (peak.center, peak.height, peak.area, peak.fwhm, *peak.parameters)
        if peak.peak_type != "PseudoVoigt" or len(peak.parameters) != 4 or not all(map(math.isfinite, values)):
            raise FitykRuntimeError("Invalid Fityk PseudoVoigt parameters.")
        height, center, hwhm, shape = peak.parameters
        if (not math.isclose(height, peak.height) or not math.isclose(center, peak.center)
                or not math.isclose(2 * hwhm, peak.fwhm)):
            raise FitykRuntimeError("Fityk peak fields do not match their parameters.")
        if (not math.isclose(peak.fwhm, parsed[0].fwhm, rel_tol=1e-10)
                or not math.isclose(shape, parsed[0].parameters[3], rel_tol=1e-10)):
            raise FitykRuntimeError("Fityk components do not share one width and shape.")


def _check_bound(peak: ParsedPeak, field: str, value: float, bounds: tuple[float, float]) -> None:
    # The model is written with 12 significant digits and read back with 17.
    lo, hi = (float(f"{limit:.12g}") for limit in bounds)
    if not lo <= value <= hi:
        raise FitykConstraintError(
            f"Peak {peak.raw_id} {field}={value:.17g} outside [{lo:.12g}, {hi:.12g}]."
        )


def components_from_peaks(
    session: Session,
    parsed: list[ParsedPeak],
    seeds: list[PeakSeed],
) -> list[Component]:
    _validate_model(parsed, len(seeds))
    # Fityk's "info peaks" follows function insertion order. Pair before
    # sorting so crossing centers retain each seed's bounds and identity.
    fitted = []
    shape_bounds = (0.0, 1.0) if session.refine_shared_shape else (session.shape, session.shape)
    for peak, seed in zip(parsed, seeds, strict=True):
        height, center, hwhm, shape = peak.parameters
        _check_bound(peak, "height", height, (0.0, 1e12))
        _check_bound(peak, "center", center, center_bounds(session, seed.center))
        _check_bound(peak, "hwhm", hwhm, hwhm_bounds(session))
        _check_bound(peak, "shape", shape, shape_bounds)
        fitted.append(PeakSeed(center, height, visible=seed.visible, label=seed.label))
    fitted.sort(key=lambda item: item.center)
    return components_from_arrays(
        session, fitted, [item.height for item in fitted],
        fwhm=2 * parsed[0].parameters[2], shape=parsed[0].parameters[3],
    )


def run_cfityk(
    script_path: Path,
    *,
    cfityk_path: str | Path | None = None,
    timeout: float = 120.0,
) -> subprocess.CompletedProcess[str]:
    executable = detect_cfityk(str(cfityk_path) if cfityk_path else None)
    if executable is None:
        raise FitykRuntimeError(
            "cfityk.exe was not found. Set PEAKCOMB_CFITYK or install Fityk."
        )
    # Let the working directory locate the input and outputs once. Passing
    # the caller's relative prefix a second time can silently run no script.
    command = [str(executable.resolve()), "-q", "-I", "-n", script_path.name]
    try:
        completed = subprocess.run(
            command, check=False, capture_output=True, text=True, errors="replace",
            timeout=timeout, cwd=str(script_path.parent),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired as exc:
        raise FitykRuntimeError(f"cfityk timed out after {timeout:g} seconds.") from exc
    if completed.returncode != 0:
        raise FitykRuntimeError(
            f"cfityk exited {completed.returncode}: {completed.stderr or completed.stdout}"
        )
    return completed
