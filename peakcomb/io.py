"""Load two-column XRD spectra from common ASCII formats."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .models import AXIS_D_A, DEFAULT_ENERGY_KEV, DEFAULT_WAVELENGTH_A, Spectrum, X_RAY_KEV_ANGSTROM

TEXT_ENCODINGS = ("utf-8-sig", "utf-8", "gb18030", "cp936", "latin1")
SUPPORTED_SUFFIXES = {".xy", ".xye", ".chi", ".csv", ".txt", ".dat"}


class SpectrumLoadError(ValueError):
    """Raised when a spectrum file cannot be parsed."""


def wavelength_from_energy_kev(energy_kev: float) -> float:
    if not np.isfinite(energy_kev) or energy_kev <= 0:
        raise SpectrumLoadError("Photon energy must be positive and finite (keV).")
    return X_RAY_KEV_ANGSTROM / float(energy_kev)


def energy_from_wavelength_a(wavelength_a: float) -> float:
    if not np.isfinite(wavelength_a) or wavelength_a <= 0:
        raise SpectrumLoadError("Wavelength must be positive and finite (Å).")
    return X_RAY_KEV_ANGSTROM / float(wavelength_a)


def _decode(path: Path) -> str:
    data = path.read_bytes()
    last_error: Exception | None = None
    for encoding in TEXT_ENCODINGS:
        try:
            return data.decode(encoding)
        except UnicodeDecodeError as exc:
            last_error = exc
    raise SpectrumLoadError(f"Cannot decode {path}: {last_error}")


def _parse_row(line: str) -> list[float] | None:
    stripped = line.strip()
    if not stripped or stripped[0] in "#@!;/%":
        return None
    # Preserve field positions. Splitting "2.31,,4" on whitespace after
    # replacing separators would silently turn the uncertainty into intensity.
    delimiter = next((sep for sep in (",", "\t", ";") if sep in stripped), None)
    if delimiter == ";" and len(stripped.split(";", 1)[0].split()) >= 2:
        # A trailing semicolon can also introduce a comment in whitespace XY.
        delimiter = None
    parts = stripped.split(delimiter)
    if len(parts) < 2:
        return None
    try:
        x, y = (float(part) if part.strip() else np.nan for part in parts[:2])
    except ValueError:
        return None
    if len(parts) < 3:
        return [x, y]
    try:
        return [x, y, float(parts[2])]
    except ValueError:
        return [x, y, np.nan] if delimiter else [x, y]


def load_spectrum(
    path: str | Path,
    *,
    axis: str = AXIS_D_A,
    wavelength_a: float | None = None,
    energy_kev: float | None = None,
) -> Spectrum:
    file_path = Path(path)
    if not file_path.is_file():
        raise SpectrumLoadError(f"File not found: {file_path}")
    text = _decode(file_path)
    rows: list[list[float]] = []
    for line in text.splitlines():
        parsed = _parse_row(line)
        if parsed is not None:
            rows.append(parsed)
    if len(rows) < 3:
        raise SpectrumLoadError(f"{file_path.name}: need at least 3 numeric XY rows.")
    has_sigma = any(len(row) >= 3 for row in rows)
    if has_sigma:
        for row in rows:
            if len(row) == 2:
                row.append(np.nan)
    array = np.asarray(rows, dtype=float)
    warnings = []
    finite = np.isfinite(array[:, 0]) & np.isfinite(array[:, 1])
    if not finite.all():
        warnings.append(f"Excluded {np.count_nonzero(~finite)} rows with missing x or intensity.")
        array = array[finite]
    if len(array) < 3:
        raise SpectrumLoadError(f"{file_path.name}: too few finite points.")
    array = array[np.argsort(array[:, 0], kind="stable")]
    x, y = array[:, 0], array[:, 1]
    sigma = array[:, 2] if has_sigma else None
    if sigma is not None and (not np.all(np.isfinite(sigma)) or np.any(sigma <= 0.0)):
        warnings.append("Incomplete or invalid sigma column; QC wssr uses unweighted residuals.")
        sigma = None
    resolved_wavelength = DEFAULT_WAVELENGTH_A
    resolved_energy = energy_kev
    if wavelength_a is not None:
        resolved_wavelength = float(wavelength_a)
        resolved_energy = energy_from_wavelength_a(resolved_wavelength)
    elif energy_kev is not None:
        resolved_energy = float(energy_kev)
        resolved_wavelength = wavelength_from_energy_kev(resolved_energy)
    elif axis != AXIS_D_A:
        resolved_energy = DEFAULT_ENERGY_KEV
        resolved_wavelength = wavelength_from_energy_kev(resolved_energy)
    return Spectrum(
        x=x,
        y=y,
        sigma=sigma,
        path=file_path,
        axis=axis,
        wavelength_a=resolved_wavelength,
        energy_kev=resolved_energy,
        input_warnings=tuple(warnings),
    )


def write_xy(path: str | Path, x: np.ndarray, y: np.ndarray) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("# PeakComb XY\n")
        for xv, yv in zip(np.asarray(x, dtype=float), np.asarray(y, dtype=float), strict=True):
            handle.write(f"{xv:.17g}\t{yv:.17g}\n")
    return out


def protect_spectrum(source: str | Path | None, output: Path, names: tuple[str, ...]) -> None:
    """Refuse aliases of the loaded spectrum before writing any part of a run."""
    if not source:
        return
    original = Path(source).expanduser()
    if not original.is_file():
        return
    for name in names:
        target = output / name
        if target.exists() and original.samefile(target):
            raise ValueError(f"Output {name} would overwrite the input spectrum.")
