from __future__ import annotations

import numpy as np
import pytest

from peakcomb.mechanics import analyze_components, hydrostatic_modulus_gpa
from peakcomb.seed import symmetric_centers
from peakcomb.models import Component, Session


def _components(ds, weights, fwhm=0.01):
    items = []
    for i, (d, w) in enumerate(zip(ds, weights, strict=True)):
        items.append(
            Component(
                index=i,
                label=f"P{i+1}",
                center=d,
                height=w,
                area=w,
                area_frac=w,
                fwhm=fwhm,
                hwhm=0.5 * fwhm,
                shape=0.5,
                d_a=d,
            )
        )
    return items


def test_symmetric_centers_mirror_about_peak():
    centers = symmetric_centers(2.32907, 9, 0.004)
    assert centers.size == 9
    assert abs(centers[4] - 2.32907) < 1e-12
    np.testing.assert_allclose(centers + centers[::-1], 2.0 * 2.32907)


def test_area_weighted_d0_makes_mean_strain_zero():
    comps = _components([2.32, 2.33, 2.34], [0.2, 0.5, 0.3])
    session = Session(d0_source="area_weighted", e_gpa=80.0, nu=0.33)
    report = analyze_components(comps, session)
    assert abs(report.mean_strain) < 1e-12
    assert report.tautology
    assert report.balance_ok


def test_peak_max_d0_and_mean_strain():
    comps = _components([2.32, 2.33, 2.34], [0.2, 0.6, 0.2])
    session = Session(d0_source="peak_max", e_gpa=80.0, nu=0.33)
    report = analyze_components(comps, session)
    assert abs(report.d0 - 2.33) < 1e-12
    expected = 0.2 * (2.32 - 2.33) / 2.33 + 0.2 * (2.34 - 2.33) / 2.33
    assert abs(report.mean_strain - expected) < 1e-12


def test_hydrostatic_stress_example_0p1_percent():
    modulus = hydrostatic_modulus_gpa(80.0, 0.33)
    assert abs(modulus - 80.0 / 0.34) < 1e-9
    comps = _components([2.332329, 2.329], [1.0, 0.0])
    comps[0].area_frac = 1.0
    comps[1].area_frac = 0.0
    session = Session(d0=2.329, d0_source="manual", e_gpa=80.0, nu=0.33)
    # 2.332329/2.329 - 1 ≈ 0.00143, use exact 0.1%:
    comps = _components([2.329 * 1.001], [1.0])
    report = analyze_components(comps, session)
    assert abs(report.mean_strain - 0.001) < 1e-12
    assert abs(report.mean_stress_mpa - 1000.0 * modulus * 0.001) < 1e-6
    assert 230 < report.mean_stress_mpa < 240


def test_incompressible_nu_0_5_raises_value_error_not_zero_division():
    comps = _components([2.329 * 1.001, 2.329], [0.5, 0.5])
    for bad_k in (None, 0.0):
        session = Session(d0=2.329, d0_source="manual", e_gpa=80.0, nu=0.5, k_gpa=bad_k)
        with pytest.raises(ValueError, match="0.5"):
            analyze_components(comps, session)

    session_with_k = Session(d0=2.329, d0_source="manual", e_gpa=80.0, nu=0.5, k_gpa=160.0)
    report = analyze_components(comps, session_with_k)
    assert report.k_gpa == 160.0
    assert report.modulus_gpa == 480.0


@pytest.mark.parametrize("bad_nu", [0.51, 0.6, 1.0, -1.01, -2.0, float("nan"), float("inf"), float("-inf")])
def test_hydrostatic_modulus_rejects_out_of_domain_or_nonfinite_nu(bad_nu: float):
    with pytest.raises(ValueError):
        hydrostatic_modulus_gpa(80.0, bad_nu)

    comps = _components([2.329 * 1.001, 2.329], [0.5, 0.5])
    session = Session(d0=2.329, d0_source="manual", e_gpa=80.0, nu=bad_nu, k_gpa=None)
    with pytest.raises(ValueError):
        analyze_components(comps, session)


@pytest.mark.parametrize("bad_k", [-10.0, -0.1, float("nan"), float("inf"), float("-inf")])
def test_hydrostatic_modulus_rejects_negative_or_nonfinite_k_gpa(bad_k: float):
    for nu_val in (0.33, 0.5):
        with pytest.raises(ValueError):
            hydrostatic_modulus_gpa(80.0, nu_val, bad_k)

    comps = _components([2.329 * 1.001, 2.329], [0.5, 0.5])
    session = Session(d0=2.329, d0_source="manual", e_gpa=80.0, nu=0.33, k_gpa=bad_k)
    with pytest.raises(ValueError):
        analyze_components(comps, session)


def test_hydrostatic_modulus_allows_lower_bound_nu_minus_one():
    np.testing.assert_allclose(hydrostatic_modulus_gpa(90.0, -1.0), 30.0, rtol=1e-12)


def test_cli_reference_is_manual_when_given(tmp_path, monkeypatch):
    from peakcomb import cli

    data = tmp_path / "curve.xy"
    data.write_text("2.30 1\n2.31 8\n2.32 30\n2.33 8\n2.34 1\n", encoding="utf-8")
    argv = [str(data), "--out", str(tmp_path), "--fwhm", "0.012",
            "--centers", "2.32", "--device", "cpu", "--nnls-only"]
    outputs = []

    def export(result, output_dir, session):
        from types import SimpleNamespace

        outputs.append(result)
        return SimpleNamespace(output_dir=output_dir)

    monkeypatch.setattr(cli, "export_run", export)
    assert cli.main(argv + ["--d0", "2.3"]) == 0
    result = outputs.pop()
    assert result.session.d0_source == result.mechanics.d0_source == "manual"
    assert result.mechanics.d0 == 2.3
    assert result.components[0].strain == pytest.approx(2.32 / 2.3 - 1)
    assert cli.main(argv) == 0
    assert outputs.pop().mechanics.d0_source == "peak_max"
    for value in ("-2", "0", "nan", "inf"):
        with pytest.raises(SystemExit):
            cli.main(argv + ["--d0", value])
    assert outputs == []


def test_area_mean_only_normalizes_supported_lattice_spacings():
    comps = _components([2.30, 2.33, None], [0.2, 0.6, 0.2])
    report = analyze_components(comps, Session(d0_source="area_weighted"))
    assert report.d0 == pytest.approx((0.2 * 2.30 + 0.6 * 2.33) / 0.8)
    assert abs(report.mean_strain) < 1e-14
    assert comps[-1].strain is None


@pytest.mark.parametrize("bad", [0.0, -1.0, np.nan, np.inf])
def test_mechanics_rejects_invalid_manual_reference_and_modulus(bad):
    with pytest.raises(ValueError, match="d0"):
        analyze_components(_components([2.3], [1.0]), Session(d0_source="manual", d0=bad))
    with pytest.raises(ValueError, match="e_gpa"):
        hydrostatic_modulus_gpa(bad, 0.33)
