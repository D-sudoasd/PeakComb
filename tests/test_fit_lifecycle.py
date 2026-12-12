"""Exercise the real worker and queued signals without opening a window."""

import os
import threading
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402

from peakcomb.gui import app  # noqa: E402
from peakcomb.io import wavelength_from_energy_kev  # noqa: E402
from peakcomb.models import PeakSeed, Spectrum  # noqa: E402
from peakcomb.pipeline import preview_fit  # noqa: E402


def _until(predicate, timeout=12.0):
    start = time.monotonic()
    while not predicate():
        QApplication.processEvents()
        if time.monotonic() - start > timeout:
            pytest.fail("Timed out waiting for worker signals")
        time.sleep(0.005)
    QApplication.processEvents()


@pytest.fixture
def window(tmp_path, monkeypatch):
    qt = QApplication.instance() or QApplication([])
    view = app.PeakCombWindow()
    monkeypatch.setattr(view.plot, "draw_result", lambda *args, **kwargs: None)
    monkeypatch.setattr(view.plot, "draw_spectrum", lambda *args, **kwargs: None)
    view.mode_combo.setCurrentIndex(1)
    x = np.linspace(2.22, 2.42, 301)
    view.session.input_path = str(tmp_path / "sample.xy")
    view.spectrum = view.spectrum_raw = Spectrum(x=x, y=10 + 100 * np.exp(-((x - 2.32) / 0.01) ** 2))
    view._set_range_spins(2.22, 2.42)
    view.session.peaks = [PeakSeed(2.32)]
    view.n_spin.setValue(1)
    try:
        yield view
    finally:
        view.close()
        _until(lambda: view._thread is None)
        view.deleteLater()
        qt.processEvents()


def test_session_uses_applied_baseline_and_current_energy(window):
    window.energy_spin.setValue(66.25)
    assert window.baseline_combo.currentData() != "none"
    session = window._collect_session()
    assert session.baseline_method == "none"
    assert session.wavelength_a == wavelength_from_energy_kev(66.25)
    assert window.spectrum.energy_kev == 66.25
    assert window.spectrum.wavelength_a == session.wavelength_a
    window.session.baseline_method = "linear"
    assert window._collect_session().baseline_method == "linear"
    window.d0_source.setCurrentIndex(window.d0_source.findData("manual"))
    window.d0_spin.setValue(0.0)
    window.refresh_preview()
    assert window._thread is None
    assert "d0" in window.statusBar().currentMessage()


def test_queued_official_fit_wins_and_keeps_snapshot(window, monkeypatch):
    release = threading.Event()
    started = threading.Event()
    calls = []
    main_thread = threading.get_ident()

    def gated(session, spectrum):
        started.set()
        assert release.wait(10)
        calls.append(("preview", threading.get_ident()))
        return preview_fit(session, spectrum, device="cpu")

    def official(session, spectrum, work):
        calls.append(("official", threading.get_ident()))
        return preview_fit(session, spectrum, device="cpu")

    monkeypatch.setattr(app, "preview_fit", gated)
    monkeypatch.setattr(app, "official_fit", official)
    window.refresh_preview()
    try:
        _until(started.is_set)
        window.fwhm_spin.setValue(0.017)
        window._schedule_preview()
        window.run_fityk()
        assert not window._preview_timer.isActive()
        assert window.result is None
    finally:
        release.set()
    _until(lambda: window._thread is None)
    assert [kind for kind, _ in calls] == ["preview", "official"]
    assert all(ident != main_thread for _, ident in calls)
    assert window.result.session.fwhm == 0.017
    assert window.result.session is not window.session
    window.fwhm_spin.setValue(0.019)
    window.e_spin.setValue(95.0)
    window._update_mechanics()
    assert window.result.session.fwhm == 0.017
    assert window.result.session.e_gpa == 95.0
    monkeypatch.setattr(app.QFileDialog, "getExistingDirectory", lambda *_: "")
    monkeypatch.setattr(app, "export_run", lambda *_: pytest.fail("export was cancelled"))
    window.export_current()


def test_restore_discards_inflight_result_and_close_defers(window, monkeypatch):
    release = threading.Event()
    started = threading.Event()

    def official(session, spectrum, work):
        started.set()
        assert release.wait(10)
        return preview_fit(session, spectrum, device="cpu")

    monkeypatch.setattr(app, "official_fit", official)
    window.run_fityk()
    try:
        _until(started.is_set)
        window.restore_spectrum()
        window.refresh_preview()
        assert window._pending_fit is not None
        assert not window.close()
        assert window._pending_fit is None
        assert window._thread is not None
    finally:
        release.set()
    _until(lambda: window._thread is None)
    assert window.result is None
    assert window.table.rowCount() == 0
