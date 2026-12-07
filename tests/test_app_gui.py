"""Desktop interface tests. Skipped automatically when no display is available."""

import gc
import time
from pathlib import Path

import pytest

tk = pytest.importorskip("tkinter")

import app  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def window():
    try:
        win = app.ImageGuardApp()
    except tk.TclError as exc:
        pytest.skip(f"no display available: {exc}")
    win.withdraw()
    yield win
    win.destroy()
    gc.collect()  # finalize Tk objects on this thread, not in a later worker thread


def wait_until_idle(win, timeout=20.0):
    end = time.time() + timeout
    while time.time() < end:
        win.update()
        if not win._busy:
            return
        time.sleep(0.02)
    raise AssertionError("analysis did not finish")


def test_open_analyze_and_save(window, tmp_path, monkeypatch):
    assert str(window.analyze_btn.cget("state")) == "disabled"
    window.load_path(ROOT / "demo_manipulated.png")
    wait_until_idle(window)
    assert window.result is not None and window.result.manipulated
    assert window.verdict_label.cget("text") == "Possible manipulation"
    assert window.confidence_text.get().endswith("%")
    assert str(window.save_btn.cget("state")) == "normal"

    target = tmp_path / "marked.png"
    monkeypatch.setattr(app.filedialog, "asksaveasfilename", lambda **_kw: str(target))
    window.save()
    assert target.is_file()


def test_sensitivity_change_reanalyzes(window):
    window.load_path(ROOT / "demo_manipulated.png")
    wait_until_idle(window)
    window.sensitivity.set("Low (fewer false alarms)")
    window.analyze()
    assert window._busy
    wait_until_idle(window)
    assert window.result is not None


def test_newer_image_wins_over_running_analysis(window, tmp_path):
    import numpy as np
    from detector import save_image

    clean = tmp_path / "clean.png"
    save_image(clean, np.full((200, 300, 3), 127, dtype=np.uint8))
    window.load_path(ROOT / "demo_manipulated.png")
    window.load_path(clean)  # replaces the first job before it is displayed
    wait_until_idle(window)
    time.sleep(0.3)
    window.update()
    assert window.source_path == clean
    assert window.result is not None and not window.result.manipulated
    assert window.verdict_label.cget("text") == "No manipulation detected"


def test_zoom_window_opens(window):
    window.load_path(ROOT / "demo_manipulated.png")
    wait_until_idle(window)
    before = set(window.winfo_children())
    window.marked.open_zoom()
    window.update()
    zooms = [w for w in window.winfo_children() if w not in before and isinstance(w, tk.Toplevel)]
    assert len(zooms) == 1
    zooms[0].destroy()


def test_clear_returns_to_start(window):
    window.load_path(ROOT / "demo_manipulated.png")
    wait_until_idle(window)
    window.marked.open_zoom()
    assert str(window.clear_btn.cget("state")) == "normal"

    window.clear()
    window.update()
    assert window.image is None and window.result is None and window.source_path is None
    assert window.original.image is None and window.marked.image is None
    assert window.verdict_label.cget("text") == "Not analyzed"
    assert window.image_info.cget("text") == "No image loaded"
    assert window.confidence_text.get() == "—"
    assert not any(isinstance(w, tk.Toplevel) for w in window.winfo_children())
    for button in (window.analyze_btn, window.save_btn, window.clear_btn):
        assert str(button.cget("state")) == "disabled"


def test_clear_during_analysis_discards_result(window):
    window.load_path(ROOT / "demo_manipulated.png")
    assert window._busy
    window.clear()
    end = time.time() + 10
    while time.time() < end and threading_active():
        window.update()
        time.sleep(0.02)
    window.update()
    assert window.result is None
    assert not window._busy
    assert window.verdict_label.cget("text") == "Not analyzed"


def threading_active():
    import threading
    return threading.active_count() > 1
