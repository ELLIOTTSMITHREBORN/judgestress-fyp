"""Headless Streamlit AppTest checks using a temporary data directory."""
import json
import time
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

UI = Path(__file__).resolve().parents[1] / "src" / "judgestress" / "ui"


@pytest.fixture
def app(tmp_path, monkeypatch):
    from judgestress.ui import common
    monkeypatch.setattr(common, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(common, "PROCESSED", tmp_path / "processed")
    monkeypatch.setattr(common, "RAW", tmp_path / "raw")
    common.manager.clear()
    at = AppTest.from_file(str(UI / "app.py"), default_timeout=20).run()
    assert not at.exception
    return at


def button(at, label):
    return next(b for b in at.button if b.label == label)


def go(at, page):
    at.switch_page(f"views/{page}.py").run()
    assert not at.exception, at.exception
    return at


def test_all_pages_render_empty(app):
    for page in ("dataset_manager", "experiment_setup", "experiment_runner", "results_explorer", "overview"):
        go(app, page)


def test_setup_run_and_explore(app, tmp_path):
    go(app, "experiment_setup")
    app.number_input(key="size").set_value(4).run()
    app.number_input(key="size").set_value(6).run()
    app.slider(key="delay").set_value(0.0).run()
    go(app, "overview")
    go(app, "experiment_setup")
    # check remembered() survives page switch
    assert app.number_input(key="size").value == 6
    button(app, "Continue to Experiment Runner").click().run()
    assert not app.exception
    go(app, "experiment_runner")
    button(app, "Start experiment").click().run()
    assert not app.exception
    from judgestress.ui.common import manager
    deadline = time.time() + 10
    while manager().active and time.time() < deadline:
        time.sleep(0.05)
    run, = (tmp_path / "results").iterdir()
    assert json.loads((run / "status.json").read_text())["state"] == "completed"
    assert len((run / "verdicts.jsonl").read_text(encoding="utf-8").splitlines()) == 3 * 6 * 7
    for page in ("experiment_runner", "results_explorer", "overview"):
        go(app, page)


def test_binary_v1_run_flow(app, tmp_path):
    go(app, "experiment_setup")
    app.radio(key="protocol").set_value("binary-v1").run()
    app.slider(key="delay").set_value(0.0).run()
    button(app, "Continue to Experiment Runner").click().run()
    go(app, "experiment_runner")
    button(app, "Start experiment").click().run()
    from judgestress.ui.common import manager
    deadline = time.time() + 10
    while manager().active and time.time() < deadline:
        time.sleep(0.05)
    assert json.loads(next((tmp_path / "results").glob("*/manifest.json")).read_text())["protocol"] == "binary-v1"
    for page in ("results_explorer", "overview"):
        go(app, page)


def test_imported_zip_warning_in_explorer(app, tmp_path):
    from test_importer import notebook_zip
    from judgestress.importer import import_zip
    import_zip(notebook_zip(), tmp_path / "results", "Imported")
    go(app, "results_explorer")
    assert any("Constant label selection" in w.value for w in app.warning)
    go(app, "overview")
    go(app, "experiment_runner")


def test_save_filtered_dataset(app, tmp_path):
    go(app, "dataset_manager")
    app.multiselect[0].set_value(["math"]).run()
    next(t for t in app.text_input if t.label == "Name").set_value("only math")
    button(app, "Save filtered dataset").click().run()
    assert not app.exception
    assert len((tmp_path / "processed" / "only-math.jsonl").read_text(encoding="utf-8").splitlines()) == 2
