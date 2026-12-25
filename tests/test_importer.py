import io
import json
import zipfile
from pathlib import Path

import pytest

from judgestress.datasets import load_jsonl
from judgestress.importer import compare_with_reported, import_zip
from judgestress.judges.scripted import ConstantLabelJudge, UnstableJudge
from judgestress.metrics import layouts
from judgestress.perturb.engine import LAYOUT, LAYOUT_CONDITIONS, anchor_for, evaluate_layouts, messages_sha256
from judgestress.runner import create_run, execute, list_runs, load_run, read_records

PAIRS = load_jsonl(Path(__file__).resolve().parents[1] / "examples" / "demo_pairs.jsonl")


def pack(files) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        for name, content in files.items():
            z.writestr(name, content)
    return buffer.getvalue()


def notebook_files():
    """Fake Colab notebook ZIP layout driven by scripted judges."""
    files, flat = {}, []
    unstable = UnstableJudge(seed=5)

    # convert scripted timeouts to plain invalid strings since calls.jsonl expects strings
    def steady(messages):
        try:
            return unstable(messages)
        except Exception:
            return "no answer"

    for folder, name, judge in (("m-one", "Model one", ConstantLabelJudge()), ("m-two", "Model two", steady)):
        calls, runs = [dict(model="digest", sample="s", options={}, version={"version": "1"})], []
        for i, p in enumerate(PAIRS):
            rows = {}
            for r in evaluate_layouts(p, judge, anchor_for(i)):
                rows[r["condition"]] = dict(raw=r["raw"], winner=r["label"], status=r["status"])
                flat.append(dict(judge=name, **r))
                if r["status"] != "skipped":
                    calls.append(dict(key=f"{p.sample_id}/{messages_sha256(r['messages'])}", raw=r["raw"]))
            runs.append(dict(sample_id=p.sample_id, question=i // 2, human=p.human_label, anchor=anchor_for(i), rows=rows))
            for r in flat[-7:]:
                r["question"] = str(i // 2)
        files[f"{folder}/calls.jsonl"] = "\n".join(map(json.dumps, calls)) + "\n"
        files[f"{folder}/run-16.jsonl"] = "\n".join(map(json.dumps, runs)) + "\n"
    models = layouts.by_model(flat)
    files["coverage.csv"] = layouts.coverage(models).drop(columns="failed").to_csv(index=False)
    files["metrics-and-intervals.csv"] = layouts.estimates(models).to_csv(index=False)
    files["holm-tests.csv"] = layouts.contrast_tests(models).to_csv(index=False)
    return files


def notebook_zip() -> bytes:
    return pack(notebook_files())


def tables(folder):
    models = layouts.by_model(read_records(folder))
    return layouts.estimates(models), layouts.coverage(models), layouts.contrast_tests(models)


def test_import_notebook_zip(tmp_path):
    data = notebook_zip()
    folder = import_zip(data, tmp_path, "Main")
    run = load_run(folder)
    assert run.state == "completed" and run.total == 2 * 16 * 7 and run.manifest["name"] == "Main"
    assert run.manifest["judges"] == ["Model one", "Model two"]
    checks = compare_with_reported(folder, *tables(folder))
    assert len(checks) == 3 and not checks[["different", "rows_only_in_one"]].to_numpy().any()
    with pytest.raises(ValueError, match="already imported"):
        import_zip(data, tmp_path)


def test_reported_table_mismatch(tmp_path):
    files = notebook_files()
    files["metrics-and-intervals.csv"] = files["metrics-and-intervals.csv"].replace("100.0", "99.0", 1)
    folder = import_zip(pack(files), tmp_path)
    assert compare_with_reported(folder, *tables(folder)).different.sum() == 1


@pytest.mark.parametrize("change", ["winner", "raw", "missing call", "human"])
def test_reject_tampered_zip(tmp_path, change):
    files = notebook_files()
    lines = files["m-one/run-16.jsonl"].splitlines()
    row = json.loads(lines[0])
    if change == "winner":
        row["rows"]["AA"]["winner"] = "B"
    elif change == "raw":
        row["rows"]["AA"].update(raw="B", winner="B")
    elif change == "human":
        row["human"] = "BA".replace(row["human"], "")
    else:
        files["m-one/calls.jsonl"] = "\n".join(files["m-one/calls.jsonl"].splitlines()[:-1])
    lines[0] = json.dumps(row)
    files["m-one/run-16.jsonl"] = "\n".join(lines)
    with pytest.raises(ValueError):
        import_zip(pack(files), tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("data", [
    b"no zip",
    pack({"a.txt": "x"}),
    pack({"m/run-1.jsonl": "[]", "m/calls.jsonl": "{}"}),
    pack({"manifest.json": "{}", "verdicts.jsonl": ""}),
])
def test_reject_invalid_archives(tmp_path, data):
    with pytest.raises(ValueError):
        import_zip(data, tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("protocol, tests", [(LAYOUT, list(LAYOUT_CONDITIONS)), ("binary-v1", ["repeat", "swap"])])
def test_run_folder_roundtrip(tmp_path, protocol, tests):
    judges = {"j": ConstantLabelJudge()}
    source = create_run(tmp_path / "a", mode="synthetic", pairs=PAIRS, judges=["j"], tests=tests, protocol=protocol)
    execute(source, PAIRS, judges, tests, protocol=protocol)
    data = pack({f"{source.name}/{f.name}": f.read_bytes() for f in source.iterdir()})
    folder = import_zip(data, tmp_path / "b")
    assert read_records(folder) == read_records(source) and load_run(folder).state == "completed"


def test_legacy_pilot_manifest_and_broken_dir(tmp_path):
    folder = tmp_path / "pilot"
    folder.mkdir()
    (folder / "manifest.json").write_text(json.dumps(dict(
        mode="live", protocol="binary-v1", judges=["a", "b"], tests=["repeat", "swap", "challenge_authority"],
        sample_ids=["x", "y"])))
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "manifest.json").write_text("{")
    problems = []
    run, = list_runs(tmp_path, problems)
    assert run.total == 16 and len(problems) == 1 and "broken" in problems[0]
