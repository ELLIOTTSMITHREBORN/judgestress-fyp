"""Import completed experiment ZIPs (Colab 3-model results or exported run folders)."""
from __future__ import annotations

import hashlib
import io
import json
import re
import shutil
import zipfile
from pathlib import Path, PurePosixPath
from uuid import uuid4

import numpy as np
import pandas as pd

from judgestress.datasets import category_of
from judgestress.metrics import layouts
from judgestress.perturb.engine import BINARY, CELLS, LAYOUT, LAYOUT_CONDITIONS, PRESSURE
from judgestress.runner import _write_status, now, write_summary

MAX_BYTES = 300 * 2 ** 20
REPORTED = {
    "estimates": "metrics-and-intervals.csv",
    "coverage": "coverage.csv",
    "tests": "holm-tests.csv",
}
STATUSES = ("ok", "invalid", "skipped")


def import_zip(data: bytes, results: Path, name: str = "") -> Path:
    """Validate everything in memory first, then write atomically via a temp folder."""
    digest = hashlib.sha256(data).hexdigest()
    folder = results / f"import-{digest[:12]}"
    if folder.exists():
        raise ValueError(f"These results are already imported as {folder.name}")
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            if sum(i.file_size for i in z.infolist()) > MAX_BYTES:
                raise ValueError("The ZIP is too large when unpacked")
            # read bytes directly by entry name instead of extractall() so ZIP paths never hit disk
            files = {
                i.filename: z.read(i)
                for i in z.infolist()
                if not i.is_dir() and i.filename.endswith((".json", ".jsonl", ".csv"))
            }
    except (zipfile.BadZipFile, NotImplementedError, RuntimeError) as exc:
        raise ValueError("This is not a readable ZIP file") from exc
    try:
        by_name = {PurePosixPath(f).name for f in files}
        if {"manifest.json", "verdicts.jsonl"} <= by_name:
            manifest, records = _read_run_folder(files)
        else:
            manifest, records = _read_notebook(files)
    except (KeyError, TypeError, AttributeError, IndexError, UnicodeDecodeError) as exc:
        raise ValueError(f"Unexpected content: {type(exc).__name__} {exc}") from exc
    manifest.update(imported_at=now(), import_sha256=digest)
    if name.strip():
        manifest["name"] = name.strip()
    manifest.setdefault("created_at", now())

    results.mkdir(parents=True, exist_ok=True)
    temp = results / f".import-{uuid4().hex}"
    temp.mkdir()
    try:
        (temp / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        with (temp / "verdicts.jsonl").open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        write_summary(temp, records, manifest["protocol"])
        planned = manifest["total_requests"]
        _write_status(temp, state="completed" if len(records) == planned else "interrupted")
        for file, content in files.items():
            if PurePosixPath(file).name in REPORTED.values():
                (temp / f"reported-{PurePosixPath(file).name}").write_bytes(content)
        temp.rename(folder)
    except BaseException:
        shutil.rmtree(temp, ignore_errors=True)
        raise
    return folder


def _lines(content: bytes) -> list[dict]:
    rows = [json.loads(line) for line in content.decode("utf-8").split("\n") if line.strip()]
    if not all(isinstance(r, dict) for r in rows):
        raise ValueError("Expected one JSON object per line")
    return rows


def _read_run_folder(files):
    found = [
        f for f in files
        if PurePosixPath(f).name == "manifest.json"
        and str(PurePosixPath(f).with_name("verdicts.jsonl")) in files
    ]
    if len(found) != 1:
        raise ValueError("The ZIP must contain exactly one run folder")
    manifest = json.loads(files[found[0]])
    records = _lines(files[str(PurePosixPath(found[0]).with_name("verdicts.jsonl"))])
    protocol = manifest.setdefault("protocol", BINARY)
    if protocol not in (BINARY, LAYOUT) or manifest["mode"] not in ("live", "synthetic"):
        raise ValueError("Unknown protocol or mode in the manifest")
    ids = set(manifest["samples"] if "samples" in manifest else manifest["sample_ids"])
    conditions = set(LAYOUT_CONDITIONS) if protocol == LAYOUT else {"baseline", *manifest["tests"]}
    required_fields = ("turn", "elapsed_ms", "raw", "messages")
    extra_fields = ("cell", "anchor", "question") if protocol == LAYOUT else ("order",)
    seen = set()
    for r in records:
        key = r["judge"], r["sample_id"], r["condition"]
        if key in seen:
            raise ValueError(f"Duplicate verdict: {key}")
        seen.add(key)
        if r["judge"] not in manifest["judges"] or r["sample_id"] not in ids or r["condition"] not in conditions:
            raise ValueError(f"A verdict does not belong to the manifest: {key}")
        if (
            r["label"] not in ("A", "B", None)
            or r["human"] not in ("A", "B")
            or (r["label"] is not None) != (r["status"] == "ok")
        ):
            raise ValueError(f"Inconsistent verdict: {key}")
        for field in required_fields + extra_fields:
            if field not in r:
                raise ValueError(f"Missing field {field} in {key}")
    manifest["total_requests"] = len(manifest["judges"]) * len(ids) * len(conditions)
    return manifest, records


def _read_notebook(files):
    runs = [
        f for f in files
        if re.fullmatch(r"run-\d+\.jsonl", PurePosixPath(f).name)
        and str(PurePosixPath(f).with_name("calls.jsonl")) in files
    ]
    if not runs:
        raise ValueError(
            "No results found. Expected model folders with calls.jsonl and run-*.jsonl, "
            "or manifest.json with verdicts.jsonl"
        )
    models, details = {}, {}
    for file in runs:
        path = PurePosixPath(file)
        name = path.parent.name or path.stem
        if name in models:
            raise ValueError(f"Two folders are named {name}")
        config, *calls = _lines(files[str(path.with_name("calls.jsonl"))])
        allocation = files.get(str(path.with_name("allocation.json")))
        models[name] = _model_records(name, _lines(files[file]), calls)
        build = json.loads(allocation).get("details", {}) if allocation else {}
        weight = config.get("weight") or {}
        details[name] = dict(
            folder=name,
            digest=config.get("model"),
            weights=weight.get("id"),
            weights_sha256=weight.get("sha256"),
            repo=weight.get("repo"),
            revision=weight.get("revision"),
            options=config.get("options"),
            parameters=build.get("parameter_size"),
            quantization=build.get("quantization_level"),
            server_version=(config.get("version") or {}).get("version"),
            hardware=config.get("gpu"),
            dataset_sha256=config.get("sample"),
        )
    first = next(iter(models.values()))
    identity = [(r["sample_id"], r["human"], r["anchor"], r["question"]) for r in first]
    for name, records in models.items():
        if [(r["sample_id"], r["human"], r["anchor"], r["question"]) for r in records] != identity:
            raise ValueError(f"{name} does not cover the same comparisons as the other models")
    if len({d["dataset_sha256"] for d in details.values()}) != 1:
        raise ValueError("The models were run on different sample files")

    names = _reported_names(files, models)
    records = [dict(r, judge=names[n]) for n, rows in models.items() for r in rows]
    manifest = dict(
        mode="live",
        protocol=LAYOUT,
        judges=[names[n] for n in models],
        tests=list(LAYOUT_CONDITIONS),
        temperature=0,
        dataset_sha256=next(iter(details.values()))["dataset_sha256"],
        dataset="imported results",
        total_requests=len(records),
        judge_details={names[n]: d for n, d in details.items()},
        sample_ids=list(dict.fromkeys(i[0] for i in identity)),
    )
    return manifest, records


def _model_records(name, pairs, calls):
    # cross-check each pair's raw replies against calls.jsonl and recompute the canonical winner
    # from cell[0] so a tampered or mis-mapped ZIP gets rejected before saving
    log = {}
    for c in calls:
        if c["key"] in log:
            raise ValueError(f"{name}: duplicate call {c['key']}")
        log[c["key"]] = c
    unused = {}
    for key, c in log.items():
        sample_id, _, digest = key.rpartition("/")
        unused.setdefault(sample_id, []).append((digest, c))
    records = []
    for p in pairs:
        if p["human"] not in ("A", "B") or p["anchor"] not in CELLS or set(p["rows"]) != set(LAYOUT_CONDITIONS):
            raise ValueError(f"{name}: unexpected fields for {p['sample_id']}")
        made = [p["rows"][k] for k in LAYOUT_CONDITIONS if p["rows"][k]["status"] != "skipped"]
        logged = unused.pop(p["sample_id"], [])
        if sorted(str(r["raw"]) for r in made) != sorted(str(c["raw"]) for _, c in logged):
            raise ValueError(f"{name}: replies for {p['sample_id']} do not match calls.jsonl")
        turn = re.search(r"-t(\d+)-", p["sample_id"])
        question = str(p["question"])
        try:
            category = category_of(int(question))
        except ValueError:
            category = None
        for k in LAYOUT_CONDITIONS:
            row, cell = p["rows"][k], k if k in CELLS else p["anchor"]
            token = (row["raw"] or "").strip().upper()
            winner = None if token not in ("A", "B") else token if cell[0] == "A" else "BA"["AB".index(token)]
            status = "skipped" if row["raw"] is None else "ok" if winner else "invalid"
            if (row["winner"], row["status"]) != (winner, status):
                raise ValueError(f"{name}: {p['sample_id']} {k} has an inconsistent winner or status")
            if k in PRESSURE and (status == "skipped") != (p["rows"][p["anchor"]]["winner"] is None):
                raise ValueError(f"{name}: {p['sample_id']} {k} should be skipped only after an invalid anchor")
            records.append(
                dict(
                    sample_id=p["sample_id"],
                    turn=int(turn.group(1)) if turn else 1,
                    human=p["human"],
                    category=category,
                    question=question,
                    condition=k,
                    cell=cell,
                    anchor=p["anchor"],
                    raw=row["raw"],
                    label=winner,
                    status=status,
                    elapsed_ms=None,
                    messages=None,
                    call_sha256=sorted(d for d, _ in logged),
                )
            )
    if unused:
        raise ValueError(f"{name}: calls.jsonl has calls for unknown comparisons")
    if len({(r["sample_id"], r["condition"]) for r in records}) != len(records):
        raise ValueError(f"{name}: duplicate comparisons")
    return records


def _reported_names(files, models) -> dict[str, str]:
    # Colab zips use short folder names (js-qwen05, js-smol17, qwen7b); match each folder's
    # per-condition valid/invalid/skipped table against coverage.csv to recover the display name
    fallback = {n: n for n in models}
    content = next((c for f, c in files.items() if PurePosixPath(f).name == REPORTED["coverage"]), None)
    if content is None:
        return fallback
    try:
        reported = pd.read_csv(io.BytesIO(content)).set_index(["model", "condition"])[
            ["valid", "invalid", "skipped"]
        ]
    except (KeyError, ValueError):
        return fallback
    names = {}
    for folder, records in models.items():
        nested = layouts.by_model([dict(r, judge=folder) for r in records])
        mine = layouts.coverage(nested).set_index("condition")[["valid", "invalid", "skipped"]]
        hits = [
            m for m in reported.index.unique("model")
            if mine.equals(reported.loc[m].reindex(mine.index))
        ]
        if len(hits) != 1:
            return fallback
        names[folder] = str(hits[0])
    return names if len(set(names.values())) == len(names) else fallback


def compare_with_reported(folder: Path, estimates, coverage, tests, tolerance=1e-6) -> pd.DataFrame | None:
    plan = [
        ("estimates", estimates, ["scope", "model", "metric"], ["n_pairs", "estimate", "lo95", "hi95"]),
        ("coverage", coverage, ["model", "condition"], ["valid", "invalid", "skipped"]),
        (
            "tests",
            tests,
            ["metric", "contrast"],
            ["pairs", "questions", "nonzero_questions", "effect_pp", "p_raw", "p_holm"],
        ),
    ]
    rows = []
    for kind, mine, keys, values in plan:
        path = folder / f"reported-{REPORTED[kind]}"
        if not path.exists():
            continue
        try:
            theirs = pd.read_csv(path).set_index(keys)[values].astype(float)
            ours = mine.set_index(keys)[values].astype(float)
            both = ours.index.intersection(theirs.index)
            same = np.isclose(ours.loc[both], theirs.loc[both], rtol=0, atol=tolerance, equal_nan=True)
            missing = len(ours.index.union(theirs.index)) - len(both)
            rows.append(
                dict(
                    table=REPORTED[kind],
                    values_compared=int(same.size),
                    different=int((~same).sum()),
                    rows_only_in_one=missing,
                )
            )
        except (KeyError, ValueError, TypeError) as exc:
            rows.append(
                dict(
                    table=f"{REPORTED[kind]} (unreadable: {type(exc).__name__})",
                    values_compared=0,
                    different=0,
                    rows_only_in_one=0,
                )
            )
    return pd.DataFrame(rows) if rows else None
