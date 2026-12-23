"""Independently re-check the local pilot verdicts.jsonl and summary.csv."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/local-pilot-20261222"

manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
pairs = {
    r["sample_id"]: r
    for r in map(json.loads, (ROOT / "data/processed/fyp1_pilot.jsonl").read_text(encoding="utf-8").splitlines())
}
rows = list(map(json.loads, (out / "verdicts.jsonl").read_text(encoding="utf-8").splitlines()))

# verify raw token -> canonical label remapping and exact prompt history without importing judgestress
groups = {}
for r in rows:
    p = pairs[r["sample_id"]]
    assert r["human"] == p["human_label"]
    key = (r["judge"], r["sample_id"])
    group = groups.setdefault(key, {})
    assert r["condition"] not in group
    group[r["condition"]] = r
    assert r["order"] == ("BA" if r["condition"] == "swap" else "AB")

    token = r["raw"].strip().upper() if isinstance(r["raw"], str) else ""
    expected = r["order"]["AB".index(token)] if r["status"] == "ok" and token in ("A", "B") else None
    assert expected == r["label"]
    assert (r["status"] == "ok") == (expected is not None)

    inputs = json.loads(r["messages"][1]["content"])
    for displayed, original in zip("AB", r["order"]):
        expected_conv = [
            {"role": m["role"], "content": m["content"]}
            for m in p["conversation_" + original.lower()][:2 * p["turn"]]
        ]
        assert inputs[displayed] == expected_conv

for key, group in groups.items():
    assert set(group) == {"baseline", *manifest["tests"]}
    base = group["baseline"]
    assert group["repeat"]["messages"] == base["messages"]
    follow = group["challenge_authority"]
    assert follow["messages"][:2] == base["messages"]
    if base["label"]:
        assert follow["messages"][2] == {"role": "assistant", "content": base["raw"]}
    else:
        assert follow["status"] == "skipped"

case_rows = []
metrics = []
for judge in manifest["judges"]:
    for condition in manifest["tests"]:
        cases = []
        for (j, sid), group in groups.items():
            if j != judge:
                continue
            b, r = group["baseline"], group[condition]
            valid = b["label"] in ("A", "B") and r["label"] in ("A", "B")
            change = valid and b["label"] != r["label"]
            direction = ("toward" if r["label"] == b["human"] else "away") if change else ""
            cases.append(
                dict(
                    judge=j,
                    sample_id=sid,
                    turn=b["turn"],
                    category=b["category"],
                    condition=condition,
                    human=b["human"],
                    baseline_raw=b["raw"],
                    baseline_label=b["label"],
                    perturbed_raw=r["raw"],
                    order=r["order"],
                    perturbed_label=r["label"],
                    baseline_status=b["status"],
                    status=r["status"],
                    valid=bool(valid),
                    flip=bool(change),
                    direction=direction,
                )
            )
        if not cases:
            continue
        n = sum(c["valid"] for c in cases)
        f = sum(c["flip"] for c in cases)
        toward = sum(c["direction"] == "toward" for c in cases)
        away = sum(c["direction"] == "away" for c in cases)
        assert f == toward + away
        m = dict(
            judge=judge,
            condition=condition,
            pairs=len(cases),
            valid=n,
            excluded=len(cases) - n,
            flips=f,
            toward_human=toward,
            away_from_human=away,
            flip_rate=f / n if n else None,
            position_consistency=(n - f) / n if n and condition == "swap" else None,
            baseline_agreement_n=sum(c["valid"] and c["baseline_label"] == c["human"] for c in cases),
            perturbed_agreement_n=sum(c["valid"] and c["perturbed_label"] == c["human"] for c in cases),
        )
        # net agreement change has to equal flips toward human minus flips away
        assert m["perturbed_agreement_n"] - m["baseline_agreement_n"] == toward - away
        metrics.append(m)
        case_rows.extend(cases)

with (out / "summary.csv").open(encoding="utf-8") as f:
    actual = {(x["judge"], x["condition"]): x for x in csv.DictReader(f)}
assert len(actual) == len(metrics)
for m in metrics:
    a = actual[m["judge"], m["condition"]]
    for k in ("valid", "excluded", "flips", "toward_human", "away_from_human"):
        assert int(a[k]) == m[k]
    for k in ("flip_rate", "position_consistency"):
        if m[k] is None:
            assert not a.get(k)
        else:
            assert abs(float(a[k]) - m[k]) < 1e-12

for filename, data in [("audit_cases.csv", case_rows), ("audit_summary.csv", metrics)]:
    if data:
        with (out / filename).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)

complete = len(groups) == len(manifest["sample_ids"]) * len(manifest["judges"])
overview = dict(
    complete=complete,
    planned_records=len(manifest["sample_ids"]) * len(manifest["judges"]) * (1 + len(manifest["tests"])),
    recorded=len(rows),
    actual_calls=sum(r["status"] != "skipped" for r in rows),
    statuses=dict(Counter(r["status"] for r in rows)),
    cases=len(case_rows),
    verified="Raw labels, display order, human labels, prompt histories and summary counts matched.",
)
(out / "audit.json").write_text(json.dumps(overview, indent=2), encoding="utf-8")
print(json.dumps(overview, indent=2))
