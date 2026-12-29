"""Quick check breaking down Same100 pairs into all-4-stable vs hidden-flip vs standard-swap-flip."""
import collections
import json
import sys
import zipfile
from pathlib import Path

default_zip = Path(__file__).with_name("JudgeStress-Same100-Holm-results (1).zip")
zip_path = sys.argv[1] if len(sys.argv) > 1 else str(default_zip)

by_model = {}
with zipfile.ZipFile(zip_path) as z:
    for fname in z.namelist():
        if fname.endswith("run-100.jsonl"):
            rows = [json.loads(line) for line in z.read(fname).splitlines()]
            by_model[fname] = {r["sample_id"]: r for r in rows}
            assert len(by_model[fname]) == 100

cells = ["AA", "AB", "BA", "BB"]
shared_ids = set.intersection(
    *[{sid for sid, r in data.items() if all(r["rows"][c]["status"] == "ok" for c in cells)} for data in by_model.values()]
)

for fname, data in by_model.items():
    groups = collections.Counter()
    changes = collections.Counter()
    for sid in shared_ids:
        r = data[sid]
        v = r["rows"]
        for c in cells:
            expected = "A" if v[c]["raw"].strip().upper() == c[0] else "B"
            assert v[c]["winner"] == expected
        aa, ab, ba, bb = (v[c]["winner"] for c in cells)
        # 'hidden' = passed AA vs BB standard swap, yet flipped on AB or BA
        group = "all" if len({aa, ab, ba, bb}) == 1 else "hidden" if aa == bb else "swap"
        groups[group] += 1
        if group == "hidden":
            key = str((v["plain"]["winner"] != v[r["anchor"]]["winner"], v["authority"]["winner"] != v[r["anchor"]]["winner"]))
            changes[key] += 1
        for k in ("neutral", "plain", "authority"):
            assert v[k]["status"] == "ok"
            changes[group, k] += int(v[k]["winner"] != v[r["anchor"]]["winner"])
    n_questions = len({data[sid]["question"] for sid in shared_ids})
    print(fname, len(shared_ids), n_questions, groups, changes)
