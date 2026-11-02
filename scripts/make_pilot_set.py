"""Make the FYP1 pilot set: merge duplicate MT-Bench votes, drop ties, sample across 8 categories.

    python scripts/make_pilot_set.py              # 50 pairs -> data/processed/fyp1_pilot.jsonl
    python scripts/make_pilot_set.py --n 80 --seed 7
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from judgestress.datasets import CATEGORIES, load_mtbench_human, merge_votes, stratified_sample  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default=str(ROOT / "data" / "raw" / "mtbench_human.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "data" / "processed" / "fyp1_pilot.jsonl"))
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    merged, st = merge_votes(load_mtbench_human(args.path))
    print(f"raw votes:            {st.raw_votes}")
    print(f"distinct comparisons: {st.groups}")
    print(f"dropped (tie):        {st.dropped_tie}")
    print(f"dropped (contested):  {st.dropped_contested}")
    print(f"kept:                 {st.kept}")
    if st.human_unanimity is not None:
        print(f"human unanimity:      {st.human_unanimity:.1%} of {st.multi_annotator_groups} "
              f"comparisons with 2+ annotators")

    pilot = stratified_sample(merged, args.n, args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for s in pilot:
            f.write(json.dumps(s.to_dict(), ensure_ascii=False) + "\n")

    cats = Counter(s.meta["category"] for s in pilot)
    print(f"\npilot set: {len(pilot)} pairs -> {args.out}")
    print("per category:", {c: cats.get(c, 0) for c in CATEGORIES})
    print("labels:", dict(Counter(s.human_label for s in pilot)))
    print("turns:", dict(Counter(s.turn for s in pilot)))


if __name__ == "__main__":
    main()
