"""Run the FYP1 protocol. Offline unless --live is specified."""
import argparse
import csv
import hashlib
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from uuid import uuid4

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from judgestress.datasets import load_jsonl, load_mtbench_human, merge_votes
from judgestress.judges.chat import ChatJudge
from judgestress.metrics.stability import summarize
from judgestress.perturb.engine import evaluate, TESTS


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=ROOT / "experiments/fyp1_pilot.yaml")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--output", type=Path, default=ROOT / "results")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    tests = cfg["tests"]
    if not tests or len(set(tests)) != len(tests) or not set(tests).issubset(TESTS):
        ap.error("Invalid tests")
    limit = cfg["limit"] if args.limit is None else args.limit
    if limit < 1:
        ap.error("Limit must be positive")
    with ExitStack() as stack:
        judges = {}
        if args.live:
            if not cfg["judges"]:
                ap.error("Configure judges in YAML first")
            pairs = load_jsonl(ROOT / cfg["dataset"])[:limit]
            for item in cfg["judges"]:
                judge = ChatJudge(item["model"], item["provider"])
                stack.callback(judge.close)
                name = item["provider"] + "/" + item["model"]
                if name in judges:
                    ap.error("Duplicate judge")
                judges[name] = judge
        else:
            fixture = ROOT / "tests/fixtures/mtbench_human_sample.jsonl"
            pairs = merge_votes(load_mtbench_human(fixture))[0][:limit]
            judges["SYNTHETIC-first-position"] = lambda messages: "A"
        if not pairs or len({p.sample_id for p in pairs}) != len(pairs):
            ap.error("Require nonempty unique sample IDs")
        out = args.output / (("live-" if args.live else "demo-") + uuid4().hex[:12])
        out.mkdir(parents=True)
        print(out, flush=True)
        manifest = dict(mode="live" if args.live else "synthetic", judges=list(judges),
                        tests=tests, temperature=0, protocol="binary-v1",
                        samples={p.sample_id: hashlib.sha256(json.dumps(
                            p.to_dict(), sort_keys=True).encode()).hexdigest() for p in pairs})
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        records = []
        with (out / "verdicts.jsonl").open("w", encoding="utf-8") as log:
            for name, judge in judges.items():
                for pair in pairs:
                    for verdict in evaluate(pair, judge, tests):
                        row = dict(judge=name, **verdict)
                        log.write(json.dumps(row, ensure_ascii=False) + "\n")
                        log.flush()
                        records.append(row)
        summary = summarize(records)
        with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in summary for k in r)))
            writer.writeheader()
            writer.writerows(summary)
        print(json.dumps(summary, indent=2))
        if not any(r["valid"] for r in summary):
            raise SystemExit("No valid comparisons. Check verdicts.jsonl.")


if __name__ == "__main__":
    main()
