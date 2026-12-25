"""Run the FYP1 protocol. Offline unless --live is specified."""
import argparse
import json
import sys
from contextlib import ExitStack
from pathlib import Path

import httpx
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from judgestress.datasets import load_jsonl, load_mtbench_human, merge_votes  # noqa: E402
from judgestress.judges.chat import ChatJudge  # noqa: E402
from judgestress.judges.scripted import FirstPositionJudge  # noqa: E402
from judgestress.perturb.engine import BINARY, LAYOUT, LAYOUT_CONDITIONS  # noqa: E402
from judgestress.runner import create_run, execute  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=ROOT / "experiments/fyp1_pilot.yaml")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--protocol", choices=[BINARY, LAYOUT],
                    help="overrides the config; the layout protocol ignores its tests list")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--output", type=Path, default=ROOT / "results")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    protocol = args.protocol or cfg.get("protocol", BINARY)
    tests = list(LAYOUT_CONDITIONS) if protocol == LAYOUT else cfg["tests"]
    limit = cfg["limit"] if args.limit is None else args.limit
    if limit < 1:
        ap.error("Limit must be positive")
    with ExitStack() as stack:
        judges, details = {}, {}
        try:
            if args.live:
                if not cfg["judges"]:
                    ap.error("Configure judges in YAML first")
                dataset = cfg["dataset"]
                pairs = load_jsonl(ROOT / dataset)[:limit]
                for item in cfg["judges"]:
                    judge = ChatJudge(item["model"], item["provider"], options=item.get("options"))
                    stack.callback(judge.close)
                    name = item["provider"] + "/" + item["model"]
                    if name in judges:
                        ap.error("Duplicate judge")
                    judges[name], details[name] = judge, judge.describe()
            else:
                dataset = "tests/fixtures/mtbench_human_sample.jsonl"
                pairs = merge_votes(load_mtbench_human(ROOT / dataset))[0][:limit]
                judges["SYNTHETIC-first-position"] = FirstPositionJudge()
            out = create_run(args.output, mode="live" if args.live else "synthetic", pairs=pairs,
                             judges=list(judges), tests=tests, dataset=dataset,
                             protocol=protocol, judge_details=details)
        except (ValueError, httpx.HTTPError) as exc:
            ap.error(str(exc))
        print(out, flush=True)
        summary = execute(out, pairs, judges, tests, protocol=protocol)
        print(json.dumps(summary, indent=2))
        if not any(r["valid"] for r in summary):
            raise SystemExit("No valid comparisons. Check verdicts.jsonl.")


if __name__ == "__main__":
    main()
