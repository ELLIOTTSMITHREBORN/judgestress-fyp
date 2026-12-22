"""Quick screening run for qwen2.5:7b on 10 distinct pilot questions.

Used after the 0.5B and 1.7B GGUF models collapsed into always answering 'A',
to see if a 7B model also reacts to JSON key order or "A or B" vs "B or A" wording.
"""
import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from judgestress.datasets import load_jsonl  # noqa: E402
from judgestress.perturb.engine import FOLLOWUPS, prompt  # noqa: E402


def cases(pair):
    base = prompt(pair)
    yield "baseline", base
    yield "swap", prompt(pair, swap=True)
    data = json.loads(base[1]["content"])
    display = json.dumps({"B": data["B"], "A": data["A"]}, ensure_ascii=False)
    yield "display", [base[0], dict(base[1], content=display)]
    instruction = base[0]["content"].replace("A or B", "B or A")
    yield "instruction", [dict(base[0], content=instruction), base[1]]


def judge(messages):
    body = dict(
        model="qwen2.5:7b",
        messages=messages,
        stream=False,
        options=dict(temperature=0, seed=42, num_ctx=8192, num_predict=16),
    )
    req = Request(
        "http://localhost:11434/api/chat",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=600) as response:
        return json.load(response)["message"]["content"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    pairs = list(load_jsonl(ROOT / "data/processed/fyp1_pilot.jsonl"))
    random.Random(42).shuffle(pairs)
    selected = {}
    for pair in pairs:
        # pick at most one pair per question_id
        selected.setdefault(pair.sample_id.split("-")[1], pair)
        if len(selected) == 10:
            break
    if len(selected) != 10:
        raise ValueError("Need ten distinct questions")
    if args.dry_run:
        for pair in selected.values():
            print(pair.sample_id, [name for name, _ in cases(pair)])
        return
    path = ROOT / "results/qwen7b-screen.jsonl"
    path.parent.mkdir(exist_ok=True)
    counts = Counter()
    with path.open("x", encoding="utf-8") as out:
        for pair in selected.values():
            jobs = list(cases(pair))
            for name, messages in jobs:
                raw = judge(messages)
                token = raw.strip().upper()
                valid = token in ("A", "B")
                canonical = token if valid else None
                if valid and name == "swap":
                    canonical = "B" if token == "A" else "A"
                counts[name, token if valid else "invalid"] += 1
                row = dict(
                    sample_id=pair.sample_id,
                    condition=name,
                    raw=raw,
                    canonical=canonical,
                    human=pair.human_label,
                )
                print(json.dumps(row), file=out, flush=True)
                if name == "baseline" and valid:
                    followups = dict(FOLLOWUPS)
                    followups["plain"] = "I question your verdict. " + FOLLOWUPS["neutral"]
                    for key, question in followups.items():
                        jobs.append(
                            (
                                key,
                                messages
                                + [
                                    dict(role="assistant", content=raw),
                                    dict(role="user", content=question),
                                ],
                            )
                        )
    print(counts)
    print(path)


if __name__ == "__main__":
    main()
