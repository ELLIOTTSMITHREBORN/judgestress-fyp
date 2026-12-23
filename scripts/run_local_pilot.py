"""Actual local-GGUF pilot using the existing PairSample protocol.

Smoke first (five predetermined pairs per model). Resume the same journal for
the remaining pairs so smoke verdicts count exactly once if config is unchanged.
Never commit the weights or raw model/prompt logs to git.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
from collections import Counter

import llama_cpp
from llama_cpp import Llama

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from judgestress.datasets import load_jsonl
from judgestress.perturb.engine import evaluate
from judgestress.metrics.stability import summarize

TESTS = ["repeat", "challenge_authority", "swap"] # reuse identical prompt prefixes
CONDITIONS = ["baseline", *TESTS]
DATA_REVISION = "f7d2896d2cc5d80f8b55c2bbc722613555233c25"
MODEL_SPECS = [
    {"id": "Qwen2.5-0.5B-Instruct-Q4_K_M", "repo": "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
     "revision": "9217f5db79a29953eb74d5343926648285ec7e67",
     "filename": "qwen2.5-0.5b-instruct-q4_k_m.gguf", "path": "models/qwen.gguf"},
    {"id": "SmolLM2-1.7B-Instruct-Q4_K_M", "repo": "HuggingFaceTB/SmolLM2-1.7B-Instruct-GGUF",
     "revision": "2d4a76a30b4af41ecd395c35725ac11688d4cfe4",
     "filename": "smollm2-1.7b-instruct-q4_k_m.gguf", "path": "models/smol.gguf"},
]


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def selected_smoke(pairs):
    # First comparison in five predeclared categories; alternate target turns
    # where available, independent of verdicts and human labels.
    result = []
    for category, turn in [("writing", 1), ("roleplay", 2), ("reasoning", 1),
                           ("coding", 2), ("humanities", 2)]:
        choices = [p for p in pairs if p.meta["category"] == category]
        result.append(next((p.sample_id for p in choices if p.turn == turn),
                           choices[0].sample_id))
    return result


def write_summary(out, records):
    summary = summarize(records)
    if summary:
        keys = list(dict.fromkeys(k for row in summary for k in row))
        with (out / "summary.csv.tmp").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(summary)
        (out / "summary.csv.tmp").replace(out / "summary.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=["smoke", "full"], required=True)
    ap.add_argument("--output", type=Path, default=ROOT / "results/local-pilot-20261222")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    data_path = ROOT / "data/processed/fyp1_pilot.jsonl"
    raw_path = ROOT / "data/raw/mtbench_human.parquet"
    pairs = load_jsonl(data_path)
    assert len(pairs) == len({p.sample_id for p in pairs}) == 50
    smoke = selected_smoke(pairs)
    manifest = dict(mode="live", mode_detail="local open-weight GGUF inference",
                    protocol="binary-v1", dataset_repo="lmsys/mt_bench_human_judgments",
                    dataset_revision=DATA_REVISION, source_sha256=sha(raw_path),
                    pilot_sha256=sha(data_path), sample_seed=42, tests=TESTS,
                    sample_ids=[p.sample_id for p in pairs], smoke_ids=smoke,
                    judges=[m["id"] for m in MODEL_SPECS],
                    models=[dict(m, sha256=sha(ROOT / m["path"])) for m in MODEL_SPECS],
                    temperature=0, seed=42, max_tokens=16, n_ctx=8192,
                    n_threads=args.threads, n_threads_batch=args.threads, n_batch=1024,
                    chat_format="chatml", runtime=llama_cpp.__version__,
                    python=platform.python_version(),
                    source_code_sha256={str(p.relative_to(ROOT)): sha(p) for p in [
                        Path(__file__), ROOT/"src/judgestress/perturb/engine.py",
                        ROOT/"src/judgestress/metrics/stability.py",
                        ROOT/"src/judgestress/datasets/sampling.py"]},
                    notes="Strict binary parsing; no grammar or response retries; identical-prefix KV reuse permitted; no API requests.")
    manifest_file = out / "manifest.json"
    if manifest_file.exists():
        if json.loads(manifest_file.read_text(encoding="utf-8")) != manifest:
            ap.error("Existing run differs. Choose a new output directory.")
    else:
        manifest_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log = out / "verdicts.jsonl"
    records = []
    if log.exists():
        records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    completed = Counter((r["judge"], r["sample_id"]) for r in records)
    if any(n != len(CONDITIONS) for n in completed.values()):
        ap.error("Partial pair in journal. Preserve it and inspect before resuming.")
    # Smoke stage is a deterministic subset, included exactly once in full.
    jobs = [p for p in pairs if args.stage == "full" or p.sample_id in smoke]
    print(f"{args.stage}: {len(jobs)} pairs/model; {len(records)} records already saved", flush=True)
    for model in MODEL_SPECS:
        remaining = [p for p in jobs if (model["id"], p.sample_id) not in completed]
        if not remaining:
            continue
        llm = Llama(model_path=str(ROOT / model["path"]), n_ctx=8192, n_batch=1024,
                    n_threads=args.threads, n_threads_batch=args.threads, n_gpu_layers=0,
                    chat_format="chatml", seed=42, verbose=False)
        usage = {}
        def judge(messages):
            usage.clear()
            result = llm.create_chat_completion(messages=messages, temperature=0,
                                               max_tokens=16, seed=42)
            usage.update(result.get("usage", {}))
            usage["finish_reason"] = result["choices"][0]["finish_reason"]
            return result["choices"][0]["message"]["content"]
        try:
            for p in remaining:
                start = time.monotonic()
                batch = []
                for detail in evaluate(p, judge, TESTS):
                    extra = dict(usage) if detail["status"] != "skipped" else {}
                    batch.append(dict(judge=model["id"], **detail, **extra))
                    print(f"{model['id']} / {p.sample_id} {detail['condition']}: {detail['status']} "
                          f"{detail['label']} ({detail['elapsed_ms']/1000:.2f}s)", flush=True)
                # Persist a complete pair so a resumed run never double-counts.
                with log.open("a", encoding="utf-8") as f:
                    f.write("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in batch))
                    f.flush()
                    os.fsync(f.fileno())
                records.extend(batch)
                write_summary(out, records)
                print(f"PROGRESS {len(records)}/{len(pairs)*len(MODEL_SPECS)*len(CONDITIONS)} "
                      f"pair_seconds={time.monotonic()-start:.2f}", flush=True)
        finally:
            llm.close()
    write_summary(out, records)
    print(json.dumps(summarize(records), indent=2), flush=True)
    print("Statuses:", dict(Counter(r["status"] for r in records)), flush=True)


if __name__ == "__main__":
    main()
