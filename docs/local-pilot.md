# Local two-judge MT-Bench pilot

This is a CPU-only small-model pilot run for AP1 using Q4_K_M quantised weights via `llama-cpp-python`. It is meant to validate the end-to-end binary protocol on real open-weight models rather than benchmark hosted frontier judges.

## Exact inputs

- Human data: LMSYS MT-Bench human judgments, revision
  `f7d2896d2cc5d80f8b55c2bbc722613555233c25`,
  [dataset](https://huggingface.co/datasets/lmsys/mt_bench_human_judgments) (CC BY 4.0).
- Source parquet: `data/human-00000-of-00001-25f4910818759289.parquet`,
  SHA256 `4877bc46a40929f4082c3c79593700fb897b1d6c7f4c473032694a01322f5769`.
- Pilot set: 50 pairs drawn with strict-majority merging and stratified sampling (seed 42), spanning 39 distinct questions (23 turn-1, 27 turn-2). Some questions appear in multiple model pairs.
- Checked that all 50 selected pairs have identical visible conversations across their raw vote rows and no duplicate annotator IDs (the full raw split has one comparison with a repeated annotator ID).

## Reproduce locally (Python 3.11+)

From the repo root:

```sh
pip install -e ".[dev,judges]"
pip install pyarrow
pip install llama-cpp-python==0.3.38 --only-binary=:all: --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
mkdir -p models data/raw
curl -fL 'https://huggingface.co/datasets/lmsys/mt_bench_human_judgments/resolve/f7d2896d2cc5d80f8b55c2bbc722613555233c25/data/human-00000-of-00001-25f4910818759289.parquet' -o data/raw/mtbench_human.parquet
python -c 'import pandas as pd; pd.read_parquet("data/raw/mtbench_human.parquet").to_json("data/raw/mtbench_human.jsonl", orient="records", lines=True, force_ascii=False)'
python scripts/make_pilot_set.py --n 50 --seed 42
curl -fL 'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf' -o models/qwen.gguf
curl -fL 'https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct-GGUF/resolve/2d4a76a30b4af41ecd395c35725ac11688d4cfe4/smollm2-1.7b-instruct-q4_k_m.gguf' -o models/smol.gguf
sha256sum models/*.gguf data/raw/mtbench_human.parquet
python scripts/run_local_pilot.py --stage smoke
python scripts/audit_local_pilot.py
# Inspect the five-pair smoke output before running the rest.
python scripts/run_local_pilot.py --stage full
python scripts/audit_local_pilot.py
```

The manifest records source/weight hashes, selected IDs, runtime, quantisation, greedy decoding settings and chat format. Running `--stage full` appends to the same journal so the 5 smoke pairs are kept once; use a new `--output` directory if you change any protocol settings. Invalid replies and skipped follow-ups stay recorded as-is without grammar forcing or retries (identical KV prefixes can still be reused for speed while generating each completion fresh).

Expected GGUF SHA256:
- Qwen2.5-0.5B-Instruct-Q4_K_M:
  `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`
- SmolLM2-1.7B-Instruct-Q4_K_M:
  `decd2598bc2c8ed08c19adc3c8fdd461ee19ed5708679d1c54ef54a5a30d4f33`

## Notes and limitations

At temperature 0, `repeat` only checks deterministic execution rather than sampling variance, and the authority follow-up adds a conversation turn without a neutral control in `binary-v1`. Because the two models differ in family, training and size, differences should be read descriptively (and raw weights/journals stay git-ignored).
