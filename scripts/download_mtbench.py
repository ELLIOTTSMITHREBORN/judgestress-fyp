"""Download MT-Bench human judgments from Hugging Face into data/raw/.

Splits:
  human      ~3.3k expert/author votes on model pairs (our human labels)
  gpt4_pair  GPT-4 pairwise judgments on the same pairs (useful baseline)
"""
from pathlib import Path

from datasets import load_dataset

OUT = Path(__file__).resolve().parent.parent / "data" / "raw"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("lmsys/mt_bench_human_judgments")
    for split in ds:
        path = OUT / f"mtbench_{split}.jsonl"
        ds[split].to_json(str(path), force_ascii=False)
        print(f"{split}: {len(ds[split])} rows -> {path}")


if __name__ == "__main__":
    main()
