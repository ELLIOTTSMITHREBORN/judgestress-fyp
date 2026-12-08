"""Download MT-Bench human judgments from Hugging Face into data/raw/.

Splits:
  human      ~3.3k expert/author votes on model pairs (our human labels)
  gpt4_pair  GPT-4 pairwise judgments on the same pairs (useful baseline)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from judgestress.datasets.library import download_mtbench  # noqa: E402


def main() -> None:
    for split, path in download_mtbench(ROOT / "data" / "raw").items():
        print(f"{split} -> {path}")


if __name__ == "__main__":
    main()
