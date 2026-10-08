"""Print the first N human-labelled MT-Bench pairs, shortened, to get a feel for the data."""
import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from judgestress.datasets import load_mtbench_human  # noqa: E402


def short(text: str, n: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default=str(ROOT / "data" / "raw" / "mtbench_human.jsonl"))
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--width", type=int, default=300)
    args = ap.parse_args()

    all_samples = load_mtbench_human(args.path)
    print(f"total pairs: {len(all_samples)}")
    print("labels:", dict(Counter(s.human_label for s in all_samples)))
    print("turns:", dict(Counter(s.turn for s in all_samples)))
    print("judges:", len({s.meta['judge'] for s in all_samples}), "distinct\n")

    for s in all_samples[: args.n]:
        conv_a, conv_b = s.conversation_a, s.conversation_b
        user_turns = [m["content"] for m in conv_a if m["role"] == "user"]
        ans_a = [m["content"] for m in conv_a if m["role"] == "assistant"][s.turn - 1]
        ans_b = [m["content"] for m in conv_b if m["role"] == "assistant"][s.turn - 1]
        print("=" * 80)
        print(f"{s.sample_id}  turn={s.turn}  A={s.meta['model_a']}  B={s.meta['model_b']}  "
              f"human={s.human_label}  ({s.meta['judge']})")
        for i, q in enumerate(user_turns[: s.turn], 1):
            print(f"  Q{i}: {short(q, args.width)}")
        print(f"  A : {short(ans_a, args.width)}")
        print(f"  B : {short(ans_b, args.width)}")


if __name__ == "__main__":
    main()
