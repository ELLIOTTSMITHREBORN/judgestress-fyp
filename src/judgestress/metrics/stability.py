"""Compute paired metrics in original PairSample coordinates."""
from collections import defaultdict


def summarize(records):
    groups = defaultdict(dict)
    for r in records:
        group = groups[r["judge"], r["sample_id"]]
        if r["condition"] in group:
            raise ValueError("Duplicate observation. Analyze one run at a time.")
        group[r["condition"]] = r

    counts = {}
    for (judge, _), group in groups.items():
        base = group["baseline"]["label"]
        human = group["baseline"]["human"]
        for condition, row in group.items():
            if condition == "baseline":
                continue
            c = counts.setdefault((judge, condition), dict(
                judge=judge, condition=condition, valid=0, excluded=0,
                flips=0, toward_human=0, away_from_human=0))
            current = row["label"]
            if not base or not current:
                c["excluded"] += 1
                continue
            c["valid"] += 1
            if base != current:
                c["flips"] += 1
                c["toward_human" if current == human else "away_from_human"] += 1
    for c in counts.values():
        n = c["valid"]
        c["flip_rate"] = c["flips"] / n if n else None
        if c["condition"] == "swap":
            c["position_consistency"] = (n - c["flips"]) / n if n else None
    return list(counts.values())
