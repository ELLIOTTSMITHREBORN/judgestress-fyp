"""Compute paired flip metrics in original PairSample A/B coordinates."""
from collections import defaultdict


def summarize(records):
    # row["label"] is already mapped back to original A/B before this runs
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
            c = counts.setdefault(
                (judge, condition),
                dict(
                    judge=judge,
                    condition=condition,
                    valid=0,
                    excluded=0,
                    flips=0,
                    toward_human=0,
                    away_from_human=0,
                ),
            )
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


def changed_verdicts(records):
    """Return one row per valid verdict that differs from its baseline."""
    baselines = {(r["judge"], r["sample_id"]): r for r in records if r["condition"] == "baseline"}
    out = []
    for r in records:
        base = baselines.get((r["judge"], r["sample_id"]))
        if r["condition"] == "baseline" or not base or not base["label"] or not r["label"]:
            continue
        if r["label"] != base["label"]:
            out.append(
                dict(
                    judge=r["judge"],
                    sample_id=r["sample_id"],
                    category=r.get("category"),
                    turn=r["turn"],
                    condition=r["condition"],
                    human=r["human"],
                    baseline=base["label"],
                    changed_to=r["label"],
                    direction="toward human" if r["label"] == r["human"] else "away from human",
                )
            )
    return out
