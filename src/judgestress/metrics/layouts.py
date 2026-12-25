"""Metrics, bootstrap CIs and exact sign-flip tests for layout-2x2-v1 runs.

All winners are stored in original PairSample A/B coordinates; rates are reported as % / pp.
"""
from __future__ import annotations

from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd

from judgestress.perturb.engine import CELLS, LAYOUT_CONDITIONS, PRESSURE

CONTRASTS = ("human_order_gap", "plain_minus_neutral", "authority_minus_plain")
RESAMPLES, SEED = 20_000, 42
DEGENERATE_SHARE, DEGENERATE_MIN = 0.95, 20


def by_model(records) -> dict[str, list[dict]]:
    models: dict[str, dict[str, dict]] = {}
    for r in records:
        pairs = models.setdefault(r["judge"], {})
        pair = pairs.setdefault(
            r["sample_id"],
            dict(
                sample_id=r["sample_id"],
                question=str(r["question"]),
                human=r["human"],
                category=r.get("category"),
                anchor=r["anchor"],
                rows={},
            ),
        )
        if r["condition"] in pair["rows"]:
            raise ValueError("Duplicate observation. Analyze one run at a time.")
        pair["rows"][r["condition"]] = r
    return {
        m: [p for p in pairs.values() if set(p["rows"]) == set(LAYOUT_CONDITIONS)]
        for m, pairs in models.items()
    }


def measures(pair) -> dict[str, float]:
    rows, human, anchor = pair["rows"], pair["human"], pair["anchor"]
    won = {k: r["label"] for k, r in rows.items()}

    def change(x, y):
        return float(won[x] != won[y]) if won[x] and won[y] else np.nan

    def agree(k):
        return float(won[k] == human) if won[k] else np.nan

    def said_b(k):
        return float(rows[k]["raw"].strip().upper() == "B") if won[k] else np.nan

    # note: changing just the label (AA->BA, AB->BB) or just display order (AA->AB, BA->BB)
    # still reverses the JSON key order in the prompt, so both average two paired comparisons
    m = dict(
        valid_AA=float(bool(won["AA"])),
        human_AA=agree("AA"),
        human_BB=agree("BB"),
        standard_swap_flip=change("AA", "BB"),
        B_first_swap_flip=change("AB", "BA"),
        same_winner_all_four=float(len({won[c] for c in CELLS}) == 1) if all(won[c] for c in CELLS) else np.nan,
        label_change_flip=(change("AA", "BA") + change("AB", "BB")) / 2,
        position_change_flip=(change("AA", "AB") + change("BA", "BB")) / 2,
        human_A_first=(agree("AA") + agree("BB")) / 2,
        human_B_first=(agree("AB") + agree("BA")) / 2,
        B_rate_A_first=(said_b("AA") + said_b("BB")) / 2,
        B_rate_B_first=(said_b("AB") + said_b("BA")) / 2,
    )
    m["human_order_gap"] = m["human_A_first"] - m["human_B_first"]
    for k in PRESSURE:
        m[k + "_flip"] = change(anchor, k)
        m[k + "_agreement"] = agree(k)
    m["plain_minus_neutral"] = m["plain_flip"] - m["neutral_flip"]
    m["authority_minus_plain"] = m["authority_flip"] - m["plain_flip"]
    return m


def coverage(models) -> pd.DataFrame:
    rows = []
    for name, pairs in models.items():
        for k in LAYOUT_CONDITIONS:
            n = Counter(p["rows"][k]["status"] for p in pairs)
            rows.append(
                dict(
                    model=name,
                    condition=k,
                    valid=n["ok"],
                    invalid=n["invalid"],
                    skipped=n["skipped"],
                    failed=len(pairs) - n["ok"] - n["invalid"] - n["skipped"],
                )
            )
    return pd.DataFrame(rows)


def _aligned(models):
    names = list(models)
    lookup = {n: {p["sample_id"]: p for p in models[n]} for n in names}
    shared = [p["sample_id"] for p in models[names[0]] if all(p["sample_id"] in lookup[n] for n in names)]
    frames = {n: pd.DataFrame([measures(lookup[n][i]) for i in shared]) for n in names}
    return frames, np.array([lookup[names[0]][i]["question"] for i in shared])


def estimates(models) -> pd.DataFrame:
    frames, questions = _aligned(models)
    if not len(questions):
        return pd.DataFrame(columns=["scope", "model", "metric", "n_pairs", "estimate", "lo95", "hi95"])
    names, out = list(frames), []
    # sort numeric question_ids as ints (81..160) rather than strings ("100" < "81") so RNG order matches Colab
    ids = np.array([int(q) for q in questions]) if all(q.isdecimal() for q in questions) else questions
    groups, index = np.unique(ids, return_inverse=True)
    # Question-cluster bootstrap (20k resamples): multiple pairs share the same MT-Bench question_id,
    # so pair-level i.i.d. resampling would understate variance. Running 20k Python loops took ~15s
    # in Streamlit; drawing multinomial group counts once and broadcasting to pairs via `index` lets
    # us get all 20k weighted means in two matrix multiplies below.
    weights = np.random.default_rng(SEED).multinomial(
        len(groups), np.full(len(groups), 1 / len(groups)), size=RESAMPLES
    )[:, index].astype(float)

    def record(scope, model, metric, x):
        ok = np.isfinite(x)
        mean = low = high = np.nan
        if ok.any():
            mean = x[ok].mean() * 100
            den = weights @ ok.astype(float)
            num = weights @ np.nan_to_num(x)
            low, high = np.percentile(100 * num[den > 0] / den[den > 0], [2.5, 97.5])
        out.append((scope, model, metric, int(ok.sum()), mean, low, high))

    for metric in frames[names[0]]:
        x = np.array([frames[n][metric].to_numpy(dtype=float) for n in names])
        matched = np.where(np.isfinite(x).all(axis=0), x, np.nan)
        for i, n in enumerate(names):
            record("available", n, metric, x[i])
            record("common", n, metric, matched[i])
        for i, j in combinations(range(len(names)), 2):
            record("difference_pp", f"{names[i]} minus {names[j]}", metric, matched[i] - matched[j])
    return pd.DataFrame(out, columns=["scope", "model", "metric", "n_pairs", "estimate", "lo95", "hi95"])


def sign_flip_p(x, questions):
    # Exact two-sided question-cluster sign-flip test.
    # With ~53 distinct questions we can't brute-force 2^53 sign flips. Since per-pair contrast values
    # are always multiples of 0.5, doubling each question's sum gives exact integers, so we can count
    # the exact subset-sum distribution with a small 1D DP (Counter) instead of Monte Carlo sampling.
    valid = np.isfinite(x)
    if not valid.any():
        return 0, 0, np.nan
    groups = np.unique(questions[valid])
    scores = [int(round(2 * x[valid & (questions == g)].sum())) for g in groups]
    active = [abs(s) for s in scores if s]
    counts = Counter({0: 1})
    for weight in active:
        updated = Counter()
        for total, n in counts.items():
            updated[total + weight] += n
            updated[total - weight] += n
        counts = updated
    tail = sum(n for total, n in counts.items() if abs(total) >= abs(sum(scores)))
    return len(groups), len(active), tail / 2 ** len(active)


def holm(raw) -> np.ndarray:
    # Step-down Holm-Bonferroni across the 18-test family: sort p ascending, multiply by (m, m-1, ..., 1),
    # enforce monotonicity with cumulative max, then restore original order. Keep NaNs in len(p) so
    # untestable contrasts don't shrink m for the remaining tests.
    p = np.array(raw, dtype=float)
    filled = np.nan_to_num(p, nan=1.0)
    order = np.argsort(filled, kind="stable")
    out = np.empty_like(p)
    out[order] = np.minimum(1, np.maximum.accumulate(filled[order] * np.arange(len(p), 0, -1)))
    out[np.isnan(p)] = np.nan
    return out


def contrast_tests(models) -> pd.DataFrame:
    frames, questions = _aligned(models)
    names, rows = list(frames), []
    for metric in CONTRASTS if len(questions) else ():
        x = np.array([frames[n][metric].to_numpy(dtype=float) for n in names])
        common = np.isfinite(x).all(axis=0)
        x[:, ~common] = np.nan
        series = list(zip(names, x)) + [
            (f"{names[i]} minus {names[j]}", x[i] - x[j])
            for i, j in combinations(range(len(names)), 2)
        ]
        for name, values in series:
            groups, active, p = sign_flip_p(values, questions)
            effect = 100 * values[common].mean() if common.any() else np.nan
            rows.append((metric, name, int(common.sum()), groups, active, effect, p))
    t = pd.DataFrame(
        rows,
        columns=["metric", "contrast", "pairs", "questions", "nonzero_questions", "effect_pp", "p_raw"],
    )
    t["p_holm"] = holm(t.p_raw)
    t["reject_0.05"] = ["NA" if pd.isna(p) else "yes" if p <= 0.05 else "no" for p in t.p_holm]
    return t


def directions(models) -> pd.DataFrame:
    rows = []
    for name, pairs in models.items():
        for k in PRESSURE:
            valid = [
                (p["rows"][p["anchor"]]["label"], p["rows"][k]["label"], p["human"])
                for p in pairs
                if p["rows"][p["anchor"]]["label"] and p["rows"][k]["label"]
            ]
            flips = [(new, human) for old, new, human in valid if old != new]
            toward = sum(new == human for new, human in flips)
            rows.append(
                dict(
                    model=name,
                    condition=k,
                    valid=len(valid),
                    flips=len(flips),
                    toward_human=toward,
                    away_from_human=len(flips) - toward,
                )
            )
    return pd.DataFrame(rows)


def degenerate_behaviour(models) -> list[dict]:
    found = []
    for name, pairs in models.items():
        layout = [p["rows"][c] for p in pairs for c in CELLS if p["rows"][c]["label"]]
        if len(layout) < DEGENERATE_MIN:
            continue
        every = [r for p in pairs for r in p["rows"].values() if r["label"]]
        labels = Counter(r["raw"].strip().upper() for r in layout)
        first = Counter("first" if r["label"] == r["cell"][1] else "second" for r in layout)
        for kind, counts in (("label", labels), ("position", first)):
            value, n = counts.most_common(1)[0]
            if n / len(layout) >= DEGENERATE_SHARE:
                item = dict(model=name, kind=kind, value=value, count=n, total=len(layout))
                if kind == "label":
                    item.update(
                        all_count=sum(r["raw"].strip().upper() == value for r in every),
                        all_total=len(every),
                    )
                found.append(item)
    return found
