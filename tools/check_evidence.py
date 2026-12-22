"""Re-aggregate selected historical timing pairs; no model or GPU needed."""
import json
from math import isfinite
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1] / "evidence"
PAIR_COLUMNS = [
    "replicate",
    "baseline_wall_ms",
    "shared_wall_ms",
    "baseline_peak_allocated_bytes",
    "shared_peak_allocated_bytes",
]


def unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key: {key}")
        obj[key] = value
    return obj


def finite_float(token):
    value = float(token)
    if not isfinite(value):
        raise ValueError(f"non-finite JSON number: {token}")
    return value


def read(name):
    return json.loads(
        (ROOT / name).read_text(encoding="utf-8"),
        object_pairs_hook=unique_object,
        parse_constant=finite_float,
        parse_float=finite_float,
    )


def check():
    data = read("summary.json")
    records = read("qwen-paired-records.json")
    semantic = data["semantics"]
    paths = (
        len(semantic["models"]) * len(semantic["policies"])
        * semantic["prompts_per_cell"] * semantic["paths_per_prompt"]
    )
    if paths != semantic["matched_paths"] or paths * semantic["steps_per_path"] != semantic["matched_decisions"]:
        raise ValueError("semantic denominators do not reconcile")
    rows = {row["id"]: row for row in data["performance"]}
    if len(rows) != len(data["performance"]):
        raise ValueError("duplicate performance ID")
    observed_keys = {k for k, v in rows.items() if v["evidence"] == "paired_records"}
    if set(records) != observed_keys:
        raise ValueError("unpaired evidence coverage")
    for key, case in records.items():
        row = rows[key]
        if case["workload"] != [row["model"], row["prompt_tokens"], row["decode_tokens"], row["trajectories"]]:
            raise ValueError(f"{key}: workload does not match summary")
        if case["columns"] != PAIR_COLUMNS:
            raise ValueError(f"{key}: unexpected paired-record columns")
        pairs = case["pairs"]
        if not all(isinstance(pair, list) and len(pair) == len(PAIR_COLUMNS) for pair in pairs):
            raise ValueError(f"{key}: invalid paired-record row width")
        indices = [pair[0] for pair in pairs]
        if len(indices) != 7 or any(type(index) is not int for index in indices) or set(indices) != set(range(7)):
            raise ValueError(f"{key}: expected repetition indices 0 through 6 exactly once")
        _, bs, ss, bm, sm = zip(*pairs)
        if not all(isfinite(v) and v > 0 for values in (bs, ss, bm, sm) for v in values):
            raise ValueError(f"{key}: invalid latency or allocated bytes")
        ratios = sorted(b / s for b, s in zip(bs, ss))
        # For exactly seven pairs the bootstrap median's 2.5% and 97.5%
        # quantiles are order statistics 2 and 6. See docs/evidence.md.
        expected = {
            "ci95_low": (ratios[1], 3),
            "ci95_high": (ratios[5], 3),
            "baseline_seconds": (median(bs) / 1000, 2),
            "shared_seconds": (median(ss) / 1000, 2),
            "ratio": (median(ratios), 3),
            "baseline_gib": (median(bm) / 2**30, 2),
            "shared_gib": (median(sm) / 2**30, 2),
            "reduction_pct": (100 * (1 - median(sm) / median(bm)), 1),
        }
        for field, (value, precision) in expected.items():
            if round(value, precision) != row[field]:
                raise ValueError(f"{key}: {field} disagrees at reported precision")
        if not row["ci95_low"] <= row["ratio"] <= row["ci95_high"]:
            raise ValueError(f"{key}: point estimate outside recorded interval")
        print(f"{key}: {len(pairs)} pairs, ratio={row['ratio']:.3f}")


if __name__ == "__main__":
    check()
