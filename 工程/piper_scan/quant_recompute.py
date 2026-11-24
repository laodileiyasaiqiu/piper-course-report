"""Regenerate quantitative figure CSVs using only archived data and Python 3.11+."""

import csv
import gzip
import io
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/quantitative"


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def json_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def compare_csv(name, rows):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    if buffer.getvalue().encode("utf-8-sig") != (RESULTS / name).read_bytes():
        raise ValueError(f"Recomputed CSV differs: {name}")


def close(actual, expected):
    if not math.isclose(actual, float(expected), abs_tol=1e-9, rel_tol=0):
        raise ValueError(f"Archived value {expected} differs from {actual}")


def development(data):
    path = data / "development"
    official = csv_rows(path / "scan_paired.csv")
    archived_bins = csv_rows(path / "scan_bins.csv")
    cases, bins = [], []
    with gzip.open(path / "pilot_dev_scoring.jsonl.gz", "rt") as stream:
        for episode in json_rows(path / "episodes.jsonl"):
            groups = [[] for _ in range(24)]
            errors = []
            eid = episode["episode"]
            for tick in range(1, episode["ticks"] + 1):
                row = json.loads(next(stream))
                assert (row["episode"], row["tick"]) == (eid, tick)
                if row["phase"] != "slide":
                    continue
                index = max(0, min(23, math.floor(row["s_m"] * 2000)))
                error = (row["oracle_audit_F"] - 1, 1000 * row["vt_m_s"] - 3)
                groups[index].append(error)
                errors.append(error)
            tags = dict(
                episode=eid,
                method=episode["method"],
                angle_deg=episode["angle_deg"],
                gap_mm=1000 * episode["case"][1],
            )
            nbad = 0
            for index, group in enumerate(groups):
                force_mae = mean(abs(f) for f, v in group) if group else None
                speed_bias = mean(v for f, v in group) if group else None
                bad = not group or force_mae > 0.15 or abs(speed_bias) > 0.75
                archived = archived_bins[len(bins)]
                assert int(archived["bin"]) == index and int(archived["episode"]) == eid
                assert (
                    int(archived["n"]) == len(group) and (archived["defect"] == "True") == bad
                )
                if group:
                    close(force_mae, archived["MAE_N"])
                    close(speed_bias, archived["mean_velocity_error_mm_s"])
                nbad += int(bad)
                bins.append(
                    dict(
                        **tags,
                        bin=index,
                        samples=len(group),
                        force_mae_N=force_mae,
                        signed_speed_error_mm_s=speed_bias,
                        failed=int(bad),
                    )
                )
            score = 0.5 * nbad if episode["endpoint_complete"] and not episode["stop"] else 12.0
            metrics = dict(
                rework_mm=score,
                force_rmse_N=math.sqrt(mean(f * f for f, v in errors)),
                speed_rmse_mm_s=math.sqrt(mean(v * v for f, v in errors)),
            )
            for key, value in metrics.items():
                close(value, official[eid][key])
            assert (official[eid]["method"], int(official[eid]["angle_deg"])) == (
                tags["method"],
                tags["angle_deg"],
            )
            close(tags["gap_mm"], official[eid]["gap_mm"])
            cases.append(
                dict(
                    **tags,
                    **metrics,
                    good_bins=24 - nbad,
                    quality_fraction=(24 - nbad) / 24,
                    contact_fraction=episode["native_contact_fraction"],
                    qualified=episode["success"],
                )
            )
        assert (
            not stream.readline()
            and sum(e["ticks"] for e in json_rows(path / "episodes.jsonl")) == 32022
        )
    assert len(cases) == len(official) == 72 and len(bins) == len(archived_bins) == 1728
    compare_csv("dev_cases.csv", cases)
    compare_csv("dev_bins.csv", bins)
    means = []
    for method in dict.fromkeys(r["method"] for r in cases):
        group = [r for r in cases if r["method"] == method]
        assert len(group) == len({(r["angle_deg"], r["gap_mm"]) for r in group}) == 8
        means.append(
            dict(
                method=method,
                cases=8,
                **{k: mean(r[k] for r in group) for k in metrics},
                quality_fraction=mean(r["quality_fraction"] for r in group),
            )
        )
    assert len(means) == 9
    compare_csv("dev_means.csv", means)


def training(original):
    path = original / "training"
    updates = json.loads((path / "updates.json").read_bytes())
    result = json.loads((path / "result.json").read_bytes())
    completed = json_rows(path / "episodes.jsonl")
    summaries = json.loads((path / "returned_reward_summaries.json").read_bytes())
    if [u["step"] for u in updates] != list(range(300, 24001, 300)):
        raise ValueError("Training update positions differ")
    boundaries = [(b["steps"], b["total_epochs"]) for b in result["boundaries"]]
    if boundaries != [(6000, 100), (24000, 400)]:
        raise ValueError("Frozen epoch counts differ")
    batches = [
        dict(step=u["step"], mean_returned_reward=reward, mean_buffer_reward=u["mean_reward"])
        for u, reward in zip(updates, summaries["batch_means"], strict=True)
    ]
    total = result["control_records"]
    lengths = [e["ticks"] for e in completed]
    remaining = total - sum(lengths)
    if total != 24000 or len(lengths) != 53 or remaining != 278:
        raise ValueError("Training episode ledger differs")
    if [e["episode"] for e in completed] != list(range(53)):
        raise ValueError("Unexpected episode order")
    episodes = [
        dict(
            episode=i,
            observed_control_steps=length,
            sum_returned_reward=summaries["episode_sums"][str(i)],
            completed=int(i < len(lengths)),
        )
        for i, length in enumerate([*lengths, remaining])
    ]
    compare_csv("train_rollouts.csv", batches)
    compare_csv("train_episodes.csv", episodes)


def later(label, base, bins_name, episodes_name, panel):
    archived = csv_rows(base / bins_name)
    groups = defaultdict(list)
    for b in archived:
        if b.get("run", "test") == panel:
            groups[int(b["episode"])].append(b)
    result = defaultdict(list)
    for e in csv_rows(base / episodes_name):
        if e.get("run", "test") != panel:
            continue
        bad = 0
        bucket = groups[int(e["episode"])]
        assert sorted(int(b["bin"]) for b in bucket) == list(range(24))
        for b in bucket:
            failed = (
                int(b["n"]) == 0
                or b.get("covered", "True") != "True"
                or float(b.get("mae", b.get("force_mae_N")) or 0) > 0.15
                or abs(float(b.get("v_error", b.get("speed_mean_error_mm_s")) or 0)) > 0.75
            )
            assert failed == (b["bad"] == "True")
            bad += int(failed)
        score = 0.5 * bad if e["complete"] == "True" and not e["stop"] else 12.0
        close(score, e["rework_mm"])
        result[e["method"]].append((score, float(e["duration_s"])))
    compare_csv(
        f"{label}.csv",
        [
            dict(
                protocol=label,
                method=k,
                cases=len(g),
                rework_mm=mean(v[0] for v in g),
                duration_s=mean(v[1] for v in g),
            )
            for k, g in result.items()
        ],
    )


def verify_results():
    data = ROOT / "data"
    original = data
    x, y = data / "later/v61", data / "later/v62"
    development(original)
    training(original)
    later("v61_flat_test", x, "test_bins.csv", "test_episodes.csv", "test")
    later("v62_flat_test", y, "bins.csv", "episodes.csv", "flat_test")
    later("v62_curve_dev", y, "bins.csv", "episodes.csv", "curve_dev")
    print(
        "Verified 72 V6 development episodes, 1728 bins, 80 training rollouts and separate later protocols."
    )
