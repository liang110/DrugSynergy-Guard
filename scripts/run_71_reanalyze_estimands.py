#!/usr/bin/env python
"""Reanalyse leave-drug and cross-screen predictions under explicit estimands.

Modes
-----
internal
    Compare duplicated per-held-out occurrence metrics with one-row-per-triplet
    metrics using prespecified mean and median prediction aggregation.
external
    For identity-matched O'Neil triplets, compare predictions from the source
    fold where the ALMANAC triplet was held out (OOF), used for fitting, or used
    for validation/checkpoint selection.

Each model/split group is checkpointed independently and all writes are atomic.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, mean_absolute_error, mean_squared_error, ndcg_score, roc_auc_score


DRUG_COLUMNS = (("drug_a", "drug_b"), ("drug1", "drug2"), ("drug_1", "drug_2"))
CELL_COLUMNS = ("cell_line_id", "cell_line_name", "cell", "cell_line")
STRICT_SPLITS = {
    "chemical_cluster_leave_drug",
    "scaffold_leave_drug",
    "target_cluster_leave_drug",
    "pathway_cluster_leave_drug",
}


def normalize(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip().str.casefold().str.replace(r"\s+", " ", regex=True)


def detect_drugs(frame: pd.DataFrame) -> tuple[str, str]:
    for first, second in DRUG_COLUMNS:
        if first in frame.columns and second in frame.columns:
            return first, second
    raise ValueError(f"No drug columns in {list(frame.columns)}")


def detect_cell(frame: pd.DataFrame) -> str:
    for column in CELL_COLUMNS:
        if column in frame.columns:
            return column
    raise ValueError(f"No cell column in {list(frame.columns)}")


def record_keys(frame: pd.DataFrame) -> pd.Series:
    first, second = detect_drugs(frame)
    cell = detect_cell(frame)
    a = normalize(frame[first]).reset_index(drop=True)
    b = normalize(frame[second]).reset_index(drop=True)
    low = pd.Series(np.where(a <= b, a, b), dtype="string")
    high = pd.Series(np.where(a <= b, b, a), dtype="string")
    return low + "::" + high + "::" + normalize(frame[cell]).reset_index(drop=True).astype("string")


def stable_hash(values: pd.Series) -> str:
    digest = hashlib.sha256()
    for value in sorted(values.astype(str)):
        digest.update(value.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def safe_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict[str, float | int]:
    truth = pd.to_numeric(y_true, errors="coerce").to_numpy(dtype=float)
    prediction = pd.to_numeric(y_pred, errors="coerce").to_numpy(dtype=float)
    keep = np.isfinite(truth) & np.isfinite(prediction)
    truth = truth[keep]
    prediction = prediction[keep]
    result: dict[str, float | int] = {"n": int(len(truth))}
    if len(truth) < 2:
        return result
    result.update(
        {
            "pcc": float(pearsonr(truth, prediction).statistic) if np.std(truth) > 0 and np.std(prediction) > 0 else math.nan,
            "spearman": float(spearmanr(truth, prediction).statistic) if np.std(truth) > 0 and np.std(prediction) > 0 else math.nan,
            "rmse": float(np.sqrt(mean_squared_error(truth, prediction))),
            "mae": float(mean_absolute_error(truth, prediction)),
            "positive_rate": float((truth > 0).mean()),
        }
    )
    binary = (truth > 0).astype(int)
    if np.unique(binary).size == 2:
        result["auc"] = float(roc_auc_score(binary, prediction))
        result["aupr"] = float(average_precision_score(binary, prediction))
        result["aupr_lift"] = float(result["aupr"] / result["positive_rate"]) if result["positive_rate"] > 0 else math.nan
    result["ndcg_all"] = float(ndcg_score(binary.reshape(1, -1), prediction.reshape(1, -1)))
    return result


def cluster_bootstrap_metrics(
    frame: pd.DataFrame,
    cluster_column: str,
    seed: int,
    n_bootstrap: int = 1000,
) -> dict[str, float | int]:
    work = frame[[cluster_column, "y_true", "y_pred"]].copy()
    work["y_true"] = pd.to_numeric(work["y_true"], errors="coerce")
    work["y_pred"] = pd.to_numeric(work["y_pred"], errors="coerce")
    work = work[np.isfinite(work["y_true"]) & np.isfinite(work["y_pred"])]
    work["sum_y2"] = work["y_true"] ** 2
    work["sum_p2"] = work["y_pred"] ** 2
    work["sum_yp"] = work["y_true"] * work["y_pred"]
    work["sum_se"] = (work["y_true"] - work["y_pred"]) ** 2
    work["sum_ae"] = (work["y_true"] - work["y_pred"]).abs()
    grouped = work.groupby(cluster_column, as_index=False).agg(
        n=("y_true", "size"),
        sum_y=("y_true", "sum"),
        sum_p=("y_pred", "sum"),
        sum_y2=("sum_y2", "sum"),
        sum_p2=("sum_p2", "sum"),
        sum_yp=("sum_yp", "sum"),
        sum_se=("sum_se", "sum"),
        sum_ae=("sum_ae", "sum"),
    )
    values = grouped[["n", "sum_y", "sum_p", "sum_y2", "sum_p2", "sum_yp", "sum_se", "sum_ae"]].to_numpy(float)
    if len(values) < 2:
        return {"n_clusters": len(values), "n_bootstrap": n_bootstrap}

    def calculate(total: np.ndarray) -> tuple[float, float, float]:
        n, sy, sp, sy2, sp2, syp, sse, sae = total
        covariance = syp - sy * sp / n
        variance_y = sy2 - sy * sy / n
        variance_p = sp2 - sp * sp / n
        denominator = np.sqrt(max(variance_y, 0.0) * max(variance_p, 0.0))
        pcc = covariance / denominator if denominator > 0 else np.nan
        return float(pcc), float(np.sqrt(sse / n)), float(sae / n)

    point = calculate(values.sum(axis=0))
    rng = np.random.default_rng(seed)
    bootstrap = np.empty((n_bootstrap, 3), dtype=float)
    for index in range(n_bootstrap):
        selected = rng.integers(0, len(values), size=len(values))
        bootstrap[index] = calculate(values[selected].sum(axis=0))
    result: dict[str, float | int] = {
        "n_clusters": int(len(values)),
        "n_bootstrap": int(n_bootstrap),
    }
    for metric_index, metric in enumerate(("pcc", "rmse", "mae")):
        finite = bootstrap[:, metric_index][np.isfinite(bootstrap[:, metric_index])]
        result[metric] = point[metric_index]
        result[f"{metric}_ci_low"] = float(np.quantile(finite, 0.025)) if len(finite) else math.nan
        result[f"{metric}_ci_high"] = float(np.quantile(finite, 0.975)) if len(finite) else math.nan
    return result

def atomic_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False, suffix=".tmp") as handle:
        json.dump(payload, handle, indent=2, allow_nan=True)
        temporary = Path(handle.name)
    temporary.replace(path)


def atomic_csv_gz(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(temporary, "wt", encoding="utf-8", newline="") as handle:
        frame.to_csv(handle, index=False)
    temporary.replace(path)


def parse_prediction(path: Path, project: Path, external: bool) -> dict:
    relative = path.resolve().relative_to(project.resolve())
    parts = relative.parts
    if parts[-1] != "predictions.csv" or not parts[-2].startswith("fold_"):
        raise ValueError(f"Unexpected prediction path {relative}")
    split = parts[-3]
    feature_set = parts[-4]
    shuffle = parts[-5]
    model = parts[-6]
    fold = int(parts[-2].split("_", 1)[1])
    family = "external" if external else ("standard" if split == "leave_drug" else "strict")
    if not external and split != "leave_drug" and split not in STRICT_SPLITS:
        raise ValueError(f"Unsupported internal split {split}")
    split_base = "splits_by_feature_strict_shift" if split in STRICT_SPLITS else "splits_by_feature"
    manifest = project / "data" / "processed" / split_base / feature_set / split / f"fold_{fold}"
    return {
        "path": path,
        "relative": relative.as_posix(),
        "family": family,
        "model": model,
        "shuffle": shuffle,
        "feature_set": feature_set,
        "split": split,
        "fold": fold,
        "manifest": manifest,
    }


def group_id(meta: dict) -> str:
    return "__".join(str(meta[key]) for key in ("family", "model", "shuffle", "feature_set", "split"))


def load_prediction(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"y_true_reg", "y_pred_reg"}
    if not required.issubset(frame.columns):
        raise ValueError(f"{path} lacks {required - set(frame.columns)}")
    return frame


def classify_internal(prediction: pd.DataFrame, train: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    first, second = detect_drugs(train)
    train_drugs = (set(normalize(train[first])) | set(normalize(train[second]))) - {""}
    p_first, p_second = detect_drugs(prediction)
    a = normalize(prediction[p_first])
    b = normalize(prediction[p_second])
    first_seen = a.isin(train_drugs)
    second_seen = b.isin(train_drugs)
    seen_count = first_seen.astype(int) + second_seen.astype(int)
    category = pd.Series(
        np.select([seen_count == 1, seen_count == 0], ["one_unseen", "both_unseen"], default="both_seen"),
        index=prediction.index,
    )
    heldout = pd.Series(
        ["::".join(sorted({drug for drug, seen in ((x, sx), (y, sy)) if not seen})) for x, y, sx, sy in zip(a, b, first_seen, second_seen)],
        index=prediction.index,
    )
    return category, heldout


def internal_worker(group: list[dict], output: Path, force: bool) -> dict:
    gid = group_id(group[0])
    checkpoint = output / "checkpoints" / f"{gid}.json"
    if checkpoint.exists() and not force:
        return json.loads(checkpoint.read_text(encoding="utf-8"))
    occurrences = []
    hashes = []
    for meta in sorted(group, key=lambda row: row["fold"]):
        prediction = load_prediction(meta["path"])
        train = pd.read_csv(meta["manifest"] / "train.csv")
        test = pd.read_csv(meta["manifest"] / "test.csv")
        prediction_keys = record_keys(prediction)
        test_keys = record_keys(test)
        if len(prediction) != len(test) or stable_hash(prediction_keys) != stable_hash(test_keys):
            raise ValueError(f"Prediction/test mismatch: {meta['path']}")
        category, heldout = classify_internal(prediction, train)
        occurrences.append(
            pd.DataFrame(
                {
                    "triplet_key": prediction_keys,
                    "fold": meta["fold"],
                    "seen_category": category,
                    "heldout_unit": heldout,
                    "y_true": pd.to_numeric(prediction["y_true_reg"], errors="coerce"),
                    "y_pred": pd.to_numeric(prediction["y_pred_reg"], errors="coerce"),
                }
            )
        )
        hashes.append(stable_hash(prediction_keys))
    occurrence = pd.concat(occurrences, ignore_index=True)
    metric_rows = []
    multiplicity_rows = []
    heldout_unit_metric_rows = []
    cluster_ci_rows = []
    unique_outputs = []
    for category, subset in occurrence.groupby("seen_category"):
        if category == "both_seen":
            continue
        metric_rows.append({"estimand": "entity_anchored_occurrence", "aggregation": "none", "seen_category": category, **safe_metrics(subset["y_true"], subset["y_pred"])})
        for heldout_unit, unit_subset in subset.groupby("heldout_unit"):
            heldout_unit_metric_rows.append(
                {
                    "seen_category": category,
                    "heldout_unit": heldout_unit,
                    **safe_metrics(unit_subset["y_true"], unit_subset["y_pred"]),
                }
            )
        cluster_seed = int(hashlib.sha256(f"{gid}:{category}".encode("utf-8")).hexdigest()[:8], 16)
        cluster_ci_rows.append(
            {
                "seen_category": category,
                "cluster_unit": "heldout_drug" if category == "one_unseen" else "heldout_drug_pair",
                **cluster_bootstrap_metrics(subset, "heldout_unit", cluster_seed),
            }
        )
        grouped = subset.groupby("triplet_key", as_index=False).agg(
            y_true=("y_true", "first"),
            y_true_min=("y_true", "min"),
            y_true_max=("y_true", "max"),
            y_pred_mean=("y_pred", "mean"),
            y_pred_median=("y_pred", "median"),
            multiplicity=("fold", "size"),
            n_folds=("fold", "nunique"),
            folds=("fold", lambda values: ",".join(map(str, sorted(values)))),
            heldout_units=("heldout_unit", lambda values: ";".join(sorted(set(values)))),
        )
        if ((grouped["y_true_max"] - grouped["y_true_min"]).abs() > 1e-7).any():
            raise ValueError(f"Inconsistent y_true across folds for {gid} {category}")
        for aggregation in ("mean", "median"):
            metric_rows.append(
                {
                    "estimand": "cross_fold_triplet_ensemble",
                    "aggregation": aggregation,
                    "seen_category": category,
                    **safe_metrics(grouped["y_true"], grouped[f"y_pred_{aggregation}"]),
                }
            )
        for multiplicity, count in sorted(Counter(grouped["multiplicity"]).items()):
            multiplicity_rows.append(
                {
                    "seen_category": category,
                    "multiplicity": int(multiplicity),
                    "n_unique_triplets": int(count),
                    "n_occurrences": int(multiplicity * count),
                }
            )
        grouped.insert(1, "seen_category", category)
        unique_outputs.append(grouped.drop(columns=["y_true_min", "y_true_max"]))
    unique_table = pd.concat(unique_outputs, ignore_index=True)
    unique_file = output / "unique_predictions" / f"{gid}.csv.gz"
    atomic_csv_gz(unique_table, unique_file)
    payload = {
        "group_id": gid,
        "meta": {key: group[0][key] for key in ("family", "model", "shuffle", "feature_set", "split")},
        "n_prediction_files": len(group),
        "fold_hashes": hashes,
        "metric_rows": metric_rows,
        "multiplicity_rows": multiplicity_rows,
        "heldout_unit_metric_rows": heldout_unit_metric_rows,
        "cluster_ci_rows": cluster_ci_rows,
        "unique_prediction_file": str(unique_file),
    }
    atomic_json(payload, checkpoint)
    return payload


def source_status(keys: pd.Series, manifest: Path) -> pd.Series:
    sets = {}
    for name in ("train", "val", "test"):
        path = manifest / f"{name}.csv"
        sets[name] = set(record_keys(pd.read_csv(path))) if path.exists() else set()
    overlaps = {
        "train_val": sets["train"] & sets["val"],
        "train_test": sets["train"] & sets["test"],
        "val_test": sets["val"] & sets["test"],
    }
    nonempty = {name: len(values) for name, values in overlaps.items() if values}
    if nonempty:
        raise ValueError(f"Non-disjoint source manifests in {manifest}: {nonempty}")
    values = []
    for key in keys:
        if key in sets["test"]:
            values.append("source_test_oof")
        elif key in sets["train"]:
            values.append("source_fit_train")
        elif key in sets["val"]:
            values.append("source_validation")
        else:
            values.append("source_absent")
    return pd.Series(values, index=keys.index)


def external_worker(group: list[dict], output: Path, force: bool) -> dict:
    gid = group_id(group[0])
    checkpoint = output / "checkpoints" / f"{gid}.json"
    if checkpoint.exists() and not force:
        return json.loads(checkpoint.read_text(encoding="utf-8"))
    rows = []
    for meta in sorted(group, key=lambda row: row["fold"]):
        prediction = load_prediction(meta["path"])
        keys = record_keys(prediction)
        rows.append(
            pd.DataFrame(
                {
                    "triplet_key": keys,
                    "fold": meta["fold"],
                    "source_status": source_status(keys, meta["manifest"]),
                    "y_true_oneil": pd.to_numeric(prediction["y_true_reg"], errors="coerce"),
                    "y_pred": pd.to_numeric(prediction["y_pred_reg"], errors="coerce"),
                }
            )
        )
    all_rows = pd.concat(rows, ignore_index=True)
    metric_rows = []
    output_rows = []
    for status, subset in all_rows.groupby("source_status"):
        grouped = subset.groupby("triplet_key", as_index=False).agg(
            y_true_oneil=("y_true_oneil", "first"),
            y_true_min=("y_true_oneil", "min"),
            y_true_max=("y_true_oneil", "max"),
            y_pred_mean=("y_pred", "mean"),
            y_pred_median=("y_pred", "median"),
            multiplicity=("fold", "size"),
            folds=("fold", lambda values: ",".join(map(str, sorted(values)))),
        )
        if ((grouped["y_true_max"] - grouped["y_true_min"]).abs() > 1e-7).any():
            raise ValueError(f"Inconsistent O'Neil labels for {gid} {status}")
        for aggregation in ("mean", "median"):
            metric_rows.append(
                {
                    "source_status": status,
                    "aggregation": aggregation,
                    **safe_metrics(grouped["y_true_oneil"], grouped[f"y_pred_{aggregation}"]),
                }
            )
        grouped.insert(1, "source_status", status)
        output_rows.append(grouped.drop(columns=["y_true_min", "y_true_max"]))
    combined = pd.concat(output_rows, ignore_index=True)
    output_file = output / "external_oof_predictions" / f"{gid}.csv.gz"
    atomic_csv_gz(combined, output_file)
    payload = {
        "group_id": gid,
        "meta": {key: group[0][key] for key in ("family", "model", "shuffle", "feature_set", "split")},
        "n_prediction_files": len(group),
        "metric_rows": metric_rows,
        "source_status_counts": {str(key): int(value) for key, value in all_rows.groupby("source_status")["triplet_key"].nunique().items()},
        "external_oof_prediction_file": str(output_file),
    }
    atomic_json(payload, checkpoint)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_root", default=".")
    parser.add_argument("--mode", choices=("internal", "external"), required=True)
    parser.add_argument("--prediction_glob", action="append", required=True)
    parser.add_argument("--output_dir", default="reports/reviewer_round_v22/estimand_reanalysis")
    parser.add_argument("--workers", type=int, default=max(1, min(4, os.cpu_count() or 1)))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    project = Path(args.project_root).resolve()
    output = (project / args.output_dir / args.mode).resolve()
    output.mkdir(parents=True, exist_ok=True)
    external = args.mode == "external"
    paths = sorted({path.resolve() for pattern in args.prediction_glob for path in project.glob(pattern)})
    if not paths:
        raise SystemExit("No prediction files matched")
    metadata = [parse_prediction(path, project, external=external) for path in paths]
    groups: dict[str, list[dict]] = {}
    for meta in metadata:
        groups.setdefault(group_id(meta), []).append(meta)
    incomplete = {gid: len(group) for gid, group in groups.items() if len(group) != 10}
    if incomplete:
        raise RuntimeError(f"Every group must contain ten folds: {incomplete}")
    print(f"[INFO] mode={args.mode} files={len(paths)} groups={len(groups)} workers={args.workers}", flush=True)

    worker = external_worker if external else internal_worker
    payloads = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(worker, group, output, args.force): gid for gid, group in groups.items()}
        for index, future in enumerate(as_completed(futures), start=1):
            gid = futures[future]
            payloads.append(future.result())
            print(f"[INFO] completed={index}/{len(futures)} group={gid}", flush=True)

    metrics = []
    multiplicity = []
    heldout_unit_metrics = []
    cluster_ci = []
    for payload in payloads:
        base = payload["meta"]
        metrics.extend([{**base, **row} for row in payload["metric_rows"]])
        multiplicity.extend([{**base, **row} for row in payload.get("multiplicity_rows", [])])
        heldout_unit_metrics.extend([{**base, **row} for row in payload.get("heldout_unit_metric_rows", [])])
        cluster_ci.extend([{**base, **row} for row in payload.get("cluster_ci_rows", [])])
    pd.DataFrame(metrics).sort_values(list(payloads[0]["meta"])).to_csv(output / "metrics_long.csv", index=False)
    if multiplicity:
        pd.DataFrame(multiplicity).to_csv(output / "multiplicity_summary.csv", index=False)
    if heldout_unit_metrics:
        pd.DataFrame(heldout_unit_metrics).to_csv(output / "heldout_unit_metrics.csv", index=False)
    if cluster_ci:
        pd.DataFrame(cluster_ci).to_csv(output / "heldout_cluster_bootstrap_ci.csv", index=False)
    meta = {
        "mode": args.mode,
        "n_prediction_files": len(paths),
        "n_groups": len(groups),
        "all_groups_have_ten_folds": True,
        "interpretation": (
            "Internal entity_anchored_occurrence metrics represent a single held-out-entity deployment scenario; "
            "uncertainty is clustered by held-out drug or drug pair. cross_fold_triplet_ensemble is an explicitly "
            "secondary ensemble sensitivity analysis, not a de-duplicated single-model estimate. External "
            "source_test_oof metrics use only the source fold in which the identity-matched ALMANAC triplet was held out."
        ),
    }
    atomic_json(meta, output / "run_meta.json")
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
