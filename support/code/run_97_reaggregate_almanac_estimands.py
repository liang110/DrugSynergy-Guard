#!/usr/bin/env python3
"""Frozen v28 ALMANAC estimand reaggregation for RF and DeepDDS."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import tempfile
import unicodedata
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

VERSION = "run97_v1"
DRUG_COLUMNS = (("drug1", "drug2"), ("drug_a", "drug_b"))
CELL_COLUMNS = ("cell_line_id", "cell_line_name", "cell")


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--contract", type=Path, required=True)
    p.add_argument("--result-root", default="results_revision/partition_seed_v28")
    p.add_argument("--output-dir", default="reports/gate0_almanac_estimands")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def atomic_csv(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    os.close(fd)
    try:
        frame.to_csv(tmp, index=False)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def atomic_csv_gz(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with gzip.open(tmp, "wt", encoding="utf-8", newline="") as handle:
            frame.to_csv(handle, index=False)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def norm(value):
    return unicodedata.normalize("NFKC", str(value)).strip()


def lookup_key(value):
    return norm(value).casefold()


def detect_drugs(frame):
    for first, second in DRUG_COLUMNS:
        if first in frame and second in frame:
            return first, second
    raise ValueError(f"drug columns missing: {list(frame.columns)}")


def detect_cell(frame):
    for column in CELL_COLUMNS:
        if column in frame:
            return column
    raise ValueError(f"cell column missing: {list(frame.columns)}")


def build_canonical_map(values, kind):
    result = {}
    for raw in values:
        canonical = norm(raw)
        if not canonical or "\t" in canonical:
            raise ValueError(f"invalid {kind} identity: {raw!r}")
        key = lookup_key(canonical)
        if key in result and result[key] != canonical:
            raise ValueError(f"ambiguous {kind} identity after normalization: {result[key]!r}, {canonical!r}")
        result[key] = canonical
    return result


def map_values(series, mapping, kind):
    mapped = series.map(lambda value: mapping.get(lookup_key(value)))
    if mapped.isna().any():
        missing = sorted({str(v) for v in series[mapped.isna()].head(20)})
        raise ValueError(f"unmapped {kind} values: {missing}")
    return mapped


def canonical_keys(drug1, drug2, cell):
    low = np.where(drug1.to_numpy() <= drug2.to_numpy(), drug1, drug2)
    high = np.where(drug1.to_numpy() <= drug2.to_numpy(), drug2, drug1)
    return pd.Series([f"{a}\t{b}\t{c}" for a, b, c in zip(low, high, cell)], index=drug1.index, dtype="string")


def corr(y, p):
    if len(y) < 2 or np.var(y) <= 1e-12 or np.var(p) <= 1e-12:
        return math.nan
    return float(np.corrcoef(y, p)[0, 1])


def metrics(frame, reference_sd):
    y = pd.to_numeric(frame["y_true"], errors="coerce").to_numpy(float)
    p = pd.to_numeric(frame["y_pred"], errors="coerce").to_numpy(float)
    keep = np.isfinite(y) & np.isfinite(p)
    y, p = y[keep], p[keep]
    if not len(y):
        return {"n": 0}
    error = y - p
    result = {
        "n": int(len(y)),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "nrmse_fixed_reference": float(np.sqrt(np.mean(error ** 2)) / reference_sd),
        "pcc": corr(y, p),
        "spearman": math.nan,
    }
    if len(y) >= 2 and np.var(y) > 1e-12 and np.var(p) > 1e-12:
        result["spearman"] = float(spearmanr(y, p).statistic)
    return result


def parse_prediction(path, result_root):
    rel = path.relative_to(result_root)
    parts = rel.parts
    if parts[0:2] == ("ml", "rf"):
        return {"model": "rf", "partition_seed": int(parts[2].split("_")[-1]), "model_seed": 42, "fold": int(parts[3].split("_")[-1]), "path": path, "meta": path.parent / "split_meta.json"}
    if parts[0] == "deepdds":
        return {"model": "deepdds", "partition_seed": int(parts[1].split("_")[-1]), "model_seed": int(parts[2].split("_")[-1]), "fold": int(parts[3].split("_")[-1]), "path": path, "meta": path.parent / "split_meta.json"}
    raise ValueError(f"unsupported v28 path: {rel}")


def group_id(group):
    first = group[0]
    return f"{first['model']}__partition_{first['partition_seed']}__model_{first['model_seed']}"


def stable_assignment(grouped):
    rows = []
    for key, subset in grouped:
        ordered = subset.sort_values("fold", key=lambda s: s.astype(str).map(lambda x: x.encode("utf-8")))
        folds = ordered["fold"].astype(str).tolist()
        digest = int(hashlib.sha256(key.encode("utf-8")).hexdigest(), 16)
        selected = ordered.iloc[digest % len(ordered)]
        y_values = ordered["y_true"].to_numpy(float)
        if np.max(y_values) - np.min(y_values) > 1e-6:
            raise ValueError(f"inconsistent y_true across legal folds for {key}")
        rows.append({
            "triplet_key": key,
            "y_true": float(selected["y_true"]),
            "selected_y_pred": float(selected["y_pred"]),
            "ensemble_y_pred": float(ordered["y_pred"].mean()),
            "selected_fold": int(selected["fold"]),
            "legal_folds": ",".join(folds),
            "multiplicity": int(len(ordered)),
            "selected_focal_drug": selected["focal_drug"],
        })
    return pd.DataFrame(rows)


def drug_macro(one, reference_var, pcc_min_n, sensitivity_n):
    per_drug = []
    for drug, subset in one.groupby("focal_drug", sort=True):
        y = subset["y_true"].to_numpy(float)
        p = subset["y_pred"].to_numpy(float)
        error = y - p
        var_y = float(np.var(y, ddof=1)) if len(y) > 1 else math.nan
        var_p = float(np.var(p, ddof=1)) if len(p) > 1 else math.nan
        variance_status = "ZERO_OR_NEAR_ZERO" if not np.isfinite(var_y) or var_y <= 1e-12 else ("LOW_VARIANCE" if var_y < 0.01 * reference_var else "REGULAR_VARIANCE")
        pcc_value = corr(y, p) if len(y) >= pcc_min_n else math.nan
        pcc_status = "COMPUTABLE" if np.isfinite(pcc_value) else ("N_LT_THRESHOLD" if len(y) < pcc_min_n else "ZERO_OR_NEAR_ZERO_VARIANCE")
        per_drug.append({"focal_drug": drug, "n": len(y), "mae": np.mean(np.abs(error)), "mse": np.mean(error ** 2), "rmse": np.sqrt(np.mean(error ** 2)), "variance_y": var_y, "variance_pred": var_p, "variance_status": variance_status, "pcc": pcc_value, "pcc_status": pcc_status})
    table = pd.DataFrame(per_drug)
    macro = {
        "n_drugs": int(len(table)),
        "n_occurrences": int(table["n"].sum()),
        "mae_drug_macro": float(table["mae"].mean()),
        "rmse_equal_drug": float(np.sqrt(table["mse"].mean())),
        "mean_per_drug_rmse": float(table["rmse"].mean()),
        "n_low_variance_drugs": int((table["variance_status"] == "LOW_VARIANCE").sum()),
        "n_pcc_computable": int(table["pcc"].notna().sum()),
    }
    pcc_rows = []
    for threshold in sorted({pcc_min_n, *sensitivity_n}):
        eligible = table[(table["n"] >= threshold) & (table["variance_y"] > 1e-12) & (table["variance_pred"] > 1e-12)].copy()
        eligible["pcc_threshold"] = [corr(one.loc[one["focal_drug"] == d, "y_true"].to_numpy(float), one.loc[one["focal_drug"] == d, "y_pred"].to_numpy(float)) for d in eligible["focal_drug"]]
        finite = eligible["pcc_threshold"].dropna().to_numpy(float)
        fisher = np.arctanh(np.clip(finite, -1 + 1e-12, 1 - 1e-12)) if len(finite) else np.array([])
        pcc_rows.append({"min_n": threshold, "n_eligible_drugs": len(finite), "n_ineligible_drugs": len(table) - len(finite), "fisher_z_equal_drug_pcc": float(np.tanh(fisher.mean())) if len(fisher) else math.nan, "median_per_drug_pcc": float(np.median(finite)) if len(finite) else math.nan})
    return table, macro, pcc_rows


def resample_drugs(one, per_drug, reps, seed):
    moments = []
    for drug in per_drug["focal_drug"]:
        subset = one[one["focal_drug"] == drug]
        y, p = subset["y_true"].to_numpy(float), subset["y_pred"].to_numpy(float)
        moments.append([len(y), y.sum(), p.sum(), np.square(y).sum(), np.square(p).sum(), (y * p).sum()])
    values = np.asarray(moments, dtype=float)
    rng = np.random.default_rng(seed)
    selected = rng.integers(0, len(values), size=(reps, len(values)))
    totals = values[selected].sum(axis=1)
    cov = totals[:, 5] - totals[:, 1] * totals[:, 2] / totals[:, 0]
    vy = totals[:, 3] - totals[:, 1] ** 2 / totals[:, 0]
    vp = totals[:, 4] - totals[:, 2] ** 2 / totals[:, 0]
    pooled_pcc = cov / np.sqrt(np.maximum(vy, 0) * np.maximum(vp, 0))
    mae = per_drug["mae"].to_numpy(float)[selected].mean(axis=1)
    rmse = np.sqrt(per_drug["mse"].to_numpy(float)[selected].mean(axis=1))
    replicate = pd.DataFrame({"replicate": np.arange(reps), "mae_drug_macro": mae, "rmse_equal_drug": rmse, "pooled_pcc": pooled_pcc})
    summary = []
    for metric in ("mae_drug_macro", "rmse_equal_drug", "pooled_pcc"):
        vals = replicate[metric].replace([np.inf, -np.inf], np.nan).dropna().to_numpy(float)
        summary.append({"metric": metric, "n_replicates": len(vals), "range_low_2_5pct": np.quantile(vals, 0.025), "range_high_97_5pct": np.quantile(vals, 0.975), "interpretation": "DESCRIPTIVE_HELD_OUT_DRUG_RESAMPLING_SENSITIVITY"})
    return replicate, summary


def process_group(group, output, contract, canonical_drugs, canonical_cells, reference_sd, source_hash, force):
    gid = group_id(group)
    group_dir = output / "groups" / gid
    group_dir.mkdir(parents=True, exist_ok=True)
    input_hashes = {meta["path"].as_posix(): sha256_file(meta["path"]) for meta in sorted(group, key=lambda x: x["fold"])}
    config_hash = hashlib.sha256(json.dumps({"version": VERSION, "contract": contract, "source_hash": source_hash, "inputs": input_hashes}, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    meta_path = group_dir / "group_meta.json"
    if meta_path.exists() and (group_dir / "_SUCCESS").exists() and not force:
        previous = json.loads(meta_path.read_text(encoding="utf-8"))
        if previous.get("config_hash") != config_hash:
            raise RuntimeError(f"resume refused for {gid}: config/input hash changed")
        return previous
    occurrences = []
    for meta in sorted(group, key=lambda x: x["fold"]):
        split_meta = json.loads(meta["meta"].read_text(encoding="utf-8"))
        if split_meta.get("samples_sha256") != source_hash or split_meta.get("self_pair_policy") != "exclude" or split_meta.get("split_name") != "leave_drug":
            raise ValueError(f"split metadata contract violation: {meta['meta']}")
        frame = pd.read_csv(meta["path"])
        d1_col, d2_col = detect_drugs(frame)
        cell_col = detect_cell(frame)
        d1 = map_values(frame[d1_col], canonical_drugs, "drug")
        d2 = map_values(frame[d2_col], canonical_drugs, "drug")
        cells = map_values(frame[cell_col], canonical_cells, "cell")
        if (d1 == d2).any():
            raise ValueError(f"self-pair found in corrected predictions: {meta['path']}")
        heldout = {canonical_drugs[lookup_key(value)] for value in split_meta["heldout_drugs"]}
        h1, h2 = d1.isin(heldout), d2.isin(heldout)
        count = h1.astype(int) + h2.astype(int)
        if (~count.isin([1, 2])).any():
            raise ValueError(f"test rows without held-out drug: {meta['path']}")
        category = np.where(count == 1, "one_unseen", "both_unseen")
        focal = [a if xa and not xb else b if xb and not xa else "" for a, b, xa, xb in zip(d1, d2, h1, h2)]
        occurrence = pd.DataFrame({"triplet_key": canonical_keys(d1, d2, cells), "fold": meta["fold"], "seen_category": category, "focal_drug": focal, "y_true": pd.to_numeric(frame["y_true_reg"], errors="raise"), "y_pred": pd.to_numeric(frame["y_pred_reg"], errors="raise")})
        observed = occurrence["seen_category"].value_counts()
        if int(observed.get("one_unseen", 0)) != int(split_meta["n_one_unseen_occurrences"]) or int(observed.get("both_unseen", 0)) != int(split_meta["n_both_unseen_occurrences"]):
            raise ValueError(f"stratum count mismatch: {meta['path']}")
        occurrences.append(occurrence)
    all_occurrence = pd.concat(occurrences, ignore_index=True)
    one = all_occurrence[all_occurrence["seen_category"] == "one_unseen"].copy()
    both = all_occurrence[all_occurrence["seen_category"] == "both_unseen"].copy()
    assignment = stable_assignment(one.groupby("triplet_key", sort=True))
    single = assignment[["y_true", "selected_y_pred"]].rename(columns={"selected_y_pred": "y_pred"})
    ensemble = assignment[["y_true", "ensemble_y_pred"]].rename(columns={"ensemble_y_pred": "y_pred"})
    both_unique = both.sort_values(["triplet_key", "fold"]).drop_duplicates("triplet_key")
    if len(both_unique) != len(both):
        raise ValueError(f"both-unseen multiplicity is not one for {gid}")
    metric_rows = []
    for estimand, stratum, frame in (
        ("entity_anchored_occurrence", "one_unseen", one),
        ("unique_single_assignment", "one_unseen", single),
        ("cross_fold_arithmetic_mean_ensemble", "one_unseen", ensemble),
        ("unique_triplet", "both_unseen", both_unique),
    ):
        metric_rows.append({"estimand": estimand, "seen_category": stratum, **metrics(frame, reference_sd)})
    reference_var = reference_sd ** 2
    per_drug, macro, pcc_rows = drug_macro(one, reference_var, contract["drug_macro"]["per_drug_pcc_min_n"], contract["run97_estimand_details"]["pcc_sample_size_sensitivity"])
    reps = int(contract["resampling"]["replicates"])
    seed = int(hashlib.sha256(f"{contract['resampling']['seed']}:{gid}".encode()).hexdigest()[:8], 16)
    replicate, resampling_summary = resample_drugs(one, per_drug, reps, seed)
    fold_rows = [{"fold": int(fold), **metrics(subset, reference_sd)} for fold, subset in both.groupby("fold", sort=True)]
    multiplicity = assignment["multiplicity"].value_counts().sort_index().rename_axis("multiplicity").reset_index(name="n_unique_triplets")
    atomic_csv(pd.DataFrame(metric_rows), group_dir / "metrics.csv")
    atomic_csv(per_drug, group_dir / "per_drug_metrics.csv")
    atomic_csv(pd.DataFrame([macro]), group_dir / "drug_macro_summary.csv")
    atomic_csv(pd.DataFrame(pcc_rows), group_dir / "pcc_sensitivity.csv")
    atomic_csv(pd.DataFrame(fold_rows), group_dir / "both_unseen_per_fold.csv")
    atomic_csv(multiplicity, group_dir / "multiplicity_summary.csv")
    atomic_csv(pd.DataFrame(resampling_summary), group_dir / "resampling_summary.csv")
    atomic_csv_gz(replicate, group_dir / "resampling_replicates.csv.gz")
    atomic_csv_gz(assignment, group_dir / "single_assignment_manifest.csv.gz")
    result = {
        "group_id": gid,
        "model": group[0]["model"],
        "partition_seed": group[0]["partition_seed"],
        "model_seed": group[0]["model_seed"],
        "n_prediction_files": len(group),
        "source_sha256": source_hash,
        "input_sha256": input_hashes,
        "config_hash": config_hash,
        "reference_sd": reference_sd,
        "metrics": metric_rows,
        "drug_macro": macro,
        "pcc_sensitivity": pcc_rows,
        "both_unseen_per_fold": fold_rows,
        "resampling_summary": resampling_summary,
        "multiplicity": multiplicity.to_dict("records"),
    }
    atomic_text(meta_path, json.dumps(result, indent=2, sort_keys=True) + "\n")
    atomic_text(group_dir / "_SUCCESS", "success\n")
    return result


def main():
    ns = cli()
    project = ns.project_root.resolve()
    result_root = (project / ns.result_root).resolve()
    output = (project / ns.output_dir).resolve()
    contract_path = ns.contract.resolve()
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    if contract.get("status") != "FROZEN_WITH_PRE_REANALYSIS_AMENDMENT_A001":
        raise ValueError("run_97 requires the A001 pre-reanalysis contract")
    paths = sorted(result_root.glob("ml/rf/partition_seed_*/fold_*/predictions.csv")) + sorted(result_root.glob("deepdds/partition_seed_*/model_seed_*/fold_*/predictions.csv"))
    metadata = [parse_prediction(path, result_root) for path in paths]
    groups = {}
    for meta in metadata:
        groups.setdefault((meta["model"], meta["partition_seed"], meta["model_seed"]), []).append(meta)
    if not groups or any(len(group) != 10 for group in groups.values()):
        raise RuntimeError(f"every v28 group must contain ten folds: { {str(k): len(v) for k, v in groups.items()} }")
    first_meta = json.loads(metadata[0]["meta"].read_text(encoding="utf-8"))
    source = Path(first_meta["samples"])
    source_hash = sha256_file(source)
    if source_hash != first_meta["samples_sha256"]:
        raise ValueError("source sample hash mismatch")
    source_frame = pd.read_csv(source)
    d1_col, d2_col = detect_drugs(source_frame)
    cell_col = detect_cell(source_frame)
    canonical_drugs = build_canonical_map(pd.concat([source_frame[d1_col], source_frame[d2_col]], ignore_index=True).dropna().unique(), "drug")
    canonical_cells = build_canonical_map(source_frame[cell_col].dropna().unique(), "cell")
    source_d1 = map_values(source_frame[d1_col], canonical_drugs, "drug")
    source_d2 = map_values(source_frame[d2_col], canonical_drugs, "drug")
    eligible = source_frame[source_d1 != source_d2].copy()
    reference_sd = float(pd.to_numeric(eligible["synergy_score"], errors="raise").std(ddof=contract["run97_estimand_details"]["reference_sd_ddof"]))
    if not np.isfinite(reference_sd) or reference_sd <= 0:
        raise ValueError("invalid frozen reference SD")
    output.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] groups={len(groups)} files={len(paths)} workers={ns.workers} source_sha256={source_hash}", flush=True)
    payloads = []
    with ProcessPoolExecutor(max_workers=ns.workers) as pool:
        futures = {pool.submit(process_group, group, output, contract, canonical_drugs, canonical_cells, reference_sd, source_hash, ns.force): key for key, group in groups.items()}
        for index, future in enumerate(as_completed(futures), 1):
            payloads.append(future.result())
            print(f"[INFO] completed={index}/{len(futures)} group={futures[future]}", flush=True)
    bases = [{"group_id": p["group_id"], "model": p["model"], "partition_seed": p["partition_seed"], "model_seed": p["model_seed"]} for p in payloads]
    metric_rows, macro_rows, pcc_rows, fold_rows, resample_rows, multiplicity_rows = [], [], [], [], [], []
    for base, payload in zip(bases, payloads):
        metric_rows.extend([{**base, **row} for row in payload["metrics"]])
        macro_rows.append({**base, **payload["drug_macro"]})
        pcc_rows.extend([{**base, **row} for row in payload["pcc_sensitivity"]])
        fold_rows.extend([{**base, **row} for row in payload["both_unseen_per_fold"]])
        resample_rows.extend([{**base, **row} for row in payload["resampling_summary"]])
        multiplicity_rows.extend([{**base, **row} for row in payload["multiplicity"]])
    atomic_csv(pd.DataFrame(metric_rows).sort_values(["model", "partition_seed", "model_seed", "seen_category", "estimand"]), output / "metrics_long.csv")
    atomic_csv(pd.DataFrame(macro_rows).sort_values(["model", "partition_seed", "model_seed"]), output / "drug_macro_summary.csv")
    atomic_csv(pd.DataFrame(pcc_rows).sort_values(["model", "partition_seed", "model_seed", "min_n"]), output / "pcc_sensitivity_summary.csv")
    atomic_csv(pd.DataFrame(fold_rows).sort_values(["model", "partition_seed", "model_seed", "fold"]), output / "both_unseen_per_fold_metrics.csv")
    atomic_csv(pd.DataFrame(resample_rows).sort_values(["model", "partition_seed", "model_seed", "metric"]), output / "resampling_sensitivity_summary.csv")
    atomic_csv(pd.DataFrame(multiplicity_rows).sort_values(["model", "partition_seed", "model_seed", "multiplicity"]), output / "multiplicity_summary.csv")
    run_meta = {
        "version": VERSION,
        "contract_sha256": sha256_file(contract_path),
        "source_sha256": source_hash,
        "reference_sd": reference_sd,
        "reference_sd_ddof": contract["run97_estimand_details"]["reference_sd_ddof"],
        "n_groups": len(groups),
        "n_prediction_files": len(paths),
        "models": sorted({p["model"] for p in payloads}),
        "performance_interpretation": "DESIGN_CONDITIONAL_DESCRIPTIVE_REANALYSIS",
        "one_vs_both_inferential_comparison": False,
        "resampling_interpretation": "DESCRIPTIVE_SENSITIVITY_NOT_SUPERPOPULATION_CI",
    }
    atomic_text(output / "run_meta.json", json.dumps(run_meta, indent=2, sort_keys=True) + "\n")
    atomic_text(output / "_SUCCESS", "success\n")
    print(json.dumps(run_meta, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
