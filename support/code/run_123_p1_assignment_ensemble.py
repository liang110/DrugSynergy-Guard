#!/usr/bin/env python3
"""P1 A2/A5/A6: component exposure, assignment distribution and contrasts.

This script never fits a model. Each array task processes one existing run97
group. The alternative component prediction is recovered exactly because the
frozen one-task-label-unseen manifest contains exactly two legal components.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import tempfile
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd


VERSION = "1.0.0"
REQUIRED = {
    "triplet_key",
    "y_true",
    "selected_y_pred",
    "ensemble_y_pred",
    "selected_fold",
    "legal_folds",
    "multiplicity",
    "selected_focal_drug",
}


def cli() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--group-index", type=int)
    parser.add_argument("--replicates", type=int, default=1000)
    parser.add_argument("--master-seed", type=int, default=20260806)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False, suffix=".tmp"
    ) as handle:
        handle.write(text)
        temporary = Path(handle.name)
    temporary.replace(path)


def atomic_json(payload: dict, path: Path) -> None:
    atomic_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", path)


def atomic_csv(
    frame: pd.DataFrame,
    path: Path,
    *,
    gzip_output: bool = False,
    sep: str = ",",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = ".csv.gz.tmp" if gzip_output else ".csv.tmp"
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False, suffix=suffix) as raw:
        temporary = Path(raw.name)
    try:
        if gzip_output:
            with gzip.open(temporary, "wt", encoding="utf-8", newline="") as handle:
                frame.to_csv(handle, index=False, sep=sep)
        else:
            frame.to_csv(temporary, index=False, encoding="utf-8", sep=sep)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def norm(value: object) -> str:
    return unicodedata.normalize("NFKC", str(value)).strip()


def canonical_map(values: pd.Series) -> dict[str, str]:
    result: dict[str, str] = {}
    for raw in values.dropna().astype(str):
        value = norm(raw)
        key = value.casefold()
        if key in result and result[key] != value:
            raise ValueError(f"ambiguous canonical identity: {result[key]!r}, {value!r}")
        result[key] = value
    return result


def map_identity(series: pd.Series, mapping: dict[str, str]) -> pd.Series:
    mapped = series.map(lambda value: mapping.get(norm(value).casefold()))
    if mapped.isna().any():
        raise ValueError(f"unmapped identities: {series[mapped.isna()].head().tolist()}")
    return mapped


def metric_values(y: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    error = prediction - y
    pcc = math.nan
    if len(y) >= 2 and np.var(y) > 1e-12 and np.var(prediction) > 1e-12:
        pcc = float(np.corrcoef(y, prediction)[0, 1])
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "pcc": pcc,
    }


def seed_for(master_seed: int, group_id: str, replicate: int) -> int:
    payload = f"{master_seed}\t{group_id}\t{replicate}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big", signed=False)


def discover_groups(root: Path) -> list[Path]:
    groups = sorted((root / "reports/gate0_almanac_estimands/groups").glob("*"))
    groups = [path for path in groups if (path / "single_assignment_manifest.csv.gz").is_file()]
    if len(groups) != 12:
        raise RuntimeError(f"expected 12 run97 groups, found {len(groups)}")
    return groups


def parse_group(group_id: str) -> tuple[str, int, int]:
    parts = group_id.split("__")
    if len(parts) != 3:
        raise ValueError(group_id)
    return parts[0], int(parts[1].split("_")[-1]), int(parts[2].split("_")[-1])


def component_predictions(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    selected = frame["selected_y_pred"].to_numpy(float)
    ensemble = frame["ensemble_y_pred"].to_numpy(float)
    alternate = 2.0 * ensemble - selected
    reconstruction_error = np.max(np.abs((selected + alternate) / 2.0 - ensemble))
    if reconstruction_error > 1e-10:
        raise RuntimeError(f"component reconstruction error {reconstruction_error}")

    legal = frame["legal_folds"].astype(str).str.split(",", expand=True)
    if legal.shape[1] != 2 or not (frame["multiplicity"].astype(int) == 2).all():
        raise RuntimeError("A5 requires exactly two legal components per triplet")
    fold_a = legal[0].astype(int).to_numpy()
    fold_b = legal[1].astype(int).to_numpy()
    low_fold = np.minimum(fold_a, fold_b)
    selected_fold = frame["selected_fold"].astype(int).to_numpy()
    selected_is_low = selected_fold == low_fold
    low = np.where(selected_is_low, selected, alternate)
    high = np.where(selected_is_low, alternate, selected)
    return low, high, alternate


def reconstruct_component_exposure(
    root: Path, frame: pd.DataFrame, partition_seed: int, output: Path
) -> tuple[pd.DataFrame, dict]:
    meta_paths = [
        root
        / f"results_revision/partition_seed_v28/ml/rf/partition_seed_{partition_seed}/fold_{fold}/split_meta.json"
        for fold in range(10)
    ]
    metadata = [json.loads(path.read_text(encoding="utf-8")) for path in meta_paths]
    source_path = Path(metadata[0]["samples"])
    if sha256(source_path) != metadata[0]["samples_sha256"]:
        raise RuntimeError("split source hash mismatch")
    source = pd.read_csv(source_path)
    required = {"drug_a", "drug_b", "cell_line_id", "synergy_score"}
    if not required.issubset(source.columns):
        raise ValueError(f"source missing {sorted(required - set(source.columns))}")
    drug_mapping = canonical_map(pd.concat([source["drug_a"], source["drug_b"]], ignore_index=True))
    cell_mapping = canonical_map(source["cell_line_id"])
    source["drug_a"] = map_identity(source["drug_a"], drug_mapping)
    source["drug_b"] = map_identity(source["drug_b"], drug_mapping)
    source["cell"] = map_identity(source["cell_line_id"], cell_mapping)
    source = source.loc[source["drug_a"] != source["drug_b"]].reset_index(drop=True)

    split = frame["triplet_key"].astype(str).str.split("\t", expand=True)
    if split.shape[1] != 3:
        raise RuntimeError("invalid canonical triplet key")
    target = pd.DataFrame(
        {
            "triplet_key": frame["triplet_key"].astype(str),
            "drug_a": split[0],
            "drug_b": split[1],
            "cell": split[2],
            "legal_folds": frame["legal_folds"].astype(str),
        }
    )
    legal_lists = target["legal_folds"].str.split(",").map(lambda xs: {int(item) for item in xs})

    component_parts: list[pd.DataFrame] = []
    reconstruction_rows: list[dict] = []
    for fold, meta in enumerate(metadata):
        if meta["partition_seed"] != partition_seed or meta["fold"] != fold:
            raise RuntimeError("split metadata identity mismatch")
        heldout = {drug_mapping[norm(item).casefold()] for item in meta["heldout_drugs"]}
        test_mask = source["drug_a"].isin(heldout) | source["drug_b"].isin(heldout)
        train_full = source.loc[~test_mask].copy()
        train_full = train_full.sample(frac=1.0, random_state=partition_seed + fold).reset_index(drop=True)
        n_val = max(1, int(round(len(train_full) * float(meta["val_frac"]))))
        train = train_full.iloc[n_val:].copy()
        if len(train) != int(meta["n_train"]) or n_val != int(meta["n_val"]):
            raise RuntimeError(f"fold {fold}: reconstructed train/validation counts differ")
        if (set(train["drug_a"]) | set(train["drug_b"])) & heldout:
            raise RuntimeError(f"fold {fold}: held-out drug in reconstructed fit rows")

        train_drugs = set(train["drug_a"]) | set(train["drug_b"])
        train_pairs = {
            tuple(sorted((a, b))) for a, b in zip(train["drug_a"], train["drug_b"])
        }
        train_cells = set(train["cell"])
        train_triplets = {
            (min(a, b), max(a, b), c)
            for a, b, c in zip(train["drug_a"], train["drug_b"], train["cell"])
        }

        mask = legal_lists.map(lambda values: fold in values).to_numpy()
        subset = target.loc[mask, ["triplet_key", "drug_a", "drug_b", "cell"]].copy()
        a_seen = subset["drug_a"].isin(train_drugs).to_numpy()
        b_seen = subset["drug_b"].isin(train_drugs).to_numpy()
        pair_seen = np.fromiter(
            (tuple(sorted((a, b))) in train_pairs for a, b in zip(subset["drug_a"], subset["drug_b"])),
            dtype=bool,
            count=len(subset),
        )
        cell_seen = subset["cell"].isin(train_cells).to_numpy()
        triplet_seen = np.fromiter(
            (
                (min(a, b), max(a, b), c) in train_triplets
                for a, b, c in zip(subset["drug_a"], subset["drug_b"], subset["cell"])
            ),
            dtype=bool,
            count=len(subset),
        )
        if not np.all(a_seen ^ b_seen):
            raise RuntimeError(f"fold {fold}: component is not exactly one-task-label-unseen")
        subset.insert(1, "component_fold", fold)
        subset["drug_a_seen"] = a_seen
        subset["drug_b_seen"] = b_seen
        subset["pair_seen"] = pair_seen
        subset["cell_seen"] = cell_seen
        subset["triplet_seen"] = triplet_seen
        component_parts.append(subset)
        reconstruction_rows.append(
            {
                "fold": fold,
                "n_train": len(train),
                "n_validation": n_val,
                "n_targets_as_legal_component": len(subset),
                "split_meta_sha256": sha256(meta_paths[fold]),
            }
        )

    components = pd.concat(component_parts, ignore_index=True)
    if len(components) != 2 * len(target):
        raise RuntimeError("component exposure rows do not equal two per target")
    raw_path = output / "ensemble_component_exposure.tsv.gz"
    with tempfile.NamedTemporaryFile("wb", dir=output, delete=False, suffix=".tmp") as raw:
        temporary = Path(raw.name)
    try:
        with gzip.open(temporary, "wt", encoding="utf-8", newline="") as handle:
            components.to_csv(handle, sep="\t", index=False)
        temporary.replace(raw_path)
    finally:
        if temporary.exists():
            temporary.unlink()

    summary_rows: list[dict] = []
    for feature in ["drug_a", "drug_b", "pair", "cell", "triplet"]:
        counts = components.groupby("triplet_key")[f"{feature}_seen"].sum().astype(int)
        distribution = counts.value_counts().sort_index()
        for n_seen, n_triplets in distribution.items():
            summary_rows.append(
                {
                    "exposure_feature": feature,
                    "n_components_seen": int(n_seen),
                    "n_triplets": int(n_triplets),
                    "fraction_triplets": float(n_triplets / len(target)),
                    "union_seen": bool(n_seen > 0),
                    "intersection_seen": bool(n_seen == 2),
                }
            )
    summary = pd.DataFrame(summary_rows)
    reconstruction = {
        "provenance_status": "RECONSTRUCTED_FROM_HASHED_SOURCE_AND_SPLIT_METADATA",
        "retained_runtime_train_manifest": False,
        "source": str(source_path),
        "source_sha256": sha256(source_path),
        "folds": reconstruction_rows,
        "n_target_triplets": int(len(target)),
        "n_component_rows": int(len(components)),
        "component_table_sha256": sha256(raw_path),
    }
    return summary, reconstruction


def process_group(args: argparse.Namespace, group_path: Path) -> None:
    group_id = group_path.name
    model, partition_seed, model_seed = parse_group(group_id)
    output = args.output_dir.resolve() / "groups" / group_id
    output.mkdir(parents=True, exist_ok=True)
    source_path = group_path / "single_assignment_manifest.csv.gz"
    metrics_path = group_path / "metrics.csv"
    frame = pd.read_csv(source_path)
    if not REQUIRED.issubset(frame.columns):
        raise ValueError(f"{group_id}: missing columns {sorted(REQUIRED - set(frame.columns))}")
    if frame["triplet_key"].nunique() != len(frame):
        raise RuntimeError(f"{group_id}: triplet keys are not unique")
    y = frame["y_true"].to_numpy(float)
    selected = frame["selected_y_pred"].to_numpy(float)
    ensemble = frame["ensemble_y_pred"].to_numpy(float)
    low, high, alternate = component_predictions(frame)

    metrics_source = pd.read_csv(metrics_path)
    one = metrics_source.loc[metrics_source["seen_category"] == "one_unseen"].copy()
    occurrence_row = one.loc[one["estimand"] == "entity_anchored_occurrence"].iloc[0]
    run97_single = one.loc[one["estimand"] == "unique_single_assignment"].iloc[0]
    run97_ensemble = one.loc[
        one["estimand"] == "cross_fold_arithmetic_mean_ensemble"
    ].iloc[0]

    policies = {
        "frozen_sha256": selected,
        "lowest_legal_fold": low,
        "highest_legal_fold": high,
        "arithmetic_mean_ensemble": ensemble,
    }
    anchor_rows = []
    for policy, prediction in policies.items():
        values = metric_values(y, prediction)
        anchor_rows.append({"group_id": group_id, "model": model, "partition_seed": partition_seed, "model_seed": model_seed, "policy": policy, "n": len(y), **values})
    anchors = pd.DataFrame(anchor_rows)
    for metric in ("mae", "rmse", "pcc"):
        observed_single = float(anchors.loc[anchors["policy"] == "frozen_sha256", metric].iloc[0])
        observed_ensemble = float(anchors.loc[anchors["policy"] == "arithmetic_mean_ensemble", metric].iloc[0])
        if not np.isclose(observed_single, float(run97_single[metric]), atol=1e-10, rtol=1e-10):
            raise RuntimeError(f"{group_id}: frozen single {metric} does not reproduce run97")
        if not np.isclose(observed_ensemble, float(run97_ensemble[metric]), atol=1e-10, rtol=1e-10):
            raise RuntimeError(f"{group_id}: ensemble {metric} does not reproduce run97")
    atomic_csv(anchors, output / "assignment_policy_anchor_metrics.csv")

    replicate_path = output / "assignment_distribution_replicates.csv.gz"
    if replicate_path.exists():
        replicates = pd.read_csv(replicate_path)
        if set(replicates.columns) != {"replicate", "seed", "mae", "rmse", "pcc"}:
            raise RuntimeError(f"{group_id}: invalid checkpoint schema")
    else:
        replicates = pd.DataFrame(columns=["replicate", "seed", "mae", "rmse", "pcc"])
    completed = set(replicates["replicate"].astype(int).tolist()) if len(replicates) else set()
    pending_rows: list[dict] = []
    for replicate in range(args.replicates):
        if replicate in completed:
            continue
        seed = seed_for(args.master_seed, group_id, replicate)
        rng = np.random.default_rng(seed)
        choose_high = rng.integers(0, 2, size=len(y), dtype=np.int8).astype(bool)
        prediction = np.where(choose_high, high, low)
        pending_rows.append({"replicate": replicate, "seed": seed, **metric_values(y, prediction)})
        if len(pending_rows) >= args.checkpoint_every:
            replicates = pd.concat([replicates, pd.DataFrame(pending_rows)], ignore_index=True)
            replicates = replicates.drop_duplicates("replicate").sort_values("replicate")
            atomic_csv(replicates, replicate_path, gzip_output=True)
            pending_rows.clear()
            print(f"[{group_id}] checkpoint {len(replicates)}/{args.replicates}", flush=True)
    if pending_rows:
        replicates = pd.concat([replicates, pd.DataFrame(pending_rows)], ignore_index=True)
    replicates = replicates.drop_duplicates("replicate").sort_values("replicate")
    if len(replicates) != args.replicates:
        raise RuntimeError(f"{group_id}: incomplete assignment replicates")
    atomic_csv(replicates, replicate_path, gzip_output=True)

    summary_rows = []
    quantiles = [0.0, 0.025, 0.25, 0.5, 0.75, 0.975, 1.0]
    for metric in ("mae", "rmse", "pcc"):
        values = replicates[metric].to_numpy(float)
        row = {
            "group_id": group_id,
            "model": model,
            "partition_seed": partition_seed,
            "model_seed": model_seed,
            "metric": metric,
            "n_replicates": len(values),
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)),
        }
        row.update({f"q_{str(q).replace('.', '_')}": float(np.quantile(values, q)) for q in quantiles})
        for anchor in ("frozen_sha256", "lowest_legal_fold", "highest_legal_fold"):
            value = float(anchors.loc[anchors["policy"] == anchor, metric].iloc[0])
            row[f"{anchor}_value"] = value
            row[f"{anchor}_empirical_cdf"] = float(np.mean(values <= value))
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    atomic_csv(summary, output / "assignment_distribution_summary.csv")

    disagreement = pd.DataFrame(
        {
            "triplet_key": frame["triplet_key"].astype(str),
            "absolute_component_difference": np.abs(high - low),
            "signed_high_minus_low": high - low,
        }
    )
    disagreement_path = output / "component_prediction_disagreement.csv.gz"
    atomic_csv(disagreement, disagreement_path, gzip_output=True)
    disagreement_summary = pd.DataFrame(
        [
            {
                "group_id": group_id,
                "n": len(disagreement),
                "mean_abs_difference": float(disagreement["absolute_component_difference"].mean()),
                "median_abs_difference": float(disagreement["absolute_component_difference"].median()),
                "q25_abs_difference": float(disagreement["absolute_component_difference"].quantile(0.25)),
                "q75_abs_difference": float(disagreement["absolute_component_difference"].quantile(0.75)),
                "q95_abs_difference": float(disagreement["absolute_component_difference"].quantile(0.95)),
                "max_abs_difference": float(disagreement["absolute_component_difference"].max()),
            }
        ]
    )
    atomic_csv(disagreement_summary, output / "component_prediction_disagreement_summary.csv")

    contrast_rows: list[dict] = []
    for policy in ("frozen_sha256", "lowest_legal_fold", "highest_legal_fold"):
        anchor = anchors.loc[anchors["policy"] == policy].iloc[0]
        ensemble_anchor = anchors.loc[anchors["policy"] == "arithmetic_mean_ensemble"].iloc[0]
        for metric in ("mae", "rmse", "pcc"):
            occurrence_value = float(occurrence_row[metric])
            single_value = float(anchor[metric])
            ensemble_value = float(ensemble_anchor[metric])
            contrast_rows.append(
                {
                    "group_id": group_id,
                    "model": model,
                    "partition_seed": partition_seed,
                    "model_seed": model_seed,
                    "assignment_policy": policy,
                    "metric": metric,
                    "occurrence_value": occurrence_value,
                    "single_assignment_value": single_value,
                    "ensemble_value": ensemble_value,
                    "delta_occurrence_to_single": single_value - occurrence_value,
                    "delta_single_to_ensemble": ensemble_value - single_value,
                    "delta_total": ensemble_value - occurrence_value,
                    "telescoping_error": (ensemble_value - occurrence_value) - ((single_value - occurrence_value) + (ensemble_value - single_value)),
                    "interpretation": "PATH_DEPENDENT_SEQUENTIAL_METRIC_CONTRAST",
                }
            )
    contrasts = pd.DataFrame(contrast_rows)
    if contrasts["telescoping_error"].abs().max() > 1e-12:
        raise RuntimeError(f"{group_id}: sequential contrast identity failed")
    atomic_csv(contrasts, output / "sequential_estimand_contrasts.csv")

    exposure_summary, exposure_meta = reconstruct_component_exposure(
        args.project_root.resolve(), frame, partition_seed, output
    )
    exposure_summary.insert(0, "group_id", group_id)
    exposure_summary.insert(1, "model", model)
    exposure_summary.insert(2, "partition_seed", partition_seed)
    exposure_summary.insert(3, "model_seed", model_seed)
    atomic_csv(exposure_summary, output / "ensemble_exposure_summary.csv")
    atomic_json(exposure_meta, output / "ensemble_exposure_validation.json")

    meta = {
        "status": "complete_verified",
        "version": VERSION,
        "group_id": group_id,
        "model": model,
        "partition_seed": partition_seed,
        "model_seed": model_seed,
        "replicates": args.replicates,
        "master_seed": args.master_seed,
        "assignment_interpretation": "finite algorithmic sensitivity; not a confidence distribution",
        "contrast_interpretation": "path-dependent sequential metric contrasts; not causal decomposition",
        "input_sha256": {"assignment_manifest": sha256(source_path), "metrics": sha256(metrics_path)},
        "output_sha256": {
            path.name: sha256(path)
            for path in sorted(output.iterdir())
            if path.is_file() and path.name not in {"run_meta.json", "_SUCCESS"}
        },
    }
    atomic_json(meta, output / "run_meta.json")
    atomic_text("complete_verified\n", output / "_SUCCESS")
    print(json.dumps({"status": "complete_verified", "group_id": group_id}, indent=2), flush=True)


def summarize(args: argparse.Namespace, groups: list[Path]) -> None:
    output = args.output_dir.resolve()
    expected = [output / "groups" / group.name for group in groups]
    if any(not (path / "_SUCCESS").is_file() for path in expected):
        missing = [path.name for path in expected if not (path / "_SUCCESS").is_file()]
        raise RuntimeError(f"group outputs incomplete: {missing}")
    sources = {
        "assignment_distribution_summary.csv": [],
        "assignment_policy_anchor_metrics.csv": [],
        "component_prediction_disagreement_summary.csv": [],
        "sequential_estimand_contrasts.csv": [],
        "ensemble_exposure_summary.csv": [],
    }
    for group_dir in expected:
        for name in sources:
            sources[name].append(pd.read_csv(group_dir / name))
    for name, frames in sources.items():
        atomic_csv(pd.concat(frames, ignore_index=True), output / name)

    exposure = pd.read_csv(output / "ensemble_exposure_summary.csv")
    exposure_keys = ["partition_seed", "exposure_feature", "n_components_seen"]
    exposure_values = [
        "n_triplets",
        "fraction_triplets",
        "union_seen",
        "intersection_seen",
    ]
    consistency = exposure.groupby(exposure_keys)[exposure_values].nunique(dropna=False)
    if (consistency > 1).any().any():
        raise RuntimeError("component exposure differs across model outputs sharing a split")
    partition_exposure = (
        exposure.groupby(exposure_keys, as_index=False)
        .agg(
            n_triplets=("n_triplets", "first"),
            fraction_triplets=("fraction_triplets", "first"),
            union_seen=("union_seen", "first"),
            intersection_seen=("intersection_seen", "first"),
            n_group_outputs=("group_id", "nunique"),
            n_model_implementations=("model", "nunique"),
            n_model_seeds=("model_seed", "nunique"),
        )
    )
    partition_exposure["provenance_status"] = (
        "RECONSTRUCTED_FROM_HASHED_SOURCE_AND_SPLIT_METADATA"
    )
    atomic_csv(
        partition_exposure,
        output / "ensemble_exposure_partition_summary.csv",
    )
    contrast = pd.read_csv(output / "sequential_estimand_contrasts.csv")
    main = contrast.loc[
        (contrast["model_seed"] == 42) & (contrast["assignment_policy"] == "frozen_sha256")
    ]
    partition_summary = (
        main.groupby(["model", "metric"], as_index=False)
        .agg(
            n_partition_seeds=("partition_seed", "nunique"),
            occurrence_mean=("occurrence_value", "mean"),
            single_mean=("single_assignment_value", "mean"),
            ensemble_mean=("ensemble_value", "mean"),
            delta_occurrence_to_single_mean=("delta_occurrence_to_single", "mean"),
            delta_single_to_ensemble_mean=("delta_single_to_ensemble", "mean"),
            delta_total_mean=("delta_total", "mean"),
        )
    )
    atomic_csv(partition_summary, output / "sequential_estimand_partition_summary.csv")

    manifest_rows = []
    for group_dir in expected:
        meta_path = group_dir / "run_meta.json"
        manifest_rows.append(
            {
                "group_id": group_dir.name,
                "run_meta_sha256": sha256(meta_path),
                "status": json.loads(meta_path.read_text(encoding="utf-8"))["status"],
            }
        )
    atomic_csv(
        pd.DataFrame(manifest_rows),
        output / "group_output_manifest.tsv",
        gzip_output=False,
        sep="\t",
    )
    report = f"""# P1 assignment and ensemble analysis

- Groups: {len(expected)}
- Seeded random contract-eligible component assignments per group: {args.replicates}
- Assignment role: finite algorithmic sensitivity, not a confidence distribution.
- Component exposure provenance: reconstructed from the hashed ALMANAC source and frozen split metadata; runtime train CSVs were not retained.
- Sequential contrasts are path-dependent metric contrasts and are not causal components.

The main manuscript may use one anchor implementation. The second implementation remains a replication analysis.
"""
    atomic_text(report, output / "p1_assignment_ensemble_report.md")
    atomic_json(
        {
            "status": "complete_verified",
            "version": VERSION,
            "n_groups": len(expected),
            "replicates_per_group": args.replicates,
            "output_sha256": {
                path.name: sha256(path)
                for path in sorted(output.iterdir())
                if path.is_file() and path.name not in {"summary_meta.json", "_SUCCESS"}
            },
        },
        output / "summary_meta.json",
    )
    atomic_text("complete_verified\n", output / "_SUCCESS")


def main() -> None:
    args = cli()
    if args.replicates < 100 or args.checkpoint_every < 1:
        raise ValueError("replicates must be >=100 and checkpoint-every >=1")
    root = args.project_root.resolve()
    groups = discover_groups(root)
    if args.dry_run:
        print(json.dumps({"status": "dry_run_ok", "groups": [path.name for path in groups]}, indent=2))
        return
    if args.summarize:
        summarize(args, groups)
        return
    if args.group_index is None or args.group_index not in range(len(groups)):
        raise ValueError(f"group-index must be in 0..{len(groups)-1}")
    process_group(args, groups[args.group_index])


if __name__ == "__main__":
    main()
