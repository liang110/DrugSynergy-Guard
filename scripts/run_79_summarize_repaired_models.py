#!/usr/bin/env python
"""Summarize the repaired-cohort three-arm model evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.run_71_reanalyze_estimands import cluster_bootstrap_metrics, record_keys, safe_metrics

EQUIVALENCE_ATOL = 5e-6


def pair_keys(frame: pd.DataFrame) -> pd.Series:
    first = frame["drug1"].fillna("").astype(str).str.strip().str.casefold()
    second = frame["drug2"].fillna("").astype(str).str.strip().str.casefold()
    low = np.where(first <= second, first, second)
    high = np.where(first <= second, second, first)
    return pd.Series(low, index=frame.index) + "::" + pd.Series(high, index=frame.index)


def parse_prediction_path(path: Path, result_root: Path) -> dict:
    parts = path.relative_to(result_root).parts
    family = parts[0]
    if family == "ml":
        source, model, split, fold_name, target = parts[1:6]
    elif family == "deepdds":
        source, split, fold_name, target = parts[1:5]
        model = "deepdds"
    else:
        raise ValueError(f"Unexpected result family in {path}")
    return {
        "family": family,
        "source_cohort": source,
        "model": model,
        "split": split,
        "fold": int(fold_name.split("_", 1)[1]),
        "target": target,
        "path": path,
    }


def load_prediction(meta: dict) -> pd.DataFrame:
    frame = pd.read_csv(meta["path"])
    required = {"drug1", "drug2", "cell_line_id", "y_true_reg", "y_pred_reg"}
    if not required.issubset(frame.columns):
        raise ValueError(f"{meta['path']} lacks {sorted(required - set(frame.columns))}")
    output = pd.DataFrame(
        {
            "triplet_key": record_keys(frame),
            "pair_key": pair_keys(frame),
            "y_true": pd.to_numeric(frame["y_true_reg"], errors="coerce"),
            "y_pred": pd.to_numeric(frame["y_pred_reg"], errors="coerce"),
            "fold": meta["fold"],
        }
    )
    if output["triplet_key"].duplicated().any():
        raise ValueError(f"Duplicate target triplets in {meta['path']}")
    return output


def ensemble_predictions(group: list[dict]) -> pd.DataFrame:
    frames = []
    truth_reference = None
    pair_reference = None
    key_reference = None
    for meta in sorted(group, key=lambda value: value["fold"]):
        frame = load_prediction(meta).sort_values("triplet_key").reset_index(drop=True)
        keys = frame["triplet_key"].tolist()
        if key_reference is None:
            key_reference = keys
            truth_reference = frame["y_true"].to_numpy(float)
            pair_reference = frame["pair_key"].tolist()
        elif keys != key_reference or not np.allclose(frame["y_true"], truth_reference, equal_nan=True):
            raise ValueError(f"Fold target mismatch for {meta['path']}")
        frames.append(frame["y_pred"].to_numpy(float))
    predictions = np.vstack(frames)
    return pd.DataFrame(
        {
            "triplet_key": key_reference,
            "pair_key": pair_reference,
            "y_true": truth_reference,
            "y_pred": np.mean(predictions, axis=0),
            "prediction_sd_across_folds": np.std(predictions, axis=0, ddof=1),
        }
    )


def concatenate_internal_predictions(group: list[dict]) -> pd.DataFrame:
    """Combine fold-specific internal tests without pretending they share a target."""
    frames = []
    for meta in sorted(group, key=lambda value: value["fold"]):
        frame = load_prediction(meta)
        frame["source_fold"] = meta["fold"]
        frames.append(frame)
    combined = pd.concat(frames, ignore_index=True)
    split = group[0]["split"]
    if split == "random" and combined["triplet_key"].duplicated().any():
        raise ValueError("Random internal test triplets appear in multiple folds")
    return combined

def metric_with_ci(frame: pd.DataFrame, seed_text: str) -> tuple[dict, dict]:
    metrics = safe_metrics(frame["y_true"], frame["y_pred"])
    seed = int(hashlib.sha256(seed_text.encode("utf-8")).hexdigest()[:8], 16)
    ci = cluster_bootstrap_metrics(frame, "pair_key", seed=seed, n_bootstrap=1000)
    return metrics, ci


def expected_groups(metadata: list[dict]) -> None:
    groups = {}
    for meta in metadata:
        key = tuple(meta[name] for name in ("family", "source_cohort", "model", "split", "target"))
        groups.setdefault(key, []).append(meta["fold"])
    incomplete = {key: sorted(folds) for key, folds in groups.items() if sorted(folds) != list(range(10))}
    if incomplete:
        raise RuntimeError(f"Incomplete ten-fold groups: {incomplete}")
    ml_files = sum(1 for meta in metadata if meta["family"] == "ml")
    deep_files = sum(1 for meta in metadata if meta["family"] == "deepdds")
    if ml_files != 200 or deep_files != 50:
        raise RuntimeError(f"Expected 200 ML and 50 DeepDDS prediction files; found {ml_files} and {deep_files}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_root", default=".")
    parser.add_argument("--result_root", default="results_revision/repaired_v22")
    parser.add_argument("--split_root", default="data/processed/splits_repaired_v22")
    parser.add_argument("--legacy_oneil", default="data/processed/repaired_v22/oneil_legacy.csv")
    parser.add_argument("--output_dir", default="reports/reviewer_round_v22/repaired_model_summary")
    args = parser.parse_args()

    project = Path(args.project_root).resolve()
    result_root = (project / args.result_root).resolve()
    split_root = (project / args.split_root).resolve()
    output = (project / args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    paths = sorted(result_root.glob("ml/*/*/*/fold_*/*/predictions.csv"))
    paths += sorted(result_root.glob("deepdds/*/*/fold_*/*/predictions.csv"))
    metadata = [parse_prediction_path(path, result_root) for path in paths]
    expected_groups(metadata)

    legacy_oneil = pd.read_csv(project / args.legacy_oneil)
    legacy_keys = set(record_keys(legacy_oneil))
    grouped = {}
    for meta in metadata:
        key = tuple(meta[name] for name in ("family", "source_cohort", "model", "split", "target"))
        grouped.setdefault(key, []).append(meta)

    metric_rows = []
    ci_rows = []
    ensemble_cache = {}
    for key, group in sorted(grouped.items()):
        family, source, model, split, target = key
        if target.startswith("internal_"):
            combined = concatenate_internal_predictions(group)
            subsets = {"internal_all": combined}
        elif target == "oneil_legacy":
            ensemble = ensemble_predictions(group)
            ensemble_cache[key] = ensemble
            subsets = {"legacy_common": ensemble}
        elif target == "oneil_repaired":
            ensemble = ensemble_predictions(group)
            ensemble_cache[key] = ensemble
            common_mask = ensemble["triplet_key"].isin(legacy_keys)
            subsets = {
                "legacy_common": ensemble[common_mask],
                "repair_added": ensemble[~common_mask],
                "repaired_all": ensemble,
            }
        else:
            raise ValueError(f"Unsupported target {target}")
        for subset_name, subset in subsets.items():
            metrics, ci = metric_with_ci(subset, "::".join([*map(str, key), subset_name]))
            base = {
                "family": family,
                "source_cohort": source,
                "model": model,
                "split": split,
                "target": target,
                "evaluation_subset": subset_name,
            }
            metric_rows.append({**base, **metrics})
            ci_rows.append({**base, **ci})
    metrics_table = pd.DataFrame(metric_rows)
    metrics_table.to_csv(output / "ensemble_subset_metrics.csv", index=False)
    pd.DataFrame(ci_rows).to_csv(output / "pair_cluster_bootstrap_ci.csv", index=False)

    equivalence_rows = []
    legacy_groups = sorted(
        {
            (family, model, split)
            for family, source, model, split, target in grouped
            if source == "legacy" and target == "oneil_legacy"
        }
    )
    for family, model, split in legacy_groups:
        reference_key = (family, "legacy", model, split, "oneil_legacy")
        expanded_key = (family, "legacy", model, split, "oneil_repaired")
        reference = ensemble_cache[reference_key].set_index("triplet_key").sort_index()
        expanded = ensemble_cache[expanded_key]
        expanded = expanded[expanded["triplet_key"].isin(legacy_keys)].set_index("triplet_key").sort_index()
        if reference.index.tolist() != expanded.index.tolist():
            raise RuntimeError(f"Legacy-common triplet mismatch for {(family, model, split)}")
        difference = np.abs(reference["y_pred"].to_numpy() - expanded["y_pred"].to_numpy())
        max_difference = float(difference.max()) if len(difference) else np.nan
        equivalent = bool(np.allclose(difference, 0.0, atol=EQUIVALENCE_ATOL, rtol=0.0))
        equivalence_rows.append(
            {
                "family": family,
                "model": model,
                "split": split,
                "n_legacy_common": len(reference),
                "max_abs_prediction_difference": max_difference,
                "equivalence_atol": EQUIVALENCE_ATOL,
                "predictions_equivalent": equivalent,
            }
        )
        if not equivalent:
            raise RuntimeError(f"Legacy-common predictions changed across target files: {(family, model, split)}")
    pd.DataFrame(equivalence_rows).to_csv(output / "legacy_common_prediction_equivalence.csv", index=False)
    oof_rows = []
    key_to_fold_cache = {}
    for key, group in sorted(grouped.items()):
        family, source, model, split, target = key
        if split != "random" or not target.startswith("oneil_"):
            continue
        if source not in key_to_fold_cache:
            key_to_fold = {}
            for fold in range(10):
                test = pd.read_csv(split_root / source / "random" / f"fold_{fold}" / "test.csv")
                for triplet in record_keys(test):
                    if triplet in key_to_fold:
                        raise RuntimeError(f"Random split triplet appears in multiple test folds: {triplet}")
                    key_to_fold[triplet] = fold
            key_to_fold_cache[source] = key_to_fold
        key_to_fold = key_to_fold_cache[source]
        selected = []
        for meta in group:
            frame = load_prediction(meta)
            required_fold = frame["triplet_key"].map(key_to_fold)
            selected.append(frame[required_fold.eq(meta["fold"])])
        oof = pd.concat(selected, ignore_index=True)
        if oof["triplet_key"].duplicated().any():
            raise RuntimeError(f"Duplicate OOF triplets for {key}")
        absent = ensemble_cache[key][~ensemble_cache[key]["triplet_key"].isin(key_to_fold)]
        for status, frame in (("source_test_oof", oof), ("source_absent_ensemble", absent)):
            metrics, ci = metric_with_ci(frame, "::".join([*map(str, key), status]))
            oof_rows.append(
                {
                    "family": family,
                    "source_cohort": source,
                    "model": model,
                    "split": split,
                    "target": target,
                    "source_status": status,
                    **metrics,
                    **{f"cluster_{name}": value for name, value in ci.items()},
                }
            )
    pd.DataFrame(oof_rows).to_csv(output / "external_fold_specific_oof.csv", index=False)

    arms = metrics_table[
        ((metrics_table["source_cohort"] == "legacy") & (metrics_table["target"] == "oneil_legacy"))
        | ((metrics_table["source_cohort"] == "legacy") & (metrics_table["target"] == "oneil_repaired"))
        | ((metrics_table["source_cohort"] == "repaired") & (metrics_table["target"] == "oneil_repaired"))
    ].copy()
    arms["arm"] = np.select(
        [
            arms["target"].eq("oneil_legacy"),
            arms["source_cohort"].eq("legacy"),
            arms["source_cohort"].eq("repaired"),
        ],
        ["A_legacy_to_legacy", "B_legacy_to_repaired", "C_repaired_to_repaired"],
        default="unassigned",
    )
    if arms["arm"].eq("unassigned").any():
        raise RuntimeError("Three-arm assignment left unassigned rows")
    arms.to_csv(output / "three_arm_metrics.csv", index=False)
    meta = {
        "n_prediction_files": len(paths),
        "n_ml_prediction_files": sum(item["family"] == "ml" for item in metadata),
        "n_deepdds_prediction_files": sum(item["family"] == "deepdds" for item in metadata),
        "all_groups_have_ten_folds": True,
        "legacy_common_triplets": len(legacy_keys),
        "legacy_common_equivalence_atol": EQUIVALENCE_ATOL,
        "interpretation": (
            "Arm A is the legacy reference; arm B isolates external cohort expansion; arm C adds repaired training. "
            "legacy_common and repair_added subsets separate model changes from evaluation-composition changes."
        ),
    }
    (output / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
