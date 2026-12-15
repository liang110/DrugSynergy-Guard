#!/usr/bin/env python3
"""Run one no-training, end-to-end repaired O'Neil protocol case.

The analysis uses one target cohort, the exact repaired random-split training
manifests, and their retained RF/DeepDDS predictions. It joins cohort closure,
parent identity, component exposure, reporting functionals, metrics, artefact
validation, and claim adjudication in one lineage-verified execution.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


VERSION = "1.0.0"
UNSEEN_DRUG_CATEGORIES = {"one_drug_seen", "both_drugs_unseen"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_csv(frame: pd.DataFrame, path: Path, sep: str = ",") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="", dir=path.parent, delete=False, suffix=".tmp"
    ) as handle:
        frame.to_csv(handle, index=False, sep=sep)
        temporary = Path(handle.name)
    temporary.replace(path)


def atomic_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False, suffix=".tmp"
    ) as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
        temporary = Path(handle.name)
    temporary.replace(path)


def stable_component(key: str, folds: list[int]) -> int:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return folds[int.from_bytes(digest[:8], "big", signed=False) % len(folds)]


def finite_payload(payload: dict[str, Any]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key, value in payload.items():
        if isinstance(value, (float, np.floating)) and not math.isfinite(float(value)):
            output[key] = None
        elif isinstance(value, (np.integer,)):
            output[key] = int(value)
        elif isinstance(value, (np.floating,)):
            output[key] = float(value)
        else:
            output[key] = value
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--result-root", default="results_revision/repaired_v22")
    parser.add_argument("--split-root", default="data/processed/splits_repaired_v22/repaired/random")
    parser.add_argument("--target", default="data/processed/repaired_v22/oneil_repaired.csv")
    parser.add_argument("--source", default="data/processed/repaired_v22/almanac_repaired.csv")
    parser.add_argument(
        "--identity-audit",
        default="reports/reviewer_round_v22/repaired_chemistry/resolved_structure_audit.csv",
    )
    parser.add_argument("--rules", default="config/claim_decision_rules_v1.json")
    parser.add_argument(
        "--output-dir", default="reports/current_repaired_evidence_20260807/run132_end_to_end"
    )
    parser.add_argument("--models", default="rf,deepdds")
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = args.project_root.resolve()
    sys.path.insert(0, str(root))
    from scripts.claim_decision_engine import adjudicate, load_rules  # noqa: PLC0415
    from scripts.run_71_reanalyze_estimands import (  # noqa: PLC0415
        cluster_bootstrap_metrics,
        safe_metrics,
    )
    from scripts.run_79_summarize_repaired_models import load_prediction  # noqa: PLC0415
    from scripts.run_127_repaired_identity_exposure import (  # noqa: PLC0415
        build_reference,
        classify,
        load_identity_map,
    )
    from scripts import run_127_repaired_identity_exposure_v2 as exposure_v2  # noqa: PLC0415

    exposure_v2.implementation.find_column = exposure_v2.find_column
    map_entities = exposure_v2.map_entities

    paths = {
        "target": root / args.target,
        "source": root / args.source,
        "identity_audit": root / args.identity_audit,
        "rules": root / args.rules,
    }
    result_root = (root / args.result_root).resolve()
    split_root = (root / args.split_root).resolve()
    output = (root / args.output_dir).resolve()
    models = [item.strip() for item in args.models.split(",") if item.strip()]
    if models != ["rf", "deepdds"]:
        raise ValueError("the frozen anchor/replication model order is rf,deepdds")
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)

    identity_map, identity_evidence, canonical = load_identity_map(paths["identity_audit"])
    target, target_audit, target_summary = map_entities(
        paths["target"], identity_map, identity_evidence, canonical, "exclude"
    )
    source, source_audit, source_summary = map_entities(
        paths["source"], identity_map, identity_evidence, canonical, "include"
    )
    if target is None or source is None:
        raise RuntimeError("target or source parent identity is not assessable")
    if len(target) != 20987:
        raise RuntimeError(f"expected 20,987 repaired target records, observed {len(target)}")
    target = target.reset_index(drop=True)
    target["prediction_triplet_key"] = target["triplet_key"].str.replace("\t", "::", regex=False)
    target["prediction_pair_key"] = target["pair_key"].str.replace("\t", "::", regex=False)
    global_category = classify(target, build_reference(source))
    target["global_category"] = global_category

    exposure_parts: list[pd.DataFrame] = []
    manifest_rows: list[dict[str, Any]] = []
    train_paths: list[Path] = []
    for fold in range(10):
        train_path = split_root / f"fold_{fold}" / "train.csv"
        test_path = split_root / f"fold_{fold}" / "test.csv"
        if not train_path.is_file() or not test_path.is_file():
            raise FileNotFoundError(f"missing repaired random split fold {fold}")
        train, train_audit, train_summary = map_entities(
            train_path, identity_map, identity_evidence, canonical, "include"
        )
        if train is None:
            raise RuntimeError(f"fold {fold} train manifest is not parent-identity assessable")
        categories = classify(target, build_reference(train))
        exposure_parts.append(
            pd.DataFrame(
                {
                    "prediction_triplet_key": target["prediction_triplet_key"],
                    "prediction_pair_key": target["prediction_pair_key"],
                    "fold": fold,
                    "global_category": target["global_category"],
                    "component_category": categories,
                }
            )
        )
        manifest_rows.append(
            {
                "fold": fold,
                "train_path": str(train_path),
                "train_sha256": sha256(train_path),
                "test_path": str(test_path),
                "test_sha256": sha256(test_path),
                "n_train_rows": int(len(train)),
                "n_parent_self_pairs": int((train["drug_low"] == train["drug_high"]).sum()),
                "n_unmapped_labels": int(train_summary["n_unmapped_labels"]),
                "artifact_status": train_summary["artifact_status"],
            }
        )
        train_paths.extend([train_path, test_path])
    exposure = pd.concat(exposure_parts, ignore_index=True)
    if len(exposure) != len(target) * 10:
        raise RuntimeError("component exposure table does not close at target x ten manifests")

    metric_rows: list[dict[str, Any]] = []
    interval_rows: list[dict[str, Any]] = []
    stratified_rows: list[dict[str, Any]] = []
    prediction_provenance: list[dict[str, Any]] = []
    component_predictions: dict[str, list[pd.DataFrame]] = {}
    folds = list(range(10))
    start = time.time()

    for model in models:
        metas: list[dict[str, Any]] = []
        for fold in folds:
            if model == "rf":
                path = result_root / "ml" / "repaired" / "rf" / "random" / f"fold_{fold}" / "oneil_repaired" / "predictions.csv"
                family = "ml"
            else:
                path = result_root / "deepdds" / "repaired" / "random" / f"fold_{fold}" / "oneil_repaired" / "predictions.csv"
                family = "deepdds"
            if not path.is_file():
                raise FileNotFoundError(path)
            metas.append(
                {
                    "path": path,
                    "family": family,
                    "source_cohort": "repaired",
                    "model": model,
                    "split": "random",
                    "fold": fold,
                    "target": "oneil_repaired",
                }
            )

        loaded: list[pd.DataFrame] = []
        reference_keys: list[str] | None = None
        reference_truth: np.ndarray | None = None
        target_keys = sorted(target["prediction_triplet_key"].tolist())
        for meta in metas:
            frame = load_prediction(meta).sort_values("triplet_key").reset_index(drop=True)
            keys = frame["triplet_key"].tolist()
            truth = frame["y_true"].to_numpy(float)
            if keys != target_keys:
                raise RuntimeError(f"{model} fold {meta['fold']} target keys do not equal repaired cohort")
            if reference_keys is None:
                reference_keys = keys
                reference_truth = truth
            elif keys != reference_keys or not np.allclose(truth, reference_truth, equal_nan=True):
                raise RuntimeError(f"{model} fold targets or y_true values disagree")
            frame["model"] = model
            frame["fold"] = meta["fold"]
            fold_exposure = exposure.loc[exposure["fold"] == meta["fold"]].set_index(
                "prediction_triplet_key"
            )
            frame["global_category"] = frame["triplet_key"].map(fold_exposure["global_category"])
            frame["component_category"] = frame["triplet_key"].map(
                fold_exposure["component_category"]
            )
            if frame[["global_category", "component_category"]].isna().any().any():
                raise RuntimeError(f"{model} fold {meta['fold']} exposure join is incomplete")
            loaded.append(frame)
            prediction_provenance.append(
                {
                    "model": model,
                    "fold": meta["fold"],
                    "path": str(meta["path"]),
                    "sha256": sha256(meta["path"]),
                    "n_rows": int(len(frame)),
                }
            )
        component_predictions[model] = loaded

        occurrence = pd.concat(loaded, ignore_index=True)
        occurrence["reporting_functional"] = "component_occurrence"
        assignment = {key: stable_component(key, folds) for key in reference_keys or []}
        single = occurrence.loc[
            occurrence["fold"].eq(occurrence["triplet_key"].map(assignment))
        ].copy()
        single["reporting_functional"] = "frozen_component_assignment"
        if len(single) != len(target) or single["triplet_key"].duplicated().any():
            raise RuntimeError(f"{model} frozen component assignment does not close")

        matrix = np.vstack(
            [frame.sort_values("triplet_key")["y_pred"].to_numpy(float) for frame in loaded]
        )
        base = loaded[0].sort_values("triplet_key").reset_index(drop=True)
        ensemble = base[["triplet_key", "pair_key", "y_true"]].copy()
        ensemble["y_pred"] = matrix.mean(axis=0)
        ensemble["reporting_functional"] = "component_arithmetic_mean_ensemble"

        functional_frames = {
            "component_occurrence": occurrence,
            "frozen_component_assignment": single,
            "component_arithmetic_mean_ensemble": ensemble,
        }
        for functional, frame in functional_frames.items():
            point = safe_metrics(frame["y_true"], frame["y_pred"])
            seed_text = f"{VERSION}::{model}::{functional}"
            seed = int(hashlib.sha256(seed_text.encode("utf-8")).hexdigest()[:8], 16)
            interval = cluster_bootstrap_metrics(
                frame[["pair_key", "y_true", "y_pred"]],
                "pair_key",
                seed=seed,
                n_bootstrap=args.n_bootstrap,
            )
            metric_rows.append(
                {
                    "model_role": "anchor" if model == "rf" else "implementation_replication",
                    "model": model,
                    "reporting_functional": functional,
                    "statistical_unit": (
                        "target-component evaluation"
                        if functional == "component_occurrence"
                        else "target canonical triplet"
                    ),
                    **point,
                }
            )
            interval_rows.append(
                {
                    "model": model,
                    "reporting_functional": functional,
                    "resampling_unit": "unordered parent drug pair",
                    "n_bootstrap": args.n_bootstrap,
                    "seed": seed,
                    **interval,
                }
            )

        for (functional, category), frame in pd.concat([occurrence, single]).groupby(
            ["reporting_functional", "component_category"], sort=True
        ):
            stratified_rows.append(
                {
                    "model": model,
                    "reporting_functional": functional,
                    "component_category": category,
                    **safe_metrics(frame["y_true"], frame["y_pred"]),
                }
            )
        print(f"[PROGRESS] model={model} elapsed_s={time.time()-start:.1f}", flush=True)

    exposure["reclassified"] = exposure["global_category"] != exposure["component_category"]
    transition = (
        exposure.groupby(["fold", "global_category", "component_category"], sort=True)
        .agg(n_target_manifest_evaluations=("prediction_triplet_key", "size"))
        .reset_index()
    )
    exposure_summary = (
        exposure.groupby(["fold"], sort=True)
        .agg(
            n_target_manifest_evaluations=("prediction_triplet_key", "size"),
            n_reclassified=("reclassified", "sum"),
        )
        .reset_index()
    )
    exposure_summary["reclassified_rate"] = (
        exposure_summary["n_reclassified"] / exposure_summary["n_target_manifest_evaluations"]
    )
    target_exposure = (
        exposure.assign(
            unseen_drug=exposure["component_category"].isin(UNSEEN_DRUG_CATEGORIES)
        )
        .groupby("prediction_triplet_key", sort=True)
        .agg(
            prediction_pair_key=("prediction_pair_key", "first"),
            global_category=("global_category", "first"),
            n_component_categories=("component_category", "nunique"),
            n_components_unseen_drug=("unseen_drug", "sum"),
        )
        .reset_index()
    )
    target_exposure["any_component_unseen_drug"] = target_exposure["n_components_unseen_drug"] > 0
    target_exposure["all_components_unseen_drug"] = target_exposure["n_components_unseen_drug"] == 10

    manifest_table = pd.DataFrame(manifest_rows)
    source_training_parent_self_pairs = int(source_summary["n_rows_input"] - source_summary.get("n_rows_after_self_pair_policy", source_summary["n_rows_input"]))
    if source_training_parent_self_pairs == 0:
        source_training_parent_self_pairs = int((source["drug_low"] == source["drug_high"]).sum())
    evidence = {
        "target_population_scope": "FEATURE_ELIGIBLE_REPAIRED_ONEIL",
        "identity_policy": "PARENT_IDENTITY_EXACT_NORMALIZED_TASK_LABEL",
        "component_exposure_complete": True,
        "reporting_functionals_complete": True,
        "prediction_manifest_hashes_complete": len(prediction_provenance) == 20,
        "training_manifest_hashes_complete": len(manifest_table) == 10,
        "all_components_unseen_drug_fraction": float(
            target_exposure["all_components_unseen_drug"].mean()
        ),
        "source_training_parent_self_pairs": source_training_parent_self_pairs,
        "prospective_case_freeze": False,
    }
    rules = load_rules(paths["rules"])
    claim_rows = [
        {
            **adjudicate(rules, claim_id, "PASS", evidence),
            **evidence,
        }
        for claim_id in (
            "external_unseen_drug_performance",
            "bounded_retrospective_component_conditional_performance",
        )
    ]

    if args.dry_run:
        print(
            json.dumps(
                {
                    "status": "dry_run_ok",
                    "target_n": len(target),
                    "models": models,
                    "prediction_files": len(prediction_provenance),
                    "training_manifests": len(manifest_table),
                    "claim_decisions": claim_rows,
                },
                indent=2,
            )
        )
        return

    output.mkdir(parents=True, exist_ok=True)
    tables = {
        "artifact_validation.tsv": pd.DataFrame(
            [
                {"check": "target_parent_identity", "status": "PASS", "observed": len(target)},
                {"check": "training_manifests", "status": "PASS", "observed": len(manifest_table)},
                {"check": "prediction_files", "status": "PASS", "observed": len(prediction_provenance)},
                {"check": "target_manifest_evaluations", "status": "PASS", "observed": len(exposure)},
                {"check": "prediction_key_and_truth_alignment", "status": "PASS", "observed": len(target)},
            ]
        ),
        "training_manifest_provenance.tsv": manifest_table,
        "prediction_provenance.tsv": pd.DataFrame(prediction_provenance),
        "component_exposure_by_fold.csv": exposure_summary,
        "global_component_transition_counts.csv": transition,
        "target_ensemble_exposure_summary.csv": target_exposure,
        "reporting_functional_metrics.csv": pd.DataFrame(metric_rows),
        "reporting_functional_pair_cluster_intervals.csv": pd.DataFrame(interval_rows),
        "component_exposure_stratified_metrics.csv": pd.DataFrame(stratified_rows),
        "claim_decisions.tsv": pd.DataFrame(claim_rows),
        "target_identity_mapping_audit.tsv": target_audit,
        "source_identity_mapping_audit.tsv": source_audit,
    }
    output_hashes: dict[str, str] = {}
    for name, frame in tables.items():
        path = output / name
        atomic_csv(frame, path, sep="\t" if name.endswith(".tsv") else ",")
        output_hashes[name] = sha256(path)

    contract = {
        "cohort": "20,987-record repaired, feature-eligible O'Neil target",
        "identity": "parent identity with exact normalized task labels",
        "endpoint": "retained y_true_reg/y_pred_reg endpoint in repaired-v22 prediction artefacts",
        "component_training_manifests": "repaired random ten-fold source training manifests",
        "reporting_functionals": [
            "component occurrence",
            "SHA256-frozen component assignment",
            "component arithmetic-mean ensemble",
        ],
        "primary_metrics": ["MAE", "RMSE"],
        "secondary_metrics": ["PCC", "Spearman"],
        "resampling": {
            "unit": "unordered parent drug pair",
            "replicates": args.n_bootstrap,
            "interval": "descriptive 2.5th-97.5th percentile",
        },
        "case_status": "retrospective; no retraining",
    }
    atomic_json(contract, output / "analysis_contract.json")
    output_hashes["analysis_contract.json"] = sha256(output / "analysis_contract.json")
    meta = {
        "status": "complete_verified",
        "version": VERSION,
        "analysis_type": "NO_TRAINING_SINGLE_CHAIN_REPAIRED_ONEIL_PROTOCOL_AUDIT",
        "target_n": int(len(target)),
        "n_training_manifests": int(len(manifest_table)),
        "n_prediction_files": int(len(prediction_provenance)),
        "n_target_manifest_evaluations": int(len(exposure)),
        "models": models,
        "retraining_performed": False,
        "input_sha256": {
            **{name: sha256(path) for name, path in paths.items()},
            "script": sha256(Path(__file__).resolve()),
        },
        "output_sha256": output_hashes,
        "claim_boundary": (
            "This is one retrospective, feature-eligible repaired O'Neil case. It validates protocol "
            "execution and bounded claim transformation, not prospective portability or self-pair-corrected training."
        ),
    }
    atomic_json(finite_payload(meta), output / "run_meta.json")
    (output / "_SUCCESS").write_text("complete_verified\n", encoding="utf-8")
    report_lines = [
        "| Claim | Artifact | Decision | Reason codes | Admissible wording |",
        "|---|---|---|---|---|",
    ]
    for row in claim_rows:
        values = [
            row["claim_id"],
            row["artifact_status"],
            row["claim_decision"],
            row["reason_codes"],
            row["admissible_wording"],
        ]
        report_lines.append(
            "| " + " | ".join(str(value).replace("|", "\\|") for value in values) + " |"
        )
    report = "\n".join(report_lines)
    (output / "end_to_end_audit_report.md").write_text(
        "# Repaired O'Neil end-to-end audit\n\n"
        f"- Target records: {len(target):,}\n"
        f"- Component training manifests: {len(manifest_table)}\n"
        f"- Prediction files: {len(prediction_provenance)}\n"
        f"- Target-manifest evaluations: {len(exposure):,}\n"
        f"- Global-to-component reclassification: {int(exposure['reclassified'].sum()):,}/"
        f"{len(exposure):,} ({exposure['reclassified'].mean():.4%})\n"
        f"- Target triplets unseen-drug in all components: "
        f"{int(target_exposure['all_components_unseen_drug'].sum()):,}/"
        f"{len(target_exposure):,} ({target_exposure['all_components_unseen_drug'].mean():.4%})\n\n"
        "## Claim decisions\n\n"
        f"{report}\n\n"
        "The case is retrospective and uses retained models whose repaired source training cohort contains "
        "parent-identity self-pairs. It must not be described as self-pair-corrected training or prospective portability.\n",
        encoding="utf-8",
    )
    print(json.dumps(finite_payload(meta), indent=2), flush=True)


if __name__ == "__main__":
    main()
