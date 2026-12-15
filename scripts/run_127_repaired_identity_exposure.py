#!/usr/bin/env python3
"""Project legacy manifests and the repaired O'Neil target to parent identity.

This script performs no fitting or prediction. It fails closed at the
manifest level: an unresolved or ambiguous drug label yields
NOT_ASSESSABLE and that manifest is excluded from formal exposure totals.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import tempfile
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


VERSION = "1.0.0"
CATEGORY_ORDER = [
    "exact_triplet_seen",
    "pair_seen_cell_seen_new_triplet",
    "pair_seen_new_cell",
    "new_pair_both_drugs_seen_cell_seen",
    "new_pair_both_drugs_seen_new_cell",
    "one_drug_seen",
    "both_drugs_unseen",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalise(value: object) -> str:
    if pd.isna(value):
        return ""
    return unicodedata.normalize("NFKC", str(value)).strip().casefold()


def find_column(columns: list[str], candidates: list[str]) -> str:
    hits = [candidate for candidate in candidates if candidate in columns]
    if len(hits) != 1:
        raise ValueError(f"expected one of {candidates}, observed {hits} in {columns}")
    return hits[0]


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


def load_identity_map(path: Path) -> tuple[dict[str, str], dict[str, str], set[str]]:
    frame = pd.read_csv(path)
    required = {"identity_key", "canonical_drug_id", "parent_inchikey", "audit_status"}
    if missing := sorted(required - set(frame.columns)):
        raise ValueError(f"identity audit lacks {missing}")
    grouped = frame.groupby(frame["identity_key"].map(normalise), dropna=False)
    mapping: dict[str, str] = {}
    evidence: dict[str, str] = {}
    conflicts: dict[str, list[str]] = {}
    for key, group in grouped:
        parents = sorted(set(group["canonical_drug_id"].astype(str).map(normalise)))
        if not key:
            continue
        if len(parents) != 1:
            conflicts[key] = parents
            continue
        mapping[key] = parents[0]
        evidence[key] = ";".join(sorted(set(group["audit_status"].astype(str))))
    if conflicts:
        raise RuntimeError(f"identity audit contains conflicting parent mappings: {conflicts}")
    canonical = set(frame["canonical_drug_id"].astype(str).map(normalise))
    return mapping, evidence, canonical


def resolve_label(
    label: object,
    mapping: dict[str, str],
    evidence: dict[str, str],
    canonical: set[str],
) -> tuple[str | None, str, str]:
    key = normalise(label)
    if key in canonical and key.startswith("ik::"):
        return key, "DIRECT_CANONICAL_PARENT", "canonical parent identifier in input"
    if key in mapping:
        return mapping[key], "MAPPED_TO_PARENT", evidence.get(key, "identity audit")
    return None, "UNMAPPED", "no unique parent mapping in the frozen identity audit"


def read_entity_frame(path: Path) -> pd.DataFrame:
    header = pd.read_csv(path, nrows=0)
    columns = list(header.columns)
    first = find_column(columns, ["drug_a", "drug1"])
    second = find_column(columns, ["drug_b", "drug2"])
    cell = find_column(columns, ["cell_line_id", "cell_line_name"])
    frame = pd.read_csv(path, usecols=[first, second, cell]).rename(
        columns={first: "drug_a_raw", second: "drug_b_raw", cell: "cell_raw"}
    )
    return frame


def map_entities(
    path: Path,
    mapping: dict[str, str],
    evidence: dict[str, str],
    canonical: set[str],
    self_pair_policy: str,
) -> tuple[pd.DataFrame | None, pd.DataFrame, dict[str, Any]]:
    frame = read_entity_frame(path)
    labels = sorted(set(frame["drug_a_raw"].astype(str)) | set(frame["drug_b_raw"].astype(str)))
    rows: list[dict[str, Any]] = []
    resolved: dict[str, str] = {}
    for label in labels:
        parent, status, basis = resolve_label(label, mapping, evidence, canonical)
        rows.append(
            {
                "source_file": str(path),
                "display_label": label,
                "normalised_label": normalise(label),
                "parent_identity": parent or "",
                "mapping_status": status,
                "evidence_basis": basis,
            }
        )
        if parent is not None:
            resolved[label] = parent
    audit = pd.DataFrame(rows)
    unresolved = audit.loc[audit["mapping_status"] == "UNMAPPED", "display_label"].tolist()
    summary: dict[str, Any] = {
        "n_rows_input": int(len(frame)),
        "n_unique_drug_labels": int(len(labels)),
        "n_unmapped_labels": int(len(unresolved)),
        "unmapped_labels": unresolved,
        "n_self_pairs_removed": 0,
    }
    if unresolved:
        summary["artifact_status"] = "PASS"
        summary["claim_decision"] = "NOT_ASSESSABLE"
        summary["reason_code"] = "UNRESOLVED_PARENT_IDENTITY"
        return None, audit, summary

    frame["drug_a"] = frame["drug_a_raw"].astype(str).map(resolved)
    frame["drug_b"] = frame["drug_b_raw"].astype(str).map(resolved)
    low = np.minimum(frame["drug_a"].to_numpy(dtype=object), frame["drug_b"].to_numpy(dtype=object))
    high = np.maximum(frame["drug_a"].to_numpy(dtype=object), frame["drug_b"].to_numpy(dtype=object))
    frame["drug_low"] = low
    frame["drug_high"] = high
    self_pair = frame["drug_low"].eq(frame["drug_high"])
    if self_pair.any() and self_pair_policy == "error":
        raise RuntimeError(f"{path} contains {int(self_pair.sum())} parent-identity self-pairs")
    if self_pair_policy == "exclude":
        summary["n_self_pairs_removed"] = int(self_pair.sum())
        frame = frame.loc[~self_pair].copy()
    frame["cell_key"] = frame["cell_raw"].map(normalise)
    frame["pair_key"] = frame["drug_low"] + "\t" + frame["drug_high"]
    frame["triplet_key"] = frame["pair_key"] + "\t" + frame["cell_key"]
    if frame["triplet_key"].duplicated().any():
        raise RuntimeError(f"canonical parent mapping creates duplicate triplets in {path}")
    summary["artifact_status"] = "PASS"
    summary["claim_decision"] = "PERMIT"
    summary["reason_code"] = "ALL_LABELS_UNIQUELY_MAPPED"
    summary["n_rows_after_self_pair_policy"] = int(len(frame))
    return frame, audit, summary


def build_reference(frame: pd.DataFrame) -> dict[str, set[str]]:
    return {
        "drugs": set(frame["drug_low"]) | set(frame["drug_high"]),
        "pairs": set(frame["pair_key"]),
        "cells": set(frame["cell_key"]),
        "triplets": set(frame["triplet_key"]),
    }


def classify(frame: pd.DataFrame, reference: dict[str, set[str]]) -> np.ndarray:
    first_seen = frame["drug_low"].isin(reference["drugs"]).to_numpy()
    second_seen = frame["drug_high"].isin(reference["drugs"]).to_numpy()
    pair_seen = frame["pair_key"].isin(reference["pairs"]).to_numpy()
    cell_seen = frame["cell_key"].isin(reference["cells"]).to_numpy()
    triplet_seen = frame["triplet_key"].isin(reference["triplets"]).to_numpy()
    both_seen = first_seen & second_seen
    one_seen = first_seen ^ second_seen
    return np.select(
        [
            triplet_seen,
            pair_seen & cell_seen,
            pair_seen & ~cell_seen,
            ~pair_seen & both_seen & cell_seen,
            ~pair_seen & both_seen & ~cell_seen,
            one_seen,
        ],
        CATEGORY_ORDER[:6],
        default=CATEGORY_ORDER[6],
    )


def cohort_row(policy: str, frame: pd.DataFrame, role: str) -> dict[str, Any]:
    return {
        "identity_feature_policy": policy,
        "n_rows": int(len(frame)),
        "n_drugs": int(len(set(frame["drug_low"]) | set(frame["drug_high"]))),
        "n_pairs": int(frame["pair_key"].nunique()),
        "n_cells": int(frame["cell_key"].nunique()),
        "evidence_role": role,
    }


def finite(value: float) -> float | None:
    return float(value) if math.isfinite(float(value)) else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument(
        "--prediction-manifest",
        default="reports/external_exposure_stratified/external_prediction_file_manifest.csv",
    )
    parser.add_argument(
        "--identity-audit",
        default="reports/reviewer_round_v22/repaired_chemistry/resolved_structure_audit.csv",
    )
    parser.add_argument("--target-repaired", default="data/processed/repaired_v22/oneil_repaired.csv")
    parser.add_argument("--target-legacy", default="data/processed/repaired_v22/oneil_legacy.csv")
    parser.add_argument("--source-repaired", default="data/processed/repaired_v22/almanac_repaired.csv")
    parser.add_argument("--source-legacy", default="data/processed/repaired_v22/almanac_legacy.csv")
    parser.add_argument(
        "--output-dir", default="reports/current_repaired_evidence_20260806/run127_parent_identity_exposure"
    )
    parser.add_argument("--self-pair-policy", choices=["exclude", "error", "include"], default="exclude")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = args.project_root.resolve()
    output = (root / args.output_dir).resolve()
    paths = {
        "prediction_manifest": root / args.prediction_manifest,
        "identity_audit": root / args.identity_audit,
        "target_repaired": root / args.target_repaired,
        "target_legacy": root / args.target_legacy,
        "source_repaired": root / args.source_repaired,
        "source_legacy": root / args.source_legacy,
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)

    identity_map, identity_evidence, canonical = load_identity_map(paths["identity_audit"])
    mapped: dict[str, pd.DataFrame] = {}
    audits: list[pd.DataFrame] = []
    summaries: dict[str, dict[str, Any]] = {}
    for name in ["target_repaired", "target_legacy", "source_repaired", "source_legacy"]:
        frame, audit, summary = map_entities(
            paths[name], identity_map, identity_evidence, canonical, args.self_pair_policy
        )
        audits.append(audit.assign(input_role=name))
        summaries[name] = summary
        if frame is None:
            raise RuntimeError(f"frozen cohort {name} is not parent-identity assessable")
        mapped[name] = frame

    if len(mapped["target_repaired"]) != 20987 or len(mapped["target_legacy"]) != 2268:
        raise RuntimeError("target cohort counts differ from the frozen repaired-v22 snapshot")

    target = mapped["target_repaired"].copy()
    repaired_reference = build_reference(mapped["source_repaired"])
    legacy_reference = build_reference(mapped["source_legacy"])
    target["repaired_global_category"] = classify(target, repaired_reference)
    target["legacy_global_category"] = classify(target, legacy_reference)

    prediction_manifest = pd.read_csv(paths["prediction_manifest"])
    required = {"train_file", "split", "fold", "status"}
    if missing := sorted(required - set(prediction_manifest.columns)):
        raise ValueError(f"prediction manifest lacks {missing}")
    if set(prediction_manifest["status"].astype(str)) != {"loaded"}:
        raise RuntimeError("prediction manifest contains non-loaded rows")
    representatives = (
        prediction_manifest.sort_values(["split", "fold", "train_file"])
        .drop_duplicates("train_file")
        .reset_index(drop=True)
    )
    if len(representatives) != 40:
        raise RuntimeError(f"expected 40 unique training manifests, observed {len(representatives)}")
    if set(representatives.groupby("split").size()) != {10}:
        raise RuntimeError("expected ten manifests for each split")

    mapping_rows: list[pd.DataFrame] = []
    adjudication_rows: list[dict[str, Any]] = []
    transition_rows: list[pd.DataFrame] = []
    manifest_rows: list[dict[str, Any]] = []
    for row in representatives.itertuples(index=False):
        train_path = Path(str(row.train_file))
        if not train_path.is_absolute():
            train_path = root / train_path
        if not train_path.is_file():
            raise FileNotFoundError(train_path)
        train, audit, summary = map_entities(
            train_path, identity_map, identity_evidence, canonical, args.self_pair_policy
        )
        manifest_key = f"{row.split}/fold_{int(row.fold)}"
        audit.insert(0, "manifest_key", manifest_key)
        audit.insert(1, "split", str(row.split))
        audit.insert(2, "fold", int(row.fold))
        mapping_rows.append(audit)
        adjudication = {
            "manifest_key": manifest_key,
            "split": str(row.split),
            "fold": int(row.fold),
            "train_file": str(train_path),
            "train_sha256": sha256(train_path),
            **summary,
        }
        adjudication_rows.append(adjudication)
        if train is None:
            manifest_rows.append(
                {
                    **adjudication,
                    "n_target_records": len(target),
                    "n_formal_target_manifest_evaluations": 0,
                }
            )
            continue

        manifest_category = classify(target, build_reference(train))
        current = target[
            [
                "triplet_key",
                "pair_key",
                "cell_key",
                "repaired_global_category",
                "legacy_global_category",
            ]
        ].copy()
        current["manifest_category"] = manifest_category
        current["repaired_global_to_manifest_reclassified"] = (
            current["repaired_global_category"] != current["manifest_category"]
        )
        current["legacy_global_to_manifest_reclassified"] = (
            current["legacy_global_category"] != current["manifest_category"]
        )
        current["repaired_global_to_legacy_global_changed"] = (
            current["repaired_global_category"] != current["legacy_global_category"]
        )
        grouped = (
            current.groupby(
                [
                    "repaired_global_category",
                    "legacy_global_category",
                    "manifest_category",
                    "repaired_global_to_manifest_reclassified",
                    "legacy_global_to_manifest_reclassified",
                    "repaired_global_to_legacy_global_changed",
                ],
                sort=True,
                dropna=False,
            )
            .agg(
                n_target_manifest_evaluations=("triplet_key", "size"),
                n_unique_pairs=("pair_key", "nunique"),
                n_unique_cells=("cell_key", "nunique"),
            )
            .reset_index()
        )
        grouped.insert(0, "manifest_key", manifest_key)
        grouped.insert(1, "split", str(row.split))
        grouped.insert(2, "fold", int(row.fold))
        transition_rows.append(grouped)
        manifest_rows.append(
            {
                **adjudication,
                "n_target_records": int(len(current)),
                "n_formal_target_manifest_evaluations": int(len(current)),
                "n_repaired_global_to_manifest_reclassified": int(
                    current["repaired_global_to_manifest_reclassified"].sum()
                ),
                "repaired_global_to_manifest_rate": float(
                    current["repaired_global_to_manifest_reclassified"].mean()
                ),
                "n_legacy_global_to_manifest_reclassified": int(
                    current["legacy_global_to_manifest_reclassified"].sum()
                ),
                "legacy_global_to_manifest_rate": float(
                    current["legacy_global_to_manifest_reclassified"].mean()
                ),
                "n_repaired_global_to_legacy_global_changed": int(
                    current["repaired_global_to_legacy_global_changed"].sum()
                ),
                "repaired_global_to_legacy_global_rate": float(
                    current["repaired_global_to_legacy_global_changed"].mean()
                ),
            }
        )

    manifest_adjudication = pd.DataFrame(adjudication_rows).sort_values(["split", "fold"])
    manifest_summary = pd.DataFrame(manifest_rows).sort_values(["split", "fold"])
    parent_mapping = pd.concat(mapping_rows, ignore_index=True)
    transitions = pd.concat(transition_rows, ignore_index=True) if transition_rows else pd.DataFrame()
    split_rows: list[dict[str, Any]] = []
    for split, group in manifest_summary.groupby("split", sort=True):
        assessable = group.loc[group["claim_decision"] == "PERMIT"]
        denominator = int(assessable["n_formal_target_manifest_evaluations"].sum())
        repaired_n = int(assessable["n_repaired_global_to_manifest_reclassified"].sum())
        legacy_n = int(assessable["n_legacy_global_to_manifest_reclassified"].sum())
        split_rows.append(
            {
                "split": split,
                "n_manifests": int(len(group)),
                "n_parent_identity_assessable_manifests": int(len(assessable)),
                "n_not_assessable_manifests": int((group["claim_decision"] == "NOT_ASSESSABLE").sum()),
                "n_target_manifest_evaluations": denominator,
                "n_repaired_global_to_manifest_reclassified": repaired_n,
                "repaired_global_to_manifest_rate": finite(repaired_n / denominator) if denominator else None,
                "n_legacy_global_to_manifest_reclassified": legacy_n,
                "legacy_global_to_manifest_rate": finite(legacy_n / denominator) if denominator else None,
                "statistical_unit": "target-parent-triplet-training-manifest evaluation",
                "interpretation": "retrospective parent-identity exposure attribution",
            }
        )
    split_summary = pd.DataFrame(split_rows)

    global_counts = pd.concat(
        [
            target["repaired_global_category"].value_counts().rename_axis("exposure_category").reset_index(name="n_target_triplets").assign(reference="repaired_parent_identity_global_source"),
            target["legacy_global_category"].value_counts().rename_axis("exposure_category").reset_index(name="n_target_triplets").assign(reference="legacy_feature_store_parent_identity_global_source"),
        ],
        ignore_index=True,
    )
    cohort_sensitivity = pd.DataFrame(
        [
            cohort_row("legacy_feature_store_parent_identity", mapped["target_legacy"], "LEGACY_FEATURE_STORE_SENSITIVITY"),
            cohort_row("repaired_parent_identity", mapped["target_repaired"], "CURRENT_COHORT_IDENTITY_SENSITIVITY"),
        ]
    )

    if args.dry_run:
        print(
            json.dumps(
                {
                    "status": "dry_run_ok",
                    "n_manifests": len(manifest_adjudication),
                    "n_assessable": int((manifest_adjudication["claim_decision"] == "PERMIT").sum()),
                    "n_not_assessable": int(
                        (manifest_adjudication["claim_decision"] == "NOT_ASSESSABLE").sum()
                    ),
                    "target_repaired": len(target),
                },
                indent=2,
            )
        )
        return

    output.mkdir(parents=True, exist_ok=True)
    outputs = {
        "cohort_identity_sensitivity.csv": cohort_sensitivity,
        "global_parent_identity_exposure_counts.csv": global_counts,
        "manifest_parent_identity_mapping.tsv": parent_mapping,
        "manifest_claim_adjudication.tsv": manifest_adjudication,
        "component_parent_identity_exposure_by_manifest.csv": manifest_summary,
        "component_parent_identity_exposure_by_split.csv": split_summary,
        "component_parent_identity_transition_counts.csv": transitions,
        "frozen_cohort_parent_mapping_audit.tsv": pd.concat(audits, ignore_index=True),
    }
    output_hashes: dict[str, str] = {}
    for name, frame in outputs.items():
        path = output / name
        atomic_csv(frame, path, sep="\t" if name.endswith(".tsv") else ",")
        output_hashes[name] = sha256(path)

    meta = {
        "status": "complete_verified",
        "version": VERSION,
        "analysis_type": "NO_TRAINING_PARENT_IDENTITY_REAGGREGATION",
        "self_pair_policy": args.self_pair_policy,
        "n_target_repaired_triplets": int(len(target)),
        "n_unique_training_manifests": int(len(manifest_adjudication)),
        "n_parent_identity_assessable_manifests": int(
            (manifest_adjudication["claim_decision"] == "PERMIT").sum()
        ),
        "n_not_assessable_manifests": int(
            (manifest_adjudication["claim_decision"] == "NOT_ASSESSABLE").sum()
        ),
        "input_sha256": {name: sha256(path) for name, path in paths.items()},
        "output_sha256": output_hashes,
        "claim_boundary": (
            "Retrospective parent-identity exposure attribution. Legacy feature-store and repaired "
            "identity policies are distinct evaluation populations; neither is a portability estimate."
        ),
    }
    atomic_json(meta, output / "run_meta.json")
    (output / "_SUCCESS").write_text("complete_verified\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
