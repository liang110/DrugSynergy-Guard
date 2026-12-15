#!/usr/bin/env python3
"""Corrected launcher for the repaired parent-identity exposure audit."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import run_127_repaired_identity_exposure as implementation


def find_column(columns: list[str], candidates: list[str]) -> str:
    """Choose the first compatible column according to explicit precedence."""
    for candidate in candidates:
        if candidate in columns:
            return candidate
    raise ValueError(f"expected one of {candidates}, observed none in {columns}")


def map_entities(
    path: Path,
    mapping: dict[str, str],
    evidence: dict[str, str],
    canonical: set[str],
    self_pair_policy: str,
) -> tuple[pd.DataFrame | None, pd.DataFrame, dict[str, Any]]:
    """Map labels fail-closed and collapse duplicate semantic exposure keys."""
    frame = implementation.read_entity_frame(path)
    labels = sorted(set(frame["drug_a_raw"].astype(str)) | set(frame["drug_b_raw"].astype(str)))
    rows: list[dict[str, Any]] = []
    resolved: dict[str, str] = {}
    for label in labels:
        parent, status, basis = implementation.resolve_label(label, mapping, evidence, canonical)
        rows.append(
            {
                "source_file": str(path),
                "display_label": label,
                "normalised_label": implementation.normalise(label),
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
        "n_duplicate_parent_triplets_collapsed_for_exposure": 0,
    }
    if unresolved:
        summary.update(
            artifact_status="PASS",
            claim_decision="NOT_ASSESSABLE",
            reason_code="UNRESOLVED_PARENT_IDENTITY",
        )
        return None, audit, summary

    frame["drug_a"] = frame["drug_a_raw"].astype(str).map(resolved)
    frame["drug_b"] = frame["drug_b_raw"].astype(str).map(resolved)
    frame["drug_low"] = np.minimum(
        frame["drug_a"].to_numpy(dtype=object), frame["drug_b"].to_numpy(dtype=object)
    )
    frame["drug_high"] = np.maximum(
        frame["drug_a"].to_numpy(dtype=object), frame["drug_b"].to_numpy(dtype=object)
    )
    self_pair = frame["drug_low"].eq(frame["drug_high"])
    if self_pair.any() and self_pair_policy == "error":
        raise RuntimeError(f"{path} contains {int(self_pair.sum())} parent-identity self-pairs")
    if self_pair_policy == "exclude":
        summary["n_self_pairs_removed"] = int(self_pair.sum())
        frame = frame.loc[~self_pair].copy()

    frame["cell_key"] = frame["cell_raw"].map(implementation.normalise)
    frame["pair_key"] = frame["drug_low"] + "\t" + frame["drug_high"]
    frame["triplet_key"] = frame["pair_key"] + "\t" + frame["cell_key"]
    duplicate_triplets = int(frame["triplet_key"].duplicated().sum())
    summary["n_duplicate_parent_triplets_collapsed_for_exposure"] = duplicate_triplets
    if duplicate_triplets:
        frame = frame.drop_duplicates("triplet_key", keep="first").copy()

    summary.update(
        artifact_status="PASS",
        claim_decision="PERMIT",
        reason_code="ALL_LABELS_UNIQUELY_MAPPED",
        n_rows_after_self_pair_policy=int(len(frame)),
    )
    return frame, audit, summary


if __name__ == "__main__":
    implementation.VERSION = "1.1.0"
    implementation.find_column = find_column
    implementation.map_entities = map_entities
    implementation.main()
