#!/usr/bin/env python3
"""Deterministic two-layer claim-state evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


OPERATORS = {
    "equal": lambda observed, expected: observed == expected,
    "not_equal": lambda observed, expected: observed != expected,
    "less_than": lambda observed, expected: observed < expected,
    "greater_than": lambda observed, expected: observed > expected,
}


def load_rules(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != "1.0.0":
        raise ValueError(f"unsupported claim rule schema: {payload.get('schema_version')}")
    return payload


def adjudicate(
    rules: dict[str, Any],
    claim_id: str,
    artifact_status: str,
    evidence: dict[str, Any],
) -> dict[str, Any]:
    if artifact_status not in {"PASS", "FAIL"}:
        raise ValueError(f"invalid artifact status: {artifact_status}")
    if artifact_status == "FAIL":
        return {
            "claim_id": claim_id,
            "artifact_status": "FAIL",
            "claim_decision": "",
            "reason_codes": "ARTIFACT_VALIDATION_FAILED",
            "admissible_wording": "",
        }

    specification = rules["claims"][claim_id]
    missing = [
        field
        for field in specification["required_evidence"]
        if field not in evidence or evidence[field] is None or evidence[field] == ""
    ]
    false_completeness = [
        field
        for field in specification["required_evidence"]
        if field.endswith("_complete") and evidence.get(field) is not True
    ]
    if missing or false_completeness:
        reasons = [f"MISSING_{field.upper()}" for field in missing]
        reasons.extend(f"INCOMPLETE_{field.upper()}" for field in false_completeness)
        return {
            "claim_id": claim_id,
            "artifact_status": "PASS",
            "claim_decision": "NOT_ASSESSABLE",
            "reason_codes": ";".join(sorted(set(reasons))),
            "admissible_wording": specification["not_assessable_wording"],
        }

    downgrade_reasons: list[str] = []
    for condition in specification.get("downgrade_if", []):
        field = condition["field"]
        if field not in evidence or evidence[field] is None:
            return {
                "claim_id": claim_id,
                "artifact_status": "PASS",
                "claim_decision": "NOT_ASSESSABLE",
                "reason_codes": f"MISSING_{field.upper()}",
                "admissible_wording": specification["not_assessable_wording"],
            }
        operator = OPERATORS.get(condition["operator"])
        if operator is None:
            raise ValueError(f"unsupported operator: {condition['operator']}")
        if operator(evidence[field], condition["value"]):
            downgrade_reasons.append(condition["reason_code"])

    decision = "DOWNGRADE" if downgrade_reasons else "PERMIT"
    wording_key = "downgraded_wording" if downgrade_reasons else "permit_wording"
    return {
        "claim_id": claim_id,
        "artifact_status": "PASS",
        "claim_decision": decision,
        "reason_codes": ";".join(downgrade_reasons) if downgrade_reasons else "ALL_REQUIRED_CONDITIONS_MET",
        "admissible_wording": specification[wording_key],
    }
