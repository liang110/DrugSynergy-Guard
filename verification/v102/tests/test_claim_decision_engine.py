#!/usr/bin/env python3
"""Regression tests for the two-layer claim decision engine."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.claim_decision_engine import adjudicate, load_rules


class ClaimDecisionEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rules = load_rules(Path("config/claim_decision_rules_v1.json"))
        cls.complete = {
            "target_population_scope": "FEATURE_ELIGIBLE_REPAIRED_ONEIL",
            "identity_policy": "PARENT_IDENTITY_EXACT_NORMALIZED_TASK_LABEL",
            "component_exposure_complete": True,
            "reporting_functionals_complete": True,
            "prediction_manifest_hashes_complete": True,
            "training_manifest_hashes_complete": True,
            "all_components_unseen_drug_fraction": 0.8,
            "source_training_parent_self_pairs": 97,
            "prospective_case_freeze": False,
        }

    def test_artifact_fail_has_no_claim_decision(self) -> None:
        result = adjudicate(
            self.rules, "external_unseen_drug_performance", "FAIL", self.complete
        )
        self.assertEqual(result["artifact_status"], "FAIL")
        self.assertEqual(result["claim_decision"], "")

    def test_missing_required_evidence_is_not_assessable(self) -> None:
        evidence = dict(self.complete)
        del evidence["component_exposure_complete"]
        result = adjudicate(
            self.rules, "external_unseen_drug_performance", "PASS", evidence
        )
        self.assertEqual(result["claim_decision"], "NOT_ASSESSABLE")

    def test_broad_claim_is_downgraded(self) -> None:
        result = adjudicate(
            self.rules, "external_unseen_drug_performance", "PASS", self.complete
        )
        self.assertEqual(result["claim_decision"], "DOWNGRADE")
        self.assertIn("COMPONENT_EXPOSURE_HETEROGENEITY", result["reason_codes"])
        self.assertIn("RETROSPECTIVE_CASE", result["reason_codes"])

    def test_bounded_claim_is_permitted(self) -> None:
        result = adjudicate(
            self.rules,
            "bounded_retrospective_component_conditional_performance",
            "PASS",
            self.complete,
        )
        self.assertEqual(result["claim_decision"], "PERMIT")


if __name__ == "__main__":
    unittest.main(verbosity=2)
