"""Offline checks of the archived aggregate arithmetic, not a replay of individual records."""
import csv
import hashlib
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HEADERS = {
    "linkage_counts": "study,aggregate_ids,model_ids,shared_unique_ids,aggregate_only,model_only",
    "component_exposure_by_fold": "fold,n_target_manifest_evaluations,n_reclassified,reclassified_rate",
    "global_component_transitions": "fold,global_category,component_category,n_target_manifest_evaluations",
    "target_selection_contrast": "criterion,archived_targets,global_targets,assigned_targets,retained_targets,added_targets,removed_targets",
}
EXPECTED = {"README.md", "verify_aggregates.py", "config/claim_decision_rules_v1.json",
            "scripts/claim_decision_engine.py", "tests/test_claim_decision_engine.py"}
EXPECTED.update("evidence/" + key + ".csv" for key in HEADERS)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inventory():
    allowed = EXPECTED | {"SHA256SUMS"}
    found = set()
    for path in ROOT.rglob("*"):
        require(not path.is_symlink() and path.resolve() == path, "Links are not allowed")
        name = path.relative_to(ROOT).as_posix()
        if path.is_dir():
            require(name in {"config", "evidence", "scripts", "tests"}, "Unexpected directory")
        else:
            require(path.is_file() and name in allowed, "Unexpected file")
            found.add(name)
    require(found == allowed, "Incomplete verification directory")
    seen = set()
    for row in (ROOT / "SHA256SUMS").read_text(encoding="utf8").splitlines():
        checksum, name = row.split("  ", 1)
        require(name in EXPECTED and name not in seen, "Invalid manifest member")
        require(re.fullmatch("[0-9a-f]{64}", checksum), "Invalid digest")
        require(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == checksum, "Digest mismatch: " + name)
        seen.add(name)
    require(seen == EXPECTED, "Manifest coverage")


def table(key):
    with (ROOT / "evidence" / (key + ".csv")).open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source)
        columns = HEADERS[key].split(",")
        require(next(reader) == columns, "Unexpected fields: " + key)
        for row in reader:
            require(len(row) == len(columns) and all(row), "Invalid fields: " + key)
            yield row


def counts(key, expected):
    observed = {}
    for label, *values in table(key):
        require(label not in observed, "Duplicate group: " + key)
        observed[label] = tuple(map(int, values))
    require(observed == expected, "Count mismatch: " + key)


def verify():
    inventory()
    counts("linkage_counts", {"ALMANAC": (299470, 239613, 239613, 59857, 0),
                              "ONEIL": (22736, 20987, 20987, 1749, 0)})
    pair = "pair_seen_cell_seen_new_triplet"
    exact = "exact_triplet_seen"
    counts("target_selection_contrast", {
        pair: (20987, 29, 226, 29, 197, 0),
        "at_least_one_drug_unseen": (20987, 16523, 16523, 16523, 0, 0),
    })
    transitions = {str(i): {} for i in range(10)}
    for fold, before, after, n in table("global_component_transitions"):
        require(fold in transitions and (before, after) not in transitions[fold], "Invalid fold or transition")
        require(int(n) > 0, "Non-positive transition count")
        transitions[fold][before, after] = int(n)
    seen = set()
    changed = conditional = total = 0
    for fold, denom, reclassified, rate in table("component_exposure_by_fold"):
        require(fold in transitions and fold not in seen, "Invalid or duplicate fold")
        seen.add(fold)
        c = transitions[fold]
        n, x = int(denom), int(reclassified)
        require(n == sum(c.values()) == 20987, "Fold denominator")
        require(math.isclose(float(rate), x / n, rel_tol=0, abs_tol=1e-12), "Fold fraction")
        require(c == {
            (exact, exact): 1087 - x, (exact, pair): x, (pair, pair): 29,
            ("one_drug_seen", "one_drug_seen"): 11231,
            ("both_drugs_unseen", "both_drugs_unseen"): 5292,
            ("pair_seen_new_cell", "pair_seen_new_cell"): 3348,
        }, "Transition cells")
        changed += x
        conditional += c[exact, exact] + c[exact, pair]
        total += n
    require(seen == set(transitions) and (changed, conditional, total) == (2049, 10870, 209870), "Totals")
    print(f"PASS: {len(EXPECTED)} payloads; 4 summaries; {changed}/{conditional} = {changed/conditional:.2%}; "
          f"{changed}/{total} = {changed/total:.4%}.")
    print("No individual linkage replay, feature audit, prediction recalculation or model fitting.")


if __name__ == "__main__":
    verify()
