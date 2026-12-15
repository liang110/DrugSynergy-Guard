"""Offline consistency checks. Does not fit a model or re-create original predictions."""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean, median

from scripts.claim_decision_engine import adjudicate, load_rules

ROOT = Path(__file__).resolve().parent
if not __debug__:
    raise SystemExit("Run without -O: verification requires assertions.")


def digest(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def read(path, dicts=True):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as handle:
        factory = csv.DictReader if dicts else csv.reader
        return list(factory(handle, delimiter="\t" if str(path).endswith(".tsv") else ","))


def table(key):
    return read(f"tables/Table{key}.csv", False)[1:]


def evidence(name):
    return read("evidence/" + name)


def compare(values, raw, decimals):
    assert len(values) == len(raw)
    for a, b in zip(values, raw):
        assert abs(float(a) - float(b)) <= 0.500001 * 10**(-decimals), (a, b, decimals)


def inventory(private):
    sums = (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    paths = set()
    for entry in sums:
        expected, name = entry.split("  ", 1)
        path = (ROOT / name).resolve()
        assert ROOT in path.parents and "private" not in path.parts and name not in paths, name
        paths.add(name)
        assert digest(name) == expected, name
    assert {"metadata/TableS14.csv", "metadata/table_map.csv", "metadata/provenance.csv"} <= paths
    panels = read("metadata/figure_sources.csv")
    assert {"figures/" + p["file"] for p in panels} == {p for p in paths if p.startswith("figures/")}
    assert len({p["file"] for p in panels}) == 9
    for panel in panels:
        assert set(panel["source_or_display"].split(";")) <= paths, panel
    entries = read("metadata/TableS14.csv")
    assert len(entries) == len({r["file"] for r in entries}) == 32
    checked = 0
    for item in entries:
        name = item["relative_path"]
        if item["role"] == "PRIMARY local only":
            assert name == "private/row_level/target_component_exposure.csv"
            if not private:
                continue
        else:
            assert name in paths, name
        assert digest(name) == item["sha256"], name
        if item["rows"] != "object":
            assert len(read(name, False)) - 1 == int(item["rows"]), name
        checked += 1
    assert checked == 31 + int(private)
    mappings = read("metadata/table_map.csv")
    assert len(mappings) == 18
    for item in mappings:
        path = "tables/" + item["current_table"]
        assert path in paths and digest(path) == item["distributed_sha256"], path
        assert len(read(path, False)) == int(item["rows"]) + 1
        if private:
            assert digest("private/source_display/" + item["source_file"]) == item["source_sha256"]
    originals = {}
    for item in read("metadata/provenance.csv"):
        name = item["file"]
        assert "evidence/" + name in paths
        assert digest("evidence/" + name) == item["distributed_sha256"], name
        originals[name] = item["original_sha256"]
        if item["transformation"] == "none":
            assert item["distributed_sha256"] == originals[name]
        elif private:
            assert digest("private/unredacted/" + name) == originals[name]
    meta = json.loads((ROOT / "evidence/execution_metadata.json").read_text(encoding="utf-8"))
    originals["target_component_exposure.csv"] = next(
        x["sha256"] for x in entries if x["role"] == "PRIMARY local only")
    aliases = {"artifact_validation.tsv": "artefact_validation.tsv",
               "global_component_transition_counts.csv": "global_component_transitions.csv",
               "target_ensemble_exposure_summary.csv": "target_component_exposure.csv",
               "reporting_functional_pair_cluster_intervals.csv": "pair_composition_ranges.csv"}
    for name, original in meta["output_sha256"].items():
        assert originals[aliases.get(name, name)] == original, name
    assert digest("config/claim_decision_rules_v1.json") == meta["input_sha256"]["rules"]
    assert digest("scripts/run_132_repaired_oneil_end_to_end_audit.py") == meta["input_sha256"]["script"]
    assert not meta["retraining_performed"] and meta["target_n"] == 20987
    if private:
        targets = read("private/row_level/target_component_exposure.csv")
        keys = [t["prediction_triplet_key"] for t in targets]
        assert len(set(keys)) == len(keys) == 20987
        assert len({t["prediction_pair_key"] for t in targets}) == 583
        assert sum(t["all_components_unseen_drug"] == "True" for t in targets) == 16523
        assert Counter(t["global_category"] for t in targets) == {
            k: int(n) for k, n, pct in table("S4")}
        selection = Counter(int.from_bytes(hashlib.sha256(k.encode("utf-8")).digest()[:8], "big") % 10
                            for k in keys)
        assert [selection[i] for i in range(10)] == [2052, 2092, 2115, 2084, 2093,
                                                     2057, 2050, 2160, 2197, 2087]
        print("Local target keys: 20,987 unique; component selection recomputed without predictions.")
    print(f"Checksums: {len(paths)} files. Table S14: {checked}/32 (private={private}).")


def exposure():
    train = {x["fold"]: x for x in evidence("training_manifest_provenance.tsv")}
    assert len(train) == len(table("S3")) == 10
    for fold, n, test, inside, outside, unmapped, status in table("S3"):
        record = train[fold]
        assert int(n) + int(test) == 239613 and int(inside) + int(outside) == 97
        assert (n, inside) == (record["n_train_rows"], record["n_parent_self_pairs"])
        assert status == record["artifact_status"] == "PASS" and unmapped == record["n_unmapped_labels"] == "0"
    labels = {k: int(n) for k, n, pct in table("S4")}
    for cat, count, pct in table("S4"):
        compare([pct], [100 * int(count) / 20987], 2)
    assert sum(labels.values()) == 20987 and labels["one_drug_seen"] + labels["both_drugs_unseen"] == 16523
    counts = {k: Counter() for k in train}
    changed, new = Counter(), Counter()
    for r in evidence("global_component_transitions.csv"):
        f, g, c = (r[k] for k in ("fold", "global_category", "component_category"))
        n = int(r["n_target_manifest_evaluations"])
        counts[f][g] += n
        new[c] += n
        if g != c:
            assert (g, c) == ("exact_triplet_seen", "pair_seen_cell_seen_new_triplet")
            changed[f] += n
    assert all(x == labels for x in counts.values())
    assert sum(changed.values()) == 2049 and labels["exact_triplet_seen"] * 10 == 10870
    assert new["pair_seen_cell_seen_new_triplet"] == 2049 + 290
    assert len(table("S6")) == 10
    for f, n, moved, rate in table("S6"):
        assert int(n) == 20987 and int(moved) == changed[f]
        compare([rate], [int(moved) / int(n)], 4)
    assert sum(int(x[5].replace(",", "")) for x in table("S5")) == 149994
    assert sum(int(x[4].replace(",", "")) for x in table("S5")) == 839480
    print(f"10 components: {2049/10870:.2%} conditional; {2049/209870:.4%} pooled.")
    return new


def metrics(new):
    keys = ["mae", "rmse", "pcc", "spearman"]
    funcs = {"Component occurrence": "component_occurrence",
             "Deterministic component assignment": "frozen_component_assignment",
             "Deterministic assignment": "frozen_component_assignment",
             "Arithmetic-mean ensemble": "component_arithmetic_mean_ensemble"}
    cats = dict(zip(["Both drugs unseen", "Exact triplet seen", "Exactly one unseen",
                     "Pair and cell seen, new triplet", "Pair seen, new cell"],
                    ["both_drugs_unseen", "exact_triplet_seen", "one_drug_seen",
                     "pair_seen_cell_seen_new_triplet", "pair_seen_new_cell"]))
    primary = {}
    for number, source, size in [("2", "reporting_functional_metrics.csv", 6),
                                 ("S9", "component_exposure_stratified_metrics.csv", 20)]:
        data = evidence(source)
        lookup = {(r["model"], r["reporting_functional"], r.get("component_category")): r for r in data}
        assert len(lookup) == len(data) == len(table(number)) == size
        for row in table(number):
            model = "rf" if row[0].startswith("RF") else "deepdds"
            category = None if number == "2" else cats[row[2]]
            key = model, funcs[row[1]], category
            item = lookup.pop(key)
            n = int(re.search(r"\d+", row[-5].replace(",", ""))[0])
            assert n == int(item["n"]), key
            if category is None:
                primary[key[:2]] = item
                assert n == (209870 if key[1] == "component_occurrence" else 20987)
            elif key[1] == "component_occurrence":
                assert n == new[category]
            compare(row[-4:], [item[k] for k in keys], 3)
    for item in evidence("pair_composition_ranges.csv"):
        key = item["model"], item["reporting_functional"]
        seed = hashlib.sha256(("1.0.0::" + "::".join(key)).encode()).hexdigest()[:8]
        assert int(item["seed"]) == int(seed, 16)
        assert (item["n_clusters"], item["n_bootstrap"]) == ("583", "1000")
        compare([item[k] for k in keys[:3]], [primary[key][k] for k in keys[:3]], 10)
    for model in ("rf", "deepdds"):
        base = primary[model, "component_occurrence"]
        ens = primary[model, "component_arithmetic_mean_ensemble"]
        diff = [float(ens[k]) - float(base[k]) for k in keys[:3]]
        compare(diff, [-.0324, -.0720, .0020] if model == "rf" else [-.1787, -.3224, .0178], 4)
        print(model, "ensemble minus occurrence MAE/RMSE/PCC", [round(x, 7) for x in diff])
        if model == "deepdds":
            compare([100 * diff[-1] / float(base["pcc"])], [9.5974], 4)


def sensitivity():
    assigned = evidence("supporting_assignment_all_groups.csv")
    held = evidence("supporting_heldout_drug_all_groups.csv")
    assert len(assigned) == len(held) == len(table("S7")) == 36
    fields = ["q_0_025", "q_0_5", "q_0_975", "frozen_sha256_value",
              "lowest_legal_fold_value", "highest_legal_fold_value"]
    for group, metric, *values in table("S7"):
        name, seeds = group.split()
        model = {"Deep": "deepdds", "RF": "rf"}[name]
        p, m = seeds.split("/")
        item, = [r for r in assigned if (r["model"], r["partition_seed"], r["model_seed"], r["metric"])
                 == (model, p, m, metric.lower())]
        assert item["n_replicates"] == "1000"
        compare(values, [item[k] for k in fields], 4)
        assigned.remove(item)
    labels = {"drug-macro MAE": "mae_drug_macro", "record-weighted PCC": "pooled_pcc",
              "equal-drug RMSE": "rmse_equal_drug"}
    for model, metric, groups, draws, *values in table("S8"):
        subset = [r for r in held if r["model"] == model.lower() and r["metric"] == labels[metric]]
        assert len(subset) == int(groups) and all(r["n_replicates"] == draws == "2000" for r in subset)
        low = [float(r["range_low_2_5pct"]) for r in subset]
        high = [float(r["range_high_97_5pct"]) for r in subset]
        compare(values[:4], [median(low), median(high), min(low), max(high)], 3)
    support = read("support/metrics_long.csv")
    for model, expected in [("rf", [9.691, .322, 9.167, .421]), ("deepdds", [10.306, .284, 9.712, .372])]:
        observed = []
        for fn in ["entity_anchored_occurrence", "cross_fold_arithmetic_mean_ensemble"]:
            subset = [r for r in support if r["model"] == model and r["model_seed"] == "42"
                      and r["estimand"] == fn and r["seen_category"] == "one_unseen"]
            assert len(subset) == len({r["partition_seed"] for r in subset}) == 5
            observed.extend(mean(float(r[k]) for r in subset) for k in ["mae", "pcc"])
        compare(observed, expected, 3)
    prior = read("support/discordance_error_contrasts.csv")
    assert len(prior) == 20
    for k, n in [("mae", 17), ("rmse", 15), ("pcc", 8)]:
        assert sum(float(r["delta_" + k + "_discordant_minus_concordant"]) < 0 for r in prior) == n
    order = read("support/model_rank_sensitivity.csv")
    assert len(order) == 12 and sum(r["rank_changed"] == "True" for r in order) == 5
    print("Supporting assignment, held-out drug, five-partition and prior-cohort summaries agree.")


def decisions():
    rules = load_rules(ROOT / "config/claim_decision_rules_v1.json")
    saved = evidence("claim_decisions.tsv")
    assert len(saved) == 2
    for item in saved:
        inputs = {k: {"True": True, "False": False}.get(v, v) for k, v in item.items()}
        for name, converter in [("source_training_parent_self_pairs", int),
                                ("all_components_unseen_drug_fraction", float)]:
            inputs[name] = converter(inputs[name])
        outcome = adjudicate(rules, item["claim_id"], item["artifact_status"], inputs)
        assert all(item[k] == value for k, value in outcome.items()), item["claim_id"]
    cases = table("S10")
    assert len(cases) == 13 and all(r[1] == r[2] and r[3] == r[4] and r[6] == "True" for r in cases)
    print("Replayed two recorded decisions; checked 13 fixture records (not re-executed).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", action="store_true", help="Require the local-only evidence files.")
    inventory(parser.parse_args().private)
    metrics(exposure())
    sensitivity()
    decisions()
    print("PASS: scoped checks only; no independent prediction or validation.")
