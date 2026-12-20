# v102 | Aggregate verification

This local subset checks arithmetic and rule behaviour in one retrospective ALMANAC–O’Neil case. It does not establish clinical validity, portability, the identity of the original fitted models or permission to redistribute data.

## Run offline

Use Python 3.11 and its standard library from this directory. Keep additional files and environments outside it. Compare the SHA-256 digest of SHA256SUMS to a separately trusted digest before executing code. The manifest checks nine payloads; it does not authenticate the publisher or cover the repository root.

```text
python -E -s -S -B -X utf8 verify_aggregates.py
python -E -s -S -B -X utf8 -m unittest discover -s tests -v
```

Expect an aggregate PASS and four successful rule tests. If any check fails, stop and compare the inventory against the authorised copy.

## What the four summaries describe

| File | Unit and interpretation |
|---|---|
| [Study linkage counts](evidence/linkage_counts.csv) | Two study totals. Each source or target ID matched one aggregate ID within its own study. The remaining 59,857 ALMANAC and 1,749 O’Neil aggregate IDs are set differences, not documented reasons for exclusion. |
| [Exposure by fold](evidence/component_exposure_by_fold.csv) | Each of ten declared lists contributes 20,987 target–component evaluations. These are not independent targets. |
| [Category transitions](evidence/global_component_transitions.csv) | Six non-empty combinations per fold. The 2,049 changes are counted among 10,870 exact source matches and among 209,870 pooled evaluations. |
| [Selection counts](evidence/target_selection_contrast.csv) | Under the declared assignment, the seen-pair, seen-cell, new-triplet category retained 29 targets and added 197, giving 226. The drug-level boundary was 16,523 of 20,987 targets. |

The aggregate dataset label names the resource, while the model tables name the studies. Membership was checked by study and sample ID, not by requiring those resource labels to match. The files here contain neither sample identifiers nor row-level linkage. No separate feature-eligibility audit, expression values, individual drug identifiers, model predictions, performance reconstruction or fitting are included. The [rules](config/claim_decision_rules_v1.json) retain their original schema. The [unit tests](tests/test_claim_decision_engine.py) use constructed inputs, not the original execution records.

## Sources and attribution

- **Screening data.** Jing Tang, [DrugComb v1.5 archive](https://zenodo.org/records/15235991), *DrugComb update: a more comprehensive drug sensitivity data repository and analysis portal*, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See also [Zheng et al., 2021](https://doi.org/10.1093/nar/gkab438). The project selected the ALMANAC and ONEIL studies, filtered Loewe scores, grouped records, calculated medians and summarised linkage and exposure. The counts are project outputs, not copies of the underlying tables.
- **Chemical identity.** The identity audit used project structures linked to [ChEMBL](https://www.ebi.ac.uk/chembl/) identifiers and additional [PubChem](https://pubchem.ncbi.nlm.nih.gov/docs/downloads) records, with parent standardisation using [RDKit](https://www.rdkit.org/). ChEMBL identifies [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) for its database. PubChem records can have contributor-specific terms. Neither structures nor parent-key rosters are distributed.
- **Feature provenance.** We acknowledge [DepMap: The Cancer Dependency Map Project at Broad Institute](https://depmap.org/portal/). The archived expression and annotation sources were identified as DepMap Public 25Q2 (OmicsExpressionProteinCodingGenesTPMLogp1.csv; [portal terms](https://depmap.org/portal/terms/)) and Broad DepMap [22Q2 Public, version 2](https://doi.org/10.6084/m9.figshare.19700056.v2) (sample_info.csv; [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), respectively. Identification of archived files does not prove which bytes were used when fitting. The 22Q2 licence is not attributed to 25Q2.

These notices do not assign a common licence to software, data and project outputs. This is a local candidate pending rights review.
