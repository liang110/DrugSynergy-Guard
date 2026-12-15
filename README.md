# DrugSynergy-Guard

This working repository is a **retrospective claim audit** of one ALMANAC–O'Neil benchmark case. It contains a verification subset, not a new predictor, a prospective validation or a copy of the full training environment.

## Run the checks

From this directory, with Python 3.10+ and its standard library:

```sh
python -B verify.py
python -B -m unittest discover -s tests -v
```

The first command checks SHA256SUMS, the display inventory, exposure counts, functional and category metrics, selected supporting summaries and the two recorded claim decisions. It checks the expected and observed outcomes in Table S10; it **does not** execute that original fixture suite. Four separate decision-engine tests exercise the stop rule, a missing-evidence scenario, a bounded request and a broader request. File checksums detect drift relative to this snapshot, not the authenticity of the upstream data.

On the source workstation only, `python -B verify.py --private` also checks the local-only Table S14 entry, the original display CSVs and the four pre-redaction metadata files. The ordinary check verifies 31 inventory entries and explicitly excludes the one local-only entry. The copied Word documents are excluded from version control and are not required for these commands.

## How to read the evidence

- Start with [Table S14](metadata/TableS14.csv). The two printed hash lines in each Word cell are joined in this machine-readable inventory. The inventory excludes itself. [Table map](metadata/table_map.csv) links the 18 current display tables to the retained source display files by topic and digest. Display tables are for reading, not for reconstructing a full-precision difference.
- [Figure sources](metadata/figure_sources.csv) maps the four main and five supplementary images to evidence or display summaries by panel. Images are the embedded originals. This is not a full plotting pipeline.
- `evidence/` contains retained case results and supporting group summaries. [Provenance](metadata/provenance.csv) distinguishes original from distributed hashes; four files omit machine-specific path columns. The unmodified execution metadata names four outputs differently: artifact_validation.tsv → artefact_validation.tsv; global_component_transition_counts.csv → global_component_transitions.csv; reporting_functional_pair_cluster_intervals.csv → pair_composition_ranges.csv; target_ensemble_exposure_summary.csv → target_component_exposure.csv (local only).
- `config/` and `scripts/claim_decision_engine.py` contain the decision rules and implementation. Other archived scripts in `scripts/` and `support/code/` retain original filenames, internal identifiers and assumptions about the upstream directory tree. They are provenance references, not standalone entry points. Only the two commands above and the local check are intended for this subset.
- `support/` includes leave-drug summaries and separate prior-cohort contrasts. The latter are not primary performance estimates.

The same 2,049 exposure changes have two denominators: 10,870 globally exact-triplet-seen evaluations and 209,870 pooled evaluations. They are not prediction errors. The category of 2,339 evaluations includes 290 with unchanged attribution. Comparing those category summaries cannot isolate the effect of changing exposure. A change from occurrence scoring to an ensemble changes the statistical object, not the fitted algorithm.

## Before making anything public

This is a local preparation area, with no permission to redistribute implied. Review ownership, upstream data and code terms, image rights and journal policies; choose a license only after clearance. Keep `private/` out of the index (never force-add it). Review the actual Git file list and any future changes for sensitive fields. Do not upload raw screens, individual predictions, private manifests, author documents or credentials.

Full replay would require separately authorised source and target products, component manifests, original per-component predictions, mapping records and their software environment. The 239,613-record source and the independently harmonised ALMANAC groups have no retained row-level crosswalk. A successful check cannot recover that link or establish prospective performance, independent adjudication or broad applicability.
