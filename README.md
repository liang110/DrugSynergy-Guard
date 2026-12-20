# DrugSynergy-Guard

DrugSynergy-Guard audits what a retrospective drug-synergy benchmark can establish. This **local v102 candidate** contains aggregate checks for one ALMANAC–O’Neil case. It is not a trained predictor, a full evidence archive or an approved public release.

## What can be checked?

In this case, 2,049 target–component evaluations changed exposure category when membership in a declared training list replaced membership in the overall source table. That is 18.85% of 10,870 evaluations with an exact source match, or 0.9763% of all 209,870 evaluations. Neither fraction is a prediction error rate.

The [verification directory](verification/v102/README.md) contains four summary tables, executable checks and tests with constructed inputs. From the repository root, use Python 3.11 with the standard library:

```text
cd verification/v102
python -E -s -S -B -X utf8 verify_aggregates.py
python -E -s -S -B -X utf8 -m unittest discover -s tests -v
```

The first command checks file integrity and aggregate arithmetic. The second tests the rule engine; it does not repeat the upstream experiments. Obtain the digest of the [verification manifest](verification/v102/SHA256SUMS) from an independent trusted source before relying on these files.

## Scope and sources

Study-specific sample IDs linked each archived model-table row to its aggregate row. The count differences do not identify reasons for exclusion. Individual identifiers, original study inputs, expression-derived eligibility tables, predictions and training manifests are not part of this package. Reconstructing individual links or recomputing prediction metrics requires additional authorised material.

See [data sources and attribution](verification/v102/README.md#sources-and-attribution) for DrugComb, ChEMBL, PubChem, RDKit and DepMap. Source licences apply to their respective materials. No additional project-wide licence or permission to redistribute third-party records is granted here. Release and hosting clearance are pending.
