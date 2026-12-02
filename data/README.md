# Data and scaffold splits

The original `B3DB_classification.tsv` contains 7,807 rows from the [B3DB classification data](https://github.com/theochem/B3DB/tree/main/B3DB). This repository keeps the exact snapshot used for the course project. The upstream database has since added records. The database authors distribute B3DB under [CC0 1.0](https://github.com/theochem/B3DB/blob/main/LICENSE). Its chemical measurements and BBB labels retain their original provenance in the source table's reference column. Please cite [Meng et al. (2021)](https://doi.org/10.1038/s41597-021-01069-5) when using these data.

| File | Purpose |
| --- | --- |
| `B3DB_classification.tsv` | Original classification data. The archived input SHA-256 is recorded in `preparation.json`. |
| `row_audit.tsv` | Maps source IDs to the cleaning outcome. Two rows failed parsing. Three repeated a retained standardized parent with the same BBB label. |
| `molecules_and_splits.tsv` | One row per retained compound, including its source ID, standardized parent, BBB label, scaffold, six physicochemical descriptors and train/validation/test assignment for each split. |
| `split_summary.tsv` | Per-role class, molecule and scaffold counts for each split. |
| `preparation.json` | Source, input checksum, seed, software version and preparation counts. |

The frozen table contains 7,802 compounds and 2,127 scaffold groups. Within a split, molecules with the same scaffold stay together. The three test panels have disjoint scaffolds, while the training sets overlap. Split 1 was the primary comparison. BBB+ is the positive class.

The [preparation script](../prepare_b3db.py) records how the frozen table was produced. The separate [fingerprint preparation script](../scripts/prepare.py) builds the radius-two, 2,048-bit Morgan fingerprint matrix. In the published [cache](../cache/fp.npz), the `source_id` array identifies the compound for each row of `fp`.
