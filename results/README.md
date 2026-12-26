# Experiment records

| Split | Dataset | Full vs baseline | Full vs w/o SDE | Full vs w/o CMI | Full vs w/o RGR |
|---|---|---:|---:|---:|---:|
| Validation | RoadScene | 7/7 | 4/7 | 5/7 | 7/7 |
| Validation | OSDataset | 7/7 | 4/7 | 4/7 | 7/7 |
| Test | RoadScene | 7/7 | 4/7 | 5/7 | 7/7 |
| Test | OSDataset | 7/7 | 5/7 | 5/7 | 7/7 |

Counts are strict improvements in dataset means. RoadScene CMI improves SF, CC, SCD, VIF and Qabf while MI and SSIM decrease. A count does not measure effect size or significance. RoadScene has only 23 test pairs.

- [Test comparison](test_comparison7.csv) and [validation comparison](val_comparison7.csv) contain means and variant-minus-baseline differences.
- [Test contributions](test_module_contributions7.csv) and [validation contributions](val_module_contributions7.csv) use full minus the named removal. The four-metric target is descriptive.
- [Five-model benchmark](benchmark7.csv) includes prior IFCNN, CDDFuse and SeAFusion runs with matching input fingerprints, sample counts and metric protocol. Training budgets and pretraining differ. Only the internal baseline and ablations use a controlled joint schedule.
- [Checkpoint mapping](checkpoints.csv) links original experiment files to inference exports. All seven exports were checked for tensor equality. The full export reproduced both test means exactly across all seven metrics. Comparison tables list release hashes. [Download checksums](checksums.txt) cover all seven inference files.
- [Performance](complexity.csv) uses two 1 × 1 × 256 × 256 FP32 tensors, batch one, 20 warmups and 100 synchronized passes on a shared RTX 5090. Throughput is 1000 divided by median milliseconds. Supported-operation FLOPs exclude uncounted operations. Timing excludes preprocessing, I/O, color conversion and metrics.

The evaluation reports seven metrics from the c2rf-gray12-v1 protocol. External benchmark values are rounded to six decimal places. The ablations use full-precision server summaries. One seed was used. Earlier development used the same test sets. The final CMI constants were selected on validation and frozen for the reported test run.
