# Shared-checkpoint evaluation

The matched baseline is a jointly retrained C2RF fusion backbone with all three extensions disabled. Every variant uses a single checkpoint across both datasets. All variants use the same OS input calibration in the refinement stage. The evaluation uses aligned pairs without output calibration.

| Test set | Pairs | Full vs baseline | Full vs w/o SDE | Full vs w/o CMI | Full vs w/o RGR |
|---|---:|---:|---:|---:|---:|
| RoadScene | 23 | 7/7 | 3/7 | 4/7 | 7/7 |
| OSDataset | 1696 | 7/7 | 1/7 | 2/7 | 7/7 |

Counts indicate strictly higher dataset means. RGR gives the most consistent gains. SDE and CMI show trade-offs, especially on optical–SAR data. Single seed (45), no significance claims. The test sets were used in previous development rounds. The current configuration was frozen before its test evaluation.

See [test comparison](test_comparison7.csv), [module contributions](test_module_contributions7.csv) and [external benchmark](benchmark7.csv). The latter reuses prior IFCNN, SeAFusion and CDDFuse evaluations with identical sample fingerprints, counts and metric protocol. Training budgets and pretraining can differ across external methods. Only the matched baseline and RASC-Fuse ablations are controlled retrainings. The no_dsr and no_rfl rows isolate the reconstruction head and training loss within RGR.

The CSVs reproduce server means to six decimal places. Differences use those rounded means. The metric protocol is c2rf-gray12-v1 with seven reported metrics. The complexity table uses FP32 paired 256 × 256 inputs, batch one, 20 warmups and 100 timed passes on a shared RTX 5090. Concurrent workloads can affect latency. Only supported operations count toward FLOPs. Throughput is the reciprocal of median latency.
