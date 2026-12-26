# RASC-Fuse

One shared-weight model for aligned visible–infrared RoadScene pairs and optical–SAR OSDataset pairs. Based on [C2RF](https://github.com/QinglongYan-hub/C2RF).

The release has three top-level directories, `model`, `configs` and `results`. Use `train.py` for training and `validate.py` for inference, evaluation and shared-weight verification.

## Three functional modules

| Module | Expansion | Components and location |
|---|---|---|
| SDE | Scale-consistent Detail Enhancement | EDR residual consistency, after the encoder |
| CMI | Complementarity-guided Modality Interaction | CIG bounded gate corrections, inside feature fusion |
| RGR | Reliability-guided Reconstruction | DSR image refinement after the decoder, with RFL training supervision |

RFL is a loss, computed only during training. CCR and retired candidate architectures are excluded. State-dict parameter paths retain compatible encoder_refinement, decoder_refinement and Cross_ir_vi names so historical shared checkpoints can be loaded.

## Environment and data

```bash
conda activate useful
pip install -r requirements.txt
```

For RTX 5090, install the appropriate CUDA-enabled PyTorch build for your driver. The requirements include SciPy for the versioned metric implementation.

Provide prepared aligned pairs using this layout. Keep data and checkpoints outside the repository.

```text
/path/to/dataset/
  train/{RoadScene,OSDataset}/{ir,vi}/
  val/{RoadScene,OSDataset}/{ir,vi}/
  test/{RoadScene,OSDataset}/{ir,vi}/
```

`vi` holds visible/optical images, `ir` holds infrared/SAR images. Matched files have identical names and spatial sizes. Both domains share one architecture and weight file. The validator restores the input calibration flag saved in that checkpoint. When enabled, deterministic optical/SAR calibration applies to OSDataset; RoadScene retains its visible/infrared conversion. This preprocessing uses no additional learned weights. Training mixes both domains with RoadScene sampling fraction 0.25. Data preparation and evaluation splits must be completed before running.

## Train and ablate

```bash
# Train the complete three-module model jointly on both datasets.
python train.py --data-root /path/to/dataset --variant full --gpu 0

# Run matched baseline and all ablations across two GPUs.
python train.py --data-root /path/to/dataset --ablation --gpus 0 1

# Inspect commands without starting training.
python train.py --data-root /path/to/dataset --ablation --dry-run
```

The fixed schedule is 20 epochs, including three reconstruction epochs, batch 16, crop 256, AdamW, learning rate 1e-4, BF16 and seed 45. The comparison is a new matched training experiment, separate from the earlier selected checkpoint. Optional continuation accepts `--init-checkpoint`; use identical initialization and schedules for any continuation comparison. Without --continue-suite, the matched ablation command starts from scratch. The refinement stage continues each configuration from its corresponding first-stage checkpoint, preserving matched training exposure.

The primary comparison contains baseline, full, no_sde, no_cmi and no_rgr. Internal RGR comparisons also include no_dsr and no_rfl. All configuration flags are in `configs/experiments.json`. Checkpoints are written to `outputs/train/OSDataset/<variant>/latest.pt`; the parent dataset name reflects the joint trainer entry point. The checkpoint contains both domain names.

## Validate the exact shared weights

```bash
# Evaluate one checkpoint on BOTH domains.
python validate.py --data-root /path/to/dataset \
  --checkpoint /path/to/joint.pt --variant full --split test --gpu 0

# Evaluate the complete training suite using both GPUs and create comparison tables.
python validate.py --data-root /path/to/dataset \
  --suite-dir outputs/train --split val --gpus 0 1
python validate.py --data-root /path/to/dataset \
  --suite-dir outputs/train --split test --gpus 0 1
```

The validator infers the network configuration from checkpoint tensors and checks it against the selected variant. It rejects non-joint checkpoints, unexpected modules, changed checkpoint bytes, mismatched input fingerprints and nonfinite results. Both domain evaluations record the same SHA-256. No original experiment checkout or hardcoded server data path is needed.

Reported metrics are MI, SF, CC, SCD, SSIM, VIF and Qabf, all higher-is-better. CSV tables contain values and raw differences from baseline. Module tables compare full against the corresponding removal. A target of four improved metrics per domain is an experimental goal, assessed using validation data. Test results are reported after configuration choices.

## Comparison figures

Add `--plots` when validating a full model or suite to create up to twenty comparison panels per dataset. Pass `--baseline-output` if the baseline results are stored elsewhere. Figures use identical display ranges and crop coordinates, red ROI boxes, and local magnification. Original aspect ratios are preserved. Cases are selected by actual relative VIF and Qabf gains; mixed cases and local gains are explicitly recorded in selection_manifest.csv. Selection is disclosed and does not replace full-set evaluation.

To plot existing results without recomputing inference or metrics, use `python validate.py --plot-only --data-root /path/to/dataset --output outputs/evaluation --split test`.

## Matched refinement stage

The first stage uses the 20-epoch schedule in configs/experiments.json. After it completes, use the same training entry for the four-epoch refinement schedule, with declared loss weights and input calibration enabled for every configuration.

```bash
python train.py --data-root /path/to/dataset --ablation --gpus 0 1 --output outputs/phase1
python train.py --data-root /path/to/dataset --ablation --gpus 0 1 \
  --config configs/refinement.json --continue-suite outputs/phase1 --output outputs/phase2
python validate.py --data-root /path/to/dataset --suite-dir outputs/phase2 --split val --gpus 0 1
```

Choose model changes using validation results. Test evaluation follows the frozen configuration. The trainer writes an initialization hash and training configuration to each provenance JSON file. Phase-two checkpoints store four continuation epochs, following twenty first-stage epochs.

## Network complexity and inference latency

After other GPU workloads finish, run `python validate.py --checkpoint /path/to/joint.pt --profile --variant full --gpu 0`. Repeat with the baseline checkpoint and `--variant baseline`. The report measures raw-network FP32 latency on paired 256 by 256 inputs at batch one, using twenty warmups and one hundred synchronized measurements. Profiler FLOPs include supported operators. Input preprocessing, color conversion, disk I/O and metric computation are excluded.

## Results

[Matched baseline, external benchmarks and ablation tables](results/README.md)
