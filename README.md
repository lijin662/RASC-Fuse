# RASC-Fuse

RASC-Fuse combines aligned visible and infrared images from RoadScene and optical and SAR images from OSDataset. **One checkpoint runs both datasets.** The model extends the fusion backbone of [C2RF](https://github.com/QinglongYan-hub/C2RF). It assumes registered pairs.

[Full checkpoint](https://github.com/lijin662/RASC-Fuse/releases/download/v1.0.0/RASC-Fuse.pt) · [All seven checkpoints](https://github.com/lijin662/RASC-Fuse/releases/tag/v1.0.0) · [Test results](results/benchmark7.csv) · [Ablations](results/test_comparison7.csv)

## Run the published model

Use a CUDA-enabled PyTorch build compatible with your GPU. The experiments ran on RTX 5090 GPUs in the `useful` environment. Replace the data path with your prepared dataset directory.

```bash
git clone --branch v1.0.0 https://github.com/lijin662/RASC-Fuse.git
cd RASC-Fuse
conda activate useful
python -m pip install -r requirements.txt
export DATA=/path/to/dataset
export RELEASE=https://github.com/lijin662/RASC-Fuse/releases/download/v1.0.0
curl -fL "$RELEASE/RASC-Fuse.pt" -o RASC-Fuse.pt
grep '  RASC-Fuse.pt$' results/checksums.txt | sha256sum -c -
python validate.py --checkpoint RASC-Fuse.pt --data-root "$DATA" --split test --gpu 0
```

The command evaluates both domains sequentially and saves images, per-pair metrics and the shared checkpoint record under `outputs/evaluation/test/full/`. Use `--device cpu` for CPU inference. The release contains inference weights. Optimizer and random state are excluded.

## Data layout

Only the requested split is needed for evaluation. Each pair must have the same filename and spatial dimensions. Datasets are excluded from the repository.

```text
dataset/
  test/
    RoadScene/
      vi/      # visible
      ir/      # infrared
    OSDataset/
      vi/      # optical
      ir/      # SAR
  val/         # same structure
  train/       # same structure
```

| Dataset | Train | Validation | Test |
|---|---:|---:|---:|
| RoadScene | 176 | 22 | 23 |
| OSDataset | 8,044 | 952 | 1,696 |

The checkpoint enables deterministic optical contrast adjustment and local SAR smoothing for OSDataset. RoadScene uses the uncalibrated inputs. Both domains then use the same luminance network and parameters.

## Test results

All seven metrics are higher-is-better. The baseline uses the jointly retrained C2RF fusion backbone under the same training schedule.

| Dataset | Model | MI | SF | CC | SCD | SSIM | VIF | Qabf |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RoadScene | Baseline | 2.7467 | 14.1748 | 0.5255 | 1.4603 | 0.7081 | 0.5878 | 0.5770 |
| RoadScene | RASC-Fuse | 2.7622 | 14.6597 | 0.5688 | 1.6824 | 0.7130 | 0.6331 | 0.5980 |
| OSDataset | Baseline | 2.3084 | 41.9050 | 0.6153 | 1.4200 | 0.5234 | 0.5745 | 0.6907 |
| OSDataset | RASC-Fuse | 2.5651 | 42.6250 | 0.6252 | 1.5614 | 0.5364 | 0.6213 | 0.7014 |

See [all five methods and evaluation notes](results/README.md). These single-seed results are exploratory. Earlier development rounds also evaluated these test sets.

## Three modules

| Module | Location and operation | Removal |
|---|---|---|
| [SDE](model/modules/sde.py) · Scale-consistent Detail Enhancement | After encoding, compare fine and coarse detail directions and weight the residual by local band energy. | no_sde |
| [CMI](model/modules/cmi.py) · Complementarity-guided Modality Interaction | Inside fusion, adjust the two attention gates using normalized features and local activity. The final correction varies continuously with input texture. | no_cmi |
| [RGR](model/modules/rgr.py) · Reliability-guided Reconstruction | Refine the decoded luminance and apply reliability-guided supervision during training. | no_rgr |

The additional `no_dsr` and `no_rfl` experiments remove the RGR refinement and training loss separately. The loss adds no inference layer.

## Reproduce all seven evaluations

```bash
mkdir -p outputs/weights
for variant in full baseline no_sde no_cmi no_rgr no_dsr no_rfl; do
  asset="$variant.pt"
  if [ "$variant" = full ]; then asset=RASC-Fuse.pt; fi
  mkdir -p "outputs/weights/OSDataset/$variant"
  curl -fL --retry 3 "$RELEASE/$asset" -o "outputs/weights/$asset" || exit 1
done
(cd outputs/weights && sha256sum -c ../../results/checksums.txt) || exit 1
for variant in full baseline no_sde no_cmi no_rgr no_dsr no_rfl; do
  asset="$variant.pt"
  if [ "$variant" = full ]; then asset=RASC-Fuse.pt; fi
  mv "outputs/weights/$asset" "outputs/weights/OSDataset/$variant/latest.pt"
done
python validate.py --suite-dir outputs/weights --data-root "$DATA" --split val --gpus 0 1
python validate.py --suite-dir outputs/weights --data-root "$DATA" --split test --gpus 0 1 --plots
```

Use `--gpus 0` for a single GPU. The directory `OSDataset/<variant>/latest.pt` follows the joint trainer's naming convention. Each file serves both datasets. The validator checks weights and source fingerprints and writes tables to `outputs/reports/`. Plots show up to 20 selected cases per domain with the same display scale and zoom regions. Selection favors VIF and Qabf gains and is documented in the figure manifest.

## Train from scratch

Run all three stages in sequence. Each variant continues from its own checkpoint. For just the main model replace `--ablation --gpus 0 1` with `--variant full --gpu 0` in each training command.

```bash
python train.py --data-root "$DATA" --ablation --gpus 0 1 --output outputs/stage1
python train.py --data-root "$DATA" --ablation --gpus 0 1 --config configs/refinement.json --continue-suite outputs/stage1 --output outputs/stage2
python train.py --data-root "$DATA" --ablation --gpus 0 1 --config configs/detail.json --continue-suite outputs/stage2 --output outputs/stage3
python validate.py --data-root "$DATA" --suite-dir outputs/stage3 --split val --gpus 0 1
```

Stage 1 uses 20 epochs including three reconstruction epochs. Stage 2 refines for four epochs with optical/SAR calibration. Stage 3 adapts SDE and CMI for two epochs. The schedule uses AdamW, BF16, seed 45, batch 16, 256-pixel crops and a RoadScene sampling fraction of 0.25. Use fresh output directories for new runs.

The published forward pass adds fixed feature corrections selected on validation after training. SDE applies a 0.004 high-pass residual to the interaction inputs. CMI applies a texture-dependent contrast and modality correction followed by a 0.014 high-pass residual. Its confidence falls from one to zero as mean absolute horizontal input differences increase from 0.012 to 0.024. These operations introduce no additional learned weights. Use the release code together with the release weights.

## Profile

```bash
python validate.py --profile --checkpoint RASC-Fuse.pt --variant full --gpu 0
```

See [measured complexity](results/complexity.csv) for supported-operation FLOPs and shared-GPU timing. Generated outputs are ignored by Git.
