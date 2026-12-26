"""Train one shared-weight model or run the matched ablation suite on two GPUs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--output', type=Path, default=HERE / 'outputs/train')
    p.add_argument('--config', type=Path, default=HERE / 'configs/experiments.json')
    p.add_argument('--variant', default='full')
    p.add_argument('--ablation', action='store_true', help='Train all seven matched configurations')
    p.add_argument('--gpus', type=int, nargs='+', default=[0, 1])
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--device', default='cuda', choices=['cuda', 'cpu', 'mps', 'auto'])
    initialization = p.add_mutually_exclusive_group()
    initialization.add_argument('--init-checkpoint', type=Path)
    initialization.add_argument('--continue-suite', type=Path, help='Continue each variant from its corresponding checkpoint')
    p.add_argument('--epochs', type=int)
    p.add_argument('--warmup-epochs', type=int)
    p.add_argument('--batch-size', type=int)
    p.add_argument('--workers', type=int)
    p.add_argument('--precision', choices=['fp32', 'bf16'])
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    cfg = json.loads(args.config.read_text())
    train = cfg['training'].copy()
    for key in ['epochs', 'warmup_epochs', 'batch_size', 'workers', 'precision']:
        value = getattr(args, key)
        if value is not None:
            train[key] = value
    if args.variant not in cfg['variants']:
        p.error('Unknown variant: ' + args.variant)
    if args.ablation and args.init_checkpoint:
        p.error('Matched ablations start from scratch to avoid pretrained-module confounding')
    if args.ablation and len(set(args.gpus)) != len(args.gpus):
        p.error('Specify distinct GPU IDs')
    if not args.dry_run:
        for dataset in ['OSDataset', 'RoadScene']:
            for modality in ['ir', 'vi']:
                folder = args.data_root / 'train' / dataset / modality
                if not folder.is_dir():
                    p.error('Missing training directory: ' + str(folder))
    if args.init_checkpoint and not args.init_checkpoint.is_file():
        p.error('Missing initialization checkpoint')

    if args.continue_suite:
        names = list(cfg['variants']) if args.ablation else [args.variant]
        for name in names:
            checkpoint = args.continue_suite / 'OSDataset' / name / 'latest.pt'
            if not checkpoint.is_file():
                p.error('Missing continuation checkpoint: ' + str(checkpoint))

    def fit(variant, gpu):
        flags = cfg['variants'][variant]
        stage = 'both' if flags['SDE'] and flags['DSR'] else 'encoder' if flags['SDE'] else 'decoder' if flags['DSR'] else ''
        env = dict(os.environ, RASC_JOINT_TRAIN='1', RASC_ROAD_FRACTION=str(train['road_fraction']),
                   RASC_CCR='0', RASC_SHARED_RESIDUAL='0', RASC_FREEZE_BACKBONE='0',
                   RASC_STAGE_REFINEMENT=stage, OMP_NUM_THREADS='4')
        command = [sys.executable, '-u', str(HERE / 'model/train_Fu.py'),
                   '--dataset', 'OSDataset', '--train_dataroot', str(args.data_root.resolve() / 'train'),
                   '--output_dir', str(args.output.resolve()), '--experiment', variant,
                   '--device', args.device, '--gpu', str(gpu), '--rmsc', train.get('input_calibration', 'off'),
                   '--fusion_type', 'baseline', '--interaction_type', 'complementary' if flags['CMI'] else 'baseline',
                   '--loss_type', 'reliability' if flags['RFL'] else 'baseline']
        mapping = dict(epochs='n_ep_Fu', workers='nThreads', batch_size='batch_size', crop_size='crop_size',
                       warmup_epochs='warmup_epochs', optimizer='optimizer', lr='lr', seed='seed', precision='precision',
                       structure_weight='structure_weight', gradient_weight='gradient_weight',
                       contrast_weight='contrast_weight', detail_weight='detail_weight', reliability_floor='reliability_floor')
        for name, option in mapping.items():
            if name not in train:
                continue
            command.extend(['--' + option, str(train[name])])
        command += ['--model_save_freq', '1', '--display_freq', '20']
        initial = (args.continue_suite / 'OSDataset' / variant / 'latest.pt') if args.continue_suite else args.init_checkpoint
        command += ['--fusion_checkpoint', str(initial.resolve())] if initial else ['--random_init']
        print(json.dumps(dict(variant=variant, gpu=gpu, command=command, modules=flags)), flush=True)
        if args.dry_run:
            return
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / (variant + '.log')).open('x') as log:
            subprocess.run(command, cwd=HERE, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        manifest = dict(variant=variant, modules=flags, training=train, command=command)
        if initial:
            import hashlib
            manifest['initial_checkpoint'] = str(initial.resolve())
            manifest['initial_sha256'] = hashlib.sha256(initial.read_bytes()).hexdigest()
        (args.output / (variant + '-provenance.json')).write_text(json.dumps(manifest, indent=2) + '\n')

    if args.ablation:
        variants = list(cfg['variants'])
        lanes = [variants[index::len(args.gpus)] for index in range(len(args.gpus))]
        def lane(gpu, names):
            for name in names:
                fit(name, gpu)
        with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
            futures = [pool.submit(lane, gpu, names) for gpu, names in zip(args.gpus, lanes)]
            for future in futures:
                future.result()
    else:
        fit(args.variant, args.gpu)


if __name__ == '__main__':
    main()
