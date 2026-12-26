"""Evaluate both datasets using identical checkpoint bytes and report seven metrics."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
METRICS = ['MI', 'SF', 'CC', 'SCD', 'SSIM', 'VIF', 'Qabf']
DATASETS = ['RoadScene', 'OSDataset']


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(root, variants, split, output):
    records = [json.loads((root / split / variant / 'shared_checkpoint.json').read_text()) for variant in variants]
    rows, contribution = [], []
    for record in records:
        assert record['datasets'] == DATASETS and len(record['evaluations']) == 2
        assert sha256(Path(record['checkpoint'])) == record['sha256'], 'Checkpoint changed after evaluation'
        assert all(r['checkpoint_sha256'] == record['sha256'] for r in record['evaluations'])
    for dataset in DATASETS:
        base = next(r for r in records if r['variant'] == 'baseline')
        base_metrics = next(x for x in base['evaluations'] if x['dataset'] == dataset)
        for record in records:
            current = next(x for x in record['evaluations'] if x['dataset'] == dataset)
            assert current['source_fingerprint'] == base_metrics['source_fingerprint']
            assert current['pairs'] == base_metrics['pairs'] and current['protocol'] == base_metrics['protocol']
            assert all(math.isfinite(current['mean'][key]) for key in METRICS)
            rows.append(dict(dataset=dataset, variant=record['variant'], pairs=current['pairs'],
                             checkpoint_sha256=record['sha256'], **current['mean'],
                             **{'delta_' + key: current['mean'][key] - base_metrics['mean'][key] for key in METRICS}))
        full = next(r for r in rows if r['dataset'] == dataset and r['variant'] == 'full')
        for module, variant in [('SDE', 'no_sde'), ('CMI', 'no_cmi'), ('RGR', 'no_rgr'), ('RGR / refinement', 'no_dsr'), ('RGR / loss', 'no_rfl')]:
            removed = next(r for r in rows if r['dataset'] == dataset and r['variant'] == variant)
            delta = {key: full[key] - removed[key] for key in METRICS}
            count = sum(value > 0 for value in delta.values())
            contribution.append(dict(dataset=dataset, module=module, improved=count, target_met=count >= 4, **delta))
    output.mkdir(parents=True, exist_ok=True)
    for name, values in [('comparison7', rows), ('module_contributions7', contribution)]:
        with (output / (split + '_' + name + '.csv')).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0])); writer.writeheader(); writer.writerows(values)
    text = ['# ' + split + ' results', '', 'All metrics are higher-is-better. Deltas are configuration minus baseline.', '']
    for dataset in DATASETS:
        text += ['## ' + dataset, '', '| Model | ' + ' | '.join(METRICS) + ' |', '|---|' + '---:|' * len(METRICS)]
        for row in rows:
            if row['dataset'] == dataset:
                text.append('| ' + row['variant'] + ' | ' + ' | '.join(f'{row[k]:.6f}' for k in METRICS) + ' |')
        text.append('')
    (output / (split + '_REPORT.md')).write_text('\n'.join(text) + '\n')


def profile_checkpoint(checkpoint, device_name, gpu, output):
    """Measure raw-network FP32 latency and supported-operator profiler FLOPs."""
    import statistics
    import time
    import torch
    sys.path.insert(0, str(HERE / 'model'))
    from utils.device import resolve_device
    from utils.fusion import FusionModel
    digest = sha256(checkpoint)
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    state = saved['model']
    encoder = any(k.startswith('fusion.encoder_refinement.') for k in state)
    decoder = any(k.startswith('fusion.decoder_refinement.') for k in state)
    os.environ['RASC_STAGE_REFINEMENT'] = 'both' if encoder and decoder else 'encoder' if encoder else 'decoder' if decoder else ''
    interaction = 'complementary' if any(k.startswith('fusion.Cross_ir_vi.correction.') for k in state) else 'baseline'
    device = resolve_device(device_name, gpu)
    os.environ['RASC_FEATURE_MODE'] = 'inference'
    model = FusionModel('baseline', interaction).to(device)
    model.load_state_dict(state); model.eval()
    del saved, state
    torch.manual_seed(45)
    infrared = torch.rand(1, 1, 256, 256, device=device)
    visible = torch.rand_like(infrared)
    def synchronize():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        elif device.type == 'mps':
            torch.mps.synchronize()
    times = []
    with torch.inference_mode():
        for _ in range(20):
            model(infrared, visible)
        synchronize()
        for _ in range(100):
            start = time.perf_counter()
            model(infrared, visible)
            synchronize()
            times.append((time.perf_counter() - start) * 1000)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                                    record_shapes=True, with_flops=True) as prof:
            model(infrared, visible)
            synchronize()
    if sha256(checkpoint) != digest:
        raise RuntimeError('Checkpoint changed during profiling')
    result = dict(checkpoint=str(checkpoint), sha256=digest, device=str(device),
                  torch=str(torch.__version__), cuda_runtime=torch.version.cuda,
                  parameters=sum(p.numel() for p in model.parameters()),
                  supported_operator_flops=sum(event.flops or 0 for event in prof.key_averages()),
                  input_shape=[1, 1, 256, 256], input_modalities=2, precision='fp32',
                  warmup=20, measurements=100, median_ms=statistics.median(times),
                  mean_ms=statistics.mean(times), min_ms=min(times), max_ms=max(times),
                  pairs_per_second=1000 / statistics.median(times),
                  scope='Raw network only, excluding data I/O, input calibration, color conversion and metric computation')
    if device.type == 'cuda':
        result['gpu'] = torch.cuda.get_device_name(device)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sources = p.add_mutually_exclusive_group(required=True)
    sources.add_argument('--checkpoint', type=Path)
    sources.add_argument('--plot-only', action='store_true', help='Plot existing results without rerunning inference')
    sources.add_argument('--suite-dir', type=Path, help='Training output containing OSDataset/<variant>/latest.pt')
    p.add_argument('--data-root', type=Path)
    p.add_argument('--profile', action='store_true', help='Profile one checkpoint without running dataset evaluation')
    p.add_argument('--output', type=Path, default=HERE / 'outputs/evaluation')
    p.add_argument('--report-dir', type=Path, default=HERE / 'outputs/reports')
    p.add_argument('--split', choices=['val', 'test'], default='test')
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--gpus', type=int, nargs='+', default=[0, 1])
    p.add_argument('--device', choices=['cuda', 'cpu', 'mps', 'auto'], default='cuda')
    p.add_argument('--variant', default='full')
    p.add_argument('--plots', action='store_true', help='Generate 20 selected authentic comparison cases per domain')
    p.add_argument('--baseline-output', type=Path, help='Optional baseline output containing <dataset>/shared')
    p.add_argument('--config', type=Path, default=HERE / 'configs/experiments.json')
    args = p.parse_args()
    if args.profile:
        if not args.checkpoint:
            p.error('--profile requires --checkpoint')
        profile_checkpoint(args.checkpoint.resolve(), args.device, args.gpu, args.report_dir.resolve() / ('profile-' + args.variant + '.json'))
        return
    if args.data_root is None:
        p.error('--data-root is required for evaluation and plotting')
    cfg = json.loads(args.config.read_text())
    if args.variant not in cfg['variants']:
        p.error('Unknown variant')
    if len(set(args.gpus)) != len(args.gpus):
        p.error('GPU IDs must be distinct')

    def evaluate(checkpoint, variant, gpu):
        import torch
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if saved.get('stage') != 'fusion' or set(saved.get('joint_datasets', [])) != set(DATASETS):
            raise ValueError('Use a fusion-stage checkpoint trained jointly on both datasets')
        state = saved['model']
        flags = dict(SDE=any(k.startswith('fusion.encoder_refinement.') for k in state),
                     CMI=any(k.startswith('fusion.Cross_ir_vi.correction.') for k in state),
                     DSR=any(k.startswith('fusion.decoder_refinement.') for k in state),
                     RFL=saved['options'].get('loss_type') == 'reliability')
        if flags != cfg['variants'][variant]:
            raise ValueError(f'{variant} configuration differs from checkpoint: {flags}')
        calibration = saved['options'].get('rmsc', 'off')
        del saved, state
        digest = sha256(checkpoint)
        output = args.output.resolve() / args.split / variant
        output.mkdir(parents=True, exist_ok=True)
        records = []
        env = dict(os.environ, OMP_NUM_THREADS='4', RASC_FEATURE_MODE='inference', RASC_JOINT_TRAIN='0')
        for dataset in DATASETS:
            common = ['--dataset', dataset, '--test_dataroot', str(args.data_root.resolve() / args.split),
                      '--output_dir', str(output), '--experiment', 'shared', '--device', args.device,
                      '--gpu', str(gpu), '--rmsc', calibration]
            with (output / (dataset + '.log')).open('w') as stream:
                for name, extra in [('fuse.py', ['--fusion_checkpoint', str(checkpoint)]), ('evaluate_fusion.py', [])]:
                    subprocess.run([sys.executable, '-u', str(HERE / 'model' / name), *common, *extra],
                                   cwd=HERE, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
            if sha256(checkpoint) != digest:
                raise RuntimeError('Checkpoint changed during evaluation')
            record = json.loads((output / dataset / 'shared/metrics7.json').read_text())
            record['checkpoint_sha256'] = digest
            records.append(record)
            print('VERIFIED', variant, args.split, dataset, record['pairs'], digest, flush=True)
        (output / 'shared_checkpoint.json').write_text(json.dumps(dict(variant=variant, checkpoint=str(checkpoint),
            sha256=digest, datasets=DATASETS, modules=flags, input_calibration=calibration, evaluations=records), indent=2) + '\n')

    if args.plot_only:
        sys.path.insert(0, str(HERE / 'model'))
        from visualization import plot_comparisons
        baseline = args.baseline_output or args.output.resolve() / args.split / 'baseline'
        improved = args.output.resolve() / args.split / args.variant
        plot_comparisons(args.data_root.resolve(), baseline, improved, args.output.resolve() / 'figures', args.split, 20)
        return
    if args.checkpoint:
        evaluate(args.checkpoint.resolve(), args.variant, args.gpu)
    else:
        variants = list(cfg['variants'])
        checkpoints = {v: args.suite_dir.resolve() / 'OSDataset' / v / 'latest.pt' for v in variants}
        for checkpoint in checkpoints.values():
            if not checkpoint.is_file():
                p.error('Missing checkpoint: ' + str(checkpoint))
        def lane(index, gpu):
            for variant in variants[index::len(args.gpus)]:
                evaluate(checkpoints[variant], variant, gpu)
        with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
            futures = [pool.submit(lane, index, gpu) for index, gpu in enumerate(args.gpus)]
            for future in futures:
                future.result()
        summarize(args.output.resolve(), variants, args.split, args.report_dir.resolve())
    if args.plots:
        sys.path.insert(0, str(HERE / 'model'))
        from visualization import plot_comparisons
        baseline = args.baseline_output or args.output.resolve() / args.split / 'baseline'
        improved = args.output.resolve() / args.split / args.variant
        plot_comparisons(args.data_root.resolve(), baseline, improved, args.output.resolve() / 'figures', args.split, 20)


if __name__ == '__main__':
    main()
