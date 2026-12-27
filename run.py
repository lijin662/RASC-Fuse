"""Fuse one folder of aligned pairs using the shared RASC-Fuse checkpoint."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
WEIGHT = ROOT / 'RASC-Fuse.pt'
URL = 'https://github.com/lijin662/RASC-Fuse/releases/download/v1.0.0/RASC-Fuse.pt'
SHA256 = 'acccff496e0fc5c8eca96f4c27166392f0e310ff9bde7d60eb7a74f65964d367'
EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}


def verify(data):
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError(f'Checkpoint checksum mismatch. Restore {WEIGHT} from {URL}')


def ensure_checkpoint():
    if WEIGHT.exists():
        verify(WEIGHT.read_bytes())
        return
    print(f'Downloading missing checkpoint from {URL}', flush=True)
    with urlopen(URL, timeout=60) as response:
        data = response.read(5502223)  # Release size plus one byte to detect excess data.
    verify(data)
    with tempfile.TemporaryDirectory(dir=ROOT) as directory:
        tmp = Path(directory) / WEIGHT.name
        tmp.write_bytes(data)
        tmp.replace(WEIGHT)


def check_inputs(folder):
    from PIL import Image

    def names(path):
        if not path.is_dir():
            raise ValueError(f'Missing directory: {path}')
        return {p.name for p in path.iterdir()
                if p.is_file() and p.suffix.lower() in EXTENSIONS}

    vi, ir = folder / 'vi', folder / 'ir'
    files, other = names(vi), names(ir)
    if files != other:
        raise ValueError(f'Unpaired filenames: {sorted(files ^ other)[:5]}')
    if not files:
        raise ValueError(f'No image pairs in {folder}')
    if len({Path(n).stem.casefold() for n in files}) != len(files):
        raise ValueError('Duplicate output names. Use a unique filename stem per pair.')
    for name in sorted(files):
        with Image.open(vi / name) as a, Image.open(ir / name) as b:
            if a.size != b.size:
                raise ValueError(f'Size mismatch for {name}: {a.size} vs {b.size}')
    return {Path(n).stem + '.png' for n in files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=['RoadScene', 'OSDataset'])
    parser.add_argument('--data', type=Path, default=Path('data'),
                        help='Parent of RoadScene or OSDataset (default: ./data)')
    parser.add_argument('--output', type=Path, default=Path('outputs'))
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()
    dest = args.output.resolve() / args.dataset / 'shared'
    if dest.exists():
        parser.error(f'{dest} exists. Choose a new --output directory.')
    try:
        expected = check_inputs(args.data / args.dataset)
        ensure_checkpoint()
    except (ValueError, OSError, ImportError) as error:
        parser.error(str(error))
    command = [
        sys.executable, str(ROOT / 'model' / 'fuse.py'),
        '--dataset', args.dataset, '--test_dataroot', str(args.data.resolve()),
        '--fusion_checkpoint', str(WEIGHT), '--device', args.device,
        '--gpu', str(args.gpu), '--output_dir', str(args.output.resolve()),
        '--experiment', 'shared',
    ]
    env = dict(os.environ, RASC_FEATURE_MODE='inference', RASC_JOINT_TRAIN='0')
    subprocess.run(command, env=env, check=True)
    if {p.name for p in (dest / 'fused').glob('*.png')} != expected:
        sys.exit(f'Output filenames do not match inputs. Check {dest}')


if __name__ == '__main__':
    main()
