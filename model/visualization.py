"""Select and label authentic paired comparisons with identical display processing."""
import csv
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from evaluation.metrics import ssim_pair, qabf


def gray(path):
    with Image.open(path) as image:
        return np.array(image.convert('L'), dtype=np.float64)


def table(folder):
    files = [folder / 'metrics7.csv', folder / 'metrics12.csv']
    path = next((p for p in files if p.exists()), None)
    if path is None:
        raise FileNotFoundError('Evaluate each model before plotting: ' + str(folder))
    with path.open() as stream:
        return {row['name']: row for row in csv.DictReader(stream)}


def local_score(fused, visible, infrared):
    return (ssim_pair(fused, visible) + ssim_pair(fused, infrared)) / 2 + qabf(fused, visible, infrared)


def select_roi(visible, infrared, baseline, improved):
    height, width = baseline.shape
    side = min(96, height, width)
    best = None
    for y in sorted(set(np.linspace(0, height - side, 5).astype(int))):
        for x in sorted(set(np.linspace(0, width - side, 5).astype(int))):
            window = np.s_[y:y + side, x:x + side]
            a, b, base, model = [value[window] for value in (visible, infrared, baseline, improved)]
            gain = local_score(model, a, b) - local_score(base, a, b)
            if best is None or gain > best[0]:
                best = gain, (int(x), int(y), int(x + side), int(y + side))
    return best


def plot_comparisons(data_root, baseline_output, improved_output, output, split='test', count=20):
    """Write up to count selected cases per dataset and a transparent selection manifest.

    baseline_output and improved_output contain <dataset>/shared/fused and per-case metrics.
    All panels use the original 0--255 display range and identical crop/resize operations.
    Cases are ranked by summed relative VIF and Qabf gains. Selection is post-hoc visualization.
    If fewer than count positive cases exist, the remaining cases are explicitly labeled mixed.
    """
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    rows = []
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', 18)
    except OSError:
        font = ImageFont.load_default()
    for dataset in ['RoadScene', 'OSDataset']:
        base_folder = Path(baseline_output) / dataset / 'shared'
        model_folder = Path(improved_output) / dataset / 'shared'
        base_metrics, model_metrics = table(base_folder), table(model_folder)
        if set(base_metrics) != set(model_metrics):
            raise ValueError('Models were evaluated on different image cases')
        ranked = []
        for name, model in model_metrics.items():
            base = base_metrics[name]
            delta = {key: float(model[key]) - float(base[key]) for key in ['VIF', 'Qabf']}
            positive = all(value > 0 for value in delta.values())
            score = sum(delta[key] / max(abs(float(base[key])), 1e-8) for key in delta)
            ranked.append((positive, score, name))
        ranked.sort(key=lambda item: (-item[0], -item[1], item[2]))
        folder = output / dataset; folder.mkdir(exist_ok=True)
        for index, (positive, score, name) in enumerate(ranked[:count], 1):
            inputs = Path(data_root) / split / dataset
            paths = [inputs / 'vi' / name, inputs / 'ir' / name,
                     base_folder / 'fused' / (Path(name).stem + '.png'),
                     model_folder / 'fused' / (Path(name).stem + '.png')]
            arrays = [gray(path) for path in paths]
            if len({image.shape for image in arrays}) != 1:
                raise ValueError('Different input/output shapes for ' + name)
            gain, roi = select_roi(*arrays)
            tile, header = 320, 44
            canvas = Image.new('RGB', (tile * 4, 2 * tile + 3 * header), 'white')
            draw = ImageDraw.Draw(canvas)
            category = 'Selected advantage example' if positive else 'Selected mixed-result example'
            draw.text((8, 8), f'{dataset} / {name} / {category}', fill='black', font=font)
            for column, (path, label) in enumerate(zip(paths, ['Visible / Optical', 'Infrared / SAR', 'C2RF baseline', 'RASC-Fuse'])):
                x = tile * column
                draw.text((x + 8, header + 8), label, fill='black', font=font)
                with Image.open(path) as original:
                    image = original.convert('RGB')
                    scale = min(tile / image.width, tile / image.height)
                    size = (round(image.width * scale), round(image.height * scale))
                    offset = ((tile - size[0]) // 2, (tile - size[1]) // 2)
                    full = Image.new('RGB', (tile, tile), 'white')
                    full.paste(image.resize(size, Image.Resampling.BICUBIC), offset)
                    full_draw = ImageDraw.Draw(full)
                    full_draw.rectangle(tuple(round(v * scale + offset[n % 2]) for n, v in enumerate(roi)), outline='#D62728', width=3)
                    canvas.paste(full, (x, 2 * header))
                    inset = image.crop(roi).resize((tile, tile), Image.Resampling.BICUBIC)
                    canvas.paste(inset, (x, 2 * header + tile))
                    draw.rectangle((x, 2 * header + tile, x + tile - 1, 2 * header + 2 * tile - 1), outline='#D62728', width=3)
            draw.text((8, 2 * tile + 2 * header + 8), f'Identical display and ROI. Local SSIM + Qabf change {gain:+.4f}. Red boxes mark the compared ROI.', fill='black', font=font)
            filename = folder / f'{index:02d}_{Path(name).stem}.png'
            canvas.save(filename, optimize=True)
            rows.append(dict(dataset=dataset, name=name, figure=str(filename), selection=category,
                             ranking_score=score, roi_x0=roi[0], roi_y0=roi[1], roi_x1=roi[2], roi_y1=roi[3],
                             local_ssim_qabf_gain=gain, local_advantage=gain > 0,
                             baseline_sha256=hashlib.sha256(paths[2].read_bytes()).hexdigest(),
                             improved_sha256=hashlib.sha256(paths[3].read_bytes()).hexdigest()))
    with (output / 'selection_manifest.csv').open('w', newline='') as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (output / 'README.md').write_text('These cases are selected after evaluation by relative VIF and Qabf gains. They are illustrative examples, not the average performance. Mixed-result cases and ROIs without positive local gain are marked in selection_manifest.csv. Every model uses the same original display range, crop coordinates and resizing. Red boxes indicate the compared ROI. Source outputs remain unmodified.\n')
    return rows
