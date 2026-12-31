# Copyright (C) 2026 Weicong Zhang.
# Developer: Weicong Zhang <2012303830@qq.com>
# SPDX-License-Identifier: GPL-3.0-or-later

"""Publish final artifacts before removing this run's disposable working files."""
import csv
import hashlib
import json
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path


def export_trajectory_plots(root, settings, announce=True):
    """Use the plotting dependencies in the container's scientific Python environment."""
    if not settings.get('enabled', True):
        return None
    root = Path(root)
    interpreter = Path('/opt/venv/bin/python')
    cmd = [str(interpreter) if interpreter.is_file() else sys.executable,
           '-m', 'gold_slam.trajectory', '--trajectory', str(root/'trajectory.txt'),
           '--output', str(root/'trajectory_plots'), '--alignment', settings.get('alignment', 'se3'),
           '--max-gap-s', str(settings.get('max_gap_s', .2)),
           '--gt-time-offset-s', str(settings.get('gt_time_offset_s', 0.))]
    if settings.get('ground_truth'):
        cmd += ['--ground-truth', str(settings['ground_truth'])]
    completed = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True)
    if announce:
        print(completed.stdout, end='', flush=True)
    return 'trajectory_plots'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else _digest(stream)


def _digest(stream):
    value = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b''):
        value.update(block)
    return value.hexdigest()


def convert_map(source, destination):
    interpreter = Path('/opt/venv/bin/python')
    command = [str(interpreter) if interpreter.is_file() else sys.executable,
               '-m', 'gold_slam.gaussian_io', '--source', str(source), '--destination', str(destination)]
    completed = subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True)
    return json.loads(completed.stdout)


def validate_model(work, config):
    refined = config['refinement']['enabled']
    source = work / ('refinement/model.bin' if refined else 'mapping/raw/point_cloud.ply')
    if refined:
        info = json.loads((work / 'refinement/refinement.json').read_text())
        with source.open('rb') as stream:
            count, = struct.unpack('<q', stream.read(8))
        degree = config['mapping_parameters']['sh_degree']
        expected = 8 + count * (14 + 3 * ((degree + 1) ** 2 - 1)) * 4
        if info['status'] != 'completed' or count <= 0 or count != info['gaussians'] or source.stat().st_size != expected:
            raise ValueError('Final map is incomplete; working files retained')
    else:
        with source.open('rb') as stream:
            header = stream.read(65536).split(b'end_header\n', 1)
        if len(header) != 2 or not header[0].startswith(b'ply\n'):
            raise ValueError('Invalid final PLY; working files retained')
        lines = header[0].splitlines()
        elements = [x for x in lines if x.startswith(b'element ')]
        properties = [x for x in lines if x.startswith(b'property ')]
        if (b'format binary_little_endian 1.0' not in lines or len(elements) != 1
                or not elements[0].startswith(b'element vertex ') or not properties
                or any(x.split()[1] not in (b'float', b'float32') for x in properties)):
            raise ValueError('Unsupported final PLY layout; working files retained')
        count = int(elements[0].split()[-1])
        expected = len(header[0]) + len(b'end_header\n') + count * len(properties) * 4
        if count <= 0 or source.stat().st_size != expected:
            raise ValueError('Incomplete final PLY; working files retained')
        info = {'epochs': 0, 'gaussians': count}
    cameras = work / 'mapping/native_views.bin'
    with cameras.open('rb') as stream:
        frames, width, height = struct.unpack('<iii', stream.read(12))
    with (work / 'mapping/native_view_indices.csv').open() as stream:
        indices = list(csv.DictReader(stream))
    if min(frames, width, height) <= 0 or cameras.stat().st_size != 12 + frames * 37 * 4 or len(indices) != frames:
        raise ValueError('Camera export is incomplete; working files retained')
    return source, dict(info, frames=frames, image_width=width, image_height=height,
                        sh_degree=config['mapping_parameters']['sh_degree'], sha256=digest(source))


def finalize(root, config, result):
    """Called only after successful children exit and their logs have been closed."""
    begin = time.monotonic()
    root = Path(root)
    work = root / '.work'
    if result['status'] != 'completed':
        raise ValueError('Cannot finalize an incomplete run')
    if not work.is_dir() or work.is_symlink():
        raise ValueError('Expected a local run working directory')
    files = list(work.rglob('*'))
    if any(p.is_symlink() for p in files):
        raise ValueError('Unexpected symlink in working output; nothing removed')
    keep = config['output']['keep_intermediates']
    for name in ('model', 'previews', 'logs', 'intermediates', 'config.yaml', 'trajectory.txt', 'trajectory_plots', 'evaluation'):
        if (root / name).exists():
            raise FileExistsError('Refusing to overwrite output: ' + name)
    trajectory = work / 'frontend/trajectory_post_vio.txt'
    poses = sum(bool(line.strip()) for line in trajectory.read_text().splitlines())
    if not poses:
        raise ValueError('No localized frames; working files retained')
    # Validate everything needed for re-rendering before deleting any intermediate.
    model = metadata = None
    if config['mapping']['enabled']:
        model, metadata = validate_model(work, config)
        mask = Path(config['mapping_parameters']['metric_mask_path'])
        if not mask.is_file():
            raise FileNotFoundError(mask)
    published = []

    def copy(source, destination):
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        if digest(source) != digest(destination):
            raise IOError('Output copy verification failed: ' + str(destination))
        if work in source.parents:
            published.append(source)

    copy(work / 'effective_config.yaml', root / 'config.yaml')
    copy(trajectory, root / 'trajectory.txt')
    plots = export_trajectory_plots(root, config.get('trajectory_visualization', {'enabled': False}), announce=False)
    if model:
        target = root / 'model' / ('gaussians.' + config['output'].get('map_format','ply'))
        if model.suffix == target.suffix:
            copy(model, target)
            metadata['format'] = 'binary_little_endian Gaussian PLY' if target.suffix == '.ply' else 'native Gaussian BIN'
        else:
            converted = convert_map(model, target)
            if converted['gaussians'] != metadata['gaussians'] or converted['sh_degree'] != metadata['sh_degree']:
                raise ValueError('Converted map metadata differs; working files retained')
            metadata.update(converted)
            published.append(model)
        copy(work / 'mapping/native_views.bin', root / 'model/cameras.bin')
        copy(work / 'mapping/native_view_indices.csv', root / 'model/frame_indices.csv')
        copy(mask, root / 'model/valid_mask.png')
        metadata['parameters'] = 'xyz, SH DC and higher-order coefficients, opacity logits, log scales, rotations (w,x,y,z)'
        metadata['camera_format'] = 'int32 count,width,height; per frame 16 view + 16 ERP view + 3 eye + 2 tan-fov float32'
        metadata['observations'] = 'Re-rendering uses this map and cameras; evaluation GT requires the original input data.'
        (root / 'model/metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
        previews = work / ('refinement/previews' if config['refinement']['enabled'] else 'mapping/previews')
        if previews.is_dir():
            for p in sorted(previews.rglob('*')):
                if p.is_file():
                    copy(p, root / 'previews' / p.relative_to(previews))
        result['final_map'] = str(target.relative_to(root))
    else:
        result['final_map'] = None
    from .evaluation import enabled as evaluation_enabled
    if evaluation_enabled(config):
        for name in ('per_frame.csv','metrics.json','timing.json'):
            copy(work/'evaluation'/name,root/'evaluation'/name)
        result['evaluation']=json.loads((root/'evaluation/metrics.json').read_text())
    removed = []
    if not keep:
        candidates = [work / p for p in (
            'frontend/gs_input.bag', 'mapping/raw/.nonkeyframe_cache', 'mapping/checkpoint',
            'refinement/model_stage1.bin', 'mapping/evaluation_inputs', 'mapping.yaml', 'runtime_summary.txt', 'result.json')]
        if config['mapping']['enabled'] and config['refinement']['enabled']:
            candidates += [work / 'mapping/raw/point_cloud.ply', work / 'mapping/previews']
        # Copies preserve bytes; format conversions preserve every Gaussian parameter.
        candidates += published
        for p in candidates:
            if not p.exists():
                continue
            size = sum(q.stat().st_size for q in p.rglob('*') if q.is_file()) if p.is_dir() else p.stat().st_size
            removed.append({'path': str(p.relative_to(work)), 'bytes': size})
            if p.is_dir():
                shutil.rmtree(p)
            else:
                p.unlink()
        for p in sorted(work.rglob('*'), key=lambda x: len(x.parts), reverse=True):
            if p.is_dir() and not any(p.iterdir()):
                p.rmdir()
    logs = root / ('intermediates' if keep else 'logs')
    work.rename(logs)
    receipt = {'removed': removed, 'removed_bytes': sum(x['bytes'] for x in removed),
               'keep_intermediates': keep, 'final_map_sha256': metadata['sha256'] if metadata else None,
               'optimizer_state_retained': bool(keep and config['mapping']['enabled'] and config['refinement']['enabled'])}
    (logs / 'retention.json').write_text(json.dumps(receipt, indent=2) + '\n')
    runtime = json.loads((logs / 'runtime.json').read_text())
    elapsed = time.monotonic() - begin
    summary = dict(result, frames=poses, map=metadata, runtime=runtime, trajectory_plots=plots, output_finalization_s=elapsed,
                   wall_s=result['wall_s'] + elapsed, logs=logs.name)
    (root / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary
