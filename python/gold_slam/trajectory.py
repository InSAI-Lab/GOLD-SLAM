# Copyright (C) 2026 Weicong Zhang.
# Developer: Weicong Zhang <2012303830@qq.com>
# SPDX-License-Identifier: GPL-3.0-or-later

"""Small trajectory projections from saved poses; no SLAM or map loading."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def load_positions(path):
    data = np.loadtxt(path, comments='#', ndmin=2)
    if data.shape[1] not in (4, 8) or not len(data):
        raise ValueError('Expected timestamp x y z [qx qy qz qw]: ' + str(path))
    data = data[:, :4]
    if not np.isfinite(data).all():
        raise ValueError('Non-finite timestamp or position: ' + str(path))
    data = data[np.argsort(data[:, 0], kind='stable')]
    times, first, counts = np.unique(data[:, 0], return_index=True, return_counts=True)
    for i, count in zip(first, counts):
        if count > 1 and not np.allclose(data[i:i+count, 1:], data[i, 1:], rtol=0, atol=1e-9):
            raise ValueError('Conflicting positions at duplicate timestamp: ' + str(path))
    return data[first], {'rows': len(data), 'unique_timestamps': len(times),
                         'identical_duplicates_removed': int(len(data) - len(times))}


def interpolate_supported(source, times, max_gap):
    """Interpolate only inside valid time brackets; exact timestamps need no bracket."""
    right = np.searchsorted(source[:, 0], times)
    exact = (right < len(source)) & (source[np.minimum(right, len(source)-1), 0] == times)
    left = np.maximum(right-1, 0)
    bounded = (right > 0) & (right < len(source))
    gap = source[np.minimum(right, len(source)-1), 0] - source[left, 0]
    valid = exact | (bounded & (gap <= max_gap))
    positions = np.column_stack([np.interp(times, source[:, 0], source[:, i]) for i in (1, 2, 3)])
    return positions, valid


def align_positions(estimate, reference, mode):
    rotation = np.eye(3)
    translation = np.zeros(3)
    note = None
    if mode == 'none':
        return rotation, translation, 'none', note
    x = estimate - estimate.mean(axis=0)
    y = reference - reference.mean(axis=0)
    if len(x) < 3 or min(np.linalg.matrix_rank(x, tol=1e-8), np.linalg.matrix_rank(y, tol=1e-8)) < 2:
        note = 'Rotation is underdetermined; only centroids were aligned.'
        used = 'translation_only'
    else:
        u, _, vt = np.linalg.svd(x.T @ y)
        correction = np.diag([1., 1., np.linalg.det(vt.T @ u.T)])
        rotation = vt.T @ correction @ u.T
        used = 'se3'
    translation = reference.mean(axis=0) - estimate.mean(axis=0) @ rotation.T
    return rotation, translation, used, note


def broken_line(positions, times, max_gap):
    breaks = np.flatnonzero(np.diff(times) > max_gap) + 1
    return np.insert(positions, breaks, np.nan, axis=0)


def plot_trajectory(trajectory, output, ground_truth=None, alignment='se3', max_gap_s=.2, gt_time_offset_s=0.):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator

    if alignment not in ('se3', 'none') or not np.isfinite(max_gap_s) or max_gap_s <= 0 or not np.isfinite(gt_time_offset_s):
        raise ValueError('Invalid trajectory visualization settings')
    trajectory, output = Path(trajectory), Path(output)
    estimate, est_info = load_positions(trajectory)
    positions = estimate[:, 1:].copy()
    reference = None
    rotation, translation = np.eye(3), np.zeros(3)
    used = 'none'
    notes = []
    matched_count = 0
    gt_info = None
    if ground_truth:
        gt, gt_info = load_positions(ground_truth)
        gt[:, 0] += gt_time_offset_s
        gt = gt[(gt[:, 0] >= estimate[0, 0]) & (gt[:, 0] <= estimate[-1, 0])]
        sampled, valid = interpolate_supported(estimate, gt[:, 0], max_gap_s)
        matched_count = int(valid.sum())
        if matched_count:
            reference = gt
            rotation, translation, used, note = align_positions(sampled[valid], gt[valid, 1:], alignment)
            if note:
                notes.append(note)
            positions = positions @ rotation.T + translation
        else:
            notes.append('No timestamp overlap with valid estimate support; GT not overlaid.')
    origin = reference[0, 1:].copy() if reference is not None else positions[0].copy()
    positions -= origin
    if reference is not None:
        reference[:, 1:] -= origin
    output.mkdir(parents=True, exist_ok=True)
    lines = broken_line(positions, estimate[:, 0], max_gap_s)
    gt_lines = broken_line(reference[:, 1:], reference[:, 0], max_gap_s) if reference is not None else None
    outputs = []
    for label, a, b in [('xy', 0, 1), ('xz', 0, 2), ('yz', 1, 2)]:
        fig, ax = plt.subplots(figsize=(6.6, 6.2), dpi=150)
        ax.plot(lines[:, a], lines[:, b], color='#009fbb', linewidth=1.7, label='GOLD-SLAM v2', zorder=3)
        ax.scatter(positions[:, a], positions[:, b], color='#009fbb', s=4, zorder=3)
        if reference is not None:
            ax.plot(gt_lines[:, a], gt_lines[:, b], color='#348443', linestyle='--', linewidth=1.4, label='GT', zorder=2)
            ax.scatter(reference[:, a+1], reference[:, b+1], color='#348443', s=8, zorder=2)
        ax.scatter(*positions[0, [a, b]], color='#009fbb', edgecolor='#263238', s=65, marker='o', label='Estimate start', zorder=4)
        ax.scatter(*positions[-1, [a, b]], color='#009fbb', edgecolor='#263238', s=65, marker='s', label='Estimate end', zorder=4)
        ax.set(xlabel='XYZ'[a]+' (m)', ylabel='XYZ'[b]+' (m)', title=label.upper()+' trajectory projection')
        all_positions = np.vstack([positions, reference[:, 1:]]) if reference is not None else positions
        lower, upper = all_positions[:, [a, b]].min(axis=0), all_positions[:, [a, b]].max(axis=0)
        center = (lower + upper) / 2
        half_span = max(float((upper-lower).max()), .01) * .62
        ax.set_xlim(center[0]-half_span, center[0]+half_span)
        ax.set_ylim(center[1]-half_span, center[1]+half_span)
        ax.set_aspect('equal', adjustable='box')
        ax.grid(True, color='#d9dfe5', linewidth=.6)
        ax.ticklabel_format(style='plain', useOffset=False)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.legend(loc='best', fontsize=8)
        fig.tight_layout()
        path = output/(label+'.png')
        fig.savefig(path, dpi=150, facecolor='white')
        plt.close(fig)
        outputs.append(path.name)
    metadata = {'trajectory': str(trajectory), 'trajectory_sha256': hashlib.sha256(trajectory.read_bytes()).hexdigest(),
                'estimate': est_info, 'ground_truth': str(ground_truth) if ground_truth else None,
                'gt_sha256': hashlib.sha256(Path(ground_truth).read_bytes()).hexdigest() if ground_truth else None,
                'gt_info': gt_info, 'gt_points_in_time_window': len(reference) if reference is not None else 0,
                'alignment_matches': matched_count, 'alignment_requested': alignment, 'alignment_used': used,
                'rotation': rotation.tolist(), 'translation_m': translation.tolist(), 'scale': 1.,
                'display_origin_m': origin.tolist(), 'max_interpolation_and_line_gap_s': max_gap_s,
                'gt_time_offset_s': gt_time_offset_s, 'notes': notes, 'plots': outputs,
                'scope': 'Visualization only. Original pose file is unchanged; no benchmark score is computed.'}
    (output/'metadata.json').write_text(json.dumps(metadata, indent=2, allow_nan=False)+'\n')
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trajectory', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--ground-truth', type=Path)
    parser.add_argument('--alignment', choices=('se3', 'none'), default='se3')
    parser.add_argument('--max-gap-s', type=float, default=.2)
    parser.add_argument('--gt-time-offset-s', type=float, default=0.)
    args = parser.parse_args()
    metadata = plot_trajectory(args.trajectory, args.output, args.ground_truth, args.alignment, args.max_gap_s, args.gt_time_offset_s)
    print('Trajectory plots:', args.output, '; GT alignment matches:', metadata['alignment_matches'])


if __name__ == '__main__':
    main()
