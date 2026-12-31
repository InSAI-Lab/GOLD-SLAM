#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Prepare calibrated Oxford Spires raw scans, IMU and masked ERP images."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import yaml
from rosbags.rosbag1 import Reader, Writer
from rosbags.typesys import Stores, get_typestore
from scipy.spatial.transform import Rotation
from dataset_common import RigWhiteBalance

from prepare_m2dgr import (
    Camera, Rig, SingleSourceStitcher, decode_compressed_image,
    header_timestamp_ns, nearest_timestamp, source_lens_mask,
)

LIDAR_TOPIC = '/hesai/pandar'
IMU_TOPIC = '/alphasense_driver_ros/imu'
ERP_TOPIC = '/odgs/panorama'


def transform(translation, quaternion):
    matrix = np.eye(4)
    quaternion = np.asarray(quaternion)
    if not np.isclose(np.linalg.norm(quaternion), 1., atol=1e-6):
        raise ValueError('Calibration quaternion is not normalized')
    matrix[:3, :3] = Rotation.from_quat(quaternion).as_matrix()
    matrix[:3, 3] = translation
    return matrix


def load_calibration(directory):
    extrinsics = yaml.safe_load((directory / 'cam-lidar-imu.yaml').read_text())
    cameras = []
    for index in range(3):
        name = f'cam{index}'
        intrinsic = yaml.safe_load((directory / f'{name}.yaml').read_text())
        if intrinsic['distortion_model'] != 'equidistant':
            raise ValueError('Expected Kalibr equidistant camera model')
        node = extrinsics[name]
        t_cam_lidar = transform(node['C_r_CL'], node['C_q_CL'])
        if not np.allclose(t_cam_lidar, node['T_cam_lidar'], atol=1e-8):
            raise ValueError('Camera-LiDAR matrix and quaternion disagree')
        k = np.asarray(intrinsic['camera_matrix']['data']).reshape(3, 3)
        cameras.append(Camera(name,
            f'/alphasense_driver_ros/{name}/debayered/image/compressed',
            intrinsic['image_width'], intrinsic['image_height'],
            k[[0, 1, 0, 1], [0, 1, 2, 2]],
            np.asarray(intrinsic['distortion_coefficients']['data']),
            np.linalg.inv(t_cam_lidar), True, ''))
    # Virtual optical axes follow cam0; the origin is the camera-center centroid.
    t_lidar_virtual = cameras[0].T_lidar_camera.copy()
    t_lidar_virtual[:3, 3] = np.mean([c.T_lidar_camera[:3, 3] for c in cameras], axis=0)
    node = extrinsics['cam0']
    t_cam_imu = transform(node['C_r_CI'], node['C_q_CI'])
    t_imu_lidar = np.linalg.inv(t_cam_imu) @ np.linalg.inv(cameras[0].T_lidar_camera)
    return Rig(t_lidar_virtual, 160., tuple(cameras)), t_imu_lidar


def synchronized_triplets(timestamps, topics, tolerance_ns):
    matches = []
    used = {topic: set() for topic in topics}
    for stamp in timestamps[topics[0]]:
        row = {topic: nearest_timestamp(timestamps[topic], stamp) for topic in topics}
        if max(row.values()) - min(row.values()) > tolerance_ns:
            continue
        if any(row[topic] in used[topic] for topic in topics):
            continue
        for topic in topics:
            used[topic].add(row[topic])
        matches.append(row)
    if not matches:
        raise ValueError('No synchronized camera triplets')
    return matches


def convert_gt(source, output, t_imu_lidar):
    values = np.loadtxt(source)
    if not np.isfinite(values).all() or np.any(np.diff(values[:, 0]) <= 0):
        raise ValueError('GT must be finite and strictly increasing')
    t_base_lidar = transform([0., 0., .124], [0., 0., 1., 0.])
    t_base_imu = t_base_lidar @ np.linalg.inv(t_imu_lidar)
    rotation = Rotation.from_quat(values[:, 4:8])
    values[:, 1:4] += rotation.apply(t_base_imu[:3, 3])
    values[:, 4:8] = (rotation * Rotation.from_matrix(t_base_imu[:3, :3])).as_quat()
    np.savetxt(output, values, fmt='%.9f')


def convert_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-bag', required=True, type=Path)
    parser.add_argument('--calibration-dir', required=True, type=Path)
    parser.add_argument('--ground-truth', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--max-frames', type=int, default=0)
    parser.add_argument('--image-hz', type=float, default=10.)
    parser.add_argument('--width', type=int, default=1024)
    parser.add_argument('--height', type=int, default=512)
    parser.add_argument('--sync-tolerance-ms', type=float, default=1.)
    parser.add_argument('--reference-depth-m', type=float, default=2.5)
    parser.add_argument('--white-balance', choices=('shared', 'none'), default='shared')
    args = parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    cv2.setNumThreads(1)
    shared_white_balance = RigWhiteBalance() if args.white_balance == 'shared' else None
    gain_rows = []
    rig, t_imu_lidar = load_calibration(args.calibration_dir)
    store = get_typestore(Stores.ROS1_NOETIC)
    topics = [c.topic for c in rig.cameras]
    by_topic = {c.topic: c for c in rig.cameras}
    timestamps = {topic: [] for topic in topics}
    maxima = {c.topic: np.zeros((c.height, c.width), np.uint8) for c in rig.cameras}
    with Reader(args.source_bag) as reader:
        for c, _, raw in reader.messages(connections=[c for c in reader.connections if c.topic in topics]):
            m = store.deserialize_ros1(raw, c.msgtype)
            timestamps[c.topic].append(header_timestamp_ns(m))
            index = len(timestamps[c.topic]) - 1
            if index % 200 == 0 and index < 4800:
                image = decode_compressed_image(m, by_topic[c.topic])
                np.maximum(maxima[c.topic], cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), out=maxima[c.topic])
    for topic, ts in timestamps.items():
        if not ts or np.any(np.diff(np.asarray(ts, np.int64)) <= 0):
            raise ValueError(f'Camera timestamps must increase: {topic}')
    matches = synchronized_triplets(timestamps, topics, int(args.sync_tolerance_ms * 1e6))
    if args.max_frames:
        from dataset_common import sample_timestamps
        selected = sample_timestamps([row[topics[0]] for row in matches], args.image_hz, args.max_frames)
        matches = [row for row in matches if row[topics[0]] <= selected[-1]]
    copy_end = matches[-1][topics[0]] + 200_000_000 if args.max_frames else None
    lens = {topic: source_lens_mask(m, 4) for topic, m in maxima.items()}
    stitcher = SingleSourceStitcher(rig, lens, args.width, args.height, 0., args.reference_depth_m)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    prefix = str(args.output.with_suffix(''))
    cv2.imwrite(prefix + '_valid_mask.png', stitcher.coverage_mask.astype(np.uint8) * 255)
    sample_dir = Path(prefix + '_samples')
    sample_dir.mkdir(exist_ok=True)
    selected = set(np.linspace(0, len(matches)-1, 6, dtype=int).tolist())
    lookup = {topic: {row[topic]: i for i, row in enumerate(matches)} for topic in topics}
    pending = {}
    completed = set()
    counts = {LIDAR_TOPIC: 0, IMU_TOPIC: 0, ERP_TOPIC: 0}
    Time = store.types['builtin_interfaces/msg/Time']
    Header = store.types['std_msgs/msg/Header']
    Image = store.types['sensor_msgs/msg/Image']
    with Reader(args.source_bag) as reader, Writer(args.output) as writer:
        connection_map = {c.id: writer.add_connection(c.topic, c.msgtype, typestore=store)
                          for c in reader.connections if c.topic in (LIDAR_TOPIC, IMU_TOPIC)}
        erp_connection = writer.add_connection(ERP_TOPIC, 'sensor_msgs/msg/Image', typestore=store)
        if {c.topic for c in connection_map.values()} != {LIDAR_TOPIC, IMU_TOPIC}:
            raise ValueError('Missing raw LiDAR or IMU')
        for c, _, raw in reader.messages():
            if c.id not in connection_map and c.topic not in topics:
                continue
            m = store.deserialize_ros1(raw, c.msgtype)
            stamp = header_timestamp_ns(m)
            if copy_end is not None and stamp > copy_end:
                continue
            if c.id in connection_map:
                writer.write(connection_map[c.id], stamp, raw)
                counts[c.topic] += 1
                continue
            index = lookup[c.topic].get(stamp)
            if index is None:
                continue
            images = pending.setdefault(index, {})
            image = decode_compressed_image(m, by_topic[c.topic])
            images[c.topic] = image
            if len(images) != len(topics):
                continue
            image_stamp = matches[index][topics[0]]
            if shared_white_balance:
                gains = shared_white_balance.update(images, lens, image_stamp)
                images = {topic: shared_white_balance.apply(image) for topic, image in images.items()}
                gain_rows.append([image_stamp, *gains])
            panorama, _ = stitcher.stitch(images)
            message = Image(Header(index, Time(image_stamp // 10**9, image_stamp % 10**9), 'erp_camera'),
                args.height, args.width, 'bgr8', 0, args.width * 3, panorama.reshape(-1))
            writer.write(erp_connection, image_stamp, store.serialize_ros1(message, message.__msgtype__))
            completed.add(index)
            counts[ERP_TOPIC] += 1
            if index in selected:
                cv2.imwrite(str(sample_dir / f'erp_{index:04d}.jpg'), panorama)
            del pending[index]
            if counts[ERP_TOPIC] % 200 == 0:
                print(f'ERP {counts[ERP_TOPIC]}/{len(matches)}', flush=True)
    if pending or len(completed) != len(matches):
        raise ValueError('Some synchronized camera triplets were not written')
    if shared_white_balance:
        with open(prefix + '_white_balance.csv', 'w') as stream:
            output = csv.writer(stream)
            output.writerow(['timestamp_ns', 'gain_b', 'gain_g', 'gain_r'])
            output.writerows(gain_rows)
    with open(prefix + '_frames.csv', 'w') as stream:
        output = csv.writer(stream)
        output.writerow(['index', 'panorama_timestamp_ns', 'cam0_timestamp_ns',
                         'cam1_timestamp_ns', 'cam2_timestamp_ns'])
        for i, row in enumerate(matches):
            output.writerow([i, row[topics[0]], *(row[t] for t in topics)])
    if args.ground_truth:
        convert_gt(args.ground_truth, prefix + '_gt_imu.txt', t_imu_lidar)
    report = dict(source_bag=str(args.source_bag), counts=counts,
        original_camera_counts={t: len(ts) for t, ts in timestamps.items()},
        dropped_cam0_frames=len(timestamps[topics[0]])-len(matches),
        camera_span_max_ns=max(max(row.values())-min(row.values()) for row in matches),
        erp_valid_fraction=float(stitcher.coverage_mask.mean()),
        reference_depth_m=args.reference_depth_m,
        white_balance=args.white_balance,
        white_balance_temporal_consistency=shared_white_balance is not None,
        white_balance_shared_parameters=(dict(time_constant_s=shared_white_balance.time_constant_s,
            saturation_threshold=shared_white_balance.saturation_threshold, clipping_fraction=0.95,
            green_gain=1.) if shared_white_balance else None),
        T_imu_lidar=t_imu_lidar.tolist(),
        T_lidar_virtual=rig.virtual_T_lidar_camera.tolist(),
        T_imu_virtual=(t_imu_lidar @ rig.virtual_T_lidar_camera).tolist(),
        raw_lidar_and_imu_payloads_preserved=True,
        bag_record_time='sensor header; payload header and measurements unchanged')
    Path(prefix + '_conversion.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    from dataset_common import main
    main('oxford')
