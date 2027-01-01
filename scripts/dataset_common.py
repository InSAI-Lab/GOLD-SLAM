# SPDX-License-Identifier: GPL-3.0-or-later
"""Prepare calibrated ERP bags and run configurations from public datasets."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import resource
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml
from rosbags.rosbag1 import Reader, Writer
from rosbags.typesys import Stores, get_typestore, get_types_from_msg
from lz4.frame import BLOCKSIZE_MAX1MB, compress

class RigWhiteBalance:
    def __init__(self, time_constant_s=0.5, saturation_threshold=0.9):
        if time_constant_s <= 0 or not 0 < saturation_threshold <= 1:
            raise ValueError('Invalid white-balance parameters')
        self.time_constant_s = time_constant_s
        self.saturation_threshold = saturation_threshold
        self.gains = np.ones(3)
        self.timestamp_ns = None

    def update(self, images, masks, timestamp_ns):
        if self.timestamp_ns is not None and timestamp_ns <= self.timestamp_ns:
            raise ValueError('White-balance triplets must be in timestamp order')
        totals = np.zeros(3)
        for key, image in images.items():
            small = cv2.resize(image, (360, 270), interpolation=cv2.INTER_AREA).astype(np.float32)
            mask = cv2.resize(masks[key], (360, 270), interpolation=cv2.INTER_NEAREST) > 0
            lo, hi = small.min(axis=2), small.max(axis=2)
            # Near-clipped JPEG whites no longer retain the sensor's channel ratios.
            mask &= (hi > 0) & (hi < 0.95*255) & (hi-lo <= self.saturation_threshold*hi)
            totals += small[mask].sum(axis=0, dtype=np.float64)
        if np.all(totals > 0):
            # Anchor green to preserve its exposure; all cameras share the same gains.
            target = totals[1] / totals
            alpha = (1. if self.timestamp_ns is None else
                     -np.expm1(-(timestamp_ns-self.timestamp_ns)*1e-9 / self.time_constant_s))
            self.gains = np.exp((1-alpha)*np.log(self.gains) + alpha*np.log(target))
        self.timestamp_ns = timestamp_ns
        return self.gains.copy()

    def apply(self, image):
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError('White balance expects an HxWx3 uint8 BGR image')
        return cv2.multiply(image, (*self.gains.tolist(), 0.))


ROOT = Path(__file__).resolve().parents[1]
NS = 1_000_000_000
ERP = '/odgs/panorama'


def stamp(message):
    return int(message.header.stamp.sec) * NS + int(message.header.stamp.nanosec)


def sample_timestamps(values, hz, limit=0):
    values = np.asarray(values, dtype=np.int64)
    if not len(values) or np.any(np.diff(values) <= 0):
        raise ValueError('Image timestamps must be nonempty and strictly increasing')
    targets = np.arange(values[0], values[-1] + 1, round(NS / hz), dtype=np.int64)
    right = np.minimum(np.searchsorted(values, targets), len(values) - 1)
    left = np.maximum(right - 1, 0)
    indices = np.unique(np.where(abs(values[left] - targets) <= abs(values[right] - targets), left, right))
    result = values[indices].tolist()
    return result[:limit] if limit else result


def decode(message):
    if message.__msgtype__.endswith('/CompressedImage'):
        image = cv2.imdecode(message.data, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError('Image decoding failed')
        return image
    data = np.asarray(message.data, dtype=np.uint8).reshape(message.height, message.step)
    if message.encoding in ('mono8', '8UC1'):
        return cv2.cvtColor(data[:, :message.width], cv2.COLOR_GRAY2BGR)
    if message.encoding not in ('rgb8', 'bgr8'):
        raise ValueError('Unsupported image encoding: ' + message.encoding)
    image = data[:, :message.width * 3].reshape(message.height, message.width, 3)
    return image[:, :, ::-1] if message.encoding == 'rgb8' else image


def image_message(store, header, image):
    h, w = image.shape[:2]
    return store.types['sensor_msgs/msg/Image'](header, h, w, 'bgr8', 0, w * 3,
                                              np.ascontiguousarray(image).reshape(-1))


def normalize(source, destination, image_topic, sensors, args):
    store = get_typestore(Stores.ROS1_NOETIC)
    with Reader(source) as reader:
        cameras = [c for c in reader.connections if c.topic == image_topic]
        if not cameras:
            raise ValueError('Required panorama topic is missing: ' + image_topic)
        times = [stamp(store.deserialize_ros1(raw, c.msgtype))
                 for c, _, raw in reader.messages(connections=cameras)]
    selected = sample_timestamps(times, args.image_hz, args.max_frames)
    wanted = set(selected)
    end = selected[-1] + 200_000_000 if args.max_frames else None
    counts = {topic: 0 for topic in sensors.values()}
    hashes = {topic: hashlib.sha256() for topic in sensors.values()}
    seen = []
    writer = Writer(destination)
    writer.set_compression(Writer.CompressionFormat.LZ4)
    # ROS roslz4 requires independent blocks without the optional content-size field.
    writer.compressor = lambda data: compress(data, block_size=BLOCKSIZE_MAX1MB,
        block_linked=False, content_checksum=True, store_size=False)
    with Reader(source) as reader, writer:
        conns = [c for c in reader.connections if c.topic in sensors or c.topic == image_topic]
        missing = set(sensors) - {c.topic for c in conns}
        if missing:
            raise ValueError('Required sensor topics are missing: ' + str(sorted(missing)))
        output = {}
        for c in conns:
            if c.topic not in sensors:
                continue
            msgtype, msgdef = c.msgtype, c.msgdef.data
            if msgtype == 'livox_ros_driver2/msg/CustomMsg':
                msgtype = 'livox_ros_driver/msg/CustomMsg'
                msgdef = msgdef.replace('livox_ros_driver2/', 'livox_ros_driver/')
                store.register(get_types_from_msg(msgdef, msgtype))
                # ROS1 driver versions have the same wire layout; verify before relabelling.
                _, digest = store.generate_msgdef(msgtype)
                if digest != c.digest:
                    raise ValueError('Livox message layout differs from the ROS1 driver')
            output[c.id] = writer.add_connection(sensors[c.topic], msgtype,
                                                msgdef=msgdef, md5sum=c.digest)
        camera = writer.add_connection(ERP, 'sensor_msgs/msg/Image', typestore=store)
        for c, record_time, raw in reader.messages(connections=conns):
            if c.id in output:
                if end is not None and record_time > end:
                    continue
                topic = sensors[c.topic]
                writer.write(output[c.id], record_time, raw)
                counts[topic] += 1
                hashes[topic].update(raw)
                continue
            message = store.deserialize_ros1(raw, c.msgtype)
            timestamp = stamp(message)
            if timestamp not in wanted:
                continue
            image = decode(message)
            if image.shape[1] != 2 * image.shape[0]:
                raise ValueError('Expected a 2:1 panorama')
            if image.shape[:2] != (args.height, args.width):
                image = cv2.resize(image, (args.width, args.height), interpolation=cv2.INTER_AREA)
            result = image_message(store, message.header, image)
            writer.write(camera, record_time, store.serialize_ros1(result, result.__msgtype__))
            if not seen:
                cv2.imwrite(str(args.output_dir / 'preview.jpg'), image)
            seen.append(timestamp)
            if len(seen) % 200 == 0:
                print(f'[PREPARE] {len(seen)}/{len(selected)} panoramic images', flush=True)
    if seen != selected:
        raise ValueError('Image timestamp selection was not preserved')
    if any(n == 0 for n in counts.values()):
        raise ValueError('A sensor stream is empty')
    with (args.output_dir / 'frames.csv').open('w') as stream:
        out = csv.writer(stream)
        out.writerow(['index', 'timestamp_ns'])
        out.writerows(enumerate(selected))
    return dict(input_images=len(times), output_images=len(seen), sensor_counts=counts,
                sensor_payload_sha256={topic: h.hexdigest() for topic, h in hashes.items()},
                first_image_ns=selected[0], last_image_ns=selected[-1], image_hz=args.image_hz)


def invoke(module, arguments):
    previous = sys.argv
    try:
        sys.argv = [module.__file__, *map(str, arguments)]
        module.convert_main()
    finally:
        sys.argv = previous



def set_extrinsics(profile, imu_lidar, imu_camera):
    camera_lidar = np.linalg.inv(imu_camera) @ imu_lidar
    profile['frontend_parameters']['extrin_calib'] = dict(
        extrinsic_R=imu_lidar[:3, :3].reshape(-1).tolist(), extrinsic_T=imu_lidar[:3, 3].tolist(),
        Rcl=camera_lidar[:3, :3].reshape(-1).tolist(), Pcl=camera_lidar[:3, 3].tolist())
    body = profile['mapping_parameters'].get('body_filter')
    if body is not None:
        origin = (np.linalg.inv(imu_lidar) @ imu_camera)[:3, 3]
        norm = np.linalg.norm(origin)
        if norm <= 1e-9:
            raise ValueError('Body filter requires distinct LiDAR and camera origins')
        axis = -origin / norm
        body.update(origin_lidar=origin.tolist(), axis_lidar=axis.tolist(),
                    axis_camera=(camera_lidar[:3, :3] @ axis).tolist())


def write_config(dataset, args, work):
    name = 'm3dgr_mid360' if dataset == 'm3dgr' else dataset
    profile = yaml.safe_load((ROOT / 'config/datasets' / (name + '.yaml')).read_text())
    profile.pop('preparation', None)
    if dataset == 'hilti':
        from scipy.spatial.transform import Rotation
        from prepare_hilti import load_camera_calibrations
        camera = load_camera_calibrations(args.calibration_dir)[0].T_body_camera
        calibration = yaml.safe_load((args.calibration_dir / 'lidar_calibration.yaml').read_text())
        extr = calibration['sensors']['PandarXT-32']['extrinsics']
        lidar = np.eye(4)
        lidar[:3, :3] = Rotation.from_quat(extr['quaternion']).as_matrix()
        lidar[:3, 3] = extr['translation']
        set_extrinsics(profile, lidar, camera)
    elif dataset == 'oxford':
        from prepare_oxford import load_calibration
        rig, lidar = load_calibration(args.calibration_dir)
        set_extrinsics(profile, lidar, lidar @ rig.virtual_T_lidar_camera)
    elif dataset == 'm2dgr':
        from prepare_m2dgr import load_rig
        rig = load_rig(args.rig_calibration)
        extr = profile['frontend_parameters']['extrin_calib']
        lidar = np.eye(4)
        lidar[:3, :3] = np.asarray(extr['extrinsic_R']).reshape(3, 3)
        lidar[:3, 3] = extr['extrinsic_T']
        set_extrinsics(profile, lidar, lidar @ rig.virtual_T_lidar_camera)
    front = profile['frontend_parameters']['laserMapping']
    front.update(cam_width=args.width, cam_height=args.height,
                 valid_mask=str(args.output_dir / 'valid_mask.png'))
    profile['mapping_parameters'].update(width=args.width, height=args.height,
        fx=args.width / (2 * np.pi), fy=args.height / np.pi,
        cx=args.width / 2, cy=args.height / 2, metric_mask_path=str(args.output_dir / 'valid_mask.png'))
    configuration_path = args.output_dir / 'dataset.yaml'
    configuration_path.write_text(yaml.safe_dump(profile, sort_keys=False))
    run = dict(dataset=str(configuration_path), input=dict(bag=str(args.output_dir / 'input.bag')),
               output=dict(directory='output/' + args.output_dir.name + '_run'))
    if args.ground_truth:
        gt = args.ground_truth
        if dataset == 'oxford':
            generated = work / 'erp_gt_imu.txt'
            gt = args.output_dir / 'ground_truth_imu.txt'
            shutil.copy2(generated, gt)
        run['trajectory_visualization'] = dict(ground_truth=str(gt))
    (args.output_dir / 'run.yaml').write_text(yaml.safe_dump(run, sort_keys=False))


def main(dataset):
    parser = argparse.ArgumentParser(description=f'Prepare {dataset} for GOLD-SLAM v2.')
    parser.add_argument('--source-bag', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--image-hz', type=float, default=10.)
    parser.add_argument('--width', type=int, default=1024)
    parser.add_argument('--height', type=int, default=512)
    parser.add_argument('--max-frames', type=int, default=0, help='0 prepares the complete sequence.')
    parser.add_argument('--ground-truth', type=Path, help=('Optional TUM text at base_link.' if dataset == 'oxford' else 'Optional TUM text at the tracked IMU origin.'))
    if dataset in ('hilti', 'oxford'):
        parser.add_argument('--calibration-dir', required=True, type=Path)
    if dataset == 'm2dgr':
        parser.add_argument('--rig-calibration', type=Path, default=ROOT / 'config/datasets/m2dgr.yaml')
        parser.add_argument('--reference-depth-m', type=float, default=0.)
    if dataset == 'oxford':
        parser.add_argument('--reference-depth-m', type=float, default=2.5)
    args = parser.parse_args()
    for key in ('source_bag', 'output_dir', 'calibration_dir', 'rig_calibration', 'ground_truth'):
        value = getattr(args, key, None)
        if value is not None:
            setattr(args, key, value.expanduser().resolve())
    if not args.source_bag.is_file():
        raise FileNotFoundError(args.source_bag)
    if args.width != 2 * args.height or args.height <= 0 or not 0 < args.image_hz <= 1000 or args.max_frames < 0:
        parser.error('Require positive 2:1 dimensions, 0 < image-hz <= 1000 and nonnegative max-frames.')
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError('Output directory must be empty: ' + str(args.output_dir))
    if args.ground_truth and not args.ground_truth.is_file():
        raise FileNotFoundError(args.ground_truth)
    if dataset == 'hilti':
        required = ['lidar_calibration.yaml', 'calib_3_cam0-1-camchain-imucam.yaml',
                    'calib_3_cam2-camchain-imucam.yaml', 'calib_3_cam3-camchain-imucam.yaml',
                    'calib_3_cam4-camchain-imucam.yaml']
    elif dataset == 'oxford':
        required = ['cam-lidar-imu.yaml', 'cam0.yaml', 'cam1.yaml', 'cam2.yaml']
    else:
        required = []
    for filename in required:
        if not (args.calibration_dir / filename).is_file():
            raise FileNotFoundError(args.calibration_dir / filename)
    if dataset == 'm2dgr' and not args.rig_calibration.is_file():
        raise FileNotFoundError(args.rig_calibration)
    if getattr(args, 'reference_depth_m', 0.) < 0 or not np.isfinite(getattr(args, 'reference_depth_m', 0.)):
        parser.error('reference-depth-m must be finite and nonnegative.')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    work = args.output_dir / '.work'
    work.mkdir()
    started = time.monotonic()
    cv2.setNumThreads(1)
    if dataset == 'm3dgr':
        from prepare_m3dgr import prepare_input, IMAGE_TOPIC
        source, sensors, mask = prepare_input(args, work)
        image_topic = IMAGE_TOPIC
    elif dataset == 'hilti':
        from prepare_hilti import prepare_input
        source, sensors, mask = prepare_input(args, work)
        image_topic = ERP
    else:
        source = work / 'erp.bag'
        import prepare_m2dgr as m2dgr
        import prepare_oxford as oxford
        command = ['--source-bag', args.source_bag, '--output', source,
                   '--width', args.width, '--height', args.height,
                   '--reference-depth-m', args.reference_depth_m]
        if dataset == 'm2dgr':
            command += ['--rig-calibration', args.rig_calibration]
            if args.max_frames:
                command += ['--max-frames', args.max_frames]
            sensors = {'/velodyne_points': '/velodyne_points', '/handsfree/imu': '/handsfree/imu'}
            invoke(m2dgr, command)
        else:
            command += ['--calibration-dir', args.calibration_dir, '--max-frames', args.max_frames, '--image-hz', args.image_hz]
            if args.ground_truth:
                command += ['--ground-truth', args.ground_truth]
            sensors = {'/hesai/pandar': '/hesai/pandar', '/alphasense_driver_ros/imu': '/alphasense_driver_ros/imu'}
            invoke(oxford, command)
        image_topic = ERP
        mask = work / 'erp_valid_mask.png'
    coverage = cv2.imread(str(mask), cv2.IMREAD_GRAYSCALE)
    if coverage is None:
        raise FileNotFoundError(mask)
    coverage = cv2.resize(coverage, (args.width, args.height), interpolation=cv2.INTER_NEAREST)
    if not cv2.imwrite(str(args.output_dir / 'valid_mask.png'), coverage):
        raise OSError('Failed to save validity mask')
    bag = args.output_dir / 'input.bag.partial'
    report = normalize(source, bag, image_topic, sensors, args)
    write_config(dataset, args, work)
    report.update(dataset=dataset, source_bag=str(args.source_bag), arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                  wall_s=time.monotonic()-started, peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    bag.rename(args.output_dir / 'input.bag')
    (args.output_dir / 'preparation.json').write_text(json.dumps(report, indent=2) + '\n')
    shutil.rmtree(work)
    print(f"[DONE] {report['output_images']} images; {report['wall_s']:.1f} s; {args.output_dir / 'run.yaml'}", flush=True)
