#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Create calibrated 1024x512 ERP frames for a Hilti-Oxford 2022 bag."""

from __future__ import annotations

import argparse
import bisect
import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore


CAMERA_TOPICS = tuple(f"/alphasense/cam{index}/image_raw" for index in range(5))
LIDAR_TOPIC = "/hesai/pandar"


@dataclass(frozen=True)
class CameraCalibration:
    topic: str
    width: int
    height: int
    intrinsics: np.ndarray
    distortion: np.ndarray
    T_body_camera: np.ndarray


@dataclass(frozen=True)
class Remap:
    camera: CameraCalibration
    map_x: np.ndarray
    map_y: np.ndarray
    weight: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-bag", required=True, type=Path)
    parser.add_argument("--calibration-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--sync-tolerance-ms", type=float, default=15.0)
    parser.add_argument("--max-frames", type=int, default=-1)
    return parser.parse_args()


def header_time_ns(message: object, fallback_ns: int) -> int:
    header = getattr(message, "header", None)
    stamp = getattr(header, "stamp", None)
    if stamp is None:
        return fallback_ns
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def nearest_timestamp(timestamps: list[int], target: int) -> int:
    position = bisect.bisect_left(timestamps, target)
    candidates = timestamps[max(0, position - 1) : min(len(timestamps), position + 1)]
    if not candidates:
        raise RuntimeError("Cannot synchronize an empty timestamp stream")
    return min(candidates, key=lambda value: abs(value - target))


def load_camera_calibrations(root: Path) -> tuple[CameraCalibration, ...]:
    files = (
        root / "calib_3_cam0-1-camchain-imucam.yaml",
        root / "calib_3_cam2-camchain-imucam.yaml",
        root / "calib_3_cam3-camchain-imucam.yaml",
        root / "calib_3_cam4-camchain-imucam.yaml",
    )
    entries: dict[str, dict] = {}
    for path in files:
        with path.open(encoding="utf-8") as stream:
            document = yaml.safe_load(stream)
        for entry in document.values():
            topic = str(entry["rostopic"])
            entries[topic] = entry

    cameras = []
    for topic in CAMERA_TOPICS:
        entry = entries[topic]
        T_cam_imu = np.asarray(entry["T_cam_imu"], dtype=np.float64)
        width, height = map(int, entry["resolution"])
        cameras.append(
            CameraCalibration(
                topic=topic,
                width=width,
                height=height,
                intrinsics=np.asarray(entry["intrinsics"], dtype=np.float64),
                distortion=np.asarray(entry["distortion_coeffs"], dtype=np.float64),
                T_body_camera=np.linalg.inv(T_cam_imu),
            )
        )
    return tuple(cameras)


def output_directions(width: int, height: int) -> np.ndarray:
    u, v = np.meshgrid(
        np.arange(width, dtype=np.float64),
        np.arange(height, dtype=np.float64),
        indexing="xy",
    )
    longitude = (2.0 * u / width - 1.0) * np.pi
    latitude = (0.5 - v / height) * np.pi
    cos_latitude = np.cos(latitude)
    return np.stack(
        (
            cos_latitude * np.sin(longitude),
            -np.sin(latitude),
            cos_latitude * np.cos(longitude),
        ),
        axis=-1,
    ).reshape(-1, 3)


def build_remaps(
    cameras: tuple[CameraCalibration, ...], width: int, height: int
) -> tuple[Remap, ...]:
    directions = output_directions(width, height)
    virtual_rotation = cameras[0].T_body_camera[:3, :3]
    directions_body = directions @ virtual_rotation.T
    remaps = []
    for camera in cameras:
        directions_camera = directions_body @ camera.T_body_camera[:3, :3]
        x, y, z = directions_camera.T
        radial = np.hypot(x, y)
        theta = np.arctan2(radial, z)
        theta2 = theta * theta
        k1, k2, k3, k4 = camera.distortion
        distorted_theta = theta * (
            1.0 + k1 * theta2 + k2 * theta2**2 + k3 * theta2**3 + k4 * theta2**4
        )
        scale = np.divide(
            distorted_theta,
            radial,
            out=np.ones_like(distorted_theta),
            where=radial > 1.0e-12,
        )
        fx, fy, cx, cy = camera.intrinsics
        map_x = fx * x * scale + cx
        map_y = fy * y * scale + cy
        valid = (
            (map_x >= 0.0)
            & (map_x <= camera.width - 1.0)
            & (map_y >= 0.0)
            & (map_y <= camera.height - 1.0)
            & (theta <= np.deg2rad(95.0))
        )
        border_distance = np.minimum.reduce(
            (map_x, map_y, camera.width - 1.0 - map_x, camera.height - 1.0 - map_y)
        )
        feather = np.clip(border_distance / 24.0, 0.0, 1.0)
        optical_axis = np.clip(0.5 * (np.cos(theta) + 1.0), 0.02, 1.0)
        weight = np.where(valid, feather * optical_axis**4.0, 0.0)
        shape = (height, width)
        remaps.append(
            Remap(
                camera,
                map_x.reshape(shape).astype(np.float32),
                map_y.reshape(shape).astype(np.float32),
                weight.reshape(shape).astype(np.float32),
            )
        )

    # cam0 and cam1 are nearly coincident. Prefer cam0 and use cam1 only to fill holes.
    remaps[1].weight[remaps[0].weight > 0.0] = 0.0
    return tuple(remaps)


def decode_mono8(message: object) -> np.ndarray:
    if message.encoding not in ("mono8", "8UC1"):
        raise ValueError(f"Unsupported Hilti image encoding: {message.encoding}")
    raw = np.asarray(message.data, dtype=np.uint8).reshape(int(message.height), int(message.step))
    return raw[:, : int(message.width)].copy()


def stitch(images: dict[str, np.ndarray], remaps: tuple[Remap, ...]) -> np.ndarray:
    height, width = remaps[0].weight.shape
    weighted = np.zeros((height, width), dtype=np.float32)
    total_weight = np.zeros((height, width), dtype=np.float32)
    for remap in remaps:
        sampled = cv2.remap(
            images[remap.camera.topic],
            remap.map_x,
            remap.map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        ).astype(np.float32)
        weighted += sampled * remap.weight
        total_weight += remap.weight
    panorama = weighted / np.maximum(total_weight, 1.0e-8)
    panorama[total_weight <= 1.0e-8] = 0.0
    return np.clip(np.rint(panorama), 0.0, 255.0).astype(np.uint8)


def collect_synchronization(
    source: Path, typestore: object, tolerance_ns: int
) -> tuple[list[tuple[int, int, dict[str, int]]], dict[str, dict[int, int]]]:
    timestamps = {topic: [] for topic in (*CAMERA_TOPICS, LIDAR_TOPIC)}
    bag_times = {topic: {} for topic in CAMERA_TOPICS}
    with Reader(source) as reader:
        connections = [
            connection for connection in reader.connections if connection.topic in timestamps
        ]
        for connection, bag_time_ns, raw in reader.messages(connections=connections):
            message = typestore.deserialize_ros1(raw, connection.msgtype)
            timestamp_ns = header_time_ns(message, bag_time_ns)
            timestamps[connection.topic].append(timestamp_ns)
            if connection.topic in bag_times:
                bag_times[connection.topic][timestamp_ns] = bag_time_ns

    synchronized = []
    for lidar_time_ns in timestamps[LIDAR_TOPIC]:
        camera_times = {
            topic: nearest_timestamp(timestamps[topic], lidar_time_ns) for topic in CAMERA_TOPICS
        }
        maximum_delta = max(abs(value - lidar_time_ns) for value in camera_times.values())
        if maximum_delta <= tolerance_ns:
            synchronized.append((camera_times[CAMERA_TOPICS[0]], lidar_time_ns, camera_times))
    if not synchronized:
        raise RuntimeError("No synchronized Hilti camera/LiDAR frames were found")
    return synchronized, bag_times


def convert_main() -> None:
    args = parse_args()
    if args.width != 2 * args.height:
        raise ValueError("ERP output must have a 2:1 aspect ratio")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {args.output_dir}")

    typestore = get_typestore(Stores.ROS1_NOETIC)
    cameras = load_camera_calibrations(args.calibration_dir)
    remaps = build_remaps(cameras, args.width, args.height)
    synchronized, _ = collect_synchronization(
        args.source_bag, typestore, int(args.sync_tolerance_ms * 1.0e6)
    )
    if args.max_frames > 0:
        synchronized = synchronized[: args.max_frames]

    selected = {
        topic: {frame[2][topic]: index for index, frame in enumerate(synchronized)}
        for topic in CAMERA_TOPICS
    }
    pending: list[dict[str, np.ndarray]] = [dict() for _ in synchronized]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    erp_dir = args.output_dir / "erp"
    erp_dir.mkdir()

    with Reader(args.source_bag) as reader:
        connections = [
            connection for connection in reader.connections if connection.topic in CAMERA_TOPICS
        ]
        for connection, bag_time_ns, raw in reader.messages(connections=connections):
            message = typestore.deserialize_ros1(raw, connection.msgtype)
            timestamp_ns = header_time_ns(message, bag_time_ns)
            frame_index = selected[connection.topic].get(timestamp_ns)
            if frame_index is None:
                continue
            pending[frame_index][connection.topic] = decode_mono8(message)
            if len(pending[frame_index]) == len(CAMERA_TOPICS):
                panorama_time_ns = synchronized[frame_index][0]
                output_path = erp_dir / f"{panorama_time_ns}.png"
                if not cv2.imwrite(str(output_path), stitch(pending[frame_index], remaps)):
                    raise RuntimeError(f"Cannot write panorama: {output_path}")
                pending[frame_index].clear()
                if (frame_index + 1) % 100 == 0 or frame_index + 1 == len(synchronized):
                    print(f"Stitched {frame_index + 1}/{len(synchronized)} ERP frames", flush=True)

    missing = [index for index, images in enumerate(pending) if images]
    if missing or len(list(erp_dir.glob("*.png"))) != len(synchronized):
        raise RuntimeError(f"Incomplete synchronized camera frames: {missing[:10]}")

    total_weight = np.sum([remap.weight for remap in remaps], axis=0)
    coverage = np.where(total_weight > 1.0e-8, 255, 0).astype(np.uint8)
    cv2.imwrite(str(args.output_dir / "coverage_mask.png"), coverage)
    with (args.output_dir / "frames.csv").open("w", newline="", encoding="ascii") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ("panorama_timestamp_ns", "lidar_timestamp_ns", "image_name", "sync_delta_ms")
        )
        for panorama_time_ns, lidar_time_ns, _ in synchronized:
            writer.writerow(
                (
                    panorama_time_ns,
                    lidar_time_ns,
                    f"{panorama_time_ns}.png",
                    f"{abs(panorama_time_ns - lidar_time_ns) * 1.0e-6:.6f}",
                )
            )
    metadata = {
        "schema_version": 1,
        "mode": "coincident_aware",
        "width": args.width,
        "height": args.height,
        "frames": len(synchronized),
        "coverage_ratio": float((coverage > 0).mean()),
        "camera_names": [f"cam{index}" for index in range(5)],
    }
    (args.output_dir / "stitching.yaml").write_text(
        yaml.safe_dump(metadata, sort_keys=False), encoding="ascii"
    )


def prepare_input(args, work):
    from types import SimpleNamespace
    from dataset_common import invoke, image_message, ERP, NS
    from rosbags.rosbag1 import Writer
    hilti = SimpleNamespace(__file__=__file__, convert_main=convert_main)
    folder = work / 'panorama'
    command = ['--source-bag', args.source_bag, '--calibration-dir', args.calibration_dir,
               '--output-dir', folder, '--width', args.width, '--height', args.height]
    if args.max_frames:
        command += ['--max-frames', args.max_frames]
    invoke(hilti, command)
    rows = list(csv.DictReader((folder / 'frames.csv').open()))
    store = get_typestore(Stores.ROS1_NOETIC)
    source = work / 'erp.bag'
    sensors = {'/alphasense/imu': '/alphasense/imu', '/hesai/pandar': '/hesai/pandar'}
    end = int(rows[-1]['panorama_timestamp_ns']) + 200_000_000 if args.max_frames else None
    with Reader(args.source_bag) as reader, Writer(source) as writer:
        conns = [c for c in reader.connections if c.topic in sensors]
        outputs = {c.id: writer.add_connection(c.topic, c.msgtype,
                   msgdef=c.msgdef.data, md5sum=c.digest) for c in conns}
        for c, t, raw in reader.messages(connections=conns):
            if end is None or t <= end:
                writer.write(outputs[c.id], t, raw)
        camera = writer.add_connection(ERP, 'sensor_msgs/msg/Image', typestore=store)
        for i, row in enumerate(rows):
            ns = int(row['panorama_timestamp_ns'])
            image = cv2.imread(str(folder / 'erp' / row['image_name']), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError('Missing stitched panorama')
            header = store.types['std_msgs/msg/Header'](i, store.types['builtin_interfaces/msg/Time'](
                ns // NS, ns % NS), 'hilti_cam0_erp')
            msg = image_message(store, header, image)
            writer.write(camera, ns, store.serialize_ros1(msg, msg.__msgtype__))
    return source, sensors, folder / 'coverage_mask.png'


if __name__ == '__main__':
    from dataset_common import main
    main('hilti')
