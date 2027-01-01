#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Convert an M2DGR ROS1 bag into a compact GOLD-SLAM v2 ERP bag."""

from __future__ import annotations

import argparse
import bisect
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from rosbags.rosbag1 import Reader, Writer
from rosbags.typesys import Stores, get_typestore


NANOSECONDS = 1_000_000_000
LIDAR_TOPIC = "/velodyne_points"
IMU_TOPIC = "/handsfree/imu"
PANORAMA_TOPIC = "/odgs/panorama"


@dataclass(frozen=True)
class Camera:
    name: str
    topic: str
    width: int
    height: int
    intrinsics: np.ndarray
    distortion: np.ndarray
    T_lidar_camera: np.ndarray
    panorama_source: bool
    exclusion_reason: str


@dataclass(frozen=True)
class Rig:
    virtual_T_lidar_camera: np.ndarray
    max_fov_degrees: float
    cameras: tuple[Camera, ...]


@dataclass(frozen=True)
class FrameMatch:
    index: int
    lidar_timestamp_ns: int
    panorama_timestamp_ns: int
    camera_timestamps_ns: dict[str, int]


@dataclass(frozen=True)
class Remap:
    camera: Camera
    map_x: np.ndarray
    map_y: np.ndarray
    valid: np.ndarray
    score: np.ndarray


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-bag", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--rig-calibration",
        type=Path,
        default=root / "config" / "datasets" / "m2dgr.yaml",
    )
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--sync-tolerance-ms", type=float, default=40.0)
    parser.add_argument("--max-frames", type=int, default=-1)
    parser.add_argument("--mask-samples", type=int, default=24)
    parser.add_argument("--mask-sample-stride", type=int, default=40)
    parser.add_argument("--mask-threshold", type=int, default=4)
    parser.add_argument(
        "--reference-depth-m",
        type=float,
        default=0.0,
        help="Finite-depth translation compensation; zero uses rotation-only projection.",
    )
    parser.add_argument(
        "--exposure-ema",
        type=float,
        default=0.0,
        help="Optional scalar gain smoothing; zero preserves measured camera colors.",
    )
    parser.add_argument("--compression", choices=("none", "bz2"), default="none")
    return parser.parse_args()


def _matrix(values: object, name: str) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.size != 16:
        raise ValueError(f"{name} must contain 16 values")
    matrix = matrix.reshape(4, 4)
    rotation = matrix[:3, :3]
    if not np.allclose(matrix[3], (0.0, 0.0, 0.0, 1.0), atol=1.0e-8):
        raise ValueError(f"{name} is not a homogeneous transform")
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1.0e-6):
        raise ValueError(f"{name} rotation is not orthonormal")
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=1.0e-6):
        raise ValueError(f"{name} rotation determinant is not one")
    return matrix


def load_rig(path: Path) -> Rig:
    document = yaml.safe_load(path.read_text(encoding="ascii"))
    document = document.get("preparation", {}).get("camera_rig", document)
    if document.get("schema_version") != 1:
        raise ValueError("Unsupported M2DGR rig schema")
    if document.get("camera_model") != "kannala_brandt8":
        raise ValueError("M2DGR conversion requires the Kannala-Brandt8 model")
    cameras = []
    for index, entry in enumerate(document["cameras"]):
        width, height = map(int, entry["image_size"])
        cameras.append(
            Camera(
                name=str(entry["name"]),
                topic=str(entry["topic"]),
                width=width,
                height=height,
                intrinsics=np.asarray(entry["intrinsics"], dtype=np.float64),
                distortion=np.asarray(entry["distortion"], dtype=np.float64),
                T_lidar_camera=_matrix(
                    entry["T_lidar_camera"], f"cameras[{index}].T_lidar_camera"
                ),
                panorama_source=bool(entry["panorama_source"]),
                exclusion_reason=str(entry.get("exclusion_reason", "")),
            )
        )
    topics = [camera.topic for camera in cameras]
    if len(cameras) != 6 or len(set(topics)) != len(topics):
        raise ValueError("The M2DGR rig must contain six unique camera topics")
    if sum(camera.panorama_source for camera in cameras) != 4:
        raise ValueError("The coincident-aware ERP must use four directional color cameras")
    return Rig(
        _matrix(
            document["virtual_camera"]["T_lidar_camera"],
            "virtual_camera.T_lidar_camera",
        ),
        float(document["max_fov_degrees"]),
        tuple(cameras),
    )


def header_timestamp_ns(message: Any) -> int:
    stamp = message.header.stamp
    return int(stamp.sec) * NANOSECONDS + int(stamp.nanosec)


def decode_compressed_image(message: Any, camera: Camera) -> np.ndarray:
    compressed = np.asarray(message.data, dtype=np.uint8)
    image = cv2.imdecode(compressed, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"OpenCV cannot decode {camera.topic}")
    image_format = str(message.format).lower()
    if image.ndim == 2:
        if image_format.startswith("bayer_rggb8"):
            image = cv2.cvtColor(image, cv2.COLOR_BayerRGGB2BGR)
        elif image_format.startswith("mono8"):
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        else:
            raise ValueError(f"Unsupported compressed image format: {message.format}")
    elif image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Unsupported decoded image shape: {image.shape}")
    if image.shape[:2] != (camera.height, camera.width):
        raise ValueError(
            f"{camera.topic} decoded to {image.shape[:2]}, expected "
            f"{(camera.height, camera.width)}"
        )
    return np.ascontiguousarray(image)


def source_lens_mask(maximum_gray: np.ndarray, threshold: int) -> np.ndarray:
    support = np.where(maximum_gray > threshold, 255, 0).astype(np.uint8)
    points = cv2.findNonZero(support)
    if points is None:
        raise ValueError("Cannot infer a fisheye lens footprint from black samples")
    hull = cv2.convexHull(points)
    mask = np.zeros_like(support)
    cv2.fillConvexPoly(mask, hull, 255)
    mask = cv2.erode(mask, np.ones((7, 7), dtype=np.uint8), iterations=1)
    if float((mask > 0).mean()) < 0.45:
        raise ValueError("Inferred fisheye lens footprint is unexpectedly small")
    return mask


def scan_source(
    source: Path,
    rig: Rig,
    typestore: Any,
    mask_samples: int,
    sample_stride: int,
    mask_threshold: int,
) -> tuple[dict[str, list[int]], dict[str, np.ndarray], dict[str, str]]:
    all_topics = [camera.topic for camera in rig.cameras] + [LIDAR_TOPIC]
    timestamps = {topic: [] for topic in all_topics}
    maxima = {
        camera.topic: np.zeros((camera.height, camera.width), dtype=np.uint8)
        for camera in rig.cameras
        if camera.panorama_source
    }
    sample_counts = {topic: 0 for topic in maxima}
    formats: dict[str, str] = {}
    by_topic = {camera.topic: camera for camera in rig.cameras}
    with Reader(source) as reader:
        connections = [connection for connection in reader.connections if connection.topic in timestamps]
        present = {connection.topic for connection in connections}
        missing = set(all_topics) - present
        if missing:
            raise ValueError(f"M2DGR bag is missing required topics: {sorted(missing)}")
        topic_indices = {topic: 0 for topic in timestamps}
        for connection, _, raw in reader.messages(connections=connections):
            message = typestore.deserialize_ros1(raw, connection.msgtype)
            topic = connection.topic
            timestamps[topic].append(header_timestamp_ns(message))
            if topic in by_topic:
                formats.setdefault(topic, str(message.format))
            index = topic_indices[topic]
            topic_indices[topic] += 1
            if (
                topic in maxima
                and sample_counts[topic] < mask_samples
                and index % sample_stride == 0
            ):
                image = decode_compressed_image(message, by_topic[topic])
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                np.maximum(maxima[topic], gray, out=maxima[topic])
                sample_counts[topic] += 1
    lens_masks = {
        topic: source_lens_mask(maximum, mask_threshold)
        for topic, maximum in maxima.items()
    }
    return timestamps, lens_masks, formats


def nearest_timestamp(timestamps: list[int], target: int) -> int:
    position = bisect.bisect_left(timestamps, target)
    candidates = timestamps[max(0, position - 1) : min(len(timestamps), position + 1)]
    if not candidates:
        raise ValueError("Cannot synchronize an empty timestamp stream")
    return min(candidates, key=lambda value: abs(value - target))


def match_frames(
    timestamps: dict[str, list[int]], rig: Rig, tolerance_ns: int, max_frames: int
) -> tuple[list[FrameMatch], list[int]]:
    matches = []
    dropped = []
    for lidar_index, lidar_time in enumerate(timestamps[LIDAR_TOPIC]):
        camera_times = {
            camera.topic: nearest_timestamp(timestamps[camera.topic], lidar_time)
            for camera in rig.cameras
        }
        if max(abs(value - lidar_time) for value in camera_times.values()) > tolerance_ns:
            dropped.append(lidar_index)
            continue
        panorama_time = int(np.median(np.fromiter(camera_times.values(), dtype=np.int64)))
        matches.append(FrameMatch(len(matches), lidar_time, panorama_time, camera_times))
    if max_frames > 0:
        matches = matches[:max_frames]
        matches = [
            FrameMatch(index, match.lidar_timestamp_ns, match.panorama_timestamp_ns,
                       match.camera_timestamps_ns)
            for index, match in enumerate(matches)
        ]
    panorama_times = [match.panorama_timestamp_ns for match in matches]
    if not matches:
        raise ValueError("No synchronized M2DGR frames satisfy the tolerance")
    if panorama_times != sorted(panorama_times) or len(set(panorama_times)) != len(matches):
        raise ValueError("Matched panorama timestamps are not strictly increasing")
    return matches, dropped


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
    )


def fisheye_monotonic_limit(distortion: np.ndarray) -> float:
    """First stationary radius of the KB model, measured from the optical axis.

    Beyond this angle the polynomial can map a second ray to the same sensor
    pixel. Image bounds and a lens mask alone do not exclude that folded branch.
    """
    coefficients = np.asarray(distortion, dtype=np.float64)
    if coefficients.shape != (4,) or not np.isfinite(coefficients).all():
        raise ValueError("Fisheye distortion must contain four finite coefficients")
    derivative = np.r_[1.0, coefficients * np.array([3.0, 5.0, 7.0, 9.0])]
    roots = np.polynomial.polynomial.polyroots(derivative)
    angles = [
        float(np.sqrt(root.real))
        for root in roots
        if root.real > 0.0 and abs(root.imag) <= 1.0e-10 * max(1.0, abs(root.real))
    ]
    return min([np.pi, *angles])


class SingleSourceStitcher:
    """ERP stitcher with one source camera per pixel and optional depth compensation."""

    def __init__(
        self,
        rig: Rig,
        lens_masks: dict[str, np.ndarray],
        width: int,
        height: int,
        exposure_ema: float,
        reference_depth_m: float,
    ) -> None:
        if width != 2 * height:
            raise ValueError("ERP output must have a 2:1 aspect ratio")
        if not 0.0 <= exposure_ema <= 1.0:
            raise ValueError("Exposure EMA must be in [0, 1]")
        if reference_depth_m < 0.0:
            raise ValueError("Reference depth must be nonnegative")
        self.width = width
        self.height = height
        self.exposure_ema = exposure_ema
        self.reference_depth_m = reference_depth_m
        self.cameras = tuple(camera for camera in rig.cameras if camera.panorama_source)
        directions_virtual = output_directions(width, height)
        directions_lidar = directions_virtual @ rig.virtual_T_lidar_camera[:3, :3].T
        self.remaps = tuple(
            self._build_remap(
                camera,
                lens_masks[camera.topic],
                directions_lidar,
                rig.virtual_T_lidar_camera[:3, 3],
                reference_depth_m,
                rig.max_fov_degrees,
            )
            for camera in self.cameras
        )
        scores = np.stack([remap.score for remap in self.remaps], axis=0)
        self.owner = np.argmax(scores, axis=0).astype(np.int8)
        self.coverage_mask = np.max(scores, axis=0) > 0.0
        self.owner[~self.coverage_mask] = -1
        self._log_gains: np.ndarray | None = None

    @staticmethod
    def _build_remap(
        camera: Camera,
        lens_mask: np.ndarray,
        directions_lidar: np.ndarray,
        virtual_origin_lidar: np.ndarray,
        reference_depth_m: float,
        max_fov_degrees: float,
    ) -> Remap:
        if reference_depth_m > 0.0:
            points_lidar = (
                reference_depth_m * directions_lidar + virtual_origin_lidar
            )
            directions_camera = (
                points_lidar - camera.T_lidar_camera[:3, 3]
            ) @ camera.T_lidar_camera[:3, :3]
        else:
            directions_camera = directions_lidar @ camera.T_lidar_camera[:3, :3]
        x, y, z = np.moveaxis(directions_camera, -1, 0)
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
        geometric_valid = (
            (map_x >= 0.0)
            & (map_x <= camera.width - 1.0)
            & (map_y >= 0.0)
            & (map_y <= camera.height - 1.0)
            & (theta <= np.deg2rad(0.5 * max_fov_degrees))
            & (theta < fisheye_monotonic_limit(camera.distortion))
        )
        map_x32 = map_x.astype(np.float32)
        map_y32 = map_y.astype(np.float32)
        sampled_lens = cv2.remap(
            lens_mask,
            map_x32,
            map_y32,
            interpolation=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
        )
        valid = geometric_valid & (sampled_lens > 0)
        interior = cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, 3)
        optical_axis = np.clip(0.5 * (np.cos(theta) + 1.0), 0.0, 1.0)
        score = np.where(valid, np.clip(interior / 8.0, 0.0, 1.0) * optical_axis**8, 0.0)
        return Remap(camera, map_x32, map_y32, valid, score.astype(np.float32))

    def stitch(self, images: dict[str, np.ndarray]) -> tuple[np.ndarray, dict[str, float]]:
        warped = []
        for remap in self.remaps:
            warped.append(
                cv2.remap(
                    images[remap.camera.topic],
                    remap.map_x,
                    remap.map_y,
                    interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                ).astype(np.float32)
            )
        if self.exposure_ema > 0.0:
            target_logs = self._estimate_log_gains(warped)
            if self._log_gains is None or self.exposure_ema >= 1.0:
                self._log_gains = target_logs
            else:
                self._log_gains = (
                    (1.0 - self.exposure_ema) * self._log_gains
                    + self.exposure_ema * target_logs
                )
            gains = np.exp(self._log_gains)
        else:
            gains = np.ones(len(self.remaps), dtype=np.float64)
        panorama = np.zeros((self.height, self.width, 3), dtype=np.float32)
        for index, image in enumerate(warped):
            owned = self.owner == index
            panorama[owned] = image[owned] * gains[index]
        panorama = np.clip(np.rint(panorama), 0.0, 255.0).astype(np.uint8)
        metrics = self._seam_metrics(panorama)
        metrics.update(
            {f"gain_{camera.name}": float(gains[index]) for index, camera in enumerate(self.cameras)}
        )
        return panorama, metrics

    def _estimate_log_gains(self, warped: list[np.ndarray]) -> np.ndarray:
        equations = []
        values = []
        luminance = [
            cv2.cvtColor(np.clip(image, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
            for image in warped
        ]
        for first in range(len(self.remaps)):
            for second in range(first + 1, len(self.remaps)):
                valid = self.remaps[first].valid & self.remaps[second].valid
                valid &= (luminance[first] > 12.0) & (luminance[first] < 243.0)
                valid &= (luminance[second] > 12.0) & (luminance[second] < 243.0)
                if int(valid.sum()) < 1000:
                    continue
                first_values = luminance[first][valid]
                second_values = luminance[second][valid]
                stride = max(1, first_values.size // 50000)
                delta = np.median(
                    np.log(second_values[::stride] + 1.0)
                    - np.log(first_values[::stride] + 1.0)
                )
                row = np.zeros(len(self.remaps), dtype=np.float64)
                row[first] = 1.0
                row[second] = -1.0
                equations.append(row)
                values.append(float(delta))
        anchor = np.zeros(len(self.remaps), dtype=np.float64)
        anchor[0] = 1.0
        equations.append(anchor)
        values.append(0.0)
        solution, *_ = np.linalg.lstsq(np.stack(equations), np.asarray(values), rcond=None)
        return np.clip(solution, np.log(2.0 / 3.0), np.log(1.5))

    def _seam_metrics(self, panorama: np.ndarray) -> dict[str, float]:
        gray = cv2.cvtColor(panorama, cv2.COLOR_BGR2GRAY).astype(np.float32)
        horizontal_boundary = (
            (self.owner[:, 1:] != self.owner[:, :-1])
            & (self.owner[:, 1:] >= 0)
            & (self.owner[:, :-1] >= 0)
        )
        vertical_boundary = (
            (self.owner[1:, :] != self.owner[:-1, :])
            & (self.owner[1:, :] >= 0)
            & (self.owner[:-1, :] >= 0)
        )
        differences = []
        if np.any(horizontal_boundary):
            differences.append(np.abs(gray[:, 1:] - gray[:, :-1])[horizontal_boundary])
        if np.any(vertical_boundary):
            differences.append(np.abs(gray[1:, :] - gray[:-1, :])[vertical_boundary])
        seam = np.concatenate(differences) if differences else np.zeros(1, dtype=np.float32)
        return {
            "seam_pixels": int(seam.size),
            "seam_luma_l1_mean": float(seam.mean()),
            "seam_luma_l1_p95": float(np.percentile(seam, 95)),
        }


def canonicalize_lidar_message(
    message: Any, types: dict[str, type]
) -> tuple[Any, int, float, float, float, float]:
    fields = {field.name: field for field in message.fields}
    required = {"x", "y", "z", "intensity", "ring", "time"}
    if not required.issubset(fields):
        raise ValueError(f"M2DGR PointCloud2 fields are incomplete: {sorted(fields)}")
    time_field = fields["time"]
    if int(time_field.datatype) != 7 or int(time_field.count) != 1:
        raise ValueError("M2DGR time field must be one FLOAT32 value")
    count = int(message.width) * int(message.height)
    raw = np.asarray(message.data, dtype=np.uint8).copy()
    byte_order = ">" if message.is_bigendian else "<"
    dtype = np.dtype(
        {
            "names": ["time"],
            "formats": [byte_order + "f4"],
            "offsets": [int(time_field.offset)],
            "itemsize": int(message.point_step),
        }
    )
    times = np.frombuffer(raw, dtype=dtype, count=count)["time"]
    finite = np.isfinite(times)
    if not np.any(finite):
        raise ValueError("M2DGR point cloud has no finite point times")
    raw_min = float(times[finite].min())
    raw_max = float(times[finite].max())
    scan_start_ns = header_timestamp_ns(message) + round(raw_min * NANOSECONDS)
    times[finite] -= np.float32(raw_min)
    normalized_min = float(times[finite].min())
    normalized_max = float(times[finite].max())
    message.data = raw
    message.header.stamp = ros_time(types, scan_start_ns)
    return message, scan_start_ns, raw_min, raw_max, normalized_min, normalized_max


def ros_time(types: dict[str, type], timestamp_ns: int):
    return types["builtin_interfaces/msg/Time"](
        sec=timestamp_ns // NANOSECONDS,
        nanosec=timestamp_ns % NANOSECONDS,
    )


def image_message(types: dict[str, type], index: int, timestamp_ns: int, image: np.ndarray):
    header = types["std_msgs/msg/Header"](
        seq=index,
        stamp=ros_time(types, timestamp_ns),
        frame_id="m2dgr_erp",
    )
    height, width = image.shape[:2]
    return types["sensor_msgs/msg/Image"](
        header,
        height,
        width,
        "bgr8",
        0,
        width * 3,
        image.reshape(-1),
    )


def save_source_masks(path: Path, rig: Rig, lens_masks: dict[str, np.ndarray]) -> None:
    panels = []
    for camera in rig.cameras:
        if camera.topic in lens_masks:
            mask = lens_masks[camera.topic]
        else:
            mask = np.zeros((camera.height, camera.width), dtype=np.uint8)
        panel = cv2.resize(mask, (320, 256), interpolation=cv2.INTER_NEAREST)
        panel = cv2.cvtColor(panel, cv2.COLOR_GRAY2BGR)
        status = "source" if camera.panorama_source else "audit only"
        cv2.putText(panel, f"{camera.name}: {status}", (8, 26), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (0, 255, 0), 2, cv2.LINE_AA)
        panels.append(panel)
    montage = np.vstack((np.hstack(panels[:3]), np.hstack(panels[3:])))
    if not cv2.imwrite(str(path), montage):
        raise RuntimeError(f"Cannot write {path}")


def save_ownership(path: Path, stitcher: SingleSourceStitcher) -> None:
    palette = np.asarray(
        ((230, 159, 0), (86, 180, 233), (0, 158, 115), (213, 94, 0)),
        dtype=np.uint8,
    )
    image = np.zeros((stitcher.height, stitcher.width, 3), dtype=np.uint8)
    for index in range(len(stitcher.cameras)):
        image[stitcher.owner == index] = palette[index]
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Cannot write {path}")


def summarize(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "p95": float(np.percentile(array, 95)),
        "max": float(array.max()),
    }


def convert_main() -> None:
    args = parse_args()
    if not args.source_bag.is_file():
        raise FileNotFoundError(args.source_bag)
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.mask_samples <= 0 or args.mask_sample_stride <= 0:
        raise ValueError("Mask sample count and stride must be positive")
    if args.sync_tolerance_ms <= 0.0:
        raise ValueError("Sync tolerance must be positive")
    rig = load_rig(args.rig_calibration)
    typestore = get_typestore(Stores.ROS1_NOETIC)
    types = typestore.types
    timestamps, lens_masks, image_formats = scan_source(
        args.source_bag,
        rig,
        typestore,
        args.mask_samples,
        args.mask_sample_stride,
        args.mask_threshold,
    )
    matches, dropped = match_frames(
        timestamps,
        rig,
        round(args.sync_tolerance_ms * 1.0e6),
        args.max_frames,
    )
    stitcher = SingleSourceStitcher(
        rig,
        lens_masks,
        args.width,
        args.height,
        args.exposure_ema,
        args.reference_depth_m,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    if temporary.exists():
        raise FileExistsError(temporary)
    selected: dict[str, dict[int, list[int]]] = {
        camera.topic: {} for camera in rig.cameras
    }
    for match in matches:
        for topic, timestamp_ns in match.camera_timestamps_ns.items():
            selected[topic].setdefault(timestamp_ns, []).append(match.index)
    pending: list[dict[str, np.ndarray | None]] = [dict() for _ in matches]
    frame_rows: list[dict[str, Any]] = []
    preview_frames: dict[int, np.ndarray] = {}
    preview_indices = {0, len(matches) // 2, len(matches) - 1}
    by_topic = {camera.topic: camera for camera in rig.cameras}
    next_frame = 0
    imu_messages = 0
    lidar_messages = 0
    raw_point_time_min = float("inf")
    raw_point_time_max = float("-inf")
    point_time_min = float("inf")
    point_time_max = float("-inf")
    copy_end_ns = None
    if args.max_frames > 0:
        copy_end_ns = matches[-1].lidar_timestamp_ns + round(0.2 * NANOSECONDS)

    try:
        writer = Writer(temporary)
        if args.compression == "bz2":
            writer.set_compression(Writer.CompressionFormat.BZ2)
        with writer, Reader(args.source_bag) as reader:
            connections = [
                connection
                for connection in reader.connections
                if connection.topic in {*selected, LIDAR_TOPIC, IMU_TOPIC}
            ]
            output_connections = {
                "imu": writer.add_connection(
                    IMU_TOPIC, "sensor_msgs/msg/Imu", typestore=typestore
                ),
                "lidar": writer.add_connection(
                    LIDAR_TOPIC, "sensor_msgs/msg/PointCloud2", typestore=typestore
                ),
                "panorama": writer.add_connection(
                    PANORAMA_TOPIC, "sensor_msgs/msg/Image", typestore=typestore
                ),
            }
            for connection, bag_time_ns, raw in reader.messages(connections=connections):
                message = typestore.deserialize_ros1(raw, connection.msgtype)
                timestamp_ns = header_timestamp_ns(message)
                if copy_end_ns is not None and timestamp_ns > copy_end_ns:
                    if next_frame == len(matches) and bag_time_ns > copy_end_ns + NANOSECONDS:
                        break
                    continue
                if connection.topic == IMU_TOPIC:
                    writer.write(
                        output_connections["imu"],
                        timestamp_ns,
                        typestore.serialize_ros1(message, "sensor_msgs/msg/Imu"),
                    )
                    imu_messages += 1
                    continue
                if connection.topic == LIDAR_TOPIC:
                    (
                        message,
                        scan_start_ns,
                        raw_min,
                        raw_max,
                        local_min,
                        local_max,
                    ) = canonicalize_lidar_message(message, types)
                    raw_point_time_min = min(raw_point_time_min, raw_min)
                    raw_point_time_max = max(raw_point_time_max, raw_max)
                    point_time_min = min(point_time_min, local_min)
                    point_time_max = max(point_time_max, local_max)
                    writer.write(
                        output_connections["lidar"],
                        scan_start_ns,
                        typestore.serialize_ros1(message, "sensor_msgs/msg/PointCloud2"),
                    )
                    lidar_messages += 1
                    continue

                frame_indices = selected[connection.topic].get(timestamp_ns, ())
                if not frame_indices:
                    continue
                camera = by_topic[connection.topic]
                image = decode_compressed_image(message, camera) if camera.panorama_source else None
                for frame_index in frame_indices:
                    pending[frame_index][connection.topic] = image
                while next_frame < len(matches) and len(pending[next_frame]) == len(rig.cameras):
                    match = matches[next_frame]
                    images = {
                        topic: value
                        for topic, value in pending[next_frame].items()
                        if value is not None
                    }
                    panorama, metrics = stitcher.stitch(images)
                    output_message = image_message(
                        types, next_frame, match.panorama_timestamp_ns, panorama
                    )
                    writer.write(
                        output_connections["panorama"],
                        match.panorama_timestamp_ns,
                        typestore.serialize_ros1(output_message, "sensor_msgs/msg/Image"),
                    )
                    row: dict[str, Any] = {
                        "frame": next_frame,
                        "panorama_timestamp_ns": match.panorama_timestamp_ns,
                        "lidar_timestamp_ns": match.lidar_timestamp_ns,
                        "panorama_lidar_delta_ms": (
                            match.panorama_timestamp_ns - match.lidar_timestamp_ns
                        ) * 1.0e-6,
                        **metrics,
                    }
                    for camera_entry in rig.cameras:
                        camera_time = match.camera_timestamps_ns[camera_entry.topic]
                        row[f"{camera_entry.name}_timestamp_ns"] = camera_time
                        row[f"{camera_entry.name}_lidar_delta_ms"] = (
                            camera_time - match.lidar_timestamp_ns
                        ) * 1.0e-6
                    frame_rows.append(row)
                    if next_frame in preview_indices:
                        preview_frames[next_frame] = panorama.copy()
                    pending[next_frame].clear()
                    next_frame += 1
                    if next_frame % 100 == 0 or next_frame == len(matches):
                        print(f"Stitched {next_frame}/{len(matches)} ERP frames", flush=True)
        if next_frame != len(matches):
            raise RuntimeError(f"Only assembled {next_frame}/{len(matches)} panorama frames")
        temporary.replace(args.output)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise

    prefix = args.output.with_suffix("")
    mask_path = prefix.with_name(prefix.name + "_valid_mask.png")
    frames_path = prefix.with_name(prefix.name + "_frames.csv")
    metadata_path = prefix.with_name(prefix.name + "_conversion.yaml")
    source_masks_path = prefix.with_name(prefix.name + "_source_masks.png")
    ownership_path = prefix.with_name(prefix.name + "_ownership.png")
    preview_path = prefix.with_name(prefix.name + "_stitch_preview.png")
    valid_mask = np.where(stitcher.coverage_mask, 255, 0).astype(np.uint8)
    if not cv2.imwrite(str(mask_path), valid_mask):
        raise RuntimeError(f"Cannot write {mask_path}")
    save_source_masks(source_masks_path, rig, lens_masks)
    save_ownership(ownership_path, stitcher)
    previews = []
    for index in sorted(preview_frames):
        image = preview_frames[index].copy()
        cv2.putText(image, f"frame {index}", (12, 32), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 255, 0), 2, cv2.LINE_AA)
        previews.append(image)
    if previews and not cv2.imwrite(str(preview_path), np.vstack(previews)):
        raise RuntimeError(f"Cannot write {preview_path}")
    with frames_path.open("w", newline="", encoding="ascii") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(frame_rows[0]))
        writer.writeheader()
        writer.writerows(frame_rows)

    camera_delta_abs = [
        abs(match.camera_timestamps_ns[camera.topic] - match.lidar_timestamp_ns) * 1.0e-6
        for match in matches
        for camera in rig.cameras
    ]
    camera_spans = [
        (max(match.camera_timestamps_ns.values()) - min(match.camera_timestamps_ns.values()))
        * 1.0e-6
        for match in matches
    ]
    metadata = {
        "schema_version": 1,
        "source_bag": str(args.source_bag.resolve()),
        "bag": str(args.output.resolve()),
        "rig_calibration": str(args.rig_calibration.resolve()),
        "frames": len(matches),
        "imu_messages": imu_messages,
        "lidar_messages": lidar_messages,
        "image_size": [args.width, args.height],
        "topics": {"imu": IMU_TOPIC, "lidar": LIDAR_TOPIC, "panorama": PANORAMA_TOPIC},
        "stitching": {
            "projection": (
                "finite_depth_translation_compensated_kannala_brandt8"
                if args.reference_depth_m > 0.0
                else "rotation_only_kannala_brandt8"
            ),
            "reference_depth_m": args.reference_depth_m,
            "projection_validity": "image bounds, lens footprint and the increasing KB branch from the optical axis",
            "maximum_ray_angle_degrees": {
                camera.name: float(np.rad2deg(min(
                    np.deg2rad(0.5 * rig.max_fov_degrees),
                    fisheye_monotonic_limit(camera.distortion),
                )))
                for camera in stitcher.cameras
            },
            "composition": "fixed_single_source_ownership",
            "exposure_compensation": (
                "smoothed_scalar_overlap_gain" if args.exposure_ema > 0.0 else "disabled"
            ),
            "exposure_ema": args.exposure_ema,
            "panorama_sources": [camera.name for camera in stitcher.cameras],
            "audit_only_cameras": {
                camera.name: camera.exclusion_reason
                for camera in rig.cameras
                if not camera.panorama_source
            },
            "coverage_ratio": float(stitcher.coverage_mask.mean()),
            "ownership_ratio": {
                camera.name: float((stitcher.owner == index).mean())
                for index, camera in enumerate(stitcher.cameras)
            },
            "seam_luma_l1_mean": summarize(
                [float(row["seam_luma_l1_mean"]) for row in frame_rows]
            ),
            "seam_luma_l1_p95": summarize(
                [float(row["seam_luma_l1_p95"]) for row in frame_rows]
            ),
        },
        "synchronization": {
            "anchor": "lidar_scan",
            "panorama_timestamp": "median_of_selected_camera_header_timestamps",
            "tolerance_ms": args.sync_tolerance_ms,
            "matched_lidar_scans": len(matches),
            "source_lidar_scans": len(timestamps[LIDAR_TOPIC]),
            "dropped_lidar_indices": dropped,
            "camera_to_lidar_abs_delta_ms": summarize(camera_delta_abs),
            "camera_span_ms": summarize(camera_spans),
        },
        "lidar_timing": {
            "source": "measured_velodyne_driver_time_field",
            "source_header_reference": "scan_end",
            "source_point_time_range_s": [raw_point_time_min, raw_point_time_max],
            "output_header_reference": "first_measured_point",
            "output_point_time_range_s": [point_time_min, point_time_max],
            "absolute_point_timestamps_preserved": True,
        },
        "source_image_formats": image_formats,
        "limitations": [
            "The fisheye cameras are not co-located; dense parallax cannot be removed without scene depth.",
            "Single-source ownership prevents overlap ghosting but leaves one hard seam between adjacent camera views.",
            "The cameras are staggered by up to roughly one 15 Hz frame period; every selected timestamp is recorded in the frame CSV.",
        ],
    }
    metadata_path.write_text(yaml.safe_dump(metadata, sort_keys=False), encoding="ascii")
    print(
        f"Wrote {args.output}: {len(matches)} ERP, {lidar_messages} LiDAR, "
        f"{imu_messages} IMU; coverage {stitcher.coverage_mask.mean():.3f}"
    )


if __name__ == '__main__':
    from dataset_common import main
    main('m2dgr')
