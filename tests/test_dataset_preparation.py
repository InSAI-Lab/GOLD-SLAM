# SPDX-License-Identifier: GPL-3.0-or-later
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import cv2
from rosbags.rosbag1 import Reader, Writer
from rosbags.typesys import Stores, get_typestore

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from dataset_common import NS, ERP, image_message, normalize, sample_timestamps, stamp
from prepare_m2dgr import (Camera, SingleSourceStitcher, canonicalize_lidar_message,
                           fisheye_monotonic_limit, load_rig)


class DatasetPreparationTests(unittest.TestCase):
    def test_fisheye_principal_branch_limit(self):
        rig = load_rig(Path(__file__).resolve().parents[1] / 'config/datasets/m2dgr.yaml')
        rear = next(camera for camera in rig.cameras if camera.name == 'fifth')
        self.assertAlmostEqual(np.rad2deg(fisheye_monotonic_limit(rear.distortion)),
                               76.92343284453177, places=9)
        self.assertEqual(fisheye_monotonic_limit(np.zeros(4)), np.pi)
        for invalid in (np.zeros(3), [0., 0., np.nan, 0.], [0., 0., 0., np.inf]):
            with self.assertRaises(ValueError):
                fisheye_monotonic_limit(invalid)

    def test_folded_rays_rejected_without_changing_valid_projection(self):
        rig = load_rig(Path(__file__).resolve().parents[1] / 'config/datasets/m2dgr.yaml')
        rear = next(camera for camera in rig.cameras if camera.name == 'fifth')
        camera = replace(rear, width=1024, height=1024, T_lidar_camera=np.eye(4),
                         intrinsics=np.array([200., 200., 512., 512.]))
        angles = np.deg2rad([0., 30., 70., 76., 77., 85., 89.])
        rays = np.stack([np.sin(angles), np.zeros_like(angles), np.cos(angles)], axis=-1)[None]
        lens = np.full((1024, 1024), 255, np.uint8)
        intrinsic = np.array([[200., 0., 512.], [0., 200., 512.], [0., 0., 1.]])
        expected, _ = cv2.fisheye.projectPoints(rays, np.zeros(3), np.zeros(3),
                                               intrinsic, camera.distortion)
        for depth in (0., 2.5):
            with self.subTest(reference_depth_m=depth):
                remap = SingleSourceStitcher._build_remap(camera, lens, rays, np.zeros(3), depth, 190.)
                # Even the folded rays land inside the sensor: bounds alone miss them.
                self.assertTrue(((remap.map_x >= 0) & (remap.map_x < 1024)).all())
                np.testing.assert_array_equal(remap.valid, [[True] * 4 + [False] * 3])
                np.testing.assert_allclose(remap.map_x, expected[..., 0], atol=4e-5, rtol=0)
                np.testing.assert_allclose(remap.map_y, expected[..., 1], atol=4e-5, rtol=0)

    def test_later_increasing_branch_is_not_a_valid_ray(self):
        # This polynomial decreases, then increases again. A positive local
        # derivative must not admit the second increasing branch.
        distortion = np.array([-1., .3, 0., 0.])
        first_limit = np.sqrt(1. - np.sqrt(3.) / 3.)
        self.assertAlmostEqual(fisheye_monotonic_limit(distortion), first_limit)
        camera = Camera('test', '/test', 64, 64, np.array([10., 10., 32., 32.]),
                        distortion, np.eye(4), True, '')
        theta = 1.5
        self.assertGreater(1 - 3 * theta**2 + 1.5 * theta**4, 0)
        rays = np.array([[[np.sin(theta), 0., np.cos(theta)]]])
        remap = SingleSourceStitcher._build_remap(camera, np.full((64, 64), 255, np.uint8),
                                                 rays, np.zeros(3), 0., 190.)
        self.assertFalse(remap.valid.item())

    def test_sampling_keeps_integer_sensor_times(self):
        start = 1_700_000_000_123_456_789
        source = [start + i * 50_000_000 for i in range(9)]
        self.assertEqual(sample_timestamps(source, 10), source[::2])
        self.assertEqual(sample_timestamps(source, 10, 2), source[:4:2])
        for invalid in ([], [start, start], [start + 1, start]):
            with self.assertRaises(ValueError):
                sample_timestamps(invalid, 10)

    def test_bag_sampling_preserves_sensor_payloads_and_image_headers(self):
        store = get_typestore(Stores.ROS1_NOETIC)
        header = store.types['std_msgs/msg/Header']
        time = store.types['builtin_interfaces/msg/Time']
        sensor = store.types['std_msgs/msg/String']
        start = 1_700_000_000_123_456_789
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            source, destination = folder / 'raw.bag', folder / 'input.bag'
            with Writer(source) as writer:
                rgb = writer.add_connection('/rgb', 'sensor_msgs/msg/Image', typestore=store)
                lidar = writer.add_connection('/lidar', sensor.__msgtype__, typestore=store)
                payloads = []
                for i in range(5):
                    ns = start + i * 50_000_000
                    h = header(i, time(ns // NS, ns % NS), 'camera')
                    msg = image_message(store, h, np.full((2, 4, 3), i, np.uint8))
                    writer.write(rgb, ns + 1, store.serialize_ros1(msg, msg.__msgtype__))
                    raw = bytes(store.serialize_ros1(sensor('points-' + str(i)), sensor.__msgtype__))
                    payloads.append((ns + 2, raw))
                    writer.write(lidar, ns + 2, raw)
            args = SimpleNamespace(image_hz=10, max_frames=0, width=4, height=2, output_dir=folder)
            report = normalize(source, destination, '/rgb', {'/lidar': '/normalized_lidar'}, args)
            times, received = [], []
            with Reader(destination) as reader:
                for connection, recorded, raw in reader.messages():
                    if connection.topic == ERP:
                        msg = store.deserialize_ros1(raw, connection.msgtype)
                        times.append(stamp(msg))
                        self.assertEqual(recorded, stamp(msg) + 1)
                        self.assertEqual(msg.header.frame_id, 'camera')
                    else:
                        received.append((recorded, bytes(raw)))
            self.assertEqual(times, [start, start + 100_000_000, start + 200_000_000])
            self.assertEqual(received, payloads)
            self.assertEqual(report['output_images'], 3)

    def test_m2dgr_point_times_keep_absolute_acquisition_time(self):
        store = get_typestore(Stores.ROS1_NOETIC)
        types = store.types
        point_field = types['sensor_msgs/msg/PointField']
        fields = [point_field(name, offset, 7, 1) for offset, name in
                  enumerate(('x', 'y', 'z', 'intensity', 'ring', 'time'))]
        for field in fields:
            field.offset *= 4
        points = np.arange(18, dtype='<f4').reshape(3, 6)
        points[:, 5] = [-0.099, -0.05, 0.]
        original = points.copy()
        header_ns = 1_700_000_000_123_456_789
        header = types['std_msgs/msg/Header'](0, types['builtin_interfaces/msg/Time'](
            header_ns // NS, header_ns % NS), 'lidar')
        msg = types['sensor_msgs/msg/PointCloud2'](header, 1, 3, fields, False, 24, 72,
                                                points.view(np.uint8).reshape(-1), True)
        result, shifted, *_ = canonicalize_lidar_message(msg, types)
        converted = np.frombuffer(result.data, '<f4').reshape(3, 6)
        np.testing.assert_array_equal(converted[:, :5], original[:, :5])
        np.testing.assert_allclose((shifted - header_ns) / NS + converted[:, 5].astype(float),
                                   original[:, 5], atol=1e-8, rtol=0)
        self.assertEqual(float(converted[:, 5].min()), 0.)


if __name__ == '__main__':
    unittest.main()
