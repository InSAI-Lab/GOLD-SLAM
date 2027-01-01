#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Normalize the M3DGR panorama, MID360 and IMU streams for GOLD-SLAM v2."""
from pathlib import Path

IMAGE_TOPIC = '/cv_camera/image_raw/compressed'
SENSOR_TOPICS = {
    '/livox/mid360/lidar': '/m3dgr/mid360/lidar',
    '/livox/mid360/imu': '/m3dgr/mid360/imu',
}


def prepare_input(args, work):
    mask = Path(__file__).resolve().parents[1] / 'config/datasets/m3dgr_mid360_mask.png'
    return args.source_bag, SENSOR_TOPICS, mask


if __name__ == '__main__':
    from dataset_common import main
    main('m3dgr')
