# Copyright (C) 2026 Weicong Zhang.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression checks for opacity thresholds and paired evaluation metrics."""
import importlib.util
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

spec = importlib.util.spec_from_file_location(
    'blend_stats', Path(__file__).resolve().parents[1]/'tools/blend_stats.py')
stats = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stats)


class DensityStatsTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.model = self.directory/'map.bin'
        (self.directory/'blends.csv').write_text(
            'frame_index,split,blends,valid_pixels\n'
            '4,train,800,8\n11,test,15,5\n22,test,35,7\n')

    def test_alpha_and_pixel_weighting(self):
        # The map has FP32 logits, including exact bin boundaries.
        logits = np.array([-7., -np.log(254.), -np.log(9.), 0., np.log(9.), 3.], dtype='<f4')
        n = len(logits)
        for degree in range(4):
            with self.subTest(degree=degree):
                with self.model.open('wb') as f:
                    f.write(struct.pack('<q', n))
                    f.write(bytes(n*4*(3 + 3*(degree+1)**2)))
                    f.write(logits.tobytes())
                    f.write(bytes(n*4*7))
                result = stats.density_summary(self.model, self.directory, [11,22])
                self.assertEqual(result, dict(below_floor=1/6, opacity_low=2/6,
                                              opacity_high=1/6, blends_per_pixel=50/12))

    def test_frame_order_and_layout(self):
        with self.assertRaisesRegex(ValueError,'Unpaired'):
            stats.density_summary(self.model, self.directory,[22,11])
        self.model.write_bytes(struct.pack('<q', 12))
        with self.assertRaisesRegex(ValueError,'layout'):
            stats.density_summary(self.model, self.directory,[11,22])
