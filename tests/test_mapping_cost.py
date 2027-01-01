# Copyright (C) 2026 Weicong Zhang.
# SPDX-License-Identifier: GPL-3.0-or-later
from tempfile import TemporaryDirectory
import unittest
from pathlib import Path
from gold_slam.cli import mapping_cost, processing_metrics


class CostScopeTest(unittest.TestCase):
    def test_nested_optimization_and_export_are_not_added_twice(self):
        with TemporaryDirectory() as directory:
            run = Path(directory)
            (run/'mapping').mkdir()
            (run/'refinement').mkdir()
            (run/'mapping/mapping_events.csv').write_text(
                'category,start_ns,end_ns\n'
                'mapping_frame,2000000000,5000000000\n'
                'optimization,3000000000,4000000000\n'
                'freeze_checkpoint_export,5000000000,6000000000\n')
            (run/'mapping/batches.csv').write_text(
                'views,updates,retries,workspace_bytes\n7,2,0,16\n4,1,2,12\n')
            cost = mapping_cost(run, 1000000000)
            self.assertEqual(cost['mapping_s'], 3)
            self.assertEqual(cost['optimization_s'], 1)
            self.assertEqual(cost['fused_online'],
                             dict(views=11, updates=3, retries=2, max_workspace_bytes=16))
            self.assertEqual(cost['through_online_s'], 4)
            self.assertNotIn('through_refinement_s', cost)
            (run/'refinement/phases.csv').write_text(
                'end_ns,wall_s\n8000000000,2\n10000000000,1\n')
            cost = mapping_cost(run, 1000000000)
            self.assertEqual(cost['mapping_s'], 6)
            self.assertEqual(cost['through_refinement_s'], 9)
            self.assertEqual(processing_metrics(cost),
                             dict(processed_frames=1, processing_s=4, processing_fps=0.25))

    def test_only_mapping_events_contribute_frames(self):
        with TemporaryDirectory() as directory:
            run = Path(directory)
            (run/'mapping').mkdir()
            events = run/'mapping/mapping_events.csv'
            events.write_text('category,start_ns,end_ns\n'
                              'mapping_frame,2000000000,3000000000\n'
                              'mapping_frame,4000000000,5000000000\n'
                              'freeze_checkpoint_export,5000000000,15000000000\n')
            self.assertEqual(processing_metrics(mapping_cost(run, 1000000000)),
                             dict(processed_frames=2, processing_s=4, processing_fps=0.5))
            events.write_text('category,start_ns,end_ns\n')
            self.assertEqual(processing_metrics(mapping_cost(run, 1000000000)), {})
