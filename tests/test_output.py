# SPDX-License-Identifier: GPL-3.0-or-later

"""Ensure output compaction cannot discard the only valid map or an external file."""
import json
import struct
import tempfile
import unittest
from pathlib import Path
from gold_slam.output import finalize


class OutputTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / 'run'
        self.work = self.root / '.work'
        for name in ('frontend', 'mapping/raw/.nonkeyframe_cache', 'mapping/checkpoint', 'refinement/previews/frame_000099'):
            (self.work / name).mkdir(parents=True)
        self.mask = Path(self.temp.name) / 'mask.png'
        self.mask.write_bytes(b'mask')
        self.config = {'output': {'keep_intermediates': False}, 'mapping': {'enabled': True},
                       'refinement': {'enabled': True}, 'mapping_parameters': {'sh_degree': 3, 'metric_mask_path': str(self.mask)}}
        self.result = {'status': 'completed', 'wall_s': 1}
        for name in ('frontend/gs_input.bag', 'mapping/raw/.nonkeyframe_cache/view.pt', 'mapping/checkpoint/state.pt',
                     'mapping/raw/point_cloud.ply', 'refinement/model_stage1.bin'):
            (self.work / name).write_bytes(b'intermediate')
        (self.work / 'frontend/trajectory_post_vio.txt').write_text('0 0 0 0 0 0 0 1\n')
        (self.work / 'effective_config.yaml').write_text('config: test\n')
        (self.work / 'runtime.json').write_text('{}')
        (self.work / 'refinement/refinement.json').write_text(json.dumps({'status': 'completed', 'gaussians': 1}))
        self.model = self.work / 'refinement/model.bin'
        self.data = struct.pack('<q', 1) + b'\0' * (59 * 4)
        self.model.write_bytes(self.data)
        (self.work / 'mapping/native_views.bin').write_bytes(struct.pack('<iii', 1, 16, 8) + b'\0' * 148)
        (self.work / 'mapping/native_view_indices.csv').write_text('index\n0\n')
        (self.work / 'refinement/previews/frame_000099/render.png').write_bytes(b'final render')

    def tearDown(self):
        self.temp.cleanup()

    def test_success_retains_final_artifacts_and_removes_handoffs(self):
        result = finalize(self.root, self.config, self.result)
        from gold_slam.gaussian_io import convert, sha256
        final=self.root/'model/gaussians.ply'
        restored=Path(self.temp.name)/'restored.bin'
        convert(final,restored)
        self.assertEqual(restored.read_bytes(),self.data)
        self.assertEqual(result['final_map'], 'model/gaussians.ply')
        self.assertEqual(result['map']['sha256'],sha256(final))
        self.assertFalse((self.root/'model/gaussians.bin').exists())
        self.assertFalse((self.root/'logs/refinement/model.bin').exists())
        self.assertTrue((self.root / 'previews/frame_000099/render.png').is_file())
        self.assertFalse(list(self.root.rglob('*.pt')))
        self.assertFalse(list(self.root.rglob('*.bag')))
        self.assertEqual(list(self.root.rglob('*.ply')),[final])
        self.assertEqual(len(list(self.root.rglob('*stage1*'))), 0)
        self.assertFalse(self.work.exists())
        self.assertEqual(self.mask.read_bytes(), b'mask')

    def test_truncated_final_map_preserves_original_and_checkpoint(self):
        self.model.write_bytes(self.data[:-1])
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            finalize(self.root, self.config, self.result)
        self.assertTrue((self.work / 'mapping/checkpoint/state.pt').is_file())
        self.assertTrue((self.work / 'mapping/raw/point_cloud.ply').is_file())
        self.assertFalse((self.root / 'model').exists())

    def test_failed_run_cannot_be_compacted(self):
        self.result['status'] = 'failed'
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            finalize(self.root, self.config, self.result)
        self.assertTrue(self.model.is_file())

    def test_symlink_is_not_followed_or_deleted(self):
        cache = self.work / 'mapping/checkpoint/state.pt'
        cache.unlink()
        cache.symlink_to(self.mask)
        with self.assertRaisesRegex(ValueError, 'symlink'):
            finalize(self.root, self.config, self.result)
        self.assertEqual(self.mask.read_bytes(), b'mask')
        self.assertTrue(self.model.is_file())

    def test_missing_camera_preserves_map(self):
        (self.work / 'mapping/native_views.bin').write_bytes(struct.pack('<iii', 1, 16, 8))
        with self.assertRaisesRegex(ValueError, 'Camera'):
            finalize(self.root, self.config, self.result)
        self.assertTrue(self.model.is_file())

    def test_no_refinement_keeps_online_map_as_final(self):
        self.config['refinement']['enabled'] = False
        from gold_slam.gaussian_io import convert
        target=self.work/'mapping/raw/point_cloud.ply'
        target.unlink()
        convert(self.model,target)
        ply=target.read_bytes()
        self.model.unlink()
        finalize(self.root, self.config, self.result)
        self.assertEqual((self.root / 'model/gaussians.ply').read_bytes(), ply)
        self.assertFalse((self.root / 'logs/mapping/raw/point_cloud.ply').exists())

    def test_explicit_bin_keeps_only_native_final_map(self):
        self.config['output']['map_format']='bin'
        result=finalize(self.root,self.config,self.result)
        self.assertEqual(result['final_map'],'model/gaussians.bin')
        self.assertEqual((self.root/result['final_map']).read_bytes(),self.data)
        self.assertFalse(list(self.root.rglob('*.ply')))

    def test_conversion_failure_preserves_checkpoint(self):
        from unittest.mock import patch
        with patch('gold_slam.output.convert_map',side_effect=ValueError('bad map')):
            with self.assertRaisesRegex(ValueError,'bad map'):finalize(self.root,self.config,self.result)
        self.assertEqual(self.model.read_bytes(),self.data)
        self.assertTrue((self.work/'mapping/checkpoint/state.pt').is_file())

    def test_evaluation_retains_only_scores(self):
        self.config['evaluation']={'psnr':True}
        (self.work/'evaluation').mkdir()
        for name in ('per_frame.csv','metrics.json','timing.json'):(self.work/'evaluation'/name).write_text('{}')
        (self.work/'mapping/evaluation_inputs').mkdir()
        (self.work/'mapping/evaluation_inputs/frame.pt').write_bytes(b'cache')
        finalize(self.root,self.config,self.result)
        self.assertTrue((self.root/'evaluation/metrics.json').is_file())
        self.assertFalse(list(self.root.rglob('*.pt')))

    def test_opt_in_debug_preserves_intermediates(self):
        self.config['output']['keep_intermediates'] = True
        finalize(self.root, self.config, self.result)
        self.assertTrue((self.root / 'intermediates/mapping/checkpoint/state.pt').is_file())

    def test_default_plot_export_is_in_successful_output(self):
        self.config['trajectory_visualization'] = {'enabled': True}
        result = finalize(self.root, self.config, self.result)
        self.assertEqual(result['trajectory_plots'], 'trajectory_plots')
        for plane in ('xy', 'xz', 'yz'):
            self.assertTrue((self.root / 'trajectory_plots' / (plane + '.png')).is_file())


if __name__ == '__main__':
    unittest.main()
