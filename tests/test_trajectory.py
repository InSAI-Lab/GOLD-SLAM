# SPDX-License-Identifier: GPL-3.0-or-later

"""Check display alignment, time gaps and pose preservation without running SLAM."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from gold_slam.trajectory import align_positions, interpolate_supported, load_positions, plot_trajectory, broken_line


class TrajectoryTests(unittest.TestCase):
    def test_rigid_fit_does_not_change_scale_or_reflect(self):
        points = np.array([[0., 0., 0.], [1., 0., 0.], [1., 2., 0.], [0., 0., 1.]])
        rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        reference = points @ rotation.T + np.array([500000., 3000000., 100.])
        r, t, mode, _ = align_positions(points, reference, 'se3')
        np.testing.assert_allclose(points @ r.T + t, reference, atol=1e-8)
        self.assertAlmostEqual(np.linalg.det(r), 1.)
        self.assertEqual(mode, 'se3')
        r, t, _, _ = align_positions(points, reference*2, 'se3')
        self.assertAlmostEqual(np.linalg.norm((points[0]-points[1]) @ r.T), 1.)

    def test_collinear_path_uses_translation_without_arbitrary_rotation(self):
        points = np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]])
        r, _, mode, note = align_positions(points, points+1, 'se3')
        np.testing.assert_array_equal(r, np.eye(3))
        self.assertEqual(mode, 'translation_only')
        self.assertTrue(note)

    def test_no_interpolation_or_line_across_gap(self):
        points = np.array([[0., 0., 0., 0.], [.1, 1., 0., 0.], [1., 2., 0., 0.]])
        _, valid = interpolate_supported(points, np.array([-.1, .05, .5, 1., 1.1]), .2)
        np.testing.assert_array_equal(valid, [False, True, False, True, False])
        self.assertTrue(np.isnan(broken_line(points[:, 1:], points[:, 0], .2)[2]).all())

    def test_duplicate_times_are_not_silently_averaged(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'gt.txt'
            path.write_text('0 1 2 3\n0 1 2 3\n1 4 5 6\n')
            _, info = load_positions(path)
            self.assertEqual(info['identical_duplicates_removed'], 1)
            path.write_text('0 1 2 3\n0 9 2 3\n')
            with self.assertRaisesRegex(ValueError, 'Conflicting'):
                load_positions(path)

    def test_optional_gt_and_no_overlap_leave_pose_file_unchanged(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);path=root/'trajectory.txt';gt=root/'gt.txt'
            path.write_text('0 500000 3000000 10 0 0 0 1\n.1 500001 3000001 10 0 0 0 1\n.2 500002 3000000 10 0 0 0 1\n')
            original=path.read_bytes()
            result=plot_trajectory(path,root/'plots')
            self.assertEqual(result['display_origin_m'],[500000,3000000,10])
            self.assertEqual(result['plots'],['xy.png','xz.png','yz.png'])
            self.assertTrue(all((root/'plots'/p).stat().st_size>1000 for p in result['plots']))
            gt.write_text('10 0 0 0\n11 1 1 1\n')
            result=plot_trajectory(path,root/'plots',gt)
            self.assertEqual(result['alignment_matches'],0)
            self.assertEqual(result['gt_points_in_time_window'],0)
            self.assertEqual(path.read_bytes(),original)


if __name__ == '__main__':
    unittest.main()
