# SPDX-License-Identifier: GPL-3.0-or-later
"""A completed worker alone cannot certify a map at a real-time deadline."""
import unittest
import tempfile
from pathlib import Path
from gold_slam.realtime import verify_deadline, retain_committed_evaluation_frames

class DeadlineTests(unittest.TestCase):
    def test_valid_completed_state_and_late_export(self):
        verify_deadline({'deadline_ns':100}, {'deadline_ns':100},
                        {'deadline_ns':100,'last_committed_ns':99,'snapshot_copied_ns':110,
                         'committed_keyframes':2,'gaussians':100}, [{'completed_ns':'98'}])
    def test_late_updates_and_empty_results_fail(self):
        clock={'deadline_ns':100};front={'deadline_ns':100}
        mapping={'deadline_ns':100,'last_committed_ns':101,'committed_keyframes':2,'gaussians':100}
        with self.assertRaisesRegex(RuntimeError,'Map'):
            verify_deadline(clock,front,mapping,[{'completed_ns':'98'}])
        with self.assertRaisesRegex(RuntimeError,'Pose'):
            verify_deadline(clock,front,None,[{'completed_ns':'101'}])
        with self.assertRaisesRegex(RuntimeError,'No pose'):
            verify_deadline(clock,front,None,[])
    def test_clock_mismatch_is_not_accepted(self):
        with self.assertRaisesRegex(RuntimeError,'clocks differ'):
            verify_deadline({'deadline_ns':100},{'deadline_ns':200},None,[{'completed_ns':'50'}])

    def test_evaluation_keeps_native_filenames_and_excludes_unfinished_update(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);manifest=root/'frames.csv'
            manifest.write_text('frame_index,split,file\n0,train,frame_0.pt\n5,train,frame_5.pt\n10,train,frame_10.pt\n')
            for index in (0,5,10):(root/('frame_'+str(index)+'.pt')).touch()
            retain_committed_evaluation_frames(manifest,10)
            # Match C++ getline: remove LF only, keeping any accidental CR in the filename.
            records=[line.split(b',') for line in manifest.read_bytes().split(b'\n')[1:] if line]
            self.assertEqual([int(row[0]) for row in records],[0,5])
            self.assertTrue(all((root/row[2].decode()).is_file() for row in records))

if __name__=='__main__':unittest.main()
