# SPDX-License-Identifier: GPL-3.0-or-later

"""Check stalled-worker detection without GPU/ROS dependencies."""
import tempfile,unittest
from pathlib import Path
from gold_slam.runtime import ProgressWatch
class WatchTests(unittest.TestCase):
    def test_missing_outputs_time_out_and_progress_resets_timer(self):
        with tempfile.TemporaryDirectory() as directory:
            now=[0.];p=Path(directory)/'progress';w=ProgressWatch([p],5,lambda:now[0]);w.check()
            now[0]=4.;p.write_text('one');w.check()
            now[0]=8.;w.check()
            now[0]=10.
            with self.assertRaises(TimeoutError):w.check()
    def test_timeout_can_be_disabled(self):
        now=[0.];w=ProgressWatch([],0,lambda:now[0]);w.check();now[0]=99999.;w.check()
if __name__=='__main__':unittest.main()
