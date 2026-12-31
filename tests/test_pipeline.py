# SPDX-License-Identifier: GPL-3.0-or-later

"""Reject missing, reordered or unbounded streaming observations before refinement."""
import csv
import tempfile
import unittest
from pathlib import Path
from gold_slam.pipeline import verify_stream


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.sent=[{'index':i,'stamp_ns':1000+i,'in_flight':min(i+1,2),'wait_s':.1} for i in range(5)]
        self.mapped=[{'index':i,'stamp_ns':1000+i,'keyframe':int((i+1)%2==0)} for i in range(5)]
        self.depth=[{'index':i,'stamp_ns':1000+i} for i in (1,3)]
        (self.root/'frontend').mkdir()
        (self.root/'frontend/trajectory_post_vio.txt').write_text('0 0 0 0 0 0 0 1\n'*5)

    def tearDown(self):
        self.temp.cleanup()

    def check(self):
        for name,rows in [('frontend/stream.csv',self.sent),('mapping/raw/completed.csv',self.mapped),('mapping/depth/frames.csv',self.depth)]:
            path=self.root/name;path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('w') as f:
                writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
        return verify_stream(self.root,2,2)

    def test_complete_stream(self):
        result=self.check();self.assertEqual(result['frames'],5);self.assertEqual(result['keyframes'],2)
        self.assertEqual(result['peak_in_flight'],2)

    def test_dropped_frame(self):
        self.mapped.pop()
        with self.assertRaisesRegex(RuntimeError,'counts'):self.check()

    def test_reordered_frame(self):
        self.mapped[1],self.mapped[2]=self.mapped[2],self.mapped[1]
        with self.assertRaisesRegex(RuntimeError,'order'):self.check()

    def test_wrong_depth_timestamp(self):
        self.depth[0]['stamp_ns']=9999
        with self.assertRaisesRegex(RuntimeError,'DAP'):self.check()

    def test_window_exceeded(self):
        self.sent[3]['in_flight']=3
        with self.assertRaisesRegex(RuntimeError,'window'):self.check()


if __name__=='__main__':unittest.main()
