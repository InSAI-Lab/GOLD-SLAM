# SPDX-License-Identifier: GPL-3.0-or-later
import json
from pathlib import Path
import tempfile
import unittest
from gold_slam.evaluation import enabled, summarize


class EvaluationTests(unittest.TestCase):
    def test_disabled_and_localization_only(self):
        config={'mapping':{'enabled':True},'evaluation':dict(psnr=False,ssim=False,lpips=False,depth_l1=False)}
        self.assertFalse(enabled(config))
        config['evaluation']['psnr']=True
        self.assertTrue(enabled(config))
        config['mapping']['enabled']=False
        self.assertFalse(enabled(config))

    def fixture(self,root,rows):
        (root/'evaluation').mkdir()
        (root/'mapping/evaluation_inputs').mkdir(parents=True)
        (root/'mapping/evaluation_inputs/frames.csv').write_text('frame_index,split,file\n0,test,a.pt\n4,train,b.pt\n')
        (root/'evaluation/per_frame.csv').write_text('frame_index,split,psnr_db,depth_l1_m,depth_pixels\n'+rows)
        (root/'evaluation/timing.json').write_text('{"wall_s":1,"lpips_loaded":false}')
        return {'evaluation':dict(psnr=True,ssim=False,lpips=False,depth_l1=True,frame_stride=1,online_map=False),
                'refinement':{'enabled':True}}

    def test_split_aggregation_and_missing_lidar(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);config=self.fixture(root,'0,test,20,0.2,10\n4,train,30,,0\n')
            result=summarize(root,config)
            self.assertEqual(result['groups']['all']['metrics']['psnr_db']['mean'],25)
            self.assertEqual(result['groups']['all']['metrics']['depth_l1_m'],{'mean':.2,'frames':1})
            self.assertEqual(result['groups']['train']['metrics']['depth_l1_m']['mean'],None)
            self.assertNotIn('lpips',result['groups']['all']['metrics'])
            self.assertTrue(result['refinement_applied'])

    def test_incomplete_evaluation_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);config=self.fixture(root,'0,test,20,0.2,10\n')
            with self.assertRaisesRegex(ValueError,'selected frames'):summarize(root,config)

    def test_perfect_psnr_remains_valid_json(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);config=self.fixture(root,'0,test,inf,0,10\n4,train,30,0.1,12\n')
            result=summarize(root,config)
            self.assertEqual(result['groups']['all']['metrics']['psnr_db']['mean'],'inf')
            self.assertEqual(json.loads((root/'evaluation/metrics.json').read_text()),result)


if __name__=='__main__':unittest.main()
