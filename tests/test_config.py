# SPDX-License-Identifier: GPL-3.0-or-later

"""Behavioral checks for configuration boundaries used before long experiments."""
import tempfile,unittest,yaml
from pathlib import Path
from gold_slam.config import load,ROOT,environment
class ConfigTests(unittest.TestCase):
    def config(self,override):
        with tempfile.TemporaryDirectory() as d:
            data=dict(dataset='config/datasets/m3dgr_mid360.yaml',input={'bag':'data/sample.bag'})
            data.update(override)
            p=Path(d)/'run.yaml';p.write_text(yaml.safe_dump(data));return load(p)
    def test_mapping_warmup(self):
        self.assertEqual(self.config({})['input']['mapping_warmup_frames'],0)
        def params(n):
            return {'input':{'bag':'data/sample.bag','mapping_warmup_frames':n}}
        self.assertEqual(self.config(params(4))['input']['mapping_warmup_frames'],4)
        for n in (-1,0.5,True,2**31):
            with self.assertRaisesRegex(ValueError,'mapping_warmup_frames'):
                self.config(params(n))
        for extra in ({'runtime':{'input_mode':'latest'}}, {'mapping':{'enabled':False}}):
            with self.assertRaisesRegex(ValueError,'mapping_warmup_frames'):
                self.config(dict(params(4),**extra))

    def test_default_density_recipe(self):
        cfg=self.config({})
        self.assertEqual(cfg['mapping']['probe_interval'],4)
        self.assertEqual(cfg['mapping']['optimizer_prune_fraction'],.005)
        self.assertFalse(cfg['refinement']['enabled'])
        self.assertEqual(cfg['mapping']['batch_views'],4)
        self.assertTrue(cfg['mapping']['cull_inactive'])
        self.assertTrue(cfg['mapping']['single_compaction'])
        self.assertEqual(cfg['mapping']['opacity_entropy'],.01)
        self.assertEqual(cfg['mapping']['coarse_fraction'],0.)
        flags=environment(cfg,ROOT/'output/test')
        for name in ('GOLD_DAP_PACKED','GOLD_DAP_FP16_WEIGHTS','GOLD_SINGLE_COMPACTION','GOLD_CULL_INACTIVE'):
            self.assertEqual(flags[name],'1')
        for value in [{'pruning':{'enabled':False}}, {'batch_views':0}]:
            with self.assertRaisesRegex(ValueError, 'Inactive culling'):
                self.config({'mapping':dict(value,cull_inactive=True)})
        self.assertEqual(environment(self.config({'mapping':{'cull_inactive':True}}),ROOT/'output/test')['GOLD_CULL_INACTIVE'],'1')
        self.assertEqual(self.config({'mapping':{'batch_views':0}})['mapping']['probe_interval'],0)
        self.assertEqual(self.config({'mapping':{'pruning':{'enabled':False}}})['mapping']['optimizer_prune_fraction'],0)
        for values in ({'probe_min_views':0},{'probe_min_views':5},{'opacity_entropy':-1.},
                       {'coarse_fraction':.8},{'adaptive_pruning':True,'optimizer_prune_fraction':0}):
            with self.assertRaises(ValueError):
                self.config({'mapping':values})
    def test_batched_defaults_follow_trainer_and_pruning(self):
        for override in [{'batch_views':0},{'pruning':{'enabled':False}}]:
            mapping=self.config({'mapping':override})['mapping']
            self.assertFalse(mapping['single_compaction'])
            self.assertFalse(mapping['cull_inactive'])
        self.assertEqual(self.config({'mapping':{'batch_views':0}})['mapping']['opacity_entropy'],0.)
        cfg=self.config({'mapping':{'single_compaction':False,'cull_inactive':False,'opacity_entropy':0.},
                         'depth':{'buffered_input':False}})
        flags=environment(cfg,ROOT/'output/test')
        for name in ('GOLD_DAP_PACKED','GOLD_DAP_FP16_WEIGHTS','GOLD_SINGLE_COMPACTION','GOLD_CULL_INACTIVE'):
            self.assertEqual(flags[name],'0')
    def test_static_mapping_controls(self):
        c=self.config({'depth':{'buffered_input':True},
                       'mapping':{'probe_interval':4,'optimizer_prune_fraction':.005}})
        env=environment(c,ROOT/'output/test')
        self.assertEqual(env['GOLD_PRUNE_FRACTION'],'0.005')
        self.assertEqual(env['GOLD_PROBE_INTERVAL'],'4')
        self.assertEqual(env['GOLD_DAP_BUFFERED'],'1')
        for precision in ('fp16','fp32'):
            cfg=self.config({'depth':{'packed_input':True,'fp16_weights':True,'precision':precision}})
            flags=environment(cfg,ROOT/'output/test')
            self.assertEqual(flags['GOLD_DAP_PACKED'],'1')
            self.assertEqual(flags['GOLD_DAP_FP16_WEIGHTS'],str(int(precision=='fp16')))
        self.assertNotIn('GOLD_FREEZE_CHECKPOINT',env)
        for fraction in (True, float('nan'),-.01,.051):
            with self.assertRaises(ValueError):
                self.config({'mapping':{'optimizer_prune_fraction':fraction}})
        for value in (True, 1.5, -1):
            with self.assertRaises(ValueError):
                self.config({'mapping':{'probe_interval':value}})
        for options in ({'batch_views':0,'probe_interval':1},{'daep':False,'probe_interval':1},
                        {'pruning':{'enabled':False},'optimizer_prune_fraction':.005}):
            with self.assertRaises(ValueError):
                self.config({'mapping':options})
        with self.assertRaises(ValueError):
            self.config({'depth':{'buffered_input':'false'}})
    def test_probes_require_training_gradients(self):
        for override in ({'daep_adaptive':{'enabled':True}}, {'apply_exposure':True},
                         {'dap_dense_depth_supervision':True}, {'lambda_erank':.01}):
            with self.assertRaisesRegex(ValueError,'batched ERP'):
                self.config({'mapping':{'probe_interval':4},'mapping_parameters':override})
    def test_override_and_dataset_preserve(self):
        c=self.config({'refinement':{'attributes_epochs':7},'output':{'directory':'output/test'}})
        self.assertEqual(c['refinement']['xyz_epochs'],5)
        self.assertEqual(c['frontend_parameters']['lio']['voxel_size'],.5)
        self.assertEqual(c['frontend_parameters']['laserMapping']['lidar_topics'],['/m3dgr/mid360/lidar'])
        self.assertEqual(c['refinement']['attributes_epochs'],7)
        e=environment(c,ROOT/'output/test');self.assertEqual(e['GOLD_REFINE_ATTRIBUTES_EPOCHS'],'7');self.assertNotIn('LD_PRELOAD',e)
    def test_paths_do_not_depend_on_working_directory(self):
        import os
        previous=Path.cwd()
        with tempfile.TemporaryDirectory(prefix='gold cwd ') as d:
            try:
                os.chdir(d)
                c=self.config({'input':{'bag':'data/sample.bag'},'output':{'directory':'output/example'}})
                self.assertEqual(c['input']['bag'],str(ROOT/'data/sample.bag'))
                self.assertEqual(c['output']['directory'],str(ROOT/'output/example'))
            finally:os.chdir(previous)
    def test_pinhole_export_is_not_silently_used_for_erp(self):
        with self.assertRaisesRegex(ValueError,'COLMAP'):self.config({'frontend_parameters':{'pcd_save':{'colmap_output_en':True}}})
    def test_training_batches(self):
        for views in range(5):
            c=self.config({'mapping':{'batch_views':views,'batch_lr_scale':1.25}})
            env=environment(c,ROOT/'output/test')
            self.assertEqual(env['GOLD_BATCH_VIEWS'],str(views))
            self.assertEqual(env['GOLD_BATCH_LR_SCALE'],'1.25')
        for views in (-1,5,1.5,True):
            with self.assertRaises(ValueError): self.config({'mapping':{'batch_views':views}})
        for lr in (0,-1,float('nan'),float('inf'),True):
            with self.assertRaises(ValueError): self.config({'mapping':{'batch_lr_scale':lr}})
    def test_typo_rejected(self):
        with self.assertRaisesRegex(ValueError,'Unknown'):self.config({'refinement':{'attribute_epochs':30}})
    def test_false_is_not_string(self):
        with self.assertRaises(ValueError):self.config({'mapping':{'enabled':'false'}})
    def test_budget_consistency(self):
        with self.assertRaises(ValueError):self.config({'mapping':{'optimization_views':5}})
    def test_negative_epochs(self):
        with self.assertRaises(ValueError):self.config({'refinement':{'xyz_epochs':-1}})
    def test_zero_keyframe_interval_rejected(self):
        with self.assertRaises(ValueError):self.config({'mapping_parameters':{'select_every_k_frame':0}})
    def test_invalid_duration_rejected(self):
        with self.assertRaises(ValueError):self.config({'input':{'duration_s':0}})
    def test_ignored_legacy_frame_limit_does_not_launch_full_run(self):
        with self.assertRaisesRegex(ValueError,'frame_limit'):
            self.config({'frontend_parameters':{'laserMapping':{'frame_limit':100}}})
    def test_disabled_progress_timeout_allowed(self):
        self.assertEqual(self.config({'runtime':{'completion_timeout_s':0}})['runtime']['completion_timeout_s'],0)
    def test_invalid_timeout_rejected(self):
        with self.assertRaises(ValueError):self.config({'runtime':{'completion_timeout_s':-1}})
    def test_console_interval(self):
        self.assertEqual(self.config({})['runtime']['console_interval_s'],1.)
        self.assertEqual(self.config({'runtime':{'console_interval_s':0}})['runtime']['console_interval_s'],0)
        with self.assertRaises(ValueError):self.config({'runtime':{'console_interval_s':-1}})
    def test_pipeline_default_and_validation(self):
        c=self.config({});self.assertEqual(c['runtime']['pipeline'],'streaming')
        self.assertEqual(environment(c,ROOT/'output/test')['GOLD_REQUIRE_EXACT_STREAM'],'1')
        c=self.config({'runtime':{'pipeline':'staged'}})
        self.assertNotIn('GOLD_REQUIRE_EXACT_STREAM',environment(c,ROOT/'output/test'))
        with self.assertRaises(ValueError):self.config({'runtime':{'pipeline':'unknown'}})
    def test_dap_precision_default_override_and_validation(self):
        c=self.config({})
        self.assertEqual(c['depth']['precision'],'fp16')
        self.assertEqual(environment(c,ROOT/'output/test')['GOLD_DAP_PRECISION'],'fp16')
        c=self.config({'depth':{'precision':'fp32'}})
        self.assertEqual(environment(c,ROOT/'output/test')['GOLD_DAP_PRECISION'],'fp32')
        with self.assertRaisesRegex(ValueError,'depth.precision'):
            self.config({'depth':{'precision':'fp61'}})
    def test_latest_preserves_quality_settings_and_disables_only_refinement(self):
        defaults=self.config({})
        self.assertFalse(defaults['refinement']['enabled'])
        self.assertEqual(defaults['mapping']['batch_views'],4)
        self.assertTrue(defaults['depth']['buffered_input'])
        sequential=self.config({'refinement':{'enabled':True}})
        latest=self.config({'runtime':{'input_mode':'latest'},'refinement':{'enabled':True}})
        self.assertEqual(sequential['runtime']['input_mode'],'sequential')
        self.assertTrue(sequential['refinement']['enabled'])
        self.assertFalse(latest['refinement']['enabled'])
        for key in ('frontend','frontend_parameters','mapping','mapping_parameters','depth'):
            self.assertEqual(latest[key],sequential[key],key)
        self.assertEqual(latest['mapping_parameters']['sh_degree'],3)
        self.assertEqual(latest['mapping_parameters']['width'],1024)
        with self.assertRaisesRegex(ValueError,'input_mode'):
            self.config({'runtime':{'input_mode':'lastest'}})
        with self.assertRaisesRegex(ValueError,'keyframe_interval_s'):
            self.config({'runtime':{'keyframe_interval_s':0}})
        with self.assertRaisesRegex(ValueError,'streaming'):
            self.config({'runtime':{'input_mode':'latest','pipeline':'staged'}})
    def test_trajectory_plot_defaults_and_alignment_validation(self):
        self.assertTrue(self.config({})['trajectory_visualization']['enabled'])
        with self.assertRaises(ValueError):self.config({'trajectory_visualization':{'alignment':'sim3'}})
        with self.assertRaises(ValueError):self.config({'trajectory_visualization':{'max_gap_s':0}})
    def test_legacy_frontend_names_preserve_native_options(self):
        old={'verify_terminal':False,'posterior_objective':False,'sort_deskew':False,
             'pbu':{'shared_history':False},'adaptive_voxel':{'information_min':.7},'supported_weight':1.0}
        new={'visual_update':{'evaluate_final_step':False,'include_state_prior':False},
             'sort_lidar_points_by_time':False,'blind_zone':{'account_for_shared_pose_uncertainty':False},
             'adaptive_voxel':{'min_information_retention':.7}}
        self.assertEqual(environment(self.config({'frontend':old}),ROOT/'output/test'),
                         environment(self.config({'frontend':new}),ROOT/'output/test'))
        with self.assertRaisesRegex(ValueError,'Both legacy'):
            self.config({'frontend':{'verify_terminal':False,'visual_update':{'evaluate_final_step':True}}})
    def test_unused_options_cannot_claim_to_change_behavior(self):
        with self.assertRaisesRegex(ValueError,'never used'):self.config({'frontend':{'supported_weight':2}})
        with self.assertRaisesRegex(ValueError,'not read'):self.config({'frontend_parameters':{'imu':{'b_acc_cov':.1}}})
        with self.assertRaisesRegex(ValueError,'unused'):self.config({'mapping_parameters':{'random_seed':5}})
    def test_saved_sensor_path_still_loads(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'run.yaml'
            p.write_text(yaml.safe_dump({'sensor':'config/sensors/m3dgr_mid360.yaml','input':{'bag':'data/sample.bag'}}))
            self.assertEqual(load(p),self.config({}))
    def test_camera_preparation_metadata_is_not_a_runtime_setting(self):
        c=self.config({'dataset':'config/datasets/m2dgr.yaml'})
        self.assertNotIn('preparation',c)
    def test_one_final_map_format(self):
        self.assertEqual(self.config({})['output']['map_format'],'ply')
        self.assertEqual(self.config({'output':{'map_format':'bin'}})['output']['map_format'],'bin')
        with self.assertRaises(ValueError):self.config({'output':{'map_format':'both'}})
    def test_malformed_sections_report_configuration_errors(self):
        for key in ('visual_update','adaptive_voxel','pbu','blind_zone'):
            with self.assertRaisesRegex(ValueError,'must be a mapping'):self.config({'frontend':{key:None}})
        with self.assertRaisesRegex(ValueError,'must be a mapping'):
            self.config({'frontend_parameters':{'imu':True}})
    def test_evaluation_defaults_and_independent_metrics(self):
        c=self.config({})
        self.assertTrue(c['frontend_parameters']['uav']['gravity_align_en'])
        for key in ('psnr','ssim','lpips','depth_l1'):self.assertFalse(c['evaluation'][key])
        c=self.config({'evaluation':{'psnr':True,'depth_l1':True,'frame_stride':10}})
        e=environment(c,ROOT/'output/test')
        self.assertEqual(e['GOLD_EVAL_PSNR'],'1');self.assertEqual(e['GOLD_EVAL_DEPTH_L1'],'1')
        self.assertEqual(e['GOLD_EVAL_LPIPS'],'0');self.assertEqual(e['GOLD_EVAL_STRIDE'],'10')
        self.assertNotIn('BUDGET_QUALITY',e)
        with self.assertRaises(ValueError):self.config({'evaluation':{'frame_stride':0}})
    def test_legacy_online_evaluation_and_explicit_all_off(self):
        c=self.config({'evaluation':{'online_map':True}})
        for key in ('psnr','ssim','lpips','depth_l1'):self.assertTrue(c['evaluation'][key])
        c=self.config({'evaluation':{'online_map':True,'psnr':False,'ssim':False,'lpips':False,'depth_l1':False}})
        for key in ('psnr','ssim','lpips','depth_l1'):self.assertFalse(c['evaluation'][key])
    def test_daep_adaptive_defaults_and_overrides(self):
        original=self.config({})
        self.assertFalse(original['mapping_parameters']['daep_adaptive']['enabled'])
        enabled=self.config({'mapping_parameters':{'daep_adaptive':{'enabled':True}}})
        self.assertTrue(enabled['mapping_parameters']['daep_adaptive']['enabled'])
        self.assertEqual(enabled['mapping_parameters']['daep_adaptive']['initial_opacity'],.12)
        self.assertEqual(enabled['mapping']['probe_interval'],0)
        self.assertEqual(dict(environment(original,ROOT/'output/test'),GOLD_PROBE_INTERVAL='0',
                              GOLD_CULL_INACTIVE='0',GOLD_SINGLE_COMPACTION='0',GOLD_OPACITY_ENTROPY='0.0'),
                         environment(enabled,ROOT/'output/test'))
    def test_daep_adaptive_invalid_settings(self):
        for override in ({'enabled':'false'}, {'initial_opacity':1.}, {'initial_opacity':.09},
                         {'initial_scale_multiplier':.9}, {'max_update_multiplier':float('nan')},
                         {'max_update_multiplier':float('inf')}, {'max_update_multiplier':True},
                         {'ema_decay':1.}, {'ema_decay':-.1}, {'update_multipler':1.2}):
            with self.subTest(override=override),self.assertRaisesRegex(ValueError,'daep_adaptive'):
                self.config({'mapping_parameters':{'daep_adaptive':override}})
        with self.assertRaisesRegex(ValueError,'daep_adaptive'):
            self.config({'mapping_parameters':{'daep_adaptive':None}})
        with self.assertRaisesRegex(ValueError,'mapping.daep'):
            self.config({'mapping':{'daep':False},'mapping_parameters':{'daep_adaptive':{'enabled':True}}})
        with self.assertRaisesRegex(ValueError,'ERP'):
            self.config({'mapping_parameters':{'camera_model':'pinhole','daep_adaptive':{'enabled':True}}})
        with self.assertRaisesRegex(ValueError,'legacy'):
            self.config({'mapping_parameters':{'map_extension_depth_rescued_opacity':.2,'daep_adaptive':{'enabled':True}}})
if __name__=='__main__':unittest.main()
