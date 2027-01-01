# Copyright (C) 2026 Weicong Zhang.
# Developer: Weicong Zhang <2012303830@qq.com>
# SPDX-License-Identifier: GPL-3.0-or-later

"""GOLD-SLAM v2 configuration: defaults < dataset configuration < run overrides."""
from copy import deepcopy
from pathlib import Path
import json, os, math
import yaml
ROOT = Path(__file__).resolve().parents[2]

def resolve(path):
    p = Path(os.path.expandvars(str(path))).expanduser()
    p = p if p.is_absolute() else ROOT / p
    if p.exists():return p
    # Keep previously saved run configurations usable after the directory move.
    try:relative=p.relative_to(ROOT)
    except ValueError:return p
    if relative.parts[:2]==('config','sensors'):
        replacement=ROOT/'config/datasets'/Path(*relative.parts[2:])
        if replacement.exists():return replacement
    if relative.parent==Path('config') and relative.name.startswith('local.'):
        for candidate in [ROOT/'config/local'/relative.name[len('local.'):], ROOT/'.local/config_archive'/relative.name]:
            if candidate.exists():return candidate
    return p

def normalize_names(data):
    """Translate saved configuration keys without changing their effective values."""
    data=deepcopy(data)
    evaluation=data.get('evaluation',{})
    if isinstance(evaluation,dict) and evaluation.get('online_map') is True:
        if not any(key in evaluation for key in ('psnr','ssim','lpips','depth_l1')):
            evaluation.update(psnr=True,ssim=True,lpips=True,depth_l1=True)
    frontend=data.get('frontend',{})
    if isinstance(frontend,dict):
        for key in ('visual_update','adaptive_voxel','pbu','blind_zone'):
            if key in frontend and not isinstance(frontend[key],dict):
                raise ValueError('frontend.'+key+' must be a mapping')
        for old,new,section in [('verify_terminal','evaluate_final_step','visual_update'),
                                ('posterior_objective','include_state_prior','visual_update'),
                                ('sort_deskew','sort_lidar_points_by_time',None)]:
            if old not in frontend:continue
            target=frontend.setdefault(section,{}) if section else frontend
            if new in target:raise ValueError('Both legacy '+old+' and '+new+' were specified')
            target[new]=frontend.pop(old)
        adaptive=frontend.get('adaptive_voxel',{})
        if 'information_min' in adaptive:
            if 'min_information_retention' in adaptive:raise ValueError('Duplicate information-retention setting')
            adaptive['min_information_retention']=adaptive.pop('information_min')
        pbu=frontend.get('pbu',{})
        if 'shared_history' in pbu:
            blind=frontend.setdefault('blind_zone',{})
            key='account_for_shared_pose_uncertainty'
            if key in blind:raise ValueError('Duplicate shared historical-pose uncertainty setting')
            blind[key]=pbu.pop('shared_history')
        if 'supported_weight' in frontend and frontend.pop('supported_weight')!=1:
            raise ValueError('frontend.supported_weight was never used by the frontend; remove it')
    native=data.get('frontend_parameters',{})
    if isinstance(native,dict):
        for key in ('imu','laserMapping'):
            if key in native and not isinstance(native[key],dict):
                raise ValueError('frontend_parameters.'+key+' must be a mapping')
        imu=native.get('imu',{})
        for key in ('b_acc_cov','b_gyr_cov'):
            if key in imu and imu.pop(key)!=0.0001:
                raise ValueError('imu.'+key+' was not read by the frontend; it uses 0.0001')
        laser=native.get('laserMapping',{})
        if laser.get('frame_limit',0):
            raise ValueError('laserMapping.frame_limit is not used by the bag runner; use input.duration_s or prepare the bag with --max-frames')
        laser.pop('frame_limit',None)
    mapping=data.get('mapping_parameters',{})
    if isinstance(mapping,dict):
        for key,unused_value in [('random_seed',1),('compute_cov3D_python',False),('convert_SHs_python',False)]:
            if key in mapping and mapping.pop(key)!=unused_value:
                raise ValueError('mapping_parameters.'+key+' was unused; use runtime.seed for randomness and the native CUDA renderer')
    return data

def merge(base, override, strict=False, prefix=''):
    result = deepcopy(base)
    for key, value in override.items():
        if strict and key not in result:
            raise ValueError('Unknown configuration key: '+prefix+key)
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            # Allow native ROS/YAML parameters without the public-key restriction.
            native = prefix+key in ('frontend_parameters', 'mapping_parameters')
            result[key] = merge(result[key], value, strict and not native, prefix+key+'.')
        else:
            if strict and key in result and result[key] is not None:
                old=result[key]
                valid = isinstance(value,bool) if isinstance(old,bool) else isinstance(value,(int,float)) and not isinstance(value,bool) if isinstance(old,(int,float)) else isinstance(value,type(old))
                if not valid:raise ValueError('Invalid type for '+prefix+key)
            result[key] = deepcopy(value)
    return result

def load(path, input_mode=None):
    data = yaml.safe_load(resolve(path).read_text())
    if not isinstance(data,dict):raise ValueError('Run configuration must be a mapping')
    defaults = yaml.safe_load((ROOT/'config/defaults.yaml').read_text())
    if 'dataset' in data and 'sensor' in data:raise ValueError('Use dataset, not both dataset and legacy sensor')
    dataset = data.pop('dataset', None) or data.pop('sensor', None)
    if not dataset:raise ValueError('A dataset configuration file is required')
    profile=yaml.safe_load(resolve(dataset).read_text())
    if not isinstance(profile,dict):raise ValueError('Dataset configuration must be a mapping')
    profile.pop('preparation',None)
    config = merge(defaults, normalize_names(profile), strict=True)
    config = merge(config, normalize_names(data), strict=True)
    config['dataset'] = str(resolve(dataset))
    if input_mode is not None:config['runtime']['input_mode']=input_mode
    if config['runtime']['input_mode'] not in ('sequential','latest'):
        raise ValueError('runtime.input_mode must be sequential or latest')
    warmup=config['input']['mapping_warmup_frames']
    if type(warmup) is not int or not 0 <= warmup < 2**31:
        raise ValueError('input.mapping_warmup_frames must be a nonnegative 32-bit integer')
    if warmup and (config['runtime']['input_mode']!='sequential' or not config['mapping']['enabled']):
        raise ValueError('input.mapping_warmup_frames requires sequential mapping')
    if config['runtime']['keyframe_interval_s']<=0:
        raise ValueError('runtime.keyframe_interval_s must be positive')
    if config['runtime']['input_mode']=='latest':
        if config['runtime']['pipeline']!='streaming':
            raise ValueError('Latest-frame mode requires runtime.pipeline=streaming')
        config['refinement']['enabled']=False
    if config['frontend_parameters'].get('pcd_save',{}).get('colmap_output_en',False):raise ValueError('The inherited pinhole COLMAP exporter does not support ERP; use saved native cameras and poses')
    if config['schema_version'] != 1:raise ValueError('Unsupported configuration schema')
    if config['output']['map_format'] not in ('ply','bin'):raise ValueError('output.map_format must be ply or bin')
    if config['depth']['precision'] not in ('fp16','fp32'):raise ValueError('depth.precision must be fp16 or fp32')
    gain=config['mapping']['batch_lr_scale']
    if type(gain) not in (int,float) or not math.isfinite(gain) or gain <= 0:
        raise ValueError('mapping.batch_lr_scale must be positive and finite')
    # An inherited default must not disable a previously valid training mode.
    # Still reject requests that explicitly enable incompatible features.
    provided=set(data.get('mapping',{})) | set(profile.get('mapping',{}))
    m=config['mapping']
    if not m['pruning']['enabled'] and 'optimizer_prune_fraction' not in provided:
        m['optimizer_prune_fraction']=0.
    fraction=m['optimizer_prune_fraction']
    if type(fraction) not in (int,float) or not 0 <= fraction <= .05:
        raise ValueError('mapping.optimizer_prune_fraction must be in [0,0.05]')
    if fraction and not config['mapping']['pruning']['enabled']:
        raise ValueError('Optimizer pruning requires mapping.pruning.enabled')
    if type(config['depth']['buffered_input']) is not bool:
        raise ValueError('depth.buffered_input must be boolean')
    interval=config['mapping']['probe_interval']
    if type(interval) is not int or not 0 <= interval <= 10000:
        raise ValueError('mapping.probe_interval must be an integer in [0,10000]')
    batch=config['mapping']['batch_views']
    if type(batch) is not int or not 0<=batch<=4:
        raise ValueError('mapping.batch_views must be an integer in [0,4]')
    params=config['mapping_parameters']
    incompatible=(not batch or params.get('camera_model')!='equirectangular'
                     or params.get('apply_exposure') or params.get('dap_dense_depth_supervision')
                     or params.get('lambda_erank',0)!=0
                     or not isinstance(params.get('daep_adaptive'), dict)
                     or params['daep_adaptive'].get('enabled'))
    if (incompatible or not m['daep']) and 'probe_interval' not in provided:
        m['probe_interval']=interval=0
    if incompatible and 'opacity_entropy' not in provided:
        m['opacity_entropy']=0.
    if incompatible or not m['pruning']['enabled']:
        for key in ('cull_inactive','single_compaction'):
            if key not in provided:
                m[key]=False
    if interval and not m['daep']:
        raise ValueError('Probe insertion requires mapping.daep')
    if type(m['probe_min_views']) is not int or not 1<=m['probe_min_views']<=max(1,batch):
        raise ValueError('mapping.probe_min_views must be within the batch size')
    if m['cull_inactive'] and (incompatible or not m['pruning']['enabled']):
        raise ValueError('Inactive culling requires pruning and the batched ERP trainer')
    if m['adaptive_pruning'] and fraction==0:
        raise ValueError('Adaptive pruning requires a positive optimizer_prune_fraction')
    for name,limit in [('opacity_entropy',1.),('coarse_fraction',.5)]:
        if type(m[name]) not in (int,float) or not 0<=m[name]<=limit:
            raise ValueError(f'mapping.{name} must be in [0,{limit}]')
    if incompatible and (interval or m['opacity_entropy'] or m['coarse_fraction']):
        raise ValueError('Probes, entropy and coarse training require the batched ERP trainer and standard DAEP')
    for section, key in [('mapping','optimization_views'), ('mapping','optimization_passes'), ('output','preview_stride'), ('evaluation','frame_stride'), ('runtime','transport_backlog'), ('runtime','omp_threads'), ('mapping_parameters','select_every_k_frame')]:
        n=config[section][key]
        if not isinstance(n,int) or isinstance(n,bool) or n<1:raise ValueError(section+'.'+key+' must be a positive integer')
    for key in ('attributes_epochs','xyz_epochs'):
        if not isinstance(config['refinement'][key],int) or config['refinement'][key]<0:raise ValueError('Invalid refinement schedule')
    if config['refinement']['enabled'] and not sum(config['refinement'][k] for k in ('attributes_epochs','xyz_epochs')):raise ValueError('Empty refinement schedule')
    if not 0<config['frontend']['adaptive_voxel']['min_information_retention']<=1:raise ValueError('min_information_retention must be in (0,1]')
    if not isinstance(config['mapping_parameters']['optimization_recent_keyframes'],int) or config['mapping_parameters']['optimization_recent_keyframes']<0:raise ValueError('Recent view count must be a nonnegative integer')
    if config['frontend_parameters']['lio']['voxel_size']<=0:raise ValueError('voxel_size must be positive')
    if config['mapping_parameters']['sh_degree'] not in (0,1,2,3):raise ValueError('Supported SH degrees are 0 to 3')
    adaptive = config['mapping_parameters']['daep_adaptive']
    expected = {'enabled', 'initial_opacity', 'initial_scale_multiplier', 'max_update_multiplier', 'ema_decay'}
    if not isinstance(adaptive, dict) or set(adaptive) != expected:
        raise ValueError('mapping_parameters.daep_adaptive requires exactly: ' + ', '.join(sorted(expected)))
    if not isinstance(adaptive['enabled'], bool):
        raise ValueError('daep_adaptive.enabled must be boolean')
    for key in expected - {'enabled'}:
        value = adaptive[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError('daep_adaptive.' + key + ' must be finite and numeric')
    if not .1 <= adaptive['initial_opacity'] < 1:
        raise ValueError('daep_adaptive.initial_opacity must be in [0.1,1)')
    if adaptive['initial_scale_multiplier'] < 1 or adaptive['max_update_multiplier'] < 1:
        raise ValueError('daep_adaptive scale and update multipliers must be >= 1')
    if not 0 <= adaptive['ema_decay'] < 1:
        raise ValueError('daep_adaptive.ema_decay must be in [0,1)')
    if adaptive['enabled']:
        if not config['mapping']['daep']:
            raise ValueError('daep_adaptive requires mapping.daep=true')
        if config['mapping_parameters']['camera_model'] not in ('erp', 'equirectangular'):
            raise ValueError('daep_adaptive requires panoramic ERP mapping')
        if (config['mapping_parameters'].get('map_extension_depth_rescued_opacity', .1) != .1 or
            config['mapping_parameters'].get('map_extension_depth_rescued_scale_multiplier', 1.) != 1.):
            raise ValueError('Use daep_adaptive initialization settings instead of legacy depth-rescued overrides')
    if config['input']['duration_s']!=-1 and config['input']['duration_s']<=0:raise ValueError('duration_s must be -1 or positive')
    if config['mapping_parameters']['optimization_recent_keyframes']>config['mapping']['optimization_views']:raise ValueError('Recent views exceed total optimization views')
    for key in ('resource_interval_s','startup_timeout_s'):
        if config['runtime'][key]<=0:raise ValueError('runtime.'+key+' must be positive')
    if config['runtime']['completion_timeout_s']<0:raise ValueError('completion_timeout_s must be nonnegative')
    if config['runtime']['console_interval_s']<0:raise ValueError('console_interval_s must be nonnegative')
    if config['runtime']['pipeline'] not in ('streaming','staged'):raise ValueError('runtime.pipeline must be streaming or staged')
    plot=config['trajectory_visualization']
    if plot['alignment'] not in ('se3','none'):raise ValueError('trajectory_visualization.alignment must be se3 or none')
    if plot['max_gap_s']<=0:raise ValueError('trajectory_visualization.max_gap_s must be positive')
    if plot['ground_truth']:
        plot['ground_truth']=str(resolve(plot['ground_truth']))
        if plot['enabled'] and not Path(plot['ground_truth']).is_file():raise FileNotFoundError(plot['ground_truth'])
    # JSON serialization rejects NaN/Infinity even for native parameter overrides.
    json.dumps(config,allow_nan=False)
    for section,key in [('input','bag'),('output','directory'),('depth','weights'),('evaluation','lpips_weights')]:
        if not config[section][key]:raise ValueError(section+'.'+key+' is required')
        config[section][key]=str(resolve(config[section][key]))
    for d,key in [(config['frontend_parameters']['laserMapping'],'valid_mask'),(config['mapping_parameters'],'metric_mask_path')]:d[key]=str(resolve(d[key]))
    config['frontend_parameters']['laserMapping']['bag']=config['input']['bag']
    return config

def environment(c,out):
    # Translate the resolved YAML into the native environment options.
    f,m,p=c['frontend'],c['mapping'],c['mapping']['pruning']
    env={k:v for k,v in os.environ.items() if not k.startswith(('GOLD_','ODGS_','DIAG_','EXPERIMENT_','DETERMINISTIC_','BUDGET_')) and k!='LD_PRELOAD'}
    options={
      'GOLD_FRONTEND_OUTPUT':out/'frontend',
      'ODGS_BLIND_METHOD':'feature','ODGS_BLIND_WEIGHT':f['blind_zone']['weight'] if f['blind_zone']['enabled'] else 0,
      'ODGS_SUPPORTED_GAIN_STD':f['pbu']['gain_std'] if f['pbu']['enabled'] else 0,
      'DIAG_SUPPORTED_OFFSET_STD':f['pbu']['offset_std'] if f['pbu']['enabled'] else 0,
      'DIAG_HISTORY_CORRELATION':int(f['blind_zone']['account_for_shared_pose_uncertainty']),
      'GOLD_SORT_DESKEW':int(f['sort_lidar_points_by_time']),'GOLD_VERIFY_TERMINAL':int(f['visual_update']['evaluate_final_step']),
      'GOLD_VISUAL_MAP_COST':int(f['visual_update']['include_state_prior']), 'GOLD_SCALE_MODE':'online' if f['adaptive_voxel']['enabled'] else 'observe',
      'GOLD_INFORMATION_MIN':f['adaptive_voxel']['min_information_retention'],
      'DETERMINISTIC_EXPERIMENT':1,'EXPERIMENT_RANDOM_SEED':c['runtime']['seed'],
      'GOLD_PRUNE_FRACTION':m['optimizer_prune_fraction'],
      'GOLD_PROBE_INTERVAL':m['probe_interval'],
      'GOLD_PROBE_MIN_VIEWS':m['probe_min_views'],
      'GOLD_CULL_INACTIVE':int(m.get('cull_inactive',False)),
      'GOLD_ADAPTIVE_PRUNING':int(m['adaptive_pruning']),
      'GOLD_SINGLE_COMPACTION':int(m['single_compaction']),
      'GOLD_OPACITY_ENTROPY':m['opacity_entropy'],
      'GOLD_COARSE_FRACTION':m['coarse_fraction'],
      'GOLD_DAP_BUFFERED':int(c['depth']['buffered_input']),
      'GOLD_DAP_PACKED':int(c['depth']['buffered_input'] and c['depth'].get('packed_input',False)),
      'GOLD_DAP_FP16_WEIGHTS':int(c['depth']['buffered_input'] and c['depth']['precision']=='fp16'
                                  and c['depth'].get('fp16_weights',False)),
      'GOLD_BATCH_VIEWS':m['batch_views'],'GOLD_BATCH_LR_SCALE':m['batch_lr_scale'],
      'ODGS_OPTIMIZATION_MAX_VIEWS':m['optimization_views'],'ODGS_OPTIMIZATION_PASSES':m['optimization_passes'],
      'ODGS_DEPTH_AWARE_EXTENSION':int(m['daep']), 'GOLD_CKF_MODE':'off','ODGS_SYSTEM_ABLATION':'full',
      'ODGS_DAEO_WARMUP':'off','ODGS_FREE_SPACE_POST_CURRENT':0,'ODGS_FREE_SPACE_POST_HISTORY':0,'ODGS_FREE_SPACE_GATED_RECHECK':0,
      'ODGS_EXTENSION_LIDAR_BIDIRECTIONAL':0,'ODGS_OPT_FREE_WEIGHT':0,'ODGS_OPT_SKIP_ZERO_GRAD':0,
      'COST_OUTPUT':out/'mapping','GOLD_PREVIEW_STRIDE':c['output']['preview_stride'], 'ODGS_ABLATION_PREVIEWS':1,
      'ODGS_EMBEDDED_DAP':1,'DAP_WEIGHTS':c['depth']['weights'],'DAP_ROOT':ROOT/'depth_estimation/DAP',
      'GOLD_DAP_PRECISION':c['depth']['precision'],
      'GOLD_LPIPS_WEIGHTS':c['evaluation']['lpips_weights'],
      'GOLD_REFINE_ATTRIBUTES_EPOCHS':c['refinement']['attributes_epochs'],'GOLD_REFINE_XYZ_EPOCHS':c['refinement']['xyz_epochs'],
      'PYTORCH_CUDA_ALLOC_CONF':c['runtime']['cuda_allocator'],'OMP_NUM_THREADS':c['runtime']['omp_threads'],
      'OPENBLAS_NUM_THREADS':1,'MKL_NUM_THREADS':1,'OPENCV_FOR_THREADS_NUM':1,
      'PYTHONPATH':str(ROOT/'depth_estimation')+':'+str(ROOT/'python')+':'+os.environ.get('PYTHONPATH',''),
    }
    for key,value in p.items():
        name={'enabled':'PRUNE','dap_relative_gap':'DAP_REL'}.get(key,key.upper())
        options['ODGS_FREE_SPACE_'+name]=int(value) if isinstance(value,bool) else value
    if c['refinement']['enabled']:options['GOLD_FREEZE_CHECKPOINT']=1
    for metric in ('psnr','ssim','lpips','depth_l1'):
        options['GOLD_EVAL_'+metric.upper()]=int(c['evaluation'][metric] and c['mapping']['enabled'])
    options['GOLD_EVAL_STRIDE']=c['evaluation']['frame_stride']
    options['GOLD_EVAL_ONLINE_MAP']=int(c['evaluation']['online_map'])
    if c['output']['diagnostics']:options['GOLD_OUTPUT_DIAGNOSTICS']=1
    if c['output']['keep_intermediates']:options['GOLD_SAVE_INTERMEDIATES']=1
    if c['runtime']['pipeline']=='streaming':options['GOLD_REQUIRE_EXACT_STREAM']=1
    for k,v in options.items():env[k]=str(v)
    return env
