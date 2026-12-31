# Copyright (C) 2026 Weicong Zhang.
# Developer: Weicong Zhang <2012303830@qq.com>
# SPDX-License-Identifier: GPL-3.0-or-later

"""Check the same input and dependency environment used by the runner."""
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import tempfile
import time
import xmlrpc.client
import yaml
from .config import ROOT, load
from .downloads import verify, digest
from .native_environment import native_environment


def check_features(config):
    from .evaluation import enabled
    if enabled(config) and (config['mapping_parameters']['camera_model'] not in ('erp','equirectangular') or config['mapping_parameters']['apply_exposure']):
        raise ValueError('Map evaluation currently supports ERP without exposure transforms')
    if config['mapping']['enabled'] and config['mapping_parameters'].get('depth_completion',False):
        path = ROOT / 'build/mapping/build_features.json'
        if not path.is_file() or not json.loads(path.read_text()).get('tensorrt_depth_completion'):
            raise RuntimeError('depth_completion requires tools/gold build --with-tensorrt and TensorRT libraries. DAP uses online_dap; leave depth_completion false for the standard panoramic pipeline.')


def command(cmd, env, timeout=180):
    result = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(' '.join(map(str, cmd[:2])) + '\n' + result.stdout[-4000:])
    return result.stdout


def ros_probe(env, directory):
    command(['/usr/bin/python3', '-c', 'import rosmaster, rosbag, rospy, cv_bridge'], env)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    env = dict(env, ROS_MASTER_URI='http://127.0.0.1:%d' % port, ROS_HOSTNAME='127.0.0.1')
    log = directory / 'roscore.log'
    with log.open('w') as stream:
        process = subprocess.Popen(['roscore', '-p', str(port)], env=env, stdout=stream,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            master = xmlrpc.client.ServerProxy(env['ROS_MASTER_URI'])
            for _ in range(100):
                if process.poll() is not None:
                    raise RuntimeError(log.read_text()[-3000:])
                try:
                    if master.getPid('gold_doctor')[0] == 1:
                        return 'ROS imports and isolated master startup passed'
                except (OSError, xmlrpc.client.Error):
                    time.sleep(.1)
            raise RuntimeError('ROS master startup timed out: ' + log.read_text()[-3000:])
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()


def input_probe(config, directory):
    import cv2
    import rosbag
    from cv_bridge import CvBridge
    f = config['frontend_parameters']
    laser = f['laserMapping']
    topics = [f['common']['img_topic'], f['common']['imu_topic']] + laser['lidar_topics']
    with rosbag.Bag(config['input']['bag'], 'r') as bag:
        info = bag.get_type_and_topic_info().topics
        for topic in topics:
            if topic not in info or info[topic].message_count == 0:
                raise ValueError('Missing or empty input topic: ' + topic)
        _, message, _ = next(bag.read_messages(topics=[topics[0]]))
        image = CvBridge().imgmsg_to_cv2(message, 'bgr8')
    expected = (laser['cam_height'], laser['cam_width'])
    if image.shape[:2] != expected:
        raise ValueError('ERP image shape %s differs from calibration %s' % (image.shape[:2], expected))
    masks = [laser['valid_mask']]
    if config['mapping']['enabled']:
        m = config['mapping_parameters']
        if (m['height'], m['width']) != expected:
            raise ValueError('Frontend and mapper image dimensions differ')
        masks.append(m['metric_mask_path'])
    for path in masks:
        mask = cv2.imread(path, 0)
        if mask is None or mask.shape != expected or not (mask > 127).any():
            raise ValueError('Missing, empty or incorrectly sized mask: ' + path)
    path = directory / 'input.png'
    if not cv2.imwrite(str(path), image):
        raise RuntimeError('Cannot save temporary inference input')
    return '%d input topics; first ERP %dx%d; masks valid' % (len(topics), expected[1], expected[0])


GPU_PROBE = r'''
import json, sys, torch
config=json.load(open(sys.argv[1]))
assert torch.cuda.is_available(), 'CUDA is unavailable to PyTorch'
x=torch.ones((32,32),device='cuda'); y=x@x
torch.cuda.synchronize()
assert torch.all(y==32), 'CUDA matrix operation failed'
print(json.dumps({'gpu':torch.cuda.get_device_name(),'torch':torch.__version__,'cuda':torch.version.cuda}))
if sys.argv[3]=='full':
 import cv2, numpy as np, worker
 worker.initialize(config['depth']['weights'],config['mapping_parameters']['metric_mask_path'])
 image=cv2.imread(sys.argv[2]); h,w=image.shape[:2]
 data=worker.predict(image.tobytes(),h,w,w*3)
 depth=np.frombuffer(data,dtype=np.float32).reshape(h,w)
 assert np.isfinite(depth).all() and (depth>0).any(), 'DAP returned invalid depth'
 print('DAP inference: finite positive depth, %dx%d'%(w,h))
 del worker.model
 torch.cuda.empty_cache()
 for path,masked in ([(config['evaluation']['lpips_weights'],True)] if config['evaluation']['lpips'] else []):
  model=torch.jit.load(path,map_location='cuda').eval()
  x=torch.zeros((1,3,64,96),device='cuda'); args=(x,x,torch.ones((1,1,64,96),device='cuda')) if masked else (x,x)
  with torch.inference_mode(): value=model(*args)
  assert torch.isfinite(value).all() and value.abs().max()<1e-5, 'LPIPS identity check failed'
 print('Masked LPIPS CUDA inference passed' if config['evaluation']['lpips'] else 'LPIPS disabled: model not loaded')
'''


def doctor(args):
    config = load(args.config)
    failed = []
    def check(name, function):
        try:
            detail = function()
            print('[PASS] ' + name + (': ' + str(detail).strip() if detail else ''), flush=True)
        except Exception as error:
            failed.append(name)
            print('[FAIL] %s: %s' % (name, error), flush=True)
    with tempfile.TemporaryDirectory(prefix='gold-doctor-') as temporary:
        directory = Path(temporary)
        (directory/'config.json').write_text(json.dumps(config))
        env = native_environment(config, directory)
        # ROS/PCL runs against system libraries, as in the frontend process.
        ros_env = dict(env, LD_LIBRARY_PATH=str(ROOT/'build/ros/devel/lib')+':/usr/lib/x86_64-linux-gnu:/opt/ros/noetic/lib:/usr/local/lib', ROS_LOG_DIR=str(directory/'ros_logs'))
        check('ROS', lambda: ros_probe(ros_env, directory))
        check('input', lambda: command(['/usr/bin/python3', '-c',
            'import json,sys; from pathlib import Path; from gold_slam.doctor import input_probe; '
            'print(input_probe(json.load(open(sys.argv[1])),Path(sys.argv[2])))',
            str(directory/'config.json'), str(directory)], ros_env))
        check('build options', lambda: check_features(config))
        binaries = [(ROOT/'build/ros/devel/lib/gold_input/gold_frontend', ros_env)]
        if config['mapping']['enabled']:
            binaries.append((ROOT/'build/mapping/gold_mapper', env))
            if config['refinement']['enabled']:
                binaries.append((ROOT/'build/mapping/gold_refine', env))
            from .evaluation import enabled
            if enabled(config):binaries.append((ROOT/'build/mapping/gold_evaluate',env))
        for path, native_env in binaries:
            def libraries(path=path, native_env=native_env):
                if not os.access(path, os.X_OK):
                    raise FileNotFoundError('Build first: ' + str(path))
                output = command(['ldd', str(path)], native_env)
                missing = [line.strip() for line in output.splitlines() if 'not found' in line]
                if missing:
                    raise RuntimeError('; '.join(missing))
                return 'dynamic libraries resolved'
            check(path.name, libraries)
        if config['mapping']['enabled']:
            def assets():
                manifest = yaml.safe_load((ROOT/'config/models.yaml').read_text())
                verify(config['depth']['weights'], manifest['dap']['weights'])
                for path in [ROOT/'depth_estimation/DAP/config/infer.yaml']+([Path(config['evaluation']['lpips_weights'])] if config['evaluation']['lpips'] else []):
                    if not path.is_file():
                        raise FileNotFoundError('Run tools/gold prepare-models: ' + str(path))
                provenance = ROOT/'depth_estimation/DAP/.source_manifest.json'
                if not provenance.is_file():
                    raise FileNotFoundError('Run tools/gold prepare-models to record and verify the DAP source revision')
                recorded = json.loads(provenance.read_text())
                if recorded['revision'] != manifest['dap']['source']['revision']:
                    raise ValueError('DAP source revision mismatch')
                for name, expected in recorded['files'].items():
                    if digest(ROOT/'depth_estimation/DAP'/name) != expected:
                        raise ValueError('DAP source was modified: ' + name)
                return 'DAP checkpoint and source verified; '+('LPIPS weights present' if config['evaluation']['lpips'] else 'LPIPS disabled')
            check('models', assets)
            (directory/'depth').mkdir()
            env['ODGS_DEPTH_OUTPUT'] = str(directory/'depth')
            if args.quick or 'input' not in failed and 'models' not in failed:
                check('GPU' if args.quick else 'GPU + model inference', lambda: command([
                    '/opt/venv/bin/python', '-c', GPU_PROBE, str(directory/'config.json'), str(directory/'input.png'),
                    'quick' if args.quick else 'full', str(ROOT/'assets/weights/lpips_alex.pt')], env, timeout=300))
            else:
                print('[SKIP] model inference: fix input/model failures first', flush=True)
        if failed:
            raise SystemExit('Environment check failed: ' + ', '.join(failed))
        print('Checks passed' + (' (quick mode: model inference was not tested)' if args.quick and config['mapping']['enabled'] else '') + '. No SLAM run or output directory was created.')
