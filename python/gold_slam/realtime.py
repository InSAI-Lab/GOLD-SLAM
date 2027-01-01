# Copyright (C) 2026 Weicong Zhang.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Latest-frame replay at 1x sensor time, with a fixed map/pose deadline."""
import csv
import json
import os
import shutil
import signal
import socket
import subprocess
import time
import xmlrpc.client
from pathlib import Path
import yaml
from .config import ROOT
from .native_environment import native_environment
from .runtime import Runtime
from .output import convert_map, digest, export_trajectory_plots
from .evaluation import enabled as evaluation_enabled, summarize as summarize_evaluation


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def rows(path):
    if not path.is_file(): return []
    with path.open() as stream:
        return list(csv.DictReader(stream))


def retain_committed_evaluation_frames(manifest, committed):
    """Keep completed updates in the LF-delimited manifest read by C++."""
    selected = [x for x in rows(manifest) if int(x['frame_index']) < committed]
    with manifest.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['frame_index', 'split', 'file'], lineterminator='\n')
        writer.writeheader()
        writer.writerows(selected)


def verify_deadline(clock, frontend, mapping, poses):
    deadline = clock['deadline_ns']
    if frontend['deadline_ns'] != deadline:
        raise RuntimeError('Frontend and replay clocks differ')
    if any(int(p['completed_ns']) > deadline for p in poses):
        raise RuntimeError('Pose contains a post-deadline update')
    if mapping is not None:
        if mapping['deadline_ns'] != deadline or mapping['last_committed_ns'] > deadline:
            raise RuntimeError('Map contains a post-deadline update')
        if mapping['committed_keyframes'] <= 0 or mapping['gaussians'] <= 0:
            raise RuntimeError('No map update completed within the replay window')
    if not poses:
        raise RuntimeError('No pose completed within the replay window')


def timing_summary(out, clock, runtime, wall_s):
    front = rows(out/'frontend/timing.csv')
    depth = rows(out/'mapping/depth/frames.csv')
    events = rows(out/'mapping/mapping_events.csv')
    def elapsed(data):
        return sum((int(x['end_ns'])-int(x['start_ns']))/1e9 for x in data) if data else None
    value = json.loads((out/'runtime.json').read_text())
    value.update(task_wall_s=wall_s, source_window_s=clock['duration_s'] if clock else None,
                 preload_s=clock['preload_s'] if clock else None,
                 frontend_accumulated_s=sum(float(x['lio_s'])+float(x['vio_s']) for x in front) if front else None,
                 dap_accumulated_s=elapsed(depth),
                 mapping_accumulated_s=elapsed([x for x in events if x['category']=='mapping_frame']),
                 optimization_accumulated_s=elapsed([x for x in events if x['category']=='optimization']),
                 offline_refinement_s=0,
                 timing_scope='Preload, 1x replay, worker shutdown and native export. Quality evaluation and map conversion excluded. Component times overlap; optimization is part of mapping.')
    write(out/'runtime.json', value)
    (out/'runtime_summary.txt').write_text(json.dumps(value, indent=2)+'\n')
    return value


def run(config):
    mapping_enabled = config['mapping']['enabled']
    out = Path(config['output']['directory'])
    frontend_binary = ROOT/'build/ros/devel/lib/gold_input/gold_frontend'
    mapping_binary = ROOT/'build/mapping/gold_mapper'
    required = [Path(config['input']['bag']), Path(config['frontend_parameters']['laserMapping']['valid_mask']), frontend_binary] + (
            [mapping_binary, Path(config['depth']['weights'])] if mapping_enabled else [])
    if evaluation_enabled(config):
        required.append(ROOT/'build/mapping/gold_evaluate')
        if config['evaluation']['lpips']:
            required.append(Path(config['evaluation']['lpips_weights']))
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    if out.exists() and any(out.iterdir()):
        raise ValueError('Output directory is not empty: '+str(out))
    for name in ('frontend', 'mapping/raw', 'model'):
        (out/name).mkdir(parents=True, exist_ok=True)
    (out/'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    (out/'mapping.yaml').write_text(yaml.safe_dump(config['mapping_parameters']))
    shutil.copy2(config['frontend_parameters']['laserMapping']['valid_mask'], out/'valid_mask.png')
    env = native_environment(config, out)
    env.update(GOLD_INPUT_MODE='latest', GOLD_REALTIME_DIR=str(out),
               GOLD_KF_INTERVAL_S=str(config['runtime']['keyframe_interval_s']),
               GOLD_DAP_WARMUP_WIDTH=str(config['mapping_parameters']['width']),
               GOLD_DAP_WARMUP_HEIGHT=str(config['mapping_parameters']['height']))
    for key in ('GOLD_FREEZE_CHECKPOINT', 'ODGS_ABLATION_PREVIEWS', 'GOLD_REQUIRE_EXACT_STREAM'):
        env.pop(key, None)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    env.update(ROS_MASTER_URI=f'http://127.0.0.1:{port}', ROS_HOSTNAME='127.0.0.1')
    runtime = Runtime(out, config['runtime']['resource_interval_s'])
    processes, logs = [], []
    started = time.monotonic()
    status, clock, summary = 'failed', None, {}
    def launch(command, name, registered=True):
        log = (out/(name+'.log')).open('w')
        logs.append(log)
        process_env = dict(env)
        if name in ('frontend', 'roscore'):
            process_env['LD_LIBRARY_PATH'] = str(ROOT/'build/ros/devel/lib')+':/usr/lib/x86_64-linux-gnu:/opt/ros/noetic/lib:/usr/local/lib'
        process = subprocess.Popen([str(x) for x in command], stdout=log, stderr=subprocess.STDOUT,
                                   env=process_env, start_new_session=True)
        processes.append(process)
        if registered:
            runtime.roots.append(process.pid)
        write(out/(name+'_process.json'), dict(pid=process.pid, started_ns=time.monotonic_ns()))
        return process
    def interrupted(signum, frame):
        raise InterruptedError('Stopped by signal '+str(signum))
    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        core = launch(['roscore', '-p', str(port)], 'roscore', False)
        master = xmlrpc.client.ServerProxy(env['ROS_MASTER_URI'])
        for _ in range(100):
            if core.poll() is not None:
                raise RuntimeError('ROS master exited')
            try:
                if master.getPid('gold_latest')[0] == 1:
                    break
            except (OSError, xmlrpc.client.Error):
                time.sleep(.1)
        else:
            raise TimeoutError('ROS master startup')
        for key, value in config['frontend_parameters'].items():
            if master.setParam('gold_latest', '/'+key, value)[0] != 1:
                raise RuntimeError('ROS parameter write failed')
        jobs = {}
        if mapping_enabled:
            jobs['mapping'] = launch([mapping_binary, '_config_path:='+str(out/'mapping.yaml'),
                                     '_result_path:='+str(out/'mapping/raw'),
                                     '_lpips_path:='+str(ROOT/'assets/weights')], 'mapping')
        jobs['frontend'] = launch([frontend_binary, '_output:='+str(out/'frontend'),
                                  '_duration:='+str(config['input']['duration_s']), '_exposure_mode:=1',
                                  '_rgb_mode:='+('2' if config['frontend']['blind_zone']['enabled'] else '0'),
                                  '_export_gs:=false', '_stream_gs:='+str(mapping_enabled).lower(),
                                  '_startup_timeout:='+str(config['runtime']['startup_timeout_s'])], 'frontend')
        ready = ['frontend_ready.txt'] + (['mapping_ready.txt'] if mapping_enabled else [])
        while not all((out/name).is_file() for name in ready):
            if any(p.poll() is not None for p in jobs.values()):
                raise RuntimeError('Native startup failed; inspect frontend.log and mapping.log')
            if time.monotonic()-started > config['runtime']['startup_timeout_s']:
                raise TimeoutError('Model/input preload')
            time.sleep(.05)
        source_begin, first_image, last_image = map(float, (out/'frontend_ready.txt').read_text().split())
        source_end = last_image
        if config['input']['duration_s'] > 0:
            source_end = min(source_end, source_begin+config['input']['duration_s'])
        duration = source_end-source_begin
        if not duration > 0:
            raise ValueError('Input has no positive replay window')
        start_ns = time.monotonic_ns()+1_000_000_000
        deadline_ns = start_ns+round(duration*1e9)
        clock = dict(start_ns=start_ns, deadline_ns=deadline_ns, source_begin=source_begin,
                     source_end=source_end, first_image=first_image, duration_s=duration,
                     preload_s=time.monotonic()-started, playback_rate=1.0,
                     reference='Host CLOCK_MONOTONIC; cold model/input preload excluded, sensor initialization included')
        write(out/'clock.json', clock)
        temporary = out/'clock.tmp'
        temporary.write_text('%d %d %.17g %.17g\n' % (start_ns, deadline_ns, source_begin, source_end))
        temporary.replace(out/'clock.txt')
        print(f'[LATEST] 1x replay, {duration:.3f}s; pending mapping slot=1; final refinement=off', flush=True)
        next_report = 0
        while any(p.poll() is None for p in jobs.values()):
            now = time.monotonic_ns()
            elapsed = (now-start_ns)/1e9
            if config['runtime']['console_interval_s'] and elapsed >= next_report:
                print(f'[LATEST] {elapsed:.1f} / {duration:.1f}s', flush=True)
                next_report = elapsed+config['runtime']['console_interval_s']
            for name, process in jobs.items():
                if process.poll() not in (None, 0):
                    raise RuntimeError(name+' failed; inspect '+name+'.log')
            timeout = config['runtime']['completion_timeout_s']
            if timeout and now > deadline_ns+round(timeout*1e9):
                raise TimeoutError('Worker shutdown/export after the frozen-map deadline')
            time.sleep(.1)
        front = json.loads((out/'frontend/realtime.json').read_text())
        mapping = json.loads((out/'mapping_realtime.json').read_text()) if mapping_enabled else None
        poses = rows(out/'frontend/realtime_poses.csv')
        verify_deadline(clock, front, mapping, poses)
        shutil.copy2(out/'frontend/trajectory_post_vio.txt', out/'trajectory.txt')
        summary = dict(status='completed', mode='latest', clock=clock, frontend=front, mapping=mapping,
                       frontend_fps=len(poses)/duration,
                       mapping_kf_s=mapping['committed_keyframes']/duration if mapping else None,
                       latency_mean_s=sum(float(p['latency_s']) for p in poses)/len(poses),
                       sh_degree=config['mapping_parameters']['sh_degree'], refinement_epochs=0,
                       width=config['mapping_parameters']['width'], height=config['mapping_parameters']['height'],
                       config_sha256=digest(out/'config.yaml'), frontend_binary_sha256=digest(frontend_binary),
                       mapping_binary_sha256=digest(mapping_binary) if mapping_enabled else None,
                       input_bag=config['input']['bag'], deadline_verified=True)
        runtime.stages.append(dict(name='replay', wall_s=duration, scope='Fixed 1x sensor interval; no backlog drain or refinement'))
        status = 'completed'
    except BaseException as error:
        status = 'interrupted' if isinstance(error, (InterruptedError, KeyboardInterrupt)) else 'failed'
        summary = dict(status=status, error=str(error), clock=clock)
        raise
    finally:
        signal.signal(signal.SIGTERM, previous)
        for process in reversed(processes):
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                except ProcessLookupError:
                    pass
        for log in logs:
            log.close()
        runtime.close(status)
        summary['runtime'] = timing_summary(out, clock, runtime, time.monotonic()-started)
        write(out/'summary.json', summary)
    export_start = time.monotonic()
    try:
        if mapping_enabled:
            target = out/'model'/('gaussians.'+config['output']['map_format'])
            summary['map'] = convert_map(out/'model.bin', target)
            summary['final_map'] = str(target.relative_to(out))
        else:
            summary['final_map'] = None
        summary['trajectory_plots'] = export_trajectory_plots(out, config['trajectory_visualization'])
        summary['export_wall_s'] = time.monotonic()-export_start
        if evaluation_enabled(config):
            inputs = out/'mapping/evaluation_inputs'
            # Ignore any observation belonging to the interrupted final update.
            committed = summary['mapping']['committed_keyframes']
            retain_committed_evaluation_frames(inputs/'frames.csv', committed)
            evaluation_resources = out/'evaluation_runtime'
            evaluation_resources.mkdir()
            evaluation_runtime = Runtime(evaluation_resources, config['runtime']['resource_interval_s'])
            evaluation_status = 'failed'
            try:
                with (out/'evaluation.log').open('w') as log:
                    process = subprocess.Popen([str(ROOT/'build/mapping/gold_evaluate'), str(out/'model.bin'),
                                                str(inputs), str(out/'evaluation')], env=env, stdout=log,
                                               stderr=subprocess.STDOUT)
                    evaluation_runtime.roots.append(process.pid)
                    if process.wait():
                        raise RuntimeError('Evaluation failed; inspect evaluation.log')
                evaluation_status = 'completed'
            finally:
                if 'process' in locals() and process.poll() is None:
                    process.terminate()
                    try:process.wait(timeout=10)
                    except subprocess.TimeoutExpired:process.kill();process.wait()
                evaluation_runtime.close(evaluation_status)
            summary['evaluation'] = summarize_evaluation(out, config)
            summary['evaluation']['resources'] = json.loads((evaluation_resources/'runtime.json').read_text())
            summary['evaluation']['view_scope'] = 'Completed mapping candidates; these are training views, not fixed held-out benchmark views.'
        if mapping_enabled and not config['output']['keep_intermediates']:
            (out/'model.bin').unlink()
            if (out/'mapping/evaluation_inputs').exists():
                shutil.rmtree(out/'mapping/evaluation_inputs')
        write(out/'summary.json', summary)
    except BaseException as error:
        summary.update(status='export_failed', error=str(error))
        write(out/'summary.json', summary)
        raise
    print(f"[DONE] poses={summary['frontend']['vio_updates']}, map={summary['final_map']} | {out}", flush=True)
    return summary
