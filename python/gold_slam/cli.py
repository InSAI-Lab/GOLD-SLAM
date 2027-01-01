# Copyright (C) 2026 Weicong Zhang.
# Developer: Weicong Zhang <2012303830@qq.com>
# SPDX-License-Identifier: GPL-3.0-or-later

"""Single public entry point for GOLD-SLAM v2 builds, configuration and runs."""
import argparse,json,os,signal,socket,subprocess,sys,time,hashlib
from pathlib import Path
from .config import ROOT,load
from .native_environment import native_environment

def processing_metrics(cost):
    """Throughput ends at the last completed mapping frame, before map export."""
    elapsed = cost.get('through_online_s')
    frames = cost.get('mapped_frames')
    if not frames or not elapsed or elapsed <= 0:
        return {}
    return dict(processed_frames=frames, processing_s=elapsed, processing_fps=frames / elapsed)


def mapping_cost(out, start_ns):
    """Table 6 scope. Optimization is nested inside mapping_frame."""
    import csv
    from collections import Counter
    times=Counter()
    mapped_frames=0
    last_frame_ns=0
    with (out/'mapping/mapping_events.csv').open() as f:
        for event in csv.DictReader(f):
            times[event['category']]+=int(event['end_ns'])-int(event['start_ns'])
            if event['category']=='mapping_frame':
                mapped_frames+=1
                last_frame_ns=max(last_frame_ns,int(event['end_ns']))
    online=times['mapping_frame']/1e9
    cost=dict(online_s=online,optimization_s=times['optimization']/1e9,
              refinement_s=0.,mapping_s=online)
    if mapped_frames and last_frame_ns > start_ns:
        cost['mapped_frames'] = mapped_frames
        cost['through_online_s'] = (last_frame_ns - start_ns) / 1e9
    phases=out/'refinement/phases.csv'
    if phases.exists():
        with phases.open() as f:
            rows=list(csv.DictReader(f))
        refine=sum(float(row['wall_s']) for row in rows)
        cost.update(refinement_s=refine,mapping_s=online+refine,
                    through_refinement_s=(int(rows[-1]['end_ns'])-start_ns)/1e9)
    batches=out/'mapping/batches.csv'
    if batches.exists():
        with batches.open() as f:
            rows=list(csv.DictReader(f))
        cost['fused_online']={k:sum(int(row[k]) for row in rows) for k in ('views','updates','retries')}
        cost['fused_online']['max_workspace_bytes']=max(int(row['workspace_bytes']) for row in rows)
    return cost

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def build(args):
    env=dict(os.environ)
    if args.cuda_architectures:env['GOLD_CUDA_ARCHITECTURES']=args.cuda_architectures
    if args.with_tensorrt:env['GOLD_WITH_TENSORRT']='ON'
    subprocess.run(['bash',str(ROOT/'tools/build.sh'),args.component],env=env,check=True)

def plot(args):
    from .output import export_trajectory_plots
    from .config import resolve
    start=time.monotonic();root=resolve(args.run)
    path=export_trajectory_plots(root,dict(enabled=True,ground_truth=str(resolve(args.ground_truth)) if args.ground_truth else '',
        alignment=args.alignment,max_gap_s=args.max_gap_s,gt_time_offset_s=args.gt_time_offset_s))
    if (root/'summary.json').is_file():
        summary=json.loads((root/'summary.json').read_text())
        summary.update(trajectory_plots=path,trajectory_plot_regeneration_s=time.monotonic()-start)
        (root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')

def export_map(args):
    from .config import resolve
    from .output import convert_map
    root=resolve(args.run)
    summary=json.loads((root/'summary.json').read_text())
    if summary.get('status')!='completed' or not summary.get('final_map'):
        raise ValueError('A completed mapping run is required')
    info=convert_map(root/summary['final_map'],resolve(args.output))
    print(json.dumps(info,indent=2))

def run(args):
    import yaml
    from .runtime import Runtime,ProgressWatch
    from .console import ConsoleReporter
    c=load(args.config, input_mode=getattr(args,'input_mode',None))
    if args.dry_run:
        print('Configuration preview only; not a runtime/environment check. Use tools/gold doctor --config '+args.config, file=sys.stderr)
        print(yaml.safe_dump(c,sort_keys=False));return
    from .doctor import check_features
    from .evaluation import enabled as evaluation_enabled, summarize as summarize_evaluation
    check_features(c)
    if c['runtime']['input_mode']=='latest':
        from .realtime import run as run_latest
        return run_latest(c)
    destination=Path(c['output']['directory'])
    if destination.exists() and any(destination.iterdir()):raise ValueError('Output directory is not empty; choose a new directory to preserve existing results')
    out=destination/'.work'
    for p in [c['input']['bag'],c['frontend_parameters']['laserMapping']['valid_mask']]:
        if not Path(p).is_file():raise FileNotFoundError(p)
    if c['mapping']['enabled'] and not Path(c['depth']['weights']).is_file():raise FileNotFoundError('Download DAP weights: '+c['depth']['weights'])
    frontend=ROOT/'build/ros/devel/lib/gold_input/gold_frontend';mapper=ROOT/'build/mapping/gold_mapper';refiner=ROOT/'build/mapping/gold_refine'
    evaluator=ROOT/'build/mapping/gold_evaluate'
    for p in [frontend]+([mapper] if c['mapping']['enabled'] else [])+([refiner] if c['mapping']['enabled'] and c['refinement']['enabled'] else [])+([evaluator] if evaluation_enabled(c) else []):
        if not p.is_file():raise FileNotFoundError('Build first: '+str(p))
    if evaluation_enabled(c) and c['evaluation']['lpips']:
        p=Path(c['evaluation']['lpips_weights'])
        if not p.is_file():raise FileNotFoundError('Run tools/gold prepare-models first: '+str(p))
    out.mkdir(parents=True,exist_ok=True)
    for d in ['frontend','mapping/raw','refinement']:(out/d).mkdir(parents=True,exist_ok=True)
    (out/'effective_config.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
    (out/'mapping.yaml').write_text(yaml.safe_dump(c['mapping_parameters']))
    env=native_environment(c,out);sock=socket.socket();sock.bind(('127.0.0.1',0));port=sock.getsockname()[1];sock.close()
    env['ROS_MASTER_URI']=f'http://127.0.0.1:{port}';env['ROS_HOSTNAME']='127.0.0.1'
    children=[];logs=[];runtime=Runtime(out,c['runtime']['resource_interval_s']);status='failed';failure=None;start_ns=time.monotonic_ns();start=start_ns/1e9
    console=ConsoleReporter(out,c['runtime']['console_interval_s'])
    def launch(cmd,name,registered=True):
        f=(out/(name+'.log')).open('w');logs.append(f)
        process_env=dict(env)
        if name in ('frontend','transport','roscore'):process_env['LD_LIBRARY_PATH']=str(ROOT/'build/ros/devel/lib')+':/usr/lib/x86_64-linux-gnu:/opt/ros/noetic/lib:/usr/local/lib'
        p=subprocess.Popen([str(x) for x in cmd],env=process_env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True);children.append(p)
        if registered:runtime.roots.append(p.pid)
        return p
    def wait(p,name,scope):
        console.set_phase(name)
        t=time.monotonic();code=p.wait();runtime.stages.append({'name':name,'wall_s':time.monotonic()-t,'scope':scope,'exit_code':code})
        if code:raise RuntimeError(name+' failed; inspect '+str(out/(name+'.log')))
        console.finish_phase(runtime.stages[-1]['wall_s'])
    def interrupted(signum,frame):
        raise InterruptedError('Run interrupted by signal '+str(signum))
    previous_term=signal.signal(signal.SIGTERM,interrupted)
    try:
        console.event('SYSTEM', 'GOLD-SLAM v2 | output='+str(destination))
        core=launch(['roscore','-p',str(port)],'roscore',False)
        import xmlrpc.client
        master=xmlrpc.client.ServerProxy(env['ROS_MASTER_URI'])
        for _ in range(100):
            if core.poll() is not None:raise RuntimeError('ROS master exited')
            try:
                if master.getPid('gold_runner')[0]==1:break
            except (OSError,xmlrpc.client.Error):time.sleep(.1)
        else:raise TimeoutError('ROS master')
        for k,v in c['frontend_parameters'].items():
            if master.setParam('gold_runner','/'+k,v)[0]!=1:raise RuntimeError('Cannot set ROS parameters')
        frontend_cmd=[frontend,'_output:='+str(out/'frontend'),'_duration:='+str(c['input']['duration_s']),
                      '_mapping_warmup_frames:='+str(c['input']['mapping_warmup_frames']),'_exposure_mode:=1','_rgb_mode:='+('2' if c['frontend']['blind_zone']['enabled'] else '0')]
        mapping_cmd=[mapper,'_config_path:='+str(out/'mapping.yaml'),'_result_path:='+str(out/'mapping/raw'),'_lpips_path:='+str(ROOT/'assets/weights')]
        if c['mapping']['enabled'] and c['runtime']['pipeline']=='streaming':
            console.set_phase('pipeline')
            pipeline_start=time.monotonic()
            mapper_start=time.monotonic();mapping_process=launch(mapping_cmd,'mapping')
            frontend_start=time.monotonic()
            frontend_process=launch(frontend_cmd+['_export_gs:=false','_stream_gs:=true','_stream_window:='+str(c['runtime']['transport_backlog']),
                '_startup_timeout:='+str(c['runtime']['startup_timeout_s']),'_progress_timeout:='+str(c['runtime']['completion_timeout_s'])],'frontend')
            jobs={'frontend':(frontend_process,frontend_start),'mapping':(mapping_process,mapper_start)}
            progress=ProgressWatch([out/'frontend/timing.csv',out/'frontend/stream.csv',out/'mapping/raw/completed.csv',out/'mapping/depth/frames.csv',out/'mapping.log'],c['runtime']['completion_timeout_s'])
            while jobs:
                if (out/'mapping/depth/failure.json').exists():raise RuntimeError('Embedded DAP failed; inspect mapping.log')
                if not (out/'mapping/depth/ready.json').exists() and time.monotonic()-mapper_start>c['runtime']['startup_timeout_s']:raise TimeoutError('DAP startup')
                for name,(process,began) in list(jobs.items()):
                    code=process.poll()
                    if code is None:continue
                    duration=time.monotonic()-began
                    runtime.stages.append({'name':name,'wall_s':duration,'start_since_run_s':began-start,'end_since_run_s':time.monotonic()-start,
                        'scope':'Overlapping pipeline process lifetime; includes initialization, waiting/backpressure and export. Do not sum overlapping stage times.','exit_code':code})
                    if code:raise RuntimeError(name+' failed; inspect '+str(out/(name+'.log')))
                    if name=='frontend':console.frontend_done=True
                    console.event(name.upper(),f'done in {duration:.2f}s')
                    del jobs[name]
                if jobs:progress.check();time.sleep(.1)
            from .pipeline import verify_stream
            verify_stream(out,c['runtime']['transport_backlog'],c['mapping_parameters']['select_every_k_frame'])
            runtime.stages.append({'name':'pipeline','wall_s':time.monotonic()-pipeline_start,'scope':'Frontend + DAP + mapping concurrent interval, counted once; includes startup, drain and online exports.','exit_code':0})
            console.finish_phase(runtime.stages[-1]['wall_s'])
        else:
            wait(launch(frontend_cmd+['_export_gs:='+str(c['mapping']['enabled']).lower()],'frontend'),'frontend','Native frontend plus synchronized observation export')
            if c['mapping']['enabled']:
                console.set_phase('mapping')
                p=launch(mapping_cmd,'mapping')
                t=time.monotonic()
                while not (out/'mapping/depth/ready.json').exists():
                    if p.poll() is not None:raise RuntimeError('Mapper failed during initialization; inspect mapping.log')
                    if time.monotonic()-t>c['runtime']['startup_timeout_s']:raise TimeoutError('DAP startup')
                    time.sleep(.1)
                player=launch(['/usr/bin/python3','-m','gold_slam.transport',out/'frontend/gs_input.bag',out/'mapping',str(c['runtime']['transport_backlog'])],'transport')
                progress=ProgressWatch([out/'mapping/raw/completed.csv',out/'mapping/depth/frames.csv',out/'mapping/progress.json',out/'mapping.log'],c['runtime']['completion_timeout_s'])
                while p.poll() is None:
                    progress.check()
                    if (out/'mapping/depth/failure.json').exists():raise RuntimeError('Embedded DAP failed; inspect mapping.log')
                    if player.poll() is not None:raise RuntimeError('Observation transport failed; inspect transport.log')
                    time.sleep(.2)
                runtime.stages.append({'name':'mapping','wall_s':time.monotonic()-t,'scope':'Online mapping, DAP startup/inference, checkpoint/export and optional online-map evaluation; not pure optimization time','exit_code':p.returncode})
                if p.returncode or (out/'mapping/depth/failure.json').exists():raise RuntimeError('Mapper failed; inspect mapping.log')
                console.finish_phase(runtime.stages[-1]['wall_s'])
                os.killpg(player.pid,signal.SIGTERM);player.wait()
        if c['mapping']['enabled'] and c['refinement']['enabled']:
            wait(launch([refiner,out/'mapping/checkpoint','attributes_then_xyz',out/'refinement'],'refinement'),'refinement','Offline refinement including checkpoint load, verification and final-map export')
        if evaluation_enabled(c):
            model=out/'refinement/model.bin' if c['refinement']['enabled'] and not c['evaluation']['online_map'] else out/'mapping/evaluation_inputs/model.bin'
            wait(launch([evaluator,model,out/'mapping/evaluation_inputs',out/'evaluation'],'evaluation'),
                 'evaluation','Selected metrics on the requested map; includes model/observation loading and re-rendering')
            summarize_evaluation(out,c)
        status='completed'
    except BaseException as error:
        if isinstance(error,(KeyboardInterrupt,InterruptedError)):status='interrupted'
        failure={'type':type(error).__name__,'message':str(error)}
        console.close()
        console.event('ERROR',failure['message'] or status,level='ERROR')
        raise
    finally:
        signal.signal(signal.SIGTERM,previous_term)
        for p in reversed(children):
            if p.poll() is None:
                try:os.killpg(p.pid,signal.SIGTERM);p.wait(timeout=10)
                except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
                except ProcessLookupError:pass
        for f in logs:f.close()
        runtime.close(status)
        result={'status':status,'failure':failure,'wall_s':time.monotonic()-start,'execution_mode':c['runtime']['pipeline'] if c['mapping']['enabled'] else 'frontend_only','wall_scope':'End-to-end elapsed wall time, including initialization, pipeline drain, refinement and final exports; overlapping stages counted once','config_sha256':sha(out/'effective_config.yaml'),'frontend_binary_sha256':sha(frontend),'input_bag':c['input']['bag'],'final_map':str(out/'refinement/model.bin') if status=='completed' and c['mapping']['enabled'] and c['refinement']['enabled'] else str(out/'mapping/raw/point_cloud.ply') if status=='completed' and c['mapping']['enabled'] else None}
        if status=='completed' and c['mapping']['enabled']:
            result['mapping_cost']=mapping_cost(out,start_ns)
            result['run_start_ns'] = start_ns
            result.update(processing_metrics(result['mapping_cost']))
        (out/'result.json').write_text(json.dumps(result,indent=2))
        if status!='completed':(destination/'summary.json').write_text(json.dumps(result,indent=2))
    from .output import finalize
    try:
        console.set_phase('export')
        summary=finalize(destination,c,result)
    except BaseException as error:
        result.update(status='export_failed',failure={'type':type(error).__name__,'message':str(error)})
        (destination/'summary.json').write_text(json.dumps(result,indent=2))
        console.event('ERROR',str(error) or 'Output export interrupted',level='ERROR')
        raise
    finally:
        console.close()
    if 'processing_fps' in summary:
        timing = (f"frames={summary['processed_frames']}, processing={summary['processing_s']:.2f}s, "
                  f"{summary['processing_fps']:.2f} FPS")
    else:
        timing = f"poses={summary['frames']}, wall={summary['wall_s']:.2f}s"
    console.event('DONE', f"{timing} | output={destination}")
    paths=[]
    if summary['final_map']:paths.append('map='+summary['final_map'])
    if summary.get('trajectory_plots'):paths.append('trajectory plots='+summary['trajectory_plots'])
    if paths:console.event('DONE',' | '.join(paths))

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    b=sub.add_parser('build');b.add_argument('--component',choices=['frontend','mapping','all'],default='all');b.add_argument('--cuda-architectures');b.add_argument('--with-tensorrt',action='store_true',help='Build the legacy SPNet completer; not required by DAP');b.set_defaults(func=build)
    r=sub.add_parser('run');r.add_argument('--config',required=True);r.add_argument('--input-mode',choices=['sequential','latest'],help='Override runtime.input_mode; latest uses 1x replay and disables final refinement');r.add_argument('--dry-run',action='store_true',help='Print resolved configuration only; use doctor for runtime checks');r.set_defaults(func=run)
    from .doctor import doctor
    from .models import prepare
    d=sub.add_parser('doctor',help='Check input, ROS, native dependencies and GPU/model inference without running SLAM')
    d.add_argument('--config',required=True);d.add_argument('--quick',action='store_true',help='Skip model inference (not a complete inference check)');d.set_defaults(func=doctor)
    m=sub.add_parser('prepare-models',help='Download, resume and verify pinned model assets, then install DAP and export LPIPS')
    m.add_argument('--python',default='/opt/venv/bin/python');m.set_defaults(func=prepare)
    e=sub.add_parser('export-map',help='Convert a completed Gaussian map without rerunning SLAM')
    e.add_argument('--run',required=True);e.add_argument('--output',required=True,help='New .ply or .bin file; existing files are never overwritten');e.set_defaults(func=export_map)
    c=sub.add_parser('config');c.add_argument('--config',required=True);c.set_defaults(func=lambda a:print(json.dumps(load(a.config),indent=2)))
    v=sub.add_parser('plot',help='Regenerate trajectory projections from a completed run, without rerunning SLAM')
    v.add_argument('--run',required=True);v.add_argument('--ground-truth');v.add_argument('--alignment',choices=['se3','none'],default='se3')
    v.add_argument('--max-gap-s',type=float,default=.2);v.add_argument('--gt-time-offset-s',type=float,default=0.);v.set_defaults(func=plot)
    a=p.parse_args();a.func(a)
if __name__=='__main__':main()
