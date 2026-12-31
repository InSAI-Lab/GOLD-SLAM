# Copyright (C) 2026 Weicong Zhang.
# Developer: Weicong Zhang <2012303830@qq.com>
# SPDX-License-Identifier: GPL-3.0-or-later

"""Sample the registered algorithm process trees; unknown GPU usage remains null."""
import csv,json,os,subprocess,threading,time
from pathlib import Path
import psutil
class Runtime:
    def __init__(self,out,interval=1.):
        self.out=Path(out);self.interval=interval;self.roots=[];self.stages=[];self.stop=threading.Event();self.samples=[]
        self.thread=threading.Thread(target=self._run,daemon=True);self.thread.start()
    def _run(self):
        with (self.out/'resources.csv').open('w',buffering=1) as f:
            w=csv.writer(f);w.writerow(['monotonic_ns','rss_mib','gpu_mib','pids'])
            while not self.stop.is_set():
                processes={}
                for pid in list(self.roots):
                    try:
                        p=psutil.Process(pid)
                        for q in [p]+p.children(recursive=True):processes[q.pid]=q
                    except psutil.Error:pass
                rss=0
                for p in processes.values():
                    try:rss+=p.memory_info().rss
                    except psutil.Error:pass
                gpu=None
                try:
                    result=subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=.8)
                    if result.returncode==0:
                        # nvidia-smi reports host PIDs even inside Docker. Map via /proc/*/status NSpid.
                        host_ids=set(processes)
                        for p in processes.values():
                            try:
                                ns=[x for x in Path('/proc',str(p.pid),'status').read_text().splitlines() if x.startswith('NSpid:')]
                                if ns:host_ids.add(int(ns[0].split()[1]))
                            except (OSError,ValueError):pass
                        entries=[x.split(',') for x in result.stdout.strip().splitlines() if x]
                        matched=[float(v) for pid,v in entries if int(pid) in host_ids and v.strip().isdigit()]
                        if matched:gpu=sum(matched)
                except (OSError,ValueError,subprocess.TimeoutExpired):pass
                row=[time.monotonic_ns(),rss/1048576,gpu,' '.join(map(str,processes))];w.writerow(row);self.samples.append(row)
                self.stop.wait(self.interval)
    def close(self,status):
        self.stop.set();self.thread.join()
        gpu=[x[2] for x in self.samples if x[2] is not None]
        value={'status':status,'stages':self.stages,'peak_process_tree_rss_mib':max((x[1] for x in self.samples),default=None),'peak_process_tree_gpu_mib':max(gpu) if gpu else None,'gpu_missing_reason':None if gpu else 'No reliably matched per-process NVML GPU sample; namespace/driver visibility may prevent attribution.','sample_interval_s':self.interval,'sample_count':len(self.samples),'scope':'Registered method and transport descendants; ROS master excluded. Process stage times may overlap; use the concurrent pipeline interval or end-to-end wall time for totals. Evaluation/export boundaries are stated per stage.'}
        (self.out/'runtime.json').write_text(json.dumps(value,indent=2))
        (self.out/'runtime_summary.txt').write_text(json.dumps(value,indent=2)+'\n')


class ProgressWatch:
    """Fail on stalled outputs; timeout=0 explicitly disables this safeguard."""
    def __init__(self, paths, timeout, clock=time.monotonic):
        self.paths=list(map(Path,paths));self.timeout=timeout;self.clock=clock
        self.signature=None;self.changed_at=clock()
    def check(self):
        signature=[]
        for p in self.paths:
            try:
                st=p.stat();signature.append((st.st_size,st.st_mtime_ns))
            except FileNotFoundError:signature.append(None)
        now=self.clock()
        if signature!=self.signature:self.signature=signature;self.changed_at=now
        if self.timeout and now-self.changed_at>self.timeout:
            raise TimeoutError(f'No mapping progress for {self.timeout}s; see mapping.log and depth/failure.json. Adjust runtime.completion_timeout_s for very large exports.')
