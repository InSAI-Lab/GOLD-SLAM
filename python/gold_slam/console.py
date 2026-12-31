# Copyright (C) 2026 Weicong Zhang.
# Developer: Weicong Zhang <2012303830@qq.com>
# SPDX-License-Identifier: GPL-3.0-or-later

"""Rate-limited console progress from the workers' existing flushed records."""
import csv
import os
import re
import sys
import threading
import time
from pathlib import Path


class Lines:
    def __init__(self, path):
        self.path = Path(path)
        self.offset = 0
        self.pending = b''
        self.identity = None

    def read(self):
        try:
            with self.path.open('rb') as stream:
                stat = os.fstat(stream.fileno())
                identity = (stat.st_dev, stat.st_ino)
                reset = identity != self.identity or stat.st_size < self.offset
                if reset:
                    self.offset, self.pending = 0, b''
                self.identity = identity
                stream.seek(self.offset)
                content = self.pending + stream.read()
                self.offset = stream.tell()
            lines = content.split(b'\n')
            self.pending = lines.pop()
            return [line.decode('utf-8', errors='replace') for line in lines], reset
        except FileNotFoundError:
            return [], False


class Records:
    def __init__(self, path):
        self.lines = Lines(path)
        self.header = None
        self.count = 0
        self.keyframes = 0
        self.last = {}

    def update(self):
        lines, reset = self.lines.read()
        if reset:
            self.header, self.count, self.keyframes, self.last = None, 0, 0, {}
        for line in lines:
            values = next(csv.reader([line]))
            if self.header is None:
                self.header = values
            elif len(values) == len(self.header):
                self.last = dict(zip(self.header, values))
                self.count += 1
                self.keyframes += self.last.get('keyframe') == '1'


class ConsoleReporter:
    COLORS = {'SYSTEM': '34', 'FRONTEND': '36', 'DAP': '35', 'MAPPING': '32',
              'REFINE': '33', 'EVALUATION': '35', 'EXPORT': '34', 'DONE': '32', 'ERROR': '31'}

    def __init__(self, work, interval=1., stream=None, clock=time.monotonic, background=True):
        self.work = Path(work)
        self.interval = interval
        self.stream = stream if stream is not None else sys.stdout
        self.color = self.stream.isatty() and 'NO_COLOR' not in os.environ and os.environ.get('TERM') != 'dumb'
        self.clock, self.started = clock, clock()
        self.last_emit = float('-inf')
        self.phase = 'startup'
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.frontend = Records(self.work/'frontend/timing.csv')
        self.mapping = Records(self.work/'mapping/raw/completed.csv')
        self.depth = Records(self.work/'mapping/depth/frames.csv')
        self.transport = Records(self.work/'mapping/transport.csv')
        self.streamed = Records(self.work/'frontend/stream.csv')
        self.frontend_done = False
        self.refine = Lines(self.work/'refinement.log')
        self.evaluation = Records(self.work/'evaluation/per_frame.csv')
        self.refinement = None
        self.thread = None
        if background and interval > 0:
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()

    def tag(self, name):
        value = '['+name+']'
        return '\033['+self.COLORS.get(name, '0')+'m'+value+'\033[0m' if self.color else value

    def emit(self, parts, level='INFO'):
        elapsed = max(0, int(self.clock()-self.started))
        line = f'[{elapsed//60:02d}:{elapsed%60:02d}] [{level}] '
        line += ' | '.join(self.tag(name)+' '+message for name, message in parts)
        try:
            print(line, file=self.stream, flush=True)
        except (BrokenPipeError, OSError):
            self.stop.set()
        self.last_emit = self.clock()

    def event(self, name, message, level='INFO'):
        with self.lock:
            self.emit([(name, message)], level)

    def set_phase(self, phase):
        with self.lock:
            self.phase = phase
            self.tick(force=True)

    def finish_phase(self, wall_s):
        with self.lock:
            try:
                parts = self.snapshot()
            except (OSError, ValueError, csv.Error):
                parts = [('SYSTEM', self.phase)]
            name, message = parts[-1]
            # Completion is explicit; a full frame count can precede checkpoint export.
            message = message.split(';', 1)[0]
            parts[-1] = (name, message+f'; done in {wall_s:.2f}s')
            self.emit(parts)

    def snapshot(self):
        if self.phase == 'startup':
            return [('SYSTEM', 'Starting ROS runtime')]
        if self.phase == 'frontend':
            self.frontend.update()
            text = f'frames={self.frontend.count}' if self.frontend.count else 'Loading input / initializing'
            return [('FRONTEND', text)]
        if self.phase in ('mapping','pipeline'):
            self.frontend.update()
            self.depth.update()
            source = self.streamed if self.phase=='pipeline' else self.transport
            source.update()
            self.mapping.update()
            total = self.frontend.count
            prefix = []
            if self.phase=='pipeline':
                prefix=[('FRONTEND',f'frames={total}'+(' done' if self.frontend_done else '') if total else 'Loading input / initializing')]
            if not (self.work/'mapping/depth/ready.json').exists():
                return prefix+[('DAP', 'Loading model'), ('MAPPING', 'Waiting for depth initialization')]
            queue = max(0, source.count-self.mapping.count)
            depth_text = f'depths={self.depth.count}'
            denominator = '/'+str(total) if total and (self.phase=='mapping' or self.frontend_done) else ''
            mapping_text = f'frames={self.mapping.count}{denominator}, KF={self.mapping.keyframes}, in_flight={queue}'
            if total and self.mapping.count == total and (self.phase=='mapping' or self.frontend_done):
                mapping_text += '; saving handoff'
            return prefix+[('DAP', depth_text), ('MAPPING', mapping_text)]
        if self.phase == 'refinement':
            lines, reset = self.refine.read()
            if reset:
                self.refinement = None
            for line in lines:
                match = re.fullmatch(r'epoch (\d+)/(\d+) (\w+) steps (\d+)', line.strip())
                if match:
                    self.refinement = match.groups()
            if self.refinement is None:
                text = 'Loading checkpoint / verifying state'
            else:
                epoch, total, phase, steps = self.refinement
                text = f'epochs={epoch}/{total}, phase={phase}, steps={steps}'
                if epoch == total:
                    text += '; saving final map'
            return [('REFINE', text)]
        if self.phase == 'evaluation':
            self.evaluation.update()
            return [('EVALUATION',f'frames={self.evaluation.count}' if self.evaluation.count else 'Loading map / evaluation inputs')]
        return [('EXPORT', 'Saving final outputs and trajectory plots')]

    def tick(self, force=False):
        with self.lock:
            if not force and (self.interval <= 0 or self.clock()-self.last_emit < self.interval):
                return
            try:
                parts = self.snapshot()
            except (OSError, ValueError, csv.Error):
                # A transient status-read failure must not abort an algorithm worker.
                parts = [('SYSTEM', 'Waiting for progress records')]
            self.emit(parts)

    def _run(self):
        while not self.stop.wait(min(self.interval, .2)):
            self.tick()

    def close(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join()
