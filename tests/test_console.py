# SPDX-License-Identifier: GPL-3.0-or-later

"""Check console rate, real progress counters and TTY-only colors."""
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from gold_slam.console import ConsoleReporter, Records


class ConsoleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.now = [0.]
        self.stream = io.StringIO()
        self.console = ConsoleReporter(self.root, stream=self.stream, clock=lambda: self.now[0], background=False)

    def tearDown(self):
        self.console.close()
        self.temp.cleanup()

    def write(self, relative, data):
        path = self.root/relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data)
        return path

    def test_global_one_second_limit_and_plain_redirected_output(self):
        self.console.set_phase('frontend')
        for t in (.1, .5, .99):
            self.now[0] = t
            self.console.tick()
        self.assertEqual(len(self.stream.getvalue().splitlines()), 1)
        self.now[0] = 1.
        self.console.tick()
        self.assertEqual(len(self.stream.getvalue().splitlines()), 2)
        self.assertNotIn('\033', self.stream.getvalue())

    def test_csv_partial_line_is_not_reported_until_flushed_and_newline_complete(self):
        path = self.write('rows.csv', 'index,keyframe\n0,0\n1,')
        rows = Records(path)
        rows.update()
        self.assertEqual(rows.count, 1)
        rows.update()
        self.assertEqual(rows.count, 1)
        with path.open('a') as f:
            f.write('1\n')
        rows.update()
        self.assertEqual((rows.count, rows.keyframes), (2, 1))
        path.write_text('index,keyframe\n')
        rows.update()
        self.assertEqual(rows.count, 0)

    def test_concurrent_dap_and_mapping_have_distinct_actual_counts(self):
        self.write('frontend/timing.csv', 'stamp_s\n1\n2\n3\n4\n5\n')
        self.write('mapping/depth/ready.json', '{}')
        self.write('mapping/depth/frames.csv', 'index\n4\n')
        self.write('mapping/transport.csv', 'index\n0\n1\n2\n3\n4\n')
        self.write('mapping/raw/completed.csv', 'index,keyframe\n0,0\n1,1\n')
        self.console.set_phase('mapping')
        message = self.stream.getvalue()
        self.assertIn('[DAP] depths=1', message)
        self.assertIn('[MAPPING] frames=2/5, KF=1, in_flight=3', message)

    def test_refinement_uses_completed_epochs_in_log(self):
        path = self.write('refinement.log', 'epoch 6/30 attributes steps 120\nepoch 7/')
        self.console.set_phase('refinement')
        self.assertIn('epochs=6/30, phase=attributes, steps=120', self.stream.getvalue())
        with path.open('a') as f:
            f.write('30 attributes steps 140\n')
        self.now[0] = 1.
        self.console.tick()
        self.assertIn('epochs=7/30', self.stream.getvalue())

    def test_zero_interval_keeps_events_without_periodic_lines(self):
        self.console.interval = 0
        self.console.set_phase('frontend')
        self.now[0] = 99.
        self.console.tick()
        self.assertEqual(len(self.stream.getvalue().splitlines()), 1)

    def test_streaming_progress_does_not_claim_partial_frontend_count_is_total(self):
        self.write('frontend/timing.csv', 'stamp_s\n1\n2\n3\n')
        self.write('frontend/stream.csv', 'index\n0\n1\n2\n')
        self.write('mapping/depth/ready.json', '{}')
        self.write('mapping/raw/completed.csv', 'index,keyframe\n0,0\n')
        self.console.set_phase('pipeline')
        text=self.stream.getvalue()
        self.assertIn('[FRONTEND] frames=3',text)
        self.assertIn('[MAPPING] frames=1, KF=0, in_flight=2',text)
        self.assertNotIn('frames=1/3',text)

    def test_color_requires_tty_and_respects_no_color(self):
        class TTY(io.StringIO):
            def isatty(self):
                return True
        for disabled in (False, True):
            env = {'TERM': 'xterm'}
            if disabled:
                env['NO_COLOR'] = '1'
            with patch.dict(os.environ, env, clear=True):
                stream = TTY()
                console = ConsoleReporter(self.root, stream=stream, background=False)
                console.event('DAP', 'Loading model')
                self.assertEqual('\033[35m[DAP]\033[0m' in stream.getvalue(), not disabled)
                console.close()


if __name__ == '__main__':
    unittest.main()
