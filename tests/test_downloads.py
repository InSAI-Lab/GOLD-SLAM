# SPDX-License-Identifier: GPL-3.0-or-later

"""Network interruption and integrity checks for model preparation."""
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from gold_slam.downloads import download

PAYLOAD = b'gold-model-test' * 8192


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name)/'model.pth'
        self.ranges = []
        self.mode = 'range'
        outer = self
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                offset = int(self.headers.get('Range', 'bytes=0-').split('=')[1].split('-')[0])
                outer.ranges.append(offset)
                data = PAYLOAD[offset:] if outer.mode != 'ignore' else PAYLOAD
                resume = offset and outer.mode != 'ignore'
                self.send_response(206 if resume else 200)
                self.send_header('Content-Length', str(len(data)))
                if resume:
                    self.send_header('Content-Range', 'bytes %d-%d/%d' % (offset, len(PAYLOAD)-1, len(PAYLOAD)))
                self.end_headers()
                if outer.mode == 'interrupt' and len(outer.ranges) == 1:
                    data = data[:1024]
                self.wfile.write(data)
            def log_message(self, *args):
                pass
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.asset = dict(url='http://127.0.0.1:%d/model' % self.server.server_port,
                          bytes=len(PAYLOAD), sha256=hashlib.sha256(PAYLOAD).hexdigest())

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.temp.cleanup()

    def test_resume_and_verified_reuse(self):
        self.path.with_suffix('.pth.part').write_bytes(PAYLOAD[:1024])
        download(self.asset, self.path)
        download(self.asset, self.path)
        self.assertEqual(self.ranges, [1024])
        self.assertEqual(self.path.read_bytes(), PAYLOAD)
        self.assertFalse(self.path.with_suffix('.pth.part').exists())

    def test_server_ignoring_range_restarts(self):
        self.mode = 'ignore'
        self.path.with_suffix('.pth.part').write_bytes(PAYLOAD[:1024])
        download(self.asset, self.path)
        self.assertEqual(self.path.read_bytes(), PAYLOAD)

    @patch('gold_slam.downloads.time.sleep')
    def test_interrupted_response_is_resumed(self, sleep):
        self.mode = 'interrupt'
        download(self.asset, self.path)
        self.assertEqual(self.ranges, [0, 1024])
        self.assertEqual(self.path.read_bytes(), PAYLOAD)

    def test_corrupt_download_never_becomes_destination(self):
        self.asset['sha256'] = '0'*64
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            download(self.asset, self.path, retries=1)
        self.assertFalse(self.path.exists())

    def test_existing_file_is_not_overwritten_on_mismatch(self):
        self.path.write_bytes(b'user checkpoint')
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            download(self.asset, self.path)
        self.assertEqual(self.path.read_bytes(), b'user checkpoint')
        self.assertEqual(self.ranges, [])


if __name__ == '__main__':
    unittest.main()
