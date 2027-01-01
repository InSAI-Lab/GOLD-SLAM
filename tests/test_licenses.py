# SPDX-License-Identifier: GPL-3.0-or-later

import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('check_licenses', ROOT / 'tools/check_licenses.py')
CHECK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECK)


class LicenseExportTest(unittest.TestCase):
    def test_notice_loss_and_unsupported_clearance_are_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inventory = json.loads((ROOT / 'docs/license_inventory.json').read_text())
            files = {'docs/license_inventory.json'}
            files.update(x['path'] for x in inventory['independent_files'])
            files.update(x['path'] for x in inventory['restored_notices'])
            files.update(x['license_file'] for x in inventory['components'] if x.get('license_file'))
            for name in files:
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / name, target)
            report = CHECK.check_inventory(root)
            self.assertEqual(report['notice_errors'], [])
            self.assertFalse(report['publication_check_passed'])
            for item in inventory['unresolved']:
                item['status'] = 'resolved'
            (root / 'docs/license_inventory.json').write_text(json.dumps(inventory))
            self.assertFalse(CHECK.check_inventory(root)['publication_check_passed'])
            (root / inventory['restored_notices'][0]['path']).unlink()
            self.assertTrue(CHECK.check_inventory(root)['notice_errors'])

    def test_publication_block_does_not_create_export(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / 'public'
            result = subprocess.run([sys.executable, str(ROOT / 'tools/export_source.py'),
                                     '--for-publication', '--destination', str(destination)],
                                    text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('unresolved permissions', result.stderr)
            self.assertFalse(destination.exists())


if __name__ == '__main__':
    unittest.main()
