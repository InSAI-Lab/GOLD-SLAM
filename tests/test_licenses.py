# SPDX-License-Identifier: GPL-3.0-or-later

import hashlib
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = json.loads((ROOT / 'docs/license_inventory.json').read_text())


class LicenseNoticeTest(unittest.TestCase):
    def test_source_identifiers(self):
        for item in INVENTORY['independent_files']:
            with self.subTest(path=item['path']):
                source = (ROOT / item['path']).read_text()
                self.assertRegex(source, rf"(?m)SPDX-License-Identifier: {re.escape(item['license'])}$")

    def test_upstream_copies(self):
        for item in INVENTORY['restored_notices']:
            with self.subTest(path=item['path']):
                data = (ROOT / item['path']).read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), item['sha256'])

    def test_component_files(self):
        for component in INVENTORY['components']:
            if 'license_file' in component:
                with self.subTest(component=component['id']):
                    self.assertTrue((ROOT / component['license_file']).is_file())


if __name__ == '__main__':
    unittest.main()
