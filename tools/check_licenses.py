# SPDX-License-Identifier: GPL-3.0-or-later

"""Check recorded notices and report unresolved component permissions."""
import argparse
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check_inventory(root=ROOT):
    root = Path(root)
    inventory = json.loads((root / 'docs/license_inventory.json').read_text())
    errors = []
    for item in inventory['independent_files']:
        path = root / item['path']
        if not path.is_file():
            errors.append(f"Missing source: {item['path']}")
            continue
        match = re.search(r'SPDX-License-Identifier: (\S+)', path.read_text())
        if match is None or match[1] != item['license']:
            errors.append(f"License identifier differs from inventory: {item['path']}")
    for item in inventory['restored_notices']:
        path = root / item['path']
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
            errors.append(f"Missing or altered upstream license copy: {item['path']}")
    for item in inventory['components']:
        if item.get('license_file') and not (root / item['license_file']).is_file():
            errors.append(f"Missing component notice: {item['license_file']}")
    unresolved = []
    for item in inventory['unresolved']:
        if item['status'] != 'resolved' or not item.get('resolution_evidence'):
            unresolved.append({'id': item['id'], 'summary': item['summary'],
                               'resolution': item['resolution']})
    return {'notice_errors': errors, 'unresolved': unresolved,
            'publication_check_passed': not errors and not unresolved,
            'scope': 'Recorded source grants and known issues only; not exhaustive legal or container clearance.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-cleared', action='store_true',
                        help='Fail when a recorded permission issue remains unresolved.')
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args()
    report = check_inventory()
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print('Notice integrity: ' + ('FAIL' if report['notice_errors'] else 'PASS'))
        for message in report['notice_errors']:
            print('  ' + message)
        print(f"Unresolved permission combinations: {len(report['unresolved'])}")
        for item in report['unresolved']:
            print(f"  {item['id']}: {item['summary']}")
        print(report['scope'])
    return 1 if report['notice_errors'] or (args.require_cleared and report['unresolved']) else 0


if __name__ == '__main__':
    raise SystemExit(main())
