# SPDX-License-Identifier: GPL-3.0-or-later

"""Export GOLD-SLAM v2 sources and documentation."""
import argparse,hashlib,json,shutil
from pathlib import Path
R=Path(__file__).resolve().parents[1]
ROOTS=['scripts','src','python','cmake','config','depth_estimation','third_party','docker','tools','tests','docs','LICENSES','.github']
FILES=['README.md','LICENSE.md','.gitignore','.dockerignore','.env.example','compose.yaml','manifest.yaml']
BLOCK_PARTS={'.git','__pycache__','DAP','vendor','weights','local'}
BLOCK_SUFFIXES={'.pyc','.o','.so','.bag','.pt','.pth','.engine','.onnx','.ply','.bin','.mp4','.log'}
DOCS={'configuration.md','datasets.md','benchmark.csv','runtime.md','runtime.csv',
      'profile.csv','license_inventory.json','assets/showcase.json',
      'assets/timeline.png','assets/timeline-exp14.png','assets/timeline-keble03.png'}
TOOLS={'gold','build.sh','prepare_sources.py','setup_models.py','gaussian-lic.patch',
       'gold-renderer.patch','blend_stats.py','check_licenses.py','export_source.py'}


def candidates():
    public_docs = {Path('docs') / name for name in DOCS}
    public_docs.update(Path('docs/assets/links') / (name+'.svg') for name in ('paper','project','dataset'))
    gallery = json.loads((R/'docs/assets/showcase.json').read_text())
    public_docs.update(Path('docs/assets') / item['file'] for item in gallery['scenes'])
    groups = json.loads((R / 'config/sources.json').read_text())
    external = {Path(g['destination']) / f for g in groups for f in g['files']}
    for name in FILES:
        p=R/name
        if p.is_file():yield p
    for name in ROOTS:
        for p in sorted((R/name).rglob('*')):
            if not p.is_file() or p.is_symlink():continue
            rel=p.relative_to(R)
            if name=='docs' and rel not in public_docs:continue
            if name=='tools' and rel.relative_to('tools').as_posix() not in TOOLS:continue
            if rel in external or set(rel.parts)&BLOCK_PARTS or p.suffix in BLOCK_SUFFIXES or p.name.startswith('local'):continue
            yield p

def main():
    from check_licenses import check_inventory
    a=argparse.ArgumentParser();a.add_argument('--destination',type=Path,required=True)
    a.add_argument('--for-publication',action='store_true',help='Require resolution of all recorded permission issues before exporting.')
    args=a.parse_args();dst=args.destination.resolve()
    if dst==R or R in dst.parents and 'dist' not in dst.relative_to(R).parts:raise SystemExit('Use an empty dist/ directory or a directory outside the working tree')
    if dst.exists() and any(dst.iterdir()):raise SystemExit('Destination must be empty')
    report=check_inventory(R)
    if report['notice_errors']:raise SystemExit('License notice check failed: '+'; '.join(report['notice_errors']))
    if args.for_publication and not report['publication_check_passed']:
        unresolved = ', '.join(item['id'] for item in report['unresolved'])
        raise SystemExit(
            f'Publication export unavailable due to unresolved permissions for {unresolved}. '
            'See docs/license_inventory.json.'
        )
    dst.mkdir(parents=True,exist_ok=True);files={}
    for p in candidates():
        q=dst/p.relative_to(R);q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q);files[str(p.relative_to(R))]=hashlib.sha256(q.read_bytes()).hexdigest()
    (dst/'SOURCE_MANIFEST.json').write_text(json.dumps({'purpose':'Publication candidate; not published' if args.for_publication else 'Local source review; not published','license_clearance':'no recorded blockers' if report['publication_check_passed'] else 'pending (see docs/license_inventory.json)','license_review':report,'files':files},indent=2))
    print(f'{len(files)} source/documentation files exported to {dst}')
if __name__=='__main__':main()
