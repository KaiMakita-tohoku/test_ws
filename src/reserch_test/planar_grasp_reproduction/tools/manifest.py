"""Build or verify the SHA-256 inventory; outputs and caches are excluded."""
from pathlib import Path
import argparse
import hashlib
import json
ROOT=Path(__file__).resolve().parents[1]

def files():
    return sorted(p for p in ROOT.rglob('*') if p.is_file() and p.name!='manifest.json'
        and not any(part in ('__pycache__','.ipynb_checkpoints','outputs','.venv') for part in p.relative_to(ROOT).parts))

def build():
    inventory=[dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files()]
    value=dict(algorithm='SHA-256',scope='All package files except manifest.json itself, outputs/, caches.',
        total_files=len(inventory),total_bytes=sum(x['bytes'] for x in inventory),files=inventory)
    (ROOT/'manifest.json').write_text(json.dumps(value,indent=2),encoding='utf-8')
    return {'files':len(inventory),'bytes':value['total_bytes']}

def verify():
    value=json.loads((ROOT/'manifest.json').read_text())
    current={p.relative_to(ROOT).as_posix():p for p in files()}
    assert set(current)=={x['path'] for x in value['files']},'File inventory changed'
    for item in value['files']:
        p=current[item['path']]
        assert p.stat().st_size==item['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256'],item['path']
    return {'files':len(current),'all_sha256_match':True}

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--build',action='store_true');args=parser.parse_args()
    print(json.dumps(build() if args.build else verify(),indent=2))
