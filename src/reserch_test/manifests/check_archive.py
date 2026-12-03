"""Verify physical copies and their compatibility paths without mutation."""
from pathlib import Path
import hashlib,json
root=Path(__file__).resolve().parents[1]
rows=json.loads((root/'manifests/archive_manifest.json').read_text())
count=0
for g in rows:
    assert (root/g['original']).resolve()==(root/g['archive']).resolve()
    for r in g['files']:
        p=root/r['archive']
        with p.open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==r['sha256'],p
        assert p.stat().st_size==r['bytes']
        assert (root/r['original']).resolve()==p.resolve()
        count+=1
print(count)
