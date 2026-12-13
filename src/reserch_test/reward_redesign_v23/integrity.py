import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / 'reward_redesign_v22'

def hashes():
    result = {}
    for version in (21, 22):
        base = HERE.parent / f'reward_redesign_v{version}'
        for path in sorted(base.rglob('*')):
            if path.is_file() and not any(part.startswith('.') or part == '__pycache__' for part in path.relative_to(base).parts):
                with path.open('rb') as stream:
                    result[str(path.relative_to(HERE.parent))] = hashlib.file_digest(stream, 'sha256').hexdigest()
    return result

if __name__ == '__main__':
    path = HERE / 'runs/integrity_before.json'
    actual = hashes()
    if path.exists():
        assert actual == json.loads(path.read_text())
        (HERE / 'runs/integrity_after.json').write_text(json.dumps(dict(files=len(actual), unchanged=True)))
    else:
        path.write_text(json.dumps(actual, indent=2))
