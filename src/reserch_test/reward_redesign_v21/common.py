from pathlib import Path
import hashlib
import json
import os
import tempfile

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / 'reward_redesign_v20'
CONFIG = HERE / 'configs'
BASE = json.loads((CONFIG / 'baseline.json').read_text())
GAMMA = .995


def read(path):
    return json.loads(Path(path).read_text())


def write(path, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as file:
        json.dump(result, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write('\n')
    os.replace(file.name, path)


def append(path, data):
    with Path(path).open('a') as stream:
        stream.write(json.dumps(data, allow_nan=False) + '\n')
        stream.flush()


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()
