"""Load Notebook cells as real files so Triton @jit can read their source (exec alone cannot)."""
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def load(name, work, *, last_cell=8, overrides=None):
    """Execute cells 1..last_cell-1 of ROOT/name in one namespace, cwd=work."""
    notebook = json.loads((ROOT / name).read_text())
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    source_dir = work / '_cells'
    source_dir.mkdir(exist_ok=True)
    scope = {}
    os.chdir(work)
    for index, cell in enumerate(notebook['cells'][1:last_cell], 1):
        if cell['cell_type'] != 'code':
            continue
        text = ''.join(cell['source'])
        path = source_dir / f'cell_{index}.py'
        path.write_text(text)
        exec(compile(text, str(path), 'exec'), scope)
        if index == 1 and overrides:
            scope.update(overrides)
    return scope
