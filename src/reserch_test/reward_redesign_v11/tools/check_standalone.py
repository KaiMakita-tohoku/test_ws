"""Execute a copied distribution notebook from an empty working directory."""
import ast
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from build_notebook import DEST

with TemporaryDirectory() as path:
    location=Path(path)
    nb_path=location/DEST.name
    nb_path.write_bytes(DEST.read_bytes())
    os.chdir(location)
    nb=json.loads(nb_path.read_text())
    namespace={}
    for cell in nb['cells'][2:]:
        script=''.join(cell['source'])
        compile(script,cell['id'],'exec')
        if cell['id']=='redesign-3':
            flags=[item for item in ast.parse(script).body if isinstance(item,ast.Assign)
                   and isinstance(item.targets[0],ast.Name) and item.targets[0].id.startswith('RUN_')]
            assert flags and all(isinstance(item.value,ast.Constant) and item.value.value is False for item in flags)
        exec(script,namespace)
    assert namespace['ARCHIVE']['witnesses']
    assert list(location.iterdir())==[nb_path]
print('Standalone CPU notebook launch: passed')
