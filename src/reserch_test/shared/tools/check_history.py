"""Run the portable history's view cells from an empty directory."""
import contextlib, io, json, os
from pathlib import Path
from tempfile import TemporaryDirectory
root=Path(__file__).resolve().parents[2]
file=root/'planar_grasp_research_history.ipynb'
with TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
    p=Path(tmp)/file.name
    p.write_bytes(file.read_bytes())
    os.chdir(tmp)
    ns={}
    for c in json.loads(p.read_text())['cells']:
        if c['cell_type']=='code':
            exec(compile(''.join(c['source']),c['id'],'exec'),ns)
    assert len(ns['DATA'])>0 and len(list(Path('.').iterdir()))==1
print('History standalone all cells passed',len(ns['DATA']))
