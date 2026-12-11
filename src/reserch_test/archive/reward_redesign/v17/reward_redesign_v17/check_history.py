"""Execute the self-contained history Notebook using an empty working directory."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os

path=Path(__file__).resolve().parents[1]/'planar_grasp_research_history.ipynb'
book=json.loads(path.read_text())
assert book['nbformat']==4
with TemporaryDirectory() as tmp:
    os.chdir(tmp)
    scope={}
    for cell in book['cells']:
        if cell['cell_type']=='code':
            exec(compile(''.join(cell['source']),cell.get('id','history'),'exec'),scope)
print('History code cells completed:',sum(c['cell_type']=='code' for c in book['cells']))
