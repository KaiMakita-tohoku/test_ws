import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT.parent/'planar_grasp_colab_single_ppo_reward_redesign_v12.ipynb'

def bundle():
    archive=json.loads((ROOT/'base_runtime.json').read_text())
    modules=archive['sources']
    modules.pop('single_pickplace.validation_v10',None)
    modules['single_pickplace.training']=(ROOT/'src/training.py').read_text()
    for name in ("transport","sensors","region","workflow","exploration","safety","design","diagnostic_trajectories","validation_v11","factorial","progress_v11","grasp_progress"):
        modules[f'single_pickplace.{name}']=(ROOT/'src'/f'{name}.py').read_text()
    # Keep only the runtime bundle; validation witnesses are numerical data.
    reduced={k:archive[k] for k in ('sources','packages','loader')}
    reduced['config']=json.loads((ROOT/'config.json').read_text())
    path=ROOT/'region.json'
    reduced['region']=json.loads(path.read_text()) if path.exists() else None
    receipt=ROOT/'cpu_comparison_summary.json'
    selection=json.loads(receipt.read_text()) if receipt.exists() else {}
    reduced['qualified']=selection.get('shortlist',[])
    reduced['exploration_freq']=selection.get('exploration_freq',8)
    reduced['witnesses']=archive['witnesses']
    return reduced,(ROOT/'src/bootstrap.py').read_text()

def build():
    archive,bootstrap=bundle()
    for name,source in archive['sources'].items():
        compile(source,name,'exec')
        path=ROOT/'src/runtime'/Path(*name.split('.'))
        path=path/'__init__.py' if name in archive['packages'] else path.with_suffix('.py')
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(source)
    def cell(s,i,kind='code'):
        content=dict(cell_type=kind,id=f'redesign-{i}',metadata={},source=s.splitlines(True))
        if kind=='code':content.update(execution_count=None,outputs=[])
        return content
    loader="""_loader={}
exec(ARCHIVE['loader'],_loader)
_loader['NotebookBundleLoader'](ARCHIVE['sources'],ARCHIVE['packages']).install()
"""
    config=(ROOT/'src/cell.py').read_text()
    compile(config,'configuration','exec')
    notebook=dict(nbformat=4,nbformat_minor=5,metadata={'kernelspec':{'name':'python3','language':'python','display_name':'Python 3'},
                  'colab':{'provenance':[]}}, cells=[
        cell('# Pick and Transport · reward redesign v12\n\n最初に報酬検証を実施します。全実験は既定で無効です。\n',0,'markdown'),
        cell(bootstrap,1),
        cell('import json\nARCHIVE=json.loads('+repr(json.dumps(archive))+')\n'+loader,2),
        cell(config,3)])
    DEST.write_text(json.dumps(notebook,ensure_ascii=False))
if __name__=='__main__':
    build()
