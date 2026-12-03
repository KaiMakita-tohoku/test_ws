import ast
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT.parent/'planar_grasp_colab_single_ppo_reward_redesign_v8.ipynb'

def bundle():
    parent=ROOT.parent/'planar_grasp_colab_single_ppo_curriculum_v5.ipynb'
    original=json.loads(parent.read_text())
    source=next(''.join(c['source']) for c in original['cells'] if ''.join(c['source']).startswith('ARCHIVE=json.loads'))
    node=ast.parse(source).body[0]
    archive=json.loads(ast.literal_eval(node.value.args[0]))
    original_archive=archive
    modules=archive['sources']
    old=modules['single_pickplace.rl.multi_gpu']
    for i in (32,76,77,78):
        old=old.replace(f'observations[index,{i}]',f"(0. if getattr(self,'sensor_observations',False) else observations[index,{i}])")
    modules['single_pickplace.rl.multi_gpu']=old
    training=modules['single_pickplace.training']
    training=training.replace("env.observation_space.shape!=(97,)", "env.observation_space.shape!=(getattr(env,'sensor_observation_dimension',97),)")
    training=training.replace("'revision':2,'dimension':97", "'revision':3 if getattr(env,'sensor_observations',False) else 2,'dimension':env.observation_space.shape[0]")
    modules['single_pickplace.training']=training
    env_key='single_pickplace.env'
    modules[env_key]=modules[env_key].replace("'destination':list(self.c.destination_table_pose)", 
        "'destination':list(getattr(self.reward_cfg,'goal',self.c.destination_table_pose) if hasattr(self,'reward_cfg') else self.c.destination_table_pose)")

    for name in ("transport","sensors","region","workflow","exploration","safety","design","diagnostic_trajectories","validation_v8"):
        modules[f'single_pickplace.{name}']=(ROOT/'src'/f'{name}.py').read_text()
    # Keep only the runtime bundle; validation witnesses are numerical data.
    reduced={k:archive[k] for k in ('sources','packages','loader')}
    reduced['config']=json.loads((ROOT/'config.json').read_text())
    path=ROOT/'region.json'
    reduced['region']=json.loads(path.read_text()) if path.exists() else None
    receipt=ROOT/'cpu_comparison_summary.json'
    selection=json.loads(receipt.read_text()) if receipt.exists() else {}
    reduced['qualified']=selection.get('shortlist',[])
    reduced['entry_settings']=selection.get('selected') or [.12,5.]
    fine=original_archive['fine_bank']
    witnesses={}
    for bank in (fine['train'],fine['eval']):
        for rows in bank.values():
            for row in rows:
                key=row['origin']
                if key not in witnesses or row['drive']['time']<witnesses[key]['drive']['time']:
                    witnesses[key]=row
    reduced['witnesses']=list(witnesses.values())
    bootstrap=next(''.join(c['source']) for c in original['cells'] if ''.join(c['source']).startswith('# Automatic bootstrap'))
    return reduced,bootstrap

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
        cell('# Pick and Transport · reward redesign v8\n\n最初に報酬検証を実施します。全実験は既定で無効です。\n',0,'markdown'),
        cell(bootstrap,1),
        cell('import json\nARCHIVE=json.loads('+repr(json.dumps(archive))+')\n'+loader,2),
        cell(config,3)])
    DEST.write_text(json.dumps(notebook,ensure_ascii=False))
if __name__=='__main__':
    build()
