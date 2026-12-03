import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def build():
    book = json.loads((ROOT.parent/'planar_grasp_colab_single_ppo_curriculum_v2.ipynb').read_text())
    for cell in book['cells']:
        if cell['cell_type'] != 'code':
            continue
        cell.update(outputs=[], execution_count=None)
        s = ''.join(cell['source'])
        if s.startswith('ARCHIVE=json.loads'):
            node = ast.parse(s).body[0]
            archive = json.loads(ast.literal_eval(node.value.args[0]))
            sources = archive['sources']
            state = sources['single_pickplace.state']
            state = state.replace('def snapshot(env,origin,seed):','def snapshot(env,origin,seed,*,unheld=False):')
            state = state.replace('    if not grip.normal_entry', '    if not unheld and (not grip.normal_entry', 1).replace('or not grip.closed:', 'or not grip.closed):',1)
            state = state.replace('    if grip.attached_relative is None or env.grasp_speed','    if not unheld and (grip.attached_relative is None or env.grasp_speed',1).replace('minimum_grasp_speed-1e-9:', 'minimum_grasp_speed-1e-9):',1)
            state = state.replace("'schema':1,", "'schema':2 if unheld else 1,",1)
            state = state.replace("if state.get('schema')!=1:", "if state.get('schema') not in (1,2):")
            state = state.replace("    env.grasp_speed=float(state['grasp_speed']);env.grasp_time=float(state['grasp_time'])", "    held=state['schema']==1\n    env.grasp_speed=float(state['grasp_speed']) if held else None;env.grasp_time=float(state['grasp_time']) if held else None")
            state = state.replace('    env.picked_up=True;', '    env.picked_up=held;',1)
            state = state.replace('    validate_hold(env,state)\n','    if not held:return env\n    validate_hold(env,state)\n',1)
            sources['single_pickplace.state']=state
            training=sources['single_pickplace.training']
            training=training.replace('environment_factory=None,diagnostics_factory=None):','environment_factory=None,diagnostics_factory=None,evaluation_factory=None):')
            training=training.replace('last_evaluation=evaluate(model','last_evaluation=(evaluation_factory or evaluate)(model').replace('last_confirmation=evaluate(model','last_confirmation=(evaluation_factory or evaluate)(model')
            sources['single_pickplace.training']=training
            sources['single_pickplace.pickup_curriculum']=(ROOT/'src/pickup_curriculum.py').read_text()
            for name, source in sources.items():
                compile(source,name,'exec')
            (ROOT/'src/state_v3.py').write_text(state)
            (ROOT/'src/training_v3.py').write_text(training)
            bank=ROOT/'pickup_bank.json'
            archive['pickup_bank']=json.loads(bank.read_text()) if bank.exists() else None
            s='ARCHIVE=json.loads('+repr(json.dumps(archive))+')\n'+s[s.index('_loader='):]
        import re
        s=re.sub(r'(?m)^(RUN_\w+\s*=\s*)True\b',r'\g<1>False',s)
        s=s.replace("OUTPUT=Path.cwd()/('single_ppo_curriculum_v2_'+", "OUTPUT=Path.cwd()/('single_ppo_curriculum_v3_'+")
        cell['source']=s.splitlines(True)
    source=(ROOT/'src/cell.py').read_text()
    compile(source,'v3_cell','exec')
    book['cells'].insert(-1,dict(cell_type='code',metadata={},outputs=[],execution_count=None,id='pickup-curriculum-v3',source=source.splitlines(True)))
    (ROOT.parent/'planar_grasp_colab_single_ppo_curriculum_v3.ipynb').write_text(json.dumps(book,ensure_ascii=False))

if __name__=='__main__':
    build()
