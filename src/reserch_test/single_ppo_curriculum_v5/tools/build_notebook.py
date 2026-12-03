import ast,json,re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def build():
    book=json.loads((ROOT.parent/'planar_grasp_colab_single_ppo_curriculum_v4.ipynb').read_text())
    book['cells']=[cell for cell in book['cells'] if cell.get('id')!='adaptive-v4']
    for cell in book['cells']:
        if cell['cell_type']!='code':
            continue
        cell.update(outputs=[],execution_count=None)
        source=''.join(cell['source'])
        if source.startswith('ARCHIVE=json.loads'):
            archive=json.loads(ast.literal_eval(ast.parse(source).body[0].value.args[0]))
            modules=archive['sources']
            modules['single_pickplace.v5']=(ROOT/'src/v5.py').read_text()
            key='single_pickplace.pickup_curriculum'
            modules[key]=modules[key].replace('kind=self.forced or str(rng.choice(KINDS,p=weights))','kind=self.choose_kind(i,rng,weights)').replace('    def _stats(self,kind):','    def choose_kind(self,index,rng,weights):\n        return self.forced or str(rng.choice(KINDS,p=weights))\n\n    def _stats(self,kind):')
            modules[key]=modules[key].replace("def evaluation_for(env,model,config,seeds,kind,device):","def evaluation_for(env,model,config,seeds,kind,device,deterministic=True):").replace('trial.step(model.predict(obs,deterministic=True)[0])','trial.step(model.predict(obs,deterministic=deterministic)[0])')
            modules[key]=modules[key].replace("def generate(config, phase, candidates, device='cpu'):", "def generate(config, phase, candidates, device='cpu', deterministic=True):").replace('action = model.predict(obs,deterministic=True)', 'action = model.predict(obs,deterministic=deterministic)')
            for name,value in modules.items():
                compile(value,name,'exec')
                path=ROOT/'src/runtime'/Path(*name.split('.'))
                path=path/'__init__.py' if name in archive['packages'] else path.with_suffix('.py')
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_text(value)
            bank=ROOT/'fine_bank.json'
            archive['fine_bank']=json.loads(bank.read_text()) if bank.exists() else None
            source='ARCHIVE=json.loads('+repr(json.dumps(archive))+')\n'+source[source.index('_loader='):]
        source=re.sub(r'(?m)^(RUN_\w+\s*=\s*)True\b',r'\g<1>False',source)
        source=source.replace("OUTPUT=Path.cwd()/('single_ppo_curriculum_v4_'+","OUTPUT=Path.cwd()/('single_ppo_curriculum_v5_'+")
        cell['source']=source.splitlines(True)
    source=(ROOT/'src/cell.py').read_text()
    compile(source,'v5_cell','exec')
    book['cells'].insert(-1,dict(cell_type='code',id='v5-fine-curriculum',metadata={},outputs=[],execution_count=None,source=source.splitlines(True)))
    (ROOT.parent/'planar_grasp_colab_single_ppo_curriculum_v5.ipynb').write_text(json.dumps(book,ensure_ascii=False))
if __name__=='__main__':
    build()
