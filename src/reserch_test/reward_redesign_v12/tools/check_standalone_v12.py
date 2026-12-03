import ast,json,os
from pathlib import Path
from tempfile import TemporaryDirectory
from build_notebook import DEST,ROOT

with TemporaryDirectory() as tmp:
    directory=Path(tmp)
    notebook=directory/DEST.name
    notebook.write_bytes(DEST.read_bytes())
    os.chdir(tmp)
    namespace={}
    cells=json.loads(notebook.read_text())['cells']
    exec(''.join(cells[2]['source']),namespace)
    source=''.join(cells[3]['source'])
    flags=[n for n in ast.parse(source).body if isinstance(n,ast.Assign)
           and any(isinstance(t,ast.Name) and (t.id.startswith('RUN_') or t.id=='APPROVE_GPU_COMPARISON') for t in n.targets)]
    assert len(flags)==5 and all(isinstance(n.value,ast.Constant) and n.value.value is False for n in flags)
    exec(source,namespace)
    assert list(directory.iterdir())==[notebook]
    gamma,reward,freq=namespace['condition']('V12-D')
    config=namespace['replace'](namespace['CONFIG'],gamma=gamma)
    _,report=namespace['fit'](config,namespace['REGION'],reward,namespace['SENSORS'],
                            directory/'standalone','cpu',rollouts=1,_steps=8,smoke=True,sde_freq=freq)
    assert report['training_timesteps']==512
    row=json.loads((directory/'standalone'/'approach_events.jsonl').read_text().splitlines()[0])
    assert row['noise_resampled_steps']==[0,4] and 'truth_transport_success' in row['labels']
    target=ROOT/'validation'/'standalone'
    target.mkdir(parents=True,exist_ok=True)
    for name in ('training_report.json','protocol.json','approach_events.jsonl'):
        (target/name).write_bytes((directory/'standalone'/name).read_bytes())
print('Standalone V12-D CPU smoke passed')
