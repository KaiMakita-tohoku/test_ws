"""Run bounded, standalone CPU diagnostics without executing training cells."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent


def load(name,work):
    notebook=json.loads((HERE.parent/name).read_text())
    scope={}
    os.chdir(work)
    for cell in notebook['cells'][1:8]:
        exec(compile(''.join(cell['source']),name,'exec'),scope)
    scope['torch'].set_num_threads(1)
    return scope


def main():
    with TemporaryDirectory() as tmp:
        ref_dir=Path(tmp)/'original'
        ref_dir.mkdir()
        ref=load('reproduction_C_inequality_retreat_auto_gpu.ipynb',ref_dir)
        new_dir=Path(tmp)/'forward'
        new_dir.mkdir()
        ns=load('reproduction_C_inequality_retreat_auto_forward_gpu.ipynb',new_dir)
        print(ns['validate_forward']('cpu'))
        print(ns['validate']('cpu'))
        torch=ns['torch']
        original=ref['make_batch'](16,'cpu',ref['TASK_MODE'],42)
        forward=ns['make_batch'](16,'cpu',ns['TASK_MODE'],42)
        original_begin=original.drive.begin_control
        def mapped(action):
            return original_begin(torch.cat(((action[:,:1]+1)*.5,action[:,1:]),dim=1))
        original.drive.begin_control=mapped
        for env in (original,forward):
            env.drive.time[:8]=env.c.duration-env.c.dt*.5
        g=torch.Generator().manual_seed(1)
        for step in range(16):
            command=torch.rand((16,4),generator=g)*2-1
            old=original.step(command,record_fault=True)
            new=forward.step(command,record_fault=True)
            for a,b in zip(old[:5],new[:5]):
                torch.testing.assert_close(a,b,atol=0,rtol=0)
            for key in ('reason','velocity','joints','opening','object_pose','new_normal_grasp'):
                torch.testing.assert_close(old[-1][key],new[-1][key],atol=0,rtol=0)
            torch.testing.assert_close(original.generator.get_state(),forward.generator.get_state())
        from dataclasses import replace
        config=replace(ns['standard_ppo'](),steps=4,batch=8,epochs=1)
        def trainer():
            env=ns['make_batch'](2,'cpu',ns['TASK_MODE'],42)
            return ns['LoggedTrainer'](ns['PPOEnvironment'](env),config,'cpu',42)
        t=trainer()
        batch,adv,ret,_=t.collect()
        assert all(bool(v.isfinite().all()) for v in (*batch.values(),adv,ret))
        assert not bool(t.env.fault_code.any())
        assert bool(t.update(batch,adv,ret).isfinite().all())
        path=Path(tmp)/'resume.pt'
        ns['checkpoint'](t,path)
        expected={k:v.clone() for k,v in t.collect()[0].items()}
        resumed=trainer()
        ns['load_checkpoint'](resumed,path)
        actual=resumed.collect()[0]
        for k,v in expected.items():
            torch.testing.assert_close(actual[k],v,atol=0,rtol=0)
        print(dict(mapped_reference_transitions=256,bitwise=True,ppo_transitions=8,checkpoint=True))


if __name__=='__main__':
    main()
