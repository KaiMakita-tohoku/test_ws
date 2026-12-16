import runpy
import weakref
from pathlib import Path
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
load=runpy.run_path(str(HERE.parent/'paper_reproduction_forward'/'test_cpu.py'))['load']


def main():
    with TemporaryDirectory() as folder:
        dirs=[Path(folder)/name for name in ('old','fixed')]
        for d in dirs:
            d.mkdir()
        a,b=[load(f'reproduction_C_inequality_retreat_auto_forward_fast_{suffix}_gpu.ipynb',d)
             for suffix,d in zip(('v3_1','v3_2'),dirs)]
        for ns,expect_stable in ((a,False),(b,True)):
            env=ns['make_batch'](8,'cpu',ns['TASK_MODE'],42)
            adapter=ns['PPOEnvironment'](env)
            fields=('reason_categories','grasp_categories','speed_bins')
            refs=[weakref.ref(getattr(adapter,k)) for k in fields]
            addresses=[getattr(adapter,k).data_ptr() for k in fields]
            adapter.begin_rollout()
            for k,ref,address in zip(fields,refs,addresses):
                assert (ref() is getattr(adapter,k))==expect_stable
                if expect_stable:
                    assert getattr(adapter,k).data_ptr()==address
                else:
                    assert ref() is None
        print('v3.1 releases all three captured constants; v3.2 retains them')
        print(b['validate_statistics']('cpu',steps=4,rollouts=3))
        torch=b['torch']
        adapters=[]
        for _ in range(2):
            env=a['make_batch'](8,'cpu',a['TASK_MODE'],42)
            b['seed_event_fixtures'](env)
            adapters.append(a['PPOEnvironment'](env))
        clean,damaged=adapters
        # Model stale pointer contents explicitly. This does not emulate the CUDA allocator.
        damaged.reason_categories[5]=1
        damaged.reason_categories[1]=-1
        damaged.grasp_categories.add_(100)
        action=torch.zeros((8,4))
        action[:,0]=-1
        left,right=(adapter.step(action) for adapter in adapters)
        for x,y in zip(left[:5],right[:5]):
            torch.testing.assert_close(x,y,rtol=0,atol=0)
        assert clean.stats[17]==damaged.stats[17]
        assert clean.stats[5]==1 and damaged.stats[5]==2
        assert clean.histogram.sum()==1 and damaged.histogram.sum()==0
        torch.testing.assert_close(clean.fault_code,damaged.fault_code)
        torch.testing.assert_close(clean.fault_step,damaged.fault_step)
        print('Corrupting only the three lookup tensors reproduces false success and empty bins without changing physics or fault handling')


if __name__=='__main__':
    main()
