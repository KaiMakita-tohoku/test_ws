import runpy
from pathlib import Path
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
load=runpy.run_path(str(HERE.parent/'paper_reproduction_forward'/'test_cpu.py'))['load']


def main():
    with TemporaryDirectory() as path:
        ns=load('reproduction_C_inequality_retreat_auto_forward_fast_v3_3_gpu.ipynb',Path(path))
        print(ns['validate_statistics']('cpu',steps=4,rollouts=3,log_dir=path))
        torch=ns['torch']
        r=torch.zeros((50,16,16))
        a=r.clone()
        a[18,3,9]=.2
        a[24,3,9]=.25
        detail=ns['comparison_record']('obs',r,a,rtol=1e-6,atol=2e-6)
        assert detail['first']['step']==18 and detail['maximum']['step']==24
        assert detail['first']['observation_component']=='joint_0_rad_s'
        print(detail)
        from types import SimpleNamespace
        folder=Path(path)
        graph=SimpleNamespace(event_tape=torch.zeros((50,16,len(ns['TRACE_NAMES']))),
            trainer=SimpleNamespace(policy=torch.nn.Linear(1,1),config=ns['standard_ppo']()))
        fields=dict(action=torch.zeros((50,16,4)),reward=torch.zeros((50,16)),
                    terminated=torch.zeros((50,16),dtype=torch.bool),
                    truncated=torch.zeros((50,16),dtype=torch.bool))
        try:
            ns['compare_and_save'](graph,graph,dict(fields,obs=r),dict(fields,obs=a),{},{},{},
                                  fields['action'],torch.zeros(1),folder,'fixture',0)
        except AssertionError:
            assert (folder/'fixture_16lanes_rollout0.json').exists()
            assert (folder/'fixture_16lanes_rollout0.pt').exists()
        else:
            raise AssertionError('Expected injected parity failure')


if __name__=='__main__':
    main()
