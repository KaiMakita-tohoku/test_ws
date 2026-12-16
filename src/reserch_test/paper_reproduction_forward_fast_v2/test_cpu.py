import runpy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
load=runpy.run_path(str(HERE.parent/'paper_reproduction_forward'/'test_cpu.py'))['load']


def main():
    with TemporaryDirectory() as temp:
        root=Path(temp)
        dirs=[root/'reference',root/'v2']
        for d in dirs:
            d.mkdir()
        a,b=[load(f'reproduction_C_inequality_retreat_auto_forward_fast{suffix}_gpu.ipynb',d)
             for suffix,d in zip(('', '_v2'),dirs)]
        torch=b['torch']
        print(b['validate_forward']('cpu'),b['validate']('cpu'))
        e,f=(ns['make_batch'](16,'cpu',ns['TASK_MODE'],42) for ns in (a,b))
        for env in e,f:
            env.drive.time[:8]=env.c.duration-env.c.dt*.5
        compare=b['NamedComparison']('cpu',root)
        rng=torch.Generator().manual_seed(43)
        for _ in range(16):
            ctrl=torch.rand((16,4),generator=rng)*2-1
            expected=e.step(ctrl,record_fault=True)
            actual=f.step(ctrl,record_fault=True)
            b['compare_physics_step'](compare,e,f,expected,actual)
            for x,y in zip(expected[:5],actual[:5]):
                torch.testing.assert_close(x,y,atol=0,rtol=0)
        # Verify the host-copy-free alternative against the original FP64 DLS.
        e,f=(ns['make_batch'](16,'cpu',ns['TASK_MODE'],42) for ns in (a,b))
        f.arm.command_solver=b['graph_position_command']
        before=torch.zeros((),dtype=torch.float64)
        for _ in range(16):
            ctrl=torch.rand((16,4),generator=rng)*2-1
            before=torch.maximum(before,(e.arm.target(ctrl)-f.arm.target(ctrl)).abs().max())
            b['compare_physics_step'](compare,e,f,e.step(ctrl,record_fault=True),
                                      f.step(ctrl,record_fault=True))
        # Check that named failures persist useful replay data.
        try:
            compare.close('step.reason',torch.tensor([1]),torch.tensor([2]))
        except AssertionError:
            assert (root/'cpu_comparison.pt').is_file()
        else:
            raise RuntimeError('Discrete mismatch was accepted')
        print(dict(eager_transitions=256,analytic_dls_transitions=256,
                   dls_max_target_difference=float(before),named_failure_saved=True))


if __name__=='__main__':
    main()
