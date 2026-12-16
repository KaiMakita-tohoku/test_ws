"""Run the v3 CPU parity tests and a simulated benchmark-selection test."""
import json
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
load=runpy.run_path(str(HERE.parent/'paper_reproduction_forward'/'test_cpu.py'))['load']


def test_selection(scope,folder):
    import types
    from time import perf_counter
    # Mock only the device and measurement. The actual ranking and stopping code runs unchanged.
    namespace=dict(Path=Path,torch=types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda:True,empty_cache=lambda:None),
        device=lambda name:types.SimpleNamespace(type=name.split(':')[0])),
        perf_counter=perf_counter,math=__import__('math'),json=json,triton=object(),
        preset_settings=scope['preset_settings'],verify_backend=lambda *a,**kw:{})
    measured=[]
    def benchmark(ctx,backend,preset,*,screen):
        measured.append((backend,preset,screen))
        throughput={'FULL_GRAPH':3000,'COMPILE_GRAPH':2200,'CUDA_GRAPH':2000,'COMPILE':1900}[backend]
        if preset!='THROUGHPUT':
            throughput=6000
        if not screen and backend=='COMPILE_GRAPH':
            throughput=4000
        return dict(training_tps=throughput,gpu_memory_fraction=.1,first_collection_s=.1)
    namespace.update(benchmark_forward=benchmark,record_failure=lambda *a,**kw: {})
    exec((HERE/'benchmark.py').read_text(),namespace)
    ctx=dict(VALIDATION_LOG_DIR=folder,DEVICE='cuda:0',BACKEND='AUTO',TRAINING_PRESET='AUTO_FAST',
             RESUME_TRAINING=False,RUN_SHORT_BENCHMARK=True,BENCHMARK_LARGE_PRESETS=True,
             TOTAL_TIMESTEPS=3_000_000,FULL_ROLLOUT_FINALISTS=3)
    rows=namespace['choose_execution'](ctx)
    assert sum(r['phase']=='full_rollout' for r in rows)==3
    assert ctx['SELECTED_BACKEND']=='COMPILE_GRAPH'
    assert not any(not screen and preset!='THROUGHPUT' for _,preset,screen in measured)
    staged=[r for r in rows if r['phase']=='scaling']
    assert len(staged)==3 and all(not r['automatically_eligible'] for r in staged)
    budget=namespace['budget_layout']('THROUGHPUT16384',3_000_000)
    assert budget['rollout_updates_at_budget']==4 and budget['optimizer_updates_at_budget']==32000
    print(dict(staged_scaling=True,normal_finalists=3,no_auto_large=True))


def main():
    with TemporaryDirectory() as temp:
        root=Path(temp)
        dirs=[root/'v2',root/'v3']
        for d in dirs:
            d.mkdir()
        a,b=[load(f'reproduction_C_inequality_retreat_auto_forward_fast_{suffix}_gpu.ipynb',d)
             for suffix,d in zip(('v2','v3'),dirs)]
        torch=b['torch']
        print(b['validate_forward']('cpu'),b['validate']('cpu'))
        v2=a['make_batch'](16,'cpu',a['TASK_MODE'],42)
        v3=b['make_batch'](16,'cpu',b['TASK_MODE'],42)
        for env in v2,v3:
            env.drive.time[:8]=env.c.duration-env.c.dt*.5
        g=torch.Generator().manual_seed(43)
        check=b['NamedComparison']('cpu',root)
        for _ in range(16):
            ctrl=torch.rand((16,4),generator=g)*2-1
            old=v2.step(ctrl,record_fault=True)
            new=v3.step(ctrl,record_fault=True)
            b['compare_physics_step'](check,v2,v3,old,new)
            for x,y in zip(old[:5],new[:5]):
                torch.testing.assert_close(x,y,atol=0,rtol=0)
            torch.testing.assert_close(v2.arm.velocity[:,[0,1,3]],v3.arm.independent_velocity(),
                                       atol=0,rtol=0)
        tf0,tool0,joints0=v2.arm.kin(v2.arm.full)
        tf1,tool1,joints1=v3.arm.kin(v3.arm.full)
        for x,y in ((tf0,tf1),(tool0,tool1),(joints0,joints1)):
            torch.testing.assert_close(x,y,atol=0,rtol=0)
        print(dict(bitwise_eager_transitions=256,visual_fk_frames_match=True))
        test_selection(b,root)


if __name__=='__main__':
    main()
