"""CPU regression of the unchanged task, and reset-tape/checkpoint parity."""
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
load=runpy.run_path(str(HERE.parent/'paper_reproduction_forward'/'test_cpu.py'))['load']


def main():
    with TemporaryDirectory() as folder:
        root=Path(folder)
        for name in ('v3','v3_1'):
            (root/name).mkdir()
        old,new=[load(f'reproduction_C_inequality_retreat_auto_forward_fast_{name}_gpu.ipynb',root/name)
                 for name in ('v3','v3_1')]
        torch=new['torch']
        print(new['validate_forward']('cpu'),new['validate']('cpu'))
        a,b=[ns['make_batch'](16,'cpu',ns['TASK_MODE'],42) for ns in (old,new)]
        for env in a,b:
            env.drive.time[:8]=env.c.duration-env.c.dt*.5
        g=torch.Generator().manual_seed(44)
        for _ in range(16):
            action=torch.rand((16,4),generator=g)*2-1
            expected=a.step(action,record_fault=True)
            # Replay consumes this same draw outside capture and uses the static tensor inside.
            b.rollout_reset_noise=torch.rand((16,32,6),dtype=torch.float64,generator=b.generator)*2-1
            actual=b.step(action,record_fault=True)
            b.rollout_reset_noise=None
            for x,y in zip(expected[:5],actual[:5]):
                torch.testing.assert_close(x,y,atol=0,rtol=0)
            for key in ('reset_failed','reason','new_normal_grasp','joints','arm_counts'):
                torch.testing.assert_close(expected[-1][key],actual[-1][key],atol=0,rtol=0)
            torch.testing.assert_close(a.generator.get_state(),b.generator.get_state())
        original=new['preset_settings']
        new['preset_settings']=lambda _: (2,new['standard_ppo']())
        try:
            smoke=new['training_layout_smoke'](dict(DEVICE='cpu',SELECTED_BACKEND='EAGER',
                TRAINING_PRESET='STANDARD',TASK_MODE=new['TASK_MODE'],SEED=42,VALIDATION_LOG_DIR=root))
            assert smoke['transitions']==8 and smoke['finite']
        finally:
            new['preset_settings']=original
        print(dict(bitwise_transitions=256,reset_rng_matches=True))


if __name__=='__main__':
    main()
