"""Audit selected deterministic saved evaluations without a graph or optimizer."""
import json
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
RUN=HERE.parent/'paper_reproduction_inequality_runs'/'C_IR_AUTO_FORWARD_THROUGHPUT_20261216_213922_596982'
load=runpy.run_path(str(HERE.parent/'paper_reproduction_forward'/'test_cpu.py'))['load']


def main():
    with TemporaryDirectory() as folder:
        ns=load('reproduction_C_inequality_retreat_auto_forward_fast_v3_2_gpu.ipynb',Path(folder))
        torch=ns['torch']
        states=torch.load(RUN/'final.pt',map_location='cpu',weights_only=True)
        env=ns['make_batch'](1,'cpu',ns['TASK_MODE'],42)
        policy=ns['policy_for'](env,ns['standard_ppo'](),'cpu')
        policy.load_state_dict(states['model'])
        policy.set_training_mode(False)
        recorded={row['seed']:row for row in json.loads((RUN/'evaluation_det.json').read_text())['episodes']}
        result=[]
        with torch.no_grad():
            for seed in (31000,31002,31008):
                obs=env.reset(seed=seed)
                for _ in range(151):
                    action,_,_=policy(obs,deterministic=True)
                    obs,_,term,trunc,_,info=env.step(action)
                    if bool((term|trunc)[0]):
                        break
                ref=recorded[seed]
                new=dict(reason=int(info['reason'][0]),grasped=bool(info['grasped'][0]),
                         episode_steps=int(info['episode_steps'][0]),pick_speed=float(info['pick_speed'][0]))
                # CPU and CUDA generate different reset proposals for the same
                # seed. This is an independent smoke test, not paired replay.
                result.append(dict(seed=seed,cpu=new,cuda_saved={key:ref[key] for key in new}))
        print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
