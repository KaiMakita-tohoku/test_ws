"""Physical regression and independent historical seeds."""
from collections import Counter
from time import perf_counter

import numpy as np
import torch

from adapter30 import DEFAULT, build, build29, select
from diagnostic30 import OUT, MODES, save, replay, v25
from diagnostics29 import start, fallback


def regression():
    from notebook_workflow import regression as legacy
    same={}
    for mode,prev in [('A','A'),('B','D')]:
        _,a,_=build(mode,2)
        _,b,_=build29(prev,2)
        try:
            np.testing.assert_array_equal(start(a,[95200,95201]),start(b,[95200,95201]))
            rng=np.random.default_rng(42)
            for i in range(6):
                action=rng.uniform(-1,1,(2,5)).astype(np.float32)
                x,y=a.step(action),b.step(action)
                for ix in range(3):
                    np.testing.assert_array_equal(x[ix],y[ix])
                torch.testing.assert_close(a.q,b.q,atol=0,rtol=0)
                torch.testing.assert_close(a.pose,b.pose,atol=0,rtol=0)
                assert [r['reward_components'] for r in x[3]]==[r['reward_components'] for r in y[3]]
            same[mode]=12
        finally:
            a.close()
            b.close()
    _,env,_=build('D',2)
    try:
        start(env,[95210]*2)
        env.object_xy[1]+=env.geometry.tensor([2.,2.])
        act=np.tile([.15,.2,.5,-.35,.22],(2,1)).astype(np.float32)
        _,_,_,info=env.step(act)
        x,y=[r['reference_diagnostics']['c2_v30'] for r in info]
        assert x['selected']==y['selected'] and x['accepted']>0
        assert info[0]['ee29']['relative_command']==info[1]['ee29']['relative_command']
        torch.testing.assert_close(env.pose[0],env.pose[1],rtol=0,atol=0)
        torch.testing.assert_close(env.q[0],env.q[1],rtol=0,atol=0)
        np.testing.assert_allclose(env.previous_action.numpy(),act,rtol=0,atol=0)
        arm=env.references[0].arm
        old_plan=arm.plan
        best,details=select(arm,env.geometry,np.zeros(3),False,np.zeros(3),env.c.dt)
        assert best is None and details['generated']==0 and arm.plan is old_plan
    finally:
        env.close()
    _,c,_=build('C',1)
    _,d,_=build('D',1)
    try:
        for e in (c,d):
            start(e,[95211])
        action=np.array([[-.1,.2,.3,.15,-.2]],np.float32)
        c_result=c.step(action)
        arm=d.references[0].arm
        old_plan=arm.plan
        arm.certify=lambda plan:(False,0)
        d_result=d.step(action)
        assert fallback(d_result[3][0]) and arm.plan is old_plan
        torch.testing.assert_close(c.velocity,d.velocity,rtol=0,atol=0)
        torch.testing.assert_close(c.pose,d.pose,rtol=0,atol=0)
        assert c_result[3][0]['ee29']['relative_command']==d_result[3][0]['ee29']['relative_command']
    finally:
        c.close()
        d.close()
    return save('regression_results.json',dict(legacy_passed=legacy(OUT),exact_control_steps_times_lanes=same,
                unchanged_base=True,object_independence=True,winning_candidate_certified=True,
                fallback_keeps_plan=True,unchanged_observation_action_slots=True,
                ppo_checkpoint_and_ratio='not rerun in v30 unless the physical gate opens'))


def independent():
    v25.load()
    out={}
    for seed in (90007,90010,90002,90015):
        rows,_,_=replay('A','R0',seed=seed)
        out[str(seed)]=dict(steps=len(rows),entry=any(r['entry'] for r in rows),grasp=any(r['grasp'] for r in rows),
                            success=rows[-1]['success'],reason=rows[-1]['reason'])
    return save('independent_witnesses.json',out)


def benchmark():
    result={}
    for mode in MODES:
        runs=[]
        _,env,cfg=build(mode,4)
        try:
            rng=np.random.default_rng(55)
            actions=rng.uniform(-.7,.7,(12,4,5)).astype(np.float32)
            for repeat in range(4):
                start(env,[95300,95301,95302,95303])
                start_time=perf_counter()
                planner=Counter()
                count=0
                for act in actions:
                    _,_,_,info=env.step(act)
                    for row in info:
                        for k,x in row['reference_diagnostics'].get('c2_v30',{}).items():
                            if k.endswith('_s'):
                                planner[k]+=x
                        planner['ik_batch_s']+=row.get('action_adapter',{}).get('solver_wall_s',0.)/env.n
                        count+=fallback(row)
                elapsed=perf_counter()-start_time
                if repeat:
                    runs.append(dict(seconds=elapsed,transitions_per_second=48/elapsed,
                                     fallback_rate=count/48,component_seconds=dict(planner)))
        finally:
            env.close()
        result[mode]=runs
    return save('performance_benchmark.json',dict(runs=result,scope='4 lanes x 12 ticks, warmup excluded, 3 CPU repetitions; PPO not run. Concurrent diagnostics may affect timings.'))


def confirm_independent():
    from diagnostic30 import replay_summary, write_csv
    v25.load()
    rows=[]
    for seed in (90007,90002,90015):
        ref,_,_=replay('A','R0',seed=seed)
        for mode in 'BCD':
            x,_,_=replay(mode,'R1',ref,seed=seed)
            rows.append(dict(seed=seed,**replay_summary(mode,'R1',x,ref)))
    write_csv('independent_reconstruction.csv',rows)
    return rows


def integration_checks():
    """Check policy serialization and raw-action likelihood without running PPO."""
    import tempfile
    from pathlib import Path
    from adapter30 import compensation
    import json
    from runner23 import StablePPO, actor_hash
    model,env,cfg=build('D',2)
    try:
        obs=start(env,[95220,95221])
        g=env.geometry
        tool=g.fk(env.q)[0]
        pose=env.pose.clone()
        vel=g.tensor([[.4,.6],[.5,-.7]])
        eps=1e-6
        next_pose=g.predict(pose,vel,eps)
        wf=lambda p:g.rotate(tool[:,:2],p[:,2])+p[:,:2]
        finite=g.rotate((wf(next_pose)-wf(pose))/eps,-pose[:,2])
        error=float((finite-compensation(g,tool,vel)[:,:2]).abs().max())
        assert error<2e-6
        with torch.no_grad():
            t=model.policy.obs_to_tensor(obs)[0]
            torch.manual_seed(42)
            model.policy.reset_noise(2)
            d=model.policy.get_distribution(t)
            raw=d.get_actions()
            a=d.log_prob(raw)
            clipped=d.log_prob(raw.clamp(-1,1))
        model.c2_mode_v30='D'
        with tempfile.TemporaryDirectory() as directory:
            file=Path(directory)/'checkpoint.zip'
            model.save(file)
            restored=StablePPO.load(file,env=env,device='cpu')
            assert restored.c2_mode_v30=='D' and actor_hash(model.policy)==actor_hash(restored.policy)
            with torch.no_grad():
                b=restored.policy.get_distribution(t).log_prob(raw)
        assert torch.equal(a,b) and torch.isfinite(a).all()
        d=json.loads((OUT/'regression_results.json').read_text())
        d.update(policy_checkpoint=True,raw_likelihood_finite=True,likelihood_roundtrip_max_error=float((a-b).abs().max()),
                 likelihood_ratio_max_deviation=float((torch.exp(a-b)-1).abs().max()),
                 clipped_action_likelihood_difference=float((a-clipped).abs().max()),wheel_offset_kinematic_max_error=error,
                 ppo_checkpoint_and_ratio='serialization and initial likelihood only; no PPO training')
        return save('regression_results.json',d)
    finally:
        env.close()
