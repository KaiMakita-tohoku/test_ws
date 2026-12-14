"""Validate the fixed v25 comparison envelope before starting a GPU run."""
import numpy as np
import torch
from runner25 import CONDITIONS,ROOT,SEEDS,POINTS,SETTINGS,load,read,setup,write

def preflight(device,conditions,n,steps,budget,seed,seeds,points):
    device=torch.device(device)
    if device.type!='cuda' or not torch.cuda.is_available():
        raise RuntimeError('v25 comparison requires CUDA')
    if (tuple(conditions),n,steps,budget,seed,list(seeds),list(points)) != (
            tuple(CONDITIONS),64,64,65536,42,list(SEEDS),list(POINTS)):
        raise ValueError('Notebook parameters differ from the approved v25 comparison envelope')
    done=read(ROOT/'results/regression_tests.json')
    required=('baseline_physics_equal','all_four_initial_core_equal','critic_equal',
              'actor_mean_std_and_draw_equal','added_inputs_trainable','live_extra_columns_updated')
    if not all(done.get(name) for name in required):
        raise RuntimeError('Required v25 CPU validation records are missing')
    selected=read(ROOT/'configs/selected_observation.json')
    expected={'V25-A':147,'V25-B':169,'V25-C':175,'V25-D':197}
    if (selected['static'],selected['dynamic'],selected['conditions'])!=('P1','P0: O2+O3',expected):
        raise ValueError('Selected observation settings do not match v25')
    _,cfg,r,s,_=load()
    before=None
    base=None
    result={}
    for condition in conditions:
        cfg_cpu=read(ROOT/'cpu'/condition/'config.json')
        keys=('spec','weights','critic','normalizer','surgery','lr','gamma','gae_lambda','epochs','batch_size','sde_frequency','mixing','duration')
        if any(cfg_cpu[k]!=SETTINGS[k] for k in keys) or list(CONDITIONS[condition])!=cfg_cpu['features']:
            raise ValueError(f'{condition} differs from its CPU configuration')
        model,env=setup(condition,cfg,r,s,n,str(device),seed,steps)
        try:
            assert env.observation_space.shape==(expected[condition],)
            assert not model.policy.optimizer.state and not model.policy.critic_optimizer.state
            state=model.policy.state_dict()
            if base is None: base={k:v.detach().clone() for k,v in state.items()}
            for k,value in state.items():
                if base[k].shape!=value.shape:
                    torch.testing.assert_close(base[k],value[:,:147],rtol=0,atol=0)
                    assert torch.count_nonzero(value[:,147:]).item()==0
                else: torch.testing.assert_close(base[k],value,rtol=0,atol=0)
            with torch.no_grad():
                obs=env.reset()
                torch.manual_seed(seed+25000)
                model.policy.reset_noise(n)
                tensor=model.policy.obs_to_tensor(obs)[0]
                dist=model.policy.get_distribution(tensor)
                output=[dist.distribution.mean,dist.distribution.stddev,dist.sample(),
                        model.policy.component_values(tensor)]
                if before is None: before=[v.clone() for v in output]
                for old,new in zip(before,output):
                    torch.testing.assert_close(old,new,rtol=1e-5,atol=1e-6)
            result[condition]=dict(dim=expected[condition],fresh_optimizers=True,common_initial_output=True)
        finally:
            env.close()
    write(ROOT/'results/gpu_preflight.json',dict(device=str(device),conditions=result))
    return result
