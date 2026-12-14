from pathlib import Path
import json,sys,time
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'reward_redesign_v27'))
from runner27 import build as build_reference, PROFILES, v25, Capture23, environment, Settings, metrics
from diagnostics26 import aggregate
from adapter29 import install

OUT=HERE/'results'
MODES=('A','B','C','D')
SCALE=(.27,.27,.9)


def save(name,data):
    p=OUT/name
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    return data


def build(mode,n,device='cpu',training=False,scale=SCALE,prediction='next'):
    model,env,cfg=build_reference(PROFILES['E0'],n,'reference',device,training)
    return model,install(env,mode,scale,prediction),cfg


class Capture(Capture23):
    def _on_step(self):
        result=super()._on_step()
        row=self.rows[-1]
        info=self.locals['infos']
        row['fallback']=[bool(i['reference_diagnostics'].get('continuing_safe_plan',False)) for i in info]
        row['ik_saturation']=[get_flag(i,'speed_saturated') for i in info]
        if 'ee29' in info[0]:
            for key in ('command','world_command','relative_command','base_compensation','estimated_base_velocity','actual_world','error'):
                row['ee29_'+key]=[i['ee29'][key] for i in info]
        return result


def get_flag(info,key):
    return bool(info.get('action_adapter',{}).get(key,False))


def train(mode,tag='cpu',device='cpu',budget=4096):
    if tag=='gpu' and (not device.startswith('cuda') or not torch.cuda.is_available()):
        raise RuntimeError('GPU comparison requires CUDA')
    from runner23 import actor_hash
    model,env,cfg=build(mode,64,device,True)
    env.seed(42)
    folder=OUT/tag/mode
    folder.mkdir(parents=True,exist_ok=False)
    cb=Capture()
    init=actor_hash(model.policy)
    model.action_mode_v29=mode
    model.action_scale_v29=list(SCALE)
    try:
        v25.atomic_save(model,folder)
        for t in range(4096,budget+1,4096):
            print(mode,t,flush=True)
            begin=time.perf_counter()
            model.learn(4096,reset_num_timesteps=False,callback=cb)
            elapsed=time.perf_counter()-begin
            d=cb.data
            v25.atomic_save(model,folder)
            np.savez_compressed(folder/f'rollout_{t}.npz',**{k:v for k,v in d.items() if isinstance(v,np.ndarray)})
            report=dict(mode=mode,timesteps=t,seed=42,actor_initial_hash=init,
                        seconds=elapsed,throughput=4096/elapsed,c2_seconds=env.profile.get('cpu_arm_s'),
                        fallback=float(d['fallback'].mean()),saturation=float(d['ik_saturation'].mean()),
                        actor_update=d['ppo']['actor_update_norm'],critic_update=d['ppo']['critic_update_norm'],
                        popart=d['ppo']['critic_fit']['popart_updates'],pcgrad=d['ppo']['surgery'],
                        clipping=float((np.abs(d['actions'])>1).mean()))
            save(f'{tag}/{mode}/summary_{t}.json',report)
        return report
    finally:
        env.close()
