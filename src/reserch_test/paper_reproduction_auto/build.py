"""Embed an automatic-gripper variant of the preserved C-IR implementation."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f'Expected exactly one occurrence of {old!r}')
    return source.replace(old, new, 1)


def build():
    path = ROOT.parent/'reproduction_C_inequality_retreat_gpu.ipynb'
    notebook = json.loads(path.read_text())
    cells = {c['id']: c for c in notebook['cells'] if 'id' in c}

    def read(name):
        return ''.join(cells[name]['source'])

    def write(name, source):
        cells[name]['source'] = source.splitlines(keepends=True)
        if cells[name]['cell_type'] == 'code':
            cells[name].update(execution_count=None, outputs=[])

    write('intro', '# C-IR-Auto｜正常進入による自動グリッパ\n\nCUDA短縮試験の通過後、新規方策から本学習を開始します。\n')
    write('settings', """TASK_MODE = 'C_IR_AUTO'
DEVICE = 'cuda:0'
TRAINING_PRESET = 'STANDARD'
SEED = 42
TOTAL_TIMESTEPS = 3_000_000
RUN_CPU_VALIDATION = False
RUN_CUDA_VALIDATION = True
RUN_STANDARD_CUDA_SMOKE = False
RUN_LONG_CUDA_COMPARISON = False
RUN_CUDA_PROFILE = False
RUN_BENCHMARK = False
RUN_STANDARD_BENCHMARK = False
RUN_PRESET_BENCHMARK = False
RUN_TRAINING = True
RESUME_TRAINING = False
CHECKPOINT_PATH = None
RUN_EVALUATION = True
GENERATE_VIDEOS = True
EXPORT_RESULTS = True
MODE = 'C'
""")

    env = read('environment')
    env = replace(env, "if mode not in ('C_I','C_IR'):", "if mode != 'C_IR_AUTO':")
    env = replace(env, 'spaces.Box(-1.,1.,(5,),np.float32)', 'spaces.Box(-1.,1.,(4,),np.float32)')
    env = replace(env, "(16 if mode=='C_IR' else 13,)", '(16,)')
    env = env.replace("self.mode=='C_IR'", "self.mode=='C_IR_AUTO'")
    env = replace(env, '        self.normal_grasp=z.bool()', '        self.normal_grasp=z.bool()\n        self.automatic_closure_count=z.long()')
    env = replace(env, "'departing','grasped','normal_grasp','phase'):", "'departing','grasped','normal_grasp','phase','automatic_closure_count'):")
    env = replace(env, """        closing=action[:,4]>0
        released=self.grasped&~closing&(self.reason==0)
        self.grasped=self.grasped&~released
""", """        closure_starts=torch.zeros_like(self.automatic_closure_count)
""")
    env = replace(env, '            can_pinch=move&~hit&~self.phase&~released',
                  '            can_pinch=move&~hit&~self.phase\n            was_entered=self.entry')
    env = replace(env, '            delta=c.opening*h/c.close_seconds', '''            # Start only after the shared swept front-entry audit accepts entry.
            # Leaving the cavity reopens the fingers at the existing rate.
            closing=self.entry
            started=can_pinch&~penetration&~overflow&~outside&closing&~was_entered
            closure_starts+=started.long()
            delta=c.opening*h/c.close_seconds''')
    env = replace(env, '((success,5),(released,4),(outside,3),(penetration,2),',
                  '((success,5),(outside,3),(penetration,2),')
    env = replace(env, """            # The reference applies an open command once per control step,
            # then processes all substeps before reporting hold loss.
            reason=torch.where((reason==4)&(k+1<math.ceil(c.dt/c.arm_dt)),0,reason)
""", '')
    env = replace(env, '        current=torch.where(released&(current==0),4,current)',
                  '        self.automatic_closure_count+=closure_starts')
    env = replace(env, '            collision_after_grasp=(current==1)&was_phase)',
                  '''            collision_after_grasp=(current==1)&was_phase,
            automatic_closure_starts=closure_starts,automatic_closure_count=self.automatic_closure_count)''')
    write('environment',env)

    workflow = read('ppo').replace("self.env.mode=='C_IR'", "self.env.mode=='C_IR_AUTO'").replace(
        "env.mode=='C_IR'", "env.mode=='C_IR_AUTO'")
    workflow = replace(workflow, 'torch.zeros(env.num_envs,5,device=env.device)',
                       'torch.zeros(env.num_envs,*env.action_space.shape,device=env.device)')
    workflow = replace(workflow, "'departing','grasped','normal_grasp','phase')",
                       "'departing','grasped','normal_grasp','phase','automatic_closure_count')")
    workflow = replace(workflow, '        self.index=0',
                       '        self.index=0\n        self.gripper_counts=torch.zeros(2,device=env.device,dtype=torch.long)')
    workflow = replace(workflow, "        reason=extras['reason']", """        reason=extras['reason']
        self.gripper_counts+=torch.stack((extras['automatic_closure_starts'].sum(),
                                          extras['new_normal_grasp'].sum()))""")
    workflow = replace(workflow, '        return dict(arm_attempts=attempted,',
                       '''        closure_count,grasp_count=self.gripper_counts.cpu().tolist()
        return dict(automatic_closure_starts=closure_count,normal_grasp_starts=grasp_count,
            arm_attempts=attempted,''')
    workflow = replace(workflow, "'grasped','held','grasp_base','displacement','clearance','pick_speed')",
                       "'grasped','held','grasp_base','displacement','clearance','pick_speed','automatic_closure_starts')")
    workflow = replace(workflow, '    result=dict(episodes=records,grasp_count=len(grasps),success_count=success,',
                       '''    result=dict(episodes=records,grasp_count=len(grasps),success_count=success,
                automatic_closure_starts=sum(r['automatic_closure_count'] for r in records),''')
    # Stable approximate KL logging, with the original PPO loss.
    workflow = replace(workflow,'def loss(policy, obs, raw_action, old_logp, advantage, returns, clip):',
                       'def loss(policy, obs, raw_action, old_logp, advantage, returns, clip, *, return_log_ratio=False):')
    workflow = replace(workflow,'    ratio = (logp - old_logp).exp()',
                       '    log_ratio = logp - old_logp\n    ratio = log_ratio.exp()')
    workflow = replace(workflow,'    return policy_loss, value_loss, ratio, entropy',
                       '    result = (policy_loss, value_loss, ratio, entropy)\n    return (*result, log_ratio.detach()) if return_log_ratio else result')
    workflow = replace(workflow,'p,v,ratio,entropy=loss(self.policy,obs[idx],actions[idx],old[idx],adv[idx],ret[idx],cfg.clip)',
                       'p,v,ratio,entropy,log_ratio=loss(self.policy,obs[idx],actions[idx],old[idx],adv[idx],ret[idx],cfg.clip,return_log_ratio=True)')
    workflow = replace(workflow,'                    kl=(ratio-1-ratio.log()).mean()',
                       '                    log_ratio64=log_ratio.double()\n                    kl=(torch.expm1(log_ratio64)-log_ratio64).mean()')
    write('ppo',workflow)
    write('validation',(ROOT/'validate.py').read_text())
    prepare=read('prepare')
    prepare=replace(prepare,"        report['cpu_cuda_comparison']=compare_devices(DEVICE)\n",'')
    write('prepare', prepare)
    run=read('run')
    run=run[run.index('trainer=None'):]
    write('run',run)
    notebook['cells']=[c for c in notebook['cells'] if c.get('id')!='standard-smoke']
    (ROOT.parent/'reproduction_C_inequality_retreat_auto_gpu.ipynb').write_text(
        json.dumps(notebook,ensure_ascii=False)+'\n')


if __name__=='__main__':
    build()
