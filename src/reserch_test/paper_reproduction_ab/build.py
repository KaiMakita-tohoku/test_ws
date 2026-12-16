"""Generate standalone A-I/B-I notebooks from preserved sources."""
import ast
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
INEQUALITY=ROOT.parent/'paper_reproduction_inequality'
BASE=ROOT.parent/'reproduction_C_inequality_retreat_gpu.ipynb'


def src(cell):
    return ''.join(cell['source'])


def add(cells,kind,id,body):
    cell=dict(cell_type=kind,id=id,metadata={},source=body.splitlines(keepends=True))
    if kind=='code':
        cell.update(execution_count=None,outputs=[])
    cells.append(cell)


def replace(text,old,new):
    if text.count(old)!=1:
        raise ValueError(f'Unexpected shared source occurrence count: {old!r}')
    return text.replace(old,new,1)


def environment():
    s=(INEQUALITY/'environment.py').read_text()
    s=replace(s,'        pose=self.initial_pose+self.pose_jitter*noise[...,:3]',
              '        centre,jitter=self.reset_distribution()\n        pose=centre+jitter*noise[...,:3]')
    s=replace(s,'        return self.observe()','        self.reset_task(mask)\n        return self.observe()')
    s=replace(s,'        closing=action[:,4]>0','        closing=action[:,5]>0')
    s=replace(s,'        self.grasped=self.grasped&~released','''        context=self.task_begin(action,was_phase,released)
        self.grasped=self.grasped&~released''')
    s=replace(s,'        target=self.arm.target(action)\n        speed,total=self.drive.begin_control(action)',
              '        target=self.arm_target(action)\n        speed,total=self.drive.begin_control(self.drive_command(action))')
    s=replace(s,'            h=(total-k*c.arm_dt).clamp(0.,c.arm_dt)','''            h=(total-k*c.arm_dt).clamp(0.,c.arm_dt)''')
    s=replace(s,'            width=2*outline[...,1].abs().amax(-1)','''            sensor=boxes(torch.stack((torch.full_like(self.opening,-c.detector_length/2),-self.opening/2),-1),
                         torch.stack((torch.full_like(self.opening,c.detector_length/2),self.opening/2),-1))
            self.detected=torch.where(can_pinch,polygons_overlap(outline,sensor),self.detected)
            width=2*outline[...,1].abs().amax(-1)''')
    i=s.index("            if self.mode=='C_IR':")
    j=s.index('            current=torch.where(alive,reason,current)',i)
    s=s[:i]+'''            reason=torch.where(timeout,6,0)
            for flag,code in ((outside,3),(penetration,2),(hit,1),(overflow,8),(bad,7)):
                reason=torch.where(flag,code,reason)
'''+s[j:]
    i=s.index("        if self.mode=='C_I':",s.index('    def step'))
    j=s.index('        reward=components.sum(-1)',i)
    s=s[:i]+'''        current,components=self.task_finish(action,was_phase,context,current)
        term=(current!=0)&(current!=6)
        trunc=current==6
        unsafe=(current>=1)&(current<=3)
        displacement=(self.drive.pose[:,:2]-self.grasp_base[:,:2]).norm(dim=-1)
        clearance=self.clearance()
'''+s[j:]
    s=replace(s,"            collision_after_grasp=(current==1)&was_phase)",'''            collision_after_grasp=(current==1)&was_phase,
            stage=self.stage, stage_seen=self.stage_seen, min_distance=self.min_distance,
            pickup=self.phase, hold_seconds=self.hold, guide=self.guide,
            guide_distance=self.guide_distance, guide_angle_error=self.guide_angle_error,
            min_guide_distance=self.guide_pose_error_min if self.paper=='B' else torch.zeros_like(self.hold))''')
    return s


def workflow(mode,config):
    s=(INEQUALITY/'workflow.py').read_text()
    s=replace(s,"'departing','grasped','normal_grasp','phase')",
              """'departing','grasped','normal_grasp','phase','stage','hold','released','detected',
            'previous','history','stage_seen','min_distance','guide','guide_distance',
            'guide_angle_error','guide_pose_error_min')""")
    s=replace(s,"                    rollout_settings=rollout_settings(trainer)),tmp)",
              """                    rollout_settings=rollout_settings(trainer),curriculum=env.curriculum,
                    curriculum_window=env.curriculum_window),tmp)""")
    s=replace(s,"    env.generator.set_state(data['generator'])",
              """    env.generator.set_state(data['generator'])
    env.curriculum.copy_(data['curriculum'])
    env.curriculum_window.copy_(data['curriculum_window'])""")
    s=replace(s,'self.fault_action=torch.zeros(env.num_envs,5,device=env.device)',
              'self.fault_action=torch.zeros(env.num_envs,*self.action_space.shape,device=env.device)')
    s=replace(s,'        self.index=0','''        self.index=0
        self.phase_counts=torch.zeros(6,device=env.device,dtype=torch.long)
        self.paper_sums=torch.zeros(7,device=env.device,dtype=torch.float64)''')
    s=replace(s,"        reason=extras['reason']","""        reason=extras['reason']
        self.phase_counts+=(extras['stage_seen']&done[:,None]).sum(0)
        self.paper_sums+=torch.stack(((extras['pickup']&done).sum(),
            (extras['min_distance']*done).sum(),(extras['hold_seconds']*done).sum(),
            (extras['guide_distance']*done).sum(),(extras['guide_angle_error']*done).sum(),
            (extras['min_guide_distance']*done).sum(),(extras['grasped']&done).sum()))""")
    s=replace(s,'        return dict(arm_attempts=attempted,','''        done=sum(stats[1:10])
        paper=self.paper_sums.cpu().tolist()
        return dict(curriculum_level=float(self.env.curriculum),
            normal_grasp_rate=paper[6]/done if done else None,
            task_success_rate=stats[5]/done if done else None,
            phase_reach_counts=self.phase_counts.cpu().tolist(),
            phase_reach_rates=(self.phase_counts.cpu()/done).tolist() if done else None,
            mean_min_distance=paper[1]/done if done else None,
            mean_hold_seconds=paper[2]/done if done else None,
            mean_guide_distance=paper[3]/done if done and self.env.paper=='B' else None,
            mean_guide_angle_error=paper[4]/done if done and self.env.paper=='B' else None,
            mean_min_guide_distance=paper[5]/done if done and self.env.paper=='B' else None,
            arm_attempts=attempted,''')
    start=s.index('TRAINING_PRESETS =')
    end=s.index('def preset_settings',start)
    s=s[:start]+f"TRAINING_PRESETS = {{'STANDARD': ({config['N_ENVS']},64)}}\n\n\n"+s[end:]
    start=s.index('def standard_ppo():')
    end=s.index('def sync(',start)
    s=s[:start]+f"""def standard_ppo():
    return Config(steps=64,batch=64,epochs=10,lr=.0003,gamma=.99,clip=.2,
                  network={config['NETWORK']!r},mode={mode!r},gae=.95)


"""+s[end:]
    # Keep A's curriculum at rollout end, using pickup and successful
    # placement/retreat as in the source. B never uses it.
    s=replace(s,'            metrics=trainer.update(storage,adv,ret).detach().cpu().tolist()', '''            if env.paper=='A':
                env.curriculum_window+=torch.stack((trainer.env.stats[1:10].sum(),
                    trainer.env.paper_sums[0],trainer.env.stats[5]))
                if trainer.rollouts%50==0:
                    count,pickup,success=env.curriculum_window.unbind()
                    advance=(count>=20)&(pickup>=.9*count)&(success>=.85*count)
                    env.curriculum.copy_((env.curriculum+.01*advance).clamp_max(1.))
                    env.curriculum_window.zero_()
            metrics=trainer.update(storage,adv,ret).detach().cpu().tolist()''')
    s=replace(s,'p,v,ratio,entropy=loss(self.policy,obs[idx],actions[idx],old[idx],adv[idx],ret[idx],cfg.clip)',
              'p,v,ratio,entropy,log_ratio=loss(self.policy,obs[idx],actions[idx],old[idx],adv[idx],ret[idx],cfg.clip,return_log_ratio=True)')
    s=replace(s,'                    kl=(ratio-1-ratio.log()).mean()',
              '''                    # A finite log ratio can exponentiate to zero in float32.
                    log_ratio64=log_ratio.double()
                    kl=(torch.expm1(log_ratio64)-log_ratio64).mean()''')
    s=replace(s,"    records=[]\n    witnesses={}","    env.curriculum.fill_(1.)\n    records=[]\n    witnesses={}")
    s=replace(s,"'grasped','held','grasp_base','displacement','clearance','pick_speed')",
              "'grasped','held','grasp_base','displacement','clearance','pick_speed','stage')")
    return s


def build(mode,name):
    base=json.loads(BASE.read_text())
    original=json.loads((ROOT.parent/f'reproduction_{mode}_{name}_batch.ipynb').read_text())
    config={n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse(src(original['cells'][1])).body}
    c={x['id']:src(x) for x in base['cells']}
    reference=c['reference']
    ab=src(original['cells'][5]).split('# CPU smoke test')[0]
    reference=reference[:reference.index('from pathlib import Path\nfrom datetime import datetime')]+ab
    setup=c['setup']
    setup=replace(setup,'return BatchedMobileManipEnv(n,device,cfg,ArmKinematics(ARM_MODEL_DATA).to(device),',
                          'return BatchedPaperAB(n,device,cfg,ArmKinematics(ARM_MODEL_DATA).to(device),')
    # B retains its exact 15 Hz clock. Four uniform ticks keep previously
    # checked braking sequences on their original time grid.
    if mode=='B':
        setup=replace(setup,'BatchedPaperAB(n,device,cfg,','BatchedPaperAB(n,device,replace(cfg,arm_dt=cfg.dt/4),')
    setup=setup.replace('held={row.get(\'held\', row[\'grasped\'])}',"held={row.get('held', row['grasped'])} stage={row.get('stage',0)}")
    learning=(INEQUALITY.parent/'paper_reproduction_gpu'/'learning.py').read_text()
    # The source callback architecture is kept in the shared run loop; the
    # original generic Trainer's A-only episode-list curriculum is unused.
    learning=replace(learning,
        'def loss(policy, obs, raw_action, old_logp, advantage, returns, clip):',
        'def loss(policy, obs, raw_action, old_logp, advantage, returns, clip, *, return_log_ratio=False):')
    learning=replace(learning,'    ratio = (logp - old_logp).exp()',
                     '    log_ratio = logp - old_logp\n    ratio = log_ratio.exp()')
    learning=replace(learning,'    return policy_loss, value_loss, ratio, entropy',
                     '''    result = (policy_loss, value_loss, ratio, entropy)
    return (*result, log_ratio.detach()) if return_log_ratio else result''')
    i=learning.index("        if cfg.mode == 'A':")
    j=learning.index('        return storage',i)
    learning=learning[:i]+learning[j:]
    cells=[]
    add(cells,'markdown','intro',f'# {mode}-I — {name}\n\n本学習は CUDA 短縮試験の通過後に開始。')
    add(cells,'code','settings',f"""MODE = {mode!r}
TASK_MODE = {mode+'_I'!r}
DEVICE = 'cuda:0'
TRAINING_PRESET = 'STANDARD'
TOTAL_TIMESTEPS = 3_000_000
SEED = 42
RUN_CPU_VALIDATION = False
RUN_CUDA_VALIDATION = True
RUN_TRAINING = True
RESUME_TRAINING = False
CHECKPOINT_PATH = None
RUN_EVALUATION = True
GENERATE_VIDEOS = True
EXPORT_RESULTS = True
""")
    add(cells,'code','reference',reference)
    add(cells,'code','physics',c['physics'])
    add(cells,'code','environment','\n'.join((INEQUALITY/'arm.py').read_text() if x=='arm' else
            (INEQUALITY/'fingers.py').read_text() if x=='fingers' else environment() if x=='shared' else
            (ROOT/'tasks.py').read_text() for x in ('arm','fingers','shared','tasks')))
    add(cells,'code','ppo',learning+'\n'+workflow(mode,config))
    add(cells,'code','setup',setup)
    add(cells,'code','validate',(ROOT/'validate.py').read_text())
    add(cells,'code','run',(ROOT/'run.py').read_text())
    nb=dict(nbformat=4,nbformat_minor=5,metadata=original['metadata'],cells=cells)
    (ROOT.parent/f'reproduction_{mode}_{name}_inequality_gpu.ipynb').write_text(json.dumps(nb,ensure_ascii=False)+'\n')


if __name__=='__main__':
    import sys
    for mode,name in (('A','jung'),('B','fastgrasp')):
        if len(sys.argv)==1 or mode==sys.argv[1]:
            build(mode,name)
