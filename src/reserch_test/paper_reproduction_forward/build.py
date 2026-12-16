"""Build the standalone forward-only notebook from the preserved Auto notebook."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'reproduction_C_inequality_retreat_auto_gpu.ipynb'
TARGET=HERE.parent/'reproduction_C_inequality_retreat_auto_forward_gpu.ipynb'


def build():
    notebook=json.loads(SOURCE.read_text())
    cells=notebook['cells']
    def get(i): return ''.join(cells[i]['source'])
    def put(i,s):
        cells[i]['source']=s.splitlines(keepends=True)
    put(0,'# C-IR-Auto｜後退禁止とGPU高速化\n\nCUDA検証後に選択構成で新規学習します。最初の測定にはコンパイル・グラフ準備が含まれます。\n')
    put(1,get(1).replace('C_IR_AUTO','C_IR_AUTO_FORWARD').replace("'STANDARD'","'AUTO_FAST'")+
        "\nBACKEND = 'AUTO'\nRUN_SHORT_BENCHMARK = True\nRUN_DETAILED_PROFILE = False\n")
    env=get(4).replace('C_IR_AUTO','C_IR_AUTO_FORWARD')
    env=env.replace('self.drive=BatchedDrive(', 'self.drive=ForwardDrive(')
    env=env.replace('        arm_counts=torch.zeros', '''        min_speed=torch.full_like(self.drive.time, float('inf'))
        negative_speed_substeps=torch.zeros_like(self.episode_steps)
        arm_counts=torch.zeros''')
    env=env.replace('        for k in range(math.ceil(c.dt/c.arm_dt)):', '''        _,ee,old_yaw,_=self.kinematics()
        for k in range(math.ceil(c.dt/c.arm_dt)):''')
    env=env.replace('            _,_,old_yaw,old=self.kinematics()', '            old=rotate(-old_yaw,self.object_pose[:,:2]-ee)')
    env=env.replace('            hit=parts.any(-1)', '''            actual=self.drive.velocity[:,0]
            min_speed=torch.where(move,torch.minimum(min_speed,actual),min_speed)
            negative_speed_substeps+=(move&(actual<0)).long()
            hit=parts.any(-1)''')
    env=env.replace('            relative_yaw=self.object_pose[:,2]-yaw', '            old_yaw=yaw\n            relative_yaw=self.object_pose[:,2]-yaw')
    env=env.replace('            base=self.drive.pose,ee=self.kinematics()[1],joints=self.arm.full,', '            base=self.drive.pose,ee=ee,joints=self.arm.full,')
    env=env.replace('            new_normal_grasp=new_normal,', '''            min_speed=torch.where(min_speed.isfinite(),min_speed,self.drive.velocity[:,0]),
            negative_speed_substeps=negative_speed_substeps,new_normal_grasp=new_normal,''')
    put(4,env+'\n'+(HERE/'backend.py').read_text())
    ppo=get(5).replace('C_IR_AUTO','C_IR_AUTO_FORWARD')
    ppo=ppo.replace("    'FAST128': (128,100),","    'FAST': (256,50),\n    'THROUGHPUT': (1024,50),")
    ppo=ppo.replace('return lanes,replace(standard_ppo(),steps=steps)',
                    'return lanes,replace(standard_ppo(),steps=steps,batch=1024 if name=="THROUGHPUT" else 200)')
    ppo=ppo.replace("matching=next((name for name,shape in TRAINING_PRESETS.items() if shape==(n,steps)),None)",
                    "matching=next((name for name,shape in TRAINING_PRESETS.items() if shape==(n,steps)),None)")
    ppo=ppo.replace('storage = {key: torch.empty(shape, device=device) for key, shape in shapes.items()}\n        for key in (\'terminated\', \'truncated\'):\n            storage[key] = torch.empty((t,n), device=device, dtype=torch.bool)', '''if not hasattr(self,'rollout_storage'):
            self.rollout_storage={key: torch.empty(shape,device=device) for key,shape in shapes.items()}
            for key in ('terminated','truncated'):
                self.rollout_storage[key]=torch.empty((t,n),device=device,dtype=torch.bool)
        storage=self.rollout_storage''')
    ppo=ppo.replace("        advantage, returns = gae(", """        if getattr(env.env,'execution_backend','EAGER')=='FUSED':
            advantage,returns=triton_gae(storage,cfg.gamma,cfg.gae)
        else:
            advantage, returns = gae(""")
    ppo=ppo.replace('    trainer=LoggedTrainer(PPOEnvironment(env),ppo_config,device,ctx[\'SEED\'])','''    trainer=LoggedTrainer(PPOEnvironment(env),ppo_config,device,ctx['SEED'])
    backend=ctx.get('SELECTED_BACKEND','EAGER')''')
    ppo=ppo.replace('    next_save=((trainer.steps//100000)+1)*100000','    enable_backend(env,backend)\n    next_save=((trainer.steps//100000)+1)*100000',1)
    ppo=ppo.replace('    device_metadata.update(layout)','    device_metadata.update(layout,backend=backend)')
    ppo=ppo.replace('    with (out/\'learning.jsonl\').open', '    wall_start=perf_counter()\n    with (out/\'learning.jsonl\').open')
    ppo=ppo.replace('            row.update(layout,ppo_updates=', '            row.update(layout,backend=backend,update_seconds=update_seconds,wall_seconds=perf_counter()-wall_start,ppo_updates=')
    ppo=ppo.replace('            metrics=trainer.update(storage,adv,ret).detach().cpu().tolist()', '            update_start=perf_counter()\n            metrics=trainer.update(storage,adv,ret).detach().cpu().tolist()\n            update_seconds=perf_counter()-update_start')
    ppo=ppo.replace('        self.index=0','''        self.index=0
        self.minimum_speed=env.drive.time.new_full((),float('inf'))
        self.negative_speed_substeps=torch.zeros((),device=env.device,dtype=torch.long)''')
    ppo=ppo.replace("        reason=extras['reason']", """        reason=extras['reason']
        self.minimum_speed=torch.minimum(self.minimum_speed,extras['min_speed'].amin())
        self.negative_speed_substeps+=extras['negative_speed_substeps'].sum()""",1)
    ppo=ppo.replace("        first=(code!=0)", "        code=torch.where(extras['negative_speed_substeps']>0,10,code)\n        first=(code!=0)")
    ppo=ppo.replace('return dict(automatic_closure_starts=closure_count,','return dict(minimum_speed_m_s=float(self.minimum_speed),negative_speed_substeps=int(self.negative_speed_substeps),automatic_closure_starts=closure_count,')
    ppo=ppo.replace('                if video:\n                    trace.append', '''                speed_history.append(info['velocity'][0].clone())
                min_speed=torch.minimum(min_speed,info['min_speed'][0])
                negatives+=info['negative_speed_substeps'][0]
                if video:
                    trace.append''')
    ppo=ppo.replace('            trace=[]','''            trace=[]
            speed_history=[]
            min_speed=torch.full((),float('inf'),device=env.device)
            negatives=torch.zeros((),dtype=torch.long,device=env.device)''')
    ppo=ppo.replace("            row.update(seed=seed,deterministic=not stochastic)",'''            speeds=torch.stack(speed_history).cpu().tolist()
            grasp_index=round(row['pick_time']/env.c.dt)-1
            delta=None
            if row['grasped'] and 0<=grasp_index<len(speeds)-1:
                delta=row['pick_speed']-speeds[grasp_index+1][0]
            row.update(seed=seed,deterministic=not stochastic,velocity_history=speeds,
                       minimum_speed_m_s=float(min_speed),negative_speed_substeps=int(negatives),
                       grasp_to_next_control_speed_reduction_m_s=delta)''')
    start=ppo.index('                p,v,ratio,entropy,log_ratio=loss(',ppo.index('class LoggedTrainer'))
    end=ppo.index('        variance=ret.var',start)
    ppo=ppo[:start]+"""                sums+=optimizer_minibatch(self,(obs[idx],actions[idx],old[idx],adv[idx],ret[idx]))
"""+ppo[end:]
    ppo=ppo.replace('    enable_backend(env,backend)\n    next_save','    enable_backend(env,backend)\n    enable_optimizer(trainer,backend)\n    next_save')
    ppo=ppo.replace("settings=vars(trainer.config),mode=env.mode,lanes=env.num_envs,",
                    "settings=vars(trainer.config),mode=env.mode,lanes=env.num_envs,backend=getattr(env,'execution_backend','EAGER'),")
    ppo=ppo.replace('torch.zeros((64,5)','torch.zeros((64,4)')
    put(5,ppo)
    put(7,get(7).replace('action=env.tensor([[0.,0.,0.,0.]])','action=env.tensor([[-1.,0.,0.,0.]])')+"\n"+(HERE/'validation.py').read_text())
    execute=get(8).replace("    report['cpu_validation']=validate('cpu')","    report['cpu_validation']=validate_forward('cpu')")
    execute=execute.replace("        report['cuda_validation']=validate(DEVICE)","        report['cuda_validation']=dict(drive=validate_forward(DEVICE),task=validate(DEVICE))")
    execute=execute.replace('preset_lanes, preset_ppo = preset_settings(TRAINING_PRESET)', '''if CUDA_VALIDATED:
    report['backend_results']=choose_execution(globals())
    if RUN_DETAILED_PROFILE:
        report['profile']=profile_cuda(globals(),Path('forward_cuda_profile.json'))
elif RUN_TRAINING:
    raise RuntimeError('CUDA検証を通過してから本学習を実行してください')
preset_lanes, preset_ppo = preset_settings('STANDARD' if TRAINING_PRESET=='AUTO_FAST' else TRAINING_PRESET)''')
    put(8,execute)
    put(9,get(9).replace("    plot_learning(out)","    if RUN_TRAINING:\n        plot_learning(out)"))
    for i,c in enumerate(cells):
        if c['cell_type']=='code':
            compile(get(i),f'cell {i}','exec')
            c.update(execution_count=None,outputs=[])
    TARGET.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n')
    return TARGET


if __name__=='__main__':
    print(build())
