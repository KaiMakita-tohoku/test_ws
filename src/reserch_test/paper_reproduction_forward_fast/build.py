"""Generate the second standalone forward-only notebook without editing the first."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'reproduction_C_inequality_retreat_auto_forward_gpu.ipynb'
TARGET=HERE.parent/'reproduction_C_inequality_retreat_auto_forward_fast_gpu.ipynb'


def build():
    notebook=json.loads(SOURCE.read_text())
    cells=notebook['cells']

    def get(i):
        return ''.join(cells[i]['source'])

    def put(i,source):
        cells[i]['source']=source.splitlines(keepends=True)
        if cells[i]['cell_type']=='code':
            compile(source,f'cell {i}','exec')
            cells[i].update(execution_count=None,outputs=[])

    put(0,get(0)+"\nFULL_GRAPH は物理カーネルと収集全体の再生を検証します。比較対象として既存バックエンドも選択できます。\n")
    env=get(4)
    env=env.replace('    signs=centre.new_tensor(((-1,-1),(1,-1),(1,1),(-1,1)))\n    return rotate(yaw[...,None],signs*size/2)+centre[...,None,:]', '''    x,y=size.unbind(-1)
    local=torch.stack((-x,-y,x,-y,x,y,-x,y)).reshape(4,2)/2
    return rotate(yaw[...,None],local)+centre[...,None,:]''')
    env=env.replace('    return low.unsqueeze(-2)+(high-low).unsqueeze(-2)*low.new_tensor(((0,0),(1,0),(1,1),(0,1)))', '''    lx,ly=low.unbind(-1)
    hx,hy=(low+(high-low)).unbind(-1)
    return torch.stack((lx,ly,hx,ly,hx,hy,lx,hy),-1).reshape(*low.shape[:-1],4,2)''')
    env=env.replace('        self.reset()','''        self.reset_sensor=boxes(t((-config.detector_length/2,-config.opening/2)),
                                t((config.detector_length/2,config.opening/2)))
        self.reset()''',1)
    env=env.replace('        sensor=boxes(self.tensor((-c.detector_length/2,-c.opening/2)),\n                     self.tensor((c.detector_length/2,c.opening/2)))',
                    '        sensor=self.reset_sensor')
    env=env.replace('        noise=torch.rand((self.num_envs,32,6),generator=self.generator,\n                         device=self.device,dtype=torch.float64)*2-1',
                    '''        noise=getattr(self,'rollout_reset_noise',None)
        if noise is None or seed is not None:
            noise=torch.rand((self.num_envs,32,6),generator=self.generator,
                             device=self.device,dtype=torch.float64)*2-1''')
    env=env.replace('        sequence=torch.cat((self.full', '''        if getattr(self,'dedicated_certificate',False):
            valid &= certify_braking(self.full,full,tail_full,tail_valid,h,self.speed,self.accel)
        else:
            sequence=torch.cat((self.full''')
    start=env.index('            sequence=torch.cat((self.full')
    end=env.index('        chosen=valid.long()',start)
    region=env[start:end].splitlines(keepends=True)
    env=env[:start]+region[0]+''.join('    '+l for l in region[1:])+env[end:]
    env=env.replace("if backend in ('COMPILE', 'FUSED'):", "if backend in ('COMPILE', 'FUSED', 'FULL_GRAPH', 'COMPILE_GRAPH'):")
    env=env.replace("        env.arm.step = compile_kernel",'''        if backend=='FULL_GRAPH':
            env.arm.dedicated_certificate=True
            env.sweep.dedicated_sat=True
            env.drive.substep=DedicatedDrive.substep.__get__(env.drive)
        env.arm.step = compile_kernel''')
    env=env.replace('        def swept(hull, axes, box_low, box_high):',
                    '''        def swept(hull, axes, box_low, box_high):
            if getattr(self,'dedicated_sat',False):
                return swept_sat(hull,axes,box_low,box_high,active&near&~overflow)''')
    env=env.replace("    if backend == 'CUDA_GRAPH':","    if backend in ('CUDA_GRAPH','COMPILE_GRAPH'):")
    env=env.replace("if backend not in ('CUDA_GRAPH','FUSED'):","if backend not in ('CUDA_GRAPH','COMPILE_GRAPH','FULL_GRAPH','FUSED'):")
    env=env.replace("group['fused']=backend=='FUSED'","group['fused']=backend in ('FUSED','FULL_GRAPH')")
    env=env.replace("if backend=='CUDA_GRAPH':","if backend in ('CUDA_GRAPH','COMPILE_GRAPH','FULL_GRAPH'):")
    env=env.replace('def optimizer_minibatch(trainer, batch):',
                    'def optimizer_minibatch(trainer, batch, *, indices=None):')
    env=env.replace('    size=len(batch[0])','''    arguments=batch if indices is None else (indices,)
    size=(len(arguments[0]),indices is not None)
    def gather(inputs):
        return inputs if indices is None else tuple(x[inputs[0]] for x in trainer.optimizer_data)''')
    env=env.replace('        buffers=tuple(x.clone() for x in batch)','        buffers=tuple(x.clone() for x in arguments)')
    env=env.replace('            update(buffers,step=False)','            update(gather(buffers),step=False)')
    env=env.replace('            metrics=update(buffers,step=True)','            metrics=update(gather(buffers),step=True)')
    env=env.replace('    for dst,src in zip(buffers,batch):','    for dst,src in zip(buffers,arguments):')
    drive=(HERE.parent/'paper_reproduction_retreat'/'batched_drive.py').read_text()
    substep=drive[drive.index('    def substep('):].replace(
        'polygons_overlap(parts.unsqueeze(-3),self.tables)','drive_sat(parts,self.tables)')
    put(4,env+'\n'+(HERE/'kernels.py').read_text()+'\nclass DedicatedDrive(ForwardDrive):\n'+substep)
    ppo=get(5)
    ppo=ppo.replace('        cfg, env = self.config, self.env','''        if getattr(self.env.env,'execution_backend','EAGER')=='FULL_GRAPH':
            if not hasattr(self,'rollout_graph'):
                self.rollout_graph=RolloutGraph(self)
            return self.rollout_graph.collect()
        cfg, env = self.config, self.env''',1)
    ppo=ppo.replace('        self.index+=1','        self.index=self.index+1')
    ppo=ppo.replace("    'THROUGHPUT': (1024,50),","    'THROUGHPUT': (1024,50),\n    'THROUGHPUT2048': (2048,50),")
    ppo=ppo.replace("batch=1024 if name==\"THROUGHPUT\" else 200",
                    "batch=1024 if name.startswith('THROUGHPUT') else 200")
    ppo=ppo.replace('        sums=obs.new_zeros(5)','''        graph=getattr(self,'graph_optimizer',None)
        if graph is not None:
            source=(obs,actions,old,adv,ret)
            if not hasattr(self,'optimizer_data'):
                self.optimizer_data=tuple(x.clone() for x in source)
            else:
                for dst,src in zip(self.optimizer_data,source):
                    dst.copy_(src)
        sums=obs.new_zeros(5)''')
    ppo=ppo.replace('                sums+=optimizer_minibatch(self,(obs[idx],actions[idx],old[idx],adv[idx],ret[idx]))','''                if graph is None:
                    sums+=optimizer_minibatch(self,(obs[idx],actions[idx],old[idx],adv[idx],ret[idx]))
                else:
                    sums+=optimizer_minibatch(self,None,indices=idx)''')
    first=ppo.index('    with torch.random.fork_rng',ppo.index('def evaluate('))
    last=ppo.index('    grasps=[',first)
    ppo=ppo[:first]+'''    if not stochastic and not video:
        records=evaluate_deterministic_batch(ctx,trainer.policy,episodes)
    else:
'''+''.join('    '+line for line in ppo[first:last].splitlines(keepends=True))+ppo[last:]
    put(5,ppo+'\n'+(HERE/'rollout_graph.py').read_text()+'\n'+(HERE/'evaluation.py').read_text())
    validation=get(7)
    validation=validation.replace("if backend=='FUSED':","if backend in ('FUSED','FULL_GRAPH'):")
    validation=validation.replace("    return dict(lanes=lanes,steps=steps,timeout_resets=True,backend=backend,","""    rollout_check=dict(rollout=verify_full_rollout(device), physics=verify_physics_kernels(device)) if backend=='FULL_GRAPH' else None
    return dict(lanes=lanes,steps=steps,timeout_resets=True,backend=backend,rollout_graph=rollout_check,""")
    validation=validation.replace("('AUTO','EAGER','COMPILE','CUDA_GRAPH','FUSED')",
        "('AUTO','EAGER','COMPILE','CUDA_GRAPH','FUSED','COMPILE_GRAPH','FULL_GRAPH')")
    validation=validation.replace("('EAGER','CUDA_GRAPH','COMPILE','FUSED')",
        "('EAGER','CUDA_GRAPH','COMPILE','FUSED','COMPILE_GRAPH','FULL_GRAPH')")
    validation=validation.replace("if backend=='FUSED' and triton is None:",
        "if backend in ('FUSED','FULL_GRAPH') and triton is None:")
    # First validate the dedicated/graph implementation. Only then benchmark it.
    put(7,validation+'\n'+(HERE/'validation.py').read_text())
    put(9,"(out/'execution.json').write_text(json.dumps(report,indent=2)) if out.exists() else None\n"+get(9))
    put(1,get(1).replace("RUN_TRAINING = True","RUN_TRAINING = False").replace(
        "RUN_EVALUATION = True","RUN_EVALUATION = False")+"\n# BACKEND: AUTO, EAGER, COMPILE, CUDA_GRAPH, FUSED, COMPILE_GRAPH, FULL_GRAPH\n")
    TARGET.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n')
    return TARGET


if __name__=='__main__':
    print(build())
