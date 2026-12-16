"""Build v3 without modifying any previously delivered Notebook."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'reproduction_C_inequality_retreat_auto_forward_fast_v2_gpu.ipynb'
TARGET=HERE.parent/'reproduction_C_inequality_retreat_auto_forward_fast_v3_gpu.ipynb'


def build():
    notebook=json.loads(SOURCE.read_text())
    cells=notebook['cells']
    def read(i):
        return ''.join(cells[i]['source'])
    def write(i,source):
        cells[i]['source']=source.splitlines(keepends=True)
        if cells[i]['cell_type']=='code':
            compile(source,f'cell {i}','exec')
            cells[i].update(execution_count=None,outputs=[])

    write(0,'# C-IR-Auto-Forward GPU高速化 v3\n\nCUDA Graphの照合、通常rollout比較、大規模並列化の測定を行います。\n')
    write(1,read(1).replace('BENCHMARK_LARGE_PRESETS = False','BENCHMARK_LARGE_PRESETS = True'))
    kin=read(3)
    kin=kin.replace('    def forward(self,q):', '''        self.register_buffer('identity4',torch.eye(4,dtype=torch.float64),persistent=False)
        self.register_buffer('identity3',torch.eye(3,dtype=torch.float64),persistent=False)
        a0,a1,a2=self.axes.unbind(-1)
        z=torch.zeros_like(a0)
        skew=torch.stack((z,-a2,a1,a2,z,-a0,-a1,a0,z),-1).reshape(-1,3,3)
        self.register_buffer('axis_skew',skew,persistent=False)
        self.register_buffer('axis_outer',self.axes[...,None]*self.axes[...,None,:],persistent=False)

    def forward(self,q,*, frames_needed=True):''',1)
    kin=kin.replace('t=torch.eye(4,dtype=q.dtype,device=q.device).expand(q.shape[:-1]+(4,4))','t=self.identity4.expand(q.shape[:-1]+(4,4))')
    kin=kin.replace('eye=torch.eye(3,dtype=q.dtype,device=q.device)','eye=self.identity3',1)
    start=kin.index('                a=self.axes[i]')
    end=kin.index('                angle=',start)
    kin=kin[:start]+kin[end:]
    kin=kin.replace('rot=co*eye+(1-co)*torch.outer(a,a)+si*skew','rot=co*eye+(1-co)*self.axis_outer[i]+si*self.axis_skew[i]')
    kin=kin.replace('            frames.append(t)','            if frames_needed:\n                frames.append(t)',1)
    kin=kin.replace('return t,tool,torch.stack(frames,dim=-3)','return t,tool,torch.stack(frames,dim=-3) if frames_needed else None',1)
    kin=kin.replace('kin(samples.nan_to_num())[1]', 'kin(samples.nan_to_num(),frames_needed=False)[1]')
    write(3,kin)

    env=read(4)
    env=env.replace('        self.indices=(0,1,3)','''        # Independent joints are ordered shoulder swivel, shoulder bend, wrist.
        # Basic tensor slices create no CPU index tensors during capture.
        self.lanes=torch.arange(len(initial),device=initial.device)''')
    env=env.replace('    def forward_kinematics(self):\n        return self.kin(self.full)',
                    '''    def independent_velocity(self):
        return torch.cat((self.velocity[:,:2],self.velocity[:,3:4]),dim=1)

    def forward_kinematics(self):
        return self.kin(self.full,frames_needed=False)''')
    env=env.replace('self.velocity[:,self.indices]','self.independent_velocity()')
    env=env.replace('self.arm.velocity[:,self.arm.indices]','self.arm.independent_velocity()')
    env=env.replace('        ids=torch.arange(len(v),device=v.device)','        ids=self.lanes')
    env=env.replace('        ids=torch.arange(self.num_envs,device=self.device)','        ids=self.arm.lanes')
    env=env.replace('        self.first,self.second=pairs.unbind()', '''        self.first,self.second=pairs.unbind()
        self.tick_groups=tuple(torch.arange(begin,min(ticks+1,begin+8),device=template.device)
                               for begin in range(1,ticks+1,8))''')
    env=env.replace('        for begin in range(1,self.ticks+1,8):\n            ticks=torch.arange(begin,min(self.ticks+1,begin+8),device=count.device)',
                    '        for ticks in self.tick_groups:')
    env=env.replace('hull[...,self.second,:]-hull[...,self.first,:]',
                    'hull.index_select(-2,self.second)-hull.index_select(-2,self.first)')
    env=env.replace('self.arm.kin(q.nan_to_num())','self.arm.kin(q.nan_to_num(),frames_needed=False)')
    env=env.replace('kin(samples.nan_to_num())[1]','kin(samples.nan_to_num(),frames_needed=False)[1]')
    env=env.replace('        env.sweep.audit = compile_kernel(env.sweep.audit)', '''        env.sweep.audit = compile_kernel(env.sweep.audit)
        if backend in ('COMPILE_GRAPH','FULL_GRAPH'):
            env.arm.target = compile_kernel(env.arm.target)''')
    env=env.replace('                with torch.cuda.graph(graph, stream=stream):','                capture_started=perf_counter()\n                with torch.cuda.graph(graph, stream=stream):')
    env=env.replace('                self.graph = graph','                self.capture_seconds=perf_counter()-capture_started\n                self.graph = graph')
    # Skip duplicate certificate reductions for proposals already rejected by
    # the same position/rate/acceleration checks. Candidate order is preserved.
    env=env.replace('certify_braking(self.full,full,tail_full,tail_valid,h,self.speed,self.accel)',
                    'certify_braking(self.full,full,tail_full,tail_valid,h,self.speed,self.accel,prevalid=valid)')
    env=env.replace('def brake_certificate_kernel(FULL, FIRST, TAIL, VALID, TIMESTEP, OUT,',
                    'def brake_certificate_kernel(FULL, FIRST, TAIL, VALID, TIMESTEP, PREVALID, OUT,')
    a=env.index('        lane=candidate//candidates',env.index('def brake_certificate_kernel'))
    b=env.index('\n\ndef drive_sat',a)
    env=env[:a]+'''        if not tl.load(PREVALID+candidate):
            tl.store(OUT+candidate,False)
        else:
'''+''.join('    '+line if line.strip() else line for line in env[a:b].splitlines(keepends=True))+env[b:]
    env=env.replace('def certify_braking(full,first,tail,valid,h,speed,accel):',
                    'def certify_braking(full,first,tail,valid,h,speed,accel,*,prevalid=None):')
    env=env.replace('    brake_certificate_kernel[(n*candidates,)](',
                    '''    if prevalid is None:
        prevalid=torch.ones_like(output)
    brake_certificate_kernel[(n*candidates,)](''')
    env=env.replace('h.contiguous(),output,n,candidates', 'h.contiguous(),prevalid.contiguous(),output,n,candidates')
    write(4,env)

    rollout=read(5)
    rollout=rollout.replace('        child=torch.cuda.CUDAGraph(keep_graph=True)','        capture_started=perf_counter()\n        child=torch.cuda.CUDAGraph(keep_graph=True)')
    rollout=rollout.replace('            self.graph=RepeatedCudaGraph(child.raw_cuda_graph(),self.trainer.config.steps)',
                            '            self.graph=RepeatedCudaGraph(child.raw_cuda_graph(),self.trainer.config.steps)\n        self.capture_seconds=perf_counter()-capture_started')
    write(5,rollout)

    validation=read(7)
    start=validation.index('def choose_execution(')
    end=validation.index('def benchmark_forward(',start)
    validation=validation[:start]+(HERE/'benchmark.py').read_text()+'\n\n'+validation[end:]
    validation=validation.replace("    cold=sum(measure())",'''    first_collection,first_update=measure()
    graph_capture_seconds=(getattr(getattr(trainer,'rollout_graph',None),'capture_seconds',None)
                           or getattr(env.step,'capture_seconds',None))
    cold=first_collection+first_update''')
    validation=validation.replace("return dict(screen=screen,cold_rollout_s=cold",'''return dict(screen=screen,cold_rollout_s=cold,first_collection_s=first_collection,
                first_update_s=first_update,collection_graph_capture_s=graph_capture_seconds,
                collection_setup_overhead_s=max(0.,first_collection-collect-(graph_capture_seconds or 0.)),
                gpu_memory_fraction=torch.cuda.max_memory_allocated(device)/torch.cuda.get_device_properties(device).total_memory''')
    validation=validation.replace('''            delta=(ref-actual).abs()
            ratio=delta/ref.abs().clamp_min(torch.finfo(ref.dtype).tiny)
            if ref.numel():
                maxima=torch.stack((delta.amax(),ratio.amax())).detach().cpu().tolist()
                detail.update(max_absolute_error=maxima[0],max_relative_error=maxima[1])''','''            delta=torch.where(ref==actual,0.,(ref-actual).abs())
            relative_floor=max(atol,torch.finfo(ref.dtype).eps)
            near_zero=ref.abs()<=relative_floor
            ratio=torch.where(near_zero,0.,delta/ref.abs().clamp_min(relative_floor))
            if ref.numel():
                maxima=torch.stack((delta.amax(),ratio.amax(),
                    torch.where(near_zero,delta,0.).amax())).detach().cpu().tolist()
                detail.update(max_absolute_error=maxima[0],max_relative_error=maxima[1],
                              near_zero_max_absolute_error=maxima[2],relative_floor=relative_floor,
                              near_zero_count=int(near_zero.sum()))''')
    validation=validation.replace('    if backend in (\'FUSED\',\'FULL_GRAPH\'):\n        shape=','''    if backend in GRAPH_BACKENDS:
        graph= b.step if backend!='FULL_GRAPH' else None
        if graph is not None and graph.graph is None:
            raise AssertionError('Expected a captured step graph after parity replay')
    if backend in ('FUSED','FULL_GRAPH'):
        shape=''')
    validation=validation.replace(
        '    torch.testing.assert_close(certify_braking(full,first,tail,valid,h,2.,80.),expected)',
        '''    torch.testing.assert_close(certify_braking(full,first,tail,valid,h,2.,80.),expected)
    mask=torch.arange(n*c,device=device).reshape(n,c)%3!=0
    torch.testing.assert_close(certify_braking(full,first,tail,valid,h,2.,80.,prevalid=mask),
                               expected&mask)''')
    write(7,validation)
    write(8,read(8).replace('forward_v2_validation','forward_v3_validation').replace(
        "profile_cuda(globals(),Path('forward_cuda_profile.json'))",
        "profile_forward_components(globals(),VALIDATION_LOG_DIR)"))
    TARGET.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n')
    return TARGET


if __name__=='__main__':
    print(build())
