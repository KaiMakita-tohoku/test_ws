"""Generate an isolated v2 with environment and validation fixes."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'reproduction_C_inequality_retreat_auto_forward_fast_gpu.ipynb'
TARGET=HERE.parent/'reproduction_C_inequality_retreat_auto_forward_fast_v2_gpu.ipynb'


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

    put(0,get(0)+'\n## v2\n\n環境収集を優先し、CUDA照合と候補別のエラー記録を行います。\n')
    put(1,get(1).replace('GENERATE_VIDEOS = True','GENERATE_VIDEOS = False')+'''
# Enable larger candidates separately when GPU memory allows.
BENCHMARK_LARGE_PRESETS = False
FULL_ROLLOUT_FINALISTS = 3
''')
    put(2,"import os\nfrom pathlib import Path as _CachePath\n_cache_root=_CachePath.cwd()/'.forward_v2_cache'\nos.environ.setdefault('TORCHINDUCTOR_CACHE_DIR',str(_cache_root/'inductor'))\nos.environ.setdefault('TRITON_CACHE_DIR',str(_cache_root/'triton'))\n"+get(2))
    env=get(4).replace('        self.reset_sensor=','        self.arm.kin.register_buffer("dls_eye",torch.eye(3,device=self.device,dtype=torch.float64))\n        self.reset_sensor=')
    a=env.index('        c=self.c\n        # All lanes')
    b=env.index('        pose=self.initial_pose+self.pose_jitter*noise',a)
    c=env.index('        self.drive.reset(selected_pose,mask)',b)
    d=env.index('    def kinematics(',c)
    reset_prefix=env[a:b]
    env=(env[:a]+reset_prefix+
         '''        selected_pose,selected_q,valid=self.reset_candidates(noise)
'''+env[c:d]+'''    def reset_candidates(self,noise):
'''+env[b:c]+'''        return selected_pose,selected_q,valid

'''+env[d:])
    env=env.replace('    if backend in (\'COMPILE\', \'FUSED\', \'FULL_GRAPH\', \'COMPILE_GRAPH\'):',
                    '    prepare_v2_physics(env,backend)\n    if backend in (\'COMPILE\', \'FUSED\', \'FULL_GRAPH\', \'COMPILE_GRAPH\'):')
    env=env.replace('            new_normal_grasp=new_normal,','            entry_before_reset=self.entry.clone(),new_normal_grasp=new_normal,')
    # Use existing table axes as broad phase. A tile exits only if every live pair
    # has already been certified separate by the same SAT inequality.
    low=env.index('        for axis in tl.static_range(8):',env.index('def quad_sat_kernel'))
    high=env.index('        tl.store(OUT+pair,~separated',low)
    sat=env[low:high]
    split=sat.index('            edge =')
    body=sat[split:]
    body=body.replace('            if axis < 4:', '            if axis >= 4:')
    env=env[:low]+sat[:split]+"""            if axis == 0:
                any_unresolved = True
            if axis == 4:
                any_unresolved = tl.sum(((pair<pairs)&~separated).to(tl.int32),0)>0
            if any_unresolved:
"""+''.join('    '+line for line in body.splitlines(keepends=True))+env[high:]
    # Explicit scalar-free event codes avoid one_hot's data-dependent code path.
    put(4,env+'\n'+(HERE/'physics.py').read_text())
    ppo=get(5)
    ppo=ppo.replace('        self.speed_bins=torch.tensor','        self.reason_categories=torch.arange(10,device=env.device)\n        self.grasp_categories=torch.arange(5,device=env.device)\n        self.speed_bins=torch.tensor')
    ppo=ppo.replace('torch.nn.functional.one_hot(reason,10)','(reason[:,None]==self.reason_categories)')
    ppo=ppo.replace('torch.nn.functional.one_hot(speeds,5)','(speeds[:,None]==self.grasp_categories)')
    ppo=ppo.replace("    'THROUGHPUT2048': (2048,50),","    'THROUGHPUT2048': (2048,50),\n    'THROUGHPUT4096': (4096,50),\n    'THROUGHPUT8192': (8192,50),\n    'THROUGHPUT16384': (16384,50),")
    put(5,ppo)
    valid=get(7)
    valid=valid.replace('def verify_backend(backend, device, lanes=16, steps=12):',
                        'def verify_backend(backend, device, lanes=16, steps=12, *, log_dir):\n    check=NamedComparison(backend,log_dir)')
    valid=valid.replace('        expected=a.step(action,record_fault=True)','''        prior=(capture(a),capture(b))
        try:
            expected=a.step(action,record_fault=True)
            actual=b.step(action,record_fault=True)
        except Exception:
            save_validation_replay(log_dir,backend,step,prior,action)
            raise
        try:
            compare_physics_step(check,a,b,expected,actual)
        except (AssertionError,RuntimeError):
            save_validation_replay(log_dir,backend,step,prior,action)
            raise
''')
    i=valid.index('        actual=b.step(action,record_fault=True)',valid.index('            compare_physics_step'))
    j=valid.index("    if backend in ('FUSED','FULL_GRAPH'):",i)
    valid=valid[:i]+valid[j:]
    valid=valid.replace('torch.testing.assert_close(expected,actual,rtol=2e-4,atol=2e-6)',
                        "check.close('ppo.parameter_update_metrics',expected,actual)")
    valid=valid.replace('    for p,q in zip(left.policy.parameters(),right.policy.parameters()):\n        torch.testing.assert_close(p,q,rtol=2e-4,atol=2e-6)',
                        "    for (name,p),q in zip(left.policy.named_parameters(),right.policy.parameters()):\n        check.close('ppo.parameter.'+name,p,q)")
    valid=valid.replace('verified_seconds=perf_counter()-setup', '''verified_seconds=perf_counter()-setup
            (log_dir/f'{backend}_validation.json').write_text(json.dumps(verification,indent=2))''')
    valid=valid.replace('verify_full_rollout(device), physics=', 'verify_full_rollout(device,check), physics=')
    valid=valid.replace('fixed_rollout_optimizer=True)', 'fixed_rollout_optimizer=True,continuous_error_peaks=check.peaks)')
    valid=valid.replace('    device=ctx[\'DEVICE\']\n    requested=', '    log_dir=ctx["VALIDATION_LOG_DIR"]\n    device=ctx[\'DEVICE\']\n    requested=')
    valid=valid.replace("    # Compilation and first capture",'''    if selected=='AUTO_FAST' and ctx.get('BENCHMARK_LARGE_PRESETS'):
        presets+=('THROUGHPUT2048','THROUGHPUT4096','THROUGHPUT8192','THROUGHPUT16384')
    # Compilation and first capture''')
    valid=valid.replace('verification=verify_backend(backend,device)','verification=verify_backend(backend,device,log_dir=log_dir)')
    valid=valid.replace("rows.append(dict(backend=backend,error=repr(exc)))","rows.append(record_failure(log_dir,backend,'verify_backend',exc))")
    valid=valid.replace("rows.append(dict(backend=backend,preset=preset,error=repr(exc)))","rows.append(record_failure(log_dir,backend,'screen',exc,preset=preset))")
    i=valid.index("    if ctx['RUN_SHORT_BENCHMARK']:\n        for candidate")
    j=valid.index("    ctx['TRAINING_PRESET']=best['preset']",i)
    valid=valid[:i]+'''    if ctx['RUN_SHORT_BENCHMARK']:
        measured_candidates=[]
        for candidate in valid:
            try:
                measured=benchmark_forward(ctx,candidate['backend'],candidate['preset'],screen=False)
                row=dict(measured,backend=candidate['backend'],preset=candidate['preset'])
                rows.append(row)
                measured_candidates.append(row)
                if len(measured_candidates)>=ctx['FULL_ROLLOUT_FINALISTS']:
                    break
            except (RuntimeError,AssertionError,ImportError,OSError) as exc:
                rows.append(record_failure(log_dir,candidate['backend'],'full_rollout',exc,
                                           preset=candidate['preset']))
            finally:
                torch.cuda.empty_cache()
        if not measured_candidates:
            raise RuntimeError(f'No configuration completed a full rollout. See {log_dir}')
        best=max(measured_candidates,key=lambda r:r['training_tps'])
'''+valid[j:]
    valid=valid.replace('except (RuntimeError, AssertionError, ImportError) as exc:',
                        'except (RuntimeError, AssertionError, ImportError, OSError, AttributeError) as exc:')
    valid=valid.replace('def verify_full_rollout(device):','def verify_full_rollout(device,check):')
    valid=valid.replace('    for _ in range(3):\n        a.trainer', '    for replay in range(3):\n        a.trainer')
    valid=valid.replace('        expected,ea,er,_=a.collect','''        check.context={'replay':replay}
        before=(capture(eager.env.env),capture(fast.env.env))
        expected,ea,er,_=a.collect''')
    i=valid.index('        actual,aa,ar,_=b.collect')
    j=valid.index('    return dict(replays=',i)
    valid=valid[:i]+'''        try:
            actual,aa,ar,_=b.collect(policy_noise=action_noise,reset_noise=reset_noise)
            for name in expected:
                check.close('rollout.'+name,expected[name],actual[name])
            for name,x,y in (('advantage',ea,aa),('return',er,ar),('observation',a.trainer.obs,b.trainer.obs)):
                check.close('rollout.'+name,x,y)
            for group,values in capture(eager.env.env).items():
                optimized=capture(fast.env.env)[group]
                for key,value in values.items():
                    check.close(group+'.'+key,value,optimized[key])
            for (ao,ak),(bo,bk) in zip(a.slots,b.slots):
                if ao is a.adapter:
                    check.close('diagnostics.'+ak,getattr(ao,ak),getattr(bo,bk))
        except Exception:
            save_validation_replay(check.folder,'FULL_GRAPH_rollout',replay,before,action_noise,
                                   reset_noise=reset_noise)
            raise
'''+valid[j:]
    put(7,(HERE/'diagnostics.py').read_text()+'\n'+valid)
    execute=get(8)
    execute=execute.replace("if CUDA_VALIDATED:\n    report['backend_results']=choose_execution(globals())",
                            '''if CUDA_VALIDATED:
    VALIDATION_LOG_DIR=Path('forward_v2_validation')/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    VALIDATION_LOG_DIR.mkdir(parents=True)
    if RUN_DETAILED_PROFILE:
        probe=make_batch(16,DEVICE,TASK_MODE,SEED)
        probe.arm.command_solver=graph_position_command
        (VALIDATION_LOG_DIR/'capture_transfer_audit.json').write_text(
            json.dumps(capture_transfer_audit(probe),indent=2))
        del probe
    try:
        report['backend_results']=choose_execution(globals())
    finally:
        (VALIDATION_LOG_DIR/'execution.json').write_text(json.dumps(report,indent=2))''')
    execute+= "if out.exists() and CUDA_VALIDATED:\n    import shutil\n    shutil.copytree(VALIDATION_LOG_DIR,out/'backend_validation')\n"
    put(8,execute)
    TARGET.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n')
    return TARGET


if __name__=='__main__':
    print(build())
