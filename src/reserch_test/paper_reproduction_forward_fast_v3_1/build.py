"""Build the isolated warning fix from the original v3 Notebook."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'reproduction_C_inequality_retreat_auto_forward_fast_v3_gpu.ipynb'
TARGET=HERE.parent/'reproduction_C_inequality_retreat_auto_forward_fast_v3_1_gpu.ipynb'


def build():
    notebook=json.loads(SOURCE.read_text())
    cells=notebook['cells']

    def patch(i,old,new):
        text=''.join(cells[i]['source'])
        if text.count(old)!=1:
            raise ValueError(f'Expected one occurrence in cell {i}: {old!r}')
        cells[i]['source']=text.replace(old,new,1).splitlines(keepends=True)

    patch(0,'GPU高速化 v3\n','GPU高速化 v3.1｜本学習\n')
    patch(0,'CUDA Graphの照合、通常rollout比較、大規模並列化の測定を行います。',
          'FULL_GRAPHを短時間で検証し、通過後に新規方策の本学習・評価・動画保存へ進みます。')
    for before,after in (
        ("TRAINING_PRESET = 'AUTO_FAST'", "TRAINING_PRESET = 'THROUGHPUT'"),
        ("BACKEND = 'AUTO'", "BACKEND = 'FULL_GRAPH'"),
        ('RUN_SHORT_BENCHMARK = True','RUN_SHORT_BENCHMARK = False'),
        ('BENCHMARK_LARGE_PRESETS = True','BENCHMARK_LARGE_PRESETS = False'),
        ('RUN_TRAINING = False','RUN_TRAINING = True'),
        ('RUN_EVALUATION = False','RUN_EVALUATION = True'),
        ('GENERATE_VIDEOS = False','GENERATE_VIDEOS = True'),
    ):
        patch(1,before,after)
    patch(2,'import os\n','import os\nos.environ["TRITON_DEFAULT_FP_FUSION"]="1"\n')
    patch(4,'        if not tl.load(PREVALID+candidate):',
          '        prevalid=tl.load(PREVALID+candidate)\n        if prevalid==0:')
    patch(4,'        if tl.load(ACTIVE+lane):','        if tl.load(ACTIVE+lane)!=0:')
    patch(4,'tl.load(VALID+candidate*ticks+tick-1,(tick>0)&valid_tick,1)',
          '(tl.load(VALID+candidate*ticks+tick-1,(tick>0)&valid_tick,1)!=0)')
    patch(4,'            ended = tl.load(terminated + i, mask, 0)\n            timeout = tl.load(truncated + i, mask, 0)',
          '            ended = tl.load(terminated + i, mask, 0)!=0\n            timeout = tl.load(truncated + i, mask, 0)!=0')

    # The graph sees a static reset tensor. Draw exactly the same shape and
    # expression as reset(), once per actual step, from the same generator.
    patch(4,'            rng = env.generator.get_state()',
          '''            self.reset_noise=torch.zeros((env.num_envs,32,6),device=env.device,dtype=torch.float64)
            old_reset_noise=getattr(env,'rollout_reset_noise',None)
            env.rollout_reset_noise=self.reset_noise''')
    patch(4,'                env.generator.set_state(rng)\n                graph = torch.cuda.CUDAGraph()\n                graph.register_generator_state(env.generator)',
          '                graph = torch.cuda.CUDAGraph()')
    patch(4,'                env.generator.set_state(rng)\n                raise\n        self.action.copy_(action)',
          '''                raise
            finally:
                env.rollout_reset_noise=old_reset_noise
        self.action.copy_(action)
        self.reset_noise.copy_(torch.rand(self.reset_noise.shape,device=env.device,
                                          dtype=torch.float64,generator=env.generator)*2-1)''')

    patch(7,'    valid[1::3,2::3,3]=False',
          '    valid[1::3,2::3,3]=False\n    full[0].zero_()\n    first[0].zero_()\n    tail[0].zero_()')
    patch(7,'    torch.testing.assert_close(certify_braking(full,first,tail,valid,h,2.,80.,prevalid=mask),\n                               expected&mask)',
          '''    # Both storage widths exercise the same zero comparison and both output branches.
    def check_certificate(full,first,tail,valid,h,prevalid):
        return certify_braking(full,first,tail,valid,h,2.,80.,prevalid=prevalid)
    compiled=torch.compile(check_certificate,fullgraph=True,
                           options={'triton.cudagraphs':False})
    for dtype in (torch.bool,torch.uint8):
        flags=mask.to(dtype)
        torch.testing.assert_close(check_certificate(full,first,tail,valid,h,flags),expected&mask)
        torch.testing.assert_close(compiled(full,first,tail,valid,h,flags),expected&mask)''')

    patch(7, "    rollout_check=dict(rollout=verify_full_rollout(device,check), physics=verify_physics_kernels(device)) if backend=='FULL_GRAPH' else None",
          '''    rollout_check=dict(rollout=verify_full_rollout(device,check), physics=verify_physics_kernels(device)) if backend=='FULL_GRAPH' else None
    if backend in GRAPH_BACKENDS:
        from tempfile import TemporaryDirectory
        checkpoint_test=make()
        enable_backend(checkpoint_test.env.env,backend)
        checkpoint_test.collect()
        with TemporaryDirectory() as folder:
            path=Path(folder)/'graph_resume.pt'
            checkpoint(checkpoint_test,path)
            checkpoint_test.env.begin_rollout()
            expected={k:x.clone() for k,x in checkpoint_test.collect()[0].items()}
            restored=make()
            load_checkpoint(restored,path)
            enable_backend(restored.env.env,backend)
            restored.env.begin_rollout()
            actual=restored.collect()[0]
            for name in expected:
                check.close('checkpoint.'+name,expected[name],actual[name])
            check.close('checkpoint.reset_rng',checkpoint_test.env.env.generator.get_state(),
                        restored.env.env.generator.get_state())''')
    patch(8,"Path('forward_v3_validation')","Path('forward_v3_1_validation')")
    patch(5,'        self.index=0',
          '        self.index=0\n        self.grasp_speed_sum=env.drive.time.new_zeros(())')
    patch(5,"        self.gripper_counts+=torch.stack((extras['automatic_closure_starts'].sum(),",
          '''        self.grasp_speed_sum+=torch.where(extras['new_normal_grasp'],extras['pick_speed'],0.).sum()
        self.gripper_counts+=torch.stack((extras['automatic_closure_starts'].sum(),''')
    patch(5,"                    'minimum_speed','negative_speed_substeps')",
          "                    'minimum_speed','negative_speed_substeps','grasp_speed_sum')")
    patch(5,"            log.write(json.dumps(row)+'\\n')",
          '''            completed=int(stats[17])
            starts=diagnostics['normal_grasp_starts']
            row.update(eta_seconds=max(0,ctx['TOTAL_TIMESTEPS']-trainer.steps)/rate,
                       completed_episodes=completed,
                       grasp_rate=stats[10]/completed if completed else None,
                       retreat_success_rate=stats[5]/completed if completed else None,
                       mean_grasp_speed_m_s=float(trainer.env.grasp_speed_sum)/starts if starts else None,
                       stopped_seconds=stats[20],
                       stopped_fraction=stats[20]/stats[19] if stats[19] else None,
                       abnormal_terminations=int(sum(stats[7:10])))
            log.write(json.dumps(row)+'\\n')''')
    patch(7,"def profile_forward_components(ctx,folder):",
          '''def training_layout_smoke(ctx):
    from dataclasses import replace
    n,config=preset_settings(ctx['TRAINING_PRESET'])
    smoke_config=replace(config,steps=4,epochs=1)
    device=ctx['DEVICE']
    backend=ctx['SELECTED_BACKEND']
    env=make_batch(n,device,ctx['TASK_MODE'],ctx['SEED'])
    trainer=LoggedTrainer(PPOEnvironment(env),smoke_config,device,ctx['SEED'])
    enable_backend(env,backend)
    enable_optimizer(trainer,backend)
    trainer.env.begin_rollout()
    storage,adv,ret,_=trainer.collect()
    if bool(trainer.env.fault_code.any()):
        trainer.env.save_fault(trainer,ctx['VALIDATION_LOG_DIR'],storage)
        raise RuntimeError('Environment fault during the training-layout smoke check')
    if not all(bool(x.isfinite().all()) for x in (*storage.values(),adv,ret)):
        raise RuntimeError('Nonfinite rollout during the training-layout smoke check')
    metrics=trainer.update(storage,adv,ret)
    if not bool(metrics.isfinite().all()):
        raise RuntimeError('Nonfinite PPO metrics during the training-layout smoke check')
    if not all(bool(p.isfinite().all()) for p in trainer.policy.parameters()):
        raise RuntimeError('Nonfinite model parameters during the training-layout smoke check')
    return dict(backend=backend,num_envs=n,steps=4,transitions=n*4,epochs=1,
                minibatch=smoke_config.batch,finite=True,environment_faults=0)


def profile_forward_components(ctx,folder):''')
    patch(5,"    n,ppo_config=preset_settings(ctx['TRAINING_PRESET'])",
          "    if not ctx.get('TRAINING_SMOKE_PASSED'):\n        raise RuntimeError('学習構成の短縮CUDA検証を先に通過してください')\n    n,ppo_config=preset_settings(ctx['TRAINING_PRESET'])")
    patch(8,'CUDA_VALIDATED=False','CUDA_VALIDATED=False\nTRAINING_SMOKE_PASSED=False')
    patch(8,"        report['backend_results']=choose_execution(globals())",
          '''        report['backend_results']=choose_execution(globals())
        if RUN_TRAINING:
            try:
                report['training_layout_smoke']=training_layout_smoke(globals())
                TRAINING_SMOKE_PASSED=True
            except Exception as exc:
                report['training_layout_smoke_error']=record_failure(
                    VALIDATION_LOG_DIR,SELECTED_BACKEND,'training_layout_smoke',exc,
                    preset=TRAINING_PRESET)
                raise''')
    for i,cell in enumerate(cells):
        if cell['cell_type']=='code':
            compile(''.join(cell['source']),f'cell {i}','exec')
            cell.update(execution_count=None,outputs=[])
    TARGET.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n')
    return TARGET


if __name__=='__main__':
    print(build())
