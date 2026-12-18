"""Build the focused braking-boundary revision while preserving v3.3."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'reproduction_C_inequality_retreat_auto_forward_fast_v3_3_gpu.ipynb'
TARGET=HERE.parent/'reproduction_C_inequality_retreat_auto_forward_fast_v3_4_gpu.ipynb'


def build():
    notebook=json.loads(SOURCE.read_text())
    cells=notebook['cells']
    def get(i):
        return ''.join(cells[i]['source'])
    def put(i,text):
        if cells[i]['cell_type']=='code':
            compile(text,f'cell {i}','exec')
            cells[i].update(execution_count=None,outputs=[])
        cells[i]['source']=text.splitlines(keepends=True)
    def patch(i,old,new):
        text=get(i)
        if text.count(old)!=1:
            raise ValueError(old)
        put(i,text.replace(old,new))

    patch(0,'v3.3｜通常サイズのCUDA比較','v3.4｜アーム制動の整数境界')
    put(1,get(1)+"\nARM_REPLAY_PATH = None  # auto-detect the preserved 64-lane v3.3 failure fixture\n")
    patch(4,'        length=(2*rates.abs().amax(-1)/(self.accel*h)).ceil().clamp(1,self.stop_ticks)',
          '''        if getattr(self,'legacy_brake_rounding',False):
            ratio=2*rates.abs().amax(-1)/(self.accel*h)
            length=ratio.ceil().clamp(1,self.stop_ticks)
        else:
            ratio,length=braking_tick_count(rates,h,self.accel,self.stop_ticks)
        if getattr(self,'trace_arm',False):
            self.arm_trace=dict(h=h,q=self.q,full_before=self.full,v=v,
                velocity_before=self.velocity,target=target,lower=lower,upper=upper,
                stopping_lower=stopping_speed(self.q-self.kin.u_lower),
                stopping_upper=stopping_speed(self.kin.u_upper-self.q),
                requested=requested,bounded=bounded,candidates=candidates,
                positions=positions,full=full,rates=rates,accelerations=acceleration,
                position_slack=torch.minimum(full-self.kin.lower,self.kin.upper-full),
                velocity_slack=self.speed-rates.abs(),acceleration_slack=self.accel-acceleration.abs(),
                ratio=ratio,length=length,prevalid=valid.clone(),
                brake_velocity_before=self.brake_velocity,brake_age_before=self.brake_age,
                brake_length_before=self.brake_length,brake_origin_before=self.brake_origin,
                brake_dt_before=self.brake_dt)''')
    patch(4,'        # Verify this tick again in case a shortened terminal tick changes dt.',
          '''        if getattr(self,'trace_arm',False):
            trace_sequence=torch.cat((self.full[:,None,None].expand(-1,len(self.fractions),-1,-1),
                                      full[:,:,None],tail_full),dim=2)
            trace_rates=trace_sequence.diff(dim=2)/h[:,:,None,None]
            self.arm_trace.update(tail_q=tail_q,tail_full=tail_full,tail_valid=tail_valid,
                tail_velocity_slack=self.speed-trace_rates.abs(),
                tail_acceleration_slack=self.accel-(trace_rates.diff(dim=2)/h[:,:,None,None]).abs(),
                valid=valid,chosen=chosen,accepted=accepted,fallback=use_brake,
                infeasible=active&~(accepted|use_brake),prior_rates=prior_rates,
                prior_acceleration=prior_accel,age_next=age_next)
        # Verify this tick again in case a shortened terminal tick changes dt.''')
    patch(4,'        return active&~(accepted|use_brake),projected',
          '''        if getattr(self,'trace_arm',False):
            self.arm_trace.update(brake_velocity_after=self.brake_velocity,brake_age_after=self.brake_age,
                                  brake_length_after=self.brake_length,q_after=self.q)
        return active&~(accepted|use_brake),projected''')
    patch(4,'        _,ee,old_yaw,_=self.kinematics()\n        for k',
          '''        _,ee,old_yaw,_=self.kinematics()
        if getattr(self,'trace_arm',False):
            self.arm_substeps=[]
        for k''')
    patch(4,'            bad,projected=self.arm.step(target,h,alive)',
          '''            bad,projected=self.arm.step(target,h,alive)
            if getattr(self,'trace_arm',False):
                self.arm_substeps.append(self.arm.arm_trace)''')
    put(4,get(4)+'\n'+(HERE/'arm_boundary.py').read_text())
    # Every validation stage builds new environments (other lane counts, diagnostic flags), so a
    # single kernel process exceeded torch.compile's recompile limit (8) at FULL_GRAPH 64 lanes
    # (forward_v3_4_validation/20261217_212401_370544). Each stage starts from a clean cache.
    patch(7,"""    from dataclasses import replace
    lanes=lanes or (1024 if steps==50 else 8)
""","""    from dataclasses import replace
    torch._dynamo.reset()
    lanes=lanes or (1024 if steps==50 else 8)
""")
    # User decision 2026-12-17: the gate is a one-step check. Each step of the optimized
    # backend starts from the reference (EAGER) state of that step; the free-running
    # 50-step trajectory comparison is recorded only.
    patch(5,"    def collect(self, *, policy_noise=None, reset_noise=None, capture=True):",
          "    def collect(self, *, policy_noise=None, reset_noise=None, capture=True, states=None):")
    patch(5,"""            with self.bound_state():
                for _ in range(trainer.config.steps):
                    self.tick()
""","""            with self.bound_state():
                for _ in range(trainer.config.steps):
                    if states is not None:
                        # Reference state before each step, for the one-step check.
                        states.append((reference_snapshot(self.env),self.observation.clone()))
                    self.tick()
""")
    patch(7,"def validate_statistics(device,*,steps,rollouts,lanes=None,backend='FULL_GRAPH',log_dir=None):",
          """def reference_snapshot(env):
    # collect() has a bool argument named capture; this keeps the state function reachable.
    return capture(env)


def one_step_collect(graph,states,noise,resets,*,capture):
    \"\"\"Advance every step from the reference state of that step (graph: the captured tick).\"\"\"
    trainer=graph.trainer
    graph.policy_noise.copy_(noise)
    graph.reset_noise.copy_(resets)
    if capture and graph.graph is None:
        graph.capture()
    for t,(state,obs) in enumerate(states):
        restore(graph.env,state)
        trainer.obs.copy_(obs)
        graph.seed_buffers()
        graph.index.fill_(t)
        if capture:
            graph.child.replay()
        else:
            with graph.bound_state():
                graph.tick()
        # Adapter counters and fault records accumulate over the rollout as in collect().
        for (obj,key),value in zip(graph.slots,graph.inputs):
            getattr(obj,key).copy_(value)
        for name,groups in graph.diagnostics.items():
            target=getattr(graph.adapter,name)
            for group,row in groups.items():
                for key,val in row.items():
                    target[group][key].copy_(val)
    trainer.obs.copy_(graph.observation)
    graph.adapter.index=len(states)
    cfg=trainer.config
    adv,ret=gae(*(graph.storage[k] for k in ('reward','value','next_value','terminated','truncated')),
                cfg.gamma,cfg.gae)
    return graph.storage,adv,ret


def validate_statistics(device,*,steps,rollouts,lanes=None,backend='FULL_GRAPH',log_dir=None):""")
    patch(7,"""        try:
            ref,adv,ret,_=a.collect(policy_noise=noise,reset_noise=resets,capture=False)
            b.forced_actions.copy_(ref['action'])
            actual,new_adv,new_ret,_=b.collect(policy_noise=noise,reset_noise=resets,
                                              capture=cuda and backend=='FULL_GRAPH')
        except Exception:
""","""        graph_mode=cuda and backend=='FULL_GRAPH'
        states=[]
        try:
            ref,adv,ret,_=a.collect(policy_noise=noise,reset_noise=resets,capture=False,states=states)
            b.forced_actions.copy_(ref['action'])
            # Free-running trajectory: recorded, not a gate.
            traj,traj_adv,traj_ret,_=b.collect(policy_noise=noise,reset_noise=resets,capture=graph_mode)
            try:
                trajectory=dict(passed=True,continuous_state_deviation=compare_and_save(
                    a,b,ref,traj,audit_trace(a,adv,ret),audit_trace(b,traj_adv,traj_ret),
                    initial,noise,resets,folder,f'{backend}_trajectory',i))
            except AssertionError as error:
                trajectory=dict(passed=False,first_difference=str(error))
            # Gate: one step from each reference state.
            restore(optimized.env.env,initial['reference'])
            optimized.env.begin_rollout()
            actual,new_adv,new_ret=one_step_collect(b,states,noise,resets,capture=graph_mode)
            del states
        except Exception:
""")
    # User decision 2026-12-17: each rollout starts both sides from the reference state, so
    # continuous drift stays within one rollout. Drift before the sync is still recorded
    # (final_state_max_abs of the previous rollout).
    patch(7,"""    for i in range(rollouts):
        for learner in (reference,optimized):
            learner.env.begin_rollout()
""","""    for i in range(rollouts):
        if i:
            restore(optimized.env.env,capture(reference.env.env))
            optimized.obs.copy_(reference.obs)
        for learner in (reference,optimized):
            learner.env.begin_rollout()
""")
    # Acceptance (user decision 2026-12-17): PPO inputs/outputs at the existing tolerances plus
    # exact discrete events. Continuous arm/drive/env state is recorded, not a failure: the
    # finite-difference command Jacobian and /h amplify FP64 rounding continuously.
    patch(5,"    'arm':('q','full','velocity','acceleration','brake_ready','brake_age','brake_velocity'),",
          "    'arm':('q','full','velocity','acceleration','brake_ready','brake_age','brake_length','brake_velocity'),")
    patch(7,"""def compare_and_save(a,b,ref,actual,extra_ref,extra_actual,initial,noise,resets,folder,backend,rollout):
    records=[]
""","""DISCRETE_STATE=('arm.brake_ready','arm.brake_age','arm.brake_length','env.entry','env.departing','env.grasped')


def is_discrete_state(name,value):
    return not value.is_floating_point() or name.endswith(DISCRETE_STATE)


def compare_and_save(a,b,ref,actual,extra_ref,extra_actual,initial,noise,resets,folder,backend,rollout):
    records=[]
    deviations=[]
""")
    patch(7,"""        exact=name in ('reason','reset_mask','fault','grasped','new_grasp','collision_after_grasp','entry')
        is_state=name.startswith(('pre_reset.','post_reset.'))
""","""        is_state=name.startswith(('pre_reset.','post_reset.'))
        exact=(name in ('reason','reset_mask','fault','grasped','new_grasp','collision_after_grasp','entry')
               or is_state and is_discrete_state(name,x))
""")
    patch(7,"""        if detail:
            records.append(detail)
    if not records:
        return
""","""        if detail:
            (deviations if is_state and not exact else records).append(detail)
    deviation_summary={d['tensor']:dict(max_absolute_error=d['max_absolute_error'],
                       elements_above_state_tolerance=d['mismatched_elements'],
                       lanes=len(d['affected_lanes'])) for d in deviations}
    if not records:
        return deviation_summary
""")
    patch(7,"""        backend=backend,rollout=rollout,first_detected=records[0],comparisons=records,
""","""        backend=backend,rollout=rollout,first_detected=records[0],comparisons=records,
        continuous_state_deviation=deviation_summary,
""")
    patch(7,"""        compare_and_save(a,b,ref,actual,audit_trace(a,adv,ret),audit_trace(b,new_adv,new_ret),
                         initial,noise,resets,folder,backend,i)
""","""        deviation=compare_and_save(a,b,ref,actual,audit_trace(a,adv,ret),audit_trace(b,new_adv,new_ret),
                                   initial,noise,resets,folder,backend,i)
""")
    patch(7,"""        for group,values in capture(reference.env.env).items():
            actual_state=capture(optimized.env.env)[group]
            for name,value in values.items():
                tolerance=1e-7 if (group,name)==('arm','acceleration') else 1e-8
                torch.testing.assert_close(value,actual_state[name],rtol=0,atol=tolerance)
        rows.append(b_rows)
""","""        final_state={}
        for group,values in capture(reference.env.env).items():
            actual_state=capture(optimized.env.env)[group]
            for name,value in values.items():
                if is_discrete_state(f'{group}.{name}',value):
                    torch.testing.assert_close(value,actual_state[name],rtol=0,atol=0)
                else:
                    error=(value.double()-actual_state[name].double()).abs().nan_to_num(nan=float('inf'))
                    final_state[f'{group}.{name}']=float(error.max()) if error.numel() else 0.
        rows.append(dict(b_rows,continuous_state_deviation=deviation,trajectory=trajectory,
                         final_state_max_abs={k:v for k,v in final_state.items() if v>0}))
""")
    put(7,get(7)+'\n'+(HERE/'diagnostics.py').read_text())
    execution=get(8).replace('forward_v3_3_validation','forward_v3_4_validation').replace(
        '_v3_3_{datetime.now()', '_v3_4_{datetime.now()').replace("'v3_3_validation'","'v3_4_validation'")
    needle="        report['backend_results']=choose_execution(globals())"
    execution=execution.replace(needle,'''        case=Path(ARM_REPLAY_PATH) if ARM_REPLAY_PATH else locate_arm_case()
        if case is None or not case.is_file():
            report['arm_prefix']='Saved fixture not found; set ARM_REPLAY_PATH to run its replay'
        else:
            report['arm_prefix']=replay_arm_case(case,DEVICE,VALIDATION_LOG_DIR)
        report['arm_boundary']=verify_brake_boundary(DEVICE)
        report['gae_fixed_rollout']=verify_fixed_gae(DEVICE)
'''+needle)
    put(8,execution)
    TARGET.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n')
    return TARGET


if __name__=='__main__':
    print(build())
