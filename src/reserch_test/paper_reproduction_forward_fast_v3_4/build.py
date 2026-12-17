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
