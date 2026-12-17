"""Preserve v3.1 and generate the standalone statistics audit Notebook."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'reproduction_C_inequality_retreat_auto_forward_fast_v3_1_gpu.ipynb'
TARGET=HERE.parent/'reproduction_C_inequality_retreat_auto_forward_fast_v3_2_gpu.ipynb'


def build():
    notebook=json.loads(SOURCE.read_text())
    cells=notebook['cells']
    def read(i): return ''.join(cells[i]['source'])
    def write(i,s):
        cells[i]['source']=s.splitlines(keepends=True)
        if cells[i]['cell_type']=='code':
            compile(s,f'cell {i}','exec')
            cells[i].update(execution_count=None,outputs=[])
    def patch(i,old,new):
        s=read(i)
        if s.count(old)!=1:
            raise ValueError(old)
        write(i,s.replace(old,new))

    write(0,'# C-IR-Auto-Forward v3.2｜ガイドなしベースラインの再取得\n\nCUDAと通常サイズの統計照合を通過後、新規方策で学習します。\n')
    write(1,read(1)+'\nRUN_STATISTICS_VALIDATION = True\nRUN_STANDARD_STATISTICS_VALIDATION = True\n')
    # The captured comparator inputs must outlive the graph. Keep allocations
    # out of begin_rollout, which runs again before every replay.
    s=read(5)
    begin=s.index('    def begin_rollout(self):')
    reset=s.index('    def reset(self,seed):',begin)
    original=s[begin:reset]
    constants='\n'.join(l for l in original.splitlines() if any(k in l for k in
                         ('self.reason_categories=','self.grasp_categories=','self.speed_bins=')))
    s=s[:begin]+original.replace(constants+'\n','')+s[reset:]
    s=s.replace('        self.begin_rollout()\n\n    def begin_rollout',
                '        env=self.env\n'+constants+'\n        self.audit_events=False\n        self._init_rollout_buffers()\n        self.begin_rollout()\n\n    def _init_rollout_buffers')
    s=s.replace('        self.before_fault=capture(env)\n        self.after_fault=capture(env)\n        self.rollout_start=capture(env)\n        self.rollout_rng=env.generator.get_state()\n        self.index=0',
                '        self.before_fault=capture(env)\n        self.after_fault=capture(env)')
    patch_point='    def reset(self,seed):\n'
    s=s.replace(patch_point,'''    def begin_rollout(self):
        self.stats.zero_()
        for name in ('arm_counts','arm_errors','histogram','events','fault_code',
                     'fault_action','grasp_speed_sum','negative_speed_substeps','gripper_counts'):
            getattr(self,name).zero_()
        self.fault_step.fill_(-1)
        self.minimum_speed.fill_(float('inf'))
        self.rollout_start=capture(self.env)
        self.rollout_rng=self.env.generator.get_state()
        for group,values in self.rollout_start.items():
            for key,value in values.items():
                self.before_fault[group][key].copy_(value)
                self.after_fault[group][key].copy_(value)
        self.index=0

'''+patch_point)
    s=s.replace('        self.minimum_speed=torch.minimum(self.minimum_speed,extras[\'min_speed\'].amin())',
                "        self.minimum_speed.copy_(torch.minimum(self.minimum_speed,extras['min_speed'].amin()))")
    s=s.replace('        self.arm_errors=torch.maximum(self.arm_errors,extras[\'arm_errors\'])',
                "        self.arm_errors.copy_(torch.maximum(self.arm_errors,extras['arm_errors']))")
    s=s.replace('                    target[group][key]=torch.where(mask,value,target[group][key])',
                '                    buf=target[group][key]\n                    buf.copy_(torch.where(mask,value,buf))')
    for target in ('fault_code','fault_step','fault_action'):
        start=f'        self.{target}=torch.where('
        lines=s.splitlines(keepends=True)
        s=''.join(l.replace(start,f'        self.{target}.copy_(torch.where(').rstrip() + ')\n'
                  if l.startswith(start) else l for l in lines)
    s=s.replace('        self.index=self.index+1\n        return obs,reward', '''        if self.audit_events:
            self.last_event=torch.stack(tuple(x.to(torch.float64) for x in (
                done,reason,extras['new_normal_grasp'],extras['grasped'],after,extras['phase'],
                extras['pick_speed'],extras['stopped_seconds'],extras['time'],code,
                extras['reset_failed'])),dim=-1)
        self.index=self.index+1
        return obs,reward''')
    s=s.replace('        self.slots=state_slots(self.env)+', '''        self.event_tape=(torch.empty((steps,lanes,len(TRACE_NAMES)),device=device,dtype=torch.float64)
                         if self.adapter.audit_events else None)
        self.slots=state_slots(self.env)+''')
    s=s.replace('        self.observation.copy_(future)','''        if self.event_tape is not None:
            self.event_tape.index_copy_(0,self.index,self.adapter.last_event.unsqueeze(0))
        self.observation.copy_(future)''')
    s=s.replace('        self.graph=None\n\n    @contextmanager',
                '        self.graph=None\n        self.forced_actions=None\n\n    @contextmanager')
    s=s.replace('        action=mean+std*noise','''    '''.rstrip()+'''        action=mean+std*noise
        if self.forced_actions is not None:
            action=torch.index_select(self.forced_actions,0,self.index)[0]''')
    # In-place diagnostic updates can make source and destination the same tensor.
    s=s.replace('                    dest.copy_(source[group][key])\n                    source[group][key]=dest',
                '                    if source[group][key] is not dest:\n                        dest.copy_(source[group][key])\n                        source[group][key]=dest')
    s=s.replace('            update_start=perf_counter()', '''            try:
                check_rollout_statistics(trainer.env,storage)
            except RuntimeError:
                trainer.env.save_fault(trainer,out,storage)
                (out/'fault_diagnostics.json').write_text(json.dumps(diagnostics,indent=2))
                raise
            update_start=perf_counter()''')
    s=s.replace("    if not ctx.get('TRAINING_SMOKE_PASSED'):",
                "    if not ctx.get('STANDARD_STATISTICS_PASSED'):\n        raise RuntimeError('通常サイズのCUDA統計照合を先に通過してください')\n    if not ctx.get('TRAINING_SMOKE_PASSED'):")
    write(5,s+'\n'+(HERE/'rollout_statistics.py').read_text())
    write(7,read(7)+'\n'+(HERE/'validation.py').read_text())
    patch(8,'TRAINING_SMOKE_PASSED=False','TRAINING_SMOKE_PASSED=False\nSTANDARD_STATISTICS_PASSED=False')
    patch(8,"Path('forward_v3_1_validation')","Path('forward_v3_2_validation')")
    patch(8,"        if RUN_TRAINING:\n            try:",'''        if RUN_STATISTICS_VALIDATION:
            report['stats_short']=validate_statistics(DEVICE,steps=4,rollouts=3)
        if RUN_STANDARD_STATISTICS_VALIDATION:
            report['stats_full']=validate_statistics(DEVICE,steps=50,rollouts=3)
            full=report['stats_full']
            STANDARD_STATISTICS_PASSED=(full['captured'] and full['lanes']==1024
                                        and full['steps']==50 and len(full['rollouts'])==3)
            if not STANDARD_STATISTICS_PASSED:
                raise RuntimeError('通常サイズのCUDA統計照合が完了していません')
        if RUN_TRAINING:
            if not STANDARD_STATISTICS_PASSED:
                raise RuntimeError('本学習には通常サイズのCUDA統計照合が必要です')
            try:''')
    patch(8,"f'{TASK_MODE}_{TRAINING_PRESET}_{datetime.now():", 
          "f'{TASK_MODE}_{TRAINING_PRESET}_v3_2_{datetime.now():")
    TARGET.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n')
    return TARGET


if __name__=='__main__':
    print(build())
