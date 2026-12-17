"""Generate the diagnostics-only v3.3 Notebook while preserving v3.2."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'reproduction_C_inequality_retreat_auto_forward_fast_v3_2_gpu.ipynb'
TARGET=HERE.parent/'reproduction_C_inequality_retreat_auto_forward_fast_v3_3_gpu.ipynb'


def build():
    nb=json.loads(SOURCE.read_text())
    cells=nb['cells']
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

    put(0,'# C-IR-Auto-Forward v3.3｜通常サイズのCUDA比較\n\n学習は既定で無効。失敗時も再現データとsummary ZIPを保存します。\n')
    put(1,get(1).replace('RUN_TRAINING = True','RUN_TRAINING = False').replace(
        'RUN_EVALUATION = True','RUN_EVALUATION = False').replace('GENERATE_VIDEOS = True','GENERATE_VIDEOS = False'))
    patch(4,'''        self.reset_noise.copy_(torch.rand(self.reset_noise.shape,device=env.device,
                                          dtype=torch.float64,generator=env.generator)*2-1)''',
          '''        supplied=getattr(env,'rollout_reset_noise',None)
        if supplied is None:
            supplied=torch.rand(self.reset_noise.shape,device=env.device,
                                dtype=torch.float64,generator=env.generator)*2-1
        self.reset_noise.copy_(supplied)''')

    patch(4,'            slots = state_slots(env)\n            original',
          '            slots = state_slots(env)\n            self.slots=slots\n            original')
    patch(4,'        self.action.copy_(action)\n        supplied=',
          '''        # A caller may have restored state or copied it into different buffers.
        # Adopt its latest values before replay and publish the recurrent graph slots.
        for (obj,key),slot in zip(self.slots,self.inputs):
            current=getattr(obj,key)
            if current is not slot:
                slot.copy_(current)
                setattr(obj,key,slot)
        self.action.copy_(action)
        supplied=''')
    patch(5,'        self.audit_events=False','        self.audit_events=False\n        self.audit_physics=False')
    patch(5,'        self.index=self.index+1\n        return obs,reward', '''        if self.audit_physics:
            self.last_physics=physics_snapshot(self.env,extras['before_reset'],final,obs)
        self.index=self.index+1
        return obs,reward''')
    patch(5,'        self.slots=state_slots(self.env)+', '''        self.physics_tape={}
        if self.adapter.audit_physics:
            layout=physics_snapshot(self.env,capture(self.env),trainer.obs,trainer.obs)
            self.physics_tape={name:torch.empty((steps,*value.shape),device=device,dtype=value.dtype)
                               for name,value in layout.items()}
        self.slots=state_slots(self.env)+''')
    patch(5,'        self.observation.copy_(future)', '''        for name,buffer in self.physics_tape.items():
            buffer.index_copy_(0,self.index,self.adapter.last_physics[name].unsqueeze(0))
        self.observation.copy_(future)''')
    put(5,get(5)+'''

PHYSICS_TRACE_FIELDS={
    'drive':('pose','velocity'),
    'arm':('q','full','velocity','acceleration','brake_ready','brake_age','brake_velocity'),
    'env':('opening','object_pose','entry','departing','grasped','grasp_base','phi'),
}

def physics_snapshot(env,before_reset,terminal,next_obs):
    result=dict(terminal_obs=terminal,next_obs=next_obs)
    for group,obj in (('drive',env.drive),('arm',env.arm),('env',env)):
        for name in PHYSICS_TRACE_FIELDS[group]:
            result[f'pre_reset.{group}.{name}']=before_reset[group][name]
            result[f'post_reset.{group}.{name}']=getattr(obj,name)
    return result
''')
    valid=get(7)
    i=valid.index('def validate_statistics(device,')
    put(7,valid[:i]+(HERE/'validation.py').read_text())

    execution=get(8).replace('forward_v3_2_validation','forward_v3_3_validation').replace(
        "_v3_2_{datetime.now()","_v3_3_{datetime.now()")
    i=execution.index("        if RUN_STATISTICS_VALIDATION:")
    j=execution.index("        if RUN_TRAINING:",i)
    execution=execution[:i]+'''        if RUN_STATISTICS_VALIDATION:
            report['stats_short']=validate_statistics(DEVICE,steps=4,rollouts=3,
                                                       log_dir=VALIDATION_LOG_DIR)
        if RUN_STANDARD_STATISTICS_VALIDATION:
            report['stats_stages']=[]
            for lanes in (64,256,1024):
                for validation_backend in ('COMPILE','COMPILE_GRAPH','FULL_GRAPH'):
                    import gc
                    gc.collect()
                    torch.cuda.empty_cache()
                    print(f'Statistics parity: {validation_backend}, {lanes} environments')
                    report['stats_stages'].append(validate_statistics(
                        DEVICE,lanes=lanes,steps=50,rollouts=3,backend=validation_backend,
                        log_dir=VALIDATION_LOG_DIR))
            full=report['stats_stages'][-1]
            report['stats_full']=full
            STANDARD_STATISTICS_PASSED=(full['captured'] and full['lanes']==1024
                                        and full['steps']==50 and len(full['rollouts'])==3)
            if not STANDARD_STATISTICS_PASSED:
                raise RuntimeError('通常サイズのCUDA統計照合が完了していません')
'''+execution[j:]
    execution=execution.replace("    finally:\n        (VALIDATION_LOG_DIR/'execution.json').write_text(json.dumps(report,indent=2))",
        '''    except Exception as exc:
        report['validation_error']=record_failure(VALIDATION_LOG_DIR,BACKEND,'v3_3_validation',exc)
        (VALIDATION_LOG_DIR/'execution.json').write_text(json.dumps(report,indent=2))
        if EXPORT_RESULTS:
            archive=VALIDATION_LOG_DIR.with_name(VALIDATION_LOG_DIR.name+'_summary.zip')
            with ZipFile(archive,'w',ZIP_DEFLATED) as z:
                for file in sorted(VALIDATION_LOG_DIR.iterdir()):
                    if file.is_file() and file.suffix in ('.json','.txt'):
                        z.write(file,file.name)
            print(f'Diagnostics: {VALIDATION_LOG_DIR}; summary: {archive}')
        raise
    finally:
        (VALIDATION_LOG_DIR/'execution.json').write_text(json.dumps(report,indent=2))''')
    put(8,execution)
    TARGET.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n')
    return TARGET


if __name__=='__main__':
    print(build())
