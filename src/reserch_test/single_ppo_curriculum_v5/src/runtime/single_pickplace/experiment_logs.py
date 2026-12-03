"""Additive, flush-on-write experiment evidence; never changes RNG or policy settings."""
from pathlib import Path
from contextlib import contextmanager
from contextvars import ContextVar
import csv,functools,hashlib,inspect,json,os,platform,resource,sys,time,traceback,unittest,zipfile
import numpy as np
import torch

_ACTIVE=None
_CONTEXT=ContextVar('experiment_log_context',default={})
_OBSERVERS=ContextVar('experiment_log_observers',default=())

def clean(value):
    if isinstance(value,np.generic):return clean(value.item())
    if isinstance(value,dict):return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [clean(v) for v in value]
    if isinstance(value,float) and not np.isfinite(value):return None
    if isinstance(value,Path):return str(value)
    return value

def append_jsonl(path,row):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as stream:stream.write(json.dumps(clean(row),allow_nan=False)+'\n');stream.flush()

def save_json(path,row):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp');temporary.write_text(json.dumps(clean(row),indent=2,allow_nan=False));temporary.replace(path)

def emit(event,**data):
    for observer in _OBSERVERS.get():observer.append({'event':event,**_CONTEXT.get(),**clean(data)})
    if _ACTIVE is not None:_ACTIVE.emit(event,**data)

@contextmanager
def capture_events():
    """Observe existing events in memory; no duplicate simulator instrumentation."""
    rows=[];token=_OBSERVERS.set((*_OBSERVERS.get(),rows))
    try:yield rows
    finally:_OBSERVERS.reset(token)

@contextmanager
def scope(**fields):
    token=_CONTEXT.set({**_CONTEXT.get(),**fields})
    try:yield
    finally:_CONTEXT.reset(token)

def memory_snapshot():
    result={'cpu_peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024}
    try:result['cpu_rss_bytes']=int(Path('/proc/self/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
    except (OSError,ValueError,IndexError):result['cpu_rss_bytes']=None
    try:result['gpu_memory']=[{'device':i,'allocated_bytes':torch.cuda.memory_allocated(i),
      'reserved_bytes':torch.cuda.memory_reserved(i),'peak_allocated_bytes':torch.cuda.max_memory_allocated(i),
      'peak_reserved_bytes':torch.cuda.max_memory_reserved(i)} for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else []
    except Exception as error:result.update(gpu_memory=None,memory_probe_error=str(error))
    return result

def runtime_info():
    import stable_baselines3
    devices=[]
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            try:
                p=torch.cuda.get_device_properties(i);devices.append({'index':i,'name':p.name,'total_memory_bytes':p.total_memory,'compute_capability':[p.major,p.minor]})
            except Exception as error:devices.append({'index':i,'probe_error':str(error)})
    return {'python':platform.python_version(),'platform':platform.platform(),'torch':torch.__version__,
      'sb3':stable_baselines3.__version__,'numpy':np.__version__,'cuda_runtime_built_for_torch':torch.version.cuda,
      'cudnn':torch.backends.cudnn.version(),'cuda_available':torch.cuda.is_available(),'gpus':devices,
      'memory':memory_snapshot()}

class ExperimentLogs:
    def __init__(self,directory):
        self.root=Path(directory).resolve();self.root.mkdir(parents=True,exist_ok=True)
        self.logs=self.root/'experiment_logs';self.logs.mkdir(exist_ok=True);self.extra_directories=[]
        self.archive=self.root.parent/(self.root.name+'_results.zip')
        save_json(self.logs/'runtime.json',runtime_info());self.emit('session_started')
    def include_directory(self,directory):
        directory=Path(directory).expanduser().resolve()
        if directory!=self.root and self.root not in directory.parents and directory not in self.extra_directories:self.extra_directories.append(directory)
        save_json(self.logs/'included_directories.json',[str(p) for p in self.extra_directories])

    def emit(self,event,**data):
        append_jsonl(self.logs/'events.jsonl',{'timestamp_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
          'event':event,**_CONTEXT.get(),**data})
    def export(self):
        # Existing PPO/mixture/benchmark files remain the source of truth.
        # Include partial JSONL and all existing files; no checkpoint reload.
        rows=[];test_results=[];errors=[];cuda_witnesses=[];remaining={'B':[],'C':[]};counts={k:{'requests':0,'base_candidate_attempts':0,'base_candidate_failures':0,'base_failure_reasons':{},'attempts':0,'failed_attempts':0,'failed_template_attempts':0,'failed_geometric_candidates':0,'fallbacks':0,'failure_reasons':{}} for k in 'ABC'}
        path=self.logs/'events.jsonl'
        for line in path.read_text().splitlines() if path.exists() else []:
            try:row=json.loads(line)
            except json.JSONDecodeError:continue # interrupted final write; keep raw file in ZIP
            if row['event']=='base_reset_candidate' and row.get('reset_role')=='base_for_selected_kind' and row.get('requested_kind') in counts:
                counter=counts[row['requested_kind']];counter['base_candidate_attempts']+=1
                if row['status']=='failed':
                    counter['base_candidate_failures']+=1;reason=row.get('reason','unknown')
                    counter['base_failure_reasons'][reason]=counter['base_failure_reasons'].get(reason,0)+1
            if row['event']=='cuda_validation_witnesses':cuda_witnesses.append(row)
            if row['event']=='test_result':test_results.append(row)
            if row['event'] in ('cpu_gpu_error','cpu_scalar_tensor_error'):errors.append(row)
            if row['event'] in ('initial_reset','reset_attempt','reset_failure','relocate_candidate'):
                kind=row.get('requested_kind')
                if kind not in counts:continue
                if row['event']=='reset_attempt':counts[kind]['attempts']+=1
                if row['event'] in ('reset_failure','relocate_candidate') and row.get('status')=='failed':
                    counts[kind]['failed_attempts']+=1
                    counts[kind]['failed_template_attempts' if row['event']=='reset_failure' else 'failed_geometric_candidates']+=1;reason=row.get('reason','unknown')
                    counts[kind]['failure_reasons'][reason]=counts[kind]['failure_reasons'].get(reason,0)+1
                if row['event']=='initial_reset':
                    counts[kind]['requests']+=1;counts[kind]['fallbacks']+=int(row['fallback'])
                    if row['actual_kind'] in remaining:remaining[row['actual_kind']].append(row['remaining_time_s'])
                    rows.append(row)
        save_json(self.logs/'test_results.json',{'results':test_results,'note':'no entry means not executed; skipped does not mean passed'})
        maxima={}
        for row in errors:
            for key,value in row.items():
                if key in ('state_max_errors','physical_max_abs_errors'):
                    for field,number in value.items():maxima[('state_' if key=='state_max_errors' else 'physical_')+field]=max(maxima.get(('state_' if key=='state_max_errors' else 'physical_')+field,0.),number)
                elif isinstance(value,(int,float)) and ('error' in key):maxima[key]=max(maxima.get(key,0.),value)
        save_json(self.logs/'cpu_gpu_errors.json',{'measurements':errors,'maximum_errors':maxima or None,'cuda_comparison_executed':any(r['event']=='cpu_gpu_error' for r in errors)})
        cuda_tests=[r for r in test_results if r.get('cuda_test')]
        status=('not_run' if not cuda_tests else 'failed' if any(r['status'] in ('failed','error') for r in cuda_tests) else 'skipped' if any(r['status']=='skipped' for r in cuda_tests) else 'passed')
        save_json(self.root/'cuda_test_results.json',{'status':status,'tests':cuda_tests,
            'measurements':[r for r in errors if r['event']=='cpu_gpu_error'],'witnesses':cuda_witnesses,
            'maximum_errors':maxima or None,'skip_is_pass':False,
            'coverage_note':'short existing equivalence trajectory and explicit positive/negative witnesses; no claim of exhaustive state-space equivalence'})
        for value in counts.values():value['fallback_rate']=value['fallbacks']/value['requests'] if value['requests'] else None
        save_json(self.logs/'reset_summary.json',{'by_requested_kind':counts,
          'population_note':'all logged stages, including deliberate fault-injection tests; filter events/CSV by test_id/stage for learning-only rates',
          'attempt_levels':'reset_attempt=template attempts (A=one reset); relocate_candidate=internal geometric candidates, failures kept separately in events',
          'remaining_time_seconds':{k:{'count':len(v),'values':v,'min':min(v) if v else None,'max':max(v) if v else None,
             'mean':float(np.mean(v)) if v else None,'quantiles':np.quantile(v,[0,.25,.5,.75,1]).tolist() if v else []} for k,v in remaining.items()}})
        with (self.logs/'initial_states.csv').open('w',newline='') as stream:
            fields=['timestamp_utc','run_directory','stage','test_id','source','evaluation','collect','phase','requested_kind','actual_kind','evaluation_seed','template_id','remaining_time_s','fallback','initial_state_hash']
            writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
        save_json(self.logs/'export_status.json',{'exported_at':time.time(),'archive':str(self.archive),'memory':memory_snapshot(),
          'missing_measurements_are_null_or_skipped':True,'source_of_ppo_metrics':'*/ppo_updates.jsonl',
          'source_of_transitions':'*/rollout_mixture.jsonl','source_of_continuity':'*/phase_continuity.jsonl'})
        temporary=self.archive.with_suffix('.zip.tmp')
        with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED) as archive:
            for p in sorted(self.root.rglob('*')):
                if p.is_file() and not p.is_symlink() and p.suffix!='.tmp':archive.write(p,p.relative_to(self.root))
            for i,directory in enumerate(self.extra_directories):
                for p in sorted(directory.rglob('*')):
                    if p.is_file() and not p.is_symlink() and p.suffix!='.tmp':archive.write(p,Path('included_studies')/str(i)/p.relative_to(directory))
        temporary.replace(self.archive);return self.archive
    def post_cell(self,result):
        error=getattr(result,'error_in_exec',None) or getattr(result,'error_before_exec',None)
        if error is not None:self.emit('cell_failed',error_type=type(error).__name__,reason=str(error),traceback=''.join(traceback.format_exception(type(error),error,error.__traceback__)))
        try:self.export()
        except Exception as error:print('ログZIP更新失敗（元ログは保持）:',error,flush=True)

def start_experiment(directory):
    global _ACTIVE
    # Store IPython hook on the shell, so a bundle reload can unregister it too.
    try:
        from IPython import get_ipython
        ip=get_ipython()
    except ImportError:ip=None
    if ip is not None:
        previous=getattr(ip,'_single_pickplace_log_hook',None)
        if previous is not None:
            try:ip.events.unregister('post_run_cell',previous)
            except ValueError:pass
    _ACTIVE=ExperimentLogs(directory)
    if ip is not None:
        ip._single_pickplace_log_hook=_ACTIVE.post_cell;ip.events.register('post_run_cell',_ACTIVE.post_cell)
    return _ACTIVE

def export_results():
    if _ACTIVE is None:raise RuntimeError('Run the experiment logging initialization cell first')
    return _ACTIVE.export()

def recorded(stage):
    def decorate(fn):
        @functools.wraps(fn)
        def wrapped(*args,**kwargs):
            if _ACTIVE is None:return fn(*args,**kwargs)
            bound=inspect.signature(fn).bind_partial(*args,**kwargs)
            directory=bound.arguments.get('directory')
            with scope(stage=stage,run_directory=str(Path(directory).resolve()) if directory is not None else None):
                emit('stage_started',memory=memory_snapshot());started=time.perf_counter()
                try:
                    value=fn(*args,**kwargs);emit('stage_completed',wall_seconds=time.perf_counter()-started,memory=memory_snapshot());return value
                except BaseException as error:
                    emit('stage_failed',error_type=type(error).__name__,reason=str(error),traceback=traceback.format_exc());raise
                finally:
                    try:_ACTIVE.export()
                    except Exception as export_error:print('ログZIP更新失敗（元ログは保持）:',export_error,flush=True)
        return wrapped
    return decorate

def optimizer_fingerprint(model):
    digest=hashlib.sha256()
    def add(value):
        if torch.is_tensor(value):
            a=value.detach().cpu().contiguous();digest.update(str((a.dtype,tuple(a.shape))).encode());digest.update(a.numpy().tobytes())
        elif isinstance(value,dict):
            for key in sorted(value,key=str):digest.update(str(key).encode());add(value[key])
        elif isinstance(value,(list,tuple)):
            for item in value:add(item)
        else:digest.update(repr(value).encode())
    add(model.policy.optimizer.state_dict());return digest.hexdigest()

def continuity_snapshot(model):
    from .training import model_hash,optimizer_steps
    return {'model_id':id(model),'policy_id':id(model.policy),'optimizer_id':id(model.policy.optimizer),
      'weights_sha256':model_hash(model),'optimizer_sha256':optimizer_fingerprint(model),
      'optimizer_steps':optimizer_steps(model),'training_timesteps':model.num_timesteps,
      'ppo_epoch_counter':model._n_updates,'all_parameters_trainable':all(p.requires_grad for p in model.policy.parameters())}

class JsonTestResult(unittest.TextTestResult):
    def startTest(self,test):
        super().startTest(test);self.context_token=_CONTEXT.set({**_CONTEXT.get(),'test_id':test.id()});emit('test_started',test_id=test.id())
    def stopTest(self,test):
        if hasattr(self,'context_token'):_CONTEXT.reset(self.context_token)
        super().stopTest(test)
    def _record(self,test,status,**fields):emit('test_result',test_id=test.id(),cuda_test='cuda' in test.id().lower(),status=status,**fields)
    def addSuccess(self,test):super().addSuccess(test);self._record(test,'passed')
    def addSkip(self,test,reason):super().addSkip(test,reason);self._record(test,'skipped',reason=reason)
    def addFailure(self,test,err):super().addFailure(test,err);self._record(test,'failed',traceback=self._exc_info_to_string(err,test))
    def addError(self,test,err):super().addError(test,err);self._record(test,'error',traceback=self._exc_info_to_string(err,test))
    def addSubTest(self,test,subtest,err):
        super().addSubTest(test,subtest,err);self._record(subtest,'passed' if err is None else 'failed',traceback=None if err is None else self._exc_info_to_string(err,test))
