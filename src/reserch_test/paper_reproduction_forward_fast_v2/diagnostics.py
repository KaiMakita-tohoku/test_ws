"""Named tensor comparisons and durable CUDA failure reports."""
import traceback

# Position, velocity and acceleration differ by one and two divisions by dt.
# Keep events exact. Physical constraint violation budgets are checked separately.
def comparison_budget(name, tensor):
    if not tensor.is_floating_point():
        return 0., 0.
    if 'parameter' in name:
        return 2e-6, 2e-4
    if 'arm.acceleration' in name:
        return 1e-7, 1e-8
    if name.endswith('arm.velocity'):
        return 2e-9, 1e-9
    if tensor.dtype==torch.float32:
        return 2e-6, 1e-6
    return 1e-8, 0.


class NamedComparison:
    def __init__(self, backend, folder):
        self.backend=backend
        self.folder=Path(folder)
        self.peaks={}
        self.context={}

    def close(self,name,ref,actual):
        atol,rtol=comparison_budget(name,ref)
        detail=dict(name=name,dtype=str(ref.dtype),shape=list(ref.shape),atol=atol,rtol=rtol)
        if ref.is_floating_point() and ref.shape==actual.shape:
            delta=(ref-actual).abs()
            ratio=delta/ref.abs().clamp_min(torch.finfo(ref.dtype).tiny)
            if ref.numel():
                maxima=torch.stack((delta.amax(),ratio.amax())).detach().cpu().tolist()
                detail.update(max_absolute_error=maxima[0],max_relative_error=maxima[1])
                previous=self.peaks.get(name)
                if previous is None or maxima[0]>previous['max_absolute_error']:
                    self.peaks[name]=detail.copy()
        try:
            torch.testing.assert_close(actual,ref,rtol=rtol,atol=atol)
        except AssertionError as exc:
            if ref.shape==actual.shape:
                equal=(torch.isclose(ref,actual,rtol=rtol,atol=atol)
                       if ref.is_floating_point() else ref==actual)
                indexes=(~equal).nonzero()[:32]
                detail['indices']=indexes.cpu().tolist()
                if indexes.numel() and ref.ndim:
                    where=tuple(indexes.T)
                    detail.update(reference=ref[where].cpu().tolist(),actual=actual[where].cpu().tolist())
                elif ref.ndim==0:
                    detail.update(reference=ref.item(),actual=actual.item())
            self.folder.mkdir(parents=True,exist_ok=True)
            path=self.folder/f'{self.backend}_comparison.pt'
            torch.save(dict(detail=detail,reference=clone_tree(ref.cpu()),actual=clone_tree(actual.cpu()),
                            context=self.context),path)
            raise AssertionError(f'{name}: {detail}; replay={path.name}') from exc


def record_failure(folder,backend,phase,exc,*,preset=None):
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    name='_'.join(x for x in (backend,preset,phase) if x is not None)
    path=folder/f'{name}.traceback.txt'
    stack=''.join(traceback.format_exception(type(exc),exc,exc.__traceback__))
    path.write_text(stack)
    return dict(backend=backend,preset=preset,phase=phase,error=repr(exc),traceback=stack,traceback_file=path.name)


def assert_physical_limits(env,extras):
    # These are numerical residual bounds, not relaxed limits in the simulator.
    limits=env.opening.new_tensor((1e-9,1e-9,1e-8))
    if bool((extras['arm_errors']>limits).any()):
        raise AssertionError(f'Arm constraint residual: {extras["arm_errors"].cpu().tolist()}')
    if bool(extras['negative_speed_substeps'].any()):
        raise AssertionError('Negative substep speed')
    if bool((env.drive.velocity[:,0]>env.c.max_speed+1e-12).any()):
        raise AssertionError('Maximum base velocity exceeded')


def diagnostic_cpu_state(env):
    return {group:{key:val.detach().cpu() for key,val in row.items()}
            for group,row in capture(env).items()}


def save_validation_replay(folder,backend,step,states,action,**extra):
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    torch.save(dict(step=step,backend=backend,states=[{g:{k:x.cpu() for k,x in row.items()}
        for g,row in state.items()} for state in states],action=action.cpu(),
        **{name:x.cpu() for name,x in extra.items()}),folder/f'{backend}_replay.pt')


def compare_physics_step(check,a,b,expected,actual):
    for name,x,y in zip(('observation','reward','terminated','truncated','terminal_observation'),
                        expected[:5],actual[:5]):
        check.close('step.'+name,x,y)
    for key in ('base','velocity','ee','joints','opening','object_pose','reason','phase',
                'held','new_normal_grasp','reset_failed','negative_speed_substeps','arm_counts'):
        check.close('step.'+key,expected[-1][key],actual[-1][key])
    if 'entry_before_reset' in expected[-1]:
        check.close('step.entry_before_reset',expected[-1]['entry_before_reset'],actual[-1]['entry_before_reset'])
    original,optimized=capture(a),capture(b)
    for group,values in original.items():
        for key,x in values.items():
            check.close(group+'.'+key,x,optimized[group][key])
    check.close('reset_rng',a.generator.get_state(),b.generator.get_state())
    assert_physical_limits(a,expected[-1])
    assert_physical_limits(b,actual[-1])


def capture_transfer_audit(env):
    """Report Python-visible host transfers during one representative uncaptured step."""
    from torch.utils._python_dispatch import TorchDispatchMode
    copies=[]
    class Transfers(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs=kwargs or {}
            if func in (torch.ops.aten._to_copy.default,torch.ops.aten.copy_.default):
                if func==torch.ops.aten._to_copy.default:
                    src=args[0]
                    dst=kwargs.get('device')
                else:
                    src=args[1]
                    dst=args[0].device
                if isinstance(src,torch.Tensor) and src.device.type=='cpu' and dst is not None and torch.device(dst).type=='cuda':
                    copies.append(dict(operator=str(func),shape=list(src.shape),
                                       stack=''.join(traceback.format_stack(limit=16))))
            return func(*args,**kwargs)
    action=torch.zeros((env.num_envs,4),device=env.device)
    env.drive.time[:env.num_envs//2].fill_(env.c.duration-env.c.dt*.5)
    with Transfers():
        env.step(action,record_fault=True)
    return copies
