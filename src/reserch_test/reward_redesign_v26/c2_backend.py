"""Explicit per-environment backend choice for the joint-target TwistArm."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from types import FunctionType
import platform
import sys

import numpy as np

KERNEL_SOURCE = Path(__file__).resolve().parent.parent/'performance_v25_c2'/'optimized'/'kernels.py'


@lru_cache(maxsize=1)
def implementation():
    from importlib.util import spec_from_file_location, module_from_spec
    from numba import njit
    from single_pickplace.rl.planar_grasp import twist_arm, twist_kinematics
    spec = spec_from_file_location('v26_verified_p2', KERNEL_SOURCE)
    kernels = module_from_spec(spec)
    sys.modules[spec.name] = kernels
    spec.loader.exec_module(kernels)
    evaluate = njit(fastmath=False)(kernels.evaluate)
    extrema = njit(fastmath=False)(kernels.extrema)
    interval_coefficients = njit(fastmath=False)(kernels.interval_coefficients)
    reference = twist_arm.Quintic
    interval = twist_arm.I

    class NumbaPlan(reference):
        def __init__(self,*args):
            super().__init__(*args)
            self._seal()

        def _seal(self):
            # A bytes-backed array cannot be made writable with setflags().
            super().__setattr__('coeff',np.frombuffer(self.coeff.tobytes(),dtype=np.float64).reshape(6,3))
            super().__setattr__('_sealed',True)

        def __setattr__(self,key,value):
            if getattr(self,'_sealed',False) and key in ('coeff','duration','_sealed'):
                raise AttributeError('A certified plan has immutable coefficients and duration')
            super().__setattr__(key,value)

        def __deepcopy__(self,memo):
            clone = type(self).__new__(type(self))
            clone.__setstate__(self.__getstate__())
            memo[id(self)] = clone
            return clone

        def __getstate__(self):
            return dict(coeff=self.coeff.copy(),duration=self.duration,goal=self.goal.copy())

        def __setstate__(self,state):
            if getattr(self,'_sealed',False):
                raise AttributeError('Cannot restore into an existing certified plan')
            self.__dict__.update(state)
            self._seal()

        def at(self,time):
            x = np.clip(time/self.duration,0,1)
            powers = np.array([x**i for i in range(6)])
            return tuple(evaluate(kernels.coefficients(self),powers,self.duration,self.duration**2))

        def bounds(self,start,end):
            roots,counts,_,powers = kernels.root_data(self,reference.bounds)
            bounds = extrema(kernels.coefficients(self),roots,counts,powers,start/self.duration,end/self.duration)
            return [[interval.rounded(*pair) for pair in group] for group in bounds]

    def with_plan_factory(method):
        # Reuse the original creation, candidate ordering and reset/braking
        # code with a private namespace. No original module/class is mutated.
        if 'Quintic' not in method.__code__.co_names or method.__closure__:
            raise RuntimeError('Unsupported upstream Quintic factory')
        namespace = dict(method.__globals__,Quintic=NumbaPlan)
        return FunctionType(method.__code__,namespace,method.__name__,method.__defaults__)

    class NumbaArm(twist_arm.TwistArm):
        reset = with_plan_factory(twist_arm.TwistArm.reset)
        replan = with_plan_factory(twist_arm.TwistArm.replan)

    def enable(arm):
        if type(arm) is not twist_arm.TwistArm or arm.plan is not None:
            raise RuntimeError('Backend must be chosen before a new joint-target episode')
        backend_arm = NumbaArm.__new__(NumbaArm)
        backend_arm.__dict__.update(arm.__dict__)
        base_coefficients = arm.kin.coefficients

        def pack(basis):
            return np.asarray([(x.lo,x.hi,1.) if isinstance(x,interval) else (x,x,0.) for x in basis])

        @lru_cache(maxsize=128)
        def coefficients(s,t,ds=0,dt=0):
            if not isinstance(s,interval) or not isinstance(t,interval):
                return base_coefficients(s,t,ds,dt)
            bounds = interval_coefficients(backend_arm.kin.coeff,pack(twist_kinematics.basis(s,ds)),
                                           pack(twist_kinematics.basis(t,dt)))
            return [interval(*row) for row in bounds]

        backend_arm.kin.coefficients = coefficients
        return backend_arm

    return reference, NumbaPlan, enable


def manifest(name, warm_seconds=0.):
    import torch
    from single_pickplace.rl.planar_grasp import twist_arm, twist_kinematics, intervals
    result = dict(name=name,version='v26-c2-p2.1',python=platform.python_version(),
                  numpy=np.__version__,fastmath=False,torch_threads=torch.get_num_threads(),
                  source_sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in
                      (Path(__file__),KERNEL_SOURCE,*(Path(m.__file__) for m in (twist_arm,twist_kinematics,intervals)))},
                  warm_seconds=warm_seconds)
    if name=='numba':
        import numba
        result.update(numba=numba.__version__,numba_threads=numba.get_num_threads())
    return result


def configure(env,name):
    if name not in ('reference','numba'):
        raise ValueError('C2_BACKEND must be reference or numba')
    started = perf_counter()
    if name=='numba':
        if env.arm_certifier is not None:
            raise RuntimeError('Numba requires the CPU joint-target certifier')
        _,plan_type,enable=implementation()
        for lane in env.references:
            lane.arm=enable(lane.arm)
        arm=env.references[0].arm
        q=arm.reference.q
        zero=np.zeros_like(q)
        warm=plan_type(q,zero,zero,q+.001,1.)
        warm.at(.5)
        warm.bounds(0.,1.)
        arm.certify(warm)
    env.c2_backend=manifest(name,perf_counter()-started if name=='numba' else 0.)
    return env
