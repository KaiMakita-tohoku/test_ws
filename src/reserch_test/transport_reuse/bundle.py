"""Read-only snapshot extraction and scoped in-memory module loading."""
import ast
import hashlib
import importlib.abc
import importlib.util
import json
import linecache
import sys
from pathlib import Path


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def extract(path):
    notebook=json.loads(Path(path).read_text(encoding='utf-8'))
    sources={};packages=set()
    for cell in notebook['cells']:
        if cell['cell_type']!='code':continue
        for node in ast.parse(''.join(cell['source'])).body:
            if not isinstance(node,ast.Expr) or not isinstance(node.value,ast.Call):continue
            call=node.value
            if not isinstance(call.func,ast.Name) or call.func.id!='register':continue
            name,source=map(ast.literal_eval,call.args[:2]);sources[name]=source
            if any(k.arg=='package' and ast.literal_eval(k.value) for k in call.keywords):packages.add(name)
    return sources,packages


def canonical_hashes(sources):
    return {key:hashlib.sha256(value.encode()).hexdigest() for key,value in sources.items()}


def retarget(sources,packages,prefix):
    return ({key.replace('inline_planar',prefix):value.replace('inline_planar',prefix) for key,value in sources.items()},
            {key.replace('inline_planar',prefix) for key in packages})


class BundleLoader(importlib.abc.MetaPathFinder,importlib.abc.Loader):
    def __init__(self,sources,packages):self.sources=sources;self.packages=set(packages)
    def find_spec(self,fullname,path=None,target=None):
        if fullname in self.sources:return importlib.util.spec_from_loader(fullname,self,is_package=fullname in self.packages)
    def create_module(self,spec):return None
    def exec_module(self,module):
        source=self.sources[module.__name__];filename='<reuse-bundle:'+module.__name__+'>'
        module.__file__=filename
        linecache.cache[filename]=(len(source),None,source.splitlines(True),filename)
        exec(compile(source,filename,'exec'),module.__dict__)
    def install(self):sys.meta_path.insert(0,self);return self
    def uninstall(self):
        if self in sys.meta_path:sys.meta_path.remove(self)
        for key in list(sys.modules):
            if key in self.sources:del sys.modules[key]


def adapt_transport(sources):
    """Keep the transport simulator, adding phase clocks and arrival telemetry.

    Absolute physical time is preserved at handoff and captured-state resets.
    Episode origins stay at zero so all methods share the absolute task
    deadline, including time spent grasping. Capture thresholds are unchanged.
    """
    sources=dict(sources)
    key='inline_planar.rl.multi_gpu';s=sources[key]
    replacements=[
        ("'stopped_grasp','out_of_bounds','timeout')","'stopped_grasp','out_of_bounds','timeout','holding_failure')"),
        ('self.time=t(np.zeros(self.n));self.length=', 'self.time=t(np.zeros(self.n));self.episode_origin=t(np.zeros(self.n));self.length='),
        ('self.delivered=self.reason.bool();self.placed=self.reason.bool()', 'self.delivered=self.reason.bool();self.placed=self.reason.bool();self.arrived=self.reason.bool()'),
        ('self.picked_up,self.carrying,self.delivered,self.placed,self.attached_relative', 'self.episode_origin,self.picked_up,self.carrying,self.delivered,self.placed,self.arrived,self.attached_relative'),
        ('(1-self.time/c.duration).clamp_min(0)', '(1-(self.time-self.episode_origin)/c.duration).clamp_min(0)'),
        ('duration=(c.duration-self.time).clamp(0,c.dt)', 'duration=(c.duration-(self.time-self.episode_origin)).clamp(0,c.dt)'),
        ('self.time>=c.duration-1e-9', '(self.time-self.episode_origin)>=c.duration-1e-9'),
        ('transport_gap,supported,transport_potential=goal_state(c,self.object_xy,self.object_yaw)',
         'transport_gap,supported,transport_potential=goal_state(c,self.object_xy,self.object_yaw)\n            self.arrived|=active&self.carrying&supported&~hit&~self.penetration&(self.pose[:,0]>c.workspace[0])&(self.pose[:,0]<c.workspace[1])&(self.pose[:,1]>c.workspace[2])&(self.pose[:,1]<c.workspace[3])'),
    ]
    for old,new in replacements:
        if old not in s:raise RuntimeError('Transport snapshot changed; review phase-clock patch: '+old)
        s=s.replace(old,new,1)
    sources[key]=s
    key='inline_planar.rl.planar_grasp.env';s=sources[key]
    old='            gap,supported,transport_potential=goal_state(c,self.object_xy,self.object_yaw)'
    new=old+"\n            valid_arrival=(self.picked_up and supported and not hit['collision'] and self.gripper.penetration is None and c.workspace[0]<self.drive.base_pose[0]<c.workspace[1] and c.workspace[2]<self.drive.base_pose[1]<c.workspace[3])\n            if valid_arrival:\n                self.arrived=True\n                if getattr(self,'arrival_time',None) is None:self.arrival_time=float(self.drive.time)"
    if old not in s:raise RuntimeError('Review scalar arrival telemetry patch')
    sources[key]=s.replace(old,new,1)
    return sources
