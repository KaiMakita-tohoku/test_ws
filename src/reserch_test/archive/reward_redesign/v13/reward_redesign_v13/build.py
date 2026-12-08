"""Build v13 by extending the immutable v12 runtime bundle."""
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NOTEBOOK = ROOT/'planar_grasp_colab_single_ppo_reward_redesign_v13.ipynb'


def substitute(source, old, new, count=1):
    assert source.count(old)==count, old
    return source.replace(old,new)


def build():
    base = ROOT if (ROOT/'reward_redesign_v12').is_dir() else ROOT/'archive/reward_redesign/v12'
    archive,bootstrap = runpy.run_path(str(base/'reward_redesign_v12/tools/build_notebook.py'))['bundle']()
    sources = archive['sources']
    sources['single_pickplace.extension'] = (base/'v12_d_extension/extension.py').read_text()
    for file in ('distance','integration','validation_v13','archive_analysis'):
        sources[f'single_pickplace.{file}'] = (HERE/f'{file}.py').read_text()
    transport = sources['single_pickplace.transport']
    transport = substitute(transport,'capture_trace=False,**kwargs','capture_trace=False,distance_mode="D0",**kwargs')
    transport = substitute(transport,'        self.capture_trace=capture_trace','        self.distance_mode=distance_mode\n        self.capture_trace=capture_trace')
    transport = substitute(transport,'        self.grasp_limits=bounds(self.c)','''        self.grasp_limits=bounds(self.c)
        if self.distance_mode!="D0":
            from .distance import DistanceMetric
            self.distance_metric=DistanceMetric(self.c,self.distance_mode,device=g.device,dtype=g.dtype)
            if not self.distance_metric.available:
                raise ValueError('No valid approach region for the configured gripper and catalog object')''')
    transport = substitute(transport,'grasp_distance(self.relative_cache[ids],self.grasp_limits)','self._grasp_distance(self.relative_cache[ids])')
    transport = substitute(transport,'grasp_distance(self.relative_cache,self.grasp_limits)','self._grasp_distance(self.relative_cache)')
    transport = substitute(transport,'grasp_distance(self.relative_cache[index],self.grasp_limits)','self._grasp_distance(self.relative_cache[index])')
    transport = substitute(transport,'    def _reset_indices(','''    def _grasp_distance(self, relative):
        if self.distance_mode=="D0":
            return grasp_distance(relative,self.grasp_limits)
        return self.distance_metric(relative)

    def _reset_indices(''')
    transport = substitute(transport,'    def _grasp_distance(self, relative):','''    def calibration_observation(self, observation):
        if self.distance_mode!="D0":
            observation=observation.copy()
            observation[:,-1]=(grasp_distance(self.relative_cache,self.grasp_limits)/3).clamp(0,3).cpu().numpy()
        return observation

    def _grasp_distance(self, relative):''')
    transport = substitute(transport,'        self.step_positive=zero(6)',
                           '        self.step_positive=zero(6)\n        self.distance_reward_audit=zero(2)')
    transport = substitute(transport,'        self.step_positive.zero_()',
                           '        self.step_positive.zero_()\n        self.distance_reward_audit.zero_()')
    transport = substitute(transport,'                    shaped[:,1]+=v11_payment',
                           '''                    shaped[:,1]+=v11_payment
                    if self.capture_trace:
                        self.distance_reward_audit[:,0]+=r.linear_ee*new*pre*active
                        self.distance_reward_audit[:,1]+=v11_payment*active''')
    transport = substitute(transport,'            info.update(v11_audit=',
                           '''            info.update(distance_record_reward=float(self.distance_reward_audit[index,0]),
                        distance_deviation_reward=float(self.distance_reward_audit[index,1]),v11_audit=''' )
    sources['single_pickplace.transport'] = transport
    sources['single_pickplace.training'] = substitute(sources['single_pickplace.training'],
        '        obs=model.policy.obs_to_tensor(env.reset())[0]', '''        observation=env.reset()
        if hasattr(env,'calibration_observation'):
            observation=env.calibration_observation(observation)
        obs=model.policy.obs_to_tensor(observation)[0]''')
    workflow = sources['single_pickplace.workflow']
    workflow = substitute(workflow,'def evaluate(model,config,region,reward,sensors,seeds,device):',
                         'def evaluate(model,config,region,reward,sensors,seeds,device,distance_mode="D0"):')
    before,evaluation = workflow.split('def evaluate(model,config,region,reward,sensors,seeds,device,distance_mode="D0"):',1)
    evaluation = substitute(evaluation,'env=setup_env(config,1,device,region,reward,sensors,auto_reset=False,evaluation=True,capture_trace=True)',
                         'env=setup_env(config,1,device,region,reward,sensors,auto_reset=False,evaluation=True,capture_trace=True,distance_mode=distance_mode)')
    workflow = before+'def evaluate(model,config,region,reward,sensors,seeds,device,distance_mode="D0"):'+evaluation
    workflow = substitute(workflow,'smoke=False,sde_freq=0):','smoke=False,sde_freq=0,distance_mode="D0",diagnostics_factory=TransportDiagnostics):')
    workflow = substitute(workflow,'return setup_env(c,n,dev,region,reward,sensors,**options)',
                         'return setup_env(c,n,dev,region,reward,sensors,distance_mode=distance_mode,capture_trace=True,**options)')
    workflow = substitute(workflow,'evaluate(model,c,region,reward,sensors,seeds,dev)','evaluate(model,c,region,reward,sensors,seeds,dev,distance_mode)')
    workflow = substitute(workflow,'dict(reward=asdict(reward),sensors=asdict(sensors),rng_seed=seed,',
                         'dict(reward=asdict(reward),sensors=asdict(sensors),rng_seed=seed,distance_mode=distance_mode,')
    workflow = substitute(workflow,'diagnostics_factory=TransportDiagnostics,sde_freq=sde_freq','diagnostics_factory=diagnostics_factory,sde_freq=sde_freq')
    workflow = substitute(workflow,"            closest=min(trace,key=lambda a:a['grasp_distance_m'])",'''            from .validation_v13 import near_episode_metrics
            approach=near_episode_metrics(trace)
            closest=min(trace,key=lambda a:a['grasp_distance_m'])''')
    workflow = substitute(workflow,"            row=dict(trace[-1],evaluation_seed=seed,",'''            row=dict(trace[-1],near_contact=approach,evaluation_seed=seed,''')
    sources['single_pickplace.workflow'] = workflow
    for name,code in sources.items():
        compile(code,name,'exec')
    loader = ("import json\nARCHIVE=json.loads("+repr(json.dumps(archive))+")\n"
              "_loader={}\nexec(ARCHIVE['loader'],_loader)\n"
              "_loader['NotebookBundleLoader'](ARCHIVE['sources'],ARCHIVE['packages']).install()\n")
    cells=[]
    for i,source in enumerate((bootstrap,loader,(HERE/'cell.py').read_text())):
        compile(source,f'v13 cell {i}','exec')
        cells.append(dict(id=f'v13-{i}',cell_type='code',metadata={},outputs=[],execution_count=None,source=source.splitlines(True)))
    NOTEBOOK.write_text(json.dumps(dict(nbformat=4,nbformat_minor=5,cells=cells,
        metadata={'kernelspec':{'name':'python3','language':'python','display_name':'Python 3'}}),ensure_ascii=False))


if __name__=='__main__':
    build()
