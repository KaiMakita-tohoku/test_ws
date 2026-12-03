import csv,json,math,statistics as st
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent.parent
out=root/'pickup_stability_analysis'
study=next(root.glob('single_ppo_curriculum_v2_20261128_205*/ppo_update_stability'))
def load(p):return json.loads(p.read_text())
def lines(p):return [json.loads(x) for x in p.read_text().splitlines()]
result={}
fig,axs=plt.subplots(3,2,figsize=(13,9),sharex=True)
for c in sorted(study.glob('*/seed_*')):
 name=f'{c.parent.name}/{c.name}'
 updates=lines(c/'stability_updates.jsonl')
 mixture=lines(c/'rollout_mixture.jsonl')
 curve=load(c/'learning_curve.json')
 rows=[]
 for u,m in zip(updates,mixture,strict=True):
  assert u['training_timesteps']==m['training_timesteps']
  metrics=u['metrics']; a=m['mixture_accounting']['by_initial_state']['A']
  rows.append(dict(steps=u['training_timesteps'],training=a,ppo=metrics,reward_per_transition=u['reward_component_mean_per_transition'],mean_action_std_squared_proxy=metrics['train/std']**2))
 n=[r['training']['normal_pickup_count'] for r in rows]
 streak=longest=0
 for k in n:
  streak=0 if k else streak+1
  longest=max(streak,longest)
 evaluation=[dict(steps=x['training_timesteps'],**x['independent_evaluation']['pickup_probe']['metrics']) for x in curve]
 result[name]=dict(rollouts=rows,evaluation=evaluation,positive_rollouts=sum(k>0 for k in n),positive_rollout_fraction=sum(k>0 for k in n)/len(n),longest_zero_streak=longest,trailing_zero_streak=streak,positive_rollout_steps=[r['steps'] for k,r in zip(n,rows) if k],success_count=sum(n))
 print(name,sum(n),result[name]['positive_rollouts'],longest,streak,[(e['steps'],e['normal_pickup_rate']) for e in evaluation if e['normal_pickup_rate']])
 series=[n,[e['normal_pickup_rate'] for e in evaluation],[r['ppo']['train/std'] for r in rows],[r['training']['timeout_rate'] for r in rows],[r['training']['episode_return_mean'] for r in rows],[r['ppo']['train/approx_kl'] for r in rows]]
 for i,(ax,ys) in enumerate(zip(axs.flat,series)):
  ax.plot([e['steps'] for e in evaluation] if i==1 else [r['steps'] for r in rows],ys,label=name)
for ax,title in zip(axs.flat,['Stochastic training pickups per rollout','Deterministic evaluation pickup rate','Gaussian mean action std','Training timeout fraction','Training completed episode return','Approximate KL']):
 ax.set_title(title);ax.grid(alpha=.25)
axs[0,0].legend(fontsize=7)
for ax in axs[-1]:ax.set_xlabel('Training transitions')
fig.tight_layout();fig.savefig(out/'rollout_diagnostics.png',dpi=150)
(out/'ppo_stability_detailed_analysis.json').write_text(json.dumps(result,indent=2,allow_nan=False))
for name in ['baseline/seed_42','baseline/seed_142']:
 e=result[name]['evaluation'];print(name,[(x['steps'],x['episode_return_mean'],x['termination_counts']) for x in [e[0],e[-1]]]);print(e[0]['episode_reward_component_mean'],e[-1]['episode_reward_component_mean'])
