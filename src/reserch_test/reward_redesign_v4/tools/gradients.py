"""R2 fixed score slices, local finite differences, and measured initial scores."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from check import activate,ROOT

a=activate()
from single_pickplace.transport import TransportEnv,Reward
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.state import dump
c=TwistConfig(**a['config'])
x=np.linspace(0,2,401)
theta=np.linspace(0,np.pi,len(x))
sigmoid=lambda x:1/(1+np.exp(-x))
terms={
    'base (yaw error zero)':(x,lambda d:8*np.exp(-d/.45),.01),
    'EE entry-point distance':(x,lambda d:8*np.exp(-d/.25),.01),
    'orientation at 1.293 m':(theta,lambda angle:3*np.exp(-1.293/.18)*(1+np.cos(angle))/2,np.pi/180),
    'insertion (lateral zero)':(x,lambda d:5*sigmoid(d/.012)*np.exp(-np.abs(d)/.11),.01),
    'insertion lateral at x=0.04':(x,lambda y:5*sigmoid(.04/.012)*np.exp(-.04/.11-(y/(.02+.18*.04))**2),.01),
}
fig,axes=plt.subplots(len(terms),3,figsize=(11,11))
for (name,(axis,fn,step)),row in zip(terms.items(),axes):
 score=fn(axis)
 row[0].plot(axis,score);row[0].set_ylabel(name)
 row[1].plot(axis,np.gradient(score,axis))
 row[2].plot(axis,fn(np.maximum(0,axis-step))-score)
for ax,title in zip(axes[0],['Score','Local derivative','1 cm / 1 degree improvement']):
 ax.set_title(title)
fig.tight_layout()
fig.savefig(ROOT/'r2_gradients.png',dpi=150)
env=TransportEnv(c,20,'cpu',a['region'],Reward(variant='R2'),auto_reset=False,evaluation=True)
try:
 env._reset_indices(list(range(20)),list(range(20000,20020)))
 scores=env._progress_scores().cpu().numpy()
 report=dict(initial_scores=scores.tolist(),mean_initial_scores=scores.mean(0).tolist(),
             initial_ee_m=env.relative_cache.norm(dim=-1).cpu().tolist(),
             far_field_improvements={n:float(fn(1.293-step)-fn(1.293)) for n,(_,fn,step) in terms.items()})
finally:env.close()
env=TransportEnv(c,1,'cpu',None,Reward(variant='R3'),auto_reset=False)
report['sampled_arm_root_body_m']=env.arm_root.cpu().tolist()
report['sampled_arm_max_reach_m']=env.arm_max_reach
env.close()
dump(ROOT/'gradient_analysis.json',report)
