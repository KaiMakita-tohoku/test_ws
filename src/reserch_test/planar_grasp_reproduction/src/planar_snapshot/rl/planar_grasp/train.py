"""Fresh single-actor PPO only. Never loads demonstrations or old policies."""
import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
import numpy as np
from .config import load
from .env import PlanarGraspEnv
from .evaluate import evaluate


def make_fresh_ppo(env,config,device='auto',tensorboard_log=None):
    """The sole training-model construction path. No checkpoint input/load."""
    from stable_baselines3 import PPO
    c=config
    return PPO('MlpPolicy',env,learning_rate=c.learning_rate,n_steps=c.n_steps,batch_size=c.batch_size,
        n_epochs=c.n_epochs,gamma=c.gamma,clip_range=c.clip_range,seed=c.seed,device=device,
        tensorboard_log=tensorboard_log,policy_kwargs={'net_arch':dict(pi=[64,64],vf=[64,64])},verbose=1)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config');p.add_argument('--output',required=True)
    p.add_argument('--timesteps',type=int,required=True);p.add_argument('--device',default='auto')
    p.add_argument('--selection-seed',type=int,default=1000,help='first fixed model-selection seed; separate from final test seeds')
    a=p.parse_args()
    if a.timesteps<1:p.error('positive timesteps required')
    import torch
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor
    torch.set_num_threads(1);c=load(a.config);out=Path(a.output);out.mkdir(parents=True,exist_ok=False);c.save(out/'config.json')
    env=Monitor(PlanarGraspEnv(c),str(out/'monitor.csv'),info_keywords=('success','collision','grasp_speed_m_s'))
    model=make_fresh_ppo(env,c,a.device,str(out/'tensorboard'))
    initial={'initialization':'fresh_random','source_model':None,'resume':False,'initial_num_timesteps':model.num_timesteps,
        'training_seed':c.seed,'selection_seeds':list(range(a.selection_seed,a.selection_seed+c.eval_episodes)),
        'requested_timesteps':a.timesteps,'expected_rollout_rounded_timesteps':int(np.ceil(a.timesteps/c.n_steps)*c.n_steps),
        'observation_shape':list(model.observation_space.shape),'action_shape':list(model.action_space.shape),
        'grasp_rule':'instant_front_entry','config':asdict(c)}
    (out/'initialization.json').write_text(json.dumps(initial,indent=2),encoding='utf-8')
    class Callback(BaseCallback):
        def __init__(self):super().__init__();self.best=(-1.,-np.inf);self.next_evaluation=c.eval_freq
        def assess(self):
            # Evaluation must not consume the training policy's random stream.
            rng=torch.get_rng_state();cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            try:metrics=evaluate(self.model,c,range(a.selection_seed,a.selection_seed+c.eval_episodes))
            finally:
                torch.set_rng_state(rng)
                if cuda is not None:torch.cuda.set_rng_state_all(cuda)
            record={'timesteps':self.num_timesteps,**metrics}
            with (out/'evaluation_history.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(record,allow_nan=False)+'\n')
            metrics={k:v for k,v in record.items() if not isinstance(v,dict)};path=out/'success_curve.csv';exists=path.exists()
            with path.open('a',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=metrics);writer.writeheader() if not exists else None;writer.writerow(metrics)
            for key,value in metrics.items():
                if isinstance(value,(float,int)):self.logger.record('fixed_eval/'+key,value)
            self.model.save(out/f'checkpoint_{self.num_timesteps}')
            rank=(metrics['success_rate'],-metrics['mean_final_ee_distance_m'])
            if rank>self.best:
                self.best=rank;self.model.save(out/'best_model')
                (out/'best_selection.json').write_text(json.dumps({'rank':rank,'evaluation':record,
                    'selection_seeds':list(range(a.selection_seed,a.selection_seed+c.eval_episodes))},indent=2),encoding='utf-8')
        def _on_training_start(self):self.assess()
        def _on_step(self):
            info=self.locals.get('infos',[{}])[0]
            for name,value in info.get('reward_components',{}).items():self.logger.record_mean('reward/'+name,value)
            for name,value in info.get('reference_diagnostics',{}).items():
                if isinstance(value,(float,int,bool)):self.logger.record_mean('reference/'+name,float(value))
            if self.num_timesteps>=self.next_evaluation:
                self.assess();self.next_evaluation+=c.eval_freq
            return True
    callback=Callback();model.learn(total_timesteps=a.timesteps,callback=callback)
    callback.assess();model.save(out/'final_model');env.close()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with (out/'success_curve.csv').open() as f:rows=list(csv.DictReader(f))
    fig,ax=plt.subplots();ax.plot([int(r['timesteps']) for r in rows],[float(r['success_rate']) for r in rows],'-o')
    ax.set(xlabel='PPO environment steps',ylabel='Fixed-set success rate',ylim=(-.05,1.05));ax.grid()
    fig.savefig(out/'success_curve.png');plt.close(fig)


if __name__=='__main__':main()
