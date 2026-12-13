"""Optuna exploration pilots; normalized actions remain in the original limits."""
import csv
from diagnostics24 import *
import optuna

def study(total=30,resume=True):
    dest=ROOT/'optuna'
    dest.mkdir(exist_ok=True)
    database=dest/'studies.sqlite3'
    study=optuna.create_study(study_name='E',storage=f'sqlite:///{database.resolve()}',load_if_exists=resume,
        sampler=optuna.samplers.TPESampler(seed=42),directions=['maximize','minimize','minimize'])
    _,cfg,r,s,_=load()
    env=env_for('V22-D',cfg,r,s,1,'cpu',True,SPEC)
    initial=model_for(env,CONDITIONS['V24-A'],steps=64)
    env.close()
    def objective(t):
        bounded=t.suggest_categorical('bounded',[False,True])
        period=t.suggest_categorical('period',[4,8,16,32])
        global_scale=t.suggest_float('scale',.65,1.35)
        scales=np.asarray([t.suggest_float('forward',.75,1.25),t.suggest_float('yaw',.75,1.25),
                           *[t.suggest_float('arm',.75,1.25)]*3])*global_scale
        with torch.no_grad():
            saved=initial.policy.log_std.clone()
            initial.policy.log_std.add_(torch.as_tensor(scales).log())
        try:
            episodes=evaluate_policy(initial,dict(period=period,bounded=bounded),list(range(31300,31304)),
                                     True,cfg,r,s,horizon=5)
        finally:
            with torch.no_grad(): initial.policy.log_std.copy_(saved)
        stats=summarize(episodes)
        t.set_user_attr('summary',stats)
        t.set_user_attr('effective_scales',scales.tolist())
        return stats['safe_05']/stats['n'],stats['mean_ee'],stats['unsafe']/stats['n']
    if not study.trials:
        for period in (4,8,16,32):
            for bounded in (False,True):
                study.enqueue_trial(dict(period=period,bounded=bounded,scale=1.,forward=1.,yaw=1.,arm=1.))
    need=max(0,total-sum(t.state.name=='COMPLETE' for t in study.trials))
    study.optimize(objective,n_trials=need)
    records=[dict(number=t.number,params=t.params,values=t.values,state=t.state.name,diagnostics=t.user_attrs) for t in study.trials]
    write(dest/'trials.json',dict(trials=records,pareto=[t.number for t in study.best_trials],
         seeds=list(range(31300,31304)),horizon_seconds=5))
    with (dest/'trials.csv').open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=('number','params','values','state','diagnostics'))
        out.writeheader()
        out.writerows(records)
    return records

if __name__=='__main__':
    torch.set_num_threads(1)
    study(10)
    study(30)
