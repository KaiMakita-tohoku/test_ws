"""Diagnostic fits never export weights to the on-policy training path."""
import csv
import json
import numpy as np
import torch as th
from runner23 import HERE, OLD, read, write, DEFAULT_NORMALIZER, DEFAULT_CRITIC
from algorithm23 import StablePolicy, MultiPPO, head_mix, projection, cosine, fit_critic, metrics
from core import actor_state

ROOT=HERE/'runs'
K={
 'K0':dict(lr=.0001,epochs=3,mode='raw',clip=.5),
 'K1':dict(lr=.0001,epochs=3,mode='raw',clip=.5),
 'K2':dict(lr=.0003,epochs=3,mode='raw',clip=.5),
 'K3':dict(lr=.0001,epochs=10,mode='raw',clip=.5),
 'K4':dict(lr=.0001,epochs=3,mode='normalized',clip=.5),
 'K5':dict(lr=.0001,epochs=3,mode='popart',clip=.5),
 'K6':dict(lr=.0001,epochs=3,mode='scaled',clip=.5,weights=[1,.5,.5,1]),
 'K7':DEFAULT_CRITIC,
}

def rollout(step):
    return OLD/'runs/gpu/V22-D/rollouts'/f'{step:09}.npz'

def datasets(steps,stride=1):
    train,valid=[],[]
    for step in steps:
        with np.load(rollout(step)) as data:
            # Whole environment lanes are held out across every rollout.
            for selection,out in ((slice(0,48,stride),train),(slice(48,64,stride),valid)):
                out.append((data['observations'][:,selection].reshape(-1,147),
                            data['head_returns'][:,selection].reshape(-1,4)))
    return tuple((th.tensor(np.concatenate(x)),th.tensor(np.concatenate(y))) for x,y in
                 (zip(*train),zip(*valid)))

def policy_for_fixed():
    from gymnasium.spaces import Box
    th.manual_seed(42)
    return StablePolicy(Box(-np.inf,np.inf,(147,),dtype=np.float32),Box(-1,1,(5,),dtype=np.float32),
                        lambda _:1e-4,net_arch=dict(pi=[64,64],vf=[64,64]),use_sde=True)

def fixed_fit(config,data):
    (obs,target),(x,y)=data
    np.random.seed(42)
    model=policy_for_fixed()
    fit=fit_critic(model,obs,target,config)
    with th.no_grad():
        pred=model.component_values(x).numpy()
        return dict(config=config,fit=fit,parameters=sum(p.numel() for p in model.groups()[1]),
            training=metrics(target.numpy(),model.component_values(obs).numpy()),valid=metrics(y.numpy(),pred),
            mean=metrics(y.numpy(),np.broadcast_to(target.mean(0).numpy(),y.shape)),
            zero=metrics(y.numpy(),np.zeros_like(pred)),
            rare=[dict(positive_targets=int((y[:,i]>.02).sum()),
                  conditional_mae=float(np.abs(y[:,i].numpy()[y[:,i]>.02]-pred[y[:,i]>.02,i]).mean())
                     if (y[:,i]>.02).any() else None) for i in (1,2)])

def fixed_tests():
    result={}
    for label,steps in [('single',[4096]),('mixed',[4096,32768,65536])]:
        data=datasets(steps)
        result[label]={name:fixed_fit(cfg,data) for name,cfg in K.items()}
    write(ROOT/'fixed_critic.json',result)
    return result

def actor_data(step):
    path=rollout(step)
    data=dict(np.load(path))
    model=MultiPPO.load(path.parents[1]/f'checkpoint_{step-4096}.zip',device='cpu')
    return model,data

def actor_trial(model,data,config,mode,strength=.5):
    seed=42
    rare=(data["distance"]<=.30)|(data["safety"]>0)|data["grasp"]|(data["phase"]==2)
    indices=np.union1d(np.linspace(0,4095,256,dtype=int),np.flatnonzero(rare))
    select=lambda key: data[key].reshape(4096,*data[key].shape[2:])[indices]
    obs,action,old=[th.as_tensor(select(k)) for k in ('observations','actions','log_probs')]
    raw=th.as_tensor(select('advantages'))
    heads,_,stats=head_mix(data,config,np.zeros(2)) if config else (None,None,None)
    if heads is None:
        adv=th.as_tensor(select('actor_advantage')) if mode=='existing' else raw.sum(1)
        if mode=='scalar':
            adv=(adv-adv.mean())/adv.std().clamp_min(1e-8)
        heads=adv[:,None]
        mode='sum'
    else:
        heads=th.as_tensor(heads.reshape(4096,4)[indices])
    from algorithm23 import shared_slopes
    actor=[p for k,p in model.policy.named_parameters() if k in actor_state(model.policy)]
    snapshot=[p.detach().clone() for p in actor]
    _,lp,_=model.policy.evaluate_actions(obs,action)
    ratio=(lp-old).exp().detach()
    slope=ratio*shared_slopes(ratio,heads.sum(1),.2)
    rows=th.stack([th.cat([g.flatten() for g in th.autograd.grad(-(lp*slope*h).mean(),actor,retain_graph=True)])
                   for h in heads.T])
    projected,order=projection(rows,mode,seed,strength)
    optimizer=th.optim.Adam(actor,lr=1e-4,eps=1e-5)
    merged=projected.sum(0)
    for p,g in zip(actor,merged.split([p.numel() for p in actor])):
        p.grad=g.reshape_as(p).clone()
    th.nn.utils.clip_grad_norm_(actor,.5)
    optimizer.step()
    with th.no_grad():
        post=model.policy.evaluate_actions(obs,action)[1]
        change=(post-lp).detach().numpy()
        update=th.cat([(p-before).flatten() for p,before in zip(actor,snapshot)])
        for p,before in zip(actor,snapshot):
            p.copy_(before)
    labels=dict(near=select('distance')<=.30,entry=select('entry'),grasp=select('grasp'),
                carrying=select('phase')==2,unsafe=select('safety')>0,stop=np.abs(select('speed'))<.01)
    return dict(confidence=stats, before=rows.norm(dim=1).tolist(),after=projected.norm(dim=1).tolist(),
        cosine=cosine(rows),projected_cosine=cosine(projected),order=order,
        update_norm=float(update.norm()),update_descent_cosine=float(th.nn.functional.cosine_similarity(update,-merged,dim=0)),
        pre_log_probability_error=float((lp-old).abs().max().detach()),
        outcomes={k:dict(n=int(v.sum()),delta=float(change[v].mean()) if v.any() else None) for k,v in labels.items()})

def actor_tests():
    result={}
    for step in (4096,32768,65536):
        model,data=actor_data(step)
        result[step]={mode:actor_trial(model,data,DEFAULT_NORMALIZER if mode not in ('scalar','existing') else None,mode)
                      for mode in ('scalar','existing','sum','pcgrad','time_priority','balance','cagrad')}
        result[step].update({gate:actor_trial(model,data,dict(DEFAULT_NORMALIZER,gate=gate),'sum')
                             for gate in ('floor','events','critic','both')})
    write(ROOT/'fixed_actor.json',result)
    return result

def study(name,count=10,resume=True):
    import optuna
    directory=ROOT/'optuna'
    directory.mkdir(exist_ok=True)
    st=optuna.create_study(study_name=name,storage=f'sqlite:///{directory / "studies.sqlite3"}',
       load_if_exists=resume,sampler=optuna.samplers.TPESampler(seed=42),
       directions=['minimize','minimize'] if name=='K' else ['maximize','minimize'])
    if name=='K':
        data=datasets([4096,32768,65536],stride=4)
        def objective(t):
            cfg=dict(lr=t.suggest_categorical('lr',[.0001,.0003,.001]),
                   epochs=t.suggest_categorical('epochs',[3,5,10,20]),
                   mode=t.suggest_categorical('mode',['raw','normalized','popart','scaled']),
                   clip=t.suggest_categorical('clip',[.25,.5,1.]),
                   weights=[1,t.suggest_float('grasp_weight',.5,2),t.suggest_float('transport_weight',.5,2),1])
            r=fixed_fit(cfg,data)
            t.set_user_attr('metrics',r)
            return float(np.mean(r['valid']['rmse'])),r['fit']['seconds']
    else:
        fixtures=[actor_data(step) for step in (4096,32768,65536)]
        def objective(t):
            cfg=dict(DEFAULT_NORMALIZER)
            mode='sum'
            strength=.5
            if name=='N':
                cfg.update(floor=[t.suggest_categorical('approach_floor',[.01,.05,.10,.25]),
                    t.suggest_categorical('grasp_floor',[.25,.5,1.]),t.suggest_categorical('transport_floor',[.25,.5,1.]),.25],
                    clip=[t.suggest_categorical('approach_clip',[2.,5.,10.]),3.,3.,5.],
                    alpha=[t.suggest_float('approach_mix',.5,2),1.,1.,t.suggest_float('time_mix',.5,2)],
                    gate=t.suggest_categorical('gate',['floor','events','critic','both']))
            else:
                mode=t.suggest_categorical('projection',['sum','pcgrad','cagrad','time_priority','balance'])
                strength=t.suggest_float('strength',.25,1.)
            r=[actor_trial(model,data,cfg,mode,strength) for model,data in fixtures]
            near=[x['outcomes']['near']['delta'] for x in r if x['outcomes']['near']['n']]
            unsafe=[x['outcomes']['unsafe']['delta'] for x in r if x['outcomes']['unsafe']['n']]
            if not near or not unsafe:
                raise RuntimeError('Missing fixed-rollout event support')
            t.set_user_attr('metrics',r)
            return float(np.mean(near)),float(np.mean(unsafe))
    st.optimize(objective,n_trials=max(0,count-sum(t.state.name=="COMPLETE" for t in st.trials)))
    rows=[dict(number=t.number,state=t.state.name,params=t.params,values=t.values,details=t.user_attrs) for t in st.trials]
    write(directory/f'{name}_trials.json',dict(trials=rows,pareto=[t.number for t in st.best_trials]))
    with (directory/f'{name}_trials.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['trial','state','parameters_json','objectives_json'])
        writer.writerows([r['number'],r['state'],json.dumps(r['params']),json.dumps(r['values'])] for r in rows)
    return rows

if __name__=='__main__':
    th.set_num_threads(1)
    fixed_tests()
    actor_tests()
    for name in 'KNG':
        study(name)
