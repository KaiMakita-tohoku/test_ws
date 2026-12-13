"""Diagnostic models. No fitted weights are used by PPO."""
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
from diagnostics25 import ROOT,RESULTS,table,read,write,observation_elements
from runner25 import load, env_for, geometry, SPEC
from risk25 import features

def auc(y,score):
    npos, nneg=int(y.sum()),int((~y).sum())
    if not npos or not nneg: return None,None
    ranks=rankdata(score)
    roc=(ranks[y].sum()-npos*(npos+1)/2)/(npos*nneg)
    # Group ties as a single decision threshold.
    order=np.argsort(-score,kind='stable')
    ends=np.r_[np.flatnonzero(np.diff(score[order])),len(y)-1]
    tp=np.cumsum(y[order])[ends]
    pr=((tp/(ends+1))*np.diff(np.r_[0,tp]/npos)).sum()
    return float(roc),float(pr)

def classifier():
    _,cfg,r,s,_=load()
    env=env_for('V22-D',cfg,r,s,1,'cpu',False,SPEC)
    g=geometry(env)
    ranges_at=next(x['start'] for x in observation_elements(env) if x['name']=='lidar_range')
    action_at=next(x['start'] for x in observation_elements(env) if x['name']=='previous_applied_action')
    env.close()
    ep=read(ROOT/'raw/v23_replay.json')
    x, y, group, parts=[],[],[],[]
    for e in ep:
        t=e['trace']
        # Every replay in this dataset ends in a known base collision.
        if e['reason']!='body_collision': continue
        for j,step in enumerate(t):
            x.append(step['obs25'])
            y.append(len(t)-j<=5)
            group.append(e['seed'])
            parts.append(e['collision_parts'][0])
    x=np.asarray(x,np.float32)
    y=np.asarray(y,bool)
    group=np.asarray(group)
    parts=np.asarray(parts)
    rays=x[:,ranges_at:ranges_at+len(g.beams)]
    v=x[:,:2]*g.limits
    command=x[:,action_at:action_at+2].copy()
    command[:,0]=(command[:,0]+1)/2
    ext=[]
    for chunk in np.array_split(np.arange(len(x)),max(1,len(x)//32)):
        ext.append(features(rays[chunk]*g.range_max,v[chunk],command[chunk]*g.limits,g,True,True))
    ext=np.concatenate(ext)
    blocks={'D0':rays,'D1':x,'D2':np.c_[x,ext[:,:22]],'D3':np.c_[x,ext[:,22:40],ext[:,-1]],
            'D4':np.c_[x,ext[:,40:49],ext[:,-1]],'D5':np.c_[x,ext]}
    sets={k:[] for k in ('train','validation','test')}
    rng=np.random.default_rng(25)
    for part in np.unique(parts):
        ids=rng.permutation(np.unique(group[parts==part])).tolist()
        sets['test'].extend(ids[:max(1,round(len(ids)*.2))])
        ids=ids[max(1,round(len(ids)*.2)):]
        sets['validation'].extend(ids[:max(1,round(len(ids)*.25))])
        sets['train'].extend(ids[max(1,round(len(ids)*.25)):])
    assert sum(map(len,sets.values()))==len(set(sum(sets.values(),[])))
    a,b,c=[np.isin(group,sets[k]) for k in ('train','validation','test')]
    rows=[]
    for label,z in blocks.items():
        mu=z[a].mean(0)
        scale=z[a].std(0).clip(.02)
        X=np.column_stack([np.ones(len(z)),((z-mu)/scale).clip(-12,12)])
        xtr,ytr=X[a],y[a]
        w=np.where(ytr, .5/max(ytr.sum(),1),.5/max((~ytr).sum(),1))
        def objective(wt):
            q=xtr@wt
            coeff=wt.copy()
            coeff[0]=0
            f=np.sum(w*(np.logaddexp(0,q)-ytr*q))+.05*np.sum(coeff*coeff)/2
            grad=xtr.T@(w*(expit(q)-ytr))+.05*coeff
            return f,grad
        fit=minimize(objective,np.zeros(X.shape[1]),method='L-BFGS-B',jac=True)
        score=expit(X@fit.x)
        def stats(mask,theta):
            truth=y[mask]
            risk=score[mask]
            hit=risk>=theta
            recall=(hit&truth).sum()/max(truth.sum(),1)
            false=(hit&~truth).sum()/max((~truth).sum(),1)
            roc,pr=auc(truth,risk)
            return dict(n=int(mask.sum()),positive=int(truth.sum()),roc_auc=roc,pr_auc=pr,recall=float(recall),
                        false_alarm_rate=float(false),balanced_accuracy=float((recall+1-false)/2))
        threshold=max(np.linspace(.05,.95,91),key=lambda t:stats(b,t)['balanced_accuracy'])
        rows.append(dict(model=label,part='all',features=z.shape[1],threshold=threshold,**stats(c,threshold)))
        for part in np.unique(parts):
            rows.append(dict(model=label,part=part,features=z.shape[1],threshold=threshold,**stats(c&(parts==part),threshold)))
    table('diagnostic_classifier_results',rows)
    write(RESULTS/'classifier_results.json',dict(split=sets,rows=rows,
        method='L2 logistic, identical model family and penalty, validation balanced-accuracy threshold; label is actual replay collision within 0.5 s under V23-D. All episodes collided eventually.'))
    return rows

if __name__=='__main__':
    torch.set_num_threads(1)
    print(classifier())
