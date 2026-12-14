"""Observable-state features and intrinsic rewards for v28."""
from collections import Counter
import numpy as np
import torch
from torch import nn

# Widths are stored in encoder units below. XY is in m, angle in rad;
# speed and opening are fractions of the configured physical maxima.
FEATURES={
    'Z0': list(range(147)),
    'Z1': [0,1,*range(6,16),*range(27,34)],
    'Z2': [0,1,*range(6,16),*range(21,25),27,28,31,32],
    'Z3': [0,1,*range(6,16),*range(21,25),27,28,31,32,53,62,71,80],
}


def encode(obs, mode='Z2'):
    x=np.asarray(obs,dtype=np.float32)[...,FEATURES[mode]].copy()
    if mode=='Z0':
        return x
    # Orientation coordinates use sine/cosine. Individual robot revolute
    # joints have bounded travel, and use their physical angle in radians.
    for k,i in enumerate(FEATURES[mode]):
        if 6<=i<11:
            x[...,k]*=np.pi
        elif 21<=i<25 or i in (29,30):
            x[...,k]*=3.
    return x


def widths(mode='Z2'):
    return np.asarray([(.35 if 6<=i<11 else .25 if 21<=i<25 else
                        .35 if i in (27,28) else .5) for i in FEATURES[mode]],np.float32)


def cells(encoded, mode='Z2', width_factor=1.):
    q=np.floor(encoded/(widths(mode)*width_factor)+.5).astype(np.int64)
    return [tuple(row) for row in q]


class Counts:
    def __init__(self,n,mode='Z2',scope='combined',width_factor=1.):
        if scope not in ('global','episode','combined'):
            raise ValueError(scope)
        self.mode,self.scope,self.width_factor=mode,scope,width_factor
        self.global_counts=Counter()
        self.local=[Counter() for _ in range(n)]

    def score(self,x,done=None,update=True):
        keys=cells(x,self.mode,self.width_factor)
        old=np.array([(self.global_counts[key],self.local[i][key]) for i,key in enumerate(keys)],np.float32)
        novelty=(old+1)**-.5
        if update:
            self.global_counts.update(keys)
            for i,key in enumerate(keys):
                if done is not None and done[i]:
                    self.local[i].clear()
                else:
                    self.local[i][key]+=1
        return novelty[:,0] if self.scope=='global' else novelty[:,1] if self.scope=='episode' else novelty.mean(1)


def mlp(width):
    return nn.Sequential(nn.Linear(width,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,32))


class RND:
    def __init__(self,mode='Z2',device='cpu',seed=28):
        self.device=torch.device(device)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.target=mlp(len(FEATURES[mode])).requires_grad_(False).to(self.device).eval()
            self.predictor=mlp(len(FEATURES[mode])).to(self.device)
        self.optimizer=torch.optim.Adam(self.predictor.parameters(),lr=3e-4)
        # Frozen scales: a change in input normalization cannot make old
        # states novel. Clear physical feature scales align heterogeneous units.
        self.scale=torch.as_tensor(widths(mode)*4.,device=self.device)
        self.second=1.

    def _error(self,x):
        t=(torch.as_tensor(x,dtype=torch.float32,device=self.device)/self.scale).clamp(-5,5)
        return (self.predictor(t)-self.target(t)).square().mean(-1)

    def score(self,x):
        with torch.no_grad():
            error=self._error(x).cpu().numpy()
        return np.clip(error/max(np.sqrt(self.second),1e-6),0,5).astype(np.float32),error

    def fit(self,x,epochs=2):
        # Stable chronological passes; changes take effect at the next rollout.
        with torch.no_grad():
            e=self._error(x)
            moment=float(e.square().mean())
        self.second=.95*self.second+.05*moment
        for _ in range(epochs):
            for chunk in np.array_split(x,int(np.ceil(len(x)/256))):
                loss=self._error(chunk).mean()
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

    def snapshot(self):
        return dict(target=self.target.state_dict(), predictor=self.predictor.state_dict(),
                    optimizer=self.optimizer.state_dict(), second=self.second)

    def restore(self,state):
        self.target.load_state_dict(state['target'])
        self.predictor.load_state_dict(state['predictor'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.second=state['second']


def gate(novelty,obs,safety,held,*,safe_mode='terminal',pregrasp=True,decay=1.):
    weight=np.ones(len(novelty),np.float32)
    if safe_mode in ('terminal','lidar'):
        weight[np.asarray(safety,dtype=bool)]=0.
    if safe_mode=='lidar':
        # Independent diagnostic using normalized observed ranges.
        weight*=np.clip((obs[:,53:89].min(-1)-.10)/.15,0,1)
    if pregrasp:
        weight[np.asarray(held,dtype=bool)]=0.
    return novelty*weight*decay
