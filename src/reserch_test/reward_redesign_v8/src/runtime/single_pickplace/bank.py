"""Immutable templates + uniform historical reservoir + recent FIFO."""
import copy
from collections import deque
import numpy as np
from .validation import positive_int

class StateBank:
    def __init__(self,fixed,max_bank=128,history_capacity=None,recent_capacity=None,probabilities=(.25,.5,.25)):
        positive_int(max_bank,'max_bank')
        if len(fixed)>max_bank:raise ValueError('max_bank smaller than fixed templates')
        spare=max_bank-len(fixed)
        history_capacity=spare//2 if history_capacity is None else history_capacity
        recent_capacity=spare-history_capacity if recent_capacity is None else recent_capacity
        if any(isinstance(v,bool) or not isinstance(v,int) or v<0 for v in (history_capacity,recent_capacity)) or history_capacity+recent_capacity+len(fixed)>max_bank:raise ValueError('Invalid bank capacities')
        p=np.asarray(probabilities,float)
        if p.shape!=(3,) or not np.isfinite(p).all() or (p<0).any() or not np.isclose(p.sum(),1):raise ValueError('Invalid bank probabilities')
        self.fixed=copy.deepcopy(list(fixed));self.history=[];self.recent=deque(maxlen=recent_capacity)
        self.history_capacity=history_capacity;self.probabilities=p;self.seen=0;self.max_bank=max_bank
    def __len__(self):return len(self.fixed)+len(self.history)+len(self.recent)
    def __iter__(self):return iter(copy.deepcopy(self.fixed+self.history+list(self.recent)))
    def sample(self,rng,exclude_ids=()):
        pools=[self.fixed,self.history,list(self.recent)]
        pools=[[s for s in pool if s.get('seed') not in exclude_ids] for pool in pools]
        weights=self.probabilities*np.array([bool(pool) for pool in pools])
        if weights.sum()<=0:
            weights=np.array([bool(pool) for pool in pools],float)
        if weights.sum()<=0:raise ValueError('No remaining bank template')
        pool=pools[int(rng.choice(3,p=weights/weights.sum()))]
        return copy.deepcopy(pool[int(rng.integers(len(pool)))])
    def add(self,state,rng):
        self.seen+=1
        if self.history_capacity:
            if len(self.history)<self.history_capacity:self.history.append(copy.deepcopy(state))
            else:
                index=int(rng.integers(self.seen))
                if index<self.history_capacity:self.history[index]=copy.deepcopy(state)
        self.recent.append(copy.deepcopy(state))
    def export(self):
        return {'fixed':copy.deepcopy(self.fixed),'history':copy.deepcopy(self.history),'recent':copy.deepcopy(list(self.recent)),
          'seen':self.seen,'max_bank':self.max_bank,'history_capacity':self.history_capacity,
          'recent_capacity':self.recent.maxlen,'probabilities':self.probabilities.tolist()}
