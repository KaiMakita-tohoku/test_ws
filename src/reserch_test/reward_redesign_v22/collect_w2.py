"""Optional diagnostic re-evaluation; no policy weights are reused for training."""
import sys
from experiment import HERE,OLD,load
from dataset import collect
from audit_v21 import trial_path
import torch

if __name__=='__main__':
    torch.set_num_threads(1)
    step=int(sys.argv[1])
    load()
    print(collect(HERE/'runs'/'w2_replay'/str(step),trial_path()/f'checkpoint_{step}.zip',
                  steps=450,kinds=('stochastic',)))
