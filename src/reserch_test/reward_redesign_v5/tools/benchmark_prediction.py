import time
from statistics import median
import numpy as np
from check import activate,ROOT

a=activate()
from single_pickplace.transport import TransportEnv,Reward
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.state import dump
c=TwistConfig(**a['config'])
results={}
for mode,horizon,command in [('R5b',.5,False),('R5c',.5,False),('R5c',1.,False),('R5c',.5,True),('R5c',1.,True)]:
    e=TransportEnv(c,64,'cpu',None,Reward(variant=mode,linear_base=0.,prediction_horizon=horizon,
                    prediction_command=command),auto_reset=True)
    try:
        a=np.tile([-.6,.08,0.,0.,0.],(64,1))
        e.step(a)
        seconds=[]
        for _ in range(6):
            t=time.perf_counter()
            e.step(a)
            seconds.append(time.perf_counter()-t)
        results[f'{mode}/{horizon:g}/{"command" if command else "velocity"}']=dict(
            samples=seconds,median_ms=median(seconds)*1000,transitions_per_s=64/median(seconds))
    finally:e.close()
dump(ROOT/'forecast_benchmark.json',results)
print(results)
