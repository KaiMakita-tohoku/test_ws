"""Compare a small scale/damping grid on seed-disjoint CPU probe states."""
from pathlib import Path
import sys

import numpy as np

here=Path(__file__).resolve().parent
sys.argv=[sys.argv[0],'calibration']
import run_cpu as runtime
from single_pickplace import velocity
from single_pickplace.validation_v16 import env_for
from single_pickplace.state import dump

rng=np.random.default_rng(120)
commands=rng.normal(0,.42,(5,4,5)).clip(-1,1).repeat(4,axis=0)
commands[:,:,:2]=[-.72,0.]
samples=[]
for scale,damping in [((.28,.28,.85),.045),((.38,.38,1.15),.045),
                      ((.48,.48,1.45),.045),((.38,.38,1.15),.075)]:
    velocity.TWIST_SCALE=scale
    velocity.DAMPING=damping
    env=env_for(runtime.cfg,runtime.reg,runtime.sensors,4,'qp')
    try:
        env._reset_indices(list(range(4)),list(range(20300,20304)))
        data=[]
        for a in commands:
            _,_,dones,infos=env.step(a)
            assert not dones.any()
            for row in infos:
                x=row['action_adapter']
                data.append([np.linalg.norm(x['actual_ee'][:2])**2,np.linalg.norm(x['tracking_error'])**2,
                       x['speed_saturated'],row['reference_diagnostics']['reference_fallback']])
        avg=np.mean(data,axis=0)
        samples.append(dict(scale=scale,damping=damping,ee_rms=float(avg[0]**.5),
                            error_rms=float(avg[1]**.5),saturation=float(avg[2]),fallback=float(avg[3])))
    finally:
        env.close()
dump(here/'calibration.json',samples)
