from pathlib import Path
from tempfile import TemporaryDirectory
from check import activate

archive=activate()
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.workflow import fit
from single_pickplace.transport import Reward
from single_pickplace.sensors import Sensors

with TemporaryDirectory() as temporary:
    _,report=fit(TwistConfig(**archive['config']),archive['region'],Reward(variant='R5c',linear_base=0.),Sensors(),
                 Path(temporary)/'short','cpu',rollouts=1,_steps=2,smoke=True)
    assert report['training_timesteps']==128
    assert report['model_initializations']==1 and report['optimizer_replacements']==0
    print('CPU PPO short check passed')
