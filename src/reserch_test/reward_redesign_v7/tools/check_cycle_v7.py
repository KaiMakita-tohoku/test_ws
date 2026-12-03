"""Inspect the paired-seed outlier in the oscillatory diagnostic."""
from dataclasses import replace
from check import ROOT,activate
a=activate()
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.sensors import Sensors
from single_pickplace.state import dump
from single_pickplace.validation_v7 import collect

config=replace(TwistConfig(**a['config']),gamma=.995)
_, trace=collect(config,a['region'],Sensors(),'cpu','cycle',[20010],450)[0]
rows=[]
for start in range(0,len(trace),30):
    block=trace[start:start+30]
    parts={k:sum(row['reward_components'][k] for row in block)
           for k in block[0]['reward_components']}
    positive={k:sum(row['positive_progress_components'][k] for row in block)
              for k in block[0]['positive_progress_components']}
    rows.append(dict(duration_s=block[-1]['duration_s'],components=parts,positive_progress=positive))
dump(ROOT/'cycle_outlier.json',rows)
