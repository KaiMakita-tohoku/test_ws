"""Common new initialization and existing on-policy diagnostics."""
from dataclasses import replace
from pathlib import Path

from .factorial import condition
from .extension import EventWindows
from .state import dump
from .terminal import MODES, variant
from .training import model_hash
from .workflow import fit


def comparison(config,region,sensors,output,device,modes,smoke=False):
    output=Path(output)
    gamma,reward,freq=condition('V12-D')
    reports={}
    for mode in modes:
        model,report=fit(replace(config,gamma=gamma),region,variant(reward,mode),sensors,output/mode,device,
            seed=42,rollouts=1 if smoke else 16,_steps=2 if smoke else 64,smoke=smoke,sde_freq=freq,
            diagnostics_factory=EventWindows,settle_failure_time=mode in MODES[2:])
        reports[mode]=dict(initial=report['initial_weight_hash'],final=model_hash(model),
            transitions=model.num_timesteps,optimizer_epochs=model._n_updates)
        dump(output/'comparison_receipts.json',reports)
        assert len({row['initial'] for row in reports.values()})==1
    return reports
