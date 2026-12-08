"""v13 comparison entry points. D0 uses the unchanged v12 metric."""
from dataclasses import replace
from pathlib import Path

from .extension import EventWindows
from .factorial import condition
from .state import dump
from .training import model_hash
from .workflow import fit


def run_comparison(config, region, sensors, output, device, smoke=False):
    output = Path(output)
    gamma, reward, frequency = condition('V12-D')
    reports = {}
    for mode in ('D0','D1','D2'):
        model, report = fit(replace(config,gamma=gamma),region,reward,sensors,output/mode,device,
                            seed=42,rollouts=1 if smoke else 16,_steps=2 if smoke else 64,
                            smoke=smoke,sde_freq=frequency,distance_mode=mode,diagnostics_factory=EventWindows)
        reports[mode] = dict(initial=report['initial_weight_hash'],final=model_hash(model),
                             transitions=model.num_timesteps,optimizer_epochs=model._n_updates)
        dump(output/'comparison_receipts.json',reports)
    assert len({r['initial'] for r in reports.values()}) == 1
    return reports
