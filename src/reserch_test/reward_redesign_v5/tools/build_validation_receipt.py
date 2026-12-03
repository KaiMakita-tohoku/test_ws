"""Build the compact receipt by replaying the current default simulator."""
from dataclasses import asdict
from check import activate, ROOT

archive = activate()
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.sensors import Sensors
from single_pickplace.state import dump
from single_pickplace.transport import Reward
from single_pickplace.workflow import paired_validation, validation_fingerprint

if __name__ == '__main__':
    config = TwistConfig(**archive['config'])
    sensors = Sensors()
    import json
    import sys
    modes=sys.argv[1:]
    path=ROOT/'default_validation_receipt.json'
    reports=json.loads(path.read_text()) if modes and path.exists() else {}
    for variant in modes or ('R4a', 'R5a', 'R5b', 'R5c'):
        reward = Reward(variant=variant,linear_base={'R4a':5.,'R5a':2.5,'R5b':0.,'R5c':0.}[variant])
        results = paired_validation(config, archive['region'], archive['witnesses'], reward, sensors, 'cpu',
                                    modes=('stop', 'collision', 'goal'))
        goal = results['goal']
        passed = (
            results['stop']['end'] == 'timeout'
            and results['collision']['end'] == 'body_collision'
            and goal['end'] == 'success'
            and goal['trace'][-1]['truth_goal']
            and goal['discounted'] > max(results[key]['discounted'] for key in ('stop', 'collision'))
        )
        if not passed:
            raise RuntimeError(f'{variant}: default CPU validation failed')
        reports[variant] = dict(success_better_than_stop_collision=True,
                                environment_sha256=validation_fingerprint(config, archive['region']),
                                reward=asdict(reward), sensors=asdict(sensors),
                                source='matched CPU replay', seed=90016,
                                cases={key: {k: row[k] for k in ('end', 'discounted')} for key, row in results.items()})
    dump(path, reports)
