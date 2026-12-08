"""Audit the available v13 GPU reference against the new A specification."""
from dataclasses import asdict,replace
from pathlib import Path
import json
import zipfile


def verify(path,config,region,sensors):
    from .factorial import condition
    from .workflow import validation_fingerprint
    gamma,reward,frequency=condition('V12-D')
    config=replace(config,seed=42,gamma=gamma,learning_rate=1e-4,n_epochs=3,release_at_delivery=False)
    with zipfile.ZipFile(path) as z:
        report=json.loads(z.read('comparison/D0/training_report.json'))
        protocol=json.loads(z.read('comparison/D0/protocol.json'))
        task=json.loads(z.read('comparison/D0_task.json'))
        curve=json.loads(z.read('comparison/D0/learning_curve.json'))
    def serialized(value):
        return json.loads(json.dumps(value))
    checks={
        'complete_65536':report['training_timesteps']==65536 and task['transitions']==65536,
        'gamma':task['gamma']==gamma,
        'all_reward_settings':task['reward']==serialized(asdict(reward)),
        'all_sensor_settings':task['sensors']==serialized(asdict(sensors)),
        'world_and_dynamics':task['environment_sha256']==validation_fingerprint(config,region),
        'normal_A':protocol['phases'][0]['weights']==[1.,0.,0.],
        'same_observation_and_actions':task['observation_dimension']==90 and task['action_dimension']==5,
        'seed_42':protocol['seed']==42==task['rng_seed'],
        '64_env_64_steps':protocol['robots']==64==protocol['rollout_steps_per_robot'],
        'optim_settings':protocol['config']==serialized(asdict(config)),
        'gsde_and_network':protocol['initial_exploration']['use_sde'] and
            protocol['initial_exploration']['sde_sample_freq']==frequency and
            protocol['initial_exploration']['policy_kwargs']['net_arch']=={'pi':[64,64],'vf':[64,64]},
        'target_kl':protocol['target_kl'] is None,
        'evaluation':protocol['selection_seeds']==list(range(20000,20020)) and
            [r['training_timesteps'] for r in curve]==[32768,65536],
        'fresh_training':not report['pretrained_weights_used'] and report['model_initializations']==1,
        'no_remaining_time_charge':not task.get('settle_failure_time',False)
    }
    return dict(archive=str(Path(path).name),verified=all(checks.values()),checks=checks,
                recorded_gpu_initial_hash=protocol['initial_weight_hash'],
                gpu_evaluation=[r['independent_evaluation']['original_start']['metrics'] for r in curve])
