"""Explicit PPO training entry point. No training runs merely by importing this module."""
import argparse
from dataclasses import replace
from pathlib import Path

from ..manipulator_environment import Scene
from .configs import DEFAULT_TRAINING_CONFIG, load_config, save_config
from .preflight import PreflightError, configured_preflight, save_preflight
from .task_d_core import observation_names


def build_ppo_model(env, settings, output, warm_start=None, weights_only=False):
    """Fresh policy or compatible warm start; never write back to source model."""
    from stable_baselines3 import PPO
    policy_class='MlpPolicy'
    if settings.actor_mean_mode=='tanh':
        if not env.unwrapped.core.config.observation_mode.startswith('joint_camera_'):raise ValueError('bounded mean option is for joint-position experiments')
        from .whole_body.action_audit import BoundedMeanPolicy
        policy_class=BoundedMeanPolicy
    options = dict(learning_rate=settings.learning_rate,
                   n_steps=settings.n_steps, batch_size=settings.batch_size,
                   n_epochs=settings.n_epochs, gamma=settings.gamma, gae_lambda=settings.gae_lambda,
                   ent_coef=settings.ent_coef, clip_range=settings.clip_range,
                   policy_kwargs={'net_arch': list(settings.net_arch)},
                   tensorboard_log=str(Path(output) / 'tensorboard'), seed=settings.seed, verbose=1)
    if warm_start:
        from .policy_tools import load_ppo,policy_experiment
        config=env.unwrapped.core.config
        if config.observation_mode in ('passage44_v1','whole_body_v1') or config.observation_mode.startswith('joint_camera_'):
            source_config,source_settings,_,_=policy_experiment(warm_start)
            if source_settings.actor_mean_mode!=settings.actor_mean_mode and not weights_only:raise ValueError('Actor mean mode differs; keep the original mode or explicitly use --weights-only')
            if tuple(observation_names(source_config))!=tuple(observation_names(config)):
                raise ValueError('Observation semantics differ; whole-body and navigation policies are incompatible')
            if (source_config.max_speed,source_config.max_yaw_rate,source_config.forward_only)!=(config.max_speed,config.max_yaw_rate,config.forward_only):
                raise ValueError('T1/T2 transfer action scaling differs')
        if weights_only:
            source=load_ppo(warm_start,settings.device,env.observation_space.shape[0])
            model=PPO(policy_class,env,device=settings.device,**options)
            model.policy.load_state_dict(source.policy.state_dict())
            return model
        return load_ppo(warm_start, settings.device, env.observation_space.shape[0], env=env, **options)
    return PPO(policy_class, env, device=settings.device, **options)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(Path(__file__).with_name('experiments')/'b1.json'))
    parser.add_argument('--scene')
    parser.add_argument('--output', required=True, help='New run directory')
    parser.add_argument('--total-timesteps', type=int, required=True)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--device', help='auto, cpu, cuda, cuda:0, ...')
    parser.add_argument('--check-env', action='store_true')
    parser.add_argument('--warm-start', help='Compatible PPO model to continue in a NEW run directory')
    parser.add_argument('--save-initial-model', action='store_true', help='Save step-zero policy for checkpoint diagnostics')
    parser.add_argument('--position-probes', help='Optional P1/P2 fixed-state manifest for training diagnostics')
    parser.add_argument('--selection-states', help='Separate held-out fixed states for success-first model selection')
    parser.add_argument('--continue-timesteps', action='store_true', help='Keep loaded timestep counter; total-timesteps means additional steps')
    parser.add_argument('--weights-only',action='store_true',help='Initialize compatible policy weights with a fresh optimizer')
    parser.add_argument('--stage1-init',help='Explicit joint-camera Stage 1 -> Stage 2 weight expansion; fresh optimizer')
    parser.add_argument('--actor-mean-mode',choices=('linear','tanh'),help='Optional independent Gaussian mean ablation; does not alter PPO sample log probabilities')
    parser.add_argument('--safety-monitor',action=argparse.BooleanOptionalAction,default=None,help='Whole-body diagnostic safety monitor on/off')
    args = parser.parse_args(argv)
    if args.stage1_init and (args.warm_start or args.weights_only or args.continue_timesteps):
        parser.error('--stage1-init is separate from checkpoint resume / --warm-start')
    if args.weights_only and (not args.warm_start or args.continue_timesteps):
        parser.error('--weights-only requires --warm-start and a new timestep counter')
    if args.continue_timesteps and not args.warm_start:
        parser.error('--continue-timesteps requires --warm-start')
    if args.selection_states and args.position_probes:
        import json
        def state_keys(path):
            return {tuple(s['start_pose'])+tuple(s['goal_pose']) for s in json.loads(Path(path).read_text(encoding='utf-8'))['states']}
        if state_keys(args.selection_states)&state_keys(args.position_probes):
            parser.error('Selection states must be separate from monitoring states')
    if args.total_timesteps < 1:
        parser.error('--total-timesteps must be positive')
    environment, settings, data = load_config(args.config)
    if (environment.observation_mode=='whole_body_v1' or environment.observation_mode.startswith('joint_camera_')) and (args.position_probes or args.selection_states):
        parser.error('Navigation fixed-pose probes are incompatible with whole-body tasks; use regular whole-body evaluation')
    if args.safety_monitor is not None:
        if environment.observation_mode!='whole_body_v1' and environment.observation_mode!='joint_camera_stage2_v1':parser.error('--safety-monitor requires a mobile whole-body task')
        environment=replace(environment,safety_monitor=args.safety_monitor)
    if args.stage1_init and environment.observation_mode!='joint_camera_stage2_v1':parser.error('--stage1-init requires joint Stage 2')
    settings = replace(settings, **{k: v for k, v in {'seed': args.seed, 'device': args.device,'actor_mean_mode':args.actor_mean_mode}.items()
                                   if v is not None})
    scene = Scene.load(args.scene) if args.scene else Scene.from_dict(data['scene']) if 'scene' in data else Scene()
    try:
        preflight = configured_preflight(environment, scene, data)
    except PreflightError as exc:
        parser.error(f'Preflight failed before learning: {exc}')
    if preflight is not None:
        print('Preflight passed: clear endpoints; straight collision='
              f'{preflight[0]["straight_path"]["collision"]}; collision-free geometric detour.')
    try:
        import torch
        import tensorboard  # Fail before creating a run if default logging cannot work.
        from stable_baselines3 import PPO
        from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback
        from stable_baselines3.common.env_checker import check_env
        from stable_baselines3.common.monitor import Monitor
        from stable_baselines3.common.utils import set_random_seed
        from .base_trajectory_env import BaseTrajectoryEnv
    except ImportError as exc:
        parser.error(f'Missing RL dependency ({exc}). Install -r reserch_test/rl/requirements.txt')
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        parser.error('Use an empty/new output directory to keep experiments separate')
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(settings.torch_threads)
    set_random_seed(settings.seed, using_cuda=torch.cuda.is_available() and settings.device != 'cpu')
    # Always perform at least one scheduled evaluation/checkpoint in a completed
    # short run; PPO may round requested steps up to a complete rollout.
    evaluation_frequency = min(settings.eval_freq, max(settings.n_steps, args.total_timesteps))
    checkpoint_frequency = min(settings.checkpoint_freq, max(settings.n_steps, args.total_timesteps))
    save_config(output / 'experiment.json', environment, settings, scene=scene.to_dict(),
                observation_names=observation_names(environment), requested_timesteps=args.total_timesteps,
                effective_eval_freq=evaluation_frequency, effective_checkpoint_freq=checkpoint_frequency,
                experiment=data.get('experiment', 'task1'), observation_mode=environment.observation_mode,
                preflight=data.get('preflight', {'enabled': False}), warm_start=args.warm_start,
                selection_states=args.selection_states, position_probes=args.position_probes,
                reset_num_timesteps=not args.continue_timesteps,weights_only=args.weights_only,stage1_init=args.stage1_init)
    if preflight is not None:
        save_preflight(output, *preflight)
    env = Monitor(BaseTrajectoryEnv(environment, scene), str(output / 'monitor.csv'),
                  info_keywords=('is_success', 'collision', 'timeout'))
    evaluation_env = Monitor(BaseTrajectoryEnv(environment, scene))

    class ComponentLogger(BaseCallback):
        def _on_step(self):
            for info in self.locals.get('infos', []):
                for name, value in info.get('reward_components', {}).items():
                    self.logger.record_mean('reward/' + name, value)
                for name in ('position_error_m', 'yaw_error_rad', 'path_distance_m', 'distance_field_valid'):
                    if name in info:
                        self.logger.record_mean('navigation/' + name, info[name])
                if environment.observation_mode=='whole_body_v1' or environment.observation_mode.startswith('joint_camera_'):
                    for name in ('clearance_m','geometric_grasp','safety_intervened','ik_failed','finger_detected','closing_progress'):
                        if name in info:self.logger.record_mean('whole_body/'+name,info[name])
                if environment.observation_mode.startswith('joint_camera_'):
                    for name in ('camera_detected','camera_center_error','joint_tracking_error_rad'):
                        if info.get(name) is not None:self.logger.record_mean('joint_camera/'+name,info[name])
                    for axis in 'xyz':
                        if 'containment_margin_'+axis+'_m' in info:self.logger.record_mean('containment/'+axis,info['containment_margin_'+axis+'_m'])
                    initial=info.get('initial_conditions')
                    if initial:
                        self.logger.record_mean('curriculum/initial_static_contained',float(initial['static_contained']))
                        self.logger.record_mean('curriculum/sampling_attempts',initial['attempts'])
            return True

        def _on_rollout_end(self):
            if environment.observation_mode=='whole_body_v1' or environment.observation_mode.startswith('joint_camera_'):
                observation=self.model._last_obs
                with torch.no_grad():
                    tensor,_=self.model.policy.obs_to_tensor(observation)
                    entropy=self.model.policy.get_distribution(tensor).entropy()
                if entropy is not None:self.logger.record('whole_body/policy_entropy',float(entropy.mean().cpu()))

    try:
        if args.check_env:
            check_env(env.unwrapped, warn=True)
        env.reset(seed=settings.seed)
        evaluation_env.reset(seed=settings.seed + 10000)
        callbacks = [ComponentLogger(),
                     CheckpointCallback(checkpoint_frequency, str(output / 'checkpoints'), name_prefix='ppo'),
                     EvalCallback(evaluation_env, best_model_save_path=str(output / 'best'),
                                  log_path=str(output / 'evaluations'), eval_freq=evaluation_frequency,
                                  n_eval_episodes=settings.eval_episodes, deterministic=True)]
        if environment.observation_mode.startswith('joint_camera_'):
            from .whole_body.action_audit import ActionAuditCallback
            callbacks.append(ActionAuditCallback(output/'action_audit.csv',settings.action_audit_interval))
        model = (build_ppo_model(env,settings,output,args.warm_start,weights_only=True) if args.weights_only
                 else build_ppo_model(env, settings, output, args.warm_start))
        if args.stage1_init:
            import json
            from .whole_body.joint_transfer import initialize_from_stage1
            transfer=initialize_from_stage1(model,args.stage1_init)
            (output/'stage_transfer.json').write_text(json.dumps(transfer,indent=2),encoding='utf-8')
        if args.selection_states:
            from .success_selection import make_selection_callback
            callbacks.append(make_selection_callback(args.selection_states, environment, scene, output, evaluation_frequency))
        if args.position_probes:
            from .position_experiment import FixedProbeCallback
            callbacks.append(FixedProbeCallback(args.position_probes, environment, scene,
                                                output, evaluation_frequency))
        if args.save_initial_model:
            if not args.continue_timesteps:
                model.num_timesteps = 0
            model.save(output / 'initial_model')
        try:
            model.learn(total_timesteps=args.total_timesteps, callback=callbacks,
                        tb_log_name='phase1_task1', reset_num_timesteps=not args.continue_timesteps)
        except KeyboardInterrupt:
            model.save(output / 'interrupted_model')
            print('Interrupted model saved.')
            return
        model.save(output / 'final_model')
        print(f'Model: {output / "final_model.zip"}; best model: best/best_model.zip if evaluation ran')
    finally:
        for callback in locals().get('callbacks',[]):
            if callback.__class__.__name__=='ActionAuditCallback':callback.close()
        env.close()
        evaluation_env.close()


if __name__ == '__main__':
    main()
