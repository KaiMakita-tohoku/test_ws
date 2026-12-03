"""Export one policy rollout using the original outgoing-control CSV schema."""
import argparse

from .policy_tools import load_ppo, policy_experiment, rollout_policy
from .task_d_core import observation_names


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--config')
    parser.add_argument('--scene')
    parser.add_argument('--seed', type=int, default=1000)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--output', required=True)
    parser.add_argument('--arm-output',help='Whole-body joint/EE CSV; defaults to OUTPUT_arm.csv')
    parser.add_argument('--initial-pose', type=float, nargs=3)
    parser.add_argument('--goal-pose', type=float, nargs=3)
    args = parser.parse_args(argv)
    config, _, scene, _ = policy_experiment(args.model, args.config, args.scene)
    policy = load_ppo(args.model, args.device, len(observation_names(config)))
    from .base_trajectory_env import BaseTrajectoryEnv
    env = BaseTrajectoryEnv(config, scene)
    options = {k: v for k, v in {'start_pose': args.initial_pose, 'goal_pose': args.goal_pose}.items()
               if v is not None}
    try:
        metrics, trajectory = rollout_policy(policy, env, args.seed, options)
        trajectory.metadata.update(source=config.task if config.observation_mode in ('passage44_v1','whole_body_v1') or config.observation_mode.startswith('joint_camera_') else 'ppo_task1_d' if config.observation_mode == 'lidar44'
                                    else 'ppo_phase1_task1', policy=str(args.model))
        trajectory.validate_kinematics()
        trajectory.save(args.output)
        if config.observation_mode=='whole_body_v1' or config.observation_mode.startswith('joint_camera_'):
            from pathlib import Path
            if config.observation_mode.startswith('joint_camera_'):
                from .whole_body.joint_tools import export_arm
            else:
                from .whole_body.tools import export_arm
            base_path=Path(args.output)
            export_arm(trajectory,args.arm_output or base_path.with_name(base_path.stem+'_arm.csv'))
        print(f'{args.output}: {metrics}')
    finally:
        env.close()


if __name__ == '__main__':
    main()
