"""Six paired Y/R initial-Yaw experiments; no implicit training."""
import argparse
import json
from pathlib import Path
import numpy as np

from ..manipulator_environment import Scene,wrap_angle
from .configs import load_config,save_config
from .policy_tools import load_ppo,rollout_policy
from .oscillation_diagnostics import save_csv
from .terminal_comparison import distribution_statistics
from .task_d_core import create_task_core

PRESETS=(Path(__file__).resolve().parents[3] / 'rl' / 'experiments')
CONDITIONS=tuple(f'{series}{angle}' for angle in (15,30,60) for series in ('Y','R'))


class ProportionalPolicy:
    """Turn toward goal, approach, then align; same actuator limits as PPO."""
    def __init__(self,config):
        self.config=config

    def predict(self,observation,deterministic=True):
        distance=float(np.linalg.norm(observation[:2]))
        heading=float(np.arctan2(observation[1],observation[0]))
        yaw=float(np.arctan2(observation[2],observation[3]))
        if distance<.075:
            v=0.;omega=2*yaw
        else:
            v=min(.3,1.2*max(0.,distance-.05))*max(0.,np.cos(heading)) if abs(heading)<.4 else 0.
            omega=2*heading
        c=self.config
        return np.array([np.clip(2*v/c.max_speed-1,-1,1),np.clip(omega/c.max_yaw_rate,-1,1)],dtype=np.float32),None


def prepare(output,count=32):
    if count<20:
        raise ValueError('at least 20 saved states required')
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    all_states={}
    for condition in CONDITIONS:
        config,ppo,data=load_config(PRESETS/f'task1_d_yaw_{condition.lower()}.json')
        core=create_task_core(config,Scene.from_dict(data['scene']))
        states=[]
        for seed in range(4000,4000+count):
            obs,_=core.reset(seed=seed)
            pose=core.robot.base_pose.copy();goal=np.array(core.scene.goal.pose)
            bearing=np.arctan2(goal[1]-pose[1],goal[0]-pose[0])
            states.append({'seed':seed,'start_pose':pose.tolist(),'goal_pose':goal.tolist(),
                'observation':obs.tolist(),'initial_heading_deviation_deg':float(np.rad2deg(wrap_angle(pose[2]-bearing)))})
        all_states[condition]=states
        manifest={'schema':'position-p1-p2-v1','condition':condition,'states':states}
        (out/(condition+'_states.json')).write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    for angle in (15,30,60):
        for y,r in zip(all_states[f'Y{angle}'],all_states[f'R{angle}']):
            np.testing.assert_array_equal(y['start_pose'],r['start_pose'])
            np.testing.assert_array_equal(y['observation'][4:8],r['observation'][4:8])
    (out/'states.json').write_text(json.dumps({'schema':'yaw-six-v1','conditions':all_states},indent=2),encoding='utf-8')
    return all_states


def evaluate_one(policy,config,scene,states,condition,mode,output,deterministic=True,distribution=True):
    import torch
    from .base_trajectory_env import BaseTrajectoryEnv
    env=BaseTrajectoryEnv(config,scene)
    rows=[]
    try:
        for i,state in enumerate(states):
            torch.manual_seed(state['seed'])
            metrics,trajectory=rollout_policy(policy,env,state['seed'],
                {'start_pose':state['start_pose'],'goal_pose':state['goal_pose']},deterministic)
            h=trajectory.metadata['terminal_diagnostics'];a=trajectory.samples
            pos=np.array(h['position_error_m']);yaw=abs(np.array(h['yaw_error_rad']))
            rows.append({'condition':condition,'policy':mode,'seed':state['seed'],
                'initial_heading_deviation_abs_deg':abs(state['initial_heading_deviation_deg']),
                'initial_success':bool(pos[0]<config.position_tolerance and yaw[0]<config.yaw_tolerance),
                'success':metrics['success'],'position_condition_achieved':bool(np.any(pos<config.position_tolerance)),
                'yaw_condition_achieved':bool(np.any(yaw<config.yaw_tolerance)),
                'final_position_condition':bool(pos[-1]<config.position_tolerance),
                'final_yaw_condition':bool(yaw[-1]<config.yaw_tolerance),
                'final_position_error_m':metrics['final_position_error_m'],'final_yaw_error_rad':metrics['final_yaw_error_rad'],
                'path_length_m':metrics['path_length_m'],'duration_s':metrics['duration_s'],
                'zero_speed_time_fraction':float(np.sum(np.diff(a[:,0])*(abs(a[:-1,4])<=1e-6))/trajectory.duration)})
            from .terminal_diagnostics import save_terminal_trace
            prefix=f'{condition}_{mode}'
            save_terminal_trace(trajectory,output/f'{prefix}_{i:03d}.csv')
            if i==0:
                from .plotting import plot_trajectories
                plot_trajectories(Scene.from_dict(trajectory.metadata['scene']),[trajectory],output=output/(prefix+'_path.png'))
                save_terminal_trace(trajectory,plot_path=output/(prefix+'_errors.png'))
    finally:
        env.close()
    summary={'condition':condition,'policy':mode,'episodes':len(rows),
        **{key:float(np.mean([r[key] for r in rows])) for key in rows[0] if key not in
           ('condition','policy','seed','initial_heading_deviation_abs_deg')}}
    summary['stop_side_saturation_fraction']=distribution_statistics(policy,[np.array(s['observation'],dtype=np.float32) for s in states])['translation_mean_le_minus_one_fraction'] if distribution else None
    return rows,summary


def evaluate(states_path,output,episodes=20,runs=None,baseline_report=None):
    import torch
    from stable_baselines3 import PPO
    from .base_trajectory_env import BaseTrajectoryEnv
    torch.set_num_threads(1)
    sets=json.loads(Path(states_path).read_text(encoding='utf-8'))['conditions']
    if episodes<20 or any(len(s)<episodes for s in sets.values()):
        raise ValueError('at least 20 episodes and enough saved states required')
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    all_rows=[];summaries=[]
    for condition in CONDITIONS:
        config,settings,data=load_config(PRESETS/f'task1_d_yaw_{condition.lower()}.json')
        scene=Scene.from_dict(data['scene']);states=sets[condition][:episodes]
        if runs is None:
            env=BaseTrajectoryEnv(config,scene)
            try:
                policy=PPO('MlpPolicy',env,seed=settings.seed,device='cpu',n_steps=settings.n_steps,
                           batch_size=settings.batch_size,policy_kwargs={'net_arch':list(settings.net_arch)})
                policy.save(out/(condition+'_untrained'))
            finally:
                env.close()
            policies=[('untrained_deterministic',policy,True,True),('untrained_stochastic',policy,False,True),
                      ('proportional',ProportionalPolicy(config),True,False)]
        else:
            policy=load_ppo(Path(runs)/(condition+'_run')/'final_model.zip','cpu',44)
            policies=[('trained_deterministic',policy,True,True)]
        for mode,policy,deterministic,distribution in policies:
            rows,summary=evaluate_one(policy,config,scene,states,condition,mode,out,deterministic,distribution)
            all_rows.extend(rows);summaries.append(summary)
            save_csv(out/'episodes.csv',all_rows);save_csv(out/'comparison.csv',summaries)
            print(condition,mode,'success=',summary['success'],flush=True)
    bins=[]
    for condition in CONDITIONS:
        for mode in dict.fromkeys(r['policy'] for r in all_rows):
            for lower,upper in ((0,15),(15,30),(30,60)):
                rows=[r for r in all_rows if r['condition']==condition and r['policy']==mode and
                      lower<=r['initial_heading_deviation_abs_deg']<=upper and (lower==0 or r['initial_heading_deviation_abs_deg']>lower)]
                if rows:
                    bins.append({'condition':condition,'policy':mode,'lower_deg':lower,'upper_deg':upper,
                                 'episodes':len(rows),'success_rate':float(np.mean([r['success'] for r in rows]))})
    save_csv(out/'angle_bins.csv',bins)
    (out/'summary.json').write_text(json.dumps(summaries,indent=2),encoding='utf-8')
    if baseline_report:
        before=json.loads(Path(baseline_report).read_text(encoding='utf-8'))
        save_csv(out/'before_after.csv',[{'phase':phase,**r} for phase,values in
            (('before',before),('after',summaries)) for r in values])


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('prepare');q.add_argument('--output-dir',required=True);q.add_argument('--count',type=int,default=32)
    q=sub.add_parser('baseline');q.add_argument('--states',required=True);q.add_argument('--output-dir',required=True);q.add_argument('--episodes',type=int,default=20)
    q=sub.add_parser('evaluate');q.add_argument('--states',required=True);q.add_argument('--output-dir',required=True);q.add_argument('--episodes',type=int,default=20);q.add_argument('--runs-dir',required=True);q.add_argument('--baseline-report')
    args=p.parse_args(argv)
    if args.command=='prepare':
        prepare(args.output_dir,args.count)
    else:
        evaluate(args.states,args.output_dir,args.episodes,getattr(args,'runs_dir',None),getattr(args,'baseline_report',None))


if __name__=='__main__':
    main()
