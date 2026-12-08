"""Aggregate complete replays. Preserve raw time series in the compressed logs."""
from collections import Counter
import gzip
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
runs = []
closest_replay = None
# progress_v11.CANDIDATES lists 29 entries per metric.
metrics_control, metrics_deviation = 29, 45
for path in sorted(HERE.glob('batched_*.jsonl.gz')):
    episodes = []
    with gzip.open(path,'rt') as handle:
        try:
            for line in handle:
                episodes.append(json.loads(line))
        except EOFError:
            # A running or interrupted writer may have no gzip footer yet.
            pass
    for deterministic in (True,False):
        subset = [r for r in episodes if r['deterministic']==deterministic]
        if not subset:
            continue
        traces = [r['steps'] for r in subset]
        closest = [min(trace,key=lambda row:row['ee_distance_m']) for trace in traces]
        near = min(subset,key=lambda episode:min(row['ee_distance_m'] for row in episode['steps']))
        if closest_replay is None or min(row['ee_distance_m'] for row in near['steps']) < min(row['ee_distance_m'] for row in closest_replay['steps']):
            closest_replay = near
        delta = []
        turns = []
        paths = []
        net = []
        bearings = []
        projection = []
        closest_x = []
        closest_y = []
        closest_rows = []
        for trace in traces:
            at = min(range(len(trace)),key=lambda k:trace[k]['ee_distance_m'])
            delta.append(trace[-1]['ee_distance_m']-trace[at]['ee_distance_m'])
            yaws = np.unwrap([r['base_pose'][2] for r in trace])
            turns.append(abs(yaws[-1]-yaws[0])/(2*np.pi))
            base = np.asarray([r['base_pose'][:2] for r in trace])
            paths.append(float(np.linalg.norm(np.diff(base,axis=0),axis=1).sum()))
            net.append(float(np.linalg.norm(base[-1]-base[0])))
            relative = base-np.asarray([r['object_sensor_xy'] for r in trace])
            orbit = np.unwrap(np.arctan2(relative[:,1],relative[:,0]))
            bearings.append(abs(orbit[-1]-orbit[0])/(2*np.pi))
            projection.append(np.mean([r['reference_diagnostics'].get('goal_projection_scale',1)<.999 for r in trace]))
            x,y = trace[at]['grasp_relative_xy']
            closest_x.append(x)
            closest_y.append(abs(y))
            closest_rows.append({k:trace[at][k] for k in ('ee_distance_m','base_pose','grasp_relative_xy',
                                 'grasp_distance_m','gripper_target_angle_error_rad','opening_m','region_error')})
        run = dict(file=path.name, checkpoint=subset[0]['checkpoint_step'],deterministic=deterministic,
                 count=len(subset), endings=dict(Counter(trace[-1]['reason'] for trace in traces)),
                 mean_ee_min=float(np.mean([r['ee_distance_m'] for r in closest])),
                 best_ee_min=min(r['ee_distance_m'] for r in closest),
                 min_grasp_mean=float(np.mean([min(r['grasp_distance_m'] for r in t) for t in traces])),
                 reached=sum(any(row['region_reached'] for row in t) for t in traces),
                 entry=sum(any(row['current_entry'] for row in t) for t in traces),
                 ir=sum(any(row['ir_break_detected'] for row in t) for t in traces),
                 deviation_mean=float(np.mean([sum(row['v11_audit'][metrics_deviation]-row['v11_audit'][metrics_control] for row in t) for t in traces])),
                 mean_departure=float(np.mean(delta)),mean_net_turns=float(np.mean(turns)),
                 mean_path_m=float(np.mean(paths)), mean_net_m=float(np.mean(net)),
                 mean_object_bearing_turns=float(np.mean(bearings)), mean_projection_fraction=float(np.mean(projection)),
                 mean_front_coordinate_m=float(np.mean(closest_x)), mean_abs_lateral_m=float(np.mean(closest_y)),
                 per_seed=[dict(seed=r['seed'],closest=c,reason=t[-1]['reason'])
                    for r,c,t in zip(subset,closest_rows,traces)],
                 joint_range_rad=np.mean([np.ptp([r['exploration_state'][3:-1] for r in t],axis=0) for t in traces],axis=0).tolist())
        runs.append(run)
(HERE/'replay_summary.json').write_text(json.dumps(runs,indent=2))
print(json.dumps(runs,indent=2))

if closest_replay:
    trace = closest_replay['steps']
    at = min(range(len(trace)),key=lambda k:trace[k]['ee_distance_m'])
    fig, axes = plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for key,label in [('base_pose','Base'),('ee_xyz','EE'),('object_sensor_xy','Object')]:
        coordinates = np.asarray([r[key][:2] for r in trace])
        axes[0].plot(*coordinates.T,label=label)
        axes[0].scatter(*coordinates[at],s=30)
    axes[0].set(aspect='equal',xlabel='World x (m)',ylabel='World y (m)')
    axes[0].legend()
    for key,label in [('ee_distance_m','EE'),('grasp_distance_m','Grasp region'),('lidar_clearance_m','LiDAR clearance')]:
        axes[1].plot([r[key] for r in trace],label=label)
    axes[1].axvline(at,color='black',linestyle='--')
    axes[1].set(xlabel='Control step',ylabel='Distance (m)')
    axes[1].legend()
    fig.suptitle(f"Replay closest case, seed {closest_replay['seed']}, deterministic={closest_replay['deterministic']}")
    fig.savefig(HERE/'closest_replay.png',dpi=140)
    plt.close(fig)
    fig, axes = plt.subplots(2,1,figsize=(10,6),sharex=True,layout='constrained')
    axes[0].plot([r['action_vector'] for r in trace],label=[f'action {j}' for j in range(5)])
    for key in ('ee','obstacle_entry','orientation','insertion','time','terminal'):
        axes[1].plot([r['reward_components'].get(key,0) for r in trace],label=key)
    for ax in axes:
        ax.axvline(at,color='black',linestyle='--')
        ax.legend(ncol=3)
    axes[1].set(xlabel='Control step',ylabel='Reward')
    fig.savefig(HERE/'replay_reward_action.png',dpi=140)
    plt.close(fig)
