"""Join previously archived rewards to motion-resolved deterministic replays."""
import json, math
from collections import Counter
from statistics import mean
from check import ROOT

v11=ROOT.parent/'reward_redesign_v11'
old=json.loads((v11/'cpu_comparison_summary.json').read_text())
branches=('branch_continue','branch_stop','branch_short','branch_leave','branch_avoid','branch_bounds')
labels=('R11_grasp_control_0_0','R11_grasp_b_0.2_0.5')
records={}
for b in branches:
    path=ROOT/(b+'.json')
    if not path.exists():path=ROOT/'validation'/'branch_replays'/(b+'.json')
    for row in json.loads(path.read_text()):
        trajectory=row['trace']
        history=trajectory[:40]
        suffix=trajectory[39:]
        minimum=min(suffix,key=lambda r:r['grasp_distance'])
        x,y=minimum['xy']
        path=sum(math.dist(a['pose'][:2],c['pose'][:2]) for a,c in zip(suffix,suffix[1:]))
        turn=sum(abs(math.remainder(c['pose'][2]-a['pose'][2],2*math.pi)) for a,c in zip(suffix,suffix[1:]))
        ended=row['reason']
        worsening=suffix[-1]['grasp_distance']-suffix[0]['grasp_distance']
        improvement=suffix[0]['grasp_distance']-minimum['grasp_distance']
        motion=('stationary' if path<.01 and turn<.02 else 'rotation_or_arm' if path<.01 else
                'net_departure' if worsening>.02 else 'closer' if worsening<-.02 else 'travel_no_net_approach')
        records[b,row['seed']]=dict(branch=b,seed=row['seed'],end_reason=ended,actual_motion=motion,
            prefix_hash=row['prefix_hash'],pose_at_fork=history[-1]['pose'],path_m=path,rotation_rad=turn,
            min_ee_m=min(r['ee_distance'] for r in suffix),min_grasp_m=minimum['grasp_distance'],
            min_grasp_heading_error_rad=math.atan2(y,x),gripper_yaw_at_min_rad=minimum['ee_yaw'],
            post_branch_improvement_m=improvement,post_branch_net_distance_change_m=worsening,
            obstacle_entry=sum(r['obstacle_entry'] for r in suffix[1:]),
            terminal=trajectory[-1]['terminal'],collision=ended=='body_collision',
            penetration=ended=='finger_penetration',returns={k:row['returns'][k] for k in labels})
seeds=range(20000,20020)
assert all(len({records[b,s]['prefix_hash'] for b in branches})==1 for s in seeds)
comparisons={}
for b in branches[1:]:
    comparisons[b]={}
    for k in labels:
        pairs=[dict(seed=s,delta=records['branch_continue',s]['returns'][k]['full']-records[b,s]['returns'][k]['full'],
                    actual_motion=records[b,s]['actual_motion'],end_reason=records[b,s]['end_reason']) for s in seeds]
        def describe(rows):
            values=[r['delta'] for r in rows]
            return dict(n=len(rows),mean=mean(values),min=min(values),max=max(values),
                        wins=sum(v>1e-6 for v in values),ties=sum(abs(v)<=1e-6 for v in values),
                        unfavorable_seeds=[r['seed'] for r in rows if r['delta']<-1e-6])
        comparisons[b][k]=dict(all_seeds=describe(pairs),actual_motion={
            m:describe([r for r in pairs if r['actual_motion']==m]) for m in sorted({r['actual_motion'] for r in pairs})},
            actual_end_reason={m:describe([r for r in pairs if r['end_reason']==m])
                               for m in sorted({r['end_reason'] for r in pairs})},pairs=pairs)
report=dict(v11_reference='reward_redesign_v11/cpu_comparison_summary.json',
    v11_selected_grid={k:old['summary'][k] for k in labels},
    paired_seed_count=20,settings=dict(metric='grasp',tolerance_m=.2,deviation_weight=.5),
    records=list(records.values()),comparisons=comparisons)
(ROOT/'reward_validation.json').write_text(json.dumps(report,indent=2))
