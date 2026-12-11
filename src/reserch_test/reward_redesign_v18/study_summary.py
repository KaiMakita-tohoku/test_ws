"""Summarize paired prefix and episode-length exploration and checkpoint replays."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def group_exploration():
    groups=defaultdict(list)
    for path in sorted(HERE.glob('explore_*.json')):
        for data in json.loads(path.read_text()):
            period='episode' if data['horizon_s'] is None else '5s'
            groups[(period,data['controller'],data['exploration'])].extend(data['episodes'])
    metrics=('ee_min','grasp_min','speed','ee_speed','stop','projection','fallback','reach','ee30','ee15',
             'ee10','entry','ir','grasp','success','base_motion_m','ee_motion_m','orbit_turns')
    def stats(rows):
        return dict(n=len(rows),reasons=dict(Counter(row['reason'] for row in rows)),
            **{k:float(np.mean([row[k] for row in rows])) for k in metrics})
    results={}
    for key,episodes in groups.items():
        results['/'.join(key)]=dict(full=stats([r['full'] for r in episodes]),
            prefixes={t:stats([r['prefixes'][t] for r in episodes]) for t in ('0.5','1.0','2.0','5.0')})
    return results


def group_replay():
    metrics=('ee_min','request_rms','ee_rms','qp_planar_rmse','joint_qp_to_reference_rmse',
             'joint_reference_to_actual_rmse','planar_rmse','angular_rmse','mean_cosine',
             'reverse_fraction','fallback','fallback_max_seconds','reversal_fraction')
    output={}
    for file in sorted(HERE.glob('replay_V17-*.json')):
        data=json.loads(file.read_text())
        rows=data['episodes']
        output[file.stem]=dict(cap=data['cap'],n=len(rows),
          reasons=dict(Counter(r['final_reason'] for r in rows)),
          witnessed_rejections=data['witnessed_rejection_reasons'],
          **{k:float(np.mean(v)) if (v:=[r[k] for r in rows if r.get(k) is not None]) else None
             for k in metrics})
    return output


if __name__=='__main__':
    for name,data in (('exploration_summary',group_exploration()),('v17_checkpoint_replay_summary',group_replay())):
        (HERE/f'{name}.json').write_text(json.dumps(data,indent=2)+'\n')
