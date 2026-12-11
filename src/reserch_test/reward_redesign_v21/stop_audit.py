"""Read-only review of historical stop diagnostics and recorded base motion."""
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from common import HERE, write

ROOT=HERE.parent
STOP_KEYS={'stop','initial_stop','near_stop','hold_stop','branch_stop','native_grasp_stop',
           'grasp_then_stop','hold_approach','repeated_stop'}
SOURCE=re.compile(r"(?:'|\")(?:initial_stop|stop|near_stop|hold_stop|branch_stop)(?:'|\")")
MAPPING=re.compile(r'allow_reverse|command\[:,0\]|action\[:,0\]|desired.*max_speed|zeros\(')
ARMTURN=('base_angular_velocity','base_omega','omega','yaw_rate','base_yaw_rate')
VELOCITY=('base_speed','measured_drive_m_s','actual_base_speed','v_base','mean_speed_m_s','mean_drive_m_s')
POSITION=('base_pose','exploration_state','base_xy','base_world')


def paths(version):
    d=ROOT/f'reward_redesign_v{version}'
    candidates=[d] if d.is_dir() else list((ROOT/'archive/reward_redesign'/f'v{version:02d}').glob(f'reward_redesign_v{version}'))
    return candidates or [ROOT/'archive/reward_redesign'/f'v{version:02d}']


def field(row,names):
    for name in names:
        if name in row and row[name] is not None:
            return row[name]
    return None


def measure(rows):
    if not rows or not isinstance(rows[0],dict):
        return None
    def peak(keys):
        values=[field(row,keys) for row in rows]
        v=[abs(float(x)) for x in values if isinstance(x,(int,float))]
        return max(v) if v else None
    speed,yaw=peak(VELOCITY),peak(ARMTURN)
    pose=[field(r,POSITION) for r in rows]
    xy=[p[:2] for p in pose if isinstance(p,list) and len(p)>=2]
    measured=peak(('path_length_m','base_distance_m','base_path','path_length'))
    if len(xy)==len(rows) and len(xy)>1:
        travel=float(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum())
        displacement_kind='saved_position_path_excluding_reset_to_step_1'
    else:
        travel=measured
        displacement_kind='reported_path_length' if measured is not None else None
        if travel is None:
            v=[field(row,VELOCITY) for row in rows]
            h=[field(row,('actual_dt','step_elapsed','dt')) for row in rows]
            if all(isinstance(x,(int,float)) for x in v+h):
                travel=float(np.dot(np.abs(v),h))
                displacement_kind='integrated_saved_speed'
    if speed is None and yaw is None and travel is None:
        return None
    return dict(rows=len(rows),max_speed=speed,max_yaw_rate=yaw,path_m=travel,
                path_kind=displacement_kind,reason=rows[-1].get('reason'))


def traces(data,kind=None):
    if isinstance(data,list):
        if not data:
            return
        if kind and isinstance(data[0],dict) and any(
                k in data[0] for k in (*VELOCITY,*ARMTURN,*POSITION)):
            result=measure(data)
            if result:
                yield kind,result
            return
        for item in data:
            yield from traces(item,kind)
    elif isinstance(data,dict):
        inner=data.get('behavior_intent',data.get('behavior',data.get('intent')))
        if inner in STOP_KEYS:
            kind=inner
        if kind and isinstance(data.get('trace'),list):
            yield from traces(data['trace'],kind)
            return
        if kind and isinstance(data.get('rows'),list):
            yield from traces(data['rows'],kind)
            return
        if kind and 'mean_speed_m_s' in data:
            yield kind,dict(rows=0,mean_speed=data['mean_speed_m_s'],max_yaw_rate=None,path_m=None)
            return
        for key,value in data.items():
            if isinstance(value,(dict,list)):
                yield from traces(value,key if key in STOP_KEYS else kind)


def collect_audit(output):
    evidence={}
    for n in range(1,22):
        source=[]
        telemetry=[]
        for directory in paths(n):
            for p in sorted(directory.rglob('*.py')):
                if any(part in ('runtime','tests','__pycache__') for part in p.parts):
                    continue
                lines=p.read_text(errors='replace').splitlines()
                stops=[i for i,line in enumerate(lines) if SOURCE.search(line)]
                if not stops:
                    continue
                mappings=[dict(line=i+1,text=line.strip()) for i,line in enumerate(lines) if MAPPING.search(line)]
                source.append(dict(path=str(p.relative_to(ROOT)),stop_lines=[i+1 for i in stops],mappings=mappings))
            if n==21:
                continue
            for p in sorted(directory.rglob('*.json*')):
                if p.name in ('line_notebook.json',) or p.stat().st_size>24_000_000 or p.suffix not in ('.json','.gz'):
                    continue
                if not re.search('stop|validation|comparison|branch|witness|replay|trajector|paired|exploration',p.name):
                    continue
                try:
                    with (gzip.open(p,'rt') if p.suffix=='.gz' else p.open()) as file:
                        data=json.load(file)
                except (OSError,ValueError):
                    continue
                if isinstance(data,dict) and 'histories' in data and data.get('kind') in STOP_KEYS:
                    observations=((data['kind'],measure(rows)) for rows in data['histories'])
                else:
                    observations=traces(data)
                for label,metrics in observations:
                    if metrics:
                        telemetry.append(dict(file=str(p.relative_to(ROOT)),kind=label,**metrics))
        notebooks=[]
        for p in sorted(ROOT.rglob(f'*redesign_v{n}.ipynb')):
            if p.is_file():
                doc=json.loads(p.read_text())
                matches=[i for i,c in enumerate(doc['cells']) if c['cell_type']=='code'
                         and SOURCE.search(''.join(c['source']))]
                notebooks.append(dict(path=str(p.relative_to(ROOT)),stop_cells=matches))
        evidence[str(n)]=dict(source=source,notebooks=notebooks,saved_motion=telemetry)
    for label,p in [
            ('legacy_5s',HERE/'runs/datasets/collection_initial_stop.json.gz'),
            ('legacy_final_5s',HERE/'runs/datasets/collection_V20-D_final_stop.json.gz'),
            ('legacy_45s',HERE/'runs/stage2_diagnostics/legacy_midpoint_base_command.json.gz'),
            ('corrected_45s',HERE/'runs/stage2_diagnostics/collection_initial_stop.json.gz')]:
        with gzip.open(p,'rt') as f:
            value=json.load(f)
        for rows in value['histories']:
            evidence['21']['saved_motion'].append(dict(file=str(p.relative_to(ROOT)),kind=label,**measure(rows)))
    write(output/'stop_audit_v1_v21.json',evidence)
    return evidence
