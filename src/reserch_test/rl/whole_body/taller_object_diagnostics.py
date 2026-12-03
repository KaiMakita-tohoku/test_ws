"""Short height-only experiment. No learning or success-rule modifications.

When strict curriculum A is impossible, diagnostic rollouts explicitly reuse
the original seeded robot state, changing only the object size and centre.
These are NOT samples from the valid new curriculum A distribution.
"""
import argparse
import copy
import csv
import hashlib
import json
from dataclasses import replace
from pathlib import Path
import numpy as np
from ..configs import load_config
from ..policy_tools import policy_experiment,load_ppo
from ...manipulator_environment import Scene
from .joint_core import JointPositionCore
from .closure_curriculum import features,describe
from .grasp import box_corners,region_overlap
from .arm import transform
from .geometry import WorldGeometry
from .joint_tools import export_arm
from .stage1_video import EDGES,load_visuals,movie
from .stage1_failure_diagnostics import load_script
from .joint_view import config_from_metadata
from ...trajectory_tools import Trajectory


def obb_distance(a,ra,sa,b,rb,sb):
    """Euclidean distance of closed OBBs: SAT, vertex-face, edge-edge."""
    ca=box_corners(a,ra,sa);cb=box_corners(b,rb,sb)
    if region_overlap((ca-b)@rb,rb.T@ra,-sb/2,sb/2):return 0.
    best=min(np.linalg.norm(np.maximum(abs((ca-b)@rb)-sb/2,0),axis=1).min(),
             np.linalg.norm(np.maximum(abs((cb-a)@ra)-sa/2,0),axis=1).min())
    for i,j in EDGES:
        p=ca[i];u=ca[j]-p;aa=u@u
        for k,l in EDGES:
            q=cb[k];v=cb[l]-q;w=p-q;bb=u@v;cc=v@v;dd=u@w;ee=v@w
            den=aa*cc-bb*bb
            if den>1e-24:
                s=(bb*ee-cc*dd)/den;t=(aa*ee-bb*dd)/den
                if 0<=s<=1 and 0<=t<=1:best=min(best,np.linalg.norm(w+s*u-t*v))
    return float(best)


def clearance(core):
    """Existing collision OBB proxies, not LiDAR distance or visual meshes."""
    ee=core.ee_world();result={};tips={}
    for name,low,high,direction in core.arm.gripper_boxes:
        centre=(low+high)/2+direction*max(0,(core.gripper.opening-.00005)/2)
        size=np.maximum(high-low-2e-5,1e-6)
        world=ee[:3,3]+ee[:3,:3]@centre
        distances=[];tip_dist=[]
        for solid in core.geometry.solids:
            r=transform((0,0,0),(0,0,solid.yaw))[:3,:3]
            distances.append(obb_distance(world,ee[:3,:3],size,solid.centre,r,solid.size))
            tip=centre.copy();tip[0]+=size[0]/2-5e-6;tip_size=size.copy();tip_size[0]=1e-5
            tip_dist.append(obb_distance(ee[:3,3]+ee[:3,:3]@tip,ee[:3,:3],tip_size,solid.centre,r,solid.size))
        result[name]=min(distances,default=5.);tips[name]=min(tip_dist,default=5.)
    return result,tips


def initialize(original,scene,new_config,new_scene,seed):
    core=JointPositionCore(original,scene);core.reset(seed=seed)
    # Keep the exact sampled q/base and zero velocities. Recompute every object
    # dependent observation/reward/geometry state; no rejection rule is relaxed.
    core.config=new_config;core.scene=replace(core.scene,object=new_scene.object)
    core.base_scene=new_scene;core.gripper.config=new_config;core.gripper.reset()
    core.geometry=WorldGeometry(new_config,core.scene)
    core.gripper.update(core.ee_world(),core.object_world(),new_config.object_size,new_config.arm_dt)
    core.last_relative=(np.linalg.inv(core.ee_world())@core.object_world())[:3,3]
    core.initial_conditions=describe(core)
    core.trace=[];core.diagnostics={k:[] for k in core.diagnostics}
    core._record('running',{},[],0.,np.zeros(5),np.zeros(5))
    return core


def run_case(core,policy,mode,seed,script=None):
    import torch
    torch.manual_seed(seed);rows=[];initial_q=core.joints.q.copy();initial=describe(core)
    def log(info=None):
        f=features(core);dist,tips=clearance(core)
        row={'t':float(core.drive.time),'reason':core.trace[-1]['reason'],
             'gripper':core.gripper.state,'detected':core.gripper.detected,
             'collision_parts':json.dumps((info or {}).get('collision_parts',[]))}
        row.update({f'margin_{ax}_m':float(f['margin'][i]) for i,ax in enumerate('xyz')})
        row.update({f'clearance_{k}_m':v for k,v in dist.items()})
        row.update({f'tip_clearance_{k}_m':v for k,v in tips.items() if 'Finger' in k})
        rows.append(row)
    core.trace[0].update(video_collision_parts=[],video_context=None);log()
    while True:
        if mode in ('hold','script'):
            goal=initial_q if mode=='hold' else script
            action=(2*(goal-core.arm.lower)/(core.arm.upper-core.arm.lower)-1).astype(np.float32)
            raw=action;mean=action
        else:
            with torch.no_grad():
                tensor,_=policy.policy.obs_to_tensor(core.observation())
                mean=policy.policy.get_distribution(tensor).distribution.mean.cpu().numpy()[0]
                raw,_,_=policy.policy(tensor,deterministic=mode=='deterministic')
            raw=raw.cpu().numpy()[0];action=np.clip(raw,-1,1).astype(np.float32)
        context=dict(control_time=float(core.drive.time),actor_mean=mean.tolist(),raw_action=raw.tolist(),
                     clipped_action=action.tolist(),joint_target=core.map_joint_action(action).tolist(),mode=mode)
        n=len(core.trace);_,_,te,tr,info=core.step(action)
        for row in core.trace[n:]:
            row.update(video_context=copy.deepcopy(context),video_collision_parts=list(info.get('collision_parts',[])) if 'collision' in row['reason'] else [])
        log(info)
        if te or tr:break
    trajectory=core.trajectory();trajectory.metadata.update(policy='unchanged saved Stage A PPO',video_initial_state=initial)
    trajectory.validate_kinematics()
    return trajectory,rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',default='runs/s1_both_A/final_model.zip');p.add_argument('--seed',type=int,default=1000)
    p.add_argument('--output',required=True);p.add_argument('--no-video',action='store_true');a=p.parse_args()
    import torch
    torch.set_num_threads(1);out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    original,_,scene,source=policy_experiment(a.model)
    original_hash=hashlib.sha256(Path(a.model).read_bytes()).hexdigest()
    data=json.loads(Path(source).read_text(encoding='utf-8'))
    size=list(original.object_size);size[2]*=1.5
    data['object_geometry']={'size_m':size,'placement':'bottom_on_table'}
    data['environment'].pop('object_size',None);data['scene']['object'].pop('size',None);data['scene']['object'].pop('z',None)
    config_path=out/'stage_A_taller_object.json';config_path.write_text(json.dumps(data,indent=2),encoding='utf-8')
    config,_,resolved=load_config(config_path);new_scene=Scene.from_dict(resolved['scene'])
    strict={'valid':False}
    try:
        c=JointPositionCore(config,new_scene);c.reset(seed=a.seed);strict={'valid':True,'initial':describe(c)}
    except ValueError as exc:strict['error']=str(exc)
    report={'model':a.model,'model_sha256':original_hash,'seed':a.seed,'strict_A_regeneration':strict,
            'old_size_m':list(original.object_size),'new_size_m':size,'table_top_m':scene.table.height,
            'old_centre_z_m':scene.object.z,'new_centre_z_m':new_scene.object.z,
            'minimum_projected_height_under_orientation_m':size[2]*float(np.cos(config.grasp_angle_tolerance)),
            'grasp_region_height_m':config.grasp_height,
            'diagnostic_initialization':'Original seeded Stage A robot state; only object size/centre changed. NOT valid regenerated curriculum A.',
            'cases':{}}
    policy=load_ppo(a.model,'cpu',56);saved=None
    for label,cfg,scn in [('old',original,scene),('tall',config,new_scene)]:
        for mode in ('hold','deterministic','stochastic'):
            core=initialize(original,scene,cfg,scn,a.seed)
            trajectory,rows=run_case(core,policy,mode,a.seed)
            name=label+'_'+mode;trajectory.save(out/(name+'_base.csv'));export_arm(trajectory,out/(name+'_arm.csv'))
            with (out/(name+'_geometry.csv')).open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
            report['cases'][name]={'outcome':trajectory.metadata['episode']['outcome'],'duration_s':trajectory.duration,
                'initial':trajectory.metadata['video_initial_state'],'final':rows[-1],
                'min_finger_clearance_m':min(r[k] for r in rows for k in r if k.startswith('clearance_Finger'))}
            if name=='tall_deterministic':saved=trajectory
            print(name,report['cases'][name]['outcome'],trajectory.duration,flush=True)
    report['finger_dimensions_m']={name:(high-low).tolist() for name,low,high,_ in core.arm.gripper_boxes if 'Finger' in name}
    if not a.no_video:
        report['video']=movie(saved,load_visuals(config),out,'tall_deterministic',
            'Height-only diagnostic | original A robot state | strict new A infeasible',.1,30)
    assert hashlib.sha256(Path(a.model).read_bytes()).hexdigest()==original_hash
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    finish_report(out)
    print(out.resolve(),flush=True)


def finish_report(output):
    """Reproducible report/plots from saved traces, plus original script check."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=Path(output);report=json.loads((out/'report.json').read_text())
    config,_,data=load_config(out/'stage_A_taller_object.json');scene=Scene.from_dict(data['scene'])
    source=Trajectory.load('runs/joint_camera_smoke_20261115_complete/stage1_scripted_base.csv')
    cfg=config_from_metadata(source.metadata['environment']);old_scene=Scene.from_dict(source.metadata['scene'])
    script=load_script('runs/joint_camera_smoke_20261115_complete/stage1_scripted_arm.csv')
    for label,c,scn in [('old',cfg,old_scene),('tall',replace(cfg,object_size=config.object_size),replace(old_scene,object=scene.object))]:
        core=JointPositionCore(c,scn);core.reset(seed=report['seed'])
        trajectory,rows=run_case(core,None,'script',report['seed'],script)
        name=label+'_known_script';trajectory.save(out/(name+'_base.csv'));export_arm(trajectory,out/(name+'_arm.csv'))
        with (out/(name+'_geometry.csv')).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
        report['cases'][name]={'outcome':trajectory.metadata['episode']['outcome'],'duration_s':trajectory.duration,
            'initial':rows[0],'final':rows[-1],'close_seconds':c.close_seconds,
            'min_finger_clearance_m':min(r[k] for r in rows for k in r if k.startswith('clearance_Finger')),
            'source':'Original known-success-script environment; only tall case object geometry changed'}
    # Exact initial robot state equality across modes, without comparing the
    # intentionally different old/tall object-relative geometry.
    for label in ('old','tall'):
        states=[report['cases'][label+'_'+m]['initial'] for m in ('hold','deterministic','stochastic')]
        assert all(s['q']==states[0]['q'] and s['qd']==states[0]['qd'] for s in states)
    fig,axes=plt.subplots(2,1,figsize=(9,7),sharex=True)
    for label in ('old','tall'):
        for mode in ('hold','deterministic','stochastic'):
            with (out/(label+'_'+mode+'_geometry.csv')).open() as f:rows=list(csv.DictReader(f))
            t=[float(r['t']) for r in rows]
            axes[0].plot(t,[1000*min(float(r['clearance_Finger_1_Link_m']),float(r['clearance_Finger_2_Link_m'])) for r in rows],label=label+' '+mode)
            axes[1].plot(t,[1000*float(r['margin_z_m']) for r in rows],label=label+' '+mode)
    axes[0].set_ylabel('Finger/table clearance [mm]');axes[1].set_ylabel('Whole-object Z margin [mm]')
    axes[1].set_xlabel('Simulation time [s]')
    for ax in axes:ax.axhline(0,color='black',lw=.7);ax.grid();ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'geometry_comparison.png',dpi=150);plt.close(fig)
    geometry=[]
    for label,size,z in [('old',report['old_size_m'],report['old_centre_z_m']),('tall',report['new_size_m'],report['new_centre_z_m'])]:
        corners=box_corners(np.array([*scene.object.pose[:2],z]),core.object_world()[:3,:3],size)
        geometry.append({'label':label,'size_m':size,'centre_z_m':z,'bottom_m':float(corners[:,2].min()),'top_m':float(corners[:,2].max()),'corners_world_m':corners.tolist()})
    report['object_geometry']=geometry;report['same_initial_joint_state_verified']=True
    report['mass_inertia_material']='Kinematic box only; no mass/inertia/material dynamics fields or automatic recalculation. Visual colour unchanged.'
    report['distance_definition']='Euclidean OBB proxy distance to tabletop and legs; zero denotes contact/overlap, not signed penetration depth. Tip is distal +EE-X 10 micrometre cap.'
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    lines=['# 物体高さ変更によるStage A診断','',
        '物体寸法は40×40×60 → 40×40×90 mm。底面750 mmを維持し、中心780→795 mm、上端810→840 mm。姿勢・XYは変更なし。',
        '', '## 幾何学的な制約','',
        '現在の把持成立領域は高さ65 mm。姿勢許容0.5 radでは90 mm物体のEE-Z投影幅は少なくとも78.98 mmとなり、全体包含は不可能。最良に中心を合わせてもZ包含余裕は−6.99 mm以下。Stage A初期化の下限−3 mmも満たせない。',
        '', '3000回のFKサンプリングによる通常のStage A再生成は失敗した。下記3条件は元のseed=1000のStage Aロボット姿勢を使用した診断用比較であり、有効な新Stage A分布や学習評価と解釈しない。報酬・制御・把持領域は変更していない。',
        '', '|条件|終了|時刻[s]|衝突リンク|最小指クリアランス[mm]|終端XYZ包含余裕[mm]|','|---|---|---:|---|---:|---|']
    for name,item in report['cases'].items():
        f=item['final'];margin=[round(1000*f['margin_'+x+'_m'],2) for x in 'xyz']
        d=item.get('min_finger_clearance_m',min(f['clearance_Finger_1_Link_m'],f['clearance_Finger_2_Link_m']))
        lines.append(f"|{name}|{item['outcome']}|{item['duration_s']:.2f}|{f['collision_parts']}|{1000*d:.2f}|{margin}|")
    lines.extend(['','既知成功スクリプトは元の設定（閉鎖時間0.35秒）を再利用し、高さだけ変更して比較した。Stage Aの閉鎖時間1秒とは区別する。教師データによる方策初期化・学習は実行していない。',
        '', '指の長さはURDF衝突メッシュから約75 mm、高さ約60 mm。距離は既存の衝突OBBと机天板・脚の厳密な凸箱距離で、実メッシュ表面距離や物理接触ではない。0は接触または重なりを示す。',
        '', '物体の8頂点・全体包含・カメラ投影は共通object_sizeから再計算する。新設定のobject_geometryを唯一の寸法定義とし、既存設定は変更しない。質量・慣性・材質の動力学はモデルに存在せず、自動再計算もない。',
        '', '## 次の判断','', '高さ増加だけでは、現在の全体包含型把持条件を成立させられない。物理的に背の高い物体を掴めないという意味ではない。局所把持領域への変更や把持領域寸法の見直しが必要だが、今回は指示どおり変更していない。追加学習の前にこの幾何学モデルの整合が必要。',
        '', '動画: tall_deterministic.mp4（0.1倍速、制御周期は元のまま、終端2秒静止）。CSV/JSONは同じディレクトリ。geometry_comparison.pngにクリアランスとZ包含余裕を表示。'])
    (out/'TALLER_OBJECT_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
