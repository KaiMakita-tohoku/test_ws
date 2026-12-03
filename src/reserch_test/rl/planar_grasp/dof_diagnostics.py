"""Read-only FK/Jacobian and saved-failure velocity analysis. No PPO or env edits.

All feasibility results are local, bounded differential kinematics; they are
not proofs of finite collision-free trajectories or of PPO learnability.
"""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
from .arm import HeightArm
from .config import load
from ...mobile_manipulator_2d import ARM_JOINTS,MobileManipulator2D,DifferentialDrive2D
from ...manipulator_environment import rotation


MODES={'current_actual':(0,1,2),'current_joint_limits':(0,1,2),
       'elbow_twist':(0,1,2,3),'wrist_twist':(0,1,2,4),'both_twists':(0,1,2,3,4),
       'elbow_twist_joint_limits':(0,1,2,3)}
YAW_SCALE=.2  # metres/radian, solely for dimensionally scaled SVD/residuals


def pose(model,q,offset=.11):
    t=model.fk(q);p=t[:3,3]+offset*t[:3,0]
    return np.r_[p,np.arctan2(t[1,0],t[0,0])]


def jacobian(model,q,offset=.11,h=1e-5):
    columns=[]
    for i in range(5):
        delta=np.eye(5)[i]*h;a=pose(model,np.array(q)+delta,offset);b=pose(model,np.array(q)-delta,offset)
        difference=a-b;difference[3]=(difference[3]+np.pi)%(2*np.pi)-np.pi
        columns.append(difference/(2*h))
    return np.column_stack(columns)


def tangent(j,active):
    row=j[2,list(active)].reshape(1,-1);_,s,v=np.linalg.svd(row,full_matrices=True)
    rank=int(np.sum(s>1e-7));n=np.zeros((5,len(active)-rank));n[list(active)]=v[rank:].T
    return n


def spectrum(j,active):
    n=tangent(j,active);planar=j[[0,1,3]]@n
    singular=np.linalg.svd(np.diag([1.,1.,YAW_SCALE])@planar,compute_uv=False)
    rank=int(np.sum(singular>max(1e-6,singular[0]*1e-5))) if len(singular) else 0
    return {'height_tangent_dimension':n.shape[1],'planar_rank':rank,'singular_values':singular.tolist(),
        'condition_number':float(singular[0]/singular[2]) if rank==3 else None,'tangent_basis':n.tolist(),'planar_jacobian':planar.tolist()}


def height_project(model,q,height,offset):
    """Analytic Elbow_Bend adjustment for diagnostic twist samples only."""
    q=np.array(q,float)
    def z(e):
        trial=q.copy();trial[2]=e;return pose(model,trial,offset)[2]
    h0,h90,h180=z(0),z(np.pi/2),z(np.pi);centre=(h0+h180)/2;a=h0-centre;b=h90-centre
    ratio=(height-centre)/np.hypot(a,b)
    if abs(ratio)>1:return None
    phase=np.arctan2(b,a);angle=np.arccos(ratio)
    roots=[(phase+sign*angle+np.pi)%(2*np.pi)-np.pi for sign in (-1,1)]
    valid=[]
    for root in roots:
        trial=q.copy();trial[2]=root;_,points=model.fk(trial,True)
        if abs(root)<=np.pi/2 and points[4,2]>=height-1e-8:valid.append(trial)
    return min(valid,key=lambda trial:abs(trial[2]-q[2])) if valid else None


def bounded_candidates(a,b,lower,upper,hard_a=None,hard_b=None):
    """Enumerate active box faces (<=5 vars), solve each free LS subproblem.

    Includes vertices of equality/box intersections, so also supports tiny
    linear programmes without adding SciPy. Nonzero residual is reported.
    """
    for status in itertools.product((-1,0,1),repeat=len(lower)):
        fixed=np.array(status)!=0;free=~fixed;x=np.zeros(len(lower))
        x[fixed]=np.where(np.array(status)[fixed]<0,lower[fixed],upper[fixed])
        if free.any():
            rhs=b-a[:,fixed]@x[fixed]
            if hard_a is None:x[free]=np.linalg.lstsq(a[:,free],rhs,rcond=1e-9)[0]
            else:
                hard=np.atleast_2d(hard_a);target=np.atleast_1d(hard_b)-hard[:,fixed]@x[fixed]
                hf=hard[:,free];particular=np.linalg.lstsq(hf,target,rcond=1e-9)[0]
                if np.linalg.norm(hf@particular-target)>1e-10:continue
                _,singular,v=np.linalg.svd(hf,full_matrices=True);rank=int(np.sum(singular>1e-9));null=v[rank:].T
                solution=particular
                if null.shape[1]:solution=particular+null@np.linalg.lstsq(a[:,free]@null,rhs-a[:,free]@particular,rcond=1e-9)[0]
                x[free]=solution
        if hard_a is not None and np.linalg.norm(np.atleast_2d(hard_a)@x-np.atleast_1d(hard_b))>1e-10:continue
        if np.all(x>=lower-1e-8) and np.all(x<=upper+1e-8):yield x


def solve_bounded(a,b,lower,upper,hard_a=None,hard_b=None):
    candidates=list(bounded_candidates(a,b,lower,upper,hard_a,hard_b))
    if not candidates:return {'feasible':False,'rate':None,'residual':None}
    x=min(candidates,key=lambda x:(np.linalg.norm(a@x-b),np.linalg.norm(x)))
    residual=a@x-b
    return {'feasible':bool(np.linalg.norm(residual)<1e-5),'rate':x.tolist(),'residual':residual.tolist()}


def rate_bounds(arm,q,qd,mode,horizon,accelerated=False):
    c=arm.config;active=MODES[mode];speed=np.full(5,c.joint_speed);acc=np.full(5,c.joint_acceleration)
    if not mode.endswith('joint_limits'):speed[:2]=arm.speed;acc[:2]=arm.acceleration
    lo=-speed.copy();hi=speed.copy()
    if accelerated:
        # Bounds on the mean rate over T, given initial qdot and max accel.
        def envelope(v,cap,a):
            t=np.maximum(cap-v,0)/a
            return np.where(t>=horizon,v+a*horizon/2,cap-(cap-v)**2/(2*a*horizon))
        hi=envelope(np.array(qd),speed,acc);lo=-envelope(-np.array(qd),speed,acc)
    lower=np.array([-1.5,c.shoulder_bend[0],-np.pi/2,-np.pi,-np.pi])
    upper=np.array([1.5,c.shoulder_bend[1],np.pi/2,np.pi,np.pi])
    lower[0]=c.shoulder_revolve[0];upper[0]=c.shoulder_revolve[1]
    lo=np.maximum(lo,(lower-q)/horizon);hi=np.minimum(hi,(upper-q)/horizon)
    return lo[list(active)],hi[list(active)]


def failure_velocity(arm,drive,row,horizon,mode,accelerated=False,minimum_section=False):
    c=arm.config;q=np.array(row['q']);qd=np.array(row['qd']);j=jacobian(arm.model,q,c.tool_offset)
    active=MODES[mode];r=np.array(row['object_relative']);rb=rotation(row['base'][2]);re=rotation(row['yaw'])
    p=pose(arm.model,q,c.tool_offset)[:2];S=np.array([[0.,-1.],[1.,0.]])
    heading=row['base'][2]+drive.heading_offset
    root_velocity=row['v']*np.array([np.cos(heading),np.sin(heading)])-row['omega']*S@(rb@drive.axle_offset)
    base_ee=root_velocity+row['omega']*S@(rb@p)
    target=np.zeros(2)
    if minimum_section:
        theta=c.object_yaw-row['yaw'];half=(abs(rotation(theta))@np.array(c.object_size[:2])/2)[0]
        target[0]=max(0,half-c.pinch_length/4)-1e-4
    desired_rate=(r-target)/horizon
    # -relative_dot = re.T * ee_velocity + ee_yaw_rate * S * r.
    relative_j=re.T@rb@j[:2]+np.outer(S@r,j[3])
    rhs=desired_rate-re.T@base_ee-row['omega']*(S@r)
    a=np.vstack((relative_j,j[3]*YAW_SCALE,j[2]))[:,list(active)]
    b=np.r_[rhs,-row['omega']*YAW_SCALE,0.]
    lower,upper=rate_bounds(arm,q,qd,mode,horizon,accelerated)
    if np.any(lower>upper):return {'feasible':False,'invalid_bounds':True}
    solution=solve_bounded(a,b,lower,upper,hard_a=a[3:4],hard_b=np.zeros(1))
    rate=np.zeros(5)
    if solution['rate'] is not None:rate[list(active)]=solution['rate']
    achieved=relative_j@rate+re.T@base_ee+row['omega']*(S@r)
    # Relaxing yaw exposes whether 2DOF can translate by accepting yaw drift.
    relaxed=solve_bounded(a[[0,1,3]],b[[0,1,3]],lower,upper,hard_a=a[3:4],hard_b=np.zeros(1))
    exact_candidates=[x for x in bounded_candidates(a[[1,2,3]],b[[1,2,3]],lower,upper,a[3:4],np.zeros(1))
        if np.linalg.norm(a[[1,2,3]]@x-b[[1,2,3]])<1e-5]
    maximum=max((float(relative_j[0,list(active)]@x+(re.T@base_ee)[0]+row['omega']*(S@r)[0])
        for x in exact_candidates),default=None)
    if abs(j[2]@rate)>1e-8:raise RuntimeError('hard height velocity constraint violated')
    return {'feasible':solution['feasible'],'required_relative_approach_m_s':desired_rate.tolist(),
        'achieved_relative_approach_m_s':achieved.tolist(),'required_joint_rates_rad_s':rate.tolist(),
        'position_rate_residual_m_s':float(np.linalg.norm(achieved-desired_rate)),
        'world_yaw_rate_rad_s':float(j[3]@rate+row['omega']),
        'height_rate_m_s':float(j[2]@rate),'xy_feasible_if_yaw_free':relaxed['feasible'],
        'max_approach_with_lateral_and_yaw_hold_m_s':maximum,'target_relative_m':target.tolist()}


def write_csv(path,rows):
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)


def finite_step(arm,drive,row,rate,h=.001):
    """1 ms FK verification of a candidate differential velocity, no PPO."""
    c=arm.config;q=np.array(row['q']);rate=np.array(rate)
    next_q=height_project(arm.model,q+rate*h,c.height,c.tool_offset)
    if next_q is None:return {'projection_valid':False}
    drive.reset(row['base']);next_base,_=drive.predict(row['v'],row['omega'],h)
    p=pose(arm.model,next_q,c.tool_offset);ee=rotation(next_base[2])@p[:2]+next_base[:2]
    angle=next_base[2]+p[3];relative=rotation(angle).T@(np.array(c.object_xy)-ee)
    j=jacobian(arm.model,q,c.tool_offset);rb=rotation(row['base'][2]);re=rotation(row['yaw']);S=np.array([[0.,-1.],[1.,0.]])
    heading=row['base'][2]+drive.heading_offset;body_point=pose(arm.model,q,c.tool_offset)[:2]
    base_velocity=row['v']*np.array([np.cos(heading),np.sin(heading)])+row['omega']*S@(rb@(body_point-drive.axle_offset))
    r=np.array(row['object_relative']);predicted=-re.T@(base_velocity+rb@j[:2]@rate)-(row['omega']+j[3]@rate)*S@r
    actual=(relative-r)/h;_,points=arm.model.fk(next_q,True)
    return {'projection_valid':True,'height_error_m':float(p[2]-c.height),'elbow_margin_m':float(points[4,2]-c.height),
        'linearization_error_m_s':float(np.linalg.norm(actual-predicted)),
        'actual_relative_rate_m_s':actual.tolist(),'actual_joint_rate_rad_s':((next_q-q)/h).tolist()}


def run(evaluation,output):
    evaluation=Path(evaluation);out=Path(output);out.mkdir(parents=True,exist_ok=False)
    c=load(evaluation/'config.json');arm=HeightArm(c);model=arm.model
    files=[evaluation/'config.json',evaluation/'episodes.csv',*sorted(evaluation.glob('episode_*_trace.json'))]
    model_path=Path('runs/planar_grasp_camera_run1/best_model.zip')
    if model_path.exists():files.append(model_path)
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    reference=arm.full(c.initial_arm);j=jacobian(model,reference,c.tool_offset)
    effects=[]
    for i,name in enumerate(ARM_JOINTS):
        effects.append({'joint':name,'dx_m_rad':j[0,i],'dy_m_rad':j[1,i],'dz_m_rad':j[2,i],'dyaw_rad_rad':j[3,i],
                       'xy_mm_per_deg':np.linalg.norm(j[:2,i])*1000*np.pi/180})
    write_csv(out/'joint_effects.csv',effects)
    ranks={name:spectrum(j,active) for name,active in MODES.items()}
    current_mapping=np.zeros((5,2));current_mapping[0,0]=1;current_mapping[1,1]=1
    current_mapping[2]=-j[2,:2]/j[2,2]
    minimal=[]
    for count in range(1,6):
        feasible=[list(active) for active in itertools.combinations(range(5),count) if spectrum(j,active)['planar_rank']==3]
        if feasible:minimal=feasible;break
    # Finite, height-projected samples, including nonzero twist angles.
    samples=[]
    for swivel,bend,twist,wrist in itertools.product((-.55,.4),(.2,.65,1.1),(-.5,0,.5),(0,.5)):
        q=height_project(model,[swivel,bend,0,twist,wrist],c.height,c.tool_offset)
        if q is None:continue
        jj=jacobian(model,q,c.tool_offset);p=pose(model,q,c.tool_offset);_,pts=model.fk(q,True)
        for mode,active in MODES.items():
            # Each row is a local tangent analysis; frozen nonzero twists denote
            # a different fixed posture, not an executable old-policy rollout.
            s=spectrum(jj,active)
            samples.append({'swivel':swivel,'bend':bend,'elbow':q[2],'elbow_twist':twist,'wrist_twist':wrist,
                'mode':mode,'height_error_m':p[2]-c.height,'elbow_margin_m':pts[4,2]-c.height,
                'rank':s['planar_rank'],'sigma_min':s['singular_values'][-1],
                'condition':s['condition_number']})
    write_csv(out/'manifold_samples.csv',samples)
    robot=MobileManipulator2D();drive=DifferentialDrive2D(robot);failures=[];velocities=[];saved=[];finite_checks=[]
    lever=pose(model,reference,c.tool_offset)[:2]-drive.axle_offset
    base_jacobian=np.array([[np.cos(drive.heading_offset),-lever[1]],
                           [np.sin(drive.heading_offset),lever[0]],[0.,1.]])
    whole_body_jacobian=np.column_stack((base_jacobian,j[[0,1,3]]@current_mapping))
    whole_singular=np.linalg.svd(np.diag([1.,1.,YAW_SCALE])@whole_body_jacobian,compute_uv=False)
    for path in sorted(evaluation.glob('episode_*_trace.json')):
        rows=json.loads(path.read_text());last=rows[-1]
        if last['reason']=='success':continue
        entered=[r for r in rows if r['gripper']=='CLOSING']
        row=entered[0] if entered else rows[-2];kind='actual_closure_start' if entered else 'hypothetical_before_end'
        closure_left=float(np.ceil(((1-row['progress'])*c.close_seconds)/c.arm_dt-1e-9)*c.arm_dt)
        episode_left=c.duration-row['t']
        horizon=max(1e-6,min(closure_left,episode_left)) if entered else c.close_seconds
        final=np.array(last['object_relative']);start=np.array(row['object_relative'])
        failures.append({'episode':path.stem,'reason':last['reason'],'snapshot':kind,'time_s':row['t'],
            'remaining_closure_s':horizon,'base_speed_m_s':row['v'],'base_omega_rad_s':row['omega'],
            'quantized_closure_left_s':closure_left,'episode_time_left_s':episode_left,
            'start_x_m':start[0],'start_y_m':start[1],'final_x_m':final[0],'final_y_m':final[1],
            'observed_relative_x_approach_m_s':float((start[0]-final[0])/max(last['t']-row['t'],c.arm_dt))})
        jj=jacobian(model,row['q'],c.tool_offset)
        for mode,active in MODES.items():
            for accelerated in (False,True):
                for minimum in (False,True):
                    result=failure_velocity(arm,drive,row,horizon,mode,accelerated,minimum)
                    flat={'episode':path.stem,'snapshot':kind,'mode':mode,'acceleration_envelope':accelerated,
                          'target':'minimum_section' if minimum else 'centre','rank':spectrum(jj,active)['planar_rank'],**result}
                    saved.append(flat)
                    velocities.append({k:json.dumps(v) if isinstance(v,list) else v for k,v in flat.items()})
                    if entered and sum(f['snapshot']=='actual_closure_start' for f in failures)<=3 and not accelerated and minimum:
                        finite_checks.append({'episode':path.stem,'mode':mode,**finite_step(arm,drive,row,result['required_joint_rates_rad_s'])})
    write_csv(out/'failure_states.csv',failures);write_csv(out/'velocity_feasibility.csv',velocities)
    report={'reference_q':reference.tolist(),'joint_order':ARM_JOINTS,'reference_jacobian_xyz_yaw':j.tolist(),
        'whole_body_current':{'jacobian_v_omega_q1_q2':whole_body_jacobian.tolist(),
            'singular_values':whole_singular.tolist(),'rank':int(np.sum(whole_singular>1e-6)),
            'note':'Local rank only; forward-only velocity cone, acceleration, and collisions are not captured by rank.'},
        'current_independent_mapping':current_mapping.tolist(),
        'current_independent_planar_jacobian':(j[[0,1,3]]@current_mapping).tolist(),
        'yaw_scale_m_per_rad':YAW_SCALE,'reference_modes':ranks,'minimum_actuated_sets':minimal,
        'independent_limits':{'speed':arm.speed.tolist(),'acceleration':arm.acceleration.tolist()},
        'sample_count':len(samples)//len(MODES),'failures':failures,'velocity_results':saved,
        'finite_step_checks':finite_checks,
        'source_sha256':hashes,'urdf_sha256':model.hash,
        'scope':'Local linear bounds, fixed measured base v/omega, yaw held unless explicitly relaxed. Acceleration envelope is necessary, not sufficient for a finite trajectory.'}
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    make_report(out,report,samples,effects)
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    print('analysis saved',out.resolve())


def make_report(out,report,samples,effects):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    image=axes[0].imshow(np.array(report['reference_jacobian_xyz_yaw']),aspect='auto',cmap='coolwarm')
    axes[0].set_xticks(range(5),['Shoulder R','Shoulder B','Elbow B','Elbow T','Wrist T'],rotation=25)
    axes[0].set_yticks(range(4),['X [m/rad]','Y [m/rad]','Z [m/rad]','Yaw [rad/rad]']);fig.colorbar(image,ax=axes[0])
    for mode in ('current_actual','elbow_twist','wrist_twist','both_twists'):
        singular=report['reference_modes'][mode]['singular_values'];axes[1].plot(range(1,len(singular)+1),singular,'-o',label=mode)
    axes[1].set(yscale='log',xlabel='Singular value index',ylabel='Scaled planar singular values');axes[1].legend(fontsize=8);axes[1].grid()
    fig.tight_layout();fig.savefig(out/'jacobian_comparison.png',dpi=150);plt.close(fig)
    entered=[f for f in report['failures'] if f['snapshot']=='actual_closure_start']
    requested=[]
    for f in entered:
        r=next(r for r in report['velocity_results'] if r['episode']==f['episode'] and r['mode']=='current_actual'
            and not r['acceleration_envelope'] and r['target']=='minimum_section')
        requested.append(r['required_relative_approach_m_s'][0])
    fig,ax=plt.subplots(figsize=(10,4));x=np.arange(len(entered))
    ax.bar(x-.18,requested,.36,label='Required for minimum pinch section')
    ax.bar(x+.18,[f['observed_relative_x_approach_m_s'] for f in entered],.36,label='Observed until termination')
    ax.set_xticks(x,[f['episode'].split('_')[1] for f in entered]);ax.set(xlabel='Saved episode',ylabel='Relative X approach [m/s]')
    ax.grid(axis='y');ax.legend();fig.tight_layout();fig.savefig(out/'insertion_velocity.png',dpi=150);plt.close(fig)
    lines=['# 高さ拘束下のアーム自由度診断','',
        '環境・報酬・閉鎖時間・PPOモデルは変更していない。保存済み20失敗軌道を読み、FKと局所数値検証だけを実行した。',
        '', '## 関節別影響（基準姿勢）','',
        '|関節|dX/dq [m/rad]|dY/dq|dZ/dq|dYaw/dq [rad/rad]|','|---|---:|---:|---:|---:|']
    for r in effects:lines.append('|'+r['joint']+'|'+'|'.join(f"{r[k]:.6g}" for k in ('dx_m_rad','dy_m_rad','dz_m_rad','dyaw_rad_rad'))+'|')
    lines+=['','指間中心はGripper_Baseの+X 110 mm。Yawはatan2(R[1,0],R[0,0])。中央差分h=1e-5 rad。',
        '', '高さヤコビアンJzに対してJz qdot=0を課す。許可関節の高さ零空間Nを求め、平面ヤコビアンをJxyYaw Nとした。',
        'Yaw行には0.2 m/radを掛けて特異値を比較。mとradをそのまま混ぜた条件数ではない。ランク判定は絶対1e-6、相対1e-5。',
        '', '|構成|高さ拘束後の自由度|平面ランク|条件数（ランク3のみ）|','|---|---:|---:|---:|']
    for mode,s in report['reference_modes'].items():lines.append(f"|{mode}|{s['height_tangent_dimension']}|{s['planar_rank']}|{s['condition_number']}|")
    lines+=['',f"台車v/omegaも含めた現行全身ヤコビアンはランク{report['whole_body_current']['rank']}。アーム単独のランク2と区別する。前進のみという符号制約、速度・加速度、衝突はランクだけでは評価できない。",
        '後述の失敗速度比較では、台車を保存時の速度に固定する。全身PPOが台車の位置・Yaw・速度を変えれば結果も変わるため、2独立関節が失敗の唯一の原因とは断定できない。']
    lines+=['', '## 最小構成の提案','',
        'Shoulder_Revolve・Shoulder_Bend・Elbow_Bend・Elbow_Twistを可動とし、Elbow_Bendを高さ従属にする。独立指令は肩旋回・肩曲げ・Elbow_Twistの3つ。Wrist_Twistは固定でよい。',
        '現行の2独立関節では3出力(X,Y,Yaw)を一般に独立指定できない。Wrist_Twistは指間中心の進行軸まわりのRollに近く、この3出力の有効自由度を増やさない。',
        'これは局所的な最小構成の提案であり、解放はまだ実装していない。台車を含む全身には追加自由度があるため、現行構成で把持が絶対不可能とは結論しない。',
        '', f"非ゼロTwistでも肘曲げの解析的高さ調整を行い、{report['sample_count']}姿勢を比較した。高さ・肘条件を満たしたもののみ採用。結果はmanifold_samples.csv。",
        '', '## 失敗軌道の挿入速度','',
        '実際にCLOSINGに入った軌道はその最初の保存状態を使用。0.35秒閉鎖は20 ms刻みで0.36秒となるため、実効残り閉鎖時間とエピソード残り時間の小さい方を挿入期限にする。未進入軌道は終端直前に0.35秒の仮想窓を置き、タスク期限内の可否とは区別した診断とする。',
        '相対位置r=R_EE^T(p_object-p_EE)について、rdot=−R_EE^T v_EE−omega_EE S r。車体速度と旋回軸オフセットも含める。',
        'XY中心への挿入と、現在の把持断面条件を満たす最小X挿入の2目標を比較。横ずれを0へ戻し、世界Yawを固定した場合を主判定とする。Yawを自由にしたXYだけの判定も併記。',
        '保存時の台車v/omegaを一定と仮定。台車指令を最適化していない。関節上限・高さ拘束を含む小さな有界線形最小二乗を全active-set列挙で解いた。',
        'current_actualは現行の保守的な肩曲げ速度0.2892 rad/s・加速度0.1446 rad/s²。current_joint_limitsは全関節1 rad/s・2 rad/s²だけに緩めた診断。Twist解放比較は肩曲げの現行上限を維持している。',
        'elbow_twist_joint_limitsは追加の感度分析として、Elbow_Twist解放と全関節1 rad/s・2 rad/s²を併用したもの。環境の制限は変更していない。',
        'acceleration_envelope=Trueは初期qdotと加速度から算出した期間平均速度の必要条件。曲がった拘束多様体上での有限時間実行可能性を保証しない。局所的な不適合も大域到達不能を意味しない。',
        '', '|構成|実閉鎖開始の件数|最小挿入+Yaw固定の局所適合（速度のみ）|加速度平均上限込み|Yaw自由のXY適合（速度のみ）|Yaw自由+加速度上限|',
        '|---|---:|---:|---:|---:|---:|']
    for mode in MODES:
        v=[r for r in report['velocity_results'] if r['snapshot']=='actual_closure_start' and r['mode']==mode and r['target']=='minimum_section']
        plain=[r for r in v if not r['acceleration_envelope']];acc=[r for r in v if r['acceleration_envelope']]
        lines.append(f"|{mode}|{len(plain)}|{sum(r['feasible'] for r in plain)}|{sum(r['feasible'] for r in acc)}|{sum(r.get('xy_feasible_if_yaw_free',False) for r in plain)}|{sum(r.get('xy_feasible_if_yaw_free',False) for r in acc)}|")
    lines+=['','詳細はfailure_states.csv、velocity_feasibility.csv、report.json。指・机との有限経路衝突はこの局所速度解析には含めていない。',
        '', '## 判断の限界','',
        '自由度不足、速度・加速度の保守的制限、方策の停止/進入不足は別々の要因。Twist解放が局所能力を増やしても、成功率改善を保証しない。解放時には高さ投影・従属関節加速度・特異姿勢・観測を再設計する必要がある。',
        'Roll/Pitchはこの解析で拘束していない。実機グリッパー/カメラの向きと現在の水平近似が整合するか、別途確認が必要。']
    if report.get('finite_step_checks'):
        valid=[r for r in report['finite_step_checks'] if r['projection_valid']]
        lines+=['','## FKによる微小時間の確認','',
            f"閉鎖開始3例×{len(MODES)}条件で1 msの関節変化・車体運動をFKで計算し、肘角を高さ面へ戻して検証。{len(valid)}/{len(report['finite_step_checks'])}で投影成立。",
            f"高さ誤差最大 {max(abs(r['height_error_m']) for r in valid):.3g} m、相対速度の線形近似誤差最大 {max(r['linearization_error_m_s'] for r in valid):.3g} m/s。",
            'これはヤコビアン式の確認であり、0.35秒の把持軌道や加速度制約の十分性を保証するものではない。']
    (out/'ARM_DOF_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--evaluation',default='runs/planar_grasp_camera_eval2')
    parser.add_argument('--output',required=True);args=parser.parse_args();run(args.evaluation,args.output)
