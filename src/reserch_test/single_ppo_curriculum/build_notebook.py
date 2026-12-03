"""Read originals, audit differences, bundle a new single-policy notebook."""
from pathlib import Path
import ast,csv,json,difflib
import numpy as np
from transport_reuse.bundle import extract,retarget,BundleLoader,sha256
from .notebook_loader import NotebookBundleLoader

ROOT=Path(__file__).resolve().parents[1]
GRASP=ROOT/'planar_grasp_colab_multi_gpu.ipynb'
TRANSPORT=ROOT/'planar_grasp_colab_transport.ipynb'
RUN=ROOT/'multi_gpu_output_20261119_191732_d070c6c5'
DESTINATION=ROOT/'planar_grasp_colab_single_ppo_curriculum.ipynb'

def experiment(path):
    for cell in json.loads(path.read_text())['cells']:
        if cell['cell_type']!='code':continue
        for node in ast.parse(''.join(cell['source'])).body:
            if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='EXPERIMENT_CONFIG' for t in node.targets):
                return eval(compile(ast.Expression(node.value),'<literal experiment>','eval'),{'np':np,'__builtins__':{}})
    raise ValueError('Experiment config missing')

def patch_vector(source):
    edits=[
      ('from inline_planar.rl.planar_grasp.transport_task import goal_state,goal_observation',
       'from inline_planar.rl.planar_grasp.transport_task import goal_state,goal_observation\nfrom ..angle_reward import heading_potential,heading_error'),
      ("'finger_penetration','distance','time')","'finger_penetration','distance','time','heading')"),
      ('old_insertion=torch.where(was_picked,0,entry_potential(c,old_relative,self.object_yaw-old_yaw))',
       'old_insertion=torch.where(was_picked,0,entry_potential(c,old_relative,self.object_yaw-old_yaw))\n            old_heading=torch.where(was_picked,0,heading_potential(old_relative))'),
      ('transport_reward=c.reward_transport*(transport_potential-old_transport+torch.where(final_substep,transport_correction,0))',
       'transport_reward=c.reward_transport*(transport_potential-old_transport+torch.where(final_substep,transport_correction,0))\n            heading=torch.where(self.picked_up,0,heading_potential(relative))\n            heading_correction=torch.where(new_reason!=0,-heading,(c.gamma-1)*heading)\n            heading_reward=c.reward_heading*(heading-old_heading+torch.where(final_substep,heading_correction,0))'),
      ('-c.reward_distance*active_distance.clamp_max(c.distance_cost_cap)*h,-c.reward_time*h),-1)',
       '-c.reward_distance*active_distance.clamp_max(c.distance_cost_cap)*h,-c.reward_time*h,heading_reward),-1)'),
      ('from .gpu_certificate import DeviceArmCertifier','from ..certificate_cache import get_certifier'),
      ('self.arm_certifier=DeviceArmCertifier(self.references[0].arm,self.certification_device)',
       'self.arm_certifier=get_certifier(self.references[0].arm,self.certification_device)'),
      ("'stopped_grasp','out_of_bounds','timeout')","'stopped_grasp','out_of_bounds','timeout','holding_failure','pickup_complete')"),
      ('self._actions=None;self.closed=False',"self.pickup_only=self.reason.bool();self.episode_limit=t(np.full(self.n,config.duration))\n        self.arrived=self.reason.bool();self.min_gap=t(np.full(self.n,np.inf));self.pre_grasp_lateral=t(np.full(self.n,np.nan));self.pre_grasp_heading_error=t(np.full(self.n,np.nan))\n        self._actions=None;self.closed=False"),
      ('self.placement_elapsed,self.object_speed,self.object_angular_speed):','self.placement_elapsed,self.object_speed,self.object_angular_speed,self.arrived):'),
      ('self.opening[ids]=self.c.opening;','self.pre_grasp_lateral[ids]=torch.nan;self.pre_grasp_heading_error[ids]=torch.nan;self.min_gap[ids]=torch.inf\n        self.opening[ids]=self.c.opening;'),
      ('duration=(c.duration-self.time).clamp(0,c.dt)','duration=(self.episode_limit-self.time).clamp(0,c.dt)'),
      ('self.grasp_time=torch.where(capture,self.time,self.grasp_time)',
       'self.grasp_time=torch.where(capture,self.time,self.grasp_time)\n            self.pre_grasp_lateral=torch.where(capture|(active&self.penetration),old_relative[:,1],self.pre_grasp_lateral)\n            self.pre_grasp_heading_error=torch.where(capture|(active&self.penetration),heading_error(old_relative),self.pre_grasp_heading_error)\n            self.on_capture(valid_pickup,old_relative)'),
      ('transport_gap,supported,transport_potential=goal_state(c,self.object_xy,self.object_yaw)',
       'transport_gap,supported,transport_potential=goal_state(c,self.object_xy,self.object_yaw)\n            self.min_gap=torch.where(active,torch.minimum(self.min_gap,transport_gap),self.min_gap)\n            inside=(self.pose[:,0]>c.workspace[0])&(self.pose[:,0]<c.workspace[1])&(self.pose[:,1]>c.workspace[2])&(self.pose[:,1]<c.workspace[3])\n            self.arrived|=active&self.carrying&supported&~hit&~self.penetration&inside'),
      ('new_reason=torch.where(self.time>=c.duration-1e-9,6,new_reason)',
       'new_reason=torch.where(self.time>=self.episode_limit-1e-9,6,new_reason)\n            new_reason=torch.where(valid_pickup&self.pickup_only,8,new_reason)'),
      ('active_distance=torch.where(self.picked_up,transport_gap,torch.linalg.vector_norm(relative,dim=-1))',
       'active_distance=torch.where(self.picked_up&~self.pickup_only,transport_gap,torch.linalg.vector_norm(relative,dim=-1))'),
      ('self.object_speed[:,None],self.object_angular_speed[:,None]),-1).cpu().numpy()',
       'self.object_speed[:,None],self.object_angular_speed[:,None],self.arrived[:,None].to(self.dtype),\n            self.min_gap[:,None],self.pre_grasp_lateral[:,None],self.episode_limit[:,None],heading_error(current_state[-1])[:,None],self.pre_grasp_heading_error[:,None]),-1).cpu().numpy()'),
      ("'TimeLimit.truncated':False}","'TimeLimit.truncated':False,\n                'arrived':bool(packed[index,22]),'minimum_destination_distance_m':float(packed[index,23]),\n                'pre_grasp_lateral_m':None if np.isnan(packed[index,24]) else float(packed[index,24]),\n                'episode_deadline_s':float(packed[index,25]),\n                'gripper_target_angle_error_rad':None if picked else float(packed[index,26]),\n                'pre_contact_heading_error_rad':None if np.isnan(packed[index,27]) else float(packed[index,27]),\n                'left_finger_penetration':bool(gripper.penetration and gripper.penetration.get('part')=='left'),\n                'right_finger_penetration':bool(gripper.penetration and gripper.penetration.get('part')=='right'),\n                'root_penetration':bool(gripper.penetration and gripper.penetration.get('part')=='root')}")]
    for old,new in edits:
        if source.count(old)!=1:raise ValueError('Review vector patch, expected one anchor: '+old)
        source=source.replace(old,new,1)
    return source

def prepare():
    grasp,gp=extract(GRASP);transport,tp=extract(TRANSPORT)
    modified=dict(transport);modified['inline_planar.rl.multi_gpu']=patch_vector(modified['inline_planar.rl.multi_gpu'])
    key='inline_planar.rl.planar_grasp.twist_arm'
    arm_source=modified[key];tree=ast.parse(arm_source)
    arm_class=next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=='TwistArm')
    method=next(node for node in arm_class.body if isinstance(node,ast.FunctionDef) and node.name=='prepare_replan')
    lines=arm_source.splitlines(True)
    lines[method.lineno-1:method.end_lineno]=[
        '    def prepare_replan(self,target):\n',
        '        from ...arm_projection import prepare_replan\n',
        '        return prepare_replan(self,target)\n']
    arm_source=''.join(lines)
    old="'requested_goal_feasible':self.goal_projection_scale==1.}"
    if arm_source.count(old)!=1:raise ValueError('Review projection audit patch')
    modified[key]=arm_source.replace(old,"'requested_goal_feasible':self.requested_goal_feasible,\n            'goal_projection_scales':self.goal_projection_scales.tolist(),\n            'swivel_projection_scale':float(self.goal_projection_scales[0]),\n            'bend_twist_projection_scale':self.bend_twist_projection_scale,\n            'projected_goal_rad':np.array(goal).tolist(),\n            'projection_method':'independent_swivel_coupled_bend_twist'}",1)
    key='inline_planar.rl.planar_grasp.config'
    modified[key]=modified[key].replace('    reward_transport:float=12.','    reward_transport:float=12.\n    reward_heading:float=2.',1)
    modified[key]=modified[key].replace('        super().__post_init__()',
        "        super().__post_init__()\n        if not np.isfinite(self.reward_heading) or self.reward_heading<0:raise ValueError('reward_heading must be nonnegative and finite')",1)
    modified['inline_planar.rl.gpu_certificate']=modified['inline_planar.rl.gpu_certificate'].replace(
        'CUDA区間認証カーネルを初期化しています（初回のみ）。',
        'CUDA区間認証カーネルを準備しています（同じGPU・認証設定では共有）。')
    sources,packages=retarget(modified,tp,'single_pickplace')
    # Old training/evaluation/Optuna entry points are not part of this runtime.
    # In particular no legacy checkpoint-loading path is bundled.
    for unused in ('rl.planar_grasp.train','rl.planar_grasp.evaluate','rl.reward_search'):
        sources.pop('single_pickplace.'+unused,None)
    for name in ('state','env','training','certificate_cache','progress','angle_reward','video','arm_projection','reward_search','best_checkpoint','update_stability'):
        sources['single_pickplace.'+name]=Path(__file__).with_name(name+'.py').read_text()
    return sources,packages,grasp,transport

def references():
    with (RUN/'trained_policy_20/episodes.csv').open() as stream:
        rows=list(csv.DictReader(stream))
    samples=[]
    for index,row in enumerate(rows):
        if row['reason']!='success':continue
        trace=json.loads((RUN/f'trained_policy_20/episode_{index:03}_trace.json').read_text())
        final=trace[-1]
        samples.append({'seed':1000+index,'final':{k:final[k] for k in ('t','base','v','omega','q','qd','qdd')},
            'entry_path':[{k:r[k] for k in ('t','yaw','object_relative')} for r in trace[-2:]],
            'recorded_success':True,'recorded_penetration':final['finger_penetration']})
    return samples

def audit(grasp,transport):
    g=experiment(GRASP);t=experiment(TRANSPORT)
    config=json.loads((RUN/'fresh_training/config.json').read_text())
    config.update(duration=45.,workspace=t['workspace'],destination_table_pose=t['destination_table_pose'],
      allow_reverse=False,release_at_delivery=True,reward_pickup=config['reward_success'],reward_heading=2.)
    common=('inline_planar.rl.planar_grasp.fingers','inline_planar.rl.planar_grasp.twist_arm',
      'inline_planar.rl.planar_grasp.twist_kinematics','inline_planar.rl.planar_grasp.reward_shapes')
    same={name:grasp[name]==transport[name] for name in common}
    if not all(same.values()):raise ValueError('Review grasp geometry/kinematics/reward compatibility')
    return {'input_sha256':{GRASP.name:sha256(GRASP),TRANSPORT.name:sha256(TRANSPORT)},
      'unchanged_core_modules':same,
      'core_comparison_scope':'original grasp versus original transport snapshots',
      'runtime_arm_projection_patch':{'method':'independent swivel; jointly projected bend/twist',
        'bisection_iterations':24,'scalar_projection_metric':'norm(kept displacement)/norm(clipped requested displacement)',
        'per_coordinate_projection_logged':True,'CPU_and_CUDA_certification_rules_changed':False,
        'action_observation_dimensions_changed':False},
      'config_differences':{k:{'grasp':g.get(k),'transport':t.get(k)} for k in sorted(set(g)|set(t)) if g.get(k)!=t.get(k)},
      'changed_modules':[k for k in grasp if grasp[k]!=transport.get(k)],
      'cause_candidates':[
        {'change':'forward-only -> signed reverse action','risk':'same action changes speed; early policy often moves too slowly for minimum_grasp_speed=.2'},
        {'change':'grasp terminal success +30 -> intermediate pickup +5','risk':'weaker immediate reinforcement and longer delayed placement credit'},
        {'change':'15s ->45s horizon, whole task','risk':'larger search space; same transition budget produces fewer complete attempts'},
        {'change':'one table ->two tables; LiDAR86 ->goal-conditioned96','risk':'extra obstacle and additional sensory/task learning burden'},
        {'change':'distance cost switches at pickup; transport potential starts','risk':'mixed reward scales and boundary bookkeeping require validation'},
        {'change':'fresh training can use default reward coefficients rather than selected successful experiment coefficients','risk':'source notebook defaults differ from saved successful run config'}],
      'subsystem_comparison':[
        {'subsystem':'grasp geometry / finger audit','comparison':'same exact fingers.py and Pinch front-entry rules; dimensions and audit resolution unchanged'},
        {'subsystem':'relative pose','comparison':'same gripper-frame rotation; transport additionally updates world pose from the rigid held transform'},
        {'subsystem':'body collision / sensing','comparison':'transport adds destination table to swept collision and LiDAR; no weakened finger test'},
        {'subsystem':'grasp speed','comparison':'minimum .2 unchanged; signed action interpretation changes how often the condition is met'},
        {'subsystem':'grasp reward','comparison':'native terminal +30 versus transport intermediate +5 and delayed placement +30'},
        {'subsystem':'initial distribution','comparison':'same zero independent arm pose/jitter and base start/jitter; enlarged workspace and extra obstacle'},
        {'subsystem':'action scaling','comparison':'native forward-only (a0+1)/2; transport signed a0; new default restores native mapping globally'},
        {'subsystem':'PPO','comparison':'same learning_rate=.0003, batch_size=64, n_epochs=10, gamma=.99, clip=.2; GPU runner uses minimum 64 rollout steps per robot; new model retains these effective settings'}],
      'causes_are_hypotheses_not_causal_experiment_results':True,
      'design':{'actor_critic_models_per_training_seed':1,'pretrained_weights_read':False,
        'all_parameters_trainable':True,'observation_dim':97,'action_dim':5,'robots':64,
        'action_semantics':'original forward-only in all phases; reverse is an explicit separate experiment',
        'task_flag':'one pickup-only termination flag; no policy selector or base waypoint',
        'baseline_minimum_grasp_speed':.2,'pickup_bonus':30.,
        'heading_reward':'pre-grasp object bearing; Phi=(1+cos(atan2(relative_y,relative_x)))/2; reward_heading*(gamma*Phi_next-Phi_old), terminal and held Phi=0',
        'reward_coefficients':'saved successful experiment config only; no weights',
        'state_templates':'archived six successful final q/v/a + original entry audit, with newly certified braking continuation',
        'limitation':'reference logs omit original quintic and wheel phases; state is reconstructed, not exact archived trajectory'},
      'default_config':config}

def code(text):return {'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':text.splitlines(True)}
def md(text):return {'cell_type':'markdown','metadata':{},'source':text.splitlines(True)}

def build():
    before={p:sha256(p) for p in (GRASP,TRANSPORT,RUN/'fresh_training/best_model.zip')}
    sources,packages,g,t=prepare();report=audit(g,t)
    # Only source code and numeric states/configs are bundled. No model bytes.
    import inspect
    loader_source='import importlib.abc,importlib.util,linecache,sys,hashlib\n'+inspect.getsource(BundleLoader)+'\n'+inspect.getsource(NotebookBundleLoader)
    archive={'sources':sources,'packages':sorted(packages),'loader':loader_source,'audit':report,'reference_samples':references()}
    source_nb=json.loads(GRASP.read_text());bootstrap=''.join(source_nb['cells'][2]['source']).replace("    'optuna':'>=4.6,<6',\n",'')
    cells=[md('''# 単一PPOの初期状態混合カリキュラム：移動把持・搬送・配置

元の2 Notebookを保持し、必要なソース・数値状態・configをこのファイルに同梱しています。既存モデルの重みは含めず、読込・転移・凍結しません。1 seedにつきActor-Criticと最適化器を1回だけ新規生成し、全Phaseを継続学習します。全パラメータが学習可能です。

既定はすべて実験フラグFalseです。GPUがなくても台数を4台へ減らさず64台を保ちます。本学習・Optuna・大量評価を自動実行しません。Optunaが探索する「重み」は報酬係数です。既存方策の重みは読み込みません。
'''),md('## 1. 依存関係'),code(bootstrap),md('''## 2. 実験設定

共通観測は搬送版96特徴＋把持のみで終えるタスク条件1特徴、行動は5次元です。タスク条件は終了条件を明示する入力で、モデル選択ではありません。速度指令は全Phaseで元の前進のみの `(a0+1)*max_speed/2` を使用します。後退を試す場合は最初から全Phaseを同じ設定で新規学習し、別実験として比較してください。

`minimum_grasp_speed=.2`、元の腕初期姿勢・ジッタ・幾何判定・速度制限を維持します。成功実験の選択済み報酬係数は設定値として利用します。既存モデルは利用しません。
'''),code('''from pathlib import Path
from datetime import datetime
import json,sys,uuid,numpy as np,torch
from dataclasses import replace
RUN_TRAINING=False
RUN_PPO_STABILITY=False
PPO_STABILITY_TRAIN_SEEDS=[42,142]
PPO_STABILITY_STEPS=397312
PPO_STABILITY_CONFIG_PATH='auto'  # auto: latest saved training config; None: CONFIG
RUN_MULTI_SEED=False
RUN_FINAL_EVALUATION=False
RUN_BEST_CHECKPOINT_EVALUATION=False
BEST_CHECKPOINT_DIRECTORY=None  # None: automatically select a saved training directory
BEST_CHECKPOINT_KIND='pickup_probe'  # original_start / B / C for the other saved tasks
BEST_EVAL_SEEDS=list(range(70000,70020))
RUN_FUNCTIONAL_SMOKE=False
RUN_VIDEO=False
VIDEO_MODEL_PATH=None  # None: use MODEL from the training cell; otherwise your single-PPO .zip
VIDEO_CONFIG_PATH=None  # None: protocol.json next to that .zip
VIDEO_SEEDS=[30000]
VIDEO_PICKUP_ONLY=False  # True: reproduce the Phase1 grasp-only termination/observation flag
VIDEO_FPS=12
VIDEO_SPEED=2.0
VIDEO_MAX_SECONDS=None  # Optional recording cap; is not an environment failure
RUN_OPTUNA=False
RUN_OPTUNA_CONFIRMATION=False
APPLY_OPTUNA_BEST=True  # only applies a strictly better success-rate candidate
OPTUNA_CHECKPOINT_SELECTION='best'  # 'final' reproduces the previous scoring rule
OPTUNA_OBJECTIVE='pickup'  # 'placement' runs full curriculum and tunes transport too
OPTUNA_N_TRIALS=8
OPTUNA_TRIAL_STEPS=262144  # per training seed; placement divides this ceiling across phases
OPTUNA_TRAIN_SEEDS=[42]
OPTUNA_EVAL_SEEDS=list(range(40000,40020))
OPTUNA_CONFIRM_TRAIN_SEEDS=[142,242]
OPTUNA_CONFIRM_EVAL_SEEDS=list(range(50000,50020))
OPTUNA_CONFIRM_TOP_K=2
OPTUNA_PRUNING=False
OPTUNA_PRUNING_MIN_STEPS=131072
OPTUNA_DIRECTORY=None  # existing compatible search directory => resume additional trials
OPTUNA_REPORT_PATH=None  # confirmation-only: saved search_report.json
OPTUNA_TIMEOUT_SECONDS=None
if RUN_TRAINING and RUN_MULTI_SEED:
    raise ValueError('同一seedの重複学習を避けるためRUN_TRAININGとRUN_MULTI_SEEDは片方だけ有効にしてください。')
NUM_ROBOTS=64
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
TRAINING_SEEDS=[42,142,242]
ROLLOUT_STEPS_PER_ROBOT=64
EVALUATION_INTERVAL_UPDATES=8
SHOW_PROGRESS=True
PROGRESS_INTERVAL_SECONDS=10.
HEADING_REWARD_WEIGHT=2.0  # 0 disables the added heading reward for comparison
SELECTION_SEEDS=list(range(20000,20020))
FINAL_SEEDS=list(range(60000,60020))
EVAL_EPISODES_PER_COMPONENT=20
OUTPUT=Path.cwd()/('single_ppo_curriculum_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
OUTPUT.mkdir(exist_ok=False)
torch.set_num_threads(1)
print('device:',DEVICE,'robots:',NUM_ROBOTS,'output:',OUTPUT)
'''),md('''## 3. 内蔵ソースと差分調査

|項目|把持版と搬送版の差|今回の扱い|
|---|---|---|
|把持幾何・指判定|同じ正面進入・掃引監査|元実装を維持|
|物体相対位置|搬送版は保持変換で世界姿勢も更新|同じ剛体変換を維持|
|接触・LiDAR|搬送先の机が追加|安全のため両机を維持|
|把持速度|閾値0.2は共通、速度指令の意味が変化|閾値と前進指令を維持|
|把持報酬|即時終了+30から中間+5へ低下|把持ボーナス30を1回付与|
|初期分布|腕と台車の初期分布は同じ、作業域拡大|Aは元初期分布、B/Cを混合|
|行動スケール|前進のみから前後進へ変更|全Phaseで前進のみ|
|PPO|基本値は共通、タスク時間15秒から45秒|実効64 rollout/台、同一PPOを継続|

これらは低下の原因候補です。因果関係を比較実験で確定したという意味ではありません。詳細な設定差・元コード差分は監査JSONと同梱ソースから確認できます。
'''),code("ARCHIVE=json.loads(r'''"+json.dumps(archive,ensure_ascii=False)+"''')\n_loader={'__name__':'_single_pickplace_loader'}\nexec(ARCHIVE['loader'],_loader)\nBUNDLE_LOADER=_loader['NotebookBundleLoader'](ARCHIVE['sources'],ARCHIVE['packages']).install()\nfrom single_pickplace.training import train,evaluate,smoke,multi_seed\nprint('内蔵コード読込:',BUNDLE_LOADER.install_report)\n"),code('''from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.env import Phase,DEFAULT_PHASES,MixedTaskEnv
from single_pickplace.state import reference_state,dump
from single_pickplace.training import train,evaluate,smoke,multi_seed
HEADING_REWARD_WEIGHT=globals().get('HEADING_REWARD_WEIGHT',2.0)
CONFIG=TwistConfig(**{**ARCHIVE['audit']['default_config'],'reward_heading':HEADING_REWARD_WEIGHT})
assert CONFIG.minimum_grasp_speed==.2
assert NUM_ROBOTS==64
PHASES=list(DEFAULT_PHASES)
# Ratios, thresholds and min/max steps are editable before training.
# Example: PHASES[1]=replace(PHASES[1],weights=(.5,.5,0.),short_placement_threshold=.7)
# Phase 1 can also be full task: replace(PHASES[0],pickup_only=False).
# Default advancement requires independent evaluation, not training mixture success.
dump(OUTPUT/'implementation_audit.json',ARCHIVE['audit'])
print(json.dumps(ARCHIVE['audit']['config_differences'],indent=2))
print('Possible causes:',ARCHIVE['audit']['cause_candidates'])
'''),md('''## 4. 正常把持済み初期状態

保存済み成功ログの6例から関節q/qd/qdd、相対物体姿勢、台車速度、正常進入経路を参照します。元ログにquintic係数がないため、その状態から安全に継続する制動軌道を再認証します。元軌道の完全再現とは区別します。車輪位相は任意の0で初期化し、速度と保持の運動学を整合させます。指の正面進入監査・両机との衝突・全関節速度を再検証し、不正な状態は採用しません。

学習用3例と搬送評価用3例を分離します。訓練中に同じPPOが実際に成立させた新しい把持状態も、内部軌道ごと保存して学習用バンクへ追加します。評価用バンクへは追加しません。

Bは物体のゴール支持領域まで0.3/0.7 m、Cは1.5 m/元の把持位置です。台車と物体を同じSE(2)変換で移し、台車専用ゴールを作りません。台車・関節速度と保持相対姿勢、共通45秒の物理時計を保ちます。把持済み初期状態に把持報酬は与えません。
'''),code('''# Numeric template construction only; no saved model is ever loaded.
REFERENCE_SAMPLES=ARCHIVE['reference_samples']
TRAIN_SAMPLES=REFERENCE_SAMPLES[::2]
VALIDATION_SAMPLES=REFERENCE_SAMPLES[1::2]
TRAIN_BANK=None
VALIDATION_BANK=None
def prepare_banks():
    train_bank=[reference_state(s,CONFIG) for s in TRAIN_SAMPLES]
    validation_bank=[reference_state(s,CONFIG) for s in VALIDATION_SAMPLES]
    assert not {s['seed'] for s in train_bank}&{s['seed'] for s in validation_bank}
    return train_bank,validation_bank
if RUN_TRAINING or RUN_MULTI_SEED or RUN_FUNCTIONAL_SMOKE or RUN_OPTUNA or RUN_OPTUNA_CONFIRMATION or RUN_BEST_CHECKPOINT_EVALUATION or RUN_PPO_STABILITY:
    TRAIN_BANK,VALIDATION_BANK=prepare_banks()
'''),md('''## 4.5. Optunaによる報酬係数の最適化（明示的に有効化）

`RUN_OPTUNA=True`で開始します。まず現行係数をbaseline trialとして同じ予算で学習し、その後の候補と比較します。既定のpickup探索はPhase1のA・把持のみ終了に限定し、独立評価の正常把持率を最大化します。既定は試行予算内で最良のcheckpointを採点します。全候補・baselineで同じ評価間隔と予算を使います。以前の最終checkpoint採点は`OPTUNA_CHECKPOINT_SELECTION='final'`で選択できます。ソースと選択方式が変わるため、旧studyとは別ディレクトリで実行してください。すべてのtrial/学習seedで新しい単一PPOを作り、1つのtrial内では同じActor-Critic/最適化器を継続します。学習は64台、観測97・行動5、minimum_grasp_speed=.2、認証と幾何、PPO設定を固定します。報酬係数だけを変え、成功ボーナス30を尺度の基準として固定します。

探索対象は接近・挿入・角度・距離・時間と各失敗罰則です。Phase1で搬送を学ばないため、pickup探索では搬送係数を変更しません。把持が安定した後の`OPTUNA_OBJECTIVE='placement'`では、同じPPOの全カリキュラムを予算内で実行し、搬送報酬も探索して元初期状態からの配置率を評価します。これは大きな計算量になります。

探索評価seed40000番台、上位候補確認seed50000番台、カリキュラム進行判定20000番台、最終評価60000番台を分離します。累積報酬や最終評価seedは探索目的に使いません。`OPTUNA_TRAIN_SEEDS`を増やせば各trialを複数学習seedの平均で採点できます。既定は1seedの予備探索です。`RUN_OPTUNA_CONFIRMATION=True`で、上位2候補とbaselineを別の学習seed142/242で新規学習し、40000番台で最良checkpointを選んだ後、未使用の50000番台で1回だけ評価します。確認seedはcheckpoint選択には使いません。

途中打切りは既定で無効です。有効にした場合もbaselineを完走し、最初の3 trialと131072遷移の猶予を設け、同じ途中ステップに正の独立成功率がある場合だけ判定します。全候補0%なら任意の候補を改善と見なさず、係数は採用しません。baselineより厳密に良い場合のみ`APPLY_OPTUNA_BEST=True`でCONFIGへ採用します。確認も実行した場合は確認結果を採用判断に使います。確認なしの採用は暫定値として記録します。

SQLite、trial別モデル・報酬config・学習曲線、trials.csv、search_report.jsonを新しいディレクトリへ保存します。`OPTUNA_DIRECTORY`に互換性のある既存探索を指定すると追加trialを実行できます。コード・物理条件・seed・予算が変わった探索には別ディレクトリが必要です。timeoutは実行中trialを途中で止める保証ではなく、新規trial開始の上限です。

探索中のtrial番号・学習ステップ・独立成功率は出力欄へ表示します。探索モデルを動画で確認する場合は`VIDEO_MODEL_PATH`にtrial内の`seed_42/latest_single_ppo.zip`を指定し、pickup探索では`VIDEO_PICKUP_ONLY=True`にします。

Optunaはこのフラグを有効にした場合だけ追加インストールします。[Optuna Study](https://optuna.readthedocs.io/en/stable/reference/generated/optuna.study.Study.html) / [MedianPruner](https://optuna.readthedocs.io/en/stable/reference/generated/optuna.pruners.MedianPruner.html)
'''),code('''from dataclasses import asdict
from single_pickplace.reward_search import run_search,confirm_candidates,select_config,PICKUP_SPACE,PLACEMENT_SPACE
OPTUNA_SPACE=dict(PICKUP_SPACE if OPTUNA_OBJECTIVE=='pickup' else PLACEMENT_SPACE)
# Edit magnitudes (low,high,log). Penalty signs are restored automatically.
# Example: OPTUNA_SPACE['reward_heading']=(0.,4.,False)
OPTUNA_REPORT=None
OPTUNA_CONFIRMATION=None
if RUN_OPTUNA:
    import importlib.util,subprocess
    if importlib.util.find_spec('optuna') is None:
        subprocess.check_call([sys.executable,'-m','pip','install','optuna>=4.6,<6'])
    SEARCH_DIRECTORY=Path(OPTUNA_DIRECTORY) if OPTUNA_DIRECTORY else OUTPUT/('optuna_'+OPTUNA_OBJECTIVE)
    OPTUNA_BASE_CONFIG=CONFIG
    OPTUNA_REPORT=run_search(OPTUNA_BASE_CONFIG,SEARCH_DIRECTORY,TRAIN_BANK,VALIDATION_BANK,
        objective=OPTUNA_OBJECTIVE,n_trials=OPTUNA_N_TRIALS,trial_steps=OPTUNA_TRIAL_STEPS,
        training_seeds=OPTUNA_TRAIN_SEEDS,evaluation_seeds=OPTUNA_EVAL_SEEDS,
        excluded_evaluation_seeds=SELECTION_SEEDS+OPTUNA_CONFIRM_EVAL_SEEDS+FINAL_SEEDS+BEST_EVAL_SEEDS,
        phases=PHASES,space=OPTUNA_SPACE,robots=NUM_ROBOTS,device=DEVICE,
        rollout_steps=ROLLOUT_STEPS_PER_ROBOT,eval_updates=EVALUATION_INTERVAL_UPDATES,
        pruning=OPTUNA_PRUNING,pruning_min_steps=OPTUNA_PRUNING_MIN_STEPS,
        timeout_seconds=OPTUNA_TIMEOUT_SECONDS,show_progress=SHOW_PROGRESS,checkpoint_selection=OPTUNA_CHECKPOINT_SELECTION)
if RUN_OPTUNA_CONFIRMATION:
    if OPTUNA_REPORT is None:
        if OPTUNA_REPORT_PATH is None:raise ValueError('OPTUNA_REPORT_PATHに保存したsearch_report.jsonを指定してください。')
        OPTUNA_REPORT=json.loads(Path(OPTUNA_REPORT_PATH).read_text())
        OPTUNA_BASE_CONFIG=TwistConfig(**OPTUNA_REPORT['protocol']['base_config'])
    OPTUNA_CONFIRMATION=confirm_candidates(OPTUNA_BASE_CONFIG,OPTUNA_REPORT,
        OUTPUT/('optuna_confirmation_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]),
        TRAIN_BANK,VALIDATION_BANK,training_seeds=OPTUNA_CONFIRM_TRAIN_SEEDS,
        evaluation_seeds=OPTUNA_CONFIRM_EVAL_SEEDS,top_k=OPTUNA_CONFIRM_TOP_K,
        excluded_evaluation_seeds=SELECTION_SEEDS+FINAL_SEEDS+BEST_EVAL_SEEDS,phases=PHASES,device=DEVICE,show_progress=SHOW_PROGRESS)
if OPTUNA_REPORT is not None:
    if APPLY_OPTUNA_BEST:
        CONFIG,adopted=select_config(CONFIG,OPTUNA_REPORT,OPTUNA_CONFIRMATION)
        dump(OUTPUT/'selected_reward_config.json',{'adopted':adopted,'config':asdict(CONFIG),
            'confirmation_used':OPTUNA_CONFIRMATION is not None,'source_search_report':OPTUNA_REPORT['study_database']})
        print('Optuna係数採用:',adopted,'探索baseline:',OPTUNA_REPORT['baseline_score'],'探索best:',OPTUNA_REPORT['best_score'])
        print('現在の報酬係数:',{name:getattr(CONFIG,name) for name in OPTUNA_SPACE})
        if OPTUNA_CONFIRMATION is None:
            print('採用判断は探索seedでの暫定結果です。別seed確認はまだ実行していません。')
        else:
            print('別seed確認:',OPTUNA_CONFIRMATION)
    print('探索完了。後続の本学習は選んだ係数でPPOを新規初期化します。探索モデルの重みは転用しません。')
'''),md('''## 5. カリキュラムと単一モデルの継続学習

|Phase|A：元初期状態|B：短距離保持|C：長距離保持|
|---|---:|---:|---:|
|1|100%|0%|0%|
|2|40%|60%|0%|
|3|30%|40%|30%|
|4|70%|10%|20%|

Phase 1は既定で正常把持時終了（15秒上限）。Phase 2以降のAは45秒の通しタスクです。97観測・5行動は全段階で不変です。各Phaseの最大ステップ上限で閾値未達なら未達として停止し、達成したことにしません。`advance_rule='steps'` の場合だけ固定予算で進めます。Phase切替はrollout間で行い、モデル・価値関数・最適化器を保持します。評価中は学習しません。

Colab出力には約10秒ごと（環境stepが返る時点）にPhase内/累計遷移数、壁時計の処理速度、Phase上限までの推定時間、直近の訓練把持率・配置率を表示します。独立評価中は完了話数を表示し、結果を訓練成績と区別して出力します。早期にPhaseを進める場合があるためETAは最大予算までの目安です。`progress.json`に最新状態、`progress.jsonl`に時系列を保存します。表示間隔は`PROGRESS_INTERVAL_SECONDS`で調整できます。

進行判定の元初期状態評価seedと最終評価seedは分離します。訓練混合の成功率だけではPhaseを進めません。Phase1では正常把持率、以後は短距離・長距離配置率と元初期状態の正常把持/配置率を利用します。
'''),code('''import inspect
from single_pickplace.training import train
if RUN_TRAINING and not {'show_progress','progress_interval_seconds'}<=set(inspect.signature(train).parameters):
    raise RuntimeError('旧版のtrainが読み込まれています。更新版の「3. 内蔵ソースと差分調査」のARCHIVEセルを再実行してください。')
if 'MODEL' not in globals():MODEL=None
if 'REPORT' not in globals():REPORT=None
if RUN_TRAINING:
    MODEL,REPORT=train(CONFIG,TRAIN_BANK,VALIDATION_BANK,PHASES,OUTPUT/f'seed_{TRAINING_SEEDS[0]}',
        seed=TRAINING_SEEDS[0],device=DEVICE,robots=NUM_ROBOTS,
        rollout_steps=ROLLOUT_STEPS_PER_ROBOT,eval_updates=EVALUATION_INTERVAL_UPDATES,
        selection_seeds=SELECTION_SEEDS,eval_episodes=EVAL_EPISODES_PER_COMPONENT,
        show_progress=SHOW_PROGRESS,progress_interval_seconds=PROGRESS_INTERVAL_SECONDS)
    print(REPORT)
'''),md('''## 6. 報酬・終了と記録

関節目標の投影は、旋回を独立に保持し、高さ制約を持つ曲げ・ひねりだけを共同で投影します。合成した目標へ現在のq/qd/qddからC2軌道を作り、CPU/CUDAとも従来の全区間認証を通します。認証できない場合は従来どおり直前の安全な軌道を継続します。

`reference_diagnostics.goal_projection_scales`に関節ごとの投影率、`swivel_projection_scale`と`bend_twist_projection_scale`に成分別の制限を記録します。従来の単一`goal_projection_scale`は「投影後移動量/要求移動量」のノルム比になり、曲げが制限されても旋回が動けば0にはなりません。`requested_goal_feasible`は元の要求目標が実行可能かを別に示します。

投影処理の変更により、同じ重み・同じ行動列でも以前と軌跡が変わる場合があります。既存のモデル/ログは保持し、成功率は新しい学習・独立評価で確認してください。

追加の角度報酬は、グリッパー正面（+x軸）が物体中心を向く方向を評価します。`theta=atan2(object_ee_y,object_ee_x)`、`Phi_heading=(1+cos(theta))/2` とし、`reward_heading * (gamma*Phi_heading(next)-Phi_heading(current))` を加えます。物体そのもののyawや搬送先の机へ腕を向ける報酬ではありません。把持後とterminalではPhiを0に閉じ、保持リセットには付与しません。毎サブステップの差分を足し合わせ、PPOの1ステップに対しgammaを1回だけ適用します。既定係数は`HEADING_REWARD_WEIGHT=2.0`、比較用に0で無効化できます。`reward_components.heading`、終端の角度差、接触直前角度差も記録します。

把持前は元のreach/insertion/距離/時間罰則を維持し、正常把持で元の成功ボーナス30を1回だけ付与します。通しエピソードではその後も同じActor-Criticで継続します。搬送は物体のゴール支持領域を使い、PBRSを `gamma*Phi(next)-Phi(current)` とします。PPOと同じgammaを使い、terminalのPhiは0に閉じます。遠ざかる搬送でPBRSは増えません。失敗で残り時間の費用を回避できないよう、割引残余費用とtimeout以上の終了罰則を課します。時計が観測に含まれる有限時間課題なので、timeoutもbootstrapしないterminalです。

配置は物体全体の支持、物体/台車の並進・回転速度、連続静止時間を満たしてから自動解放します。行動5次元を維持するため開閉行動は追加しません。元実装同様、把持/支持は幾何・記号モデルで摩擦/落下物理は未モデル化です。

正常把持率、左右別指貫通率（rootも別記）、把持速度、把持直前横ずれ、到達率、配置率、最小距離、保持失敗率、timeout、範囲外率を記録します。保持リセットの把持成功は新規把持率に数えず、訓練混合成績・初期状態別成績・元初期状態独立評価を分けます。
'''),md('''## 6.5. PPO更新の安定性比較（任意・長時間）

`RUN_PPO_STABILITY=True`だけを有効にして、設定・内蔵ソース・状態バンク・このセルを実行します。Optunaは実行せず、CONFIGの報酬・幾何・速度条件を固定します。既定の`PPO_STABILITY_CONFIG_PATH='auto'`では保存済み最良モデルがある最新の学習ディレクトリからprotocol.jsonを探し、前回の報酬設定を使います。見つからなければCONFIGを使うことを表示します。手動パスも指定でき、NoneならCONFIGを使います。設定値だけを読み、モデル重みは読み込みません。

baseline: 学習率0.0003・10 epochs・KL制限なし、gentle: 0.0001・3 epochs、gentle_kl: gentle＋target_kl=0.01の3条件です。KL制限はSB3の早期更新停止で、学習停止や重みの巻戻しではありません。gentleとgentle_klでKL制限の効果を分けて確認できます。学習率とepochsの個別寄与はこの比較だけでは分離できません。

全条件で64台・同じ初期重みseed・Phase1把持のみ・397312遷移・同じ評価間隔を使い、成功しても同じ予算まで継続します。各実験内のモデル・最適化器は継続し、全パラメータを学習します。既定2学習seedで計6学習なので自動実行しません。選択用80000番台、最終/最良モデルの確認用90000番台各20件を分離し、確認結果をモデル選択へ戻しません。

`ppo_updates.jsonl`に毎rollout更新のapprox_kl・clip_fraction・entropy_loss・value_loss・explained_variance等を保存し、learning_curveにも直近更新を記録します。comparison.jsonで最良/最終成功率、最良から最終への低下量、最良以降の平均成功率、別seedの最良/最終成功率を比較してください。低下量が小さくても全期間0%なら改善とは扱いません。20件評価は粗いため、複数学習seedで傾向を確認します。既存ログは上書きしません。
'''),code('''PPO_STABILITY_REPORT=None
if RUN_PPO_STABILITY:
    if RUN_TRAINING or RUN_MULTI_SEED or RUN_OPTUNA or RUN_OPTUNA_CONFIRMATION:
        raise ValueError('PPO安定性比較では他の学習フラグをFalseにしてください。')
    from single_pickplace.update_stability import run_update_stability
    stability_config=CONFIG
    stability_config_path=PPO_STABILITY_CONFIG_PATH
    if stability_config_path=='auto':
        from single_pickplace.best_checkpoint import select_checkpoint_directory
        try:
            stability_config_path=select_checkpoint_directory(search_roots=[Path.cwd(),OUTPUT.parent])/'protocol.json'
        except FileNotFoundError:
            stability_config_path=None
            print('過去の学習設定がないためCONFIGを比較の基準に使います。')
    if stability_config_path is not None:
        stability_config=TwistConfig(**json.loads(Path(stability_config_path).read_text())['config'])
        print('PPO比較の共通設定:',stability_config_path)
    PPO_STABILITY_REPORT=run_update_stability(stability_config,TRAIN_BANK,VALIDATION_BANK,PHASES[0],
        OUTPUT/'ppo_update_stability',training_seeds=PPO_STABILITY_TRAIN_SEEDS,
        steps=PPO_STABILITY_STEPS,device=DEVICE,rollout_steps=ROLLOUT_STEPS_PER_ROBOT,
        eval_updates=EVALUATION_INTERVAL_UPDATES,show_progress=SHOW_PROGRESS)
    print(PPO_STABILITY_REPORT['summary'])
'''),md('## 7. 短時間の機能確認（任意）'),code('''if RUN_FUNCTIONAL_SMOKE:
    result=smoke(CONFIG,TRAIN_BANK,device=DEVICE)
    dump(OUTPUT/'functional_smoke.json',result);print(result)
'''),md('## 8. 最終通し評価・複数seed（既定は実行しない）'),code('''if RUN_FINAL_EVALUATION:
    if MODEL is None:raise ValueError('Train a new single PPO first')
    result=evaluate(MODEL,CONFIG,VALIDATION_BANK,FINAL_SEEDS,device=DEVICE,components=False)
    dump(OUTPUT/'final_original_start_evaluation.json',result);print(result)
if RUN_MULTI_SEED:
    results=multi_seed(CONFIG,TRAIN_BANK,VALIDATION_BANK,PHASES,OUTPUT/'replicates',
        training_seeds=TRAINING_SEEDS,selection_seeds=SELECTION_SEEDS,final_seeds=FINAL_SEEDS,
        device=DEVICE,robots=NUM_ROBOTS,rollout_steps=ROLLOUT_STEPS_PER_ROBOT,
        eval_updates=EVALUATION_INTERVAL_UPDATES,eval_episodes=EVAL_EPISODES_PER_COMPONENT,
        show_progress=SHOW_PROGRESS,progress_interval_seconds=PROGRESS_INTERVAL_SECONDS)
    print(results['summary'])
'''),md('''## 8.5. 最良checkpointの保存と別seed評価

独立評価の成功率が改善した時点のモデルを、`latest_single_ppo.zip`・Phase最終モデルとは別に保存します。把持のみは`best_pickup_probe_single_ppo.zip`、元初期状態からの通しタスクは`best_original_start_single_ppo.zip`、短距離/長距離保持は`best_B_single_ppo.zip`/`best_C_single_ppo.zip`です。これは同じ単一PPOのスナップショットで、学習中の方策・価値関数・最適化器を読み戻したり切り替えたりしません。

`best_checkpoints.json`に成功率・選択に使ったseed・Phase・遷移数・重みhashを記録します。同点なら先に保存したモデルを保持します。配置率が同点の場合は到達率を、元初期状態からの評価ではさらに把持率を比較し、選択理由を記録します。0%のモデルを保存しても成功とは扱いません。選択時の評価エピソードも保存します。

`RUN_BEST_CHECKPOINT_EVALUATION=True`で、選択に使っていない70000番台のseedで保存モデルを評価します。初期条件（把持のみ/通し/保持済み）は選択時と揃え、把持と配置の成功率を分けます。この結果で最良モデルを更新しません。学習ディレクトリは自動選択します。同じ実行の本学習、Optunaの最高trial・最初の学習seedを優先し、なければ作業フォルダ内の`single_ppo_curriculum_*`から指定タスクの最良モデルがある最新の保存先を選び、パスを表示します。必要な場合のみ`BEST_CHECKPOINT_DIRECTORY`で手動指定できます。複数seed確認・最終評価とは別の追加評価なので、必要なときだけ実行してください。

過去の実行に`best_checkpoints.json`がない場合、途中の重みはログから復元できません。今回の更新以降の学習から保存されます。元のモデル・ログは上書きしません。
'''),code('''if RUN_BEST_CHECKPOINT_EVALUATION:
    from single_pickplace.best_checkpoint import evaluate_best_checkpoint,select_checkpoint_directory
    from single_pickplace.progress import TrainingProgress
    best_preferred=[]
    if REPORT is not None and REPORT.get('directory'):
        best_preferred.append(REPORT['directory'])
    if OPTUNA_REPORT is not None and OPTUNA_REPORT['best_trial'] is not None:
        best_preferred.append(Path(OPTUNA_REPORT['study_database']).parent/f"trial_{OPTUNA_REPORT['best_trial']:04d}"/f"seed_{OPTUNA_REPORT['protocol']['training_seeds'][0]}")
    best_directory=select_checkpoint_directory(kind=BEST_CHECKPOINT_KIND,
        explicit=BEST_CHECKPOINT_DIRECTORY,preferred=best_preferred,
        search_roots=[Path.cwd(),OUTPUT.parent])
    print('評価する学習ディレクトリ:',best_directory)
    best_output=OUTPUT/('best_checkpoint_evaluation_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6])
    best_progress=TrainingProgress(OUTPUT,None,PROGRESS_INTERVAL_SECONDS,SHOW_PROGRESS)
    BEST_CHECKPOINT_RESULT=evaluate_best_checkpoint(best_directory,BEST_EVAL_SEEDS,
        kind=BEST_CHECKPOINT_KIND,device=DEVICE,output_directory=best_output,
        validation_bank=VALIDATION_BANK or (),
        excluded_seeds=SELECTION_SEEDS+OPTUNA_EVAL_SEEDS+OPTUNA_CONFIRM_EVAL_SEEDS+FINAL_SEEDS,
        progress=best_progress)
    print('最良モデルの別seed評価:',BEST_CHECKPOINT_RESULT['metrics'])
    print('結果保存先:',best_output)
'''),md('''## 9. 評価動画（MP4）

`RUN_VIDEO=True`で、元の初期状態から指定seedを動画化します。`VIDEO_MODEL_PATH=None`なら学習セルの`MODEL`、保存済みモデルなら自分で学習した単一PPOの`.zip`を指定します。対応するconfigは同じフォルダの`protocol.json`から読みます。別の場所なら`VIDEO_CONFIG_PATH`を指定してください。元の把持専用86観測モデルは使用できません。

学習・大量評価をやり直す必要はありません。既定は通しタスクで、Phase1と同じ条件を確認する場合は`VIDEO_PICKUP_ONLY=True`にします。動画評価は1台だけを独立再生し、64台の学習設定は変更しません。seedごとに新しいフォルダへMP4・状態トレース・終了理由を保存します。初期状態から失敗に至る様子もそのまま表示します。録画時間上限を指定した場合は`recording_limit`と明記し、環境の失敗とは区別します。

最良モデルの動画は`VIDEO_MODEL_PATH`に`best_pickup_probe_single_ppo.zip`等を指定します。把持のみcheckpointなら`VIDEO_PICKUP_ONLY=True`にしてください。

モデルと正規化設定は保存済み実験に合わせ、方策の重みや最適化器を更新しません。全フレームをメモリへ溜めずFFmpegへ順次送信します。
'''),code('''VIDEO_FILES=[]
if RUN_VIDEO:
    from single_pickplace.video import load_video_model,record_episode,export_video
    from IPython.display import display,Video,FileLink
    if VIDEO_MODEL_PATH is None:
        if MODEL is None:raise ValueError('MODELがありません。VIDEO_MODEL_PATHに学習済み単一PPOの.zipを指定してください。')
        video_model,video_config=MODEL,CONFIG
    else:
        video_model,video_config=load_video_model(VIDEO_MODEL_PATH,DEVICE,VIDEO_CONFIG_PATH)
    VIDEO_OUTPUT=OUTPUT/('videos_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6])
    for video_seed in VIDEO_SEEDS:
        trace,result=record_episode(video_model,video_config,video_seed,DEVICE,
            pickup_only=VIDEO_PICKUP_ONLY,max_seconds=VIDEO_MAX_SECONDS)
        video_file,video_report=export_video(trace,result,VIDEO_OUTPUT/f'seed_{video_seed}',fps=VIDEO_FPS,speed=VIDEO_SPEED)
        VIDEO_FILES.append(str(video_file))
        display(Video(str(video_file),embed=True));display(FileLink(str(video_file)))
        print(video_report)
    print('動画保存先:',VIDEO_OUTPUT)
# Colab download, if desired: from google.colab import files; files.download(VIDEO_FILES[0])
'''),md('''## 実行手順

1. このNotebookだけをColabへアップロードし、GPUランタイムを選択します。
2. 依存関係セルを実行し、Experiment configとPhase設定を確認します。
3. 必要なら `RUN_FUNCTIONAL_SMOKE=True` で短い確認だけを実行します。更新版を同じカーネルで使う場合は「3. 内蔵ソースと差分調査」の`ARCHIVE=json.loads`セルを先に再実行します。旧モジュールは更新し、同一ソースの再実行ではCUDA認証器を含む読込済み状態を保持します。
4. 報酬係数探索は`RUN_OPTUNA=True`。必要なら`RUN_OPTUNA_CONFIRMATION=True`で上位候補を確認します。探索のみなら他の学習・評価・動画フラグはFalseのままにします。
5. 本学習は `RUN_TRAINING=True`。Phase1から同じPPOを継続します。探索と同時に有効にすれば、探索後に選んだ係数で本学習を開始します。
6. 学習後に `RUN_FINAL_EVALUATION=True` で元初期状態からの配置成功率を測ります。
7. 再現性実験は別実行で `RUN_MULTI_SEED=True` とし、`RUN_TRAINING=False` にします。
8. 最良モデルの別seed評価は`RUN_BEST_CHECKPOINT_EVALUATION=True`。学習ディレクトリは自動選択されます（`BEST_CHECKPOINT_DIRECTORY=None`のままで実行）。
9. 動画は`RUN_VIDEO=True`。保存済みの単一PPOを使う場合は`VIDEO_MODEL_PATH`を指定します。
10. 新しいOUTPUTディレクトリをダウンロードして保存します。既存のモデルやログは上書きしません。

CUDAの速度/成功率改善は実学習後に評価してください。閾値未達の場合はlearning_curve.jsonの独立把持・短距離/長距離配置成績からボトルネックを確認します。既存モデルの性能を新モデルの実測値として表示しません。
''')]
    notebook={'cells':cells,'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'colab':{'name':DESTINATION.name}}}
    for i,cell in enumerate(cells):
        cell['id']=f'single-ppo-{i}'
        if cell['cell_type']=='code':compile(''.join(cell['source']),f'cell_{i}','exec')
    DESTINATION.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n')
    Path(__file__).with_name('implementation_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    diffs=[]
    for key in report['changed_modules']:
        diffs.extend(difflib.unified_diff(grasp_source_lines(g,key),grasp_source_lines(t,key),fromfile='grasp/'+key,tofile='transport/'+key))
    Path(__file__).with_name('original_implementation.diff').write_text(''.join(diffs))
    for path,digest in before.items():
        if sha256(path)!=digest:raise AssertionError('Original modified: '+str(path))
    return DESTINATION

def grasp_source_lines(sources,key):return sources.get(key,'').splitlines(True)

if __name__=='__main__':print(build())
