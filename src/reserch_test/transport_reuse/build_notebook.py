"""Build the independent, fully bundled Colab notebook without editing inputs."""
from pathlib import Path
import ast,base64,csv,json,hashlib,difflib
from .bundle import extract,retarget,adapt_transport,canonical_hashes,sha256

ROOT=Path(__file__).resolve().parents[1]
GRASP=ROOT/'planar_grasp_colab_multi_gpu.ipynb'
TRANSPORT=ROOT/'planar_grasp_colab_transport.ipynb'
CHECKPOINT=ROOT/'multi_gpu_output_20261119_191732_d070c6c5/fresh_training/best_model.zip'
DESTINATION=ROOT/'planar_grasp_colab_transport_reuse.ipynb'


def prepare():
    frozen,fp=extract(GRASP);transport,tp=extract(TRANSPORT)
    fs,fpk=retarget(frozen,fp,'reuse_grasp')
    ts,tpk=retarget(adapt_transport(transport),tp,'reuse_transport')
    sources={**fs,**ts,'reuse_core':'"""Bundled frozen-grasp/transport coordination."""'}
    packages=fpk|tpk|{'reuse_core'}
    for name in ('runtime','bank_env','transfer','learning'):
        sources['reuse_core.'+name]=(Path(__file__).with_name(name+'.py')).read_text()
    return sources,packages,frozen,transport


def audit(frozen,transport):
    run=CHECKPOINT.parent.parent
    original_report=json.loads((run/'run_report.json').read_text())
    expected={}
    with (run/'trained_policy_20/episodes.csv').open() as stream:
        for index,row in enumerate(csv.DictReader(stream)):
            expected[str(1000+index)]={'reason':row['reason'],'success':row['success']=='True'}
    changed={key:{'grasp_sha256':canonical_hashes(frozen)[key],
                  'transport_sha256':canonical_hashes(transport).get(key)}
             for key in frozen if frozen[key]!=transport.get(key)}
    for key,value in canonical_hashes(frozen).items():
        if original_report['source_sha256'].get(key)!=value:raise RuntimeError('Checkpoint source differs from frozen notebook: '+key)
    return {'input_sha256':{GRASP.name:sha256(GRASP),TRANSPORT.name:sha256(TRANSPORT),str(CHECKPOINT.relative_to(ROOT)):sha256(CHECKPOINT)},
        'checkpoint_source_hashes_verified':True,'changed_modules':changed,
        'recorded_grasp_success_rate':original_report['summary']['success_rate'],
        'native_observation_dim':86,'transport_observation_dim':96,'action_dim':5,
        'native_speed_mapping':'(a0+1)*max_speed/2','transport_speed_mapping':'a0*max_speed',
        'native_normalization':'original environment normalization; no VecNormalize in this checkpoint',
        'observation_difference':'destination, carrying, placement; two-table vs one-table LiDAR; clock',
        'handoff':'same robot/drive/arm/gripper objects; preserve wheel angles, reference derivatives, plan, physical time',
        'B_transfer':'frozen actor/value encoders plus separate learned full transport branch; no action/value heads transferred',
        'B_limitation':'reverse has no original grasp-action analogue; explicit legacy zero-forward representation plus signed full transport branch',
        'comparison':'same 64 robots, task geometry, total deadline and training-budget ceiling; actual interaction costs reported',
        'checkpoint_reference':{'checkpoint_sha256':sha256(CHECKPOINT),'success_rate':original_report['summary']['success_rate'],'episodes':expected}}


def code(text):return {'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':text.splitlines(True)}
def md(text):return {'cell_type':'markdown','metadata':{},'source':text.splitlines(True)}


def build():
    before={path:sha256(path) for path in (GRASP,TRANSPORT,CHECKPOINT)}
    sources,packages,frozen,transport=prepare();report=audit(frozen,transport)
    dump_path=Path(__file__).with_name('compatibility_audit.json')
    dump_path.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    original=json.loads(GRASP.read_text());bootstrap=''.join(original['cells'][2]['source']).replace("    'optuna':'>=4.6,<6',\n",'')
    archive={'sources':sources,'packages':sorted(packages),'loader':Path(__file__).with_name('bundle.py').read_text(),
        'audit':report,'checkpoint_b64':base64.b64encode(CHECKPOINT.read_bytes()).decode(),
        'grasp_config':json.loads((CHECKPOINT.parent/'config.json').read_text())}
    cells=[md('''# 凍結済み把持PPOを使う2机間搬送・配置（A/B/C比較）

元の把持Notebook・搬送Notebook・モデルを変更せず、両方の実装スナップショットと把持チェックポイントをこの1ファイルへ内蔵します。ColabへこのNotebookだけをアップロードして実行できます。別の成功モデルを使う場合はチェックポイント・正確なconfig.json・必要ならVecNormalizeを指定してください。

内蔵モデルの保存済み評価は6/20＝30%です。成功済みという申告を100%と解釈せず、元の20 seedを再実行するセルも用意しています。既定では大量評価・学習・Optunaを実行しません。短い再現確認と機能テストだけを明示的に有効化できます。

Aは凍結把持PPO＋独立搬送PPO、Bは同じ把持PPO＋特徴層を転移した搬送PPO、Cは従来型の新規初期化による通しPPOです。台車専用の目標位置は設けません。
'''),md('## 1. 依存ライブラリ\n\n既存CUDA PyTorchを維持します。初期段階でOptunaは導入・実行しません。\n'),code(bootstrap),
        md('''## 2. 設定（既定は学習・大量評価を実行しない）

本学習を開始するには後続セルの対応フラグを変更します。64台を維持します。元の把持モデルは読み取り専用で、搬送用の最適化器へ渡しません。学習用・検証用の把持状態バンクは別seedから収集してください。再現確認用seedの状態は訓練へ流用しません。
'''),code('''from pathlib import Path
from datetime import datetime
import json,base64,hashlib,sys,numpy as np,torch
OUTPUT=Path.cwd()/('transport_reuse_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
OUTPUT.mkdir(exist_ok=False)
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
NUM_ROBOTS=64
RUN_OPTUNA=False
assert not RUN_OPTUNA
GRASP_CHECKPOINT_PATH=None  # None: use immutable checkpoint embedded below
GRASP_CONFIG_PATH=None
GRASP_VECNORMALIZE_PATH=None
RUN_SHORT_REPRODUCTION=False
RUN_FULL_REPRODUCTION=False
COLLECT_TRAIN_BANK=False
COLLECT_VALIDATION_BANK=False
RUN_A=False
RUN_B=False
RUN_C=False
RUN_GAMMA_COMPARISON=False
SHORT_REPRO_SEEDS=[1000,1003]
TRAIN_CAPTURE_SEEDS=list(range(40000,40128))
VALIDATION_CAPTURE_SEEDS=list(range(50000,50128))
FINAL_EVALUATION_SEEDS=list(range(60000,60020))
TRAIN_BANK_PATH=OUTPUT/'captures_train.json'
VALIDATION_BANK_PATH=OUTPUT/'captures_validation.json'
MAX_CAPTURE_STATES=32
TOTAL_TRAINING_STEPS=2_000_000
GAMMA=.995  # testable alternatives: .99, .995, .997
GAMMA_CANDIDATES=[.99,.995,.997]
PLACEMENT_THRESHOLD=.8
EVALUATION_EPISODES=20
TRANSPORT_HORIZON_SECONDS=45.
torch.set_num_threads(1)
print('device:',DEVICE,'parallel robots:',NUM_ROBOTS,'Optuna:',RUN_OPTUNA)
'''),md('## 3. 内蔵ソース・変更しない把持モデル\n\n2つの実装を別名前空間へ読み込みます。元モデルとのコードhash一致をビルド時に検証しています。\n'),
        code("ARCHIVE=json.loads(r'''"+json.dumps(archive,ensure_ascii=False)+"''')\nloader_namespace={'__name__':'_reuse_bundle_loader'}\nexec(compile(ARCHIVE['loader'],'<reuse-loader>','exec'),loader_namespace)\nBUNDLE_LOADER=loader_namespace['BundleLoader'](ARCHIVE['sources'],ARCHIVE['packages']).install()\n"),
        code('''from dataclasses import replace
from reuse_core.runtime import FrozenGrasp,compatible_transport_config,CaptureBank,collect_bank,dump,file_hash
from reuse_core.learning import train_curriculum,train_from_scratch,evaluate_connected,run_comparisons
frozen_directory=OUTPUT/'immutable_grasp';frozen_directory.mkdir()
if GRASP_CHECKPOINT_PATH is None:
    checkpoint=frozen_directory/'grasp_policy.zip'
    checkpoint.write_bytes(base64.b64decode(ARCHIVE['checkpoint_b64']))
    config_path=frozen_directory/'config.json';dump(config_path,ARCHIVE['grasp_config'])
    checkpoint.chmod(0o444);config_path.chmod(0o444)
else:
    checkpoint=Path(GRASP_CHECKPOINT_PATH)
    config_path=Path(GRASP_CONFIG_PATH) if GRASP_CONFIG_PATH else checkpoint.parent/'config.json'
provider=FrozenGrasp(checkpoint,config_path,normalizer_path=GRASP_VECNORMALIZE_PATH,device=DEVICE,
    reference=ARCHIVE['audit']['checkpoint_reference'])
config=compatible_transport_config(provider.config,duration=TRANSPORT_HORIZON_SECONDS,gamma=GAMMA)
dump(OUTPUT/'compatibility_audit.json',ARCHIVE['audit'])
dump(OUTPUT/'transport_config.json',config.__dict__)
print('native grasp:',provider.model.observation_space,provider.model.action_space)
print('checkpoint SHA256:',provider.checkpoint_hash)
print('grasp frozen:',all(not p.requires_grad for p in provider.model.policy.parameters()))
'''),md('''## 4. 把持成功率の再現確認

短い確認は既知の失敗・成功各1 seedです。これは20回の成功率再現そのものではありません。元の全20 seedを確認する場合だけRUN_FULL_REPRODUCTION=Trueにします。別チェックポイントには別のconfig・正規化統計が必要です。読込時に次元が合うだけでは互換と判定しません。
'''),code('''if RUN_SHORT_REPRODUCTION:
    short=provider.reproduce(SHORT_REPRO_SEEDS)
    dump(OUTPUT/'short_reproduction.json',short);print(short)
if RUN_FULL_REPRODUCTION:
    full=provider.reproduce(list(range(1000,1020)))
    dump(OUTPUT/'full_reproduction.json',full);print(full)
provider.assert_unchanged()
'''),md('''## 5. 正常把持状態のバンクを収集

指貫通なし・正面進入・最低速度条件を満たす把持だけを保存します。相対物体姿勢、台車速度、車輪角、アームのq/qd/qdd、参照軌道・進行時刻を保存します。近距離リセットは物体のゴール領域までの距離を0.3→0.7→1.5 mとし、最後は元の把持位置を使います。SE(2)変換で物体とロボットを一緒に移し、相対保持姿勢・速度を保ちます。両机との現在・直後の衝突がある変換は棄却します。

この収集も既定では実行しません。学習・検証バンクのseedは分離し、1000番台の再現データを混ぜません。
'''),code('''if COLLECT_TRAIN_BANK:
    bank,stats=collect_bank(provider,TRAIN_CAPTURE_SEEDS,config,MAX_CAPTURE_STATES,purpose='train')
    bank.save(TRAIN_BANK_PATH);dump(OUTPUT/'train_bank_collection.json',stats);print(stats)
if COLLECT_VALIDATION_BANK:
    bank,stats=collect_bank(provider,VALIDATION_CAPTURE_SEEDS,config,MAX_CAPTURE_STATES,purpose='validation')
    bank.save(VALIDATION_BANK_PATH);dump(OUTPUT/'validation_bank_collection.json',stats);print(stats)
'''),md('''## 6. A/B/Cの学習セル（明示的に有効にする）

A/Bは同じ64台・段階リセット・予算上限で比較します。配置率が閾値を超えなければ次段階へ進まず、未達を記録します。Cは把持から新規初期化で学習します。いずれも物体のゴール領域を使い、台車の固定目標は使いません。全体のタスク期限は45秒、A/Bの把持部分は元の15秒制限を維持します。物理時計を切替時に0へ戻しません。

Bは元の86特徴を明示的に対応付けて生成し、元のactor/critic特徴層をコピー・凍結します。96次元の搬送情報は別の学習可能な枝で全て使用し、新しい行動・価値出力を学習します。次元の切り詰め・ゼロ埋めや、前進用出力層の後退用への流用は行いません。旧方策には後退の行動表現がないため、旧特徴側の前行動は前進0相当、実際の後退量は搬送枝で扱います。BはAより特徴層が増えるため、学習可能・凍結パラメータ数も記録します。保持・後退状態は元の把持方策の学習分布外なので、特徴転移の効果は実験で確認し、Aの既定経路にはしません。
'''),code('''trained={}
if RUN_A or RUN_B:
    train_bank=CaptureBank.load(TRAIN_BANK_PATH,provider,'train')
    validation_bank=CaptureBank.load(VALIDATION_BANK_PATH,provider,'validation')
for mode,enabled in [('A',RUN_A),('B',RUN_B),('C',RUN_C)]:
    if not enabled:continue
    directory=OUTPUT/(mode+'_gamma_'+str(GAMMA))
    if mode=='C':model,report=train_from_scratch(provider,config,directory,robots=NUM_ROBOTS,
        total_steps=TOTAL_TRAINING_STEPS,device=DEVICE)
    else:model,report=train_curriculum(provider,train_bank,validation_bank,config,directory,mode,
        robots=NUM_ROBOTS,total_steps=TOTAL_TRAINING_STEPS,placement_threshold=PLACEMENT_THRESHOLD,
        eval_episodes=EVALUATION_EPISODES,device=DEVICE)
    trained[mode]=model
    print(mode,report)
provider.assert_unchanged()
'''),md('''## 7. 方策接続と評価

A/Bでは正常把持時に同じ台車・アーム・グリッパを渡します。reset・arm.reset・drive.resetを呼びません。物体姿勢のジャンプ、最初の実速度・関節速度の変化、保持失敗を記録します。把持速度条件未達や指貫通なら搬送へ移行しません。元把持の観測は元の1机LiDARを保ち、新しい机は別の物理衝突ガードで保護します。この追加障害物がある接続課題と、元の単体把持再現は分けて報告します。

到達率は把持物体の全体が机上へ入った履歴、配置率は静止・解除の完了です。摩擦や落下は元実装と同様に未モデル化で、保持失敗は状態不整合の検出です。初めはAの成功を確認し、単一方策への統合はまだ行いません。
'''),code('''# This cell is also opt-in; it does not evaluate unloaded/untrained models.
RUN_FINAL_EVALUATION=False
if RUN_FINAL_EVALUATION:
    for mode,model in trained.items():
        result=evaluate_connected(provider,model,config,FINAL_EVALUATION_SEEDS,mode)
        dump(OUTPUT/(mode+'_full_task_evaluation.json'),result)
        print(mode,result['metrics'])
'''),md('''## 8. gamma比較セル（既定では実行しない）

gamma=.99/.995/.997をPPOとポテンシャル報酬の双方へ同じ値で渡します。途中失敗には、終了で回避した残り時間の割引コストを加算し、早期の範囲外・保持失敗が待機より得になることを防ぎます。timeoutはタスク本来の終了として扱います。閉路でポテンシャル報酬が増えないこと、成功・範囲外・timeout・保持失敗を短い機能テストで検証します。

このセルはA/B/C×3 gammaの長時間実験です。実行フラグはFalseのまま配布します。Optunaは実行しません。Bの追加特徴層という構造差もあるため、単純に重み転移だけの効果と断定しないでください。
'''),code('''if RUN_GAMMA_COMPARISON:
    train_bank=CaptureBank.load(TRAIN_BANK_PATH,provider,'train')
    validation_bank=CaptureBank.load(VALIDATION_BANK_PATH,provider,'validation')
    comparisons=run_comparisons(provider,train_bank,validation_bank,config,OUTPUT/'comparisons',
        modes=('A','B','C'),gammas=GAMMA_CANDIDATES,training_seeds=(42,),
        evaluation_seeds=FINAL_EVALUATION_SEEDS,total_steps=TOTAL_TRAINING_STEPS,device=DEVICE)
    print([(r['training']['method'],r['training']['gamma'],r['evaluation']['metrics']) for r in comparisons])
provider.assert_unchanged()
print('No original file/model was overwritten. Output:',OUTPUT)
''')]
    notebook={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
        'language_info':{'name':'python','version':'3.12'},'colab':{'name':DESTINATION.name}},'nbformat':4,'nbformat_minor':5}
    for i,cell in enumerate(cells):
        if cell['cell_type']=='code':compile(''.join(cell['source']),f'cell_{i}','exec')
    DESTINATION.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n')
    for path,value in before.items():
        if sha256(path)!=value:raise AssertionError('Original input modified: '+str(path))
    return DESTINATION,report


if __name__=='__main__':
    path,report=build();print(path);print('Frozen checkpoint:',report['input_sha256'][str(CHECKPOINT.relative_to(ROOT))])
