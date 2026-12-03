"""Validation-selected snapshots of one PPO and disjoint-seed evaluation."""
from pathlib import Path
import copy,hashlib,json,sys
from .state import dump

RANK_FIELDS={
 'pickup_probe':('normal_pickup_rate',),
 'original_start':('placement_success_rate','transport_arrival_rate','normal_pickup_rate'),
 'B':('placement_success_rate','transport_arrival_rate'),
 'C':('placement_success_rate','transport_arrival_rate')}

def runtime_fingerprint():
    sources=getattr(sys.modules[__package__].__loader__,'sources',None)
    if sources is None:
        root=Path(__file__).resolve().parent
        sources={str(p.relative_to(root)):p.read_text() for p in sorted(root.rglob('*.py'))}
    return hashlib.sha256(json.dumps(sources,sort_keys=True).encode()).hexdigest()

def _atomic_json(path,value):
    path=Path(path);temporary=path.with_name(path.name+'.tmp')
    dump(temporary,value);temporary.replace(path)

class BestCheckpoints:
    def __init__(self,directory,selection_seeds,show_progress=True):
        self.directory=Path(directory);self.selection_seeds=list(selection_seeds)
        self.entries={};self.show_progress=show_progress

    def update(self,model,evaluation,phase,optimizer_step):
        from .training import model_hash
        updates=[]
        for kind,fields in RANK_FIELDS.items():
            if kind not in evaluation:continue
            payload=evaluation[kind];metrics=payload['metrics']
            primary=metrics.get(fields[0])
            if primary is None:continue
            rank=tuple(float(metrics.get(field) or 0.) for field in fields)
            previous=self.entries.get(kind)
            if previous is not None and rank<=tuple(previous['rank']):continue
            name=f'best_{kind}_single_ppo.zip';path=self.directory/name
            temporary=self.directory/(name+'.tmp.zip')
            # save() includes the PPO optimizer. No load/set_parameters call
            # touches the live model: all learning state continues unchanged.
            model.save(temporary);temporary.replace(path)
            metadata={'kind':kind,'filename':name,'phase':phase,'training_timesteps':int(model.num_timesteps),
              'optimizer_step':int(optimizer_step),'score_name':fields[0],'score':float(primary),
              'positive_validation_success':float(primary)>0,'rank_fields':list(fields),'rank':list(rank),
              'selection_seeds':self.selection_seeds,'training_seed':getattr(model,'seed',None),'selection_metrics':copy.deepcopy(metrics),
              'pickup_only':kind=='pickup_probe','checkpoint_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
              'model_weights_sha256':model_hash(model),'runtime_sha256':runtime_fingerprint()}
            self.entries[kind]=metadata;updates.append(metadata)
            _atomic_json(self.directory/f'best_{kind}_selection.json',{'checkpoint':metadata,'evaluation':payload})
            _atomic_json(self.directory/'best_checkpoints.json',self.entries)
            if self.show_progress:
                print(f'[最良モデル保存] {kind}: {primary:.1%}・{model.num_timesteps:,}遷移・{name}',flush=True)
        return updates

def select_checkpoint_directory(kind='pickup_probe',explicit=None,preferred=(),search_roots=()):
    """Prefer current-run results, then newest saved compatible run; never load weights."""
    if kind not in RANK_FIELDS:raise ValueError('Unknown best-checkpoint kind')
    def valid(directory):
        try:
            directory=Path(directory).expanduser().resolve()
            index=directory/'best_checkpoints.json'
            if (directory/'test_only.json').exists():return False
            entry=json.loads(index.read_text())[kind]
            return (directory/entry['filename']).is_file()
        except (OSError,ValueError,KeyError,TypeError):return False
    if explicit is not None:
        if not valid(explicit):raise FileNotFoundError(f'指定先に {kind} の最良モデルがありません: {explicit}')
        return Path(explicit).expanduser().resolve()
    for directory in preferred:
        if directory is not None and valid(directory):return Path(directory).expanduser().resolve()
    candidates={}
    for root in search_roots:
        root=Path(root).expanduser().resolve()
        if not root.is_dir():continue
        # Restrict recursive discovery to this notebook's experiment directories.
        runs=[root] if root.name.startswith('single_ppo_curriculum_') else list(root.glob('single_ppo_curriculum_*'))
        if valid(root):candidates[root]=(root/'best_checkpoints.json').stat().st_mtime_ns
        for run in runs:
            if not run.is_dir():continue
            for index in run.rglob('best_checkpoints.json'):
                if valid(index.parent):candidates[index.parent]=index.stat().st_mtime_ns
    if not candidates:
        raise FileNotFoundError(f'{kind} の保存済み最良モデルが見つかりません。更新版で学習するか、保存した学習出力を作業フォルダへ戻してください。')
    return max(candidates,key=lambda directory:(candidates[directory],str(directory)))

def evaluate_best_checkpoint(training_directory,evaluation_seeds,kind='pickup_probe',device='cpu',
                             output_directory=None,validation_bank=(),excluded_seeds=(),progress=None):
    """Evaluate a saved snapshot without updating selection or live PPO state."""
    if kind not in RANK_FIELDS:raise ValueError('Unknown best-checkpoint kind')
    directory=Path(training_directory).expanduser().resolve();index=directory/'best_checkpoints.json'
    if not index.exists():
        raise FileNotFoundError('最良モデルの記録がありません。旧実行の途中モデルはログから復元できません。更新版での学習から保存されます。')
    entries=json.loads(index.read_text())
    if kind not in entries:raise ValueError('This task was not evaluated during training: '+kind)
    metadata=entries[kind];seeds=list(evaluation_seeds)
    if not seeds or len(seeds)!=len(set(seeds)):raise ValueError('Distinct nonempty evaluation seeds required')
    reserved=set(metadata['selection_seeds'])|set(excluded_seeds)
    training_seed=metadata.get('training_seed')
    protocol=directory/'protocol.json'
    if training_seed is None and protocol.exists():training_seed=json.loads(protocol.read_text()).get('seed')
    if training_seed is not None:reserved.add(training_seed)
    if set(seeds)&reserved:
        raise ValueError('Best-model evaluation seeds overlap model-selection or reserved seeds')
    checkpoint=directory/metadata['filename']
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=metadata['checkpoint_sha256']:
        raise ValueError('Saved best checkpoint does not match its metadata')
    if output_directory is not None:
        output_directory=Path(output_directory);output_directory.mkdir(parents=True,exist_ok=False)
    from .video import load_video_model
    from .training import evaluate_component,model_hash,rng_snapshot,rng_restore
    saved=rng_snapshot();model=None;training_mode=None
    try:
        model,config=load_video_model(checkpoint,device)
        training_mode=model.policy.training
        if model_hash(model)!=metadata['model_weights_sha256']:raise ValueError('Best checkpoint weight fingerprint mismatch')
        same_runtime=metadata.get('runtime_sha256')==runtime_fingerprint()
        if not same_runtime:print('[最良モデル評価] 保存時と現在のソースが異なるため、現在の環境での再評価として記録します。',flush=True)
        label='A' if kind in ('pickup_probe','original_start') else kind
        print(f'[最良モデル評価] {kind}・選択時 {metadata["score"]:.1%}・{metadata["training_timesteps"]:,}遷移のモデル',flush=True)
        payload=evaluate_component(model,config,validation_bank,seeds,label,metadata['pickup_only'],device,64,progress)
        if model_hash(model)!=metadata['model_weights_sha256']:raise AssertionError('Evaluation changed checkpoint weights')
        result={'kind':kind,'checkpoint':metadata,'checkpoint_path':str(checkpoint),'evaluation_seeds':seeds,
          'same_runtime_as_selection':same_runtime,'metrics':payload['metrics'],'episodes':payload['episodes'],
          'training_performed':False,'selection_metadata_updated':False,'evaluation_robots':payload['evaluation_robots']}
        if output_directory is not None:dump(output_directory/'best_checkpoint_evaluation.json',result)
        return result
    finally:
        if model is not None and training_mode is not None:model.policy.set_training_mode(training_mode)
        rng_restore(saved)
