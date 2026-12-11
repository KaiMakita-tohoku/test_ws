"""Fixed eight-condition Stage 2 gate, used by the notebook."""
import optuna

from common import CONFIG, read
from learning import ppo_study

INITIAL_NAME='v21_stage2_fixed8'
INITIAL_POINTS=[0,16384,32768,65536]


def settings_for_stage2(settings,phase):
    if phase not in ('initial','additional'):
        raise ValueError('Stage 2 phase must be initial or additional')
    if settings['budget']!=65536 or settings['eval_points']!=INITIAL_POINTS:
        raise ValueError('Stage 2 comparison requires 65,536 transitions and evaluations at 0/16,384/32,768/65,536')
    if any(point%(settings['envs']*settings['rollout']) for point in INITIAL_POINTS):
        raise ValueError('Every evaluation must align with a rollout boundary')
    queue=read(CONFIG/'stage2_initial.json')
    return settings|dict(initial_queue=queue,search_phase=phase,log_rollouts=True)


def prepare(root,db,name,space,settings):
    """Register the comparison without allocating an environment or training."""
    initial=settings_for_stage2(settings,'initial')
    study=ppo_study(root/'checkpoints',db,name,space,initial,'cpu',0,None)
    return study


def run_stage2(root,db,name,space,settings,device,phase,additional_trials,workers,review_approved=False):
    from notebook_workflow import gpu_device, ppo_parallel
    device=gpu_device(device)
    setup=settings_for_stage2(settings,phase)
    study=prepare(root,db,name,space,settings)
    optuna.storages.fail_stale_trials(study)
    if phase=='initial':
        study=prepare(root,db,name,space,settings)
    states=optuna.trial.TrialState
    trials=study.get_trials(deepcopy=False)
    labels={q['label'] for q in setup['initial_queue']}
    complete={t.user_attrs.get('initial_label') for t in trials if t.state==states.COMPLETE}
    if any(t.state==states.RUNNING for t in trials):
        raise RuntimeError('A Trial is RUNNING. Resolve the interrupted or concurrent Trial before using this Study.')
    if phase=='initial':
        remaining=len(labels-complete)
    else:
        if not labels<=complete:
            raise RuntimeError(f'Initial conditions still missing: {sorted(labels-complete)}')
        review_file=root/'stage2_diagnostics'/'corrected_stage1_summary.json'
        if not review_file.exists() or not review_approved:
            raise RuntimeError('追加探索を始める前に、初期8条件と修正版Stage 1の結果を確認して承認してください。')
        review=read(review_file)
        if review.get('study')!='v21_stage1_physical_stop' or not review.get('completed'):
            raise RuntimeError('修正版Stage 1の完了結果がありません。')
        used=sum(t.state.is_finished() and 'initial_label' not in t.user_attrs for t in trials)
        remaining=max(0,additional_trials-used)
    if remaining==0:
        print('設定された試行を完了済みです。')
        return study
    return ppo_parallel(root,db,name,space,setup,device,remaining,min(workers,remaining),None)
