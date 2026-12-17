"""Generate A-I-Auto / B-I-Auto: the C-IR-Auto gripper rule on the CUDA-graph A-I/B-I Notebooks.

The fingers close only after the swept front-entry audit accepts entry (the
simulator's normal-entry judgement, as in C-IR-Auto) and reopen at the same rate
if the object leaves the cavity before capture. The gripper action is removed
(6 -> 5 components), and a held object stays held until reset. Rewards,
observations apart from the dropped action component, PPO and physics are
unchanged. Source and existing generated Notebooks are only read.
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FAST = ROOT / 'paper_reproduction_ab_fast'
sys.path.insert(0, str(FAST))
import build as fast  # noqa: E402
from source_patches import patched_sources, replace_once  # noqa: E402

TARGETS = {
    'A': ('reproduction_A_jung_inequality_gpu.ipynb', 'reproduction_A_jung_inequality_auto_fast_gpu.ipynb', 'A-I-Auto — jung'),
    'B': ('reproduction_B_fastgrasp_inequality_gpu.ipynb', 'reproduction_B_fastgrasp_inequality_auto_fast_gpu.ipynb', 'B-I-Auto — fastgrasp'),
}

INTRO = '''# {title} — 指間センサによる自動閉鎖・CUDA Graph

`{source}` の環境・報酬・PPO・評価に、C-IR-Autoと同じ自動グリッパ規則を適用した派生Notebookです。
指の掃引判定が正常進入を認めると閉鎖を開始し、捕捉前に物体が指間から離れると同じ速度で開きます。
把持行動は削除し（6→5成分）、把持後はresetまで保持します（開放なし）。{note}
CUDA Graph実行（eagerとビット一致）は `paper_reproduction_ab_fast` と同じです。生成元は `paper_reproduction_ab_auto/build.py` です。
'''
NOTES = {'A': 'Aの配置・開放・退避の段階（stage 4・5）と成功条件には到達できません。観測は直前行動が5成分になり35次元です。',
         'B': 'Bの成功条件（2秒保持して0.15 m移動）は変わりません。観測23次元は変わりません。'}

# Approval is per run: every GPU step is off until the user enables it.
SETTINGS = {
    'TASK_MODE': None,  # filled per task
    'RUN_TRAINING': 'False',
    'RESUME_TRAINING': 'False',
    'CHECKPOINT_PATH': 'None',
    'RUN_EVALUATION': 'False',
    'GENERATE_VIDEOS': 'False',
    'EXPORT_RESULTS': 'False',
    'RUN_OPTUNA': 'False',
    'OPTUNA_STUDY_NAME': 'None',
}

ENV_EDITS = [
    # Base step: no gripper command and no release in the automatic variant.
    ("""        closing=action[:,5]>0
        released=self.grasped&~closing&(self.reason==0)
""", """        automatic=getattr(self,'automatic_gripper',False)
        if automatic:
            # C-IR-Auto rule: no gripper command; a held object stays held until reset.
            released=torch.zeros_like(self.grasped)
            closure_starts=torch.zeros_like(self.automatic_closure_count)
        else:
            closing=action[:,5]>0
            released=self.grasped&~closing&(self.reason==0)
"""),
    ("            can_pinch=move&~hit&~self.phase&~released\n",
     "            can_pinch=move&~hit&~self.phase&~released\n            was_entered=self.entry\n"),
    ("            delta=c.opening*h/c.close_seconds\n", """            if automatic:
                # Start only after the swept front-entry audit accepts entry.
                # Leaving the cavity reopens the fingers at the existing rate.
                closing=self.entry
                started=can_pinch&~penetration&~overflow&~outside&closing&~was_entered
                closure_starts+=started.long()
            delta=c.opening*h/c.close_seconds
"""),
    ("        current,components=self.task_finish(action,was_phase,context,current)\n",
     "        if automatic:\n            self.automatic_closure_count+=closure_starts\n"
     "        current,components=self.task_finish(action,was_phase,context,current)\n"),
    ("        if record_fault:\n            extras['before_reset']=capture(self)\n",
     "        if automatic:\n            extras.update(automatic_closure_starts=closure_starts,\n"
     "                          automatic_closure_count=self.automatic_closure_count)\n"
     "        if record_fault:\n            extras['before_reset']=capture(self)\n"),
    # Task adapter.
    ('        mode=mode.removesuffix("_I")\n',
     "        task_mode=mode\n        automatic=mode.endswith('_AUTO')\n"
     "        mode=mode.removesuffix('_AUTO').removesuffix('_I')\n"),
    ("        self.detected=z.bool()\n",
     "        self.detected=z.bool()\n        self.automatic_gripper=automatic\n"
     "        self.automatic_closure_count=z.long()\n"),
    # history and stage_seen copy the shape of previous; only the action memory shrinks.
    ("        self.stage_seen=self.previous.bool()\n",
     "        self.stage_seen=self.previous.bool()\n"
     "        if automatic:\n            self.previous=self.previous[:,:5].clone()\n"),
    ("        self.mode=mode+'_I'\n        self.action_space=spaces.Box(-1.,1.,(6,),np.float32)\n"
     "        self.observation_space=spaces.Box(-np.inf,np.inf,(36 if mode=='A' else 23,),np.float32)\n",
     "        self.mode=task_mode\n        self.action_space=spaces.Box(-1.,1.,(5 if automatic else 6,),np.float32)\n"
     "        self.observation_space=spaces.Box(-np.inf,np.inf,((35 if automatic else 36) if mode=='A' else 23,),np.float32)\n"),
    ("        for name in ('stage','hold','released','detected','previous','history','stage_seen',\n",
     "        for name in ('stage','hold','released','detected','previous','history','stage_seen','automatic_closure_count',\n"),
]

WORKFLOW_EDITS = [
    ("        self.paper_sums=torch.zeros(7,device=env.device,dtype=torch.float64)\n",
     "        self.paper_sums=torch.zeros(7,device=env.device,dtype=torch.float64)\n"
     "        self.closure_starts=torch.zeros((),device=env.device,dtype=torch.long)\n"),
    ("        self.arm_counts+=extras['arm_counts']\n",
     "        self.arm_counts+=extras['arm_counts']\n"
     "        if 'automatic_closure_starts' in extras:\n"
     "            self.closure_starts+=extras['automatic_closure_starts'].sum()\n"),
    ("        return dict(curriculum_level=float(self.env.curriculum),\n",
     "        return dict(curriculum_level=float(self.env.curriculum),\n"
     "            automatic_closure_starts=int(self.closure_starts),\n"),
    ("'reason','invalid_total','projection_total','entry','departing','grasped','normal_grasp','phase','stage','hold','released','detected',\n",
     "'reason','invalid_total','projection_total','entry','departing','grasped','normal_grasp','phase','stage','hold','released','detected','automatic_closure_count',\n"),
]

VALIDATION_EDITS = [
    ("    assert trainer.obs.shape==(4,36 if MODE=='A' else 23)\n",
     "    assert trainer.obs.shape==(4,*env.observation_space.shape)\n"),
    ("    assert stored['action'].shape==(4,4,6)\n",
     "    assert stored['action'].shape==(4,4,*env.action_space.shape)\n"),
    ("    action=torch.zeros((1,6),dtype=torch.float64,device=device)\n",
     "    action=torch.zeros((1,*fixture.action_space.shape),dtype=torch.float64,device=device)\n"),
    ("        command=torch.zeros((4,6),device=device)\n",
     "        command=torch.zeros((4,*timed.action_space.shape),device=device)\n"),
]

MAIN_EDITS = [
    ("    report['cuda_smoke']=validate_ab(DEVICE)\n",
     "    report['auto_gripper']=validate_auto_gripper(DEVICE)\n    report['cuda_smoke']=validate_ab(DEVICE)\n"),
]


def set_settings(text, task_mode):
    values = dict(SETTINGS, TASK_MODE=repr(task_mode))
    for name, value in values.items():
        pattern = re.compile(rf'^{name} = .*$', re.M)
        if len(pattern.findall(text)) != 1:
            raise ValueError(f'cell 1: {name}')
        text = pattern.sub(f'{name} = {value}', text)
    return text


def build(task):
    source_name, target_name, title = TARGETS[task]
    notebook = json.loads((ROOT / source_name).read_text())
    cells = notebook['cells']
    texts = patched_sources([''.join(c['source']) for c in cells])
    texts[0] = INTRO.format(title=title, source=source_name, note=NOTES[task])
    texts[1] = set_settings(texts[1], f'{task}_I_AUTO').rstrip('\n') + '\n' + fast.SETTINGS
    for old, new in ENV_EDITS:
        texts[4] = replace_once(texts[4], old, new, 'cell 4')
    for old, new in fast.TRAINING_EDITS + WORKFLOW_EDITS:
        texts[5] = replace_once(texts[5], old, new, 'cell 5')
    for old, new in VALIDATION_EDITS:
        texts[7] = replace_once(texts[7], old, new, 'cell 7')
    texts[7] = (texts[7].rstrip('\n') + '\n\n' + (FAST / 'notebook_validation.py').read_text()
                + '\n\n' + (HERE / 'validate_auto.py').read_text())
    for old, new in fast.MAIN_EDITS + MAIN_EDITS:
        texts[8] = replace_once(texts[8], old, new, 'cell 8')
    for cell, text in zip(cells, texts):
        lines = text.split('\n')
        cell['source'] = [line + '\n' for line in lines[:-1]] + ([lines[-1]] if lines[-1] else [])
        if cell['cell_type'] == 'code':
            compile(text, cell.get('id', 'cell'), 'exec')
            cell.update(execution_count=None, outputs=[])
    if notebook.get('nbformat_minor', 0) >= 5:
        for index, cell in enumerate(cells):
            cell.setdefault('id', f'cell-{index}')
    target = ROOT / target_name
    target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n')
    return target


if __name__ == '__main__':
    for task in sys.argv[1:] or TARGETS:
        print(build(task))
