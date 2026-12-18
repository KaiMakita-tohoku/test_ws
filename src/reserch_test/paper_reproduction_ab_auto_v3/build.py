"""Generate A-I-Auto-v3 / B-I-Auto-v3 from the v2 Notebooks (kept unchanged).

Changes against v2 (user instruction 2026-12-18, improvements 1 and 2 after the v2 runs):
 1. A and B: PPO target_kl. After each epoch, if the epoch's mean approximate KL exceeds
    PPO_TARGET_KL (settings cell, default 0.02) the remaining epochs of that rollout are skipped.
    One host sync per epoch; nothing else in PPO changes. v2 training collapsed (entropy to -9,
    KL spikes above 1e3) after the shaped rewards became small.
 2. B only: the gripper's distance to the guide point replaces the base's straight-line distance
    to the pre-grasp point in the shaping potential (same coefficient base_speed/dt). In v2 the
    base stalled at the table edge (median clearance 0.04 m).
The IR break-beam closure, finger stop and the other v2 shaping terms are unchanged.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TARGETS = {
    'A': ('reproduction_A_jung_inequality_auto_v2_fast_gpu.ipynb', 'reproduction_A_jung_inequality_auto_v3_fast_gpu.ipynb', 'A-I-Auto-v3 — jung'),
    'B': ('reproduction_B_fastgrasp_inequality_auto_v2_fast_gpu.ipynb', 'reproduction_B_fastgrasp_inequality_auto_v3_fast_gpu.ipynb', 'B-I-Auto-v3 — fastgrasp'),
}
INTRO = '''# {title} — IRビーム自動閉鎖・ポテンシャル型報酬・PPOのtarget_kl

`{source}`（v2）を元にした改良系列です（生成元 `paper_reproduction_ab_auto_v3/build.py`）。v2との違いは次のとおりです。
1. PPOに target_kl を加えました。各epochの後、そのepochの近似KLの平均が `PPO_TARGET_KL`（設定セル、既定0.02）を超えたら、そのrolloutの残りのepochを省きます。v2では学習の途中で方策のばらつきが潰れました。{note}

IRブレークビームによる自動閉鎖、指が物体の幅で止まる処理、その他の報酬・観測・行動・物理は v2 と同じです。
'''
NOTES = {'A': '',
         'B': '\n2. 報酬のポテンシャルで、車体から把持前位置までの直線距離を、手先から対象（ガイド点）までの距離に替えました（係数 base_speed/dt は同じ）。v2では車体が机の際で止まりました。'}


def patch_once(text, old, new, count=1):
    if text.count(old) != count:
        raise ValueError((old[:80], text.count(old)))
    return text.replace(old, new)


def build(task):
    source, target, title = TARGETS[task]
    nb = json.loads((ROOT / source).read_text())
    cells = nb['cells']
    get = lambda i: ''.join(cells[i]['source'])

    def put(i, text):
        if cells[i]['cell_type'] == 'code':
            compile(text, f'cell {i}', 'exec')
            cells[i].update(execution_count=None, outputs=[])
        cells[i]['source'] = text.splitlines(keepends=True)

    def patch(i, old, new, count=1):
        put(i, patch_once(get(i), old, new, count))

    put(0, INTRO.format(title=title, source=source, note=NOTES[task]))
    patch(1, f"TASK_MODE = '{task}_I_AUTO_V2'\n", f"TASK_MODE = '{task}_I_AUTO_V3'\n")
    put(1, get(1) + '''
# PPO target_kl: after each epoch, skip the rollout's remaining epochs when the epoch's mean
# approximate KL exceeds this value. 0 disables it (v2 behaviour).
PPO_TARGET_KL = 0.02
''')
    # Environment (cell 4): the v3 mode keeps every v2 rule.
    patch(4, "        version2=mode.endswith('_AUTO_V2')\n        mode=mode.removesuffix('_V2')\n",
          "        version3=mode.endswith('_AUTO_V3')\n        version2=mode.endswith(('_AUTO_V2','_AUTO_V3'))\n"
          "        mode=mode.removesuffix('_V2').removesuffix('_V3')\n")
    patch(4, "        self.auto_v2=version2\n", "        self.auto_v2=version2\n        self.auto_v3=version3\n")
    patch(4, "        return torch.stack((w['radius']*radius-w['base_speed']*goal.norm(dim=-1)/c.dt,grip),-1)\n",
          """        if getattr(self,'auto_v3',False):
            # v3: the gripper's distance to the guide point replaces the base's straight-line
            # distance to the pre-grasp point (the v2 base stalled at the table edge).
            return torch.stack((w['radius']*radius-w['base_speed']*gd/c.dt,grip),-1)
        return torch.stack((w['radius']*radius-w['base_speed']*goal.norm(dim=-1)/c.dt,grip),-1)
""")
    # PPO target_kl, graph path (cell 4) and eager path (cell 5).
    patch(4, """        optimizer = policy.optimizer
        for _ in range(cfg.epochs):
            for idx in torch.randperm(len(obs), device=obs.device).split(cfg.batch):
                self.idx.copy_(idx)
                self.graph.replay()
                optimizer.step()
""", """        optimizer = policy.optimizer
        batches = (len(obs) + cfg.batch - 1) // cfg.batch
        target = getattr(cfg, 'target_kl', 0.)
        epochs = 0
        for _ in range(cfg.epochs):
            kl_before = self.sums[3].clone()
            for idx in torch.randperm(len(obs), device=obs.device).split(cfg.batch):
                self.idx.copy_(idx)
                self.graph.replay()
                optimizer.step()
            epochs += 1
            # target_kl: one host sync per epoch; skip the remaining epochs of this rollout.
            if target > 0 and float((self.sums[3] - kl_before) / batches) > target:
                break
        trainer.ppo_epochs_run = epochs
""")
    patch(4, "        return torch.cat((self.sums / (cfg.epochs * ((len(obs) + cfg.batch - 1) // cfg.batch)), ev[None]))",
          "        return torch.cat((self.sums / (epochs * batches), ev[None]))")
    patch(5, "    gae: float = .95\n", "    gae: float = .95\n    target_kl: float = 0.\n")
    text = get(5)
    start = text.index('def standard_ppo():\n')
    end = text.index('\n\n', start)
    call = text[start:end]
    if not call.rstrip().endswith(')'):
        raise ValueError(call)
    call = call.rstrip()[:-1] + ",\n                  target_kl=float(globals().get('PPO_TARGET_KL',0.)))"
    put(5, text[:start] + call + text[end:])
    patch(5, """        sums=obs.new_zeros(5)
        for _ in range(cfg.epochs):
            for idx in torch.randperm(len(obs),device=obs.device).split(cfg.batch):""",
          """        sums=obs.new_zeros(5)
        batches=(len(obs)+cfg.batch-1)//cfg.batch
        epochs=0
        for _ in range(cfg.epochs):
            kl_before=sums[3].clone()
            for idx in torch.randperm(len(obs),device=obs.device).split(cfg.batch):""")
    patch(5, """                    sums+=torch.stack((p,v,entropy.mean(),kl,clip))
        variance=ret.var(unbiased=False)""", """                    sums+=torch.stack((p,v,entropy.mean(),kl,clip))
            epochs+=1
            if cfg.target_kl>0 and float((sums[3]-kl_before)/batches)>cfg.target_kl:
                break
        self.ppo_epochs_run=epochs
        variance=ret.var(unbiased=False)""")
    patch(5, "        return torch.cat((sums/(cfg.epochs*((len(obs)+cfg.batch-1)//cfg.batch)),ev[None]))",
          "        return torch.cat((sums/(epochs*batches),ev[None]))")
    patch(5, "            row.update(layout,ppo_updates=trainer.rollouts,\n",
          "            row.update(layout,ppo_updates=trainer.rollouts,ppo_epochs=getattr(trainer,'ppo_epochs_run',trainer.config.epochs),\n")
    put(7, get(7) + '\n\n' + (HERE / 'validate_auto_v3.py').read_text())
    patch(8, "    report['auto_gripper_v2']=validate_auto_v2(DEVICE)\n",
          "    report['auto_gripper_v2']=validate_auto_v2(DEVICE)\n    report['auto_v3']=validate_auto_v3(DEVICE)\n")
    (ROOT / target).write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n')
    return ROOT / target


if __name__ == '__main__':
    for task in sys.argv[1:] or TARGETS:
        print(build(task))
