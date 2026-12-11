"""Publish measured results without modifying the historical experiment cells."""
from collections import Counter
from pathlib import Path
import json

import numpy as np

from common import BASE, HERE, read, write


def render(root):
    optimization=read(root/'datasets'/'v21_weights_pareto.json')
    random_file=root/'datasets'/'v21_random_pareto.json'
    random=read(random_file) if random_file.exists() else None
    chosen=sorted(optimization['candidates'],key=lambda r:(
        r['validation']['hack_max'] if r['validation']['hack_max'] is not None else 1.,
        -(r['validation']['exploration']['mean'] or 0.)))
    write(HERE/'configs'/'pareto_candidates.json',
          dict(trials=optimization['trials'],selected_by='validation constraints then exploration return',
               candidates=chosen))
    benchmark=read(root/'benchmark.json')
    mean_rate=next(row['rate'] for row in benchmark['environment'] if row['envs']==64)
    lines=[
        '## 実測結果',
        '',
        f"Study WのTPEは{optimization['trials']}試行。実測順位制約を満たした試行は"
        f"{optimization['feasible']}件、Pareto Frontは{len(optimization['front'])}件。",
        '',
        '| 候補 | 距離 | 方向 | 進入 | κ | 最適化での探索−停止 | 下位10% | 検証での探索−停止 | 密報酬理論上限 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for candidate in optimization['comparison'][:1]+chosen:
        w=candidate['weights']
        train=candidate['optimization']
        valid=candidate['validation']
        lines.append(f"| {candidate.get('trial','R20-1')} | {w['distance']:.3f} | "
             f"{w['direction']:.3f} | {w['entry']:.3f} | {w['safety']:.2f} | "
             f"{train['exploration']['mean']:.3f} | {train['exploration']['p10']:.3f} | "
             f"{valid['exploration']['mean']:.3f} | {train['dense_bound']:.2f} |")
    lines.append('')
    if random:
        lines.append(f"Random Searchは{random['trials']}試行、実測制約内{random['feasible']}件。"
                     f"同規模のTPE予備探索は500試行で制約内409件。"
                     "探索後半は試行数が異なるため、最高値を同予算での優劣とは解釈しない。")
    lin=read(root/'linear_check.json')
    if lin['success']:
        e=lin['optimization']['exploration']
        lines += ['', f"線形計画の順位マージン付き解は探索−停止の平均{e['mean']:.3f}、"
                  f"下位10% {e['p10']:.3f}。現状の目的では平均を最大化しても、"
                  "探索の下振れや未観測の滞在リスクが残る。"]
    imp_file=root/'figures'/'importance.json'
    if imp_file.exists():
        important=read(imp_file).get('v21_weights',{}).get('importance',{})
        if important:
            for i,title in (('0','順位損失'),('1','探索−停止'),('2','順位違反')):
                pairs=important.get(i,{})
                order=sorted(((k,v) for k,v in pairs.items() if isinstance(v,(int,float))),key=lambda x:-x[1])
                if order:
                    captions='、'.join(f'{k} {v:.3f}' for k,v in order[:3])
                    lines += ['',f'fANOVAの{title}の上位は{captions}。固定軌跡と探索範囲に対する重要度。']
    lines += ['', f"角度方式にランダム指令を与えた64環境のCPU環境速度は{mean_rate:.1f}遷移/秒。"
                 f"65,536遷移は環境処理だけで約{65536/mean_rate/60:.0f}分/Trial、"
                 f"8 Trialで約{8*65536/mean_rate/3600:.1f}時間、24 Trialで約{24*65536/mean_rate/3600:.1f}時間。"
                 "評価、更新、保存、並列競合、機種差は別途。GPU処理の予測値ではない。"]
    full=next((root/'full_rollout_cpu').glob('checkpoints/**/completed.json'),None)
    if full:
        checkpoint=read(full)
        records=[json.loads(line) for line in (full.parent/"learning.jsonl").read_text().splitlines()]
        speed=records[-1]["transitions_per_second"]
        lines += ['', f"通常45秒・64並列×64stepのCPU動作確認は{checkpoint['steps']}遷移で、"
                   f"更新・評価込み{checkpoint['seconds']:.1f}秒、最終評価は各2 seed。学習は{speed:.1f}遷移/秒で、"
                   f"同負荷で65,536遷移に換算すると評価を除いて約{65536/speed/60:.0f}分。"]
    summary='\n'.join(lines)+'\n'
    (HERE/'reports'/'stage1_results.md').write_text(summary)
    history=HERE.parent/'planar_grasp_research_history.ipynb'
    book=read(history)
    book['cells']=[c for c in book['cells'] if c.get('id')!='v21-study']
    content=(HERE/'reports'/'validation.md').read_text()+'\n'+summary
    book['cells'].append(dict(cell_type='markdown',id='v21-study',metadata={},source=content.splitlines(True)))
    history.write_text(json.dumps(book,ensure_ascii=False))


if __name__=='__main__':
    import sys
    render(Path(sys.argv[1]))
