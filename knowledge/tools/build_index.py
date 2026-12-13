from pathlib import Path
import re
K=Path(__file__).resolve().parents[1]

def build():
    rows=['# 知識メタデータ台帳','','| ファイル | 概要 | 作業 | 更新日 | 状態 |','|---|---|---|---|---|']
    for p in sorted(K.rglob('*.md')):
        if p in (K/'catalog.md',K/'index.md'):
            continue
        text=p.read_text()
        fields=[re.search(rf'^{key}: (.+)$',text,re.M) for key in ('Use','Updated','Status')]
        rows.append('| '+ ' | '.join([str(p.relative_to(K)),text.splitlines()[0].lstrip('# '),*[m[1] if m else '—' for m in fields]])+' |')
    (K/'catalog.md').write_text('\n'.join(rows)+'\n')
if __name__=='__main__':
    build()
