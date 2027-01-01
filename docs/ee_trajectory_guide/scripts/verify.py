"""資料の検査：相対リンク、固定リンクの行、図・表・式の番号、古い記述の残り。HTML があれば（build.py の HTML_OUT）ページ幅のはみ出しも調べる。 python3 verify.py [x.html ..]"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

GUIDE = Path(__file__).resolve().parents[1]
bad, seen, count = [], {}, dict(relative=0, pinned=0, figures=0, tables=0, equations=0)
text = {f: f.read_text() for f in [GUIDE / 'README.md', GUIDE / 'overview.md', *sorted((GUIDE / 'chapters').glob('*.md'))]}


def lines(commit, path):
    if (commit, path) not in seen:
        r = subprocess.run(['git', 'show', f'{commit}:{path}'], cwd=GUIDE, capture_output=True, text=True)
        seen[commit, path] = len(r.stdout.split('\n')) if r.returncode == 0 else 0
    return seen[commit, path]


tags, figs, tabs = [], [], []
for f, t in text.items():
    for m in re.finditer(r'\]\((?!http)([^)#]+)(#[^)]*)?\)', t):
        count['relative'] += 1
        bad += [] if (f.parent / m[1]).exists() else [f'{f.name}: {m[1]} がない']
    for m in re.finditer(r'blob/([0-9a-f]{40})/([^)#]+)(?:#L(\d+))?', t):
        count['pinned'] += 1
        n = lines(m[1], m[2])
        bad += [] if n and int(m[3] or 1) <= n else [f'{f.name}: {m[2]}:{m[3]} がない']
    if '@{' in t:
        bad.append(f'{f.name}: 展開していない参照')
    if f.parent.name == 'chapters':
        tags += re.findall(r'\\tag\{([^}]+)\}', t)
        figs += re.findall(r'!\[図([0-9.]+)', t)
        tabs += re.findall(r'(?m)^\*\*表([0-9A-Z.]+)', t)
        body = re.sub(r'\$\$.*?\$\$', '', t, flags=re.S)
        if body.count('```') % 2:
            bad.append(f'{f.name}: コードの囲みが閉じていない')
for name, x in (('式', tags), ('図', figs), ('表', tabs)):
    bad += [f'{name}{k} が2回' for k in sorted({k for k in x if x.count(k) > 1})]
count |= dict(equations=len(tags), figures=len(figs), tables=len(tabs))
for f, t in text.items():
    if f.parent.name != 'chapters':
        continue
    for m in re.finditer(r'図(\d+\.\d+)', t):
        bad += [] if m[1] in figs else [f'{f.name}: 図{m[1]} がない']
    for m in re.finditer(r'表([0-9A-G]+\.\d+)', t):
        bad += [] if m[1] in tabs else [f'{f.name}: 表{m[1]} がない']
    for m in re.finditer(r'(?<!ln)\((\d+\.\d{1,2})\)', t):
        bad += [] if m[1] in tags else [f'{f.name}: 式({m[1]}) がない']
    for m in re.finditer(r'(?<![\d.])(\d+)\.(\d+)節', t):
        h = [x for g, x in text.items() if g.name.startswith(f'{int(m[1]):02d}_')]
        bad += [] if h and re.search(rf'(?m)^## {m[1]}\.{m[2]}\b', h[0]) else [f'{f.name}: {m[0]} がない']
JS = '''<script>addEventListener('load',()=>{const R=document.body.getBoundingClientRect().right+1.5;const o=[];document.querySelectorAll('table,pre,.katex-display,img,p,li,.katex').forEach(e=>{let r=e.getBoundingClientRect().right;if(e.matches('.katex-display')){const b=e.querySelectorAll('.base,.tag');const B=[...b].map(x=>x.getBoundingClientRect());r=Math.max(r,...B.map(x=>x.right));const t=e.querySelector('.tag');if(t){const l=t.getBoundingClientRect().left;const q=Math.max(0,...[...e.querySelectorAll('.katex-html>.base')].map(x=>x.getBoundingClientRect().right));if(q>l-2)o.push('式が番号に重なる '+t.textContent)}}if(r>R)o.push('はみ出し '+Math.round(r-R)+'px '+e.tagName+' '+e.textContent.slice(0,50))});document.body.innerHTML='<pre id=x>'+o.join('\\n')+'\\nEND</pre>'})</script>'''
for h in sys.argv[1:]:
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / 'x.html'
        p.write_text(Path(h).read_text().replace('</style><body>', 'body{width:174mm!important}</style><body>' + JS))
        r = subprocess.run(['google-chrome', '--headless', '--disable-gpu', '--no-sandbox', f'--user-data-dir={d}/u', '--allow-file-access-from-files', '--virtual-time-budget=30000', '--dump-dom', p.as_uri()], capture_output=True, text=True, timeout=300).stdout
        m = re.search(r'<pre id="x">(.*?)END</pre>', r, re.S)
        bad += ['幅の検査ができない'] if not m else [f'{Path(h).name}: {x}' for x in m[1].strip().split('\n') if x]
print(count, '固定リンク先のファイル', len(seen))
print('\n'.join(bad) or '問題なし')
sys.exit(bool(bad))
