"""Markdown -> HTML（KaTeX で数式を描く）-> Chrome で PDF。KATEX=.../katex/dist python3 build.py [guide] [overview] [check]

必要なもの：python3 の markdown と pygments、node、katex（npm install katex の dist）、google-chrome、pdftotext、Noto Sans CJK JP"""
import html
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown

GUIDE = Path(__file__).resolve().parents[1]
KATEX = Path(os.environ.get('KATEX', GUIDE / 'node_modules/katex/dist'))
CSS = '''
@page { size: A4; margin: 17mm 18mm 18mm 18mm; @bottom-center { content: counter(page); font: 9pt "Noto Sans CJK JP"; color: #52514e } }
@page cover { @bottom-center { content: none } }
* { box-sizing: border-box }
html { font: 9.6pt/1.72 "Noto Sans CJK JP", sans-serif; color: #0b0b0b }
body { margin: 0; text-align: justify; overflow-wrap: anywhere; line-break: strict }
h1 { font-size: 19pt; line-height: 1.35; margin: 0 0 6mm; padding-bottom: 2.5mm; border-bottom: 1.6pt solid #2a78d6; break-before: page; text-align: left }
h2 { font-size: 13pt; margin: 7mm 0 2.5mm; break-after: avoid; text-align: left }
h3 { font-size: 10.8pt; margin: 5mm 0 1.5mm; break-after: avoid; color: #1c4f91; text-align: left }
p { margin: 0 0 2.4mm; orphans: 2; widows: 2 }
ul, ol { margin: 0 0 2.6mm; padding-left: 6mm } li { margin: .5mm 0 }
a { color: #1c5cab; text-decoration: none }
code { font: .88em "Noto Sans Mono CJK JP", monospace; background: #f3f2ee; padding: 0 .8mm; border-radius: .6mm }
pre { background: #f6f5f1; border: .5pt solid #dddcd6; padding: 2.4mm 3mm; font-size: 8pt; line-height: 1.5; white-space: pre-wrap; break-inside: avoid; text-align: left }
pre code { background: none; padding: 0; font-size: 1em }
table { border-collapse: collapse; margin: 1mm auto 4mm; font-size: 8.2pt; line-height: 1.45; text-align: left; max-width: calc(100% - 1mm) }
th, td { border: .5pt solid #c9c8c1; padding: .9mm 1.6mm; vertical-align: top } th { background: #eef3fb; font-weight: 600 } tr { break-inside: avoid } thead { display: table-header-group }
.whole { break-inside: avoid } .lead { break-after: avoid } td a code { white-space: nowrap }
.tcap { text-align: center; font-size: 8.8pt; font-weight: 600; margin: 3.5mm 0 1mm; break-after: avoid }
figure { margin: 3mm 0 4mm; text-align: center; break-inside: avoid } figure img { max-width: 100%; max-height: 205mm }
figcaption { font-size: 8.8pt; line-height: 1.5; margin: 1mm 6mm 0; text-align: left }
blockquote { margin: 2mm 0 3.5mm; padding: 2mm 3.5mm; background: #f1f6fd; border-left: 2.4pt solid #2a78d6; break-inside: avoid } blockquote p:last-child { margin: 0 }
.katex { font-size: 1.07em } .katex-display { margin: 2.2mm 0 3mm; break-inside: avoid } .eq { break-inside: avoid }
.cover { page: cover; height: 255mm; display: flex; flex-direction: column; justify-content: center; break-after: page } .cover h1 { border: 0; font-size: 25pt; break-before: auto; margin-bottom: 4mm } .cover p { font-size: 11pt; margin: 0 0 2mm }
.toc { font-size: 9.2pt; text-align: left } .toc div { display: flex; line-height: 1.62 } .toc .d { flex: 1; border-bottom: .6pt dotted #9a9992; margin: 0 1.5mm 1.6mm } .toc .c { font-weight: 600; margin-top: 1.4mm } .toc .s { padding-left: 6mm }
.mk { position: absolute; font-size: 3pt; color: #fff } h1, h2 { position: relative }
'''


def to_html(files):
    """-> HTML の本体、見出し [(目印, 段, 文字)]"""
    math, out, heads = [], [], []
    names = {f.name: f'f{i}' for i, f in enumerate(files)}
    for f in files:
        t, code = f.read_text(), []
        t = re.sub(r'(?ms)^```.*?^```$', lambda m: (code.append(m[0]), f'\n\nCODE{len(code) - 1}X\n\n')[1], t)
        ticks = []
        t = re.sub(r'`[^`\n]+`', lambda m: (ticks.append(m[0]), f'TICK{len(ticks) - 1}X')[1], t)
        t = re.sub(r'(?ms)^\$\$\n(.*?)\n\$\$$', lambda m: (math.append([m[1], True]), f'\n\nMATH{len(math) - 1}X\n\n')[1], t)
        t = re.sub(r'(?m)(?<!^-) ?(?<!\\)\$([^$\n]+)\$ ?', lambda m: (math.append([m[1], False]), (' ' if re.match(r'^ ', m[0]) and re.search(r'[A-Za-z0-9,.]$', t[max(m.start() - 1, 0):m.start()]) else '') + f'MATH{len(math) - 1}X' + (' ' if m[0].endswith(' ') and re.match(r'[A-Za-z0-9]', t[m.end():m.end() + 1]) else ''))[1], t)
        t = re.sub(r'(?m)^!\[([^\]]+)\]\(([^)]+)\)\n\n\*\1\*$', r'![\1](\2)', t)
        t = re.sub(r'TICK(\d+)X', lambda m: ticks[int(m[1])], t)
        t = re.sub(r'CODE(\d+)X', lambda m: code[int(m[1])], t)
        h = markdown.markdown(t, extensions=['tables', 'fenced_code', 'sane_lists'])
        h = re.sub(r'<p>MATH(\d+)X</p>', r'<div class="eq">MATH\1X</div>', h)
        h = re.sub(r'<p><img alt="([^"]+)" src="([^"]+)" /></p>', lambda m: f'<figure><img src="{(f.parent / m[2]).resolve().as_uri()}"><figcaption>{m[1]}</figcaption></figure>', h)
        h = re.sub(r'<p><strong>(表[^<]*(?:MATH\d+X[^<]*)*)</strong></p>', r'<p class="tcap">\1</p>', h)
        h = re.sub(r'<p>(<strong>[^<]*</strong>)</p>', r'<p class="lead">\1</p>', h)
        h = re.sub(r'<p>(<strong>表)', r'<p class="lead">\1', h)
        h = re.sub(r'<table>.*?</table>', lambda m: m[0].replace('<table>', '<table class="whole">', 1) if m[0].count('<tr>') <= 14 else m[0], h, flags=re.S)
        h = re.sub(r'href="(?!http)(?:[^"#]*/)?([^"/#]+\.md)(#[^"]*)?"', lambda m: f'href="#{names[m[1]]}"' if m[1] in names else f'href="#" data-lost="{m[1]}"', h)

        def head(m):
            heads.append((f'mk{len(heads)}k', int(m[1]), m[2]))
            return f'<h{m[1]} id="{names[f.name] if m[1] == "1" else heads[-1][0]}">{m[2]}<span class="mk">{heads[-1][0]}</span></h{m[1]}>'
        out.append(re.sub(r'<h([12])>(.*?)</h\1>', head, h))
    body = '\n'.join(out)
    done = json.loads(subprocess.run(['node', str(GUIDE / 'scripts/katex.js'), str(KATEX)], input=json.dumps(math), capture_output=True, text=True, check=True).stdout)
    f = lambda s: re.sub(r'MATH(\d+)X', lambda m: done[int(m[1])], s)
    return f(body), [(a, b, f(c)) for a, b, c in heads]


def pdf(page, file):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / 'x.html'
        p.write_text(page)
        subprocess.run(['google-chrome', '--headless', '--disable-gpu', '--no-sandbox', f'--user-data-dir={d}/u', '--allow-file-access-from-files', '--no-pdf-header-footer', '--virtual-time-budget=60000', f'--print-to-pdf={file}', p.as_uri()], check=True, capture_output=True, timeout=600)


def text(file):
    return subprocess.run(['pdftotext', '-layout', str(file), '-'], capture_output=True, text=True, check=True).stdout.split('\f')[:-1]


def book(name, title, cover, files, toc=True):
    body, heads = to_html(files)
    lost = re.findall(r'data-lost="([^"]+)"', body)
    if lost:
        print('links to files that are not in this PDF:', sorted(set(lost)))
    page = lambda nums, mark: f'<!doctype html><html lang="ja"><meta charset="utf-8"><title>{title}</title><link rel="stylesheet" href="{(KATEX / "katex.min.css").as_uri()}"><style>{CSS}{"" if mark else ".mk{display:none}"}</style><body>{cover}' + ('<h1 style="break-before:auto">目次</h1><div class="toc">' + ''.join(f'<div class="{"c" if l == 1 else "s"}"><a href="#{a if l == 2 else ids[a]}">{re.sub("<span class=.mk.*", "", x)}</a><span class="d"></span><span>{nums.get(a, "")}</span></div>' for a, l, x in heads) + '</div>' if toc else '') + body + '</body></html>'
    ids = dict(re.findall(r'<h1 id="(f\d+)">.*?(mk\d+k)', body))
    ids = {b: a for a, b in ids.items()}
    nums, out = {}, GUIDE / 'pdf' / name
    out.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        t = Path(d) / 't.pdf'
        pdf(page({a: 888 for a, *_ in heads}, True), t)
        for i, x in enumerate(text(t), 1):
            for k in re.findall(r'mk\d+k', x.replace(' ', '')):
                nums.setdefault(k, i)
    miss = [a for a, *_ in heads if a not in nums]
    print(name, 'headings', len(heads), 'without a page', len(miss))
    final = page(nums, False)
    pdf(final, out)
    n = len(text(out))
    print('pages', n, f'{out.stat().st_size / 1e6:.1f} MB')
    Path(os.environ.get('HTML_OUT', '/dev/null')).write_text(final)
    return n


if __name__ == '__main__':
    what = sys.argv[1:] or ['guide', 'overview']
    ch = sorted((GUIDE / 'chapters').glob('*.md'))
    if 'guide' in what:
        book('ee_trajectory_guide.pdf', 'EE軌道生成器 V8 技術解説書', '<div class="cover"><h1>EE軌道生成器 V8<br>技術解説書</h1><p>止まらずに物を取るための、手先の軌道の作り方と学習</p><p style="margin-top:10mm;font-size:9.5pt;color:#52514e">対象のコード：KaiMakita-tohoku/test_ws　コミット efd3e81c（タグ ee-trajectory-v8 に含まれる）<br>作成日：2027年1月2日<br>数値は保存済みの結果と、保存済みモデルの推論による。本書のための新しい学習・物理試験はない。</p></div>', ch)
    if 'overview' in what and (GUIDE / 'overview.md').exists():
        book('ee_trajectory_overview.pdf', 'EE軌道生成器 V8 概要', '', [GUIDE / 'overview.md'], toc=False)
