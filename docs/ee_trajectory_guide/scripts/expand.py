"""本文の記号を、GitHub でそのまま読める Markdown に直す（何度実行しても同じ）。python expand.py

  @{ee_motion/motion.py:def build}  -> コミットを固定した行番号つきリンク（コロンの後は、その行にある文字列）
  図の行の下に、図の説明を斜体で足す       数式の前後に空白を入れる（GitHub は日本語に接した $ を数式と見なさないことがある）"""
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

GUIDE = Path(__file__).resolve().parents[1]
COMMIT = 'efd3e81c142d16e19f82ccd16628b4d690f1a95b'
URL = 'https://github.com/KaiMakita-tohoku/test_ws/blob/' + COMMIT + '/src/'


@lru_cache(None)
def lines(path):
    return subprocess.run(['git', 'show', f'{COMMIT}:src/{path}'], cwd=GUIDE, capture_output=True, text=True, check=True).stdout.split('\n')


def link(m):
    path, _, what = m[1].partition(':')
    if not what:
        lines(path)
        return f'[`{path}`]({URL}{path})'
    i = [k for k, x in enumerate(lines(path), 1) if what in x]
    if not i:
        sys.exit(f'not found: {path}: {what}')
    return f'[`{path}:{i[0]}`]({URL}{path}#L{i[0]})'


def outside(text, f):
    """f だけを、コード・数式ブロックの外の行に使う。"""
    out, code, math = [], False, False
    for x in text.split('\n'):
        if x.startswith('```'):
            code = not code
        elif x.strip() == '$$' and not code:
            math = not math
        elif not code and not math:
            x = f(x)
        out.append(x)
    return '\n'.join(out)


WIDE = r'[\u3000-\u9fff\uff00-\uffef、。（）「」・：〜]'


def space(x):
    part = re.split(r'(`[^`]*`)', x)
    for i in range(0, len(part), 2):
        q = re.split(r'(?<!\\)(\$[^$]+\$)', part[i])
        for k in range(1, len(q), 2):
            if q[k - 1] and not q[k - 1][-1].isspace() and re.match(WIDE, q[k - 1][-1]):
                q[k - 1] += ' '
            if q[k + 1] and not q[k + 1][0].isspace() and re.match(WIDE, q[k + 1][0]):
                q[k + 1] = ' ' + q[k + 1]
        part[i] = ''.join(q)
    return ''.join(part)


def expand(text):
    text = re.sub(r'@\{([^}]+)\}', link, text)
    text = re.sub(r'(?m)^!\[([^\]]+)\]\(([^)]+)\)\n(?!\n?\*\1\*)', r'![\1](\2)\n\n*\1*\n', text)
    return outside(text, space)


if __name__ == '__main__':
    for f in [GUIDE / 'README.md', *sorted((GUIDE / 'chapters').glob('*.md')), GUIDE / 'overview.md']:
        if f.exists():
            a = f.read_text()
            b = expand(a)
            if a != b:
                f.write_text(b)
                print('expanded', f.name)
