"""確認用：SVG を Chrome で PNG にして一覧にする。python sheet.py OUT.png name ..."""
import subprocess
import sys
import tempfile
from pathlib import Path

from common import FIG

names = sys.argv[2:]
h = '<body style="margin:8px;background:#fff;font:12px sans-serif">' + ''.join(f'<div style="display:inline-block;margin:6px;vertical-align:top"><div>{n}</div><img src="file://{FIG}/{n}.svg" style="width:680px"></div>' for n in names)
f = Path(tempfile.mkdtemp()) / 's.html'
f.write_text(h)
subprocess.run(['google-chrome', '--headless', '--disable-gpu', '--allow-file-access-from-files', f'--screenshot={sys.argv[1]}', '--window-size=1420,1900', str(f)], capture_output=True)
