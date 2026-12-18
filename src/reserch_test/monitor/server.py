"""Read-only progress dashboard for this workspace (Python standard library only).

    python src/reserch_test/monitor/server.py            # http://127.0.0.1:8765
    python src/reserch_test/monitor/server.py --port 9000 --host 127.0.0.1

It only reads files and process/GPU status; it never starts, stops or changes runs.
Data comes from learning.jsonl / settings.json / evaluation_*.json of training runs,
Optuna study.db, *_validation/*/execution.json, nvidia-smi and /proc. No Claude or
other external service is involved. Bind to 127.0.0.1 and reach it through an SSH
tunnel; pass --token when binding to another interface.
"""
import argparse
import glob
import json
import os
import sqlite3
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                      # src/reserch_test
RUN_PATTERNS = ('*_runs/*/learning.jsonl', '*_runs/*/*/*/learning.jsonl', 'reward_redesign_*/**/learning.jsonl')
VALIDATION_PATTERN = '*_validation/*/execution.json'
OPTUNA_PATTERN = '*_runs/optuna/*/study.db'
ACTIVE_SECONDS = 15 * 60                # a run whose log changed within this window counts as active
LIST_HOURS = 48
SERIES = ('transitions_per_second', 'grasp_rate', 'grasp_count', 'explained_variance',
          'entropy', 'kl', 'value_loss', 'retreat_success_rate')

_cache = {}
_lock = threading.Lock()


def cached(key, seconds, fn):
    with _lock:
        hit = _cache.get(key)
        if hit and time.time() - hit[0] < seconds:
            return hit[1]
    value = fn()
    with _lock:
        _cache[key] = (time.time(), value)
    return value


def run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return ''


def gpu_status():
    rows = []
    out = run(['nvidia-smi', '--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw',
               '--format=csv,noheader,nounits'])
    for line in out.strip().splitlines():
        p = [x.strip() for x in line.split(',')]
        if len(p) == 7:
            rows.append(dict(index=int(p[0]), name=p[1], util=_num(p[2]), mem_used=_num(p[3]),
                             mem_total=_num(p[4]), temp=_num(p[5]), power=_num(p[6])))
    apps = {}
    out = run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'])
    for line in out.strip().splitlines():
        p = [x.strip() for x in line.split(',')]
        if len(p) == 2 and p[0].isdigit():
            apps[int(p[0])] = _num(p[1])
    return rows, apps


def _num(x):
    try:
        return float(x)
    except ValueError:
        return None


_cpu_prev = {}


def processes(gpu_apps):
    """Python processes of this user that run kernels or scripts in the workspace."""
    clock = os.sysconf('SC_CLK_TCK')
    page = os.sysconf('SC_PAGE_SIZE')
    uptime = float(Path('/proc/uptime').read_text().split()[0])
    now = time.time()
    rows = []
    for d in Path('/proc').iterdir():
        if not d.name.isdigit():
            continue
        pid = int(d.name)
        try:
            if d.stat().st_uid != os.getuid():
                continue
            cmd = (d / 'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace').strip()
            if 'python' not in cmd.split(' ')[0] or 'monitor/server.py' in cmd:
                continue
            cwd = os.readlink(d / 'cwd')
            if 'test_ws' not in cwd and 'test_ws' not in cmd and pid not in gpu_apps:
                continue
            stat = (d / 'stat').read_text().rsplit(')', 1)[1].split()
            ticks = int(stat[11]) + int(stat[12])
            started = uptime - int(stat[19]) / clock
            rss = int(stat[21]) * page
        except (OSError, ValueError, IndexError):
            continue
        prev = _cpu_prev.get(pid)
        cpu = None if prev is None else 100 * (ticks - prev[0]) / clock / max(now - prev[1], 1e-6)
        _cpu_prev[pid] = (ticks, now)
        kind = 'Jupyterカーネル' if 'ipykernel' in cmd else 'Python'
        rows.append(dict(pid=pid, kind=kind, cwd=cwd.replace(str(ROOT.parent.parent), '~ws'),
                         command=cmd[:160], cpu_percent=cpu, rss_mb=rss / 2**20,
                         gpu_mb=gpu_apps.get(pid), running_seconds=started))
    rows.sort(key=lambda r: (r['gpu_mb'] is None, -(r['cpu_percent'] or 0)))
    return rows


def last_line(path):
    with open(path, 'rb') as f:
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - 65536))
        lines = f.read().splitlines()
    for line in reversed(lines):
        try:
            return json.loads(line)
        except ValueError:
            continue
    return None


def read_series(path, limit=300):
    points = []
    with open(path, 'rb') as f:
        for line in f:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            points.append({k: d.get(k) for k in ('steps', *SERIES) if isinstance(d.get(k), (int, float))})
    step = max(1, len(points) // limit)
    return points[::step] + ([points[-1]] if points and (len(points) - 1) % step else [])


def run_summary(log):
    folder = log.parent
    mtime = log.stat().st_mtime
    last = last_line(log) or {}
    settings = {}
    if (folder / 'settings.json').exists():
        try:
            settings = json.loads((folder / 'settings.json').read_text())
        except ValueError:
            pass
    total = settings.get('budget') or settings.get('total_timesteps') or settings.get('TOTAL_TIMESTEPS')
    steps = last.get('steps')
    tps = last.get('transitions_per_second')
    eta = last.get('eta_seconds')
    if eta is None and total and steps and tps:
        eta = max(0, total - steps) / tps
    evaluations = sorted(folder.glob('evaluation_*.json'), key=lambda p: p.stat().st_mtime)
    latest_eval = None
    if evaluations:
        try:
            e = json.loads(evaluations[-1].read_text())
            n = len(e.get('episodes', [])) or 1
            latest_eval = dict(file=evaluations[-1].name, episodes=n,
                               success_rate=e.get('success_count', 0) / n, grasp_rate=e.get('grasp_count', 0) / n)
        except (ValueError, OSError):
            pass
    finished = any((folder / n).exists() for n in ('final.pt', 'evaluation_final_det.json'))
    age = time.time() - mtime
    state = '完了' if finished else ('実行中' if age < ACTIVE_SECONDS else '停止/中断')
    return dict(id=str(folder.relative_to(ROOT)), state=state, updated_seconds_ago=age, steps=steps,
                total=total, tps=tps, eta_seconds=eta, backend=last.get('backend'),
                preset=last.get('training_preset'), grasp_rate=last.get('grasp_rate'),
                grasp_count=last.get('grasp_count'), latest_eval=latest_eval, mtime=mtime)


def runs():
    seen = set()
    rows = []
    horizon = time.time() - LIST_HOURS * 3600
    for pattern in RUN_PATTERNS:
        for name in glob.glob(str(ROOT / pattern), recursive=True):
            path = Path(name)
            if path in seen or '/.' in name:
                continue
            seen.add(path)
            try:
                if path.stat().st_mtime < horizon:
                    continue
                rows.append(run_summary(path))
            except OSError:
                continue
    rows.sort(key=lambda r: -r['mtime'])
    return rows


def optuna_studies():
    rows = []
    horizon = time.time() - LIST_HOURS * 3600
    for name in glob.glob(str(ROOT / OPTUNA_PATTERN)):
        path = Path(name)
        if path.stat().st_mtime < horizon:
            continue
        try:
            con = sqlite3.connect(f'file:{path}?mode=ro', uri=True, timeout=2)
            states = dict(con.execute('select state,count(*) from trials group by state').fetchall())
            best = con.execute("""select t.number,v.value from trials t join trial_values v on v.trial_id=t.trial_id
                                  where t.state='COMPLETE' order by v.value desc limit 1""").fetchone()
            running = [r[0] for r in con.execute("select number from trials where state='RUNNING'")]
            con.close()
        except sqlite3.Error as exc:
            rows.append(dict(id=str(path.parent.relative_to(ROOT)), error=str(exc)))
            continue
        target = None
        config = path.parent / 'study_config.json'
        rows.append(dict(id=str(path.parent.relative_to(ROOT)), states=states, running=running,
                         best_trial=best[0] if best else None, best_value=best[1] if best else None,
                         updated_seconds_ago=time.time() - path.stat().st_mtime, target=target,
                         has_config=config.exists()))
    return rows


def validations():
    rows = []
    horizon = time.time() - LIST_HOURS * 3600
    for name in glob.glob(str(ROOT / VALIDATION_PATTERN)):
        path = Path(name)
        if path.stat().st_mtime < horizon:
            continue
        try:
            report = json.loads(path.read_text())
        except (ValueError, OSError):
            continue
        error = report.get('validation_error')
        stages = report.get('stats_stages') or []
        rows.append(dict(id=str(path.parent.relative_to(ROOT)),
                         updated_seconds_ago=time.time() - path.stat().st_mtime,
                         error=(error or {}).get('error') if isinstance(error, dict) else error,
                         stages=[f"{s.get('backend')} {s.get('lanes')}" for s in stages],
                         sections=[k for k in report if k not in ('validation_error',)]))
    rows.sort(key=lambda r: r['updated_seconds_ago'])
    return rows


def status():
    gpus, apps = gpu_status()
    return dict(time=time.time(), host=os.uname().nodename, gpus=gpus, processes=processes(apps),
                runs=cached('runs', 10, runs), optuna=cached('optuna', 10, optuna_studies),
                validations=cached('validations', 10, validations))


class Handler(BaseHTTPRequestHandler):
    token = None

    def log_message(self, *args):
        pass

    def send(self, code, body, kind):
        data = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlparse(self.path)
        query = parse_qs(url.query)
        if self.token and query.get('token', [None])[0] != self.token:
            return self.send(403, 'forbidden', 'text/plain')
        if url.path == '/':
            return self.send(200, (HERE / 'index.html').read_text(), 'text/html; charset=utf-8')
        if url.path == '/api/status':
            return self.send(200, json.dumps(status(), ensure_ascii=False, default=str), 'application/json')
        if url.path == '/api/series':
            run_id = query.get('run', [''])[0]
            path = (ROOT / run_id / 'learning.jsonl').resolve()
            if ROOT not in path.parents or not path.exists():
                return self.send(404, 'not found', 'text/plain')
            return self.send(200, json.dumps(read_series(path)), 'application/json')
        return self.send(404, 'not found', 'text/plain')


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--token', default=None, help='required as ?token=... when set')
    args = parser.parse_args()
    if args.host not in ('127.0.0.1', 'localhost') and not args.token:
        parser.error('--token is required when binding to a non-loopback address')
    Handler.token = args.token
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f'Monitor: http://{args.host}:{args.port}/', flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()
