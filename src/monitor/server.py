"""Read-only monitor of this PC (Python standard library only).

    python src/monitor/server.py                        # http://127.0.0.1:8765
    python src/monitor/server.py --host <ip> --port 8765 --token <secret>

Shows the whole machine: CPU (total and per core), load, memory and swap, temperatures, disks (space and
I/O), network, GPUs and their processes, the busiest processes of every user, and training runs anywhere
under the workspace (learning.jsonl, log.jsonl), Optuna studies and validation logs. It only reads /proc, /sys,
nvidia-smi and files; it never starts, stops or changes anything. No external service is involved.
Bind to 127.0.0.1 and use an SSH tunnel, or pass --token when binding to another interface.
"""
import argparse
import glob
import json
import os
import pwd
import re
import sqlite3
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent.parent                 # ~/test_ws
SRC = WORKSPACE / 'src'
RESEARCH = SRC / 'reserch_test'
SKIP_DIRS = {'.git', '.venv', 'venv', '__pycache__', 'node_modules', '.ipynb_checkpoints', '.forward_v2_cache'}
VALIDATION_PATTERN = '*_validation/*/execution.json'
OPTUNA_PATTERN = '*_runs/optuna/*/study.db'
ACTIVE_SECONDS = 15 * 60                       # a run whose log changed within this window counts as active
LIST_HOURS = 48
TOP_PROCESSES = 30
SERIES = ('transitions_per_second', 'success_rate', 'collision_rate', 'timeout_rate', 'grasp_rate',
          'grasp_count', 'explained_variance', 'entropy', 'kl', 'value_loss', 'retreat_success_rate')
LOG_NAMES = ('learning.jsonl', 'log.jsonl')
# other names of the same quantities (ee_trajectory_rl, ee_trajectory_isaac)
ALIASES = dict(transitions_per_second=('throughput',), success_rate=('success_true', 'true_success', 'success', 'success_share'), grasp_rate=('true_grasp',),
               collision_rate=('table', 'table_collision_share'), timeout_rate=('timeout', 'timeout_share'), kl=('approx_kl',),
               value_loss=('value',))
REAL_FS = {'ext2', 'ext3', 'ext4', 'xfs', 'btrfs', 'zfs', 'vfat', 'exfat', 'ntfs', 'ntfs3', 'fuseblk', 'nfs', 'nfs4',
           'cifs'}

_cache = {}
_lock = threading.Lock()
_prev = {}                                     # previous counters for rates (cpu, disks, net, processes)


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


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def rate(key, value, now):
    """Change per second of a counter since the previous call (None on the first call)."""
    old = _prev.get(key)
    _prev[key] = (value, now)
    if old is None or now <= old[1]:
        return None
    return max(0.0, (value - old[0]) / (now - old[1]))


# ---------------------------------------------------------------------------------------------- system
def cpu_usage(now):
    total, cores = None, []
    for line in Path('/proc/stat').read_text().splitlines():
        if not line.startswith('cpu'):
            break
        p = line.split()
        v = [int(x) for x in p[1:]]
        idle = v[3] + (v[4] if len(v) > 4 else 0)
        busy = sum(v) - idle
        old = _prev.get(('cpu', p[0]))
        _prev[('cpu', p[0])] = (busy, sum(v))
        pct = None
        if old and sum(v) > old[1]:
            pct = 100 * (busy - old[0]) / (sum(v) - old[1])
        if p[0] == 'cpu':
            total = pct
        else:
            cores.append(pct)
    return total, cores


def memory():
    info = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        k, v = line.split(':', 1)
        info[k] = int(v.split()[0]) * 1024
    total, avail = info.get('MemTotal', 0), info.get('MemAvailable', 0)
    cache = info.get('Cached', 0) + info.get('Buffers', 0) + info.get('SReclaimable', 0)
    return dict(total=total, used=total - avail, available=avail, cache=cache,
                swap_total=info.get('SwapTotal', 0), swap_used=info.get('SwapTotal', 0) - info.get('SwapFree', 0))


def temperatures():
    rows = []
    for hw in sorted(Path('/sys/class/hwmon').glob('hwmon*')):
        try:
            name = (hw / 'name').read_text().strip()
        except OSError:
            continue
        for t in sorted(hw.glob('temp*_input')):
            try:
                value = int(t.read_text()) / 1000
            except (OSError, ValueError):
                continue
            label_file = t.with_name(t.name.replace('_input', '_label'))
            label = label_file.read_text().strip() if label_file.exists() else t.name.split('_')[0]
            rows.append(dict(sensor=name, label=label, celsius=value))
    # one line per sensor: its hottest reading
    best = {}
    for r in rows:
        if r['sensor'] not in best or r['celsius'] > best[r['sensor']]['celsius']:
            best[r['sensor']] = r
    return sorted(best.values(), key=lambda r: -r['celsius'])


def disks(now):
    rows, seen = [], set()
    for line in Path('/proc/mounts').read_text().splitlines():
        dev, mount, fs = line.split()[:3]
        mount = mount.replace('\\040', ' ')
        if fs not in REAL_FS or dev in seen or mount.startswith('/snap'):
            continue
        seen.add(dev)
        try:
            st = os.statvfs(mount)
        except OSError:
            continue
        total = st.f_blocks * st.f_frsize
        free = st.f_bavail * st.f_frsize
        rows.append(dict(mount=mount, device=dev, fs=fs, total=total, used=total - st.f_bfree * st.f_frsize,
                         free=free))
    io = []
    block = {p.name for p in Path('/sys/block').iterdir() if not p.name.startswith(('loop', 'ram', 'zram'))}
    for line in Path('/proc/diskstats').read_text().splitlines():
        p = line.split()
        if p[2] not in block:
            continue
        read, write = int(p[5]) * 512, int(p[9]) * 512
        io.append(dict(device=p[2], read_bps=rate(('dr', p[2]), read, now), write_bps=rate(('dw', p[2]), write, now)))
    return rows, io


def network(now):
    rows = []
    for line in Path('/proc/net/dev').read_text().splitlines()[2:]:
        name, data = line.split(':', 1)
        name = name.strip()
        if name == 'lo':
            continue
        v = data.split()
        rx, tx = int(v[0]), int(v[8])
        if rx == 0 and tx == 0:
            continue
        rows.append(dict(interface=name, rx_bps=rate(('rx', name), rx, now), tx_bps=rate(('tx', name), tx, now)))
    return rows


def system(now):
    total, cores = cpu_usage(now)
    disk_rows, io = disks(now)
    uptime = float(Path('/proc/uptime').read_text().split()[0])
    users = sorted({line.split()[0] for line in run(['who']).splitlines() if line.strip()})
    return dict(cpu_percent=total, cores=cores, load=os.getloadavg(), cpu_count=os.cpu_count(), memory=memory(),
                temperatures=temperatures(), disks=disk_rows, disk_io=io, network=network(now), uptime=uptime,
                users=users)


# ---------------------------------------------------------------------------------------------- GPU
def gpu_status():
    rows = []
    out = run(['nvidia-smi', '--query-gpu=index,uuid,name,utilization.gpu,memory.used,memory.total,temperature.gpu,'
               'power.draw,power.limit,fan.speed', '--format=csv,noheader,nounits'])
    uuid_index = {}
    for line in out.strip().splitlines():
        p = [x.strip() for x in line.split(',')]
        if len(p) == 10:
            uuid_index[p[1]] = int(p[0])
            rows.append(dict(index=int(p[0]), name=p[2], util=_num(p[3]), mem_used=_num(p[4]), mem_total=_num(p[5]),
                             temp=_num(p[6]), power=_num(p[7]), power_limit=_num(p[8]), fan=_num(p[9])))
    apps = {}
    out = run(['nvidia-smi', '--query-compute-apps=pid,used_memory,gpu_uuid', '--format=csv,noheader,nounits'])
    for line in out.strip().splitlines():
        p = [x.strip() for x in line.split(',')]
        if len(p) == 3 and p[0].isdigit():
            apps[int(p[0])] = dict(mb=_num(p[1]), gpu=uuid_index.get(p[2]))
    return rows, apps


# ---------------------------------------------------------------------------------------------- processes
_users = {}


def user_name(uid):
    if uid not in _users:
        try:
            _users[uid] = pwd.getpwuid(uid).pw_name
        except KeyError:
            _users[uid] = str(uid)
    return _users[uid]


def processes(gpu_apps, now):
    """The busiest processes of every user (CPU), every GPU process and every workspace Python process."""
    clock = os.sysconf('SC_CLK_TCK')
    page = os.sysconf('SC_PAGE_SIZE')
    uptime = float(Path('/proc/uptime').read_text().split()[0])
    rows, alive, count = [], set(), 0
    for d in Path('/proc').iterdir():
        if not d.name.isdigit():
            continue
        pid = int(d.name)
        try:
            stat = (d / 'stat').read_text()
            name = stat[stat.index('(') + 1:stat.rindex(')')]
            f = stat.rsplit(')', 1)[1].split()
            ticks = int(f[11]) + int(f[12])
            started = uptime - int(f[19]) / clock
            rss = int(f[21]) * page
            uid = d.stat().st_uid
            cmd = (d / 'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace').strip() or f'[{name}]'
        except (OSError, ValueError, IndexError):
            continue
        count += 1
        alive.add(pid)
        cpu = rate(('proc', pid, int(f[19])), ticks / clock, now)
        try:
            cwd = os.readlink(d / 'cwd')
        except OSError:
            cwd = None
        gpu = gpu_apps.get(pid)
        workspace = 'python' in cmd.split(' ')[0] and ((cwd and str(WORKSPACE) in cwd) or str(WORKSPACE) in cmd)
        kind = ('Jupyterカーネル' if 'ipykernel' in cmd else 'Python' if 'python' in cmd.split(' ')[0] else name)
        rows.append(dict(pid=pid, user=user_name(uid), name=name, kind=kind, cpu_percent=None if cpu is None else 100 * cpu,
                         rss_mb=rss / 2**20, gpu_mb=gpu['mb'] if gpu else None, gpu=gpu['gpu'] if gpu else None,
                         running_seconds=started, command=cmd[:300],
                         cwd=cwd.replace(str(Path.home()), '~') if cwd else None, workspace=bool(workspace)))
    for key in [k for k in _prev if k[0] == 'proc' and k[1] not in alive]:
        del _prev[key]
    rows.sort(key=lambda r: -(r['cpu_percent'] or 0))
    top = rows[:TOP_PROCESSES]
    keep = {r['pid'] for r in top}
    extra = [r for r in rows if r['pid'] not in keep and (r['gpu_mb'] is not None or
                                                          (r['workspace'] and 'monitor/server.py' not in r['command']))]
    by_mem = sorted(rows, key=lambda r: -r['rss_mb'])[:10]
    return dict(count=count, top=top + extra, by_memory=by_mem)


# ---------------------------------------------------------------------------------------------- runs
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


def normalise(d):
    for key, names in ALIASES.items():
        if d.get(key) is None:
            d[key] = next((d[n] for n in names if isinstance(d.get(n), (int, float))), None)
    return d


def _steps(d):
    v = d.get('steps', d.get('transitions'))
    return v if isinstance(v, (int, float)) else None


def read_series(path, limit=300):
    points = []
    with open(path, 'rb') as f:
        for line in f:
            try:
                d = normalise(json.loads(line))
            except ValueError:
                continue
            p = {k: d.get(k) for k in SERIES if isinstance(d.get(k), (int, float))}
            p['steps'] = _steps(d)
            points.append(p)
    step = max(1, len(points) // limit)
    return points[::step] + ([points[-1]] if points and (len(points) - 1) % step else [])


def _read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def run_total(folder):
    settings = _read_json(folder / 'settings.json')
    total = settings.get('budget') or settings.get('total_timesteps') or settings.get('TOTAL_TIMESTEPS')
    if total:
        return total
    config = _read_json(folder / 'config.json')
    stages = config.get('stages')
    if stages and all(isinstance(s, (list, tuple)) and len(s) > 1 for s in stages):
        return sum(s[1] for s in stages)
    if config.get('total_transitions'):
        return config['total_transitions']
    budget = re.search(r'--transitions[ =](\d+)', _read_json(folder / 'run.json').get('command', ''))
    return int(budget.group(1)) if budget else None


def latest_evaluation(folder):
    evaluations = sorted(folder.glob('evaluation_*.json'), key=lambda p: p.stat().st_mtime)
    if not evaluations:
        path = folder / 'eval.jsonl'                     # ee_trajectory_rl
        e = last_line(path) if path.exists() else None
        return e and dict(file=path.name, episodes=e.get('episodes'), success_rate=e.get('success_rate', e.get('success')), grasp_rate=e.get('grasp'), collision_rate=e.get('table_collision_rate'), level=e.get('level'))
    e = _read_json(evaluations[-1])
    if 'summary' in e:                                   # EE trajectory generator format
        s = e['summary']
        return dict(file=evaluations[-1].name, episodes=s.get('episodes'), success_rate=s.get('success_rate'),
                    collision_rate=s.get('collision_rate'))
    episodes = e.get('episodes')
    n = len(episodes) if isinstance(episodes, list) and episodes else 1
    return dict(file=evaluations[-1].name, episodes=n, success_rate=e.get('success_count', 0) / n,
                grasp_rate=e.get('grasp_count', 0) / n)


def sources():
    """{prefix of the run id: src folder}: the workspace itself and its other git worktrees (~/test_ws-ee-fast ...)."""
    out = {'': SRC}
    for line in run(['git', '-C', str(WORKSPACE), 'worktree', 'list', '--porcelain']).splitlines():
        if line.startswith('worktree '):
            path = Path(line[len('worktree '):])
            if path.resolve() != WORKSPACE.resolve() and (path / 'src').is_dir():
                out[path.name] = path / 'src'
    return out


def run_id_of(folder):
    for prefix, src in cached('sources', 60, sources).items():
        if src in folder.parents:
            return str(Path(prefix) / folder.relative_to(src)) if prefix else str(folder.relative_to(src))
    raise ValueError(folder)


def log_of(run_id):
    """Log file of a run id, None if it is not a run below one of the src folders."""
    src = cached('sources', 60, sources)
    first, _, rest = run_id.partition('/')
    root, rel = (src[first], rest) if first and first in src else (SRC, run_id)
    path = next((p for p in ((root / rel / n).resolve() for n in LOG_NAMES) if p.exists()), None)
    return path if path and root.resolve() in path.parents else None


def run_summary(log):
    folder = log.parent
    mtime = log.stat().st_mtime
    last = normalise(last_line(log) or {})
    total = run_total(folder)
    steps = _steps(last)
    tps = last.get('transitions_per_second')
    eta = last.get('eta_seconds')
    if eta is None and total and steps and tps:
        eta = max(0, total - steps) / tps
    finished = any((folder / n).exists() for n in ('final.pt', 'evaluation_final_det.json', 'summary.json')) \
        or (log.name == 'log.jsonl' and (folder / 'stages.json').exists()) \
        or bool(total and steps and last.get('level') and steps + 65536 > total)      # ee_trajectory_far: the last rollout that fits the budget
    age = time.time() - mtime
    state = '完了' if finished else ('実行中' if age < ACTIVE_SECONDS else '停止/中断')
    return dict(id=run_id_of(folder), state=state, updated_seconds_ago=age, steps=steps, total=total,
                tps=tps, eta_seconds=eta, stage=last.get('stage') or last.get('level'), success_rate=last.get('success_rate'),
                grasp_rate=last.get('grasp_rate'), latest_eval=latest_evaluation(folder), mtime=mtime)


def find_logs():
    """LOG_NAMES files changed within LIST_HOURS anywhere under src, also of other worktrees (symlinked folders are not followed)."""
    horizon = time.time() - LIST_HOURS * 3600
    found = []
    for src in cached('sources', 60, sources).values():
        for root, dirs, files in os.walk(src):
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith('.')]
            name = next((n for n in LOG_NAMES if n in files), None)
            if name:
                path = Path(root) / name
                if src != SRC and (SRC / path.relative_to(src)).exists():         # checked out copy of a run of the workspace
                    continue
                try:
                    if path.stat().st_mtime >= horizon:
                        found.append(path)
                except OSError:
                    pass
    return found


def runs():
    rows = []
    for path in find_logs():
        try:
            rows.append(run_summary(path))
        except (OSError, TypeError, ValueError, LookupError) as exc:            # one odd run must not hide the others
            print(f'{path}: {exc!r}', flush=True)
            continue
    rows.sort(key=lambda r: -r['mtime'])
    return rows


def optuna_studies():
    rows = []
    horizon = time.time() - LIST_HOURS * 3600
    for name in glob.glob(str(RESEARCH / OPTUNA_PATTERN)):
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
            rows.append(dict(id=str(path.parent.relative_to(SRC)), error=str(exc)))
            continue
        rows.append(dict(id=str(path.parent.relative_to(SRC)), states=states, running=running,
                         best_trial=best[0] if best else None, best_value=best[1] if best else None,
                         updated_seconds_ago=time.time() - path.stat().st_mtime))
    return rows


def validations():
    rows = []
    horizon = time.time() - LIST_HOURS * 3600
    for name in glob.glob(str(RESEARCH / VALIDATION_PATTERN)):
        path = Path(name)
        if path.stat().st_mtime < horizon:
            continue
        report = _read_json(path)
        error = report.get('validation_error')
        stages = report.get('stats_stages') or []
        rows.append(dict(id=str(path.parent.relative_to(SRC)), updated_seconds_ago=time.time() - path.stat().st_mtime,
                         error=(error or {}).get('error') if isinstance(error, dict) else error,
                         stages=[f"{s.get('backend')} {s.get('lanes')}" for s in stages]))
    rows.sort(key=lambda r: r['updated_seconds_ago'])
    return rows


def status():
    now = time.time()
    with _lock:
        sysinfo = system(now)
        gpus, apps = gpu_status()
        procs = processes(apps, now)
    return dict(time=now, host=os.uname().nodename, system=sysinfo, gpus=gpus, processes=procs,
                runs=cached('runs', 15, runs), optuna=cached('optuna', 15, optuna_studies),
                validations=cached('validations', 15, validations))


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
            path = log_of(run_id)
            if path is None:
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
