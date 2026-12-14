import csv
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results'
sys.path[:0] = [str(ROOT), str(ROOT.parent / 'v25_performance')]
from optimized.kernels import coefficients, jit_functions, root_data, variant
from profile_environment import actions, environment, fingerprints, measure, resources, V25

import numpy as np
import torch

def save(name, payload):
    (OUT / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
    return payload

def table(name, rows):
    with (OUT / name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)
    return rows

def runtime():
    from profile_environment import base
    _, cfg, *_ = base.load()
    from single_pickplace.rl.planar_grasp import twist_arm
    return twist_arm, cfg

def audit():
    original = V25 / 'planar_grasp_single_ppo_reward_redesign_v25.ipynb'
    current = json.loads(original.read_bytes())
    comparisons = []
    for archive in sorted(V25.glob('*summary.zip')):
        with ZipFile(archive) as z:
            entries = [name for name in z.namelist() if name.endswith('/' + original.name)]
            if not entries:
                continue
            data = z.read(entries[0])
        history = json.loads(data)
        def field(cell, key):
            value = cell.get(key)
            return ''.join(value or '') if key == 'source' else value
        changes = {key: [i for i, (a, b) in enumerate(zip(current['cells'], history['cells']))
                         if field(a, key) != field(b, key)]
                   for key in ('source', 'outputs', 'execution_count', 'metadata')}
        comparisons.append(dict(archive=archive.name, sha256=sha256(data).hexdigest(),
                                current_cells=len(current['cells']), archive_cells=len(history['cells']),
                                notebook_metadata_changed=current['metadata'] != history['metadata'],
                                changed_cell_indices=changes))
    return save('reference_audit.json', dict(fingerprints=fingerprints(), notebook_comparisons=comparisons,
                resources=resources(), cuda=torch.cuda.is_available()))

def cases(arm, size):
    random = np.random.default_rng(42)
    anchor = np.asarray(arm.config.initial_arm)
    lower, upper = arm.lower, arm.upper
    with np.load(V25/'runs/gpu/V25-C/rollouts/000004096.npz') as f:
        obs = f['observations'].reshape(-1, 175)
    for index in range(size):
        mode = index % 10
        q = anchor + random.uniform(-.08, .08, 3)
        goal = q + random.uniform(-.24, .24, 3)
        duration = random.uniform(.12, 2.5)
        v, a = np.zeros((2, 3))
        category = ('normal','position','speed','acceleration','short','long','degenerate','reversal','archived','geometric')[mode]
        if mode == 1:
            q[0] = lower[0] + 1e-10 * (index % 3 - 1)
        if mode == 2:
            v[0] = arm.config.joint_speed + 1e-9 * (index % 3)
        if mode == 3:
            a[0] = arm.config.joint_acceleration + 1e-9 * (index % 3)
        if mode == 4:
            duration = .12
        if mode == 5:
            duration = arm.config.reference_max_seconds
        if mode == 6:
            goal = q.copy()
        if mode == 7:
            v[1] = .12
            goal[1] = q[1] - .04
        if mode == 8:
            # Actor observations provide independently scaled C2 position under the audited layout.
            q = obs[index % len(obs), 90:93].astype(np.float64) * np.pi
            v = obs[index % len(obs), 93:96].astype(np.float64) * arm.config.joint_speed
            a = obs[index % len(obs), 96:99].astype(np.float64) * arm.config.joint_acceleration
            goal = q + random.uniform(-.03, .03, 3)
        if mode == 9:
            q[1:] = random.uniform(lower[1:], upper[1:])
        yield category, (q, v, a, goal, float(duration))

def payload(plan):
    sample = np.array([plan.at(plan.duration * x) for x in (0., .1, .3, .5, .99, 1.)])
    limits = np.array([[[[i.lo, i.hi] for i in g] for g in plan.bounds(lo*plan.duration, hi*plan.duration)]
                       for lo, hi in [(0., 1.), (.12, .49), (.49, .51)]])
    return np.concatenate((plan.coeff.ravel(), sample.ravel(), limits.ravel()))

def ready():
    module, cfg = runtime()
    arm = module.TwistArm(cfg)
    jit = jit_functions()
    plan = module.Quintic(*next(cases(arm, 1))[1])
    roots, counts, _, durations = root_data(plan, module.Quintic.bounds)
    arguments = [(coefficients(plan), np.ones(6), plan.duration, plan.duration**2),
                 (coefficients(plan), roots, counts, durations, 0., 1.),
                 (coefficients(plan)[None], roots[None], counts[None], durations[None], np.array([[0.,1.]]))]
    cold = []
    for function, args in zip(jit, arguments):
        start = perf_counter()
        function(*args)
        cold.append(perf_counter()-start)
    start = perf_counter()
    jit[3](arm.kin.coeff, np.ones((3, 3)), np.ones((3, 3)))
    cold.append(perf_counter()-start)
    return module, arm, jit, cold

def equivalence(size=10000, certificates=500):
    module, arm, jit, cold = ready()
    data = list(cases(arm, size))
    outputs, rows, mismatch, maxima = {}, [], [], Counter()
    for name in ('P0','P1','P2'):
        samples = []
        with variant(module, name, jit):
            arm = module.TwistArm(arm.config)
            for index, (category, args) in enumerate(data):
                plan = module.Quintic(*args)
                started = perf_counter()
                decision = arm.certify(plan) if index < certificates else None
                measured = payload(plan)
                samples.append(perf_counter()-started)
                if name == 'P0':
                    outputs[index] = (measured, decision)
                else:
                    ref, expected = outputs[index]
                    error = float(np.max(np.abs(measured-ref)))
                    maxima[name] = max(maxima[name], error)
                    if error > 1e-9 or expected != decision:
                        mismatch.append(dict(variant=name,index=index,category=category,error=error,expected=expected,actual=decision))
        rows.append(dict(variant=name,calls=size,certifications=certificates,seconds=sum(samples),
                         median_ms=1000*np.median(samples),p95_ms=1000*np.quantile(samples,.95),
                         avg_ms=1000*np.mean(samples),max_ms=1000*max(samples)))
    table('constraint_mismatches.csv', mismatch or [dict(status='zero', candidates=size, certifications=certificates)])
    save('numerical_equivalence.json',dict(atol=1e-9,candidates=size,certifications=certificates,
         max_abs_error=dict(maxima), categories=dict(Counter(category for category,_ in data)),mismatches=mismatch,jit_cold_seconds=cold,
         reference_certificate_accepted=sum(d[0] for _,d in outputs.values() if d is not None)))
    return table('candidate_comparison_timing.csv',rows)

def kernels(lanes=(1,4,8,16,32,64,128), threads=(1,2,4), repeats=5):
    from numba import set_num_threads
    module, arm, jit, cold = ready()
    plans = [module.Quintic(*args) for _,args in cases(arm,max(lanes))]
    packs = [root_data(plan,module.Quintic.bounds) for plan in plans]
    coeff = np.stack([coefficients(plan) for plan in plans])
    roots, counts, _, durations = map(np.stack,zip(*packs))
    intervals = np.tile([.14,.82],(len(plans),1))
    rows = []
    for n in lanes:
        expected = np.stack([jit[1](coeff[i], roots[i], counts[i], durations[i], *intervals[i]) for i in range(n)])
        for worker_count in threads:
            set_num_threads(worker_count)
            for name in ('P0','P1','P2','P3'):
                with variant(module,'P2' if name=='P3' else name,jit):
                    def run():
                        if name == 'P3':
                            batch = jit[2](coeff[:n], roots[:n], counts[:n], durations[:n], intervals[:n])
                            return [[[module.I.rounded(*pair) for pair in group] for group in lane] for lane in batch]
                        return [plan.bounds(*(intervals[i]*plan.duration)) for i,plan in enumerate(plans[:n])]
                    value = run()
                    if name=='P3':
                        actual = np.array([[[[x.lo,x.hi] for x in group] for group in lane] for lane in value])
                        pad = 2e-14 * (1 + np.abs(expected).max(axis=-1, keepdims=True))
                        np.testing.assert_array_equal(actual, expected + pad * [-1, 1])
                    times = []
                    for _ in range(repeats):
                        start = perf_counter()
                        for _ in range(12):
                            run()
                        times.append((perf_counter()-start)/12)
                rows.append(dict(variant=name,lanes=n,numba_threads=worker_count,batch_seconds=float(np.median(times)),
                                 avg_seconds=float(np.mean(times)), p95_seconds=float(np.quantile(times,.95)),
                                 max_seconds=max(times),repeats=repeats,calls=n*repeats*12,
                                 batches_per_second=float(1/np.median(times)),scope='warm interval bounds'))
    table('parallel_benchmark.csv',rows)
    return table('kernel_benchmark.csv',[row for row in rows if row['lanes']==64 and row['numba_threads']==1])

def regression(n=4, steps=450):
    module, _, jit, _ = ready()
    lane_actions = actions(n, steps)
    lane_actions[:, 0] = [-1., 0., *lane_actions[0, 0, 2:]]
    lane_actions[:, 1] = [1., 0., *lane_actions[0, 1, 2:]]
    lane_actions[:, 2, :2] = [.5, .7]
    rows = {}
    baseline = []
    for name in ('P0','P1','P2'):
        print(f'Fixed-action regression {name}: {n} lanes × {steps} steps', flush=True)
        mismatches = Counter()
        errors = Counter()
        events = Counter()
        first = None
        fallbacks = 0
        with variant(module,name,jit):
            env = environment(n)
            try:
                for index, action in enumerate(lane_actions):
                    obs,reward,done,info = env.step(action)
                    values = dict(observation=obs.copy(),reward=reward.copy(),done=done.copy(),
                                  pose=env.pose.cpu().numpy().copy(),q=env.q.cpu().numpy().copy(),
                                  qd=env.qd.cpu().numpy().copy(),qdd=env.qdd.cpu().numpy().copy(),
                                  rays=env.rays.cpu().numpy().copy(),
                                  ee=np.asarray([i['ee_xyz']+[i['ee_yaw_rad']] for i in info]),
                                  reward_components=np.asarray([list(i['reward_components'].values()) for i in info]),
                                  c2=[tuple(i['reference_diagnostics'].get(k) for k in ('replan_accepted',
                                      'continuing_safe_plan','replan_attempts','certification_segments')) for i in info],
                                  termination_observation=np.stack([i.get('terminal_observation',obs[lane])
                                      for lane,i in enumerate(info)]),
                                  binary=[(i['ir_break_detected'],i['sensor_grasp'],i['collision_parts'],i['reason']) for i in info],
                                  seconds=np.array([i['duration_s'] for i in info]))
                    fallbacks += sum(bool(i['reference_diagnostics'].get('continuing_safe_plan')) for i in info)
                    events.update(i['reason'] for flag,i in zip(done,info) if flag)
                    if name == 'P0':
                        baseline.append(values)
                    else:
                        for field, ref in baseline[index].items():
                            actual = values[field]
                            if isinstance(ref,np.ndarray) and ref.dtype.kind == 'f':
                                delta = np.abs(actual-ref)
                                errors[field] = max(errors[field],float(delta.max()))
                                changed = int((delta>1e-7).sum())
                            else:
                                changed = int(not np.array_equal(actual,ref)) if isinstance(ref,np.ndarray) else int(actual!=ref)
                            mismatches[field] += changed
                            if changed and first is None:
                                first = dict(step=index,field=field)
            finally:
                env.close()
        rows[name] = dict(mismatches=dict(mismatches),max_error=dict(errors),termination_events=dict(events),continuing_certified_plan_steps=fallbacks,first_difference=first)
    return save('regression_results.json',dict(seed=42,lanes=n,steps=steps,atol=1e-7,variants=rows,
                 unverified_events=['finger penetration','normal entry','grasp','grasp loss','transport success']))

def environment_speed(n=64, steps=2, repeats=5, device='cpu'):
    module, _, jit, _ = ready()
    if device.startswith('cuda') and not torch.cuda.is_available():
        return table('device_comparison.csv',[dict(device=device,status='unmeasured',reason='CUDA unavailable')])
    rows = []
    series = actions(n,steps)
    for name in ('P0','P1','P2'):
        with variant(module,name,jit):
            warm = environment(n,device)
            try:
                warm.step(series[0])
            finally:
                warm.close()
            for repeat in range(repeats):
                env = environment(n,device)
                try:
                    if device.startswith('cuda'):
                        torch.cuda.synchronize(device)
                    if device.startswith('cuda'):
                        start = perf_counter()
                        stat = measure(env,series)
                        torch.cuda.synchronize(device)
                        stat['seconds'] = perf_counter()-start
                    else:
                        stat = measure(env,series)
                    rows.append(dict(variant=name,device=device,repeat=repeat,lanes=n,steps=steps,
                                     transitions_per_second=n*steps/stat['seconds'],**stat))
                finally:
                    env.close()
    if device == 'cpu':
        return table('environment_benchmark.csv',rows)
    cpu_path = OUT/'environment_benchmark.csv'
    if cpu_path.exists():
        with cpu_path.open() as stream:
            cpu = list(csv.DictReader(stream))
        rows = [*cpu,*rows]
    return table('device_comparison.csv',rows)


def ppo(best='P2', device='cpu'):
    """One production-size rollout per variant from the identical archived initial state."""
    from profile_environment import base
    runtime()
    from single_pickplace.training import rng_snapshot, rng_restore
    verified = json.loads((OUT/'numerical_equivalence.json').read_text())
    trajectory = json.loads((OUT/'regression_results.json').read_text())
    if verified['mismatches'] or any(trajectory['variants'][best]['mismatches'].values()):
        raise ValueError('Select a variant that passed candidate and trajectory checks')
    if device.startswith('cuda') and not torch.cuda.is_available():
        return table('ppo_cuda_benchmark.csv',[dict(status='unmeasured',device=device,reason='CUDA unavailable')])
    module, _, jit, _ = ready()
    folder = V25/'runs/gpu/V25-C'
    checkpoint = folder/'checkpoint_0.zip'
    initial = torch.load(folder/'checkpoint_0.rng',map_location='cpu',weights_only=False)
    saved_rng = rng_snapshot()
    traces = {}
    rows = []
    sync = lambda: torch.cuda.synchronize(device) if device.startswith('cuda') else None
    try:
        for name in ('P0',best):
            print(f'PPO {name}: 4096 transitions on {device}', flush=True)
            with variant(module,name,jit):
                env = environment(64,device)
                try:
                    model = base.StablePPO.load(checkpoint,env=env,device=device)
                    rng_restore(initial if device.startswith('cuda') else (*initial[:3],None))
                    env.seed(42)
                    cb = base.Capture23()
                    sync()
                    start = perf_counter()
                    model.learn(4096,reset_num_timesteps=False,callback=cb)
                    sync()
                    elapsed = perf_counter()-start
                    buf = model.rollout_buffer
                    traces[name] = dict(observations=buf.observations.copy(), rewards=buf.rewards.copy(),
                                        actions=buf.actions.copy(), **{
                                            'policy:'+k: v.detach().cpu().numpy().copy()
                                            for k,v in model.policy.state_dict().items()})
                    rows.append(dict(status='measured',variant=name,device=device,seed=42,seconds=elapsed,
                                     transitions=4096,transitions_per_second=4096/elapsed,lanes=64,steps=64,
                                     checkpoint_sha256=sha256(checkpoint.read_bytes()).hexdigest()))
                finally:
                    env.close()
    finally:
        rng_restore(saved_rng)
    differences = {}
    for name, left in traces['P0'].items():
        right = traces[best][name]
        match = np.equal(left,right)
        differences[name] = dict(maximum=float(np.max(np.abs(left-right))),
                                 first_difference=np.argwhere(~match)[0].tolist() if not match.all() else None)
    suffix = '_cuda' if device.startswith('cuda') else ''
    save(f'ppo{suffix}_equivalence.json',differences)
    return table(f'ppo{suffix}_benchmark.csv',rows)


def export():
    from datetime import datetime
    from zoneinfo import ZoneInfo
    group = datetime.now(ZoneInfo('Asia/Tokyo')).strftime('%Y%m%d_%H%M%S')
    archive = ROOT/f'v25_c2_optimization_{group}_summary.zip'
    files = sorted(p for p in ROOT.rglob('*') if p.is_file() and '__pycache__' not in p.parts
                   and p.suffix != '.zip' and p.name != 'manifest.json')
    manifest = [dict(path=p.relative_to(ROOT).as_posix(),sha256=sha256(p.read_bytes()).hexdigest(),
                     bytes=p.stat().st_size) for p in files]
    path = OUT/'manifest.json'
    path.write_text(json.dumps(manifest,indent=2)+'\n')
    with ZipFile(archive,'w',ZIP_DEFLATED) as z:
        for p in [*files,path]:
            z.write(p,p.relative_to(ROOT))
    with ZipFile(archive) as z:
        assert z.testzip() is None
        for row in manifest:
            assert sha256(z.read(row['path'])).hexdigest()==row['sha256']
    return archive


def legacy_regression():
    runtime()
    from notebook_workflow import regression as original
    from validate25 import validate
    from unittest.mock import patch
    # Redirect this function's only result write to the isolated directory.
    with patch('validate25.RESULTS', OUT):
        result = validate(legacy=False)
    result['legacy_tests'] = original(OUT)
    return save('legacy_regression.json',result)


def fixed_update(best='P2', device='cpu'):
    from profile_environment import base
    module, _, jit, _ = ready()
    from single_pickplace.training import rng_restore, rng_snapshot
    folder = V25/'runs/gpu/V25-C'
    with np.load(folder/'rollouts/000004096.npz') as sample:
        data = {key: sample[key] for key in ('observations','actions','log_probs','head_returns',
                                            'actor_advantage','mixed_heads','advantages','head_values')}
    initial = torch.load(folder/'checkpoint_0.rng',map_location='cpu',weights_only=False)
    current = rng_snapshot()
    outputs = {}
    times = {}
    try:
        for name in ('P0',best):
            with variant(module,name,jit):
                model = base.StablePPO.load(folder/'checkpoint_0.zip',device=device)
                rng_restore(initial if device.startswith('cuda') else (*initial[:3],None))
                model.component_data = {key: array.copy() for key,array in data.items()}
                if device.startswith('cuda'):
                    torch.cuda.synchronize(device)
                start = perf_counter()
                model.train()
                if device.startswith('cuda'):
                    torch.cuda.synchronize(device)
                times[name] = perf_counter()-start
                outputs[name] = {key: t.detach().cpu().numpy().copy() for key,t in model.policy.state_dict().items()}
    finally:
        rng_restore(current)
    errors = {k: float(np.abs(v-outputs[best][k]).max()) for k,v in outputs['P0'].items()}
    return save('fixed_ppo_update.json',dict(source='V25-C rollout 4096 / checkpoint 0', device=device,
                 seconds=times, max_abs_error=max(errors.values()), field_errors=errors))


def certificate_speed(size=140, repeats=5):
    module, source, jit, _ = ready()
    candidates = list(cases(source,size))
    rows = []
    reference = None
    # Interleave variants to reduce the impact of host load changing over time.
    for repeat in range(repeats):
        for name in ('P0','P1','P2'):
            with variant(module,name,jit):
                arm = module.TwistArm(source.config)
                arm.certify(module.Quintic(*candidates[0][1]))
                series = []
                times = []
                start_batch = perf_counter()
                for category, args in candidates:
                    begin = perf_counter()
                    series.append(arm.certify(module.Quintic(*args)))
                    times.append(perf_counter()-begin)
                elapsed = perf_counter()-start_batch
                if reference is None:
                    reference = series
                assert series == reference
                rows.append(dict(variant=name,repeat=repeat,calls=size,seconds=elapsed,
                    avg_seconds=float(np.mean(times)),median_seconds=float(np.median(times)),
                    p95_seconds=float(np.quantile(times,.95)),max_seconds=max(times),
                    certifications_per_second=size/elapsed))
    return table('certificate_benchmark.csv',rows)


def edge_polynomials():
    module, arm, jit, _ = ready()
    from numpy.polynomial.polynomial import polyfromroots, polyint
    start = np.asarray(arm.config.initial_arm)
    specs = [(0.,0.,.5,.5), (1.,1.,.99,.25),
             (1e-15,3e-15,.5,.5), (.25,.25+1e-13,.5,.9)]
    values = {}
    for name in ('P0','P1','P2'):
        with variant(module,name,jit):
            outputs = []
            for roots in specs:
                for duration in (.12,1.,6.):
                    plan = module.Quintic(start,np.zeros(3),np.zeros(3),start,duration)
                    plan.coeff[:,0] = polyint(polyfromroots(roots))
                    outputs.append(payload(plan))
            values[name] = np.array(outputs)
    errors = {k:float(np.abs(v-values['P0']).max()) for k,v in values.items()}
    assert max(errors.values())<=1e-9
    return save('edge_polynomials.json',dict(cases=len(values['P0']),errors=errors,
                 scope='Synthetic polynomial extrema with repeated and endpoint-adjacent roots'))
