"""Inventory first, then move verified historical artifacts with compatibility links."""
import hashlib,json,os,re
from pathlib import Path
root=Path(__file__).resolve().parents[2]
manifest=root/'manifests'
if (manifest/'archive_manifest.json').exists():
    raise FileExistsError('Archive manifest already exists; use check_archive.py')
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
moves=[]
for p in sorted(root.iterdir()):
    if p.is_symlink():continue
    n=p.name
    if re.fullmatch(r'planar_grasp_colab_single_ppo_reward_redesign_v(?:[1-9]|10)\.ipynb',n):
        version=int(re.search(r'_v(\d+)',n)[1])
        target=root/'archive'/'reward_redesign'/f'v{version:02}'/n
    elif re.fullmatch(r'(?:reward_redesign_v(?:[1-9]|10)|single_ppo_curriculum(?:_v[2-5])?)_20\d{6}_\d{6}_[a-f0-9]+(?:_results\.zip)?',n):
        target=root/'archive'/'experiment_results'/n
    else:continue
    if target.exists(): raise FileExistsError(target)
    if p.is_dir() and any(f.is_symlink() for f in p.rglob('*')):continue
    entries=[]
    for f in p.rglob('*') if p.is_dir() else (p,):
        if f.is_file():
            t=target/f.relative_to(p) if p.is_dir() else target
            entries.append(dict(original=f.relative_to(root).as_posix(),archive=t.relative_to(root).as_posix(),
                                bytes=f.stat().st_size,sha256=sha(f)))
    moves.append(dict(original=n,archive=target.relative_to(root).as_posix(),files=entries))
inventory=[]
for p in root.rglob('*'):
    if not p.is_file() or p.is_symlink():continue
    rel=p.relative_to(root).as_posix()
    cls=('Temporary' if '__pycache__/' in rel or p.suffix=='.pyc' else
         'Archive' if rel.startswith(('archive/','reward_redesign_v','single_ppo_curriculum','planar_grasp_colab_','planar_grasp_reproduction/'))
         else 'Active' if rel.startswith(('shared/','manifests/','planar_grasp_research_history','rl/'))
         else 'Uncertain')
    inventory.append(dict(path=rel,category=cls,bytes=p.stat().st_size))
(manifest/'file_inventory.json').write_text(json.dumps(inventory,indent=2))
receipt=manifest/'archive_manifest.json'
if receipt.exists():raise FileExistsError(receipt)
receipt.write_text(json.dumps(moves,indent=2))
for group in moves:
    p=root/group['original']; target=root/group['archive']
    target.parent.mkdir(parents=True,exist_ok=True)
    p.rename(target)
    p.symlink_to(os.path.relpath(target,p.parent),target_is_directory=target.is_dir())
    for row in group['files']:
        assert sha(root/row['archive'])==row['sha256']
index=[]
for group in moves:
    if '/experiment_results/' not in group['archive']:continue
    for e in group['files']:
        if Path(e['archive']).name in ('protocol.json','learning_curve.json','training_report.json') or e['archive'].endswith('_results.zip'):
            index.append(dict(experiment=group['original'],**e))
(manifest/'experiment_index.json').write_text(json.dumps(index,indent=2))
candidates=[e for e in inventory if e['category']=='Temporary']
(manifest/'deletion_candidates.json').write_text(json.dumps(dict(reason='Regenerable Python bytecode/cache; approval pending',bytes=sum(e['bytes'] for e in candidates),files=candidates),indent=2))
print(len(moves),sum(len(g['files']) for g in moves),sum(f['bytes'] for g in moves for f in g['files']),sum(e['bytes'] for e in candidates))
