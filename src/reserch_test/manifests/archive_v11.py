"""Move the validated v11 artifacts, preserve old entry points, append receipts."""
import hashlib,json,os
from pathlib import Path
root=Path(__file__).resolve().parents[1]
manifest=root/'manifests'
def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def receipt(src,target):
    return dict(original=src.relative_to(root).as_posix(),archive=target.relative_to(root).as_posix(),
                bytes=src.stat().st_size,sha256=sha(src))
old=json.loads((manifest/'archive_manifest.json').read_text())
new=[]
for label in ('reward_redesign_v11','planar_grasp_colab_single_ppo_reward_redesign_v11.ipynb'):
    src=root/label
    dest=root/'archive'/'reward_redesign'/'v11'/label
    assert not src.is_symlink() and not dest.exists()
    entries=[receipt(f,dest/f.relative_to(src)) for f in sorted(src.rglob('*')) if f.is_file()] if src.is_dir() else [receipt(src,dest)]
    new.append(dict(original=label,archive=dest.relative_to(root).as_posix(),files=entries))
(manifest/'archive_manifest.json').write_text(json.dumps(old+new,indent=2))
for group in new:
    src=root/group['original']; dest=root/group['archive']
    dest.parent.mkdir(parents=True,exist_ok=True)
    src.rename(dest)
    src.symlink_to(os.path.relpath(dest,root),target_is_directory=dest.is_dir())
    for row in group['files']:
        assert sha(root/row['archive'])==row['sha256']
index=json.loads((manifest/'experiment_index.json').read_text())
for group in new:
    for row in group['files']:
        if Path(row['archive']).name in ('protocol.json','training_report.json','cpu_comparison_summary.json'):
            index.append(dict(experiment='v11_cpu_validation',**row))
for src in sorted((root/'reward_redesign_v12'/'validation').glob('V12-*/protocol.json')):
    for f in (src,src.with_name('training_report.json')):
        index.append(dict(experiment='v12_cpu_smoke_'+src.parent.name,status='active',**receipt(f,f)))
(manifest/'experiment_index.json').write_text(json.dumps(index,indent=2))
print(sum(len(g['files']) for g in new),sum(r['bytes'] for g in new for r in g['files']))
