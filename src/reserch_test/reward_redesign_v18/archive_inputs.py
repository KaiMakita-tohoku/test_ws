"""Archive V17 inputs after CPU smoke; retain pre-move hashes."""
import hashlib
import json
from pathlib import Path
import re

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
MANIFEST=ROOT/'manifests'
NAMES=('reward_redesign_v17','planar_grasp_colab_single_ppo_reward_redesign_v17.ipynb')


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()


def load(name):
    return json.loads((MANIFEST/name).read_text())


def save(name,data):
    dest=MANIFEST/name
    temp=dest.with_suffix('.tmp')
    temp.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
    temp.replace(dest)


def archive():
    receipt=json.loads((HERE/'cpu_smoke.json').read_text())
    assert set(receipt)=={'V18-A','V18-B','V18-C','V18-D'}
    assert all(receipt[k]['steps']>=1024 for k in ('V18-B','V18-C'))
    assert receipt['V18-B']['initial']==receipt['V18-C']['initial']
    assert receipt['V18-D']['restored_updates']==25
    groups=[]
    for source in sorted(ROOT.iterdir()):
        if source.name in NAMES:
            dest=ROOT/'archive/reward_redesign/v17'/source.name
        elif re.fullmatch(r'reward_redesign_v17_\d{8}_\d{6}_[a-f0-9]+(?:_results\.zip)?',source.name):
            dest=ROOT/'archive/experiment_results'/source.name
        else:
            continue
        if source.is_symlink() or dest.exists():
            raise ValueError(f'Cannot archive {source} to {dest}')
        files=[source] if source.is_file() else sorted(f for f in source.rglob('*') if f.is_file() and not f.is_symlink())
        rows=[]
        for file in files:
            target=dest if source.is_file() else dest/file.relative_to(source)
            rows.append(dict(original=file.relative_to(ROOT).as_posix(),archive=target.relative_to(ROOT).as_posix(),
                             bytes=file.stat().st_size,sha256=sha(file)))
        groups.append(dict(original=source.name,archive=dest.relative_to(ROOT).as_posix(),files=rows))
    if not groups:
        raise ValueError('No unarchived v17 paths found')
    save('archive_v17_plan.json',groups)
    for group in groups:
        dest=ROOT/group['archive']
        dest.parent.mkdir(parents=True,exist_ok=True)
        (ROOT/group['original']).rename(dest)
        for row in group['files']:
            assert sha(ROOT/row['archive'])==row['sha256']
    save('archive_manifest.json',load('archive_manifest.json')+groups)
    index=load('experiment_index.json')
    moved={r['original']:r for group in groups for r in group['files']}
    for row in index:
        previous=row.get('archive') or row.get('original')
        if previous in moved:
            row.update(moved[previous],status='archived')
    for row in moved.values():
        if Path(row['archive']).name.endswith('_results.zip'):
            index.append(dict(experiment=Path(row['original']).stem.removesuffix('_results'),status='archived',**row))
    for group,file in [('cpu_smoke','cpu_smoke.json'),('v17_gpu','v17_gpu_analysis.json'),
                       ('tracking','velocity_tracking_validation.json'),('markov','markov_state_validation.json'),
                       ('feasibility','feasibility_validation.json'),('benchmark','controller_benchmark.json')]:
        active=HERE/file
        index.append(dict(experiment='reward_redesign_v18_'+group,status='active',
                          original=active.relative_to(ROOT).as_posix(),archive=active.relative_to(ROOT).as_posix(),
                          bytes=active.stat().st_size,sha256=sha(active)))
    save('experiment_index.json',index)
    count=len(moved)
    size=sum(row['bytes'] for row in moved.values())
    with (MANIFEST/'cleanup_report.md').open('a') as handle:
        handle.write(f'\n## v18移行\n\n{len(groups)}件のルート、{count}ファイル、{size:,} bytesを移動。'
                     '移動前のSHA-256を全件照合。物理削除なし。\n\n'
                     '学習Notebookとソースは archive/reward_redesign/v17、日時付き実験は archive/experiment_results。'
                     '元パスとの対応は archive_v17_plan.json と archive_manifest.json。'
                     '復元時は台帳のルート単位で archive から original に移す。ノートブックは単体実行可能。\n')
    print(f'Archived {count} files and {size} bytes across {len(groups)} roots')


if __name__=='__main__':
    archive()
