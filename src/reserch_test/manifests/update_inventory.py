"""Supplement the pre-move inventory with active artifacts and destinations."""
import json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
manifest=root/'manifests'
data=manifest/'file_inventory.json'
rows={r['path']:r for r in json.loads(data.read_text())}
for group in json.loads((manifest/'archive_manifest.json').read_text()):
    for f in group['files']:
        rows.setdefault(f['original'],dict(path=f['original'],bytes=f['bytes'])).update(category='Archive',current_path=f['archive'])
for path in ('reward_redesign_v18','reward_redesign_v19','reward_redesign_v20','manifests','shared/tools',
             'planar_grasp_research_history.ipynb','planar_grasp_colab_single_ppo_reward_redesign_v18.ipynb',
             'planar_grasp_colab_single_ppo_reward_redesign_v19.ipynb',
             'planar_grasp_colab_single_ppo_reward_redesign_v20.ipynb','README.md'):
    base=root/path
    for p in (base.rglob('*') if base.is_dir() else [base]):
        if p.is_file() and '__pycache__' not in p.parts and p!=data:
            rel=p.relative_to(root).as_posix()
            rows[rel]=dict(path=rel,current_path=rel,category='Active',bytes=p.stat().st_size)
data.write_text(json.dumps(list(rows.values()),indent=2))
