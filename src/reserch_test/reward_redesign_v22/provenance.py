from pathlib import Path
import hashlib,json
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'reward_redesign_v21'

def hashes():
    files=list(OLD.glob('*.ipynb'))+list((OLD/'runs').glob('*.sqlite3'))+list((OLD/'runs/stage2_diagnostics').glob('*.sqlite3'))
    files+=list((OLD/'runs/checkpoints/v21_stage2_fixed8').rglob('*'))
    files+=list(OLD.rglob('*.mp4'))
    return {str(p.relative_to(OLD)):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in sorted(set(files)) if p.is_file() and p.suffix in ('.ipynb','.sqlite3','.zip','.npz','.json','.jsonl','.rng','.mp4')}

if __name__=='__main__':
    path=HERE/'runs/v21_sha256_before.json'
    current=hashes()
    if path.exists():
        assert json.loads(path.read_text())==current
        print(len(current),'files unchanged')
    else:
        path.write_text(json.dumps(current,indent=2))
