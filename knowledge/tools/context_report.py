from pathlib import Path
import json,re,sys
K=Path(__file__).resolve().parents[1]
ROOT=K.parent
START=[ROOT/'AGENTS.md',K/'index.md',K/'decisions/current.md',K/'tasks/current.md']
def estimate(files):
    return round(sum(sum(.25 if ord(c)<128 else 1 for c in p.read_text()) for p in files))
def report(record=None):
    routes={}
    for line in (K/'index.md').read_text().splitlines():
        paths=re.findall(r'`([\w/-]+\.md)`',line)
        if paths:
            routes[line.split('|')[1].strip()]=dict(additional=paths,
                 estimated_tokens=estimate(START+[K/p for p in paths]))
    return dict(startup=[str(p.relative_to(ROOT)) for p in START],startup_estimated_tokens=estimate(START),
                all_markdown_estimated_tokens=estimate([START[0],*K.rglob('*.md')]),routes=routes,
                method='Heuristic: 0.25 per ASCII character, 1 per other character. Not measured with a tokenizer.',
                actual_reference_record=json.loads(Path(record).read_text()) if record else None)
if __name__=='__main__':
    print(json.dumps(report(sys.argv[1] if len(sys.argv)>1 else None),ensure_ascii=False,indent=2))
