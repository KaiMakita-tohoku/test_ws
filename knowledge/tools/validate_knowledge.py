from pathlib import Path
import re,json,subprocess
K=Path(__file__).resolve().parents[1]
def validate():
    errors=[]; ids=set(); evidence=set(); active={}
    pages=list(K.rglob('*.md'))
    for p in pages:
        t=p.read_text()
        for path in re.findall(r'^Source: (.+)$',t,re.M):
            if path.startswith('git '):   # deleted from the working tree, kept in history: "git <rev>:<path>"
                if subprocess.run(['git','-C',str(K.parent),'cat-file','-e',path[4:]],capture_output=True).returncode:
                    errors.append(f'{p.name}: missing source {path}')
            elif not (K.parent/path).exists(): errors.append(f'{p.name}: missing source {path}')
        for link in re.findall(r'\]\(([^):#]+\.md)\)',t):
            if not (p.parent/link).exists(): errors.append(f'{p.name}: missing link {link}')
        for i in re.findall(r'^ID: (DEC-[\w-]+)',t,re.M):
            if i in ids: errors.append(f'duplicate {i}')
            ids.add(i)
            if 'Decision status: active' in t:
                topic=re.search(r'^Use: (.+)$',t,re.M)
                if 'archive' in p.parts: errors.append(f'archived ID active: {i}')
                if topic and topic[1] in active: errors.append(f'multiple active decisions for {topic[1]}')
                if topic: active[topic[1]]=i
        evidence.update(re.findall(r'^## (EVD-[\w-]+)',t,re.M))
    for link in re.findall(r'`([\w/-]+\.md)`',(K/'index.md').read_text()):
        if not (K/link).exists(): errors.append(f'unknown route {link}')
        if link.startswith('archive/'): errors.append(f'archive in startup routing: {link}')
    current=(K/'tasks/current.md').read_text()
    version=re.search(r'^Version: (v\d+)$',current,re.M)
    approval=re.search(r'^GPU approval: (.+)$',current,re.M)
    if not version or not (K/'tasks'/f'{version[1]}.md').exists(): errors.append('current task mismatch')
    if not approval or (approval[1]!='none' and (not version or version[1] not in approval[1].split())): errors.append('GPU approval mismatch')
    report=dict(passed=not errors,errors=errors,decisions=len(ids),evidence=len(evidence),
                manual_review='Semantic contradictions, evidence strength, and approval authenticity require human review.')
    if errors: raise ValueError(report)
    return report
if __name__=='__main__':
    print(json.dumps(validate(),ensure_ascii=False,indent=2))
