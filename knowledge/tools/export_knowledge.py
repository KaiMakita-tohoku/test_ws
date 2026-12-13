from datetime import datetime
from zipfile import ZipFile,ZIP_DEFLATED
from validate_knowledge import K,validate
def export():
    validate()
    root=K.parent
    output=root/f"project_knowledge_{datetime.now():%Y%m%d_%H%M%S}.zip"
    with ZipFile(output,'x',ZIP_DEFLATED) as z:
        for p in [root/'AGENTS.md',*sorted(K.rglob('*'))]:
            if p.is_file() and '__pycache__' not in p.parts:
                z.write(p,p.relative_to(root))
    with ZipFile(output) as z: assert z.testzip() is None
    return output
if __name__=='__main__':
    print(export())
