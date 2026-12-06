import sys,json
from pathlib import Path
for row in json.loads(sys.stdin.read()):
    path=Path(row['path'])
    path.mkdir(exist_ok=False, parents=True)
    (path/'preregistration.md').write_text(row['doc'],encoding='utf-8')
