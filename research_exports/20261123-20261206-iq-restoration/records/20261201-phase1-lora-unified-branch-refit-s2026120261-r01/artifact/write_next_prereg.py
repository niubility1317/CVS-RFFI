
from pathlib import Path
import json,sys
base,art=map(Path,sys.argv[1:3])
for row in json.loads(sys.stdin.read()):
    report=base/row['id']
    report.mkdir(parents=True,exist_ok=False)
    (art/row['id']).mkdir(parents=True,exist_ok=False)
    (report/'preregistration.md').write_text(row['doc'],encoding='utf-8')
