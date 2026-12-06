
from pathlib import Path
import json,sys
data=json.loads(sys.stdin.read())
dst=Path(data['report_path'])
body=data['body'].encode('utf-8')
tmp=dst.with_name('report-recovered.tmp')
with tmp.open('xb') as stream:
    stream.write(body)
tmp.replace(dst)
assert dst.read_text(encoding='utf-8')==data['body']
