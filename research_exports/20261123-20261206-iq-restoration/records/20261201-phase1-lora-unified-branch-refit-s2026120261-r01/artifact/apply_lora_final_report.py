
import json,sys
from pathlib import Path
p=json.loads(sys.stdin.readline())
intro=sys.stdin.readline().strip()
section=sys.stdin.read()
name=p['ids']['lora']
dst=Path(p['report'])/name/'report.md'
old=dst.read_text(encoding='utf-8')
body=old.split('## LoRa rtl_5 预测与真值恢复',1)[0]
lines=body.splitlines()
lines[2]=intro
dst.write_text('\n'.join(lines).rstrip()+'\n\n'+section,encoding='utf-8')
