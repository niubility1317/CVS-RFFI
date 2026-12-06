
from pathlib import Path
from datetime import datetime,timezone
import json,sys
cfg=json.loads(sys.stdin.readline())
report=sys.stdin.read()
root=Path(cfg['report'])
home=Path(cfg['artifact'])
evidence={'lora':('PREDICTIONS_COMPLETE','readback/screen-frozen.json','Both blind prediction matrices frozen; local scorer original archive is missing.'),
          'wisig':('ANALYZED','readback/screen-score-archived-parent.json','Independent target truth-last score includes matching historical prediction array and missed promotion.')}
date=datetime.now(timezone.utc).isoformat(timespec='seconds')
for dataset,index in cfg['ids'].items():
    folder=root/index
    (folder/'report.md').write_text(report if dataset=='lora' else '# WiSig 统一恢复器前端与实增益联合微调\n\n[双侧实测报告]('+str(root/cfg['ids']['lora']/'report.md').replace('\\','/')+')。\n',encoding='utf-8')
    status,artifact,note=evidence[dataset]
    with (folder/'events.jsonl').open('a',encoding='utf-8') as stream:
        stream.write(json.dumps(dict(at=date,status=status,note=note,row_id=None,evidence=[str(home/index/artifact)]))+'\n')
print('REPORT_AND_EVENTS_UPDATED')
