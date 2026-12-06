
from pathlib import Path
import importlib.util,json,sys
r=json.loads(sys.stdin.read())
repo=Path('project:')
spec=importlib.util.spec_from_file_location('experiment_registry',repo/'tools/experiment_registry.py')
reg=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=reg
spec.loader.exec_module(reg)
for d,n in r['ids'].items():
    dst=Path(r['report'])/n/'report.md'
    body=r['body'] if d=='lora' else '# WiSig 双观测联合训练\n\n[两侧实测与独立评分报告]('+str(Path(r['report'])/r['ids']['lora']/'report.md').replace('\\','/')+')。\n'
    with dst.open('x',encoding='utf-8') as f:
        f.write(body)
    score=Path(r['artifact'])/n/'readback'/'screen-score.json'
    facts=json.loads(score.read_text())
    assert facts['truth_last'] and facts['promote'] is False
    reg.event(repo,n,'ANALYZED',[str(score)],'VERIFIED both blind matrices frozen and independent scored. Registered promotion criteria not met.')
print('REPORTS_AND_BOTH_ANALYZED_EVENTS_WRITTEN',flush=True)
reg.build(repo,managed_only=True)
print('REGISTRY_INDEX_REFRESHED',flush=True)
