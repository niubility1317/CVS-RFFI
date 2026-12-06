from pathlib import Path
import json, subprocess
root=Path('project:/local_artifacts')
names=['20261205-phase1-lora-native-iq-pl-m5-r01','20261205-phase1-lora-sdg8192-b32-pl-s2026092702-r02','20261205-phase1-lora-sdg8192-balanced-pl-s2026092702-r03','20261205-phase1-lora-star-b-warm40-pl-s2026092702-r04']
for name in names:
    d=root/name
    if not (d/'scorer_process.json').is_file() or (d/'scorer_no_window_process.json').exists():
        raise RuntimeError('Missing original or duplicate replacement: '+name)
    pred=d/'readout/predictions'
    if pred.exists():
        for row in pred.iterdir():
            if row.is_dir() and not (row/'complete.json').is_file():
                raise RuntimeError('Incomplete previously retrieved prediction: '+str(row))
for name in names:
    d=root/name
    original=json.loads((d/'scorer_process.json').read_text(encoding='utf8'))
    with (d/'scorer.log').open('a',encoding='utf8') as log:
        log.write('NO_WINDOW_SCORER_RESUMED\n'); log.flush()
        child=subprocess.Popen(original['argv'],cwd=original['cwd'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW,close_fds=True)
    record={'pid':child.pid,'previous_pid':original['pid'],'cwd':original['cwd'],'argv':original['argv'],'creationflags':'CREATE_NO_WINDOW','ssh':'Git OpenSSH with CREATE_NO_WINDOW','commit':'5bbd86c500885102b22413a6deb15a9d47c95dff'}
    with (d/'scorer_no_window_process.json').open('x',encoding='utf8') as f:
        json.dump(record,f,ensure_ascii=False,indent=2);f.write('\n')
    print(name,child.pid,flush=True)
