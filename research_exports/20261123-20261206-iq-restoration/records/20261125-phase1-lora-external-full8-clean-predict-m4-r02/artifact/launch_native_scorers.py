import json
import os
import subprocess
import sys
from pathlib import Path

plan=json.loads(Path(sys.argv[1]).read_text(encoding='utf8'))
env=dict(os.environ)
env['PATH']=r'C:/Program Files/Git/usr/bin'+os.pathsep+env['PATH']
for job in plan['jobs']:
    home=Path(job['home'])
    output=home/'readout'
    if output.exists():
        raise FileExistsError(output)
    command=[sys.executable,'-u','-m',job['module'],'score',
             '--submit',str(home/'release/submit.json'),
             '--ssh-config','project:/tools/n607_ssh_config',
             '--dataset',plan['dataset'],'--output',str(output)]
    with (home/'scorer-native.stdout.log').open('xb') as out, (home/'scorer-native.stderr.log').open('xb') as err:
        p=subprocess.Popen(command,cwd=plan['checkout'],env=env,stdin=subprocess.DEVNULL,
                           stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
    (home/'scorer-native.pid').write_text(str(p.pid),encoding='ascii')
    print(job['name'],p.pid,flush=True)
