from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import subprocess
import sys

root=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.cwd()))
from experiments.pamf_lora_main.unified_band_crossvalidation import MODULE, RUN, PANEL
from experiments.pamf_lora_main.shared_gain_subspace import COMPLETE

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))
spec=read(root/'registration-spec.json')
look=read(root/'last-monitor.json')
if look['status']!=COMPLETE or set(look['frozen'])!={'lora','wisig'}:
    raise ValueError('Both registered blind predictions must be independently verified as frozen')
remote=PurePosixPath(spec['execution']['remote_run_root'])
scoring_remote=remote.parent/RUN.replace('-crossvalidation-s','-crossvalidation-score-s')/'wisig'
python,_,_,_,_,runtime=spec['execution']['launch_command'].split()
connection=['-F','project:/tools/n607_ssh_config','-o','BatchMode=yes','-o','ConnectTimeout=10']
flags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0
shellenv=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
destination=root/'frozen'

def lora():
    dataset=Path('G:/SAVE/\u6570\u636e\u96c6/F_Research_20261126/FULL wisig/Radio Frequency Fingerprint LoRa Dataset With Multiple Receivers')
    if (dataset/'multiple_receiver_test.zip').stat().st_size!=11737606817:
        raise ValueError('Wrong official LoRa truth archive')
    subprocess.run(['scp',*connection,'-r',f'N607:{remote}',str(destination)],check=True,
                   timeout=240,creationflags=flags)
    subprocess.run([sys.executable,'-u','-m',MODULE,'score','--root',str(destination),'--dataset','lora',
                    '--reference',str(dataset),'--output',str(root/'score/lora')],check=True,
                    env=shellenv,timeout=300,creationflags=flags)
    return root/'score/lora/scores.json'

def wisig():
    output=root/'score/wisig'
    args=[python,'-u','-m',MODULE,'score','--root',str(remote),'--dataset','wisig','--reference',
          str(remote.parent.parent),'--output',str(scoring_remote)]
    command='cd '+shlex.quote(str(PurePosixPath(runtime).parent))+' && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 '+shlex.join(args)
    subprocess.run(['ssh',*connection,'N607',command],check=True,timeout=120,creationflags=flags)
    output.mkdir(parents=True,exist_ok=False)
    subprocess.run(['scp',*connection,f'N607:{scoring_remote}/scores.json',str(output/'scores.json')],
                   check=True,timeout=120,creationflags=flags)
    return output/'scores.json'

with ThreadPoolExecutor(max_workers=2) as workers:
    rows = dict(lora=workers.submit(lora),wisig=workers.submit(wisig))
    completed={ds:task.result() for ds,task in rows.items()}
for ds,path in completed.items():
    v=read(path)
    if v.get('status')!='ANALYZED' or v.get('truth_last') is not True or v.get('run_id')!=RUN or v.get('count')!=600:
        raise ValueError(f'Incomplete independent score: {ds}')
    print(json.dumps(dict(dataset=ds,correct={name:cell['correct'] for name,cell in v['views'].items()},
                          promotion=v['promotion'])))
