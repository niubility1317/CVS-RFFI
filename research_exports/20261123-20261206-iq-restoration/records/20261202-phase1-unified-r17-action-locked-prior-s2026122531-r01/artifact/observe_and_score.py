from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import subprocess
import sys
from time import sleep


root = Path(__file__).resolve().parent
artifacts = root.parent
argv = ['-F','project:/tools/n607_ssh_config','-o','BatchMode=yes','-o','ConnectTimeout=8']
flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
short_run = {'lora':'20261202-phase1-lora-r17-prior-formal-s2026120581-r01',
             'wisig':'20261202-phase1-wisig-r17-prior-formal-s2026120589-r01'}


joint_run = '20261202-phase1-unified-r17-joint-observation-action-s2026122501-r01'

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


spec = read(root/'registration-spec.json')
release = read(root/'release/submit.json')
expected = spec['execution']['launch_command'].split()
python, _, _, module, _, runtime = expected
remote = PurePosixPath(release['run_root'])
cwd = str(PurePosixPath(runtime).parent)

brief_code = """
import json
from pathlib import Path
location = Path(ROOT) / 'state.json'
print(location.read_text() if location.is_file() else '{}')
""".replace('ROOT', repr(str(remote)))

monitor_code = r"""
import json
from pathlib import Path
import subprocess

root, args = Path(ROOT), ARGV
state = root / 'state.json'
state = json.loads(state.read_text()) if state.is_file() else {}

def protocol(pid,command,gpu=None):
    p = Path('/proc') / str(pid)
    try:
        env = (p/'environ').read_bytes().split(b'\0')
        cmd = (p/'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
        same = cmd == command and (p/'cwd').readlink() == Path(args[-1]).parent
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return dict(pid=pid, alive=False, command_and_cwd=False, cuda=False)
    return dict(pid=pid,alive=True,command_and_cwd=same,
                cuda=gpu is None or f'CUDA_VISIBLE_DEVICES={gpu}'.encode() in env)

def smi(kind,fields):
    out=subprocess.check_output(['nvidia-smi','--query-'+kind+'='+fields,'--format=csv,noheader,nounits'],text=True)
    return [line.split(', ') for line in out.splitlines() if ', ' in line]

gpus = {uuid:int(slot) for slot,uuid in smi('gpu','index,uuid')}
contexts={(gpus[uuid],int(pid)) for uuid,pid in smi('compute-apps','gpu_uuid,pid') if uuid in gpus}
workers={}
for side,w in state.get('workers',{}).items():
    p,g=w['pid'],w['gpu']
    workers[side]=dict(protocol(p,[*args[:-2],'worker',args[-1],side,str(g)],g),gpu=g,bound=(g,p) in contexts)
logs={}
for side in ('lora','wisig'):
    p=root/(side+'.log')
    a=p.read_text(errors='replace').splitlines() if p.is_file() else []
    logs[side]=dict(bytes=p.stat().st_size if p.is_file() else 0,
        scenes=sum(s.startswith('OBSERVATION_INCREMENT_VIEW') for s in a),
        smoke=any('OBSERVATION_INCREMENT_REAL_SOURCE_SMOKE_PASS' in s for s in a),tail=a[-4:])
print(json.dumps(dict(state=state,controller=protocol(DISPATCHER,args),workers=workers,logs=logs)))
""".replace('ROOT',repr(str(remote))).replace('ARGV',repr(expected)).replace('DISPATCHER',str(release['pid']))


def remote_json(code):
    result=subprocess.run(['ssh',*argv,'-T','N607',shlex.join([python,'-'])],input=code,encoding='utf-8',
                          text=True,capture_output=True,check=True,timeout=35,creationflags=flags)
    return json.loads(result.stdout)


def inspect():
    result=remote_json(monitor_code)
    result['checked_at']=datetime.now(timezone.utc).isoformat()
    target=root/'last-monitor.json'
    former=read(target) if target.exists() else {}
    grows={d:v['bytes']>former.get('logs',{}).get(d,{}).get('bytes',0) for d,v in result['logs'].items()}
    proof=root/'launch-verified.json'
    checks=[d for d,v in result['workers'].items() if v['command_and_cwd'] and v['cuda'] and v['bound'] and grows[d]]
    if checks and result['controller']['command_and_cwd'] and not proof.exists():
        with proof.open('x',encoding='utf-8') as stream:
            json.dump(dict(result,verification='VERIFIED',matched_workers=checks),stream,indent=2)
    target.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    return result


def score():
    flag=remote_json(brief_code)
    if (flag.get('run_id'),flag.get('status'),flag.get('target_truth_read')) != (spec['run_id'],'PREDICTIONS_FROZEN',False):
        raise ValueError('Both current blind screening matrices must close first')
    dest=root/'readback'
    dest.mkdir(exist_ok=False)
    output=root/'score'
    for side in short_run:
        (output/side).mkdir(parents=True, exist_ok=False)

    def lora():
        dataset=Path('G:/SAVE/\u6570\u636e\u96c6/F_Research_20261126/FULL wisig/Radio Frequency Fingerprint LoRa Dataset With Multiple Receivers')
        if (dataset/'multiple_receiver_test.zip').stat().st_size!=11737606817:
            raise ValueError('Wrong official LoRa archive')
        subprocess.run(['scp','-r',*argv,*[f'N607:{remote/x}' for x in ('lora','wisig','state.json')],str(dest)],
                       check=True,timeout=180,creationflags=flags)
        result=output/'lora/scores.json'
        cmd=[sys.executable,'-u','-m',module,'score','--dataset','lora','--screen',str(dest/'lora'),
             '--other-screen',str(dest/'wisig'),'--short',str(artifacts/short_run['lora']/'readback'),
             '--previous',str(artifacts/joint_run/'readback/lora'),'--output',str(result),'--dataset-root',str(dataset),
             '--control-root',str(artifacts/'20261129-phase1-phasegain-formal-r01/controls/lora-r69'),
             '--historical-root',str(artifacts/'20261128-phase1-lora-raw8192-frequency-quadrature-s2026113037-r01/formal/predictions')]
        subprocess.run(cmd,cwd=spec['code']['checkout'],env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1'),
                       check=True,timeout=220,creationflags=flags)
        return result

    def wisig():
        runs=remote.parent
        result=output/'wisig/scores.json'
        far=remote/'scores/wisig.json'
        cmd=['env','CUDA_VISIBLE_DEVICES=','OPENBLAS_NUM_THREADS=1',python,'-u','-m',module,'score',
             '--dataset','wisig','--screen',str(remote/'wisig'),'--other-screen',str(remote/'lora'),
             '--short',str(runs/short_run['wisig']),
             '--previous',str(runs/joint_run/'wisig'),'--output',str(far),'--project',str(runs.parent)]
        subprocess.run(['ssh',*argv,'N607','cd '+shlex.quote(cwd)+' && '+shlex.join(cmd)],check=True,
                       timeout=220,creationflags=flags)
        subprocess.run(['scp',*argv,f'N607:{far}',str(result)],check=True,timeout=90,creationflags=flags)
        return result

    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks = {'lora':pool.submit(lora),'wisig':pool.submit(wisig)}
        finished={side:task.result() for side,task in tasks.items()}
    checks={}
    for d,path in finished.items():
        value=read(path)
        if (value['status'],value['run_id'],value['truth_last'],value['count']) != (
                'TARGET_SCREEN_SCORED',spec['run_id'],True,{'lora':800,'wisig':1200}[d]):
            raise ValueError('Incomplete or wrong independent score')
        checks[d]=dict(path=str(path),promote=value['promote'])
    with (output/'complete.json').open('x',encoding='utf-8') as stream:
        json.dump(dict(run_id=spec['run_id'],status='ANALYZED',truth_last=True,checks=checks),stream,indent=2)
    print(json.dumps(checks),flush=True)


def watch():
    while True:
        try:
            status=remote_json(brief_code).get('status')
        except (subprocess.SubprocessError,json.JSONDecodeError) as error:
            print(f'Retrying read-only progress after {type(error).__name__}',flush=True)
            sleep(20)
            continue
        if status=='PREDICTIONS_FROZEN':
            inspect()
            score()
            return
        if status=='FAILED':
            raise RuntimeError('The authoritatively identified remote run failed; preserved results.')
        sleep(20)


if __name__=='__main__':
    if sys.argv[1]=='watch':
        watch()
    elif sys.argv[1]=='observe':
        print(json.dumps(inspect()),flush=True)
    else:
        raise ValueError('Choose observe or watch')
