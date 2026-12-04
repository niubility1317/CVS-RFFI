"""Publish the registered F0 replica run using the common N607 installer."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

from .f0_dura_replicas import RUN
from .f0_dura_replicas_register import PROJECT,PYTHON,RELEASE,ROOT,CONTEXT
from .full_cohort_publish import INSTALL

WORKER_MODULE='experiments.pamf_advisor_supplements.f0_dura_replicas'
ALLOWED_GPUS=[3,6,4,7,2,0,5,1]
MIN_FREE_MIB=12000


def publish(ssh_config,output):
    root=Path(__file__).resolve().parents[2]
    def git(*args):return subprocess.check_output(['git','-C',str(root),*args],text=True).strip()
    commit=git('rev-parse','HEAD');branch=git('branch','--show-current')
    remote=git('ls-remote','origin','refs/heads/'+branch).split()
    if not remote or remote[0]!=commit:raise ValueError('release commit differs from upstream')
    output.mkdir(parents=True,exist_ok=False);archive=output/(RUN+'-release.tar.gz')
    paths=['experiments','comparison_suite','baselines','code',f'automation_reports/CV-SincNet/{RUN}/experiment.json']
    with archive.open('xb') as target,gzip.GzipFile(fileobj=target,mode='wb',mtime=0) as compressed:
        from shutil import copyfileobj
        with subprocess.Popen(['git','-C',str(root),'archive','--format=tar',commit,'--',*paths],stdout=subprocess.PIPE) as proc:
            copyfileobj(proc.stdout,compressed)
            if proc.wait():raise RuntimeError('git archive failed')
    with archive.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
    rt=dict(run_id=RUN,code_commit=commit,python=PYTHON,project=PROJECT,release_root=RELEASE,run_root=ROOT,
            context=CONTEXT,allowed_gpus=ALLOWED_GPUS,min_free_mib=MIN_FREE_MIB)
    request=dict(runtime=rt,sha256=digest,archive=f'{PROJECT}/releases/{archive.name}',
        command=[PYTHON,'-u','-m',WORKER_MODULE,'dispatch','--config',f'{RELEASE}/runtime.json'])
    (output/'request.json').write_text(json.dumps(request,indent=2)+'\n',encoding='utf-8')
    auth=['-F',ssh_config,'-o','BatchMode=yes','-o','ConnectTimeout=10']
    subprocess.run(['ssh',*auth,'-T','N607','test ! -e '+shlex.quote(request['archive'])],check=True,timeout=20)
    subprocess.run(['scp',*auth,str(archive),'N607:'+request['archive']],check=True,timeout=180)
    reply=subprocess.check_output(['ssh',*auth,'-T','N607','python3 -c '+shlex.quote(INSTALL)],
        input=json.dumps(request)+'\n',text=True,timeout=120)
    result=json.loads(reply);(output/'submit.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--ssh-config',required=True);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();publish(a.ssh_config,a.output)
