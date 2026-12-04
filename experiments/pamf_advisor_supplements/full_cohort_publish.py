"""Transfer one Git-bound archive and start the registered ordinary-user dispatcher."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

from .full_cohort import RUN
from .full_cohort_register import CONTEXT, PROJECT, PYTHON, RELEASE, ROOT

INSTALL = r'''
import hashlib,json,os,subprocess,sys,tarfile
from pathlib import Path
r=json.loads(sys.stdin.readline())
rt=r['runtime']; archive=Path(r['archive']); release=Path(rt['release_root']); root=Path(rt['run_root'])
if os.geteuid()==0 or release.exists() or root.exists():
    raise RuntimeError('ordinary account and unused release/run root required')
with archive.open('rb') as stream:
    if hashlib.file_digest(stream,'sha256').hexdigest()!=r['sha256']:
        raise RuntimeError('release archive transfer mismatch')
release.mkdir()
with tarfile.open(archive) as package:
    package.extractall(release)
(release/'runtime.json').write_text(json.dumps(rt,indent=2)+'\n',encoding='utf-8')
env=dict(os.environ,PYTHONPATH=str(release),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
subprocess.run([rt['python'],'-m','compileall','-q','experiments/pamf_advisor_supplements'],cwd=release,env=env,check=True)
with (release/'controller.log').open('x') as log:
    p=subprocess.Popen(r['command'],cwd=release,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps({'pid':p.pid,'cwd':str(release),'archive_verified':True,'compile_pass':True}))
'''


def publish(ssh_config, output):
    root = Path(__file__).resolve().parents[2]
    def git(*args):
        return subprocess.check_output(['git','-C',str(root),*args],text=True).strip()
    commit=git('rev-parse','HEAD'); branch=git('branch','--show-current')
    remote=git('ls-remote','origin','refs/heads/'+branch).split()
    if not remote or remote[0]!=commit:
        raise ValueError('current commit must match its pushed upstream')
    output.mkdir(parents=True,exist_ok=False)
    archive=output/(RUN+'-release.tar.gz')
    paths=['experiments','comparison_suite','baselines','code',f'automation_reports/CV-SincNet/{RUN}/experiment.json']
    with archive.open('xb') as target, gzip.GzipFile(fileobj=target,mode='wb',mtime=0) as zipped:
        from shutil import copyfileobj
        with subprocess.Popen(['git','-C',str(root),'archive','--format=tar',commit,'--',*paths],stdout=subprocess.PIPE) as proc:
            copyfileobj(proc.stdout,zipped)
            if proc.wait(): raise RuntimeError('git archive failed')
    with archive.open('rb') as stream:
        digest=hashlib.file_digest(stream,'sha256').hexdigest()
    rt=dict(run_id=RUN,code_commit=commit,python=PYTHON,project=PROJECT,release_root=RELEASE,run_root=ROOT,
            context=CONTEXT,allowed_gpus=[4,3,6,7,2,0,5,1],min_free_mib=9000)
    request=dict(runtime=rt,sha256=digest,archive=f'{PROJECT}/releases/{archive.name}',
        command=[PYTHON,'-u','-m','experiments.pamf_advisor_supplements.full_cohort','dispatch',
                 '--config',f'{RELEASE}/runtime.json'])
    (output/'request.json').write_text(json.dumps(request,indent=2)+'\n',encoding='utf-8')
    auth=['-F',ssh_config,'-o','BatchMode=yes','-o','ConnectTimeout=10']
    subprocess.run(['ssh',*auth,'-T','N607','test ! -e '+shlex.quote(request['archive'])],check=True,timeout=20)
    subprocess.run(['scp',*auth,str(archive),'N607:'+request['archive']],check=True,timeout=180)
    reply=subprocess.check_output(['ssh',*auth,'-T','N607','python3 -c '+shlex.quote(INSTALL)],
        input=json.dumps(request)+'\n',text=True,timeout=120)
    result=json.loads(reply)
    (output/'submit.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))


if __name__ == "__main__":
    p=argparse.ArgumentParser();p.add_argument('--ssh-config',required=True);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();publish(a.ssh_config,a.output)
