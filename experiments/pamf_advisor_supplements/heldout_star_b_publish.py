"""Transfer and launch the committed held-out three-seed comparison."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

from .heldout_star_b import RUN, MODULE
from .full_cohort_publish import INSTALL as BASE_INSTALL


def publish(ssh_config, output, project, python, *, run=RUN, module=MODULE, min_free_mib=10000):
    repo = Path(__file__).resolve().parents[2]
    def git(*args):
        return subprocess.check_output(['git', '-C', str(repo), *args], text=True).strip()
    commit, branch = git('rev-parse', 'HEAD'), git('branch', '--show-current')
    remote = git('ls-remote', 'origin', 'refs/heads/' + branch).split()
    if not remote or remote[0] != commit:
        raise ValueError('Release commit differs from upstream')
    output.mkdir(parents=True, exist_ok=False)
    archive = output / (run + '-release.tar.gz')
    with archive.open('xb') as target, gzip.GzipFile(fileobj=target, mode='wb', mtime=0) as zipped:
        from shutil import copyfileobj
        with subprocess.Popen(['git', '-C', str(repo), 'archive', '--format=tar', commit, '--',
                               'experiments', 'comparison_suite', 'baselines', 'code'], stdout=subprocess.PIPE) as proc:
            copyfileobj(proc.stdout, zipped)
            if proc.wait():
                raise RuntimeError('Git archive failed')
    with archive.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    release, root = f'{project}/releases/{run}-release', f'{project}/runs/{run}'
    runtime = dict(run_id=run, code_commit=commit, python=python, project=project,
        release_root=release, run_root=root,
        context=f'{project}/releases/20261027-phase1-pamf-paper-completion-m119-r03-release/context.json',
        allowed_gpus=[5, 1, 3, 7, 6, 2, 0, 4], min_free_mib=min_free_mib)
    request = dict(runtime=runtime, sha256=digest, archive=f'{project}/releases/{archive.name}',
        command=[python, '-u', '-m', module, 'dispatch', '--config', f'{release}/runtime.json'])
    (output / 'request.json').write_text(json.dumps(request, indent=2) + '\n', encoding='utf-8')
    auth = ['-F', ssh_config, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10']
    subprocess.run(['ssh', *auth, '-T', 'N607', 'test ! -e ' + shlex.quote(request['archive'])], check=True, timeout=20)
    subprocess.run(['scp', *auth, str(archive), 'N607:' + request['archive']], check=True, timeout=180)
    install = BASE_INSTALL.replace("'experiments/pamf_advisor_supplements'",
        "'experiments/pamf_advisor_supplements','experiments/star_pamf_practical'")
    reply = subprocess.check_output(['ssh', *auth, '-T', 'N607', 'python3 -c ' + shlex.quote(install)],
        input=json.dumps(request) + '\n', text=True, timeout=120)
    result = json.loads(reply)
    (output / 'submit.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ssh-config', required=True)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--project', required=True)
    parser.add_argument('--python', required=True)
    args = parser.parse_args()
    publish(args.ssh_config, args.output, args.project, args.python)
