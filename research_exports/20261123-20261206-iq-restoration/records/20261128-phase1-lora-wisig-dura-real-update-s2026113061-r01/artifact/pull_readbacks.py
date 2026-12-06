import subprocess
import sys
from pathlib import Path


def pull(remote, local, files):
    if not files:
        return
    local.mkdir(exist_ok=True, parents=True)
    subprocess.run(['scp', '-F', 'project:/tools/n607_ssh_config', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8',
                    *(f'N607:{remote}/{path}' for path in files), str(local)], check=True)


def reference():
    remote = 'n607-project:/runs/20261128-phase1-lora-dura-stage2-reference-s2026113057-r02'
    local = Path('project:/local_artifacts/20261128-phase1-lora-dura-stage2-reference-s2026113057-r02') / 'readback'
    pull(remote, local, ['state.json', 'timing.json', 'smoke.json', 'complete.json', 'predictions.npz',
                         'scores.json', 'predict.log', 'score.log'])


def fusion():
    remote = 'n607-project:/runs/20261128-phase1-lora-wisig-dura-real-update-s2026113061-r02'
    local = Path('project:/local_artifacts/20261128-phase1-lora-wisig-dura-real-update-s2026113061-r02') / 'readback'
    pull(remote, local, ['state.json', 'scores.json', 'lora.log', 'score.log'])
    pull(remote + '/lora', local / 'lora', ['complete.json', 'smoke.json', 'timing.json', 'predictions.npz'])
    pull(remote + '/wisig', local / 'wisig', ['complete.json', 'frozen-smoke.json', 'timing.json', 'predictions.npz'])


if __name__ == '__main__':
    {'reference': reference, 'fusion': fusion}[sys.argv[1]]()
