from pathlib import Path
import json
import subprocess
import sys

root = Path(__file__).parent
repo = Path('n607-project:/lora-pamf-tri-tuning/standard_ce_baselines_20261010')
submit = root/'release/submit.json'
dataset = Path('G:/SAVE/数据集/F_Research_20261126/FULL wisig/Radio Frequency Fingerprint LoRa Dataset With Multiple Receivers')
if not submit.is_file() or not (dataset/'multiple_receiver_test.zip').is_file():
    raise FileNotFoundError('Missing submitted run or local truth-side archive')
marker = root/'scorer_process.json'
if marker.exists():
    raise FileExistsError('A scorer has already been registered for this run')
argv = [sys.executable, '-u', '-m', 'experiments.pamf_lora_main.native_iq_delivery', 'watch-score',
        '--submit', str(submit), '--ssh-config', 'project:/tools/n607_ssh_config',
        '--dataset', str(dataset), '--output', str(root/'readout')]
with (root/'scorer.log').open('x', encoding='utf-8') as stream:
    proc = subprocess.Popen(argv, cwd=repo, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
        creationflags=subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS, close_fds=True)
with marker.open('x', encoding='utf-8') as stream:
    json.dump({'pid': proc.pid, 'cwd': str(repo), 'argv': argv}, stream, ensure_ascii=False, indent=2)
    stream.write('\n')
print(proc.pid)
