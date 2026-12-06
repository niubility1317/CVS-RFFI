import subprocess
import sys
from pathlib import Path

root = Path(__file__).absolute().parent
subprocess.run([sys.executable, '-X', 'utf8', '-u', '-m', 'experiments.pamf_lora_main.w24_peer_formal_collect',
                '--submit', str(root/'release'/'submit.json'),
                '--dataset', 'G:/SAVE/数据集/F_Research_20261126/FULL wisig/Radio Frequency Fingerprint LoRa Dataset With Multiple Receivers',
                '--output', str(root/'formal-independent'), '--ssh-config', 'project:/tools/n607_ssh_config'], check=True)


