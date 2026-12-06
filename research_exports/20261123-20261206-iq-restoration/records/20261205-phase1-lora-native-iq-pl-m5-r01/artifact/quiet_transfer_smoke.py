import sys
sys.path.insert(0, 'n607-project:/lora-pamf-tri-tuning/standard_ce_baselines_20261010')
from pathlib import Path, PurePosixPath
from experiments.pamf_lora_main.ra_author_pl_delivery import _ssh_program, receive_row, frozen_row
root=PurePosixPath('n607-project:/runs/20261205-phase1-lora-native-iq-pl-m5-r01')
out=Path('project:/local_artifacts/20261205-phase1-lora-native-iq-pl-m5-r01/quiet_transfer_smoke')
connection=[_ssh_program(),'-F','project:/tools/n607_ssh_config','-T','-o','BatchMode=yes','-o','ConnectTimeout=10','N607']
row=receive_row(connection,root,out,'riei-2026092702')
pred=frozen_row(row,2026092702,'riei')
print('NO_WINDOW_PREDICTION_READ_PASS',len(pred))
