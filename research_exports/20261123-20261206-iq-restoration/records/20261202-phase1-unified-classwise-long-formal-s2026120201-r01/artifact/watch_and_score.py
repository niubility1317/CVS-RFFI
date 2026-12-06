import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from experiments.pamf_lora_main.unified_classwise_formal import RUN, watch_local

root = Path(__file__).resolve().parent
dataset = Path('G:/SAVE/\u6570\u636e\u96c6/F_Research_20261126/FULL wisig/Radio Frequency Fingerprint LoRa Dataset With Multiple Receivers')
if (dataset/'multiple_receiver_test.zip').stat().st_size != 11737606817:
    raise ValueError('Unexpected local official LoRa test archive')
spec = json.loads((root/'registration-spec.json').read_text(encoding='utf-8'))
watch_local(Path('project:/tools/n607_ssh_config'),spec['execution']['remote_run_root'],
            root/'local-score',dataset,root/'transfer-data/target/exposure.json')
