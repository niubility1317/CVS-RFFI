import json
import os
from pathlib import Path
import sys
release = 'n607-project:/releases/20261128-phase1-lora-wisig-gain-dura-stages-s2026113067-r01-release'
os.chdir(release)
sys.path.insert(0, release)
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from experiments.pamf_lora_main import gain_dura_screen as screen
rt = screen.read(Path(release)/'runtime.json')

def subset(predictions, labels):
    counts = (predictions[:, :, :24] == labels[:24]).sum(-1)
    return {name:dict(zip(screen.STAGE_MODES,values.tolist(),strict=True))
            for name,values in zip(screen.SCREEN_VIEWS,counts,strict=True)}

def write(path, evidence):
    assert path.name == 'scores.json' and evidence['truth_last'] and evidence['target_reads'] == 0
    print(json.dumps(evidence['results'],indent=2))

screen.score_stage_panel = subset
screen.write = write
screen.independent_score(rt)
