from pathlib import Path
import os
import sys
worktree = Path(r'n607-project:/lora-pamf-tri-tuning/standard_ce_baselines_20261010')
project = Path('project:')
artifact = Path(r'project:/local_artifacts/20261125-phase1-lora-external-full8-m4-r01')
refs = project/'local_artifacts'/'rffi_dg_research_20261019'
os.environ['TORCHINDUCTOR_CACHE_DIR'] = str(artifact/'torch_compile')
sys.path[:0] = [str(worktree), str(refs/'runtime'), str(refs/'sdg_local_runtime')]
import experiments
experiments.__path__ = [str(worktree/'experiments'), str(project/'experiments')]
from experiments.pamf_lora_main.external_full8 import RUN, smoke
from experiments.practical_full_2x2.compat import numerical_policy
numerical_policy()
root = artifact/'local_check'
root.mkdir(exist_ok=False)
smoke(dict(run_id=RUN, code_commit='local-no-target-source-smoke', run_root=str(root),
    source_root=str(project/'local_artifacts'/'lora_packet_pilot_20261122'/'full_v1'/'data'/'source'),
    clean_cache=str(project/'local_artifacts'/'20261125-phase1-lora-pamf-tri-clean-full8-m2-r01'/
        'local-r01'/'clean_cache'/'384-all8'),
    ibrff_model_root=str(refs/'20261019-phase1-ibrff-author-manysig-s2023-r02'/'release'/'model_source'),
    sdg_model_root=str(refs/'sdg_model_source')))
