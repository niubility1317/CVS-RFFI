from pathlib import Path
import os, sys
worktree=Path(r'n607-project:/lora-pamf-tri-tuning/standard_ce_baselines_20261010')
project=Path('project:')
art=Path(r'project:\local_artifacts\20261125-phase1-lora-external-nativeedge384-m4-r01')
refs=project/'local_artifacts'/'rffi_dg_research_20261019'
os.environ['TORCHINDUCTOR_CACHE_DIR']=str(art/'torch_compile')
sys.path[:0]=[str(worktree),str(refs/'runtime'),str(refs/'sdg_local_runtime')]
import experiments
experiments.__path__=[str(worktree/'experiments'),str(project/'experiments')]
from experiments.pamf_lora_main.external_full8 import NATIVE_EDGE_RUN, smoke
from experiments.practical_full_2x2.compat import numerical_policy
numerical_policy()
out=art/'local_check'
out.mkdir(exist_ok=False)
smoke(dict(run_id=NATIVE_EDGE_RUN,code_commit='local-W12-smoke',run_root=str(out),
    source_root=r'project:\local_artifacts\lora_packet_pilot_20261122\full_v1\data\source',clean_cache=r'project:\local_artifacts\20261125-phase1-lora-pamf-tri-clean-nativeboundary98-local-s2026092702-r01\local-r01\clean_cache\384-all8-nativeedges',
    ibrff_model_root=str(refs/'20261019-phase1-ibrff-author-manysig-s2023-r02'/'release'/'model_source'),
    sdg_model_root=str(refs/'sdg_model_source')))
