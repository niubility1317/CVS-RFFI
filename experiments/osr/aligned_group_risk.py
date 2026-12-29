"""Use the published proposer measurements without modifying its candidate ranking."""
import sys
from . import aligned_component_agreement as pipeline,group_risk_verifier as core

SPACE="aligned-group-risk-v1"
COLUMNS=pipeline.BASIC+tuple("locked_grisk_"+k for k in core.RULES)+core.RAW
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_grisk_group"


if __name__=="__main__":
    pipeline.run(*sys.argv[1:],algorithm=core,verifier="aligned_group_risk",arms=ARMS,space=SPACE)
