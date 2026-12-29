"""Use the published proposer measurements without modifying its candidate ranking."""
import sys
from . import aligned_component_agreement as pipeline,delayed_group_verifier as core

SPACE="aligned-delayed-group-v1"
COLUMNS=pipeline.BASIC+tuple("locked_dgroup_"+k for k in core.RULES)+core.RAW
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_dgroup_delayed"


if __name__=="__main__":
    pipeline.run(*sys.argv[1:],algorithm=core,verifier="aligned_delayed_group",arms=ARMS,space=SPACE)
