"""Use the published proposer measurements without modifying its candidate ranking."""
import sys
from . import aligned_component_agreement as pipeline,group_transport_verifier as core

SPACE="aligned-group-transport-v1"
COLUMNS=pipeline.BASIC+tuple("locked_gscale_"+k for k in core.RULES)+core.RAW
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_gscale_scaled"


if __name__=="__main__":
    pipeline.run(*sys.argv[1:],algorithm=core,verifier="aligned_group_transport",arms=ARMS,space=SPACE)
