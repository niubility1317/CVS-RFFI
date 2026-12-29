"""Use the published proposer measurements without modifying its candidate ranking."""
import sys
from . import aligned_component_agreement as pipeline,component_tail_verifier as core

SPACE="aligned-component-tail-v1"
COLUMNS=pipeline.BASIC+tuple("locked_etail_"+k for k in core.RULES)+core.RAW
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_etail_student"


if __name__=="__main__":
    pipeline.run(*sys.argv[1:],algorithm=core,verifier="aligned_component_tail",arms=ARMS,space=SPACE)
