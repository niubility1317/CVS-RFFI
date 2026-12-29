"""Use the published proposer measurements without modifying its candidate ranking."""
import sys
from . import aligned_component_agreement as pipeline,component_peak_verifier as core

SPACE="aligned-component-peak-v1"
COLUMNS=pipeline.BASIC+tuple("locked_cpeak_"+k for k in core.RULES)+core.RAW
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_cpeak_common"


if __name__=="__main__":
    pipeline.run(*sys.argv[1:],algorithm=core,verifier="aligned_component_peak",arms=ARMS,space=SPACE)
