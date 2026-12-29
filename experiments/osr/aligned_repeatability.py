"""Compare gallery membership with and without the proposed group."""
import sys
from . import aligned_anchors as paired,repeatability_verifier as core
from .aligned_anchors import INPUT,current,historical,parent

SPACE="aligned-repeatability-paired-v1"
ARMS=core.ARMS+tuple("dura_"+k for k in core.ARMS)
PRIMARY=core.PRIMARY


def load(file,ref):
    return paired.load(file,ref,core.Bank)


def verify(bank,ref,feature,fields,name,*,space,arm=PRIMARY):
    return paired.verify(bank,ref,feature,fields,name,space=space,arm=arm)


if __name__=="__main__":
    paired.run(*sys.argv[1:],method=core,verifier="aligned_repeatability",space=SPACE)
