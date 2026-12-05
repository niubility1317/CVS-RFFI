"""Publish a fixed core queue via the existing N607 release mechanism."""
import argparse
from pathlib import Path

from . import core_dura_completion as gd
from . import core_f_completion as f
from .heldout_star_b_publish import publish
from .recovery import PREDICT_FREE_MIB


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--kind',choices=('f','g'),required=True)
    parser.add_argument('--ssh-config',required=True)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--project',required=True)
    parser.add_argument('--python',required=True)
    args=parser.parse_args()
    module=f if args.kind=='f' else gd
    publish(args.ssh_config,args.output,args.project,args.python,
            run=module.RUN,module=module.MODULE,min_free_mib=PREDICT_FREE_MIB)
