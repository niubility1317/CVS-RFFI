"""Publish the adaptive recovery queue through the existing N607 installer."""
import argparse
from pathlib import Path

from .adaptive_recovery import MODULE, RUN
from .heldout_star_b_publish import publish
from .recovery import PREDICT_FREE_MIB


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ssh-config', required=True)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--project', required=True)
    parser.add_argument('--python', required=True)
    args = parser.parse_args()
    publish(args.ssh_config, args.output, args.project, args.python,
            run=RUN, module=MODULE, min_free_mib=PREDICT_FREE_MIB)
