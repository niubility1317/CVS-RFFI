"""Publish the adaptive PAMF classifier-seed completion."""
import argparse
from pathlib import Path

from .heldout_star_b_publish import publish
from .adaptive_three_seed import RUN, MODULE


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ssh-config', required=True); parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--project', required=True); parser.add_argument('--python', required=True)
    args = parser.parse_args()
    publish(args.ssh_config, args.output, args.project, args.python, run=RUN, module=MODULE, min_free_mib=12000)
