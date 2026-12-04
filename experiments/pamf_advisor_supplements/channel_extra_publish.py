"""Publish the independently registered extra channel seeds."""
import argparse
from pathlib import Path

from .channel_extra_realizations import RUN, WORKER_MODULE
from . import channel_realizations_publish as original


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ssh-config', required=True)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    original.RUN = RUN
    original.ROOT = f'{original.PROJECT}/runs/{RUN}'
    original.RELEASE = f'{original.PROJECT}/releases/{RUN}-release'
    original.WORKER_MODULE = WORKER_MODULE
    original.publish(args.ssh_config, args.output)
