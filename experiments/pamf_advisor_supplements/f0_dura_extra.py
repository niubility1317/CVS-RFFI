"""An additional independently initialized F0 DURA lineage."""
import argparse

from . import f0_dura_replicas as replica
from .channel_extra_realizations import eligible

RUN = '20261204-phase1-dura-f0-extra-s04-r01'
G_SEEDS = (2026092704,)
WORKER_MODULE = 'experiments.pamf_advisor_supplements.f0_dura_extra'


def main():
    replica.RUN = RUN
    replica.G_SEEDS = G_SEEDS
    replica.WORKER_MODULE = WORKER_MODULE
    replica.base.eligible_gpus = eligible
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['dispatch', 'smoke', 'train', 'cache', 'predict', 'score'])
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    action = replica.base.smoke if args.action == 'smoke' else getattr(replica, args.action)
    action(replica.base._read(args.config))


if __name__ == '__main__':
    main()
