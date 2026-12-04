"""Two additional fixed channel seeds under a three-process per GPU limit."""
import argparse

from . import channel_realizations as channel

RUN = '20261204-phase1-dura-channel-extra-m2-r01'
SEEDS = (2026120404, 2026120405)
WORKER_MODULE = 'experiments.pamf_advisor_supplements.channel_extra_realizations'


def eligible(gpus, processes, active, choices, min_free):
    permitted = []
    for index, uuid, free in gpus:
        occupied = {pid for process_uuid, pid in processes if process_uuid == uuid}
        if index in choices and index not in active and free >= min_free and len(occupied) < 3:
            permitted.append(index)
    return [index for index in choices if index in permitted]


def main():
    channel.RUN = RUN
    channel.SEEDS = SEEDS
    channel.WORKER_MODULE = WORKER_MODULE
    channel.base.eligible_gpus = eligible
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['dispatch', 'smoke', 'predict', 'score'])
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    getattr(channel, args.action)(channel.base._read(args.config))


if __name__ == '__main__':
    main()
