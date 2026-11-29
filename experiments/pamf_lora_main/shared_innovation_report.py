"""Report the independently scored shared real-innovation candidate."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path

from experiments.pamf_lora_main import shared_extended_report as previous
from experiments.pamf_lora_main import shared_innovation_train as candidate
from experiments.pamf_lora_main.shared_innovation_model import SharedInnovationDura


@contextmanager
def scope():
    old = previous.RUN, previous.SEED, previous.STEPS, previous.BATCH
    try:
        previous.RUN, previous.SEED, previous.STEPS, previous.BATCH = candidate.RUN, candidate.SEED, candidate.STEPS, candidate.BATCH
        yield
    finally:
        previous.RUN, previous.SEED, previous.STEPS, previous.BATCH = old


def render(scores, proofs, output, *, latencies=None):
    if any(proof.get('architecture') != SharedInnovationDura.__name__ for proof in proofs.values()):
        raise ValueError('Expected shared real-innovation source proofs')
    detail = ('实增益作用于相位对齐后接收与展开恢复的逐频差值，增益有界且直流修正为零；'
              'LoRa 采用 8 个 1024 点块，WiSig 采用 1 个 256 点块，同一网络跨块共享功率特征。')
    with scope():
        previous.render(scores, proofs, output, latencies=latencies, method_detail=detail)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('lora', 'wisig', 'lora-fit', 'wisig-fit', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--lora-latency', type=Path)
    parser.add_argument('--wisig-latency', type=Path)
    args = parser.parse_args()
    read = lambda path: json.loads(path.read_text(encoding='utf-8'))
    if (args.lora_latency is None) != (args.wisig_latency is None):
        parser.error('Provide both latency measurements or neither')
    measured = None if args.lora_latency is None else {'lora': read(args.lora_latency), 'wisig': read(args.wisig_latency)}
    render({'lora': read(args.lora), 'wisig': read(args.wisig)},
           {'lora': read(args.lora_fit), 'wisig': read(args.wisig_fit)}, args.output, latencies=measured)
