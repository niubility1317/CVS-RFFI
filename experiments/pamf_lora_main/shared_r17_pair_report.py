"""Report independent scores for a LoRa / source-selected R17 WiSig pair."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path

from experiments.pamf_lora_main import shared_extended_report as previous
from experiments.pamf_lora_main import shared_r17_pair_formal as formal


@contextmanager
def scope(variant):
    source = formal.VARIANTS[variant]['candidate']
    old = previous.RUN, previous.SEED, previous.STEPS, previous.BATCH
    try:
        previous.RUN, previous.SEED, previous.STEPS, previous.BATCH = source.RUN, source.SEED, source.STEPS, source.BATCH
        yield
    finally:
        previous.RUN, previous.SEED, previous.STEPS, previous.BATCH = old


def render(scores, proofs, output, *, variant, latencies=None):
    if set(proofs) != {'lora', 'wisig'}:
        raise ValueError('Both source training proofs required')
    config = formal.VARIANTS[variant]
    for dataset, proof in proofs.items():
        teacher = 'LoRa native real gain' if dataset == 'lora' else 'WiSig source-selected R17'
        if proof.get('architecture') != config['model'].__name__ or proof.get('restoration_teacher') != teacher:
            raise ValueError(f'Wrong {dataset} model or source-qualified teacher')
    detail = ('LoRa 和 WiSig 从随机初始化独立训练相同结构。LoRa 使用原生实增益教师；'
              'WiSig 使用目标访问前由源验证规则选择的 R17 波形教师，'
              'DURA v1 仅作为冻结评测对照。原使用 DURA v1 教师的 WiSig 行因来源资格未核实而保留但不用于本版。')
    if variant == 'innovation':
        detail += ('逐频实增益作用于相位对齐的接收与展开恢复差值，直流修正为零；'
                   'LoRa 为 8 个 1024 点块，WiSig 为 1 个 256 点块。')
    with scope(variant):
        previous.render(scores, proofs, output, latencies=latencies, method_detail=detail,
                        weight_runs={'lora': config['candidate'].RUN, 'wisig': config['wisig']})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=tuple(formal.VARIANTS), required=True)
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
           {'lora': read(args.lora_fit), 'wisig': read(args.wisig_fit)}, args.output,
           variant=args.variant, latencies=measured)
