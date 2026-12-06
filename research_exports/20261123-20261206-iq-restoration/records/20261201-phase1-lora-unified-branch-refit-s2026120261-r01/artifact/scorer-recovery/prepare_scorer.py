"""Rebuild a scorer-only RTL-5 archive from the matching original capture."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import h5py
import numpy as np

sys.path.insert(0, str(Path.cwd()))
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main.data import TARGET, label_ids, packet_indices, recording
from experiments.pamf_lora_main.full_packet_data import LIMIT, iq_rows
from experiments.pamf_lora_main.full_packet_views import native, target_contract

ROOT = Path(__file__).resolve().parent
RECEIVER = 'rtl_5'
MEMBER = f'{RECEIVER}_test.h5'


@contextmanager
def original_capture(path):
    if path.suffix.lower()=='.zip':
        with ZipFile(path) as source, recording(source, MEMBER, ROOT) as capture:
            yield capture
    else:
        with h5py.File(path,'r') as capture:
            yield capture


def prepare(original):
    source = ROOT/'blind-reference'
    contract = target_contract(source)
    blind = native(source, RECEIVER, LIMIT)
    state = read(ROOT.parent/'readback'/'screen-frozen.json')
    if state['status']!='PREDICTIONS_FROZEN' or state['receiver']!=RECEIVER:
        raise ValueError('Frozen RTL-5 predictions are required before accessing truth')
    if original is None:
        print(contract['protocol'], RECEIVER, blind.shape, blind.dtype, 'BLIND_REFERENCE_VERIFIED')
        return
    order = packet_indices(LIMIT, TARGET.index(RECEIVER))
    with original_capture(original) as capture:
        valid_iq = iq_rows(capture, LIMIT)
        if not np.array_equal(valid_iq[order], blind):
            raise ValueError('The original capture differs from the N607 blind packet bytes/order')
        label_ids(capture, LIMIT)
        recorded_labels = capture['label'][:]
    destination = ROOT/'verified-score-input'
    destination.mkdir(exist_ok=False)
    with TemporaryDirectory(prefix='scorer_only_', dir=destination) as tmp:
        label_path = Path(tmp)/MEMBER
        with h5py.File(label_path, 'x') as output:
            output.create_dataset('label', data=recorded_labels)
        archive = destination/'multiple_receiver_test.zip'
        with ZipFile(archive,'x',compression=ZIP_DEFLATED) as output:
            output.write(label_path,MEMBER)
        with ZipFile(archive) as output, recording(output,MEMBER,Path(tmp)) as check:
            if not np.array_equal(check['label'][:],recorded_labels):
                raise ValueError('Scoring archive readback differs from the verified original labels')
    write(destination/'origin.json', dict(status='VERIFIED', receiver=RECEIVER, archive=str(original),
          original_native_rows_matched=LIMIT, truth_role='independent_scoring_only', label_only=True,
          blind_protocol=contract['protocol']))
    print(archive)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original',type=Path)
    prepare(parser.parse_args().original)
