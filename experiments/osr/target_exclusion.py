"""Isolated target-receiver exclusion index for protocol-3 WiSig compact files."""
import pickle
import struct
from pathlib import Path

import numpy as np


class _Location:
    def __init__(self, *unused):
        pass

    def __setstate__(self, state):
        _, self.shape, self.dtype, self.fortran, self.address = state


class _Index(pickle._Unpickler):
    """Read only container structure. Skip all ndarray payloads by seeking."""
    dispatch = pickle._Unpickler.dispatch.copy()

    def __init__(self, stream):
        super().__init__(stream)
        self.stream = stream

    def find_class(self, module, name):
        if name == '_reconstruct' and module in ('numpy.core.multiarray','numpy._core.multiarray'):
            return _Location
        return super().find_class(module, name)

    def binbytes(self):
        size = struct.unpack('<I', self.read(4))[0]
        pos = self.stream.tell()
        self.stream.seek(size, 1)
        self.append((pos, size))

    dispatch[pickle.BINBYTES[0]] = binbytes

    def shortbytes(self):
        size = self.read(1)[0]
        pos = self.stream.tell()
        self.stream.seek(size, 1)
        self.append((pos, size))

    dispatch[pickle.SHORT_BINBYTES[0]] = shortbytes


def target_references(directory, names, rx, day):
    """Only the target RX, date and enrolled TX at eq1 can cause a payload read."""
    if rx!='1-20' or day not in ('2021_03_08','2021_03_01'):
        raise ValueError('Only the registered receiver and date are authorized')
    refs = {name: [] for name in names}
    for filename in ('ManyRx.pkl','ManyTx.pkl','SingleDay.pkl','ManySig.pkl'):
        with (Path(directory)/filename).open('rb', buffering=0) as f:
            if f.read(2) != b'\x80\x03':
                raise ValueError('Expected WiSig protocol 3')
            f.seek(0)
            meta = _Index(f).load()
            if rx not in meta['rx_list'] or day not in meta['capture_date_list']:
                continue
            r = meta['rx_list'].index(rx)
            d = meta['capture_date_list'].index(day)
            e = meta['equalized_list'].index(1)
            for tx in names:
                if tx not in meta['tx_list']:
                    continue
                field = meta['data'][meta['tx_list'].index(tx)][r][d][e]
                if field is None or field.shape[0] == 0:
                    continue
                pos, size = field.address
                if field.shape[1:] != (256,2) or field.dtype != np.float64 or size != 4096*field.shape[0]:
                    raise ValueError('Invalid target exclusion index')
                f.seek(pos)
                data = np.frombuffer(f.read(size), dtype=field.dtype)
                refs[tx].append(data.reshape(field.shape, order='F' if field.fortran else 'C'))
    return {tx:np.concatenate(chunks) for tx,chunks in refs.items() if chunks}
