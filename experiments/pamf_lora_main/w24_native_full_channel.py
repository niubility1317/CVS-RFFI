"""Continuous native Full LoRa channel and its optional compiled state update."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
from scipy.signal import lfilter

from experiments.pamf_lora_main.data import VIEWS
from experiments.pamf_lora_main.packet_data import PACKET_LEN
from experiments.pamf_lora_main.packet_physics import CONTEXT, channel, hardware


def advance_ar1(initial, pole, scale, innovations):
    """Return the pre-update state at each sample and the final state."""
    following, _ = lfilter((scale,), (1.,-pole), innovations, zi=[pole*initial])
    return np.r_[initial,following[:-1]], following[-1]


def native_full_view(packet, scene, receiver, physical_index, namespace, *, fast=False):
    """Process every recorded sample, with zeros only beyond the capture."""
    from leo_practical.channel import ChannelStream, normalize_input, stable_seed

    if scene == 'clean':
        return packet
    if scene not in VIEWS or packet.shape != (PACKET_LEN,):
        raise ValueError('Expected a registered Full scene and one native LoRa packet')
    normalized, _ = normalize_input(packet)
    cfg = channel(scene)
    delay = cfg.fractional_delay_half_length
    seed = stable_seed(2026112207, namespace, scene, receiver, str(physical_index))
    stream = ChannelStream(cfg, seed, hardware(scene, f'{namespace}/{receiver}'))
    options = {'advance_ar1':advance_ar1} if fast else {}
    received, meta = stream.process(np.pad(normalized, (0, delay)),
                                    preceding_context=np.zeros(CONTEXT, dtype=normalized.dtype), **options)
    if (meta['boundary'] != 'provided_context' or meta['channel_equalization_applied']
            or meta['numerical_filter_latency_samples'] != delay):
        raise ValueError('Full practical alignment or receive-side settings differ')
    packet = received[delay:delay + PACKET_LEN]
    if packet.shape != (PACKET_LEN,) or not np.isfinite(packet).all():
        raise ValueError('Incomplete native Full practical observation')
    return packet.astype(np.complex64, copy=False)


def channel_job(scene, receiver, item, *, fast=False):
    index, packet = item
    return native_full_view(packet, scene, receiver, index, 'target', fast=fast)


def _select_channel_code(code_root):
    code_root = Path(code_root).resolve()
    sys.path.insert(0, str(code_root))
    from leo_practical import channel

    if Path(channel.__file__).resolve().parent != code_root/'leo_practical':
        raise RuntimeError('Fast LoRa workers must use the released channel')


def _fast_view(task):
    return native_full_view(*task, fast=True)


@contextmanager
def fast_renderer(code_root, workers=4):
    """Reuse isolated CPU workers across ordered native simulation batches."""
    import experiments

    release = Path(code_root).resolve().parent
    archived = {Path(folder).resolve().parent for folder in experiments.__path__} - {release}
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn'),
                             initializer=_select_channel_code, initargs=(code_root,)) as pool:
        def render(tasks):
            paths = sys.path[:]
            # Spawn imports the release entry point before the child initializer.
            sys.path[:] = [str(release), *(p for p in paths if Path(p).resolve() not in archived)]
            try:
                return np.stack(list(pool.map(_fast_view, tasks, chunksize=16)))
            finally:
                sys.path[:] = paths

        yield render


def render_fast(tasks, code_root):
    with fast_renderer(code_root) as render:
        return render(tasks)
