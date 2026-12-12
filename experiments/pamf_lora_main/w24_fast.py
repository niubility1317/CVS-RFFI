"""Execution and source-only input options for the fixed LoRa W24 recognizer."""
import numpy as np
import torch

from experiments.pamf_ssl_research.u_gradprotect_objective import parameter_group, projected_gradients
from .clean_aperture import ALL_CHIRPS, clean_iq
from .full_tri_repl_lora import packet_outputs


def receiver_views(packets, noise_std, seed):
    """Two opposite smooth slopes. The same native waveform supplies both W24 paths."""
    rng = np.random.default_rng(seed)
    outputs = []
    for sign in (-1, 1):
        chunks = []
        for start in range(0, len(packets), 64):
            x = packets[start:start+64]
            padded = np.pad(x, ((0, 0), (1, 1)), mode='reflect')
            # H(f) = 1 +/- 0.09 sin(2 pi f / Fs), ~0.60 dB across 125 kHz.
            z = x + sign * .045j * (padded[:, :-2] - padded[:, 2:])
            if noise_std:
                rms = np.mean(np.abs(x)**2, axis=1, keepdims=True)**.5
                noise = rng.standard_normal((*x.shape, 2), dtype=np.float32)
                z += noise_std * rms * noise.view(np.complex64)[..., 0]
            chunks.append(clean_iq(z, 384, ALL_CHIRPS, native_edges=True, edge_points=24))
        outputs.append(np.concatenate(chunks))
    return tuple(outputs)


def packed_views(model, raw, mixed, ordinary, style):
    """W24 uses per-example norms. Keep six independent dropout draws and local partners."""
    b = len(raw)
    if style is not None:
        rows, valid, mix, enabled = style
        stride = b * raw.shape[1]
        offsets = torch.arange(6, device=rows.device)[:, None] * stride
        style = ((rows[None, :] + offsets).flatten(), valid.repeat(6), mix.repeat(6, 1, 1), enabled)
    inputs = torch.cat((ordinary, ordinary, mixed, mixed, raw, raw))
    logits, h, maps, branches = packet_outputs(model, inputs, style, capture=True)
    out = []
    for i in range(6):
        part = slice(i*b, (i+1)*b)
        m = {k: v[part] for k, v in maps.items()} if i < 2 else {}
        features = {k: v[part] for k, v in branches.items()} if i < 2 else {}
        out.append((logits[part], h[part], m, features))
    return out


def grouped_backward(lab, unlab, named):
    """Pass one flat tensor per original projection group to the existing FP64 rule."""
    params = [p for _, p in named]
    gl = torch.autograd.grad(lab, params, allow_unused=True)
    gu = torch.autograd.grad(unlab, params, allow_unused=True)
    groups = {}
    for i, (name, p) in enumerate(named):
        if gl[i] is not None or gu[i] is not None:
            groups.setdefault(parameter_group(name), []).append(i)
    def flatten(grads, indices):
        return torch.cat([(grads[i] if grads[i] is not None else torch.zeros_like(params[i])).reshape(-1)
                          for i in indices])
    left = [flatten(gl, ids) for ids in groups.values()]
    right = [flatten(gu, ids) for ids in groups.values()]
    combined, _ = projected_gradients(list(zip(groups, left)), left, right, group_fn=str)
    for ids, value in zip(groups.values(), combined, strict=True):
        for i, grad in zip(ids, value.split([params[i].numel() for i in ids]), strict=True):
            params[i].grad = grad.view_as(params[i])


class WarmGraph:
    """Capture only forward, CE and backward. The optimizer and LR stay eager."""
    def __init__(self, model):
        self.model = model
        self.graph = None
        self.warm = 0
        self.stream = torch.cuda.Stream()

    def backward(self, x, y):
        logits = self.model(x)[0]
        loss = torch.nn.functional.cross_entropy(logits, y, label_smoothing=.01)
        loss.backward()
        return loss.detach()

    def __call__(self, x, y):
        # Caller uses set_to_none=True before each step, including capture.
        if len(x) != 32:
            return self.backward(x, y)
        if self.warm < 3:
            self.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.stream):
                loss = self.backward(x, y)
            torch.cuda.current_stream().wait_stream(self.stream)
            self.warm += 1
            return loss
        if self.graph is None:
            self.x, self.y = x.clone(), y.clone()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=self.stream):
                self.loss = self.backward(self.x, self.y)
            self.buffers = [(p, p.grad) for p in self.model.parameters() if p.grad is not None]
        self.x.copy_(x)
        self.y.copy_(y)
        self.graph.replay()
        for p, buf in self.buffers:
            p.grad = buf
        return self.loss
