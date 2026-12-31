"""Load the self-contained Phase1 readers. No training project or source samples required."""
from pathlib import Path
import json

import torch


class FrozenPAMF(torch.nn.Module):
    """Forward returns native features, unit open features and original six-class logits."""

    def __init__(self, root, model, seed, device):
        super().__init__()
        folder = Path(root)
        info = json.loads((folder / 'metadata.json').read_text(encoding='utf-8'))
        entry = info['models'][str(seed)][model]
        self.threshold = entry['threshold']
        self.labels = tuple(info['labels'])
        self.device = torch.device(device)
        if self.device.type == 'cuda' and self.device.index is None:
            self.device = torch.device('cuda:0')
        if self.device not in (torch.device('cuda:0'), torch.device('cpu')):
            raise ValueError('Use cpu or cuda:0. Select the physical GPU with CUDA_VISIBLE_DEVICES.')
        path = folder / ('reader_s' + str(seed)) / (model + '.' + self.device.type + '.pt')
        self.encoder = torch.jit.load(str(path), map_location=self.device).eval()
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(False)
        self.eval()

    def forward(self, iq):
        if iq.ndim != 3 or iq.shape[0] == 0 or iq.shape[1:] != (2, 256):
            raise ValueError('Expected a nonempty batch of [2, 256] IQ packets')
        if iq.dtype != torch.float32 or iq.device != self.device:
            raise ValueError('Input must be float32 and on the same device as the frozen reader')
        with torch.jit.optimized_execution(False):
            return self.encoder(iq)

    def features(self, iq):
        return self.forward(iq)[0]

    def open_features(self, iq):
        return self.forward(iq)[1]


def load_model(model='pOwn54', seed=2026092701, device='cpu', root=None):
    """Load the indicated fixed reader and its Phase1 threshold from the distribution."""
    return FrozenPAMF(Path(__file__).resolve().parent if root is None else root, model, seed, device)
