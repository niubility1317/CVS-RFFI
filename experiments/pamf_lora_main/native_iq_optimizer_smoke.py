"""Real-source, accepted-PL checkpoint smoke for native-IQ optimizer variants."""
from pathlib import Path

import numpy as np
import torch

from . import cis_comparison_train as common
from . import native_iq_models as models
from . import native_iq_train as train
from . import ra_author_pl as base


def smoke(config, method, stage):
    train.configure_common()
    base._numerics()
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    data, satellite = common._source(config)
    indices = np.arange(32)
    x, y, rx = data["L_s"]
    model = models.build(method, config).cuda()
    clean = train.sample_iq(x, indices, method, "cuda:0")
    sat = train.sample_iq(satellite[0], indices, method, "cuda:0")
    unlabeled = train.sample_iq(data["U_s"][0], indices, method, "cuda:0")
    labels = base._tensor_labels(y[indices], "cuda:0")
    receivers = base._tensor_labels(rx[indices], "cuda:0")
    optimizer, encoder = train._optimizers(model, method, train.BUDGETS[method][2])
    tool = common._native_tools(method, config)
    if isinstance(tool, torch.nn.Module):
        tool = tool.cuda()
    threshold = common.THRESHOLD
    common.THRESHOLD = 0.
    try:
        loss, accepted = common._step(model, method, clean, None, sat, labels, receivers,
                                      unlabeled, optimizer, encoder, stage, tool)
    finally:
        common.THRESHOLD = threshold
    if accepted != len(indices):
        raise ValueError("Accepted-PL smoke must exercise all source U samples")
    out = Path(config["run_root"]) / "smoke"
    out.mkdir(parents=True, exist_ok=False)
    path = out / (method + ".pt")
    torch.save(dict(state_dict=model.state_dict(), target_reads=0, U_truth_reads=0), path)
    restored = models.build(method, config).cuda().eval()
    restored.load_state_dict(base._load(path, "cuda:0")["state_dict"], strict=True)
    with torch.no_grad():
        logits = models.identity(restored, method, clean)
    if logits.shape != (32, 10) or not torch.isfinite(logits).all():
        raise ValueError("Native-IQ checkpoint smoke failed")
    base._write(out / "complete.json", dict(status="PASS", method=method, stage=stage,
        input=list(clean.shape), loss=float(loss), accepted=int(accepted), smoke_pl_threshold=0.,
        training_pl_threshold=threshold, peak_gpu_bytes=torch.cuda.max_memory_allocated(),
        target_reads=0, U_truth_reads=0))
    print("NATIVE_IQ_SOURCE_SMOKE_PASS", method, flush=True)
