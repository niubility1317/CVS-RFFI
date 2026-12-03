"""Frozen default heads for source-only IQ consistency training."""

import importlib
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, tensor
from experiments.pamf_lora_main.dura_real_gain_fit import LORA_GAIN, activate_wisig_archive
from experiments.pamf_lora_main.shared_practical_urban_run import exact_forward_surrogate, source_teacher


TEACHER_ID = {"lora": "W24 E104 default head", "wisig": "Tri-SIG-TIME SSL F0 default head"}


def training_recognizer(runtime, side):
    if side == "wisig":
        return source_teacher(runtime, side, differentiable=False)
    if side != "lora":
        raise ValueError("Expected a registered source recognizer")
    project = Path(runtime["project"])
    release = project / "releases" / f"{LORA_GAIN}-release"
    activate_wisig_archive(release)
    activate_wisig_archive(Path(read(release / "runtime.json")["w24_release_root"]))
    from experiments.pamf_lora_main import w24_joint_pamf as joint

    source = read(project / "runs" / LORA_GAIN / "frequency_inphase_native" / "fit-inputs.json")
    joint.activate(source)
    contract = joint.source_contract(Path(source["source_root"]))
    device = "cuda:0"
    reader = joint.load_classifier(source, contract, device).eval().requires_grad_(False)
    archive, _ = joint.training_runtime(source)
    geometry = ModuleType("shared_w24_aperture_archive")
    geometry.__path__ = [str(archive / "experiments" / "pamf_lora_main")]
    sys.modules[geometry.__name__] = geometry
    front = importlib.import_module(f"{geometry.__name__}.dura_w24_model")
    index, taps = front.front_end()
    index, taps, edges = (tensor(v, device) for v in (index, taps, front.EDGES))

    def classify(iq):
        raw = np.asarray(iq.detach().contiguous().view(torch.float32).tolist(),
                         dtype=np.float32).view(np.complex64)
        exact = joint.received_aperture(raw, device)
        if iq.requires_grad:
            center = (iq[..., index] * taps).sum(-1)
            wider = torch.cat((center, iq[..., edges]), dim=-1)
            aperture, _ = joint.normalize_aperture(wider)
            exact = exact_forward_surrogate(exact, aperture)
        return reader(exact)[0]

    return classify
