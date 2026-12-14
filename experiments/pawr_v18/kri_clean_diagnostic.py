"""Read-only clean accuracy of the frozen KRI Hybrid on source L and chronological V."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

RUN = "20261214-phase1-pawr-kri-hybrid-s2026122443-r02"


def predict(project):
    import torch
    release = project/"releases"/(RUN+"-release")
    root = project/"runs"/RUN/"kri"
    sys.path.insert(0, str(release/"experiments/pawr_v18"))
    import hybrid
    history = json.loads((root/"hybrid.json").read_text())
    if [r["epoch"] for r in history] != list(range(1, 51)):
        raise ValueError("Require the complete E50 Hybrid row")
    net = hybrid.model(hybrid.initialize(project), "cpu", 16).id_backbone.encoder
    net.load_state_dict(torch.load(root/"hybrid.pt", map_location="cpu", weights_only=True))
    net.eval().requires_grad_(False)
    out = {}
    with torch.no_grad():
        for key, n in (("L", 2240), ("V", 9600)):
            x = np.load(release/"source"/(key+".npy"), allow_pickle=False)
            if x.shape != (n, 256) or x.dtype != np.complex64:
                raise ValueError("Wrong KRI source role")
            y = torch.cat([net(z) for z in hybrid.iq(x, "cpu").split(128)])
            if y.shape != (n, 16) or not torch.isfinite(y).all():
                raise ValueError("Invalid clean predictions")
            out[key] = y.argmax(1).tolist()
    print(json.dumps(out, separators=(",", ":")))


def score(source, predictions):
    sizes = dict(L=2240, V=9600)
    if set(predictions) != set(sizes):
        raise ValueError("Both source roles required")
    for k, n in sizes.items():
        a = np.asarray(predictions[k])
        if a.shape != (n,) or a.dtype.kind not in "iu" or a.min() < 0 or a.max() > 15:
            raise ValueError("Incomplete prediction vector")
    info = json.loads((source/"complete.json").read_text())
    if (info["mode"], info["source"], info["seed"]) != ("source", "8ft-run1", 2026122443):
        raise ValueError("Wrong source contract")
    # Replay only the source shuffling schedule from kri.py. No U IQ or U labels.
    rng = np.random.default_rng(info["seed"]+8+1)
    for _ in range(16):
        rng.permutation(1400)
    labels = np.load(source/"labels.npy", allow_pickle=False)
    if not np.array_equal(labels, rng.permutation(2240)//140):
        raise ValueError("L shuffle disagrees with recorded labels")
    rng.permutation(20160)
    v_order = rng.permutation(9600)
    result = {}
    for k, y in (("L", labels), ("V", v_order//600)):
        z = np.asarray(predictions[k])
        cm = np.bincount(16*y+z, minlength=256).reshape(16,16)
        result[k] = dict(correct=int(np.trace(cm)), n=len(y), accuracy=float((y==z).mean()),
                         macro_f1=float((2*cm.diagonal()/(cm.sum(1)+cm.sum(0))).mean()),
                         confusion=cm.tolist())
        if k == "V":
            result[k]["correct_per_200_frames_per_tx"] = [
                int(((v_order%600//200==t) & (y==z)).sum()) for t in range(3)]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["predict", "score"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--predictions", type=Path)
    args = parser.parse_args()
    if args.mode == "predict":
        predict(args.directory)
    else:
        print(json.dumps(score(args.directory, json.loads(args.predictions.read_text(encoding="utf8")))))
