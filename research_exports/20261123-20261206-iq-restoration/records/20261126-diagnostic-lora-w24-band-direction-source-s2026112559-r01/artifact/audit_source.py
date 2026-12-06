import json
from pathlib import Path
import numpy as np

run = "20261126-diagnostic-lora-w24-band-direction-source-s2026112559-r01"
project = Path.cwd()
out = project / "runs" / run
release = project / "releases" / (run + "-release")
route = out / "full_native"

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

runtime = read(release / "runtime.json")
state = read(out / "state.json")
mark = read(route / "source-predictions.json")
audit = read(route / "source-scores.json")
smoke = read(out / "smoke.json")
if (state["status"] != "SOURCE_SCORED" or smoke["status"] != "PASS" or not runtime.get("band_direction")
        or not audit["source_truth_last"] or mark["status"] != "PREDICTIONS_FROZEN"
        or not mark["waveform"]["oracle_only"] or not mark["waveform"]["direct_and_learned_parity"]
        or any(k in runtime for k in ("native_target_root", "target_root", "formal_root"))
        or mark["target_reads"] or mark["source_truth_reads"] or audit["target_reads"]
        or (out / "formal").exists() or (out / "native_residual_w24_v1").exists()):
    raise ValueError("Incomplete Full source scope or unavailable independent score")

ids, views, modes = (mark[k] for k in ("physical_ids", "views", "modes"))
with np.load(route / "predictions.npz", allow_pickle=False) as frozen:
    pred = np.stack([frozen[v] for v in views])
if (len(set(ids)) != 300 or len(ids) != 300 or modes[:2] != ["direct", "outer_half"]
        or pred.shape != (7, 7, 300) or not (pred[0, 1:] == pred[0, 1]).all()):
    raise ValueError("Incomplete source matrix or changed clean decisions")
source = Path(runtime["source_root"])
with np.load(source / "V_metadata.npz", allow_pickle=False) as metadata:
    source_ids = metadata["ids"].tolist()
    if source_ids != read(source / "contract.json")["role_ids"]["V"]:
        raise ValueError("Changed V source role")
    positions = {key: j for j, key in enumerate(source_ids)}
    rows = [positions[key] for key in ids]
    truth, receiver = metadata["y"][rows], metadata["rx_i"][rows]
correct = pred == truth
paired = {}
for i, mode in enumerate(modes):
    registered = audit["scores"][mode]["by_scene"]
    if correct[:, i].sum(axis=-1).tolist() != [registered[v] for v in views]:
        raise ValueError(f"Published scores differ for {mode}")
    if i < 2:
        continue
    delta = correct[:, i].astype(np.int16) - correct[:, 1]
    paired[mode] = {}
    for key, change in dict(zip(views, delta, strict=True), six=delta[1:]).items():
        paired[mode][key] = {"repairs": int((change > 0).sum()),
            "harms": int((change < 0).sum()), "net": int(change.sum()),
            "by_receiver": {str(int(r)): int(change[..., receiver == r].sum()) for r in np.unique(receiver)}}
print(json.dumps(dict(state=state, smoke=smoke, commit=runtime["code_commit"],
                      modes=modes, views=views, result=audit, paired=paired)))
