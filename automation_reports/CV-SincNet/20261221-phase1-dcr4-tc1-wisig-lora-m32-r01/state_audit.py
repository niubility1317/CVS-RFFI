"""Compare each physical module tree with the state size and parameter count of its export.
Run with experiments/iq_joint on PYTHONPATH. Reads aggregate CSVs only.
"""
import csv
import json
from pathlib import Path
import torch
import dcr4_front as front
import dcr4_blocks as blocks
import dcr4_rank as rank
import tca_compact
import tca_dualframe

ROOT = Path(__file__).resolve().parent
RUNS = [
    "20261221-phase1-dcr4-tc1-wisig-lora-m32-r01",
    "20261221-phase1-dcr4-edit-wisig-lora-m32-r01",
    "20261221-phase1-dcr4-blocks-wisig-lora-m32-r01",
    "20261221-phase1-dcr4-rank-wisig-lora-m32-r01",
    "20261221-phase1-tca6-compact-wisig-lora-m24-r01",
    "20261221-phase1-tca6-dualframe-wisig-lora-m24-r01"
]


def make(k,prev,n):
    if k.startswith("TCA"):
        return front.build(k,"DCR4",n)
    if k.startswith("ECA"):
        return front.build(k,prev,n)
    if k.startswith("WCA"):
        return blocks.build(k,"TCA6","ECA3",n)
    if k.startswith("RCA"):
        return rank.build(k,prev,n)
    if k.startswith("QKD"):
        m = tca_compact.student()
        m.n = n
        return m
    if k.startswith("FPA"):
        return tca_dualframe.DualFrame(n,k)
    raise ValueError(k)


def main():
    torch.set_num_threads(2)
    records = []
    for run in RUNS:
        folder = ROOT.parent/run
        spec = json.loads((folder/"experiment.json").read_text(encoding="utf8"))
        setup = {r["method"]:r["data_overrides"] for r in spec["rows"]}
        command = spec["execution"]["launch_command"].split(" -Bu ")[-1].split(" > ")[0]
        with (folder/"costs.csv").open(encoding="utf-8-sig") as f:
            costs = {(r["side"],r["method"]):r for r in csv.DictReader(f) if r["row"]==r["method"]}
        for k in spec["aliases"]:
            ref = None
            for side,n in (("wisig",256),("lora",8192)):
                parent = setup[k]["teacher_key"]
                m = make(k,parent,n)
                tree = [(j,list(v.shape),str(v.dtype)) for j,v in m.named_parameters()]
                if ref is not None:
                    assert ref==tree,k
                ref = tree
                p = sum(t.numel() for t in m.parameters())
                state = m.state_dict()
                size = sum(t.numel()*t.element_size() for t in state.values())
                nreal = sum(t.numel()*(2 if t.is_complex() else 1) for t in state.values())
                idx = sum(t.numel() for t in state.values() if not t.is_complex() and not t.is_floating_point())
                actual = costs[side,k]
                assert p==int(actual["params"])==setup[k]["g_params"] and size==int(actual["state_bytes"]),(side,k,p,size)
                records.append(dict(side=side,version=k,parent=parent,parameters=p,
                                    state_scalars_including_indices=nreal,integer_index_count=idx,
                                    state_bytes=size,export_bytes=actual["file_bytes"],same_parameter_shapes=True,
                                    run_id=run,command=command,commit=spec["code"]["commit"]))
    with (ROOT/"state_audit.csv").open("w",encoding="utf8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(records[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print(len(records),sum(r["state_scalars_including_indices"]<1000000 for r in records))


if __name__=="__main__":
    main()
