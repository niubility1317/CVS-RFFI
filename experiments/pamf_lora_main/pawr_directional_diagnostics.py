"""Descriptive summaries of already-frozen U agreement tables; no waveform or parameter fitting."""
import argparse
import json
from pathlib import Path

import torch


def diagnostics(hit):
    """Axes: repeats, environments, physical packets, dose, shape (base, A, +/-B, A+/-B)."""
    if hit.ndim!=5 or hit.shape[-2:]!=(3,6) or hit.dtype!=torch.bool:
        raise ValueError("Expected the complete binary 3 x 6 waveform grid")
    repeats,sectors,packets=hit.shape[:3]
    if repeats not in (2,3):
        raise ValueError("Unrecognized repeat schedule")
    baseline=hit[...,0,0]
    anyhit=hit.flatten(-2).any(-1)
    singles=hit[...,:4].flatten(-2).any(-1)
    joint=hit[...,4:].flatten(-2).any(-1)
    dose=hit[...,0].any(-1)
    unique=joint&~singles
    outcomes=hit.flatten(-2)
    # Each ceiling is retrospective. A coarser strategy may only select one entry per block.
    fixed=outcomes.long().sum((0,1,2))
    constant_across_draws=outcomes.long().sum(0).amax(-1).sum()
    constant_across_environments=outcomes.long().sum((0,1)).amax(-1).sum()
    per_draw=anyhit.sum()
    if not fixed.max()<=constant_across_environments<=constant_across_draws<=per_draw:
        raise ValueError("Invalid oracle nesting")
    count=baseline.numel()
    # Do successes on a specific packet and action recur when only the channel draw changes?
    # For each prior improvement count all ordered off-diagonal pairs with the same action.
    repeat={}
    for name,view in (("dose_only",hit[...,0]),("all",outcomes),("both",hit[...,4:].flatten(-2))):
        gains=view&~baseline[...,None]
        harms=~view&baseline[...,None]
        times=gains.long().sum(0)
        flips=harms.long().sum(0)
        cases=int(times.sum())*(repeats-1)
        keep=int((times*(times-1)).sum())
        turn=int((times*flips).sum())
        repeat[name]=dict(opportunities=cases,gain_again=keep,now_harm=turn,no_change=cases-keep-turn)
    joint_details=[]
    for i in range(3):
        base,own,pos,neg,both,reverse=hit[...,i,:].unbind(-1)
        indiv=base|own|pos|neg
        result=both|reverse
        positive,negative=both&~base,reverse&~base
        joint_details.append(dict(
            dose=i,base=int(base.sum()),potential=int((result&~base).sum()),
            exclusive=int((result&~indiv).sum()),lost_both_signs=int((~result&base).sum()),
            positive_only=int((positive&~negative).sum()),negative_only=int((negative&~positive).sum()),
            either=int((positive&negative).sum()),
            pos_required=int((both&~own&~pos&~base).sum()),
            neg_required=int((reverse&~own&~neg&~base).sum())))
    return dict(rows=count,packets=packets,draws=repeats,sectors=sectors,reference=int(baseline.sum()),
        changed=int((outcomes!=baseline[...,None]).any(-1).sum()),positive=int((anyhit&~baseline).sum()),
        vulnerable=int((baseline&~outcomes.all(-1)).sum()),all_doses=int(dose.sum()),all_singles=int(singles.sum()),
        any_joint=int(joint.sum()),only_joint=int(unique.sum()),all=int(per_draw),counts=fixed.tolist(),
        one_action=int(fixed.max()),one_per_packet=int(constant_across_environments),
        one_per_packet_and_sector=int(constant_across_draws),repetition=repeat,signed=joint_details)


def read(directory,side):
    if (directory/"CODE_COMMIT").read_text().strip()!="e56d826ba766cdf840cc3463b45ebc7e6b844c50":
        raise ValueError("Expected the frozen 2143 release")
    root=directory/side
    summary=json.loads((root/"source-u.json").read_text(encoding="utf8"))
    if summary["side"]!=side or summary["gate_fit"]!=960 or summary["draws"]!=3:
        raise ValueError("Unexpected source split")
    def load(file):
        data=torch.load(root/file,weights_only=True,map_location="cpu")
        if data["side"]!=side:
            raise ValueError("Cached side mismatch")
        return data
    training=load("calculation.pt")
    if training["seed"]!=2026122143:
        raise ValueError("Unexpected policy training inputs")
    fit=training["values"][1].reshape(2,2,960,3,6)
    cases=[]
    for i,panel in enumerate(summary["panels"]):
        views=load(f"agreement-{i}.pt")["views"]
        if len(views)!=7 or panel["group"]!=i:
            raise ValueError("Incomplete replay")
        hits=torch.stack([v[2] for v in views[1:]])
        counts=[item["count"] for item in panel["results"]["disturbed"]["fixed"]]
        if hits.shape!=(6,450,18) or hits.sum((0,1)).tolist()!=counts:
            raise ValueError("Panel agreement cache and scored outputs differ")
        cases.append(hits.reshape(3,2,450,3,6))
    held=torch.cat(cases,2)
    result=dict(fit=diagnostics(fit),disturbed=diagnostics(held),suburban=diagnostics(held[:,:1]),urban=diagnostics(held[:,1:]))
    if result["fit"]["counts"]!=summary["training"]["counts"]:
        raise ValueError("Mismatched training exposures")
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("directory",type=Path)
    parser.add_argument("side",choices=("wisig","lora"))
    args=parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(read(args.directory,args.side)))
