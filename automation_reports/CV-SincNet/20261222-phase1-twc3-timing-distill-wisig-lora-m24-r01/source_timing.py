"""Source-only prevalence of the original timing decisions. No student selection."""
import json
import torch
import twc_periodic_run as run


def measure(side):
    if side=="wisig":
        import rx_run
        rx_run.bind()
    physical = run.bank.r.bank.ids_for(side)
    records = []
    for shard in range(16):
        data = run.source(side,shard,physical)["data"]
        p = data["logit"].softmax(1)[:,1]
        for label,q in (("impaired",p[:3600]),("clean",p[3600:])):
            records.append(dict(side=side,shard=shard,condition=label,n=len(q),
                                shifted=int((q>.5).sum()),mean_p=float(q.mean()),
                                interior=int(((q>.001)&(q<.999)).sum())))
    return records


if __name__=="__main__":
    print(json.dumps(measure("lora")+measure("wisig")))
