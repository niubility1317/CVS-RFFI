"""Rebuild the three aligned verification rules with frozen WiSig PAGR-Net PGT2-E."""
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from experiments.pamf_phase2_practical.io import read,write,require
from . import aligned_factorized as factor
from .aligned_factorized import parent,prev,paired,split,ARMS,CONTROLS

INPUT="pamf-2701-c8-raw-pagr-pgt2-e-r42-crop24"
SPACE=INPUT+"-factor-v1"
PRIMARY="locked_clipped"
E_RUN="20261228-phase1-wisig-crop24-cde-m3-r01"
PGT_RUN="20261223-phase1-pagr-lcf-gains-wisig-lora-m96-r01"
SCOPE="EXPOSED_HISTORICAL_DIAGNOSTIC_ONLY"
RECIPE=["PGD0",1.04,1.,2.25,.25]


def check_pagr(c):
    require(c.get("scope")==SCOPE and c.get("recovery")=="PAGR-Net/PGT2-E"
            and c.get("recovery_run")==E_RUN and c.get("recovery_code")==PGT_RUN
            and c.get("recipe")==RECIPE and c.get("axis_ref")=="20261226-phase2-osr-continual-wisig-s2026092701-r47"
            and c.get("source_bank")=="20261029-phase3-star-representation-s2026092701-r01"
            and c.get("pair_seed")==2026122618
            and c.get("classifier_ref")=="20261229-phase2-osr-aligned-wisig-s2026092701-r126"
            and c.get("classifier")=="R88" and c.get("r88_commit")=="7b9fa1594d96b9d6394f2f081669e4c3a7d52959"
            and not {"evidence_ref","field_ref","member_ref","ramp_ref","named_verification"}.intersection(c),
            "Expected paired PGT2-E diagnostic with fresh OSR states")


def load_recovery(project,device):
    """R97 aligned constructor, fixed WiSig side and no fallback to the uncorrected window."""
    import torch
    d=Path(project)/"runs"/E_RUN/"wisig/PGT2"
    meta=read(d/"frozen.json")
    require(meta["side"]=="wisig" and meta["key"]=="PGT2" and meta["center"]=="C0"
            and meta["parent_key"]=="LCF1" and meta["recipe"]==RECIPE and meta["steps"]==4800
            and meta["calibration_count"]==62400 and meta["target_reads"]==meta["U_label_reads"]==0
            and not meta["f_updated"] and meta["crop"]==[24,280] and meta["teacher_crop"]==[0,256]
            and meta["timing_target"]==[8,-8],"Wrong PAGR source or crop")
    sys.path.insert(0,str(Path(project)/"releases"/(PGT_RUN+"-release")))
    from pagr_edit_balance import EditBalance
    net=EditBalance("PGT2",256)
    net.load_state_dict(torch.load(d/"final.pt",map_location="cpu",weights_only=True),strict=True)
    require(list(net.recipe)==RECIPE and sum(p.numel() for p in net.parameters())==559019,
            "Wrong PGT2 readout")
    return net.to(device).eval().requires_grad_(False)


def restore(net,x,batch):
    import torch
    from experiments.pamf_phase2_practical.fast_transfer import to_tensor,to_numpy
    require(x.dtype==np.float32 and x.shape[1:]==(2,256) and np.isfinite(x).all(),
            "Expected one aligned WiSig field per packet")
    out=[]
    with torch.no_grad():
        for i in range(0,len(x),batch):
            a=to_tensor(x[i:i+batch],next(net.parameters()).device,np.float32)
            y=net(torch.complex(a[:,0],a[:,1]))
            require(y.dtype==torch.complex64 and y.shape==a[:,0].shape,"Bad PGT2 output")
            out.append(to_numpy(torch.stack((y.real,y.imag),1),np.float32))
    result=np.concatenate(out)
    require(np.isfinite(result).all(),"Nonfinite PGT2 output")
    return result


def basis(root,c):
    d=root.parent/c["axis_ref"]/"source-paired"
    t=read(d/"frozen.json")
    require(t["model"]=="axis_transfer" and t["path"]=="paired" and t["parent"]==c["parent"]
            and t["source"]==c["source_bank"] and t["seed"]==c["pair_seed"] and not t["OE_TX_read"]
            and t["target_reads"]==t["query_reads"]==t["OE_rows"]==0
            and t["holdout_rx_index"]==8 and t["fit_probes"]==6912,"Wrong frozen ground table")
    with np.load(d/"basis.npz",allow_pickle=False) as f:
        require(set(f.files)=={"table"} and f["table"].shape==(4,139),"Only R47 parameters allowed")
        return dict(f)


class PagrMembership(parent.Membership):
    space=INPUT


class Bank(factor.Bank):
    verifier="aligned_pagr"
    membership=PagrMembership
    space=SPACE
    primary=PRIMARY

    def register(self,features,fields,tx,ids,*,space,params=None):
        require(space==INPUT and features.shape==(len(ids),parent.DEPTH,320)
                and len(ids)==len(tx)*5 and np.isfinite(features).all(),"Wrong PAGR enrollment")
        previous=self.stages[-1][0] if self.stages else None
        b=parent.Membership.register(tx,ids,features.reshape(len(tx),5,parent.DEPTH,320),
                                     previous,params,space=parent.SPACE)
        return super().register(b,fields,ids)

    def save_pair(self,file,plane):
        b=self.stages[-1][0]
        self.membership(b.names,b.ids,b.gate).save(plane)
        self.save(file)

    def verify_claim(self,feature,fields,name,*,space,arm=PRIMARY):
        require(space==INPUT,"Not a PGT2-E pair")
        if arm==PRIMARY:
            short,_=split(fields[None])
            return prev.Bank.verify_claim(self,feature,short[0],name,space=parent.SPACE,arm=arm)
        return super().verify_claim(feature,fields,name,space=parent.SPACE,arm=arm)


def choices(seq,features,fields):
    """One feature pass. Prefix t uses only its own database and frozen calibration."""
    short,edge=split(fields)
    history=prior=None
    for (b,model),cut in zip(seq.stages,seq.cuts,strict=True):
        n=len(b.names)
        tic=perf_counter()
        angular=prev.angular.Model(b,seq.fields[:n],model.rule[:prev.angular.SIZE])
        claims=[]
        response=[]
        scores=[]
        pieces=[]
        for i in range(0,len(features),64):
            r=slice(i,i+64)
            s,_,_,z=b.gate.full(features[r])
            claims.append(b.table(s,z)[:,:,2])
            response.append(z[:,:6])
            scores.append(angular.margins(features[r],short[r]))
            pieces.append(seq.score(seq.ramps[:n],edge[r]))
        z=np.concatenate(response)
        prior=prev.combine(prior,np.concatenate(claims),np.concatenate(scores),model,z)
        controls=prior[:,:,[prev.ARMS.index(k) for k in CONTROLS]]
        x=(np.concatenate(pieces)-cut[0])/cut[1]
        history=factor.combine(history,controls,x)
        yield n,history,z,perf_counter()-tic


def frontend(c,rt,*,include_views=False,raw_adapter=None,share_raw=False,with_proposal=False):
    from experiments.pamf_phase2_practical.scalr_pilot import _freeze
    from experiments.pamf_phase2_practical.r42_suite_worker import head_columns
    reader,bridge,_=_freeze(c,rt)
    net=load_recovery(rt["project"],"cuda:0")
    columns=head_columns(read(rt["source_contract"])["classes"],rt["old_classes"])
    def encode(x,restored,encoder=parent.encode):
        f,extra=encoder(reader,x,"cuda:0",c["batch"])
        return bridge.transform(f,restored=restored,old_columns=columns),f,extra
    def extract(iq):
        rec=restore(net,iq,c["batch"])
        return parent.extract(iq,rec,encode),paired(iq,rec)
    def joint(iq,encoder=parent.encode):
        # Preserve the native C8 output before the comparison tensor casts to float32.
        from .gallery import views
        native=[]
        proposal=[]
        def capture(x,restored):
            mapped,f,extra=encode(x,restored,encoder)
            if not restored:
                native.append(views(f,f)[:,:8].reshape(len(x),-1))
                if with_proposal:
                    proposal.append(dict(mapped,observed_iq=x))
            return mapped,f,extra
        rec=restore(net,iq,c["batch"])
        features=parent.extract(iq,rec,capture)
        require(len(native)==1,"Expected exactly one raw feature pass")
        result=features,paired(iq,rec),np.column_stack((native[0],iq.reshape(len(iq),512)))
        return result+(proposal[0],) if with_proposal else result
    probe=np.random.default_rng(90).normal(size=(2,2,256)).astype("f")
    rec=restore(net,probe,2)
    require(np.allclose(rec[:1],restore(net,probe[:1],1),atol=.001,rtol=.001),"Cross-packet coupling")
    feature,fields=extract(probe)
    require(np.isfinite(feature).all() and np.isfinite(fields).all(),"Invalid PAGR pair")
    print("PAGR_E_SMOKE_PASS",E_RUN,559019,flush=True)
    if with_proposal:
        require(share_raw and raw_adapter is None,"Request the joint readout for an upstream proposal")
        if "orbit_runtime" in c:
            from . import orbit_replay as replay
            require(c["orbit_runtime"]==replay.ENGINE,"Unknown joint orbit runtime")
            cached=replay.Encoder()
            def accelerated(iq):
                return joint(iq,cached)
            return accelerated,probe[:1],joint
        def independent(iq):
            from experiments.pamf_phase2_practical.r42_suite_worker import orbit_features
            f,_=orbit_features(reader,iq,"cuda:0",c["batch"],True)
            return dict(bridge.transform(f,restored=False,old_columns=columns),observed_iq=iq)
        return joint,probe[:1],independent
    if share_raw and raw_adapter is None:
        return joint,probe[:1]
    if raw_adapter is not None:
        def observations(iq):
            return raw_adapter(reader,iq,"cuda:0",c["batch"])
        batch=observations(probe)
        single=observations(probe[:1])
        ratio=np.linalg.norm(single-batch[:1])/max(float(np.linalg.norm(single)),1.e-9)
        require(np.isfinite(batch).all() and ratio<.002,"Unstable single-packet readout")
        print("FROZEN_READER_SMOKE_PASS",float(ratio),flush=True)
        if share_raw:
            return extract,probe[:1],observations,joint
        return extract,probe[:1],observations
    if include_views:
        from .gallery import views
        def raw_views(iq):
            mapped,native,_=encode(iq,False)
            return views(mapped,native).astype(np.float32)
        require(np.allclose(raw_views(probe),feature[:,:16],atol=1.e-6),"Raw coordinate mismatch")
        return extract,probe[:1],raw_views
    return extract,probe[:1]


def run(path,config):
    import torch
    from experiments.pamf_phase2_practical.scalr_pilot import runtime
    from .predict import check,take
    c,rt,root=runtime(config)
    require(path=="osr" and c["verifier"]==Bank.verifier,"Wrong entry")
    cap=root.parent/c["aligned_run"]/"open_capsule"
    check(read(cap/"manifest.json"),c)
    params=basis(root,c)
    dst=root/path
    dst.mkdir()
    extract,probe=frontend(c,rt)
    seq=Bank()
    records=[]
    for n,sid in zip(c["stages"],c["splits"],strict=True):
        with np.load(cap/(sid+".npz"),allow_pickle=False) as data:
            ids,tx,iq=take(data,c,sid,len(seq.names),n,seq.ids)
        require((list(seq.names)+tx)[:6]==rt["old_classes"],"Wrong base names")
        tic=perf_counter()
        features,fields=extract(iq)
        mid=perf_counter()
        stats=seq.register(features,fields,tx,ids,space=INPUT,params=params if not seq.names else None)
        fit=perf_counter()-mid
        file,plane=dst/f"state-{n}.npz",dst/f"plane-{n}.npz"
        seq.save_pair(file,plane)
        seq=Bank.load(file,plane)
        times=[]
        for _ in range(6):
            start=perf_counter()
            f,g=extract(probe)
            seq.verify_claim(f[0],g[0],seq.names[0],space=INPUT)
            torch.cuda.synchronize()
            times.append((perf_counter()-start)*1000.)
        records.append(dict(classes=n,split=sid,added=len(ids),support_feature_s=mid-tic,fit_s=fit,
              state_bytes=file.stat().st_size+plane.stat().st_size,incremental_state_bytes=file.stat().st_size,
              b1_median_ms=float(np.median(times[1:])),b1_p95_ms=float(np.quantile(times[1:],.95)),
              quality_scale=seq.stages[-1][1].rule[prev.angular.agg.SIZE:prev.angular.agg.SIZE+6].tolist(),**stats))
        print("PAGR_E_FROZEN",n,fit,flush=True)
    with np.load(cap/"query.npz",allow_pickle=False) as f:
        require(set(f.files)=={"iq","ids"} and f["iq"].shape==(1728,2,256),"Wrong blind roles")
        ids=f["ids"]
        require(len(set(ids))==len(ids)==1728 and not set(ids).intersection(seq.ids),"Wrong blind IDs")
        tic=perf_counter()
        features,fields=extract(f["iq"])
        query_s=perf_counter()-tic
    for record,(n,table,z,cost) in zip(records,choices(seq,features,fields),strict=True):
        require(record["classes"]==n and table.shape==(len(ids),n,len(ARMS))
                and np.isfinite(table).all(),"Invalid PGT2 table")
        with (dst/f"choices-{n}.npz").open("xb") as f:
            np.savez(f,ids=ids,names=seq.names[:n],split=record["split"],arms=ARMS,space=SPACE,
                     scores=table,predictive=z)
        record.update(query_count=len(ids),decision_s=cost)
        print("PAGR_E_CHOICES",n,cost,flush=True)
    write(dst/"complete.json",dict(module=SPACE,path=path,records=records,truth_read=False,
          query_fit=False,model_seed=c["seed"],parent=c["parent"],recovery=c["recovery"],
          recovery_run=E_RUN,scope=SCOPE,query_features_s=query_s,gpu=os.environ["CUDA_VISIBLE_DEVICES"],
          peak_cuda_mib=torch.cuda.max_memory_reserved()/2**20))


if __name__=="__main__":
    run(*sys.argv[1:])
