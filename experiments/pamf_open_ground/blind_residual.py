"""Use unlabeled source packets only as centered nuisance residuals for virtual ground radios."""
import math
import numpy as np
import torch

from .source import require, RXS, DAYS
from .worker import array
from .virtual import normalize

SEED=2027010244
CUT=.95
PLANS={f'{style}U{kind}{weight}_e75':[kind=='Pair',weight=='Full']
       for kind in ('Single','Pair') for style in ('tone','field') for weight in ('Lite','Full')}
SCREENS={k:['field' if k.startswith('field') else 'tone','Flip',1. if v[1] else 1/16,16] for k,v in PLANS.items()}
FIELDS={'rx_i','day_i','eq_i','sig_i','base_index','domain','ids'}


def blind_metadata(meta,ids):
    require(set(meta.files)==FIELDS and len(ids)==56700 and list(meta['ids'])==ids,
            'Use only the original F0 unlabeled cache without transmitter truth')
    rx,day=meta['rx_i'],meta['day_i']
    require(rx.shape==day.shape==(56700,), 'Incorrect U metadata')
    groups=np.full(len(rx),-1,dtype=np.int64)
    for i,(receiver,date)in enumerate((r,d)for r in RXS for d in DAYS):
        groups[(rx==receiver)&(day==date)]=i
    require(groups.min()==0 and np.bincount(groups).tolist()==[3780]*15,'Unknown U receiver/day cells')
    return groups


def group_pool(groups,proposal,confidence):
    """Shuffle each predicted transmitter within its original receiver and date."""
    require(groups.shape==proposal.shape==confidence.shape==(56700,) and np.isfinite(confidence).all(),
            'Expected frozen E50 predictions over U')
    rng=np.random.default_rng(SEED)
    index=6*groups+proposal
    groups=[rng.permutation(np.flatnonzero((index==i)&(confidence>=CUT))) for i in range(90)]
    width=min(map(len,groups))//2
    # The 70 slots in a class each need one non-overlapping donor pair.
    require(width>=70, 'Not enough disjoint unlabeled observations for a 70-slot pair map')
    members=np.stack([g[:2*width].reshape(2,width)for g in groups]).reshape(15,6,2,width)
    return members,[len(g)for g in groups]


def remap(members,slots):
    """Rotate within each pseudo-class so a fixed virtual radio never shares noise across its roles."""
    width=members.shape[-1]
    require(members.shape[:3]==(15,6,2) and width>=70 and slots.shape[0]==15 and slots.shape[-1]==26
            and slots.min()>=0 and slots.max()<420 and (np.diff(np.sort(slots,axis=-1),axis=-1)>0).all(),
            'Twenty support and six query draws must be mutually disjoint')
    offset=np.random.default_rng(SEED+1).integers(width,size=slots.shape[:2])
    within=(slots%70+offset[:,:,None])%width
    cell=np.arange(15)[:,None,None]
    return tuple(members[cell,slots//70,side,within] for side in (0,1))


class Noise:
    @torch.no_grad()
    def __init__(self,files,contract,reader,pair):
        require(not reader.training and not any(p.requires_grad for p in reader.parameters()),
                'Only the fixed original teacher may group U')
        with np.load(files/'U_s_metadata.npz',allow_pickle=False) as values:
            group=blind_metadata(values,contract['role_ids']['U_s'])
        x=np.load(files/'U_s_x.npy',allow_pickle=False,mmap_mode='r')
        require(x.shape==(56700,2,256) and x.dtype==np.float32, 'Expected F0 original U signal format')
        device=next(reader.parameters()).device
        self.x=torch.utils.dlpack.from_dlpack(np.array(x,copy=True,order='C')).to(device)
        logits=torch.cat([reader.classify_features(reader.features(z)) for z in self.x.split(128)])
        require(logits.shape==(56700,6) and bool(torch.isfinite(logits).all()), 'Bad U prediction')
        prob,proposed=logits.softmax(1).max(1)
        self.bank,self.counts=group_pool(group,array(proposed),array(prob))
        self.pair=pair
        print('SOURCE_U_RESIDUALS',sum(self.counts),min(self.counts),self.bank.shape[-1],pair,flush=True)

    @torch.no_grad()
    def make(self,draws,cell):
        from .twenty_ground import support_donors
        slots=np.concatenate((draws,support_donors(draws)[:,:,5:]),axis=-1)
        require(slots.shape==(15,1728,26) and cell.shape==(15,6,256),'Unmatched source templates')
        a,b=remap(self.bank,slots)
        x=normalize(torch.complex(self.x[:,0],self.x[:,1]))
        output=x.new_empty((15,1728,26,256))
        def pick(ix):
            return torch.utils.dlpack.from_dlpack(np.ascontiguousarray(ix)).to(x.device)
        for d in range(15):
            first=x[pick(a[d])]
            z=(first-x[pick(b[d])])/math.sqrt(2.) if self.pair else first-cell[d,pick(slots[d]//70)]
            output[d].copy_(z)
        require(bool(torch.isfinite(output).all()),'Bad unlabeled residuals')
        used=int(np.unique(a).size)+(int(np.unique(b).size) if self.pair else 0)
        return output,dict(u_pair=self.pair,u_seed=SEED,u_reads=len(x),u_gate=CUT,u_accepted=sum(self.counts),
                           u_group_min=min(self.counts),u_group_max=max(self.counts),u_width=self.bank.shape[-1],
                           u_unique=used,u_draws=slots.size*(1+int(self.pair)),u_rms=float(output.abs().square().mean().sqrt()))
