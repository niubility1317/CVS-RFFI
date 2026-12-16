"""Same source draws, either ordinary rotation, hard replay or independent hard realizations."""
import numpy as np
import torch
import bindings as b
import hard_draws as fresh
from many_render import original_layout
from observable_run import TwoVisits
from path_n5_run import load_trace


def codes_for(anchors,levels,counts,clean,new,mild_start):
    """First two slots in each four-corruption cycle are low urban and low suburban."""
    n=counts[anchors,None]+np.cumsum(~clean,axis=1)-1
    n=np.maximum(n,0)
    block,pos=n//4,n%4
    # The third position rotates over the four milder environments.
    other=(mild_start[anchors,None]+block)%4
    level=np.where(pos==2,other%2,2)
    kind=np.where(pos==2,other//2,(pos!=1).astype(int))
    # In the 12-draw bank the two realizations of a scene are three slots apart.
    low_index=np.where(pos==1,block,2*block+(pos==3))
    original=np.where(pos==2,(block//4)%2,low_index%2)
    slots=(level-levels[anchors,None])%3+3*original
    code=2*slots+kind
    if new:
        # After the first six extra observations for L, rotate back to the old bank.
        code=np.where((pos!=2)&(block<2),12+2*kind+low_index,code)
    return np.where(clean,-1,code)


class Replay(TwoVisits):
    def __init__(self,mates,nL,side,seed,src,strategy,*,levels=None,extra=None):
        super().__init__(mates,nL,side,True,extra=extra,seed=seed)
        if strategy not in ("uniform","replay","fresh","balanced_new"):
            raise ValueError("Unknown draw strategy")
        self.strategy=strategy
        if levels is None:
            if side=="wisig":
                groups=np.load(src/"receiver.npy",allow_pickle=False)
            else:
                rl=b.roles(side,"L_s")[1]
                ru=b.roles(side,"U_s")[1]
                keep=np.setdiff1d(np.arange(len(ru)),b.held_ids(side))
                groups=np.concatenate([rl,ru[keep]])
            partners,levels=original_layout(groups,nL)
            if not np.array_equal(partners,mates):
                raise ValueError("Source packet ordering differs")
            self.trace=load_trace(side,len(mates))
            if strategy in ("fresh","balanced_new"):
                self.fresh,self.fresh_trace=fresh.read_hard(side,src,len(mates))
        self.levels=levels
        self.draw_count=np.zeros(len(mates),dtype=np.int64)
        self.mild_start=np.random.default_rng([seed,451]).integers(4,size=len(mates))
        self.seen=np.zeros((len(mates),18),dtype=np.int32)
        self.scenes=(levels[:,None]+np.arange(12)[None,:]//2)%3+3*(np.arange(12)[None,:]%2)
        self.scenes=np.column_stack([self.scenes,np.broadcast_to([2,2,5,5,5,5],(len(mates),6))])

    def choose(self,half):
        chosen,slots,clean=super().plan(half)
        nh=len(chosen)//2
        anchors=chosen[:nh]
        if self.strategy in ("uniform","balanced_new"):
            code=np.where(clean[:nh],-1,slots[:nh]*2+np.arange(2))
            if self.strategy=="balanced_new":
                # The two columns are suburban and urban. Keep every original
                # scene and clean location; replace at most two/four low draws.
                for col,(start,stop) in enumerate(((12,14),(14,18))):
                    old=code[:,col]
                    count=self.seen[anchors,start:stop].sum(1)
                    change=(old>=0)&(self.scenes[anchors,old]==2+3*col)&(count<stop-start)
                    code[change,col]=start+count[change]
        else:
            code=codes_for(anchors,self.levels,self.draw_count,clean[:nh],self.strategy=="fresh",self.mild_start)
        active=code>=0
        np.add.at(self.seen,(np.broadcast_to(anchors[:,None],code.shape)[active],code[active]),1)
        self.draw_count[anchors]+=active.sum(1)
        return np.repeat(chosen,2),np.tile(code.ravel(),2)

    def __call__(self,bank,mates,nL,rng,half,side):
        if side!=self.side or len(bank)!=len(self.mates) or nL!=self.nL:
            raise ValueError("Incompatible replay source")
        ids,code=self.choose(half)
        x=bank[ids,0]
        clean=code<0
        tags=np.zeros((len(ids),x.shape[1]//64,16),np.float32)
        v=np.empty((len(ids),2,x.shape[1]),np.complex64)
        old=(code>=0)&(code<12)
        slot,kind=code//2,code%2
        first=old&(slot==0)
        extra=old&(slot!=0)
        v[first]=bank[ids[first,None],1+2*kind[first,None]+np.arange(2)]
        v[extra]=self.extra[ids[extra],slot[extra]-1,kind[extra]]
        tags[old]=self.trace[ids[old],slot[old],kind[old]]
        new=code>=12
        if new.any():
            v[new]=self.fresh[ids[new],code[new]-12]
            tags[new]=self.fresh_trace[ids[new],code[new]-12]
        if clean.any():
            v[clean]=x[clean,None]
            tags[clean,:,0]=1
            tags[clean,:,11]=(abs(x[clean].reshape(int(clean.sum()),-1,64))**2).mean(-1)
        y=b.tensor(v[:,0])
        offset=torch.tensor(((~clean)&(side=="wisig")).astype(int).tolist(),device=y.device)
        trace=torch.frombuffer(bytearray(tags.tobytes()),dtype=torch.float32).reshape(*tags.shape).cuda()
        return ids,b.tensor(x),y,b.tensor(v[:,1]),offset,trace

    def coverage(self):
        result=super().coverage()
        idx=np.flatnonzero(np.arange(len(self.mates))<self.mates)
        for role,ids in (("L",idx[idx<self.nL]),("U",idx[idx>=self.nL])):
            r=result[role]
            visits=self.seen[ids]
            unique=(visits>0).sum(1)
            levels=self.scenes[ids]
            counts=[int(2*visits[levels==i].sum()) for i in range(6)]
            r.update(unique=int(2*unique.sum()),min_views=int(unique.min()),full=int(2*(unique==(18 if self.strategy in ("fresh","balanced_new") else 12)).sum()),
                     scenes=counts,new_inputs=int(2*visits[:,12:].sum()),
                     new_unique=int(2*(visits[:,12:]>0).sum()),
                     min_low_suburban=int((visits*(levels==2)).sum(1).min()),
                     min_low_urban=int((visits*(levels==5)).sum(1).min()))
            if sum(counts)!=r["corrupt"]:
                raise ValueError("Incorrect exposure")
        return result
