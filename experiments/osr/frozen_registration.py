"""Support-only five-shot state for frozen per-packet measurements."""
import numpy as np
from experiments.pamf_phase2_practical.io import require

STAGES=(6,11,16,26)


class RegisteredBank:
    """Subclasses bind their measurement, calibration and score functions at definition time."""
    def __init__(self):
        self.names=self.ids=()
        self.values=np.empty((0,5,self.width))
        self.errors=np.empty((0,5,self.aux))
        self.space=None

    def register(self,iq,names,ids,*,space):
        names,ids=tuple(names),tuple(ids)
        n=len(self.names)+len(names)
        require(space and self.space in (None,space) and names and n in STAGES and
                (0,*STAGES[:-1])[STAGES.index(n)]==len(self.names) and
                len(set(self.names+names))==n and len(ids)==len(iq)==5*len(names)
                and len(set(self.ids+ids))==5*n,"Wrong enrollment or stale observations")
        x,e=self.measure(iq)
        values=np.concatenate((self.values,x.reshape(-1,5,self.width)))
        errors=np.concatenate((self.errors,e.reshape(-1,5,self.aux)))
        model,info=self.calibrate(values,errors)
        self.values,self.errors,self.model=values,errors,model
        self.names+=names
        self.ids+=ids
        self.space=space
        return info

    def save(self,file):
        with file.open("xb") as stream:
            np.savez(stream,version=self.version,space=self.space,names=self.names,ids=self.ids,
                     values=self.values,errors=self.errors)

    @classmethod
    def load(cls,file,names,ids,*,space):
        n=len(names)
        with np.load(file,allow_pickle=False) as z:
            x,e=z["values"],z["errors"]
            require(str(z["version"])==cls.version and space and space==str(z["space"]) and n in STAGES and
                    tuple(names)==tuple(z["names"]) and tuple(ids)==tuple(z["ids"]) and
                    len(set(names))==n and len(set(ids))==len(ids)==5*n and
                    x.shape==(n,5,cls.width) and e.shape==(n,5,cls.aux) and np.isfinite(x).all()
                    and np.isfinite(e).all(),"Stale support measurement state")
        obj=cls()
        obj.model=obj.calibrate(x,e)[0]
        obj.values,obj.errors=x,e
        obj.names,obj.ids,obj.space=tuple(names),tuple(ids),space
        return obj

    def verify(self,iq,name,margin,*,space,method=None):
        method=self.primary if method is None else method
        require(space and space==self.space and name in self.names and method in self.methods
                and iq.shape==self.input_shape and np.isfinite(margin),"Wrong observation, rule or name")
        r=self.scores(self.model,*self.measure(iq[None]))[0,self.names.index(name),self.methods.index(method)]
        result=float(self.combine(margin,r))
        return dict(candidate=name,accepted=result>=0,output=name if result>=0 else None,margin=result)
