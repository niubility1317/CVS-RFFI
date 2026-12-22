"""Control the TC1 displacement and the terminal edit separately within each BLR fit."""
import torch

import btl1_residual as base
from panel import BTL_SPLIT_ARMS as KEYS

PARENT = base.PARENT
# In each tuple, the first factor controls the core and the second the residual.
GAINS = ((1.,.60),(1.,1.4),(1.15,.75),(1.15,1.35),(1.25,.5),(1.25,1.))
CONFIG = dict(zip(KEYS,(
    (center,a,b) for center in base.KEYS[1::3] for a,b in GAINS
),strict=True))


def group_keys(group):
    if group not in range(8):
        raise ValueError("Unexpected split group")
    return KEYS[group*6:group*6+6]


def apply(components,recipe):
    out,obs,z,_,_ = components
    _,a,b = recipe
    return obs+a*(z-obs)+b*(out-z)


class SplitStudent(base.Student):
    def __init__(self,key,n):
        self.recipe = CONFIG[key]
        super().__init__(self.recipe[0],n)

    def forward(self,y):
        if y.ndim!=2 or y.size(1)!=self.n or y.dtype!=torch.complex64:
            raise ValueError("Wrong packet geometry")
        return apply(self.run(y,*self.core.observe(y)),self.recipe)


@torch.no_grad()
def grouped(models,y):
    model = next(iter(models.values()))
    if any(m.recipe!=CONFIG[k] or m.recipe[0]!=model.recipe[0] for k,m in models.items()):
        raise ValueError("Only the same frozen fit can share a forward pass")
    components = model.run(y,*model.core.observe(y))
    return {k:apply(components,m.recipe) for k,m in models.items()}
