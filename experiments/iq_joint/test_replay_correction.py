import unittest
import torch
import replay_correction_run as r
from predict import modes


class ReplayTests(unittest.TestCase):
    def test_receiver_conditional_masses_and_draws(self):
        ids=torch.arange(400).repeat_interleave(25)
        code=torch.arange(25).repeat(400)
        rx=ids//80
        info=torch.stack([ids,rx,code,code%6],1)
        f=torch.stack((code==18,code%6==2,ids%9==0),1)
        def draw(flags,**kw):
            return r.paired.replay_indices(info,flags,True,torch.Generator().manual_seed(9),**kw)
        raw=draw(f)
        s=1.+f.float()@torch.tensor([11.,1.,2.])
        for power in (1.,.5):
            w=torch.full((10000,),torch.nan)
            self.assertTrue(torch.equal(draw(f,importance=w,power=power),raw))
            self.assertTrue(torch.isfinite(w).all())
            self.assertTrue((w[code<6]==w[(code>=18)&(code<24)]).all())
            for i in range(5):
                left=(rx==i)&(code<6)
                right=(rx==i)&(code>=18)&(code<24)
                other=(rx==i)&~(left|right)
                for subset,p in ((left,torch.maximum(s[left],s[right])),(other,s[other])):
                    mass=w[subset]*p/p.sum()
                    torch.testing.assert_close(mass.sum(),torch.tensor(1.))
                    if power==1.:
                        torch.testing.assert_close(mass,torch.full_like(mass,1./len(p)))
            alt=f.clone()
            alt[rx==3]=False
            changed=torch.empty_like(w)
            draw(alt,importance=changed,power=power)
            self.assertTrue(torch.equal(w[rx!=3],changed[rx!=3]))

    def test_fixed_rms_and_missing_direction(self):
        z=torch.randn(4,128,dtype=torch.complex64)
        atoms=torch.randn(4,17,128,dtype=torch.complex64)
        scores=torch.zeros(2,5,4,17,4,2)
        scores[...,1]=1.
        scores[0,:,0:3,1,3,0]=.9
        scores[1,:,[0,2,3],2,0,0]=.8
        scores[1,:,[2,3],3,3,0]=.5
        base=r.m.weights("unit_norm",scores[0],atoms)
        for k in ("IPC4","IPC5","IPC6"):
            out,w=r.choose(k,z,atoms,scores)
            torch.testing.assert_close((out-z).norm(dim=1),(base[:,:,None]*atoms).sum(1).norm(dim=1))
            self.assertTrue(torch.equal(w[1],base[1]))
            self.assertTrue(torch.equal(out[3],z[3]))
            self.assertEqual(bool((w<0).any()),k=="IPC5")

    def test_weight_gradients_excluded_receiver_and_pair(self):
        rx=torch.arange(100)%5
        rx[24:48]=rx[:24]
        obs=torch.randn(100,22,4)
        extra=torch.randn(100,68,4)
        obs[...,0]=(obs[...,0]>0).float()
        extra[...,0]=(extra[...,0]>0).float()
        out=tuple(torch.randn(5,100,*dims,requires_grad=True) for dims in ((17,4,5),(17,4),(4,)))
        weight=torch.ones(100)
        weight[[0,24]]=.2
        def grad(w):
            loss=r.m.objective(out,obs,extra,rx,r.config("IPC16"),importance=w)[0]
            return torch.autograd.grad(loss,out)
        raw=grad(None)
        corrected=grad(weight)
        for base,scaled in zip(raw,corrected):
            self.assertFalse(scaled[rx,torch.arange(100)].any())
            torch.testing.assert_close(scaled,base*weight.view(1,100,*([1]*(base.ndim-2))))

    def test_cross_side_and_ownership(self):
        for k in r.ARMS:
            self.assertEqual(modes(k),["raw","restored"])
            for side in ("wisig","lora"):
                meta=r.metadata(side,k)
                self.assertTrue(meta["control"].endswith("/"+side+"/SIR0/final.pt"))
                self.assertEqual(meta["updates"],2400 if r.first(k)==k else 0)
        for args in (("train","wisig","IPC1"),("predict","both","IPC0"),
                     ("score","lora","IPC0"),("train","wisig","SIR0")):
            with self.assertRaises(ValueError):
                r.run(*args)
