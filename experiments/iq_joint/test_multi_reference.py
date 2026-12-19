import unittest
import torch
from torch.nn import functional as F
import multi_reference as m
import multi_reference_run as r


def fake_ids():
    idx=torch.arange(2700)
    slot=idx%18
    scene=torch.tensor([2,5,0,3,1,4,2,5,0,3,1,4,2,2,5,5,5,5])
    return torch.stack((idx//18,idx//540,slot,scene[slot]),1)


class MultiReferenceTests(unittest.TestCase):
    def test_context_controls_do_not_mix_packets_or_self(self):
        ids=fake_ids()
        r.validate_ids(ids)
        s=torch.arange(2700)
        for mode in set(m.TEACHERS)-{"clean"}:
            for j in range(8):
                chosen=r.partners(ids,s,j,mode)
                self.assertEqual(len(chosen),1 if mode=="same_one" else 4)
                self.assertEqual(len(set(i for i,_ in chosen)),len(chosen))
                counts=[]
                for i,t in chosen:
                    self.assertNotEqual(i,j)
                    self.assertTrue(torch.equal(ids[s,:2],ids[t,:2]))
                    if mode.startswith("same_"):
                        self.assertTrue(torch.equal(t,s))
                    elif mode=="within":
                        self.assertTrue((t!=s).all() and (ids[t,3]==ids[s,3]).all())
                    else:
                        self.assertTrue((ids[t,3]!=ids[s,3]).all())
                    counts.append(ids[t,3])
                different=F.one_hot(torch.stack(counts),6).sum(0).gt(0).sum(1)
                self.assertTrue((different==(4 if mode=="many_scene" else 1)).all())
        bad=ids.clone()
        bad[5,0]=74
        with self.assertRaises(ValueError):
            r.validate_ids(bad)
        with self.assertRaises(ValueError):
            r.partners(ids,s,8,"same_one")

    def test_independent_references_and_masked_inputs(self):
        model=m.Assessor()
        for seg in (1,6):
            x=torch.randn(4,4,seg,2,256)
            z=F.normalize(torch.randn(4,4,seg,4,160),dim=-1)
            out=model(x,z)
            masked=out["score"][:,:,2]
            for j in range(3):
                change=x.clone()
                change[:,[0,j+1]]=torch.randn_like(change[:,[0,j+1]])
                torch.testing.assert_close(model(change,z)["score"][:,j,2],masked[:,j])
            torch.testing.assert_close(model(x[:1],z[:1])["ref"],out["ref"][:1],atol=1.e-5,rtol=1.e-4)
            proposal=m.Proposal()
            y=torch.randn(4,256,dtype=torch.complex64)
            wave,level,events=proposal(y,y,y,out["code"])
            self.assertEqual(level.shape,(4,16))
            self.assertEqual(events.shape,(4,4))
            torch.testing.assert_close(wave,y)

    def test_mask_encoding_and_replay_only_singletons(self):
        x=torch.arange(74).float().view(-1,1)
        z=torch.tensor([1,2,4,8,0,15]*12+[1,8])
        y,feat=x,x+1
        memory=r.UniqueReplay()
        fr,d,w=memory.draw(y,feat,z)
        self.assertEqual(memory.count,[12]*4)
        self.assertTrue(torch.equal(fr+1,d))
        self.assertTrue(torch.equal(z[fr[:,0].long()],torch.tensor([1,2,4,8]).repeat_interleave(4)))
        logits=torch.zeros(16,4,2)
        bits=(torch.arange(16)[:,None]>>torch.arange(4))&1
        logits[:,:,0]=bits.float()*2-1
        true=torch.tensor([[2.,1.]]).expand(16,2)
        hits,idx=r.labels(logits,true)
        self.assertTrue(torch.equal(idx,torch.arange(16)))
        torch.testing.assert_close(m.marginals(torch.eye(16)*100.),bits.float(),atol=1.e-5,rtol=1.e-5)

    def test_extra_wave_and_clean_veto(self):
        out=dict(score=torch.ones(2,3,3),events=torch.zeros(2,16),
                 clean=torch.tensor([1.,-1.]),extra=torch.tensor([[0.,5.,0.,0.]]*2))
        v=m.values(out)
        self.assertEqual(m.select("MCR60",v).tolist(),[4,4])
        self.assertEqual(m.select("MCR61",v).tolist(),[0,4])
        self.assertEqual(m.select("MCR63",v).tolist(),[0,4])
        out["extra"]=-out["extra"]
        self.assertEqual(m.select("MCR63",m.values(out)).tolist(),[0,0])

    def test_teacher_loss_shapes_and_source_contracts(self):
        for side,s in (("lora",6),("wisig",1)):
            y=torch.randn(74,4,s,2,256)
            f=F.normalize(torch.randn(74,4,s,4,160),dim=-1)
            ref=f[:,0]
            out=m.Assessor()(y,f)
            loss=r.reference_loss(out,f,f,ref,ref[:72],torch.zeros(74,4,dtype=torch.bool),True)
            self.assertTrue(torch.stack(loss).isfinite().all())
            sum(loss).backward()
            for key in m.ARMS:
                meta=r.metadata(side,key)
                self.assertIn("/"+side+"/CGE16/",meta["sources"][-1])
                self.assertEqual(meta["origin"],m.group(key)[0])
                self.assertEqual(meta["choices"],5)
                self.assertEqual(meta["reader_seed"],2026092701 if side=="wisig" else 2026092702)
                self.assertFalse(meta["U_label_reads"] or meta["target_reads"] or meta["f_updated"])
