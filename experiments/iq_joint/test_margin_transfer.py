import unittest
import torch
import margin_transfer as m
import margin_transfer_run as r
from direction_student import Analysis
from predict import modes


class TransferTests(unittest.TestCase):
    def test_paired_index_and_invalid_channels(self):
        q=torch.tensor([[i,i%5,k,(k%18)%6 if k<36 else -1] for i in range(150) for k in range(37)])
        x=q[torch.randperm(len(q))]
        left,right,clean=r.paired_indices(x)
        self.assertEqual(len(clean),150)
        self.assertTrue(torch.equal(x[left,0],x[right,0]))
        x[right[0],3]+=1
        with self.assertRaises(ValueError):
            r.paired_indices(x)
        rows=r.batches((torch.arange(21600),torch.arange(21600,43200),torch.arange(43200,44400)),
                       torch.Generator().manual_seed(4))
        self.assertEqual(rows.unique().numel(),44400)
        self.assertTrue(torch.equal(rows[:,:144]+21600,rows[:,144:288]))

    def test_packet_independent_observables(self):
        a=torch.randn(5,256,dtype=torch.complex64)
        edits=m.signed(torch.randn(5,3,256,dtype=a.dtype)*.01)
        self.assertTrue(torch.equal(edits[:,::2],-edits[:,1::2]))
        ctx=torch.randn(5,m.CONTEXT)
        dsp=Analysis(256)
        x,d=m.describe(ctx,a,edits,dsp)
        x0,d0=m.describe(ctx[:1],a[:1],edits[:1],dsp)
        torch.testing.assert_close(x[:1],x0)
        torch.testing.assert_close(d[:1],d0)
        self.assertEqual(x.shape,(5,m.STATE))
        self.assertEqual(d.shape,(5,6,m.LOCAL))

    def test_reference_events_and_veto(self):
        label=torch.tensor([[2.,1.]]).repeat(4,1)
        logits=label[:,None].repeat(1,7,1)
        logits[1,0]=logits[2,1]=torch.tensor([0.,1.])
        logits[3,1:]=torch.tensor([0.,1.])
        h=torch.randn(4,7,160)
        target=r.targets(logits,h,label,h[:,0])
        self.assertEqual(r.packet_status(target[:,:,0]).tolist(),[0,1,2,3])
        self.assertTrue(target[1,0,1]>0 and target[2,0,1]<0)
        scores=torch.zeros(5,2,6,4)
        scores[:,:,1,0]=.2
        scores[:,:,0,0]=.1
        scores[:,0,:,2]=1.
        scores[:,1,:,3]=1.
        self.assertEqual(m.select("MTR14",scores).tolist(),[2,0])
        self.assertEqual(m.select("MTR15",scores).tolist(),[1,0])
        self.assertEqual(m.select("MTR12",scores*0).tolist(),[0,0])

    def test_fold_mask_and_lawful_side(self):
        net=m.Response()
        x=torch.randn(10,m.STATE)
        d=torch.randn(10,6,m.LOCAL)
        truth=torch.zeros(10,6,4)
        truth[0,0,0]=1.
        truth[1,3,0]=2.
        loss,_=r.objective(net(x,d),truth,torch.zeros(10,16),torch.zeros(10,dtype=torch.long),
                           truth,m.config("MTR14"))
        loss.backward()
        self.assertTrue(all(p.grad[0].abs().max()==0 for p in net.parameters()))
        self.assertGreater(net.edit.weight.grad[1].norm().item(),0.)
        for key in m.ARMS:
            self.assertEqual(modes(key),["raw","restored"])
            for side in ("lora","wisig"):
                v=r.metadata(side,key)
                self.assertFalse(v["U_label_reads"] or v["target_reads"] or v["f_updated"])
                self.assertTrue(all('/'+side+'/' in p for p in v["sources"]))
                self.assertEqual(v['updates'],2400 if key==m.first(key) else 0)
        for args in [('train','lora','MTR1'),('score','lora','MTR0'),('predict','both','MTR0')]:
            with self.assertRaises(ValueError):
                r.run(*args)
