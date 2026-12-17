import unittest
import torch
from multi_direction import ARMS,Recovery,Analysis,FieldNet,config,group,first,select,objective,balanced
from multi_direction_run import run,metadata,paired_targets,candidates
from panel import SCREEN_ARMS
from predict import modes


class MultipleTests(unittest.TestCase):
    def test_separation_and_ownership(self):
        self.assertEqual(sum((group(k) for k in ARMS[::4]),()),ARMS)
        for k in ARMS:
            self.assertIn(k,SCREEN_ARMS)
            self.assertEqual(modes(k),["raw","restored"])
            for side in ("wisig","lora"):
                m=metadata(side,k)
                self.assertEqual(m["updates"],2400 if k==first(k) else 0)
                self.assertEqual(m["reader_seed"],2026092701 if side=="wisig" else 2026092702)
                self.assertTrue(m["teacher"] and m["g_updated"])
                self.assertFalse(m["f_updated"] or m["target_reads"] or m["U_label_reads"])
                for name in ("field_bank","paired_bank","bank","parent"):
                    self.assertIn("/"+side+"/",m[name]+"/")
        for args in (("smoke","target"),("score","lora","MDR0"),("train","wisig","MDR1"),
                     ("predict","lora","DGR4"),("predict","wisig","MDR32")):
            with self.assertRaises(ValueError):
                run(*args)

    def test_exact_sign_and_response(self):
        waves=torch.randn(9,8,256,dtype=torch.complex64)
        scale=torch.rand(9,1)+.1
        dsp=Analysis(256)
        target=paired_targets(dsp,waves,scale)
        torch.testing.assert_close(target[:,0],dsp(waves[:,6]))
        torch.testing.assert_close(target[:,1],dsp(waves[:,7]*scale))
        waves[:,6:]=0
        self.assertEqual(int(torch.count_nonzero(paired_targets(dsp,waves,scale))),0)

    def test_equal_class_mass_for_unbalanced_groups(self):
        labels=torch.tensor([0,0,0,1,1,2])
        loss=torch.tensor([0.,1.,2.,8.,10.,91.])
        mask=torch.tensor([1,1,1,1,1,0],dtype=torch.bool)
        self.assertAlmostEqual(float(balanced(loss,mask,labels)),5.,places=5)
        self.assertEqual(float(balanced(loss,mask&False,labels)),0.)

    def test_scale_choices_and_identity(self):
        z=torch.randn(9,256,dtype=torch.complex64)
        d=torch.randn(9,4,256,dtype=torch.complex64)
        size=torch.full((9,),-4.)
        p=torch.rand(9)
        w=torch.randn(9,4).softmax(1)
        after=select("selective",z,d,p,size,w)
        torch.testing.assert_close(after[p<.5],z[p<.5])
        for key in ("equal","winner","mixture"):
            u=select(key,z,d,p,size,w)
            torch.testing.assert_close((u-z).norm(dim=1)/z.norm(dim=1),p*size.exp())
            torch.testing.assert_close(u[:1],select(key,z[:1],d[:1],p[:1],size[:1],w[:1]))
        alternatives=candidates(z,d,size)-z[:,None]
        self.assertEqual(alternatives.shape,(9,16,256))
        torch.testing.assert_close(alternatives[:,::4],-alternatives[:,2::4])
        torch.testing.assert_close(alternatives[:,3::4],2*alternatives[:,2::4])

    def test_paired_gradient_and_empty_strata(self):
        for key,need in (("MDR0",torch.zeros(100,dtype=torch.bool)),
                         ("MDR28",torch.arange(100)%3==0),("MDR12",torch.ones(100,dtype=torch.bool))):
            x=torch.randn(100,1,2,256)
            n=FieldNet()
            pred=n(x,x.flip(-1))
            physical=torch.randn(100,2,1,2,256) if config(key)["simulate"] else None
            loss,report=objective(pred,x,need,-torch.rand(100),torch.ones(100),
                                      torch.arange(100)%6,physical,config(key))
            loss.backward()
            self.assertTrue(report.isfinite().all())
            self.assertEqual(bool(report[-1]),config(key)["simulate"])
            self.assertTrue(all(p.grad is None or p.grad.isfinite().all() for p in n.parameters()))

    def test_single_input_only(self):
        with self.assertRaises(ValueError):
            Analysis(256)(torch.ones(8,8192,dtype=torch.complex64))
        with self.assertRaises(TypeError):
            Recovery("MDR0",256)(torch.ones(2,256),torch.ones(2,256))
