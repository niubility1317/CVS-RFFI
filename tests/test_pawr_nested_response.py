import tempfile
from pathlib import Path
import unittest

import torch

from experiments.pamf_lora_main import pawr_split_nested_response as n


class NestedResponseTest(unittest.TestCase):
    def test_subset_refits_match_independent_prediction(self):
        gen=torch.Generator().manual_seed(19)
        a=torch.randn(2,124,32,10,dtype=torch.complex64,generator=gen)
        gram=n.moments(a)
        w=n.solve(gram)
        self.assertEqual(w.shape,(2,32,9,4))
        for col,keep in enumerate(n.SUBSETS):
            selected=list(keep)+[9]
            for i in range(2):
                model=n.f.fit_operator(n.f.moments(a[i,:,:,selected]))
                torch.testing.assert_close(w[i,:,:,col][:,list(keep)],model)
                self.assertFalse(w[i,:,:,col][:,[j for j in range(9) if j not in keep]].any())

    def test_omitted_stages_have_no_influence_at_fixed_reference(self):
        gen=torch.Generator().manual_seed(22)
        states=torch.randn(11,5,256,generator=gen,dtype=torch.complex64)
        x=torch.randn(11,256,generator=gen,dtype=torch.complex64)
        basis=n.f.eigenbasis(x)
        w=n.solve(n.moments(n.statistics(states,x,basis)))
        for j in (2,4):
            z=states[:,j]
            ref=n.proposals(states,z,basis,w)
            for sl,restricted in ((slice(1,3),2),(slice(3,5),1)):
                swap=states.clone()
                swap[:,sl]=states[:,sl].roll(1,0)
                other=n.proposals(swap,z,basis,w)
                torch.testing.assert_close(ref[:,[0,restricted]],other[:,[0,restricted]])
                self.assertFalse(torch.allclose(ref[:,4],other[:,4]))
        y,active=n.scaled(ref,z,torch.ones(len(z),dtype=torch.bool))
        self.assertTrue(active.any())
        expected=.003*n.rms(z)*active
        torch.testing.assert_close(n.rms(y),expected[:,None].expand(-1,7))
        self.assertLess(n.u.correlation(y[:,-1],1j*z).real.abs().max().item(),1e-5)

    def test_side_and_missing_window(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertRaises(FileNotFoundError,n.p.comparator,Path(folder),'wisig')
        ref=torch.ones(2,256,dtype=torch.complex64)
        piece=ref.clone()
        piece[0]=0.
        restored,missing=n.matched(piece,ref)
        self.assertEqual(missing.tolist(),[True,False])
        torch.testing.assert_close(restored[1],ref[1])
