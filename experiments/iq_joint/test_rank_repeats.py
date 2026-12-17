import unittest
from unittest.mock import patch
import numpy as np
import torch
import bindings as b
from panel import SCREEN_ARMS
from predict import modes
from rank_repeats_run import ARMS,first,group,metadata,classify,run
from pair_rank import RankHead


class SharedRanking(unittest.TestCase):
    def test_identical_choices_one_reader_call(self):
        y=torch.randn(5,256,dtype=torch.complex64)
        c=torch.randn(5,9,256,dtype=torch.complex64)
        i=torch.tensor([1,2,0,5,2])
        j=i.clone()
        j[1]=3
        def read(ref,t,side):
            return t.real[:,:6].argmax(1)
        with patch("rank_repeats_run.decide",side_effect=read) as d:
            v=classify(y,c,[i,i.clone(),j,i],None,lambda x:x,"wisig")
            self.assertEqual(d.call_count,2)
            for a,k in zip(v,[i,i,j,i],strict=True):
                signal=c[torch.arange(5),k]
                np.testing.assert_array_equal(a[:,0],y.real[:,:6].argmax(1).tolist())
                np.testing.assert_array_equal(a[:,1],signal.real[:,:6].argmax(1).tolist())
                torch.testing.assert_close(torch.tensor(a[:,2]),(signal-y).norm(dim=1)/y.norm(dim=1))

    def test_no_cross_group_or_seed(self):
        self.assertEqual(len(set(ARMS)),32)
        self.assertEqual(len({first(k) for k in ARMS}),8)
        for k in ARMS:
            self.assertEqual(len(group(k)),4)
            self.assertIn(k,group(k))
            self.assertIn(k,SCREEN_ARMS)
            self.assertEqual(modes(k),["raw","restored"])
            self.assertEqual({first(q) for q in group(k)},{first(k)})
            self.assertEqual({metadata("lora",q)["seed"] for q in group(k)},
                             {2026122103+int(k[-1]=="C")})
            self.assertEqual(metadata("wisig",k)["updates"],1200 if first(k)==k else 0)
        for key in ("PR1","PR16B","PR1B","PR-1C"):
            with self.assertRaises(ValueError):
                run("predict","wisig",key)
        with self.assertRaises(ValueError):
            run("score","lora","PR0B")
        with patch.object(b,"read",return_value=metadata("wisig","PR4B")):
            from pair_rank_run import fit_or_bind
            for side,key in (("lora","PR5B"),("wisig","PR5C"),("wisig","PR1B")):
                with self.assertRaises(ValueError):
                    fit_or_bind(side,key[:-1],b.RUNS/key,definition=metadata,stage=key)

    def test_selection_uses_shared_scores_only(self):
        for lead in ("PR0B","PR4B","PR8C","PR12C"):
            ctx=torch.randn(4,16,27)
            local=torch.randn(4,8,16,7)
            common=RankHead(lead[:-1])
            v=common(ctx,local)
            for key in group(lead):
                head=RankHead(key[:-1])
                p=head.select(v,ctx[:,0,-1])
                head.load_state_dict(common.state_dict())
                torch.testing.assert_close(p,head.choice(ctx,local))
