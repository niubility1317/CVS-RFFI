import unittest
import torch
from direction_access import decisions,twins,run


class AccessTests(unittest.TestCase):
    def test_positive_and_negative_union(self):
        p=torch.tensor([False,False,False,False,True])
        old=torch.tensor([False,True,False,False,False])
        g=torch.zeros((5,4,4),dtype=torch.bool)
        g[0,2,0]=True
        g[1,3,1]=g[1,2,0]=True
        g[2,1,2]=g[2,3,3]=True
        free=torch.zeros_like(g[:,:,0])
        free[1,3]=free[3,2]=free[4,2]=True
        route=torch.tensor([2,1,0,2,2])
        m=decisions(p,old,g,free,torch.tensor([True,False,False,True,False]),route)
        for k,v in dict(any_grid=3,reverse_required=1,step_required=1,full=1,
                        new_only=2,new_mix=1,route_gap=1,winner_fix=1,
                        forced_miss=2,gate_only=1,avoidable_mix=1,mix_outside=1).items():
            self.assertEqual(int(m[k].sum()),v,k)
        with self.assertRaises(ValueError):
            decisions(p,old,g[:,:2],free,p,route)

    def test_same_channel_exchange(self):
        g=torch.zeros((4,4,4),dtype=torch.bool)
        h=g.clone()
        g[:,0,2]=True
        h[0,0,1]=h[1,1,2]=h[2,0,2]=True
        p=torch.tensor([False,False,False,False])
        q=torch.tensor([False,False,False,True])
        out=twins((g,p,p.long()),(h,q,q.long()))
        for k,v in dict(both_possible=3,no_common=2,no_common_expert=1,no_common_scale=1,
                        reverse_effect=1,changed_prior=1).items():
            self.assertEqual(int(out[k].sum()),v,k)

    def test_no_test_or_train_entry(self):
        for pair in (("train","wisig"),("predict","lora"),("clean","lora"),("smoke","unknown")):
            with self.assertRaises(ValueError):
                run(*pair)
