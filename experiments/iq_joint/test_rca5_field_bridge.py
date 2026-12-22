import unittest
from unittest.mock import patch
import torch
from torch import nn

import rca5_field_bridge_run as r


class TestFieldPrune(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(815)

    def test_pruned_coordinates(self):
        pair = nn.Sequential(nn.Linear(9,16),nn.SiLU(),nn.Linear(16,4))
        score = pair[0].weight.norm(dim=1)*pair[2].weight.norm(dim=0)
        x = torch.randn(8,9)
        h = pair[1](pair[0](x))
        h[:,score.argsort()[:10]] = 0.
        trimmed = r.q.trim(pair,6)
        self.assertEqual(trimmed[0].out_features,6)
        torch.testing.assert_close(trimmed(x),pair[2](h))

    def test_export_and_authority(self):
        for k in ("BTF0","BTF1","BTF23"):
            side = "wisig"
            raw = r.q.DecisionBridge(r.q.CONFIG[k][0],256)
            slim = r.q.FieldBridge(k,256,raw.state_dict())
            origin = dict(side=side,parent="RCA5.pt",parent_key="RCA5",seed=10,steps=4800,
                          family=0,U_label_reads=0,target_reads=0,f_updated=False,**r.size(raw))
            path = r.ROOT/"origin"
            meta = dict(origin,key=k,recipe=list(r.q.CONFIG[k]),new_steps=0,
                        frozen_fit=str(path/"final.pt"),**r.size(slim))
            with patch.object(r,"inherited",return_value=(path,origin)):
                r.validate(side,k,meta)
                for err in (dict(side="lora"),dict(steps=0),dict(target_reads=1),dict(recipe=[]),
                            dict(parameters=origin["parameters"]),dict(new_steps=10)):
                    with self.assertRaises(ValueError):
                        r.validate(side,k,dict(meta,**err))
            clone = r.q.FieldBridge(k,256)
            clone.load_state_dict(slim.state_dict(),strict=True)
            self.assertFalse(any(t.requires_grad for t in clone.parameters()))

    def test_all_keys_and_roots(self):
        tasks = r.tasks()
        self.assertEqual(len(set(t[0] for t in tasks)),84)
        self.assertEqual(len(set(r.q.CONFIG.values())),24)
        for side in r.b.SIDES:
            for group in range(8):
                row = side+"-predict-G"+str(group)
                self.assertEqual([t[2][-1] for t in tasks if t[3]==[row]],list(r.q.group_keys(group)))
        self.assertTrue(all(f.is_relative_to(r.ROOT) for t in tasks for f in t[4]))
