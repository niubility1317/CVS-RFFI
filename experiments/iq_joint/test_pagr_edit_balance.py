import unittest
from unittest.mock import patch
import torch
import pagr_edit_balance_run as r
from predict import SCREEN_ARMS, modes


class BalanceTests(unittest.TestCase):
    def test_lcf_only_root_and_scoring(self):
        import pagr_lcf_gain_run as lcf
        rows = lcf.tasks()
        self.assertEqual(len(rows),122)
        self.assertTrue(all(f.is_relative_to(lcf.ROOT) for row in rows for f in row[4]))
        self.assertEqual(len(set(lcf.PLANS)),48)
        self.assertFalse(set(lcf.PLANS).intersection(r.q.PLANS))
        self.assertEqual(set(k[0] for k in lcf.CONFIG.values()),{"PGD0"})
        self.assertEqual(tuple(k for g in range(6) for k in lcf.group_keys(g)),lcf.KEYS)
        for key in lcf.KEYS:
            self.assertIn(key,SCREEN_ARMS)
            self.assertEqual(modes(key),["raw","restored"])
        with self.assertRaises(ValueError):
            lcf.group_keys(6)

    def test_matrix(self):
        rows = r.tasks()
        deps = {x[0]:x[3] for x in rows}
        self.assertEqual(len(rows),242)
        self.assertEqual(len(deps),len(rows))
        self.assertEqual(len(set(r.q.PLANS)),32)
        for i,key in enumerate(r.q.KEYS):
            self.assertIn(key,SCREEN_ARMS)
            self.assertEqual(modes(key),["raw","restored"])
            self.assertEqual(r.q.CONFIG[key][0],r.q.SOURCES[i//32])
            for s in r.b.SIDES:
                self.assertEqual(deps[f"{s}-score-{key}"],[f"{s}-predict-G{i//8}"])
                self.assertEqual(deps[f"{s}-predict-G{i//8}"],[f"{s}-fit-G{i//8}"])

    def test_reject_wrong_center_and_ancestry(self):
        side = "lora"
        k = r.q.KEYS[0]
        old = dict(r.parent.signature(side,"PGD0"),parameters=559019,real_scalars=727595,
                   frozen_fit="center",calibration_count=62400,new_steps=0,state_bytes=2910380,file_bytes=1)
        path = r.parent.ROOT/side/"PGD0"
        new = dict(old,key=k,recipe=list(r.q.CONFIG[k]),recipe_origin=old["recipe"],
                   source_export=str(path/"final.pt"))
        with patch.object(r,"inherited",return_value=(path,old)):
            r.validate(side,k,new)
            for bad in (dict(recipe=[]),dict(parent_key="RCA5"),dict(center="C2"),dict(frozen_fit="other"),
                        dict(side="wisig"),dict(target_reads=1),dict(new_steps=1),dict(U_label_reads=1)):
                with self.assertRaises(ValueError):
                    r.validate(side,k,dict(new,**bad))

    def test_independent_edits(self):
        torch.manual_seed(112)
        layer = torch.nn.Linear(75,4)
        x = torch.randn(3,75)
        v = torch.randn(3,4,256,dtype=torch.complex64)
        y = torch.randn(3,256,dtype=torch.complex64)
        data = (y,v,x,None)
        base = r.q.adaptive.render(data,layer,("PGD0",1.,1.4,.5))
        split = r.q.render(data,layer,("PGD0",1.,1.4,1.4,.5))
        torch.testing.assert_close(base,split,rtol=0,atol=0)
        changed = r.q.render(data,layer,("PGD0",1.,1.3,1.8,.5))
        torch.testing.assert_close(changed-base,-.1*v[:,2]+.4*v[:,3])
