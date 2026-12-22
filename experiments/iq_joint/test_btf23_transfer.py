import unittest
import torch
import btf23_transfer_run as r


class TransferChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(1261)

    def test_projection_and_replay(self):
        q = r.q
        for n in (256,8192):
            src = q.FieldBridge(q.PARENT,n)
            if n==8192:
                # The empty LoRa shell reserves zero-filled calibration buffers.
                dsp = src.decision.parent.library.dsp
                dsp.inv.fill_(1)
                dsp.den.fill_(1)
                dsp.matrix[:384].copy_(torch.eye(384))
                dsp.crop.copy_(torch.arange(1250).expand(8,-1))
            x = torch.randn(3,n,dtype=torch.complex64)
            fit = q.calibrate(src,[x])
            state = src.state_dict()
            for group in ((0,3,4,7) if n==256 else (7,)):
                models = {k:q.Transfer(k,n,state,fit) for k in q.group_keys(group)}
                out = q.grouped(models,x)
                for k,m in models.items():
                    self.assertEqual(r.size(m)["parameters"],r.COUNTS[q.KEYS.index(k)])
                    self.assertFalse(any(p.requires_grad for p in m.parameters()))
                    for i,name in enumerate(("wave","modes")):
                        self.assertEqual(hasattr(m.prior,name),i not in m.missing)
                    torch.testing.assert_close(out[k],m(x))
                k = q.group_keys(group)[-1]
                replay = q.Transfer(k,n)
                replay.load_state_dict(models[k].state_dict(),strict=True)
                torch.testing.assert_close(out[k][:1],replay(x[:1]),atol=.001,rtol=.001)
            if n==256:
                with self.assertRaises(ValueError):
                    q.grouped(dict(models,BTR0=q.Transfer("BTR0",n)),x)
                with self.assertRaises(ValueError):
                    q.Transfer("BTR0",n,state)

    def test_identity_and_completion(self):
        rows = r.tasks()
        self.assertEqual(len(set(job[0] for job in rows)),84)
        self.assertEqual(len(set(r.q.CONFIG.values())),24)
        for s in r.b.SIDES:
            for k in r.q.KEYS:
                obj = r.signature(s,k)
                r.validate(s,k,obj)
                self.assertTrue(1000000<obj["parameters"]<9652820)
                for err in (dict(parent_key="RCA5"),dict(parent="BPD11.pt"),dict(side="wrong"),
                            dict(U_label_reads=1),dict(target_reads=1),dict(new_steps=1),dict(packets=300),
                            dict(recipe=[]),dict(parameters=1),dict(f_updated=True)):
                    with self.assertRaises(ValueError):
                        r.validate(s,k,dict(obj,**err))
            for group in range(8):
                predict = s+"-predict-G"+str(group)
                self.assertEqual([t[2][-1] for t in rows if t[3]==[predict]],list(r.q.group_keys(group)))
        self.assertTrue(all(f.is_relative_to(r.ROOT) for t in rows for f in t[4]))
