import unittest
import torch
from torch import nn
import frame_guard as q
import frame_guard_run as r
import rec_dispatch as d


class Tests(unittest.TestCase):
    def test_synthesis_and_guidance(self):
        torch.set_num_threads(2)
        torch.manual_seed(6)
        for n in (256,8192):
            x = torch.randn(5,n,dtype=torch.complex64)
            y = x+.3*torch.randn_like(x)
            model = q.Recovery("SFQ3",nn.Identity(),n)
            for frame in model.frames:
                torch.testing.assert_close(frame.synthesis(frame.analysis(y)),y)
            torch.testing.assert_close(model(y),y)
            reader = lambda t: t[:,:6].real
            for key in q.KEYS:
                model.zero_grad(set_to_none=True)
                scores = reader if key!="SFQ0" else None
                loss,_ = q.objective(key,model(y),x,y,reader(x),reader(y),scores,y,2)
                loss.backward()
                self.assertGreater(torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True),0)
            with torch.no_grad():
                for f in model.frames:
                    f.readout[-1].bias.fill_(1.)
                z = model(y)
                torch.testing.assert_close(z[:1],model(y[:1]),rtol=.001,atol=.001)
                self.assertTrue(((q.rms(z-y)/q.rms(y))<=.08001).all())
                with self.assertRaises(ValueError):
                    model(y.real)
                with self.assertRaises(ValueError):
                    model(y[:,:-1])

    def test_receiver_pairing(self):
        item = dict(ids=torch.arange(300))
        rx = item["ids"]%5
        train,held = r.split(item,rx,4)
        joined = []
        for ix,pack in r.batches(train,torch.Generator().manual_seed(r.SEED)):
            self.assertFalse(torch.isin(pack,held).any())
            self.assertTrue(torch.equal(ix[:12]+1800,ix[12:24]))
            self.assertTrue(torch.equal(ix[:12]//6,pack[12:24]))
            self.assertTrue(torch.equal(ix[-2:]-3600,pack[-2:]))
            joined.append(ix)
        self.assertEqual(torch.cat(joined).unique().numel(),3120)
        item["ids"][0] = 1
        with self.assertRaises(ValueError):
            r.split(item,rx,4)
        with self.assertRaises(ValueError):
            r.signature("wisig","RPG3")

    def test_precedence(self):
        cards = {i:(str(i),1000) for i in range(8)}
        cards[4] = ("4",12000)
        cards[1] = ("1",11000)
        live = dict(REC=dict(reservations=[dict(gpu=4,pid=23,peak_mib=6500)]))
        self.assertEqual(d.choices(cards,{},live,5000),[1])
        live["OSR"] = dict(jobs=[dict(status="READY",peak_mib=7400)])
        self.assertEqual(d.choices(cards,{},live,5000),[])
        self.assertEqual(d.choices(cards,{("4",23):6200},live,5000),[4])
        live["OSR"]["jobs"][0]["peak_mib"] = 13000
        self.assertEqual(d.choices(cards,{},live,5000),[])
        live["OSR"]["jobs"][0].update(status="RESERVED",gpu=1)
        self.assertEqual(d.choices(cards,{},live,5000),[])
        done = set()
        for name,mode,args,deps,files in r.tasks():
            self.assertNotIn(name,done)
            self.assertTrue(set(deps)<=done)
            if mode=="score":
                self.assertEqual(deps,[name.replace("-score-","-predict-")])
            done.add(name)
        self.assertEqual(len(done),26)


if __name__=="__main__":
    unittest.main()
