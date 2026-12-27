import unittest
from unittest.mock import patch
import torch
from torch import nn
import channel_target as q
import channel_teacher as f
from lcd6_shared_run import select_packets


class Tests(unittest.TestCase):
    def block(self,start):
        ids = torch.zeros(150,18,4,dtype=torch.long)
        ids[:,:,0] = torch.arange(start,start+150)[:,None]
        ids[:,:,3] = torch.arange(6).repeat_interleave(torch.tensor([2,2,4,2,2,6]))
        s = torch.randn(2700,3,dtype=torch.complex64)
        y = s+.05*torch.randn(2,2700,3,dtype=s.dtype)
        return dict(ids=ids.flatten(0,1),s=s,raw=[(y,None)],x=torch.zeros(150,3,dtype=s.dtype))

    def test_actual_layout(self):
        torch.set_num_threads(2)
        blocks = [self.block(i*150) for i in range(4)]
        for j in (0,3,10,15):
            sh = j%8
            roots = [blocks[f.original.schedule(True,e,sh)[0]] for e in (2*(j//8),2*(j//8)+1)]
            rows = [select_packets(w,sh) for w in roots]
            ids = torch.cat([row[2] for row in rows])
            obs = torch.cat([a[start:start+900] for start in (0,900) for a,_,_ in rows])
            item = dict(ids=ids,data=dict(y=obs))
            keys = f.indices(torch.arange(300).view(60,5)[:,:4].flatten())
            with patch.object(f.original,"cache",return_value=blocks):
                signal = f.channel("lora",j,list(range(8)),item,keys)
                self.assertEqual(len(signal),1440)
                self.assertLess((obs[keys]-signal).abs().mean(),.08)
                item['data']['y'][1800] += 5.
                with self.assertRaises(ValueError):
                    f.channel("lora",j,list(range(8)),item,keys)
        with self.assertRaises(ValueError):
            f.indices(torch.arange(300))

    def test_supervision_and_native_deployment(self):
        torch.set_num_threads(2)
        for n in (256,8192):
            u = torch.randn(26,n,dtype=torch.complex64)
            w = torch.randn(12,n,dtype=torch.complex64)
            target = q.target(w,u)
            torch.testing.assert_close(target[12:24],w)
            torch.testing.assert_close(target[-2:],u[-2:])
            read = lambda x:x[:,:6].real
            for k in q.KEYS:
                model = q.Recovery(k,nn.Identity(),n)
                z = model(u)
                loss,_ = q.objective(k,z,target,u,read(u),read(u),read if k in q.KEYS[2:] else None,u,12)
                loss.backward()
                self.assertGreater(nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True),0)
            with self.assertRaises(ValueError):
                model(u.real)
            with self.assertRaises(ValueError):
                model(u[:,:-1])
            with self.assertRaises(ValueError):
                q.target(w[:10],u)


if __name__=="__main__":
    unittest.main()
