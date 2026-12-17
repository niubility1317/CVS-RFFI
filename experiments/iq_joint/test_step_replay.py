import unittest
from unittest.mock import patch
import torch
import bindings as b
from panel import SCREEN_ARMS
from predict import modes
from step_replay_run import ARMS,positions,adjust,design,run,metadata,rule


class MatchedReplay(unittest.TestCase):
    def examples(self):
        items=[]
        for i in range(200):
            for j in range(25):
                sc=(j%6+i)%6
                if 12<=j<18:
                    sc=2 if j<14 else 5
                items.append((i,i//40,j,-1 if j==24 else sc))
        return torch.tensor(items)[torch.randperm(5000)]

    def test_all_replay_interventions(self):
        info=self.examples()
        ids,pos=positions(info)
        for key in ARMS:
            balanced,repeated,dose,_=design(key)
            original=info[:,0]*100+info[:,2]
            extra=ids[:,None]*100+torch.arange(30,42)
            v=[original.clone(),info.clone()]
            adjust(key,v,[extra])
            samples,meta=v
            self.assertTrue(torch.equal(samples//100,info[:,0]))
            self.assertTrue(torch.equal(samples[pos[:,:6]],original[pos[:,:6]]))
            self.assertTrue(torch.equal(samples[pos[:,18:]],original[pos[:,18:]]))
            self.assertEqual(len(samples.unique()),200*(19 if repeated else 25))
            self.assertTrue(torch.equal(samples[pos[:,6:12]],extra[:,6:] if dose else original[pos[:,6:12]]))
            if repeated:
                lookup=meta[pos[:,:6],3].gather(1,samples[pos[:,12:18]]%100)
                self.assertTrue(torch.equal(lookup,meta[pos[:,12:18],3]))
            tally=torch.bincount(meta[:,3]+1)
            self.assertEqual(tally.tolist(),[200]+[n*200 for n in ([4]*6 if balanced else [3,3,5,3,3,7])])

    def test_mismatched_pair_fails(self):
        info=self.examples()
        _,pos=positions(info)
        info[pos[0,13],3]=1
        with self.assertRaises(ValueError):
            positions(info)

    def test_wrong_rule_and_source(self):
        for side in b.SIDES:
            for key in ARMS:
                self.assertIn(key,SCREEN_ARMS)
                self.assertEqual(modes(key),["raw","restored"])
                self.assertEqual(rule(key),"LSA15" if design(key)[3] else "LSA14")
                m=metadata(side,key)
                self.assertEqual(m["updates"],0 if design(key)[3] else 1200)
                self.assertTrue(m["physics"] and m["joint"] and m["local"])
                self.assertFalse(m["f_updated"] or m["target_reads"] or m["U_label_reads"])
        with patch("local_step_run.load",return_value=None),patch.object(b,"read",return_value=metadata("wisig","MRP2")):
            for side,k in (("wisig","MRP4"),("lora","MRP2")):
                with self.assertRaises(ValueError):
                    run("predict",side,k)
        with self.assertRaises(ValueError):
            run("score","lora","MRP7")
        with self.assertRaises(ValueError):
            run("train","wisig","LSA14")
