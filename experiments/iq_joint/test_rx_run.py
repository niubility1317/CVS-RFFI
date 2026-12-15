from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import bindings as b
import dispatch
import rx_bank
import rx_run
from predict import modes


class PhysicalBankTests(unittest.TestCase):
    def test_true_pairs_and_no_legacy_weights(self):
        receiver=np.repeat(np.array([1,3,4,6,8]),6)
        ids=np.tile(receiver,2)
        mate,level=rx_bank.physical_groups(ids,30)
        np.testing.assert_array_equal(ids[mate],ids)
        np.testing.assert_array_equal(level[mate],level)
        self.assertTrue((mate[:30]<30).all())
        with tempfile.TemporaryDirectory() as tmp,patch.object(b,"RUNS",Path(tmp)),patch.object(b,"PARENT",Path(tmp)/b.RX_RUN):
            (b.PARENT/"wisig").mkdir(parents=True)
            b.save(b.PARENT/"wisig"/"bank.json",dict(side="wisig",L=6300,U=56400,target_reads=0,
               U_label_reads=0,same_receiver_pairs=31349,held_receivers=[60]*5))
            with self.assertRaises(ValueError):
                b.source_parent("wisig")

    def test_dispatch_lineage_and_panel(self):
        calls=[]
        class Worker:
            pid=123
            def poll(self):
                return 0
        def start(cmd,**kw):
            action,side,*args=cmd[3:]
            self.assertEqual(side,"wisig")
            self.assertNotIn(kw["env"]["CUDA_VISIBLE_DEVICES"],("1","6"))
            f=kw["stdout"]
            folder=Path(f.name).parents[1]/side
            if action=="smoke":
                self.assertTrue((folder/"bank.json").exists())
                f.write(b"REAL_CHECKPOINT_NO_QUERY_PASS")
            elif action=="build":
                (folder/"bank.json").touch()
            else:
                a=args[0]
                if action=="train" and a not in rx_run.RX_BASE:
                    self.assertIn(("train","RX3"),calls)
                if a in rx_run.JOINT_ARMS:
                    self.assertIn(("train","Z0"),calls)
                if action=="score":
                    self.assertIn(("predict",a),calls)
                calls.append((action,a))
                (folder/a/{"train":"frozen.json","predict":"complete.json","score":"metrics.json"}[action]).touch()
            return Worker()
        with tempfile.TemporaryDirectory() as tmp,patch.object(dispatch,"ROOT",Path(tmp)/"old"), \
             patch.object(dispatch,"available",return_value=list(range(8))), \
             patch.object(dispatch.subprocess,"Popen",start),patch.object(dispatch.time,"sleep"):
            dispatch.schedule("rx_bound")
            self.assertEqual(len(set(rx_run.ARMS)),24)
            for op in ("train","predict","score"):
                self.assertCountEqual([a for cmd,a in calls if cmd==op],rx_run.ARMS)
            self.assertEqual(len(modes("JT3")),4)
            self.assertEqual(modes("RX4"),["raw","restored"])
