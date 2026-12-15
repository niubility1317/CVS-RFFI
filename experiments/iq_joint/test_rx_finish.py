import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import bindings as b
import rx_finish
import dispatch


class CompletePhysicalTests(unittest.TestCase):
    def test_no_duplicated_queries_or_training(self):
        calls=[]
        class Worker:
            pid=101
            def poll(self):
                return 0
        def start(cmd,**kw):
            action,side,*args=cmd[3:]
            self.assertEqual(side,"wisig")
            f=kw["stdout"]
            dest=Path(f.name).parents[1]/side
            if action=="smoke":
                f.write(b"REAL_CHECKPOINT_NO_QUERY_PASS")
            else:
                a=args[0]
                if a in rx_finish.JOINT_ARMS:
                    self.assertIn(("train","Z0"),calls)
                calls.append((action,a))
                (dest/a/{"train":"frozen.json","predict":"complete.json","score":"metrics.json"}[action]).touch()
            return Worker()
        with tempfile.TemporaryDirectory() as tmp,patch.object(dispatch,"ROOT",Path(tmp)/"old"), \
             patch.object(dispatch,"available",return_value=[0,1,2]),patch.object(rx_finish,"independent",return_value=True), \
             patch.object(dispatch.subprocess,"Popen",start),patch.object(dispatch.time,"sleep"):
            dispatch.schedule("rx_finish")
        self.assertEqual([q for q in calls if q[1]=="RX3"],[("score","RX3")])
        self.assertNotIn("RX4",[a for _,a in calls])
        self.assertCountEqual([a for t,a in calls if t=="score"],rx_finish.ARMS)
        self.assertEqual(sum(t=="train" for t,_ in calls),22)

    def test_wait_for_original_worker(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(b,"RUNS",Path(tmp)):
            p=b.RUNS/b.RX_RUN
            p.mkdir()
            b.save(p/"state.json",dict(done=["wisig-train-Z7"],failed={},running={"wisig-train-Z6":[4,1]}))
            self.assertTrue(rx_finish.independent("Z7"))
            self.assertFalse(rx_finish.independent("Z6"))
            self.assertTrue(rx_finish.independent("Z4"))
