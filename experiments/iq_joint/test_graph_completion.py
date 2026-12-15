import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import bindings as b
import dispatch
from graph_completion_run import prepare, run, PREVIOUS, RUN, ARMS


class CompletionTests(unittest.TestCase):
    def test_only_failed_row_trains(self):
        calls=[]
        class Proc:
            pid=100
            def poll(self):
                return 0
        def launch(cmd,**kwargs):
            step=cmd[3:]
            self.assertEqual(step[1],"lora")
            calls.append(step)
            f=kwargs["stdout"]
            self.assertNotEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"],"1")
            if step[0]=="smoke":
                f.write(b"REAL_CHECKPOINT_NO_QUERY_PASS")
            else:
                leaf="frozen.json" if step[0]=="train" else "complete.json"
                (Path(f.name).parents[1]/"lora"/step[2]/leaf).touch()
            return Proc()
        with tempfile.TemporaryDirectory() as tmp,patch.object(dispatch,"ROOT",Path(tmp)/"prev"), \
             patch.object(dispatch,"available",return_value=[1,2,3,4]), \
             patch.object(dispatch.subprocess,"Popen",launch),patch.object(dispatch.time,"sleep"):
            dispatch.schedule("graph_completion")
            self.assertEqual([s[2] for s in calls if s[0]=="train"],["Y12"])
            self.assertCountEqual([s[2] for s in calls if s[0]=="predict"],ARMS)
            self.assertLess(calls.index(["train","lora","Y12"]),calls.index(["predict","lora","Y12"]))
            self.assertTrue((Path(tmp)/RUN/"remote_complete.json").is_file())

    def test_reject_retraining_and_wrong_side(self):
        with self.assertRaises(ValueError):
            run("train","lora","Y22")
        with self.assertRaises(ValueError):
            run("predict","wisig","Y12")
        with tempfile.TemporaryDirectory() as tmp,patch.object(b,"RUNS",Path(tmp)):
            old=b.RUNS/PREVIOUS
            old.mkdir()
            b.save(old/"state.json",dict(running={"owns":True}))
            with self.assertRaises(ValueError):
                prepare(b.RUNS/RUN/"lora")
