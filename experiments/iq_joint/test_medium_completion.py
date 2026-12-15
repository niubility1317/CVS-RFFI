import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import dispatch
import medium_completion_run as fill


class PairedCompletionTests(unittest.TestCase):
    def test_no_duplicate_training_predictions_or_scores(self):
        calls = []
        class Proc:
            pid=100
            def poll(self):
                return 0

        def launch(cmd,**kwargs):
            stage,side,*arms = cmd[3:]
            f = kwargs["stdout"]
            self.assertNotIn(kwargs["env"]["CUDA_VISIBLE_DEVICES"],("1","6"))
            if stage=="smoke":
                f.write(b"REAL_CHECKPOINT_NO_QUERY_PASS")
            else:
                leaf={"train":"frozen.json","predict":"complete.json","score":"metrics.json"}[stage]
                (Path(f.name).parents[1]/side/arms[0]/leaf).touch()
                calls.append((stage,side,arms[0]))
            return Proc()

        with tempfile.TemporaryDirectory() as tmp,patch.object(dispatch,"ROOT",Path(tmp)/"prev"), \
             patch.object(dispatch,"available",return_value=[1,6,2,3,4]), \
             patch.object(dispatch.subprocess,"Popen",launch),patch.object(dispatch.time,"sleep"):
            dispatch.schedule("medium_completion")
            self.assertEqual([(s,a) for t,s,a in calls if t=="train"],[("wisig","F11")])
            self.assertCountEqual([(s,a) for t,s,a in calls if t=="predict"],
                [(s,a) for s in ("wisig","lora") for a in ("F11","F13","F21","F23")
                 if (s,a)!=("wisig","F21")])
            self.assertCountEqual([a for t,s,a in calls if t=="score"],["F11","F13","F23"])
            self.assertLess(calls.index(("train","wisig","F11")),calls.index(("predict","wisig","F11")))

    def test_wrong_rows_and_active_queue_rejected(self):
        for args in (("predict","wisig","F21"),("train","lora","F11"),("score","lora","F13")):
            with self.assertRaises(ValueError):
                fill.run(*args)
        with tempfile.TemporaryDirectory() as tmp,patch.object(fill.b,"RUNS",Path(tmp)):
            old=Path(tmp)/fill.PREVIOUS
            old.mkdir()
            fill.b.save(old/"state.json",{"running":{"lora-train-F11":[3,0]}})
            with self.assertRaises(ValueError):
                fill.prepare("lora",Path(tmp))
