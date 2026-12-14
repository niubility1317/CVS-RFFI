import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import collect


class ResumeTests(unittest.TestCase):
    def test_resume_after_event_before_index_without_rewriting_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)
            report=dest/"report"
            report.mkdir()
            folder=dest/"wisig/S1"
            folder.mkdir(parents=True)
            (report/"report.md").write_text("\n### wisig S1\n\nsaved\n",encoding="utf8")
            (report/"events.jsonl").write_text(json.dumps({"status":"RUNNING",
                "note":"wisig/S1 独立评分完成","evidence":[str(folder/"metrics.json")]})+"\n",encoding="utf8")
            for name in (report/"wisig-S1.csv",folder/"results.csv"):
                name.write_text("frozen\n",encoding="utf8")
            (folder/"metrics.json").write_text(json.dumps(dict(side="wisig",arm="S1",summary={})),encoding="utf8")
            with patch.multiple(collect,ART=dest,REPORT=report,ARMS=["S1"]), \
                 patch.object(collect,"get"),patch.object(collect.subprocess,"run") as command:
                collect.collect(dict(done=["wisig-score-S1"]))
                command.assert_not_called()
                self.assertTrue((folder/"archived.txt").is_file())
                self.assertEqual((report/"report.md").read_text(encoding="utf8").count("### wisig S1"),1)
                (folder/"archived.txt").unlink()
                (folder/"results.csv").write_text("changed\n",encoding="utf8")
                with self.assertRaises(ValueError):
                    collect.collect(dict(done=["wisig-score-S1"]))


if __name__=="__main__":
    unittest.main()
