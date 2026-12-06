import json
import subprocess
import sys
import time
from pathlib import Path

root = Path(__file__).resolve().parent
spec = json.loads((root/"registration-spec.json").read_text(encoding="utf-8"))
monitor = root/"monitor-recent.json"
while True:
    if monitor.is_file():
        state = json.loads(monitor.read_text(encoding="utf-8"))
        if "FAILED" in (state["train"].get("status"), state["prediction"].get("status")):
            raise RuntimeError("The registered remote run failed before scoring.")
        if state["prediction"].get("status"):
            break
        if state["controller"] and not state["controller"]["alive"]:
            raise RuntimeError("The registered controller has exited before the prediction stage.")
    time.sleep(30)

dataset = Path("G:/SAVE/\u6570\u636e\u96c6/F_Research_20261126/FULL wisig/Radio Frequency Fingerprint LoRa Dataset With Multiple Receivers")
exposure = Path("project:/local_artifacts/shared_formal_exposure.json")
subprocess.run([sys.executable,"-X","utf8","-u","-m","experiments.pamf_lora_main.unified_refinement_tail_formal",
    "watch-local","--ssh-config","project:/tools/n607_ssh_config","--prediction-remote",spec["execution"]["remote_run_root"],
    "--local-root",str(root/"local-score"),"--dataset",str(dataset),"--exposure-file",str(exposure)],
    cwd=root/"released-code",check=True)