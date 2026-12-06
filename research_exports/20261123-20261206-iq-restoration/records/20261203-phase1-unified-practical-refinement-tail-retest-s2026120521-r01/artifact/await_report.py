import json
import subprocess
import sys
import time
from pathlib import Path

root = Path(__file__).resolve().parent
monitor = root/"monitor-recent.json"
while not (root/"readback/wisig-scores.json").is_file() or not (root/"local-score/lora/scores.json").is_file():
    for name in ("watcher.stderr.log","score.stderr.log"):
        path=root/name
        if path.is_file() and "Traceback (most recent call last)" in path.read_text(encoding="utf-8"):
            raise RuntimeError(f"Read the isolated {name} before continuing")
    time.sleep(50)
subprocess.run([sys.executable,"-X","utf8",str(root/"render_report.py")],check=True)