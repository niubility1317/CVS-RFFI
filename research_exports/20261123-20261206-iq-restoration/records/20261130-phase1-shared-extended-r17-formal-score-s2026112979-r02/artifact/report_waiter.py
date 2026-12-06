import json
import os
from pathlib import Path, PurePosixPath
import shlex
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "local_code"
OUTPUT = ROOT / "analysis"
SSH = ["ssh", "-F", "project:/tools/n607_ssh_config", "-T", "-o",
       "BatchMode=yes", "-o", "ConnectTimeout=10", "N607"]
RUNS = PurePosixPath("n607-project:/runs")
LATENCY = RUNS / "20261130-phase1-shared-extended-r17-latency-s2026112979-r02"
FORMAL_STATE = RUNS / "20261130-phase1-shared-extended-r17-formal-s2026112979-r02/state.json"
WISIG_STATE = RUNS / ROOT.name / "state.json"
REMOTE_INPUTS = [
    RUNS / ROOT.name / "wisig/scores.json",
    RUNS / "20261130-phase1-shared-extended-s2026112979-r01/lora/fit.json",
    RUNS / "20261130-phase1-shared-extended-wisig-r17-s2026112979-r02/wisig/fit.json",
    LATENCY / "lora.json",
    LATENCY / "wisig.json",
]


def read_local(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_remote(*paths):
    # Each short SSH connection only reads registered JSON artifacts.
    source = ('import json, sys; from pathlib import Path; '
              'print(json.dumps([json.loads(Path(p).read_text()) for p in sys.argv[1:]]))')
    command = shlex.join(["python3", "-c", source, *map(str, paths)])
    result = subprocess.run([*SSH, command], stdin=subprocess.DEVNULL,
                            capture_output=True, text=True, encoding="utf-8",
                            timeout=25, creationflags=subprocess.CREATE_NO_WINDOW)
    if result.returncode:
        raise subprocess.CalledProcessError(result.returncode, "N607 read-only report artifacts",
                                            stderr=result.stderr)
    return json.loads(result.stdout)


def check_status(state, wanted, label):
    if state.get("status") == "FAILED":
        raise RuntimeError(f"{label} failed: {state}")
    return state.get("status") == wanted


def wait_and_render():
    cwd = Path.cwd().resolve()
    if cwd != CODE.resolve():
        raise RuntimeError(f"Unexpected report working directory: {cwd}")
    print(f"START pid={os.getpid()} cwd={cwd} local_timeout_hours=12", flush=True)
    sys.path.insert(0, str(cwd))
    deadline = time.monotonic() + 12 * 3600
    last = None
    while time.monotonic() < deadline:
        if OUTPUT.exists():
            print(f"EXISTING_ANALYSIS_DIRECTORY {OUTPUT}", flush=True)
            return
        try:
            local = read_local(ROOT / "local/state.json")
            state = (local.get("status"), None)
            if check_status(local, "LORA_SCORED", "LoRa independent scorer"):
                if local.get("truth_last") is not True:
                    raise RuntimeError("LoRa completed without truth-last proof")
                formal, wisig = read_remote(FORMAL_STATE, WISIG_STATE)
                state = (local.get("status"), wisig.get("status"))
                if check_status(wisig, "WISIG_SCORED_LORA_LOCAL_PENDING", "WiSig independent scorer"):
                    if (wisig.get("truth_last") is not True or
                            formal.get("status") != "ALL_FORMAL_PREDICTIONS_FROZEN" or
                            formal.get("target_truth_read") is not False):
                        raise RuntimeError("Missing independent truth-last and frozen prediction state")
                    remote_score, lora_fit, wisig_fit, lora_latency, wisig_latency = read_remote(*REMOTE_INPUTS)
                    from experiments.pamf_lora_main import shared_r17_pair_report

                    shared_r17_pair_report.render(
                        {"lora": read_local(ROOT / "local/lora/scores.json"), "wisig": remote_score},
                        {"lora": lora_fit, "wisig": wisig_fit}, OUTPUT, variant="extended",
                        latencies={"lora": lora_latency, "wisig": wisig_latency},
                    )
                    for name in ("report.md", "overall.csv", "paired.csv", "groups.csv"):
                        if (OUTPUT / name).stat().st_size == 0:
                            raise RuntimeError(f"Empty report output: {name}")
                    print(f"ANALYZED {OUTPUT / 'report.md'}", flush=True)
                    return
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, json.JSONDecodeError) as error:
            state = ("REPORT_ARTIFACT_READ_RETRY", type(error).__name__)
        if state != last:
            print(f"WAIT local={state[0]} remote_or_error={state[1]}", flush=True)
            last = state
        time.sleep(60)
    raise TimeoutError("No completed paired independent scores within the 12-hour report window")


if __name__ == "__main__":
    if sys.argv[1:] == ["--launch"]:
        if OUTPUT.exists():
            raise FileExistsError(OUTPUT)
        log_path = ROOT / "report-waiter.log"
        with log_path.open("xb") as log:
            job = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve())], cwd=CODE,
                                   env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
                                   stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
        print(job.pid)
    elif sys.argv[1:]:
        raise RuntimeError("Unsupported report waiter invocation")
    else:
        wait_and_render()
