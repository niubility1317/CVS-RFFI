"""Publish native-IQ comparisons and independently score frozen rows."""
import argparse
import json
from pathlib import Path, PurePosixPath
import shlex
import subprocess
import time

from experiments.cric_dura_comparison.io import read, write
from .full_packet_publish import DATA_RUN
from .native_iq_inputs import METHODS
from .native_iq_run import RUN, SEED
from .publish import release, release_commit
from .ra_author_pl_delivery import _quiet_child_options, _ssh_program, receive_row, score_row


def publish(repo, output, context, ssh_config):
    ctx = read(context)
    project = PurePosixPath(ctx["project"])
    native = project / "releases" / f"{DATA_RUN}-release" / "data"
    satellite = project / "runs" / "20261204-phase1-lora-author-w24sat-pl-m3-r01"
    u_satellite = project / "runs" / "20261204-phase1-lora-cis-comparisons-pl-m18-r01"
    ib = PurePosixPath(ctx["ibrff_model_root"])
    sdg = PurePosixPath(ctx["sdg_model_root"])
    rt = dict(project=str(project), python=ctx["python"], frozen_sources={},
        run_id=RUN, code_commit=release_commit(repo), runner="experiments.pamf_lora_main.native_iq_run",
        release_root=str(project / "releases" / f"{RUN}-release"),
        run_root=str(project / "runs" / RUN), source_root=str(native / "source"),
        target_root=str(native / "target"), satellite_root=str(satellite), u_satellite_root=str(u_satellite),
        ibrff_model_root=str(ib), sdg_model_root=str(sdg),
        external_releases=[str(satellite / "satellite_source.json"), str(satellite / "L_s_satellite_raw.npy"),
                           str(u_satellite / "star_u_satellite_source.json"),
                           str(u_satellite / "U_s_satellite_raw.npy"), str(ib), str(sdg)],
        allowed_gpus=[2, 0, 3, 5, 6, 4, 1, 7], max_compute_processes=8, max_workers=5,
        min_free_mib=5000, sdg_min_free_mib=10000)
    release(repo, output, rt, ssh_config)


def watch_score(submit, ssh_config, dataset, output):
    root = PurePosixPath(read(submit)["run_root"])
    if not root.is_absolute() or root.name != RUN or root.parent.name != "runs":
        raise ValueError("Unexpected native-IQ run root")
    if not (dataset / "multiple_receiver_test.zip").is_file():
        raise FileNotFoundError("Separate local LoRa scoring archive is required")
    output.mkdir(parents=True, exist_ok=True)
    connection = [_ssh_program(), "-F", str(ssh_config), "-T", "-o", "BatchMode=yes",
                  "-o", "ConnectTimeout=10", "N607"]
    errors = 0
    while True:
        try:
            raw = subprocess.check_output([*connection, f"cat {shlex.quote(str(root))}/state.json"],
                                          timeout=20, **_quiet_child_options())
            state = json.loads(raw.decode("utf-8"))
            errors = 0
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, json.JSONDecodeError):
            errors += 1
            if errors >= 3:
                raise
            time.sleep(20)
            continue
        for row_id in state.get("completed", []):
            method, raw_seed = row_id.rsplit("-", 1)
            if method not in METHODS or int(raw_seed) != SEED:
                raise ValueError("Unexpected completed native-IQ row")
            score_file = output / f"scores-{row_id}.json"
            if not score_file.exists():
                row = receive_row(connection, root, output, row_id)
                result = score_row(row, SEED, method, dataset, output, run_id=RUN)
                write(score_file, result)
                print("NATIVE_IQ_SCORED", row_id, result["correct"], "/", result["n"], flush=True)
        if state["status"] == "FAILED":
            raise RuntimeError(state["error"])
        if state["status"] in ("PREDICTIONS_FROZEN", "PARTIAL_FAILED"):
            scored = {method: read(output / f"scores-{method}-{SEED}.json") for method in METHODS
                      if (output / f"scores-{method}-{SEED}.json").exists()}
            complete = len(scored) == len(METHODS) and state["status"] == "PREDICTIONS_FROZEN"
            write(output / "summary.json", dict(status="SCORED_COMPLETE" if complete else "SCORED_PARTIAL",
                run_id=RUN, seed=SEED, methods=scored, failed=state.get("failed", {})))
            print("NATIVE_IQ_SCORES_FINISHED", len(scored), "/", len(METHODS), flush=True)
            return
        time.sleep(30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    actions = parser.add_subparsers(dest="kind", required=True)
    for name, fields in (("publish", ("repo", "output", "context", "ssh-config")),
                         ("watch-score", ("submit", "ssh-config", "dataset", "output"))):
        action = actions.add_parser(name)
        for field in fields:
            action.add_argument(f"--{field}", type=Path, required=True)
    args = vars(parser.parse_args())
    kind = args.pop("kind")
    {"publish": publish, "watch-score": watch_score}[kind](**args)
