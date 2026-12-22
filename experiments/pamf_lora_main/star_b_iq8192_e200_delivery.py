"""Publish and independently score the STAR full-IQ 200-epoch rows."""
import argparse
import subprocess
from pathlib import Path, PurePosixPath

from experiments.cric_dura_comparison.io import read
from .full_packet_publish import DATA_RUN
from .publish import release, _quiet_child_options
from .ra_author_pl_delivery import watch_score as score_frozen_rows
from .star_b_iq8192_e200 import RUN, POOL_RUN
from . import star_b_iq8192_fast as fast
from . import star_b_iq8192_compact as compact
from . import star_b_iq8192_plainfft as plain
from .star_b_iq8192_aligned_seeds import SEEDS
from . import star_sgfix, star_sg100


SG100_GPUS = {"anchor": [0, 4], "joint": [2, 7], "filter": [5, 1], "noise": [6, 3],
              "fresh50": [0, 2, 4], "fresh85": [1, 3, 7], "echo85": [6, 5],
              "plmatch": [0, 2, 4, 6], "plequal": [1, 3, 5, 7]}

ROWS = {
    **{f"sg100-{variant}-fast": (run_id, "experiments.pamf_lora_main.star_sg100", SG100_GPUS[variant])
       for run_id, variant in star_sg100.RUNS.items() if run_id not in star_sgfix.E_SEEDS},
    **{f"sg100-fresh50-s{seed % 100:02d}-fast": (
           rid, "experiments.pamf_lora_main.star_sg100",
           [0, 2, 4, 6] if seed == 2026092701 else [1, 3, 5, 7])
       for rid, seed in star_sgfix.E_SEEDS.items() if rid != star_sgfix.HOST_RETRY},
    "sg100-fresh50-s03-host-fast": (star_sgfix.HOST_RETRY,
                                   "experiments.pamf_lora_main.star_sg100", list(range(8))),
    "sgfix-fast": (star_sgfix.RUN, "experiments.pamf_lora_main.star_sgfix", list(range(8))),
    **{f"aligned-s{seed % 100:02d}-fast": (run_id, "experiments.pamf_lora_main.star_b_iq8192_aligned_seeds",
                                         [0, 2, 4, 6] if seed == 2026092701 else [1, 3, 5, 7])
       for run_id, seed in SEEDS.items()},
    "plainfft-fast": (plain.RUN, "experiments.pamf_lora_main.star_b_iq8192_plainfft", list(range(8))),
    "compact-fast": (compact.RAW, "experiments.pamf_lora_main.star_b_iq8192_compact", [0, 2, 5, 6]),
    "aligned-fast": (compact.ALIGNED, "experiments.pamf_lora_main.star_b_iq8192_aligned", [1, 3, 7]),
    "dense-fast": (fast.RUN, "experiments.pamf_lora_main.star_b_iq8192_fast", [0, 2, 6]),
    "pool128-fast": (fast.POOL_RUN, "experiments.pamf_lora_main.star_b_iq8192_pool_fast", [3, 5, 7]),
    "dense": (RUN, "experiments.pamf_lora_main.star_b_iq8192_e200", [0, 1, 2, 6]),
    "pool128": (POOL_RUN, "experiments.pamf_lora_main.star_b_iq8192_pool_e200", [4, 7, 5, 3]),
}


def publish(repo, output, context, ssh_config, variant):
    run_id, runner, gpus = ROWS[variant]
    ctx = read(context)
    project = PurePosixPath(ctx["project"])
    data = project / "releases" / f"{DATA_RUN}-release" / "data"
    satellite = project / "runs/20261204-phase1-lora-author-w24sat-pl-m3-r01"
    u_satellite = project / "runs/20261204-phase1-lora-cis-comparisons-pl-m18-r01"
    external = [
        str(satellite / "satellite_source.json"), str(satellite / "L_s_satellite_raw.npy"),
        str(u_satellite / "star_u_satellite_source.json"), str(u_satellite / "U_s_satellite_raw.npy"),
        ctx["ibrff_model_root"], ctx["sdg_model_root"],
    ]
    if run_id == star_sgfix.RUN or run_id in star_sg100.RUNS:
        external.append(str(project / "runs" / star_sgfix.CACHE / "full_iq" / "complete.json"))
    code_commit = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], **_quiet_child_options()
    ).decode().strip()
    runtime = dict(
        project=str(project), python=ctx["python"], frozen_sources={}, run_id=run_id,
        code_commit=code_commit, runner=runner,
        release_root=str(project / "releases" / f"{run_id}-release"),
        run_root=str(project / "runs" / run_id),
        source_root=str(data / "source"), target_root=str(data / "target"),
        satellite_root=str(satellite), u_satellite_root=str(u_satellite),
        ibrff_model_root=ctx["ibrff_model_root"], sdg_model_root=ctx["sdg_model_root"],
        external_releases=external, allowed_gpus=gpus,
        max_compute_processes=2 if run_id in star_sgfix.E_SEEDS else 8,
        min_free_mib=8500 if run_id in star_sg100.RUNS else {"sgfix-fast": 7500, "plainfft-fast": 7500, "compact-fast": 7500, "aligned-fast": 7500,
                                           "pool128": 8500}.get(variant, 7500 if run_id in SEEDS else 10500),
        prefer_idle_gpu=variant.endswith("-fast"),
    )
    if run_id == star_sgfix.HOST_RETRY:
        runtime.update(min_free_mib=3400, max_compute_processes=32)
    return release(repo, output, runtime, ssh_config)


def watch_score(submit, ssh_config, dataset, output, variant):
    run_id, _, _ = ROWS[variant]
    if run_id == star_sgfix.RUN or run_id in star_sg100.RUNS:
        from .star_sgfix_score import collect
        return collect(submit, ssh_config, dataset, output, run_id=run_id)
    return score_frozen_rows(submit, ssh_config, dataset, output,
                             run_id=run_id, variants=("star_b",))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    actions = parser.add_subparsers(dest="kind", required=True)
    for name, fields in (("publish", ("repo", "output", "context", "ssh-config")),
                         ("watch-score", ("submit", "ssh-config", "dataset", "output"))):
        action = actions.add_parser(name)
        for field in fields:
            action.add_argument(f"--{field}", type=Path, required=True)
        action.add_argument("--variant", choices=ROWS, required=True)
    args = vars(parser.parse_args())
    kind = args.pop("kind")
    {"publish": publish, "watch-score": watch_score}[kind](**args)
