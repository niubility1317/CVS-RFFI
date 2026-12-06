"""Release and independently score the four full-8192 LoRa methods."""
import argparse
from pathlib import Path, PurePosixPath

from experiments.cric_dura_comparison.io import read
from .full_packet_publish import DATA_RUN
from .publish import release, release_commit
from .ra_author_pl_delivery import watch_score as score_frozen_rows
from .native_iq_full8192_star_b import RUN as STAR_RUN
from .native_iq_full8192_riei import RUN as RIEI_RUN
from .native_iq_full8192_drift import RUN as DRIFT_RUN
from .native_iq_full8192_ibrff import RUN as IB_RUN

ROWS = {
    "star_b": (STAR_RUN, [2, 3, 4, 6, 7], 10000),
    "riei": (RIEI_RUN, [0], 5000),
    "drift": (DRIFT_RUN, [5], 4000),
    "ibrff": (IB_RUN, [1], 3500),
}


def publish(repo, output, context, ssh_config, method):
    run_id, gpus, min_free = ROWS[method]
    ctx = read(context)
    project = PurePosixPath(ctx["project"])
    data = project / "releases" / f"{DATA_RUN}-release" / "data"
    satellite = project / "runs" / "20261204-phase1-lora-author-w24sat-pl-m3-r01"
    u_satellite = project / "runs" / "20261204-phase1-lora-cis-comparisons-pl-m18-r01"
    external = [str(satellite / "satellite_source.json"), str(satellite / "L_s_satellite_raw.npy"),
                ctx["ibrff_model_root"], ctx["sdg_model_root"]]
    if method == "star_b":
        external += [str(u_satellite / "star_u_satellite_source.json"),
                     str(u_satellite / "U_s_satellite_raw.npy")]
    rt = dict(project=str(project), python=ctx["python"], frozen_sources={}, run_id=run_id,
        code_commit=release_commit(repo), runner=f"experiments.pamf_lora_main.native_iq_full8192_{method}",
        release_root=str(project / "releases" / f"{run_id}-release"),
        run_root=str(project / "runs" / run_id), source_root=str(data / "source"),
        target_root=str(data / "target"), satellite_root=str(satellite), u_satellite_root=str(u_satellite),
        ibrff_model_root=ctx["ibrff_model_root"], sdg_model_root=ctx["sdg_model_root"],
        external_releases=external, allowed_gpus=gpus, max_compute_processes=8, min_free_mib=min_free)
    release(repo, output, rt, ssh_config)


def watch_score(submit, ssh_config, dataset, output, method):
    run_id, _, _ = ROWS[method]
    return score_frozen_rows(submit, ssh_config, dataset, output, run_id=run_id, variants=(method,))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    actions = parser.add_subparsers(dest="kind", required=True)
    for name, fields in (("publish", ("repo", "output", "context", "ssh-config")),
                         ("watch-score", ("submit", "ssh-config", "dataset", "output"))):
        sub = actions.add_parser(name)
        for field in fields:
            sub.add_argument(f"--{field}", type=Path, required=True)
        sub.add_argument("--method", choices=ROWS, required=True)
    args = vars(parser.parse_args())
    kind = args.pop("kind")
    {"publish": publish, "watch-score": watch_score}[kind](**args)
