"""Release and independently score the STAR B LoRa optimizer candidate."""
import argparse
from pathlib import Path, PurePosixPath

from experiments.cric_dura_comparison.io import read
from .full_packet_publish import DATA_RUN
from .native_iq_star_adamwd import RUN
from .publish import release, release_commit
from .ra_author_pl_delivery import watch_score as score_frozen_rows


def publish(repo,output,context,ssh_config):
    ctx=read(context)
    project=PurePosixPath(ctx["project"])
    data=project/"releases"/f"{DATA_RUN}-release"/"data"
    satellite=project/"runs"/"20261204-phase1-lora-author-w24sat-pl-m3-r01"
    u_satellite=project/"runs"/"20261204-phase1-lora-cis-comparisons-pl-m18-r01"
    rt=dict(project=str(project),python=ctx["python"],frozen_sources={},run_id=RUN,
        code_commit=release_commit(repo),runner="experiments.pamf_lora_main.native_iq_star_adamwd",
        release_root=str(project/"releases"/f"{RUN}-release"),run_root=str(project/"runs"/RUN),
        source_root=str(data/"source"),target_root=str(data/"target"),
        satellite_root=str(satellite),u_satellite_root=str(u_satellite),
        ibrff_model_root=ctx["ibrff_model_root"],sdg_model_root=ctx["sdg_model_root"],
        external_releases=[str(satellite/"satellite_source.json"),str(satellite/"L_s_satellite_raw.npy"),
                           str(u_satellite/"star_u_satellite_source.json"),str(u_satellite/"U_s_satellite_raw.npy"),
                           ctx["ibrff_model_root"],ctx["sdg_model_root"]],
        allowed_gpus=[7],max_compute_processes=8,min_free_mib=5000)
    release(repo,output,rt,ssh_config)


def watch_score(submit,ssh_config,dataset,output):
    return score_frozen_rows(submit,ssh_config,dataset,output,run_id=RUN,variants=("star_b",))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    actions=parser.add_subparsers(dest="kind",required=True)
    for name,fields in (("publish",("repo","output","context","ssh-config")),
                        ("watch-score",("submit","ssh-config","dataset","output"))):
        sub=actions.add_parser(name)
        for field in fields:
            sub.add_argument(f"--{field}",type=Path,required=True)
    args=vars(parser.parse_args())
    kind=args.pop("kind")
    {"publish":publish,"watch-score":watch_score}[kind](**args)
