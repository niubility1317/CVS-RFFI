"""STAR B source warmup adjustment with its native IQ/FFT and PL recipe."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from experiments.star_pamf_practical import training as star
from experiments.star_pamf_practical.model import Domain_Classifier
from . import cis_comparison_train as common
from . import native_iq_models as models
from . import native_iq_run as original
from . import native_iq_sdg_b32 as runner
from . import native_iq_train as train
from . import ra_author_pl as base


RUN = "20261205-phase1-lora-star-b-warm40-pl-s2026092702-r04"
SEED = 2026092702


def job_config(runtime, kind):
    config = original.source_job_config(runtime, kind, "star_b")
    config.update(gpu_memory_fraction=.125, star_frozen_teacher_epoch=40,
                  star_labeled_ce_ramp_end=55)
    return config


def smoke(config, *, benchmark=None):
    """Exercise native STAR teacher/dual-view PL at actual L16/U32 sizes."""
    base._numerics()
    torch.manual_seed(SEED)
    data, satellite = common._source(config)
    u_root = Path(config["u_satellite_root"])
    metadata = base._read(u_root/"star_u_satellite_source.json")
    if (metadata["role"] != "U_s" or metadata["status"] != "SOURCE_READY"
            or metadata["target_reads"] or metadata["U_truth_reads"]):
        raise ValueError("STAR B requires the registered source-U satellite cache")
    x,y,rx = data["L_s"]
    u,_,urx = data["U_s"]
    u_sat = np.load(u_root/"U_s_satellite_raw.npy",mmap_mode="r",allow_pickle=False)
    if u_sat.shape != (len(u),8192) or u_sat.dtype != np.complex64:
        raise ValueError("STAR B U satellite cache shape differs")
    li,ui = np.arange(16),np.arange(32)
    clean = train.sample_iq(x,li,"star_b","cuda:0")
    sat = train.sample_iq(satellite[0],li,"star_b","cuda:0")
    unlabeled = train.sample_iq(u,ui,"star_b","cuda:0")
    unlabeled_sat = train.sample_iq(u_sat,ui,"star_b","cuda:0")
    labels = base._tensor_labels(y[li],"cuda:0")
    receivers = base._tensor_labels(rx[li],"cuda:0")
    u_receivers = base._tensor_labels(urx[ui],"cuda:0")
    cfg = replace(star.RECIPE,cross_rx_identity_weight=.20,labeled_ce_floor=.30,
                  label_batch=16,unlabeled_batch=32,pseudo_threshold=0.)
    model = models.build("star_b",config).cuda()
    domain = Domain_Classifier(5).cuda()
    models.identity(model,"star_b",clean)
    teacher = deepcopy(model).eval().requires_grad_(False)
    train._star_reestimate(teacher,x[:16],satellite[0,:16],"cuda:0")
    v_x,v_y,v_rx = data["V"]
    temperature,calibration = train._star_calibrate(teacher,(v_x[:32],v_y[:32],v_rx[:32]),"cuda:0")
    if calibration["samples"] != 32:
        raise ValueError("STAR B source calibration smoke failed")
    optimizer, domain_optimizer = train._star_optimizers(model,domain,cfg,config)
    model.train()
    if benchmark is not None:
        benchmark(config, model, domain, (clean, sat, labels),
                  (unlabeled, unlabeled_sat, u_receivers), teacher, temperature, receivers, u[:32])
    loss,accepted = star.objective(model,domain,(clean,sat,labels),
        (unlabeled,unlabeled_sat,u_receivers),teacher,temperature,cfg.frozen_teacher_epoch + 1,cfg,labeled_receivers=receivers)
    if not torch.isfinite(loss) or int(accepted) != 32:
        raise ValueError("STAR B all-accepted PL smoke failed")
    optimizer.zero_grad(set_to_none=True)
    domain_optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    domain_optimizer.step()
    root = Path(config["run_root"])/"smoke"
    root.mkdir(parents=True,exist_ok=False)
    checkpoint = root/"star_b.pt"
    torch.save(dict(state_dict=model.state_dict(),target_reads=0,U_truth_reads=0),checkpoint)
    restored = models.build("star_b",config).cuda().eval()
    restored.load_state_dict(base._load(checkpoint,"cuda:0")["state_dict"],strict=True)
    with torch.no_grad():
        logits = models.identity(restored,"star_b",clean)
    if logits.shape != (16,10) or not torch.isfinite(logits).all():
        raise ValueError("STAR B source checkpoint roundtrip failed")
    base._write(root/"complete.json",dict(status="PASS",input=list(clean.shape),
        U_input=list(unlabeled.shape),loss=float(loss.detach()),accepted=int(accepted),
        smoke_pl_threshold=0.,training_pl_threshold=star.RECIPE.pseudo_threshold,
        peak_gpu_bytes=torch.cuda.max_memory_allocated(),target_reads=0,U_truth_reads=0))
    print("STAR_WARM_SOURCE_SMOKE_PASS",flush=True)


def configure():
    runner.RUN = RUN
    runner.METHOD = "star_b"
    runner.job_config = job_config
    runner.smoke = smoke
    star.RECIPE = replace(star.RECIPE,frozen_teacher_epoch=40,labeled_ce_ramp_end=55)


if __name__ == "__main__":
    configure()
    runner.main()
