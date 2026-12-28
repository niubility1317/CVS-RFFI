import json
import sys
from pathlib import Path

RUN = "20261228-phase1-pagr-teacher-wisig-lora-m28-r01"
PROJECT = Path(__file__).resolve().parents[4]
BASE = PROJECT/"runs"/RUN
BANK = "20261228-phase1-pagr-teacher-pairs-wisig-lora-s2026122809-r02"
DATA = PROJECT/"runs/20261228-phase1-pagr-replay-control-wisig-lora-m6-r01"
PAPER = PROJECT/"releases/20261223-phase1-pgt2-paper-wisig-lora-m20-r01-release"
CROP = PROJECT/"runs/20261228-phase1-wisig-pgt2-crop24-m6-r01"
REF = PROJECT/"runs/20261228-phase1-wisig-crop24-cde-m3-r01/E"
SEED = 2026122817
SEEDS = (2026092701, 2026092702, 2026092703)
ARMS = ("I", "B", "P", "X", "S", "T", "R", "TR", "CT", "CR", "CTR", "F", "L", "G")
SIDES = ("wisig", "lora")
N = {"wisig":256, "lora":8192}
K = {"wisig":6, "lora":10}
BATCHES = {"wisig":1575, "lora":700}
VIEWS = ("clean","practical_high","practical_mid","practical_low_suburban",
         "practical_high_urban","practical_mid_urban","practical_low_urban")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, data):
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def source(side, arm):
    return (DATA/"independent" if arm == "I" else PROJECT/"runs"/BANK)/side


def validate_bank(side, arm, folder):
    cfg, done = read(folder/"config.json"), read(folder/"complete.json")
    check(all(done[k] == v for k, v in cfg.items()), "bad completion record")
    check(cfg["side"] == side and cfg["cycle"] == 0 and cfg["seed"] == 2026122809
          and cfg.get("design", "cross") == ("independent" if arm == "I" else "cross")
          and cfg["additional_shift"] == 0 and cfg["crop"] == [24,24+N[side]]
          and cfg["tx_visible_on"] == "L_s" and cfg["query_reads"] == 0
          and cfg["source_counts"] == [BATCHES[side]*4,BATCHES[side]*36]
          and done["batches"] == [BATCHES[side]]*6 and tuple(cfg["scenes"]) == VIEWS[1:],
          "window, role or exposure mismatch")


def reader_api(side):
    sys.path.insert(0, str(PAPER))
    import pgt2_paper as plan
    plan.policy()
    if side == "wisig":
        import rx_run
        rx_run.bind()
    check(tuple(plan.SEEDS) == SEEDS and tuple(plan.b.VIEWS) == VIEWS, "wrong paper identity")
    return plan
