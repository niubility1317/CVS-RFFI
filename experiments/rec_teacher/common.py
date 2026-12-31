import json
import sys
import os
from pathlib import Path

SIDE = os.environ["REC_SIDE"]
PREVIOUS = {"wisig":"20261228-phase1-pagr-response-wisig-m6-r01",
       "lora":"20261228-phase1-pagr-response-lora-m6-r01"}[SIDE]
ORIGINAL = {"wisig":"20261228-phase1-pagr-inherit-wisig-m6-r01",
            "lora":"20261228-phase1-pagr-inherit-lora-m6-r01"}[SIDE]
RUN = ORIGINAL.removesuffix("-r01")+"-r02"
INHERITED_RUN = RUN
DOSE=os.environ.get("REC_STAGE")=="dose"
METRIC=os.environ.get("REC_STAGE")=="metric"
REFIT=DOSE or METRIC or os.environ.get("REC_STAGE")=="refit"
RELIABLE=os.environ.get("REC_STAGE")=="reliable"
FAST_LORA=(REFIT or RELIABLE) and SIDE=="lora"
CROSSFIT=RELIABLE or os.environ.get("REC_STAGE")=="crossfit"
BLEND=REFIT or os.environ.get("REC_STAGE")=="blend"
PHYSICAL=os.environ.get("REC_STAGE")=="physics"
ANCHOR=CROSSFIT or BLEND or PHYSICAL or os.environ.get("REC_STAGE")=="anchor"
RANKING=ANCHOR or os.environ.get("REC_STAGE")=="rank"
COMMITTEE=os.environ.get("REC_STAGE")=="committee"
STACK=COMMITTEE or RANKING or os.environ.get("REC_STAGE")=="stack"
STACK_ARMS=(("BCE","RANK","TIE","FEATURE","HYBRID","WAVE") if RANKING else
            ("INSIDE","OUT","LABEL","PAIR","GUARD","WAVE"))
CHOICE = STACK or os.environ.get("REC_STAGE")=="choice"
if CHOICE:
    PREVIOUS=ORIGINAL
    RUN=f"20261229-phase1-pagr-choice-{SIDE}-m6-r01"
CARRIER=os.environ.get("REC_STAGE")=="carrier"
MODAL=CARRIER or os.environ.get("REC_STAGE")=="modal"
if MODAL:
    PREVIOUS=f"20261229-phase1-pagr-choice-{SIDE}-m6-r01"
    RUN=f"20261229-phase1-pagr-modal-{SIDE}-m6-r01"
if CARRIER:
    PREVIOUS=f"20261229-phase1-pagr-modal-{SIDE}-m6-r01"
    RUN=f"20261229-phase1-pagr-carrier-{SIDE}-m6-r01"
MODAL_ARMS=(("CONST","RAMP","GAIN","DUAL","SPREAD","GUARD") if CARRIER else
            ("IQ","SENSE","SWAP","NOTX","NORX","BOTH"))
CONSENSUS=os.environ.get("REC_STAGE")=="consensus"
CONSENSUS_ARMS=("FPR","OPR","COH","CAG","REAL","SAFE")
if CONSENSUS:
    PREVIOUS=f"20261229-phase1-pagr-carrier-{SIDE}-m6-r01"
    RUN=f"20261229-phase1-pagr-consensus-{SIDE}-m6-r01"
RXSCORE=os.environ.get("REC_STAGE")=="rxscore"
RXOUT=RXSCORE or os.environ.get("REC_STAGE")=="rxout"
RX_ARMS=("FULL","XA","XB","XC","XD","XE","MEAN","GLOBAL","LOCAL","GAIN")
PERIODIC=RXOUT or os.environ.get("REC_STAGE")=="periodic"
PERIODIC_ARMS=("RPA","PEER","GAIN","CMX","CAG","SAFE")
if PERIODIC:
    PREVIOUS=f"20261229-phase1-pagr-carrier-{SIDE}-m6-r01"
    RUN=f"20261229-phase1-pagr-periodic-{SIDE}-m6-r01"
CYCLE=7 if CONSENSUS or PERIODIC else 6 if CARRIER else 5 if MODAL else 4 if CHOICE else 3
if RXOUT:
    PREVIOUS=f"20261229-phase1-pagr-periodic-{SIDE}-m6-r01"
    RUN=f"20261230-phase1-pagr-rxout-{SIDE}-m10-r02"
    CYCLE=8
    RX_SOURCE=RUN
    if RXSCORE:
        if SIDE!="lora":
            raise ValueError("wrong continuation side")
        RUN="20261230-phase1-pagr-rxout-lora-m10-r03"
else:
    RX_SOURCE=None
if STACK:
    PREVIOUS=f"20261230-phase1-pagr-rxout-{SIDE}-m10-r02"
    RUN=f"20261230-phase1-pagr-stack-{SIDE}-m6-r01"
    CYCLE=9
FIELD_RUN=PREVIOUS
if RANKING:
    PREVIOUS=RUN
    RUN=f"20261230-phase1-pagr-rank-{SIDE}-m6-r01"
    CYCLE=10
if ANCHOR:
    STACK_ARMS=("RANK","MATCH","OPEN","BOTH","STABLE","WAVE")
    PREVIOUS=RUN
    RUN=f"20261230-phase1-pagr-anchor-{SIDE}-m6-r01"
    CYCLE=11
if PHYSICAL:
    STACK_ARMS=("BASE5","DURA","CYCLE","JOINT","SAFE","WAVE")
    PREVIOUS=RUN
    RUN=f"20261230-phase1-pagr-physics-{SIDE}-m6-r01"
    CYCLE=12
if BLEND:
    STACK_ARMS=("PACKET","BAND","REAL","FID","OPEN","STABLE")
    PREVIOUS=f"20261230-phase1-pagr-physics-{SIDE}-m6-r01"
    RUN=f"20261230-phase1-pagr-blend-{SIDE}-m6-r02"
    CYCLE=13
if CROSSFIT:
    STACK_ARMS=("POINT","SET","PROTECT","FINGER","STABLE","WAVE")
    PREVIOUS=f"20261230-phase1-pagr-blend-{SIDE}-m6-r02"
    RUN=f"20261231-phase1-pagr-crossfit-{SIDE}-m6-r01"
    CYCLE=14
if RELIABLE:
    STACK_ARMS=("STABLE","AGREE","TAIL","TIE","VALUE","GUARD")
    PREVIOUS=RUN
    RUN=f"20261231-phase1-pagr-reliable-{SIDE}-m6-r01"
    CYCLE=15
if REFIT:
    STACK_ARMS=("PRIOR","RENEW","HALF","REAL","RISK","GUARD")
    PREVIOUS=f"20261231-phase1-pagr-reliable-{SIDE}-m6-r01"
    RUN=f"20261231-phase1-pagr-refit-{SIDE}-m6-r01"
    CYCLE=16
if DOSE:
    STACK_ARMS=("WAVEFIT","FEATURE","SCORE","ROBUST","GUARD","REAL")
    PREVIOUS=RUN
    RUN=f"20261231-phase1-pagr-dose-{SIDE}-m6-r01"
    CYCLE=17
if METRIC:
    PREVIOUS=f"20261231-phase1-pagr-dose-{SIDE}-m6-r01"
    RUN=f"20261231-phase1-pagr-metric-{SIDE}-m6-r01"
    STACK_ARMS=("PRIOR","METRIC","HALF","REAL","CLEAN","GUARD")
    CYCLE=18
if COMMITTEE:
    STACK_ARMS=("VOTE","MAJOR","AGREE","MEDOID","MIX","SHRINK")
    PREVIOUS=f"20261230-phase1-pagr-rank-{SIDE}-m6-r01"
    RUN=f"20261230-phase1-pagr-committee-{SIDE}-m6-r01"
    CYCLE=11
PROJECT = Path(__file__).resolve().parents[4]
BASE = PROJECT/"runs"/RUN
BANK = "20261228-phase1-pagr-teacher-pairs-wisig-lora-s2026122809-r02"
DATA = PROJECT/"runs/20261228-phase1-pagr-replay-control-wisig-lora-m6-r01"
PAPER = PROJECT/"releases/20261223-phase1-pgt2-paper-wisig-lora-m20-r01-release"
CROP = PROJECT/"runs/20261228-phase1-wisig-pgt2-crop24-m6-r01"
REF = PROJECT/"runs/20261228-phase1-wisig-crop24-cde-m3-r01/E"
SEED = 2026122817
SEEDS = (2026092701, 2026092702, 2026092703)
ARMS = ("ALL","GAIN","REAL","DURA","JOINT","READ")
SIDES = (SIDE,)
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
    check(side == SIDE and arm in ARMS,"wrong dataset or candidate")
    return PROJECT/"runs"/PREVIOUS/f"cycle{CYCLE}"/SIDE


def validate_bank(side, arm, folder):
    cfg, done = read(folder/"config.json"), read(folder/"complete.json")
    check(all(done[k] == v for k, v in cfg.items()), "bad completion record")
    check(cfg["side"] == side and cfg["cycle"] == CYCLE and cfg["seed"] == 2026122809
          and cfg.get("design", "cross") == "cross" and folder == source(side,arm)
          and cfg["additional_shift"] == 0 and cfg["crop"] == [24,24+N[side]]
          and cfg["tx_visible_on"] == "L_s" and cfg["query_reads"] == 0
          and cfg["source_counts"] == [BATCHES[side]*4,BATCHES[side]*36]
          and done["batches"] == [BATCHES[side]]*6 and tuple(cfg["scenes"]) == VIEWS[1:],
          "window, role or exposure mismatch")


def reader_api(side):
    check(side == SIDE,"cross-dataset reader")
    sys.path.insert(0, str(PAPER))
    import pgt2_paper as plan
    plan.policy()
    from stable_echo import bind
    bind()
    if side == "wisig":
        import rx_run
        rx_run.bind()
    check(tuple(plan.SEEDS) == SEEDS and tuple(plan.b.VIEWS) == VIEWS, "wrong paper identity")
    return plan
