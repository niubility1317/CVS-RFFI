"""New WiSig physical grouping from scratch, with a separate cache and a fixed test panel."""
import sys
import bindings as b
from fit import policy, load
from panel import RX_BASE, EFFICIENT_ARMS, PATH_ARMS, JOINT_ARMS
import many
import measure_run
import measurement
import refine_run
import physical_traces
import efficient_run
import path_n5_run
import joint_n5_run

RUN = b.RX_RUN
# The dispatcher iterates in reverse. Train RX3 first, then the N5 parent Z0.
ARMS = (*JOINT_ARMS,*EFFICIENT_ARMS,*PATH_ARMS[1:],"Z0","RX4","RX3")


def bind():
    # The launcher gives every worker a fresh interpreter. No old G or cache is loaded.
    b.PARENT = b.RUNS/RUN
    many.RUN = physical_traces.RUN = path_n5_run.BANK = RUN
    efficient_run.RUN = path_n5_run.RUN = RUN
    joint_n5_run.CLEAN_RUN = joint_n5_run.N5_RUN = RUN


def run(action,side,arm=None):
    if side!="wisig" or (action not in ("build","smoke") and arm not in ARMS):
        raise ValueError("Invalid corrected group")
    bind()
    root = b.PARENT/side
    if action=="build":
        import rx_bank
        rx_bank.prepare()
        return
    if action=="smoke":
        efficient_run.build_cache(side,root)
        measure_run.smoke(side)
        return
    folder = root/arm
    if action=="score":
        from score import score
        score(folder,side,arm)
        return
    if arm in JOINT_ARMS:
        joint_n5_run.run(action,side,arm,run_id=RUN)
        return
    if arm in RX_BASE:
        key="S"+arm[-1]
        if action=="train":
            measure_run.train(side,key,folder,stage=arm)
        elif action=="predict":
            measure_run.validate_source(side,arm,b.read(folder/"frozen.json"))
            net=load(folder/"final.pt",measurement.NativeMeasurement(key)).cuda().eval().requires_grad_(False)
            measure_run.predict_native(side,arm,folder,net)
        else:
            raise ValueError(action)
        return
    module = efficient_run if arm in EFFICIENT_ARMS else path_n5_run
    cfg = module.recipe(side,arm,action=="train")
    if action=="train":
        refine_run.train(side,arm,folder,cfg)
    elif action=="predict":
        refine_run.predict(side,arm,folder,cfg)
    else:
        raise ValueError(action)


if __name__=="__main__":
    policy()
    run(*sys.argv[1:])
