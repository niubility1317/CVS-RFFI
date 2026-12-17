"""Local half of the launcher. No SSH session persists between checks."""
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time

from bindings import RUN, ROOT, SIDES, ARMS, read
from score import score
from panel import SCREEN_ARMS, CORRECTIONS

if sys.argv[1:]==["measurement"]:
    from measurement import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["period_detail"]:
    from period_detail_run import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["path_replay"]:
    from path_replay_run import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["fingerprint_preserve"]:
    from fingerprint_preserve_run import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["rank_repeats"]:
    from rank_repeats_run import RUN, ARMS, first as group_lead
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["pair_rank"]:
    from pair_rank_run import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["candidate_benefit"]:
    from candidate_benefit_run import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["twin_residual"]:
    from twin_residual_run import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["temporal_repeats"]:
    from temporal_repeats_run import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["temporal_critic"]:
    from temporal_critic_run import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["repeated_benefit"]:
    from repeated_benefit_run import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["supported_repeats"]:
    from supported_repeats_run import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["supported_repair"]:
    from supported_repair_run import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["action_surface"]:
    from action_surface_run import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["band_space"]:
    from band_space_run import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["risk_field"]:
    from risk_field_run import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["packet_metric"]:
    from packet_metric_run import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["coherent_consensus"]:
    from coherent_consensus_run import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["coherent_modes"]:
    from coherent_modes_run import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["wave_consistency"]:
    from wave_consistency_run import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["cycle_posterior"]:
    from cycle_posterior_run import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["joint_residual"]:
    from joint_residual_run import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["locked_factorial"]:
    from locked_factorial_run import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["frozen_guide"]:
    from frozen_guide_run import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["unified_g"]:
    from unified_g_run import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["local_anchor"]:
    from local_anchor_run import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["mixed_reader"]:
    from mixed_reader_run import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["local_seed"]:
    from local_seed_run import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["local_replay"]:
    from local_replay_run import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["noise_action"]:
    from noise_action_run import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["cross_replay"]:
    from cross_replay_run import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["centered"]:
    from centered_run import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["replay_student"]:
    from replay_student_run import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["physical_rank"]:
    from physical_rank_run import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["student"]:
    from student_run import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["branch"]:
    from branch_run import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["gain_repeats"]:
    from gain_repeats_run import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["gain_anchor"]:
    from gain_anchor_run import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["action_seeds"]:
    from action_seeds_run import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["action"]:
    from action_run import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["observable_seeds"]:
    from observable_seeds_run import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["observable"]:
    from observable_run import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["rx_finish"]:
    from rx_finish import RUN, ARMS
    SIDES=("wisig",)
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["rx_bound"]:
    from rx_run import RUN, ARMS
    SIDES=("wisig",)
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["aligned_joint"]:
    from aligned_joint_run import RUN, ARMS
    SIDES=("wisig",)
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["efficient_completion"]:
    from efficient_completion_run import RUN, ARMS, ROWS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["joint_n5"]:
    from joint_n5_run import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["path_n5"]:
    from path_n5 import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["efficient"]:
    from efficient_run import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["medium_completion"]:
    from medium_completion_run import RUN, ARMS, ROWS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["paired_medium"]:
    from paired_medium import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["graph_completion"]:
    from graph_completion_run import RUN, ARMS
    SIDES=("lora",)
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["medium"]:
    from medium import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["local_grid"]:
    from local_grid import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["guided_cal"]:
    from guided_cal import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["calibration"]:
    from calibration import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["graph_fit"]:
    from graph_fit import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["stagewise"]:
    from stagewise import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["grid_seeds"]:
    from grid_seeds import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["screen"]:
    from screen import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["many"]:
    from many import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["profile_spectrum"]:
    from profile_spectrum import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["paired_spectral"]:
    from paired_spectral import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["spectral"]:
    from spectral import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["recovery"]:
    from recovery import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["intervention"]:
    from intervention import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["replication"]:
    from replication import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["dual"]:
    from dual import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["conditional"]:
    from conditional import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["aperture"]:
    from aperture import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["repeat"]:
    from repeat_fusion import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["noise"]:
    from paired_noise import RUN, ARMS
    ROOT=ROOT.parent/RUN
elif sys.argv[1:]==["refinement"]:
    from refinement import RUN, ARMS
    ROOT=ROOT.parent/RUN

HOME=Path("E:/type10-7")
ART=HOME/"local_artifacts"/RUN
REPORT=HOME/"automation_reports/CV-SincNet"/RUN
ARCHIVE=Path("G:/SAVE/数据集/F_Research_20261126/FULL wisig/Radio Frequency Fingerprint LoRa Dataset With Multiple Receivers/multiple_receiver_test.zip")
SSH=Path("C:/Windows/System32/OpenSSH")
OPTIONS=["-F",str(HOME/"tools/n607_ssh_config"),"-o","BatchMode=yes","-o","ConnectTimeout=10"]


def get(key,folder,names):
    folder.mkdir(parents=True,exist_ok=True)
    remote=[f"N607:{ROOT.as_posix()}/{key}/{name}" for name in names if not (folder/name).exists()]
    if remote:
        subprocess.run([str(SSH/"scp.exe"),"-q",*OPTIONS,*remote,str(folder)],
                       check=True,timeout=150,creationflags=subprocess.CREATE_NO_WINDOW)


def note(status,message,path):
    events=[json.loads(s) for s in (REPORT/"events.jsonl").read_text(encoding="utf8").splitlines() if s]
    recorded=any(e["status"]==status and e["note"]==message and str(path) in e["evidence"] for e in events)
    if recorded and status=="RUNNING":
        return
    registry=runpy.run_path(str(HOME/"tools/experiment_registry.py"))
    if not recorded:
        registry["event"](HOME,RUN,status,[str(path)],message)
    # A concurrent run can have the shared catalog lock after our event is durable.
    # Keep row events immediate and refresh the overall status once at completion.
    if status!="RUNNING":
        for attempt in range(5):
            try:
                registry["build"](HOME,managed_only=True)
                break
            except FileExistsError as exc:
                if Path(exc.filename)!=HOME/"experiment_registry/.build.lock" or attempt==4:
                    raise
                time.sleep(30)


def collect(state):
    for side in SIDES:
        for arm in ARMS:
            if sys.argv[1:] in (["medium_completion"],["efficient_completion"]) and (side,arm) not in ROWS:
                continue
            key=side+"/"+arm
            folder=ART/key
            stage=side+("-score-" if side=="wisig" else "-predict-")+arm
            if sys.argv[1:]==["rank_repeats"] and side=="lora":
                stage=side+"-predict-"+group_lead(arm)
            if stage not in state["done"] or (folder/"archived.txt").exists():
                continue
            files=["frozen.json","complete.json","ablation.json"]
            if (sys.argv[1:]!=["coherent_consensus"] and arm in ("N1","N2","N3","N4","N5",*SCREEN_ARMS)
                    and arm not in (*CORRECTIONS,"RX3","RX4")):
                files.append("coverage.json")
            if side=="lora":
                get(key,folder,files+["predictions.npz"])
                if not (folder/"metrics.json").exists():
                    score(folder,side,arm,ARCHIVE)
            else:
                get(key,folder,files+["results.csv","metrics.json"])
            row=read(folder/"metrics.json")
            if (row["arm"],row["side"])!=(arm,side):
                raise ValueError("Wrong retrieved results")
            summary=row["summary"]
            dest=REPORT/(side+"-"+arm+".csv")
            data=(folder/"results.csv").read_text(encoding="utf8")
            if dest.exists():
                if dest.read_text(encoding="utf8")!=data:
                    raise ValueError("Archived result differs from frozen score")
            else:
                with dest.open("x",encoding="utf8") as out:
                    out.write(data)
            header=f"\n### {side} {arm}\n\n"
            if header not in (REPORT/"report.md").read_text(encoding="utf8"):
                with (REPORT/"report.md").open("a",encoding="utf8") as f:
                    f.write(header)
                    for mode,res in summary["six"].items():
                        if isinstance(res,dict):
                            f.write(f"- {mode} 六景准确率 {res['acc']:.4f}%，相对直通 {res['delta']:+.4f} 个百分点，纠错 {res['fix']}，翻错 {res['harm']}，clean {summary['clean'][mode]['acc']:.4f}%。\n")
            note("RUNNING",key+" 独立评分完成",folder/"metrics.json")
            (folder/"archived.txt").write_text(key,encoding="utf8")


def main():
    if "lora" in SIDES and not ARCHIVE.is_file():
        raise FileNotFoundError(ARCHIVE)
    print("LOCAL_COLLECTOR",RUN,os.getpid(),flush=True)
    while True:
        try:
            raw=subprocess.check_output([str(SSH/"ssh.exe"),*OPTIONS,"N607",
                "cat "+ROOT.as_posix()+"/state.json"],timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as error:
            print("READ_FAILED",str(error),flush=True)
            time.sleep(240)
            continue
        state=json.loads(raw)
        print("REMOTE_STATE",time.strftime("%F %T") if os.name!="nt" else time.strftime("%Y-%m-%d %H:%M:%S"),
              state,flush=True)
        collect(state)
        if state["failed"]:
            note("PARTIAL","调度报告失败，需核实日志，保留已有产物",ART/"collector.log")
            break
        if not state["pending"] and not state["running"]:
            rows=ROWS if sys.argv[1:] in (["medium_completion"],["efficient_completion"]) else [(s,a) for s in SIDES for a in ARMS]
            if not all((ART/s/a/"archived.txt").exists() for s,a in rows):
                raise RuntimeError("Unexpected incomplete matrix")
            scope="固定五分之一子集" if sys.argv[1:] in (["screen"],["grid_seeds"],["stagewise"],["graph_fit"],["calibration"],["guided_cal"],["local_grid"],["medium"],["graph_completion"],["paired_medium"],["medium_completion"],["efficient"],["path_n5"],["joint_n5"],["efficient_completion"],["aligned_joint"],["rx_bound"],["rx_finish"],["observable"],["observable_seeds"],["action"],["action_seeds"],["gain_anchor"],["gain_repeats"],["branch"],["student"],["physical_rank"],["replay_student"],["centered"],["cross_replay"],["noise_action"],["local_replay"],["local_seed"],["mixed_reader"],["local_anchor"],["unified_g"],["frozen_guide"],["locked_factorial"],["joint_residual"],["cycle_posterior"],["wave_consistency"],["coherent_modes"],["coherent_consensus"],["packet_metric"],["risk_field"],["period_detail"],["band_space"],["action_surface"],["supported_repair"],["supported_repeats"],["repeated_benefit"],["temporal_critic"],["temporal_repeats"],["twin_residual"],["candidate_benefit"],["pair_rank"],["rank_repeats"],["fingerprint_preserve"],["path_replay"]) else "全量"
            label="WiSig 对齐" if SIDES==("wisig",) else ("LoRa 补齐" if len(SIDES)==1 else "双侧")
            note("ANALYZED",f"{label} {len(rows)} 行完成{scope}七景与独立评分",REPORT/"report.md")
            break
        time.sleep(240)


if __name__=="__main__":
    main()
