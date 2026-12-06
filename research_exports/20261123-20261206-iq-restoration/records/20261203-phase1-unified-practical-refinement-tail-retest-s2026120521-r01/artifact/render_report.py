import csv
import json
import sys
from pathlib import Path

base = Path("project:")
root = Path(__file__).resolve().parent
readback = root/"readback"
run = root.name
report = base/"automation_reports/CV-SincNet"/run
scored = {"lora":root/"local-score/lora/scores.json", "wisig":readback/"wisig-scores.json"}
dataset_name = {"lora":"LoRa", "wisig":"WiSig"}
primary = {"lora":"real_gain", "wisig":"dura_v1"}
counts = {"lora":30000, "wisig":168000}
historical = {"lora":("b210_2","n210_3","rtl_4"), "wisig":("14-7","8-8","7-14")}
scene_names = {
    "clean":"Clean", "practical_high":"High", "practical_mid":"Mid",
    "practical_low_suburban":"低郊区", "practical_high_urban":"高城区",
    "practical_mid_urban":"中城区", "practical_low_urban":"低城区", "six_scene":"六景等权均值"
}
primary_metrics = ("clean","practical_low_urban","six_scene")

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def accuracy(group, mode, scene):
    view = group["readouts"][mode]
    return view["six_scene_accuracy_percent"] if scene=="six_scene" else view[scene]["accuracy_percent"]

def link(title,path):
    return f"[{title}](<{path.as_posix()}>)"

spec = read(report/"experiment.json")
train = read(readback/"training-state.json")
predict = read(readback/"prediction-state.json")
assert train["status"]=="SOURCE_FROZEN" and train["code_commit"]==spec["code"]["commit"] and train["target_reads"]==0
assert predict["status"]=="ALL_FORMAL_PREDICTIONS_FROZEN" and predict["target_truth_read"] is False
assert predict["views"]==list(scene_names)[:-1] and len(set(predict["done"]))==5
assert read(root/"local-score/state.json")["truth_last"] is True
assert read(readback/"wisig-score-state.json")["truth_last"] is True

view_rows, paired_rows, group_rows = [], [], []
results, details, priority = {}, {}, {}
text = ["# Practical 后段恢复与直接末端实增益正式复验","",
        "两侧使用新种子重新拟合源域后段恢复和末端实增益门控。全部预测冻结后完成独立真值评分。",
        "",
        "两侧共用正实增益乘到后段恢复波形的结构。各自独立拟合两条 360 步的后段恢复训练分支，以原定 0.5 强度合并后仅部署后段。末端门控以新初始化拟合 300 步。原合法物理分支、粗恢复和源域幅度包络保持冻结。LoRa 使用原生 8192 点复数 IQ，WiSig 使用原生 256 点双通道 IQ。",
        "",
        "训练使用合法源 U 模拟配对及冻结 W24／Tri-SIG-TIME SSL 默认头的源域分布和由其产生的置信伪标签。源 U 真实发射机标签和目标数据不参与拟合。两个全量面板均已历史曝光，剔除已登记开发包的结果是同基准敏感性检查。",
        "",
        "运行 "+run+"。"+link("登记",report/"experiment.json")+" · "+link("预测冻结证明",readback/"prediction-state.json"),""]
for side,path in scored.items():
    evidence=read(path)
    assert evidence["truth_last"] is True and evidence["status"]=="ANALYZED" and evidence["target_feedback_to_weights"] is False
    assert evidence["candidate"]==predict["candidate"]
    full=evidence["results"]["all_registered"]
    assert full["overall"]["count"]==counts[side]
    assert read(readback/f"{side}-candidate-complete.json")["candidate"]==predict["candidate"]
    fit=read(readback/f"{side}-fit.json")
    stages=read(readback/f"{side}-refinement-fit.json")
    native=read(readback/f"{side}-source-native-proof.json")
    assert stages["source_tx_reads"]==stages["source_v_reads"]==stages["target_reads"]==fit["target_reads"]==0
    assert stages["steps_each"]==360 and fit["steps"]==300
    assert {fit["code_commit"],stages["code_commit"]}=={spec["code"]["commit"]}
    assert native["stage_seed"]==stages["seed"] and native["tail_seed"]==fit["seed"] and native["native_smoke"] is True
    latency=read(readback/f"{side}-latency.json")
    assert latency["batch"]==1 and latency["tf32"] is False
    details[side]={"accuracy":full["acceptance"],"native":native,"fit":fit,"stages":stages,"latency":latency}
    modes=evidence["modes"]
    modes=[x for x in ("direct","dura_v1","real_gain","r17","fusion") if x in modes]
    labels={"direct":"直通","dura_v1":("R69 适配" if side=="lora" else "DURA v1.0"),"real_gain":"实增益","r17":"R17","fusion":"候选"}
    results[side]=full["acceptance"]
    text.extend([f"## {dataset_name[side]} 正式七景","",
                 f"全量覆盖 {counts[side]:,} 个物理包。括号内给出相对主要对照的同包改对、改错、净变化和 95% 配对区间，区间单位为百分点。","",
                 "| 场景 | "+" | ".join(labels[k] for k in modes)+" | 主对照同包变化和区间 |",
                 "| --- | "+" | ".join("---:" for _ in modes)+" | ---: |"])
    for scene,title in scene_names.items():
        group=full["overall"]
        values=[accuracy(group,mode,scene) for mode in modes]
        comparison=group["paired"][primary[side]][scene]
        ci=group["paired_ci95_pp"][primary[side]][scene]
        text.append("| "+title+" | "+" | ".join(f"{value:.4f}%" for value in values)+
                    f" | {comparison['repaired']:,}／{comparison['harmed']:,}／{comparison['net']:+,} [{ci[0]:+.4f}, {ci[1]:+.4f}] |")
    text.append("")
    for scope,panel in evidence["results"].items():
        group=panel["overall"]
        for scene in scene_names:
            for mode in modes:
                view_rows.append([side,scope,scene,mode,group["count"],accuracy(group,mode,scene)])
            for mode,comparisons in group["paired"].items():
                item=comparisons[scene]
                ci=group["paired_ci95_pp"][mode][scene]
                paired_rows.append([side,scope,scene,mode,group["count"],item["repaired"],item["harmed"],item["net"],item["difference_pp"],*ci])
    for axis in ("by_receiver","by_transmitter","by_day"):
        for group_id,group in full.get(axis,{}).items():
            for scene in scene_names:
                for mode in modes:
                    item=group["paired"].get(mode,{}).get(scene,{})
                    group_rows.append([side,axis,group_id,scene,mode,group["count"],
                                       accuracy(group,mode,scene),item.get("repaired"),item.get("harmed"),
                                       item.get("net"),item.get("difference_pp")])
    flagged=min((group["paired"][primary[side]][scene]["difference_pp"],axis,group_id,scene)
                for axis in ("by_receiver","by_transmitter","by_day")
                for group_id,group in full.get(axis,{}).items() for scene in scene_names)
    details[side]["worst_group"]=flagged
    text.extend([f"主要对照下最大的分组退化为 {flagged[2]} 的{scene_names[flagged[3]]}，{flagged[0]:+.4f} 个百分点。", "",
                 "| 历史重点接收机 | Clean | 六景等权均值 | 低郊区 | 低城区 |","| --- | ---: | ---: | ---: | ---: |"])
    focus=full["by_receiver"]
    priority[side]={}
    for rx in historical[side]:
        measures=focus[rx]["paired"][primary[side]]
        priority[side][rx]={scene:measures[scene] for scene in (*primary_metrics,"practical_low_suburban")}
        text.append(f"| {rx} | "+" | ".join(f"{measures[k]['difference_pp']:+.4f}"
                for k in ("clean","six_scene","practical_low_suburban","practical_low_urban"))+" |")
    exposed=evidence["results"]["development_excluded"]
    primary_deltas=[exposed["overall"]["paired"][primary[side]][scene]["difference_pp"] for scene in primary_metrics]
    text.extend(["", f"剔除登记开发包后剩余 {exposed['overall']['count']:,} 包。Clean、低城区和六景等权均值差值依次为 "+
                 "、".join(f"{value:+.4f}" for value in primary_deltas)+" 个百分点。","",link(f"{dataset_name[side]} 独立评分",path),""])

text.extend(["## 训练和实测时延","",
             "| 数据集 | 后段种子／末端种子 | 总参数 | 训练全程 | 训练峰值显存 | 单包恢复 P50 | 恢复和识别 P50 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
for side,x in details.items():
    n=x["native"]
    l=x["latency"]
    text.append(f"| {dataset_name[side]} | {n['stage_seed']}／{n['tail_seed']} | {n['parameters']:,} | "+
                f"{n['training_elapsed_seconds']:.1f} s | {n['peak_cuda_allocated_bytes']/2**30:.2f} GiB | "+
                f"{l['restoration']['p50_ms']:.2f} ms | {l['restored_recognition']['p50_ms']:.2f} ms |")
    text.extend([])
text += ["",
         "训练证据记录批次、源包、损失和完整权重路径。"+link("LoRa 后段训练",readback/"lora-refinement-fit.json")+" · "+
         link("WiSig 后段训练",readback/"wisig-refinement-fit.json")+" · "+link("LoRa 末端训练",readback/"lora-fit.json")+" · "+
         link("WiSig 末端训练",readback/"wisig-fit.json"),"",
         link("含完整控制组的准确率明细",report/"overall.csv")+" · "+link("逐场景同包计数和区间",report/"paired.csv")+" · "+
         link("逐接收机、发射机和日期",report/"groups.csv"),""]
for name,header,rows in (
    ("overall.csv",["dataset","scope","view","method","physical_count","accuracy_percent"],view_rows),
    ("paired.csv",["dataset","scope","view","control","physical_count","repaired","harmed","net","difference_pp","lower95_pp","upper95_pp"],paired_rows),
    ("groups.csv",["dataset","group","value","view","method","physical_count","accuracy_percent","repaired_from_control","harmed_from_control","net_from_control","difference_pp"],group_rows),
):
    with (report/name).open("w",encoding="utf-8",newline="") as out:
        writer=csv.writer(out)
        writer.writerow(header)
        writer.writerows(rows)
proof={"status":"VERIFIED","run_id":run,"truth_last":True,"result":results,"details":details,"priority":priority}
(root/"analysis-evidence.json").write_text(json.dumps(proof,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
(report/"report.md").write_text("\n".join(text),encoding="utf-8")
sys.path.insert(0,str(base/"tools"))
from experiment_registry import event

seen={json.loads(l)["status"] for l in (report/"events.jsonl").read_text(encoding="utf-8").splitlines()}
for status,path in (("TRAINING_COMPLETE",readback/"training-state.json"),
                    ("PREDICTIONS_COMPLETE",readback/"prediction-state.json"),
                    ("ANALYZED",root/"analysis-evidence.json")):
    if status not in seen:
        event(base,run,status,[str(path)],"VERIFIED fixed source fits, frozen prediction coverage or independent score.")
print(json.dumps(results))