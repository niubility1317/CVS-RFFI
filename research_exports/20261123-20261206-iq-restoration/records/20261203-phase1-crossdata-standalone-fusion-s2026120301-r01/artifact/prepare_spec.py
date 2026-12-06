import json
from pathlib import Path

p = Path(__file__).with_name("spec.json")
spec = json.loads(p.read_text(encoding="utf-8"))
run = "20261203-phase1-crossdata-standalone-fusion-s2026120301-r01"
views = ["clean", "practical_high", "practical_mid", "practical_low_suburban",
         "practical_high_urban", "practical_mid_urban", "practical_low_urban"]
root = "n607-project:/runs/" + run
spec.update(
    run_id=run, group_id="phase1-crossdata-standalone-fusion",
    display_name="LoRa 与 WiSig 同数据集独立恢复及融合比较",
    description="每个数据集分别训练物理展开、实增益和两者融合；该侧单方法权重冻结后接入该侧融合。",
    kind="comparison", stage="Phase1",
    authorization="用户要求两个数据集分别训练两类单独方法和融合，训练使用本数据集冻结识别器指导源端通用扰动；训练后自动测试。",
    parent_run_ids=["20261127-phase1-lora-raw8192-r02-r07-r17-s2026113009-r01",
                    "20261128-phase1-lora-raw8192-frequency-quadrature-s2026113037-r01",
                    "20261020-phase1-restoration-unrolled-selfsup-s2026092701-m2-r17",
                    "20261128-phase1-dura-realgain-crossdata-s2026112845-r02"],
    tags=["lora", "wisig", "physical", "real-gain", "fusion", "truth-last"],
)
spec["code"].update(checkout="n607-project:/paired-restoration-comparison/CVS-RFFI-repo",
                    environment="N607 CVS-RFFI, FP32, TF32 off", commit=None, cwd=None)
spec["data"].update(dataset="LoRa Full and WiSig Main", representation="LoRa complex64 [B,8192]; WiSig float32 [B,2,256]",
    contract_ref="lora_rx5_main_v1:392005; WiSig Main original 7/63/30",
    physical_ids_ref="LoRa Full 15 receivers x 2000; WiSig Main 168000 cross_rx/cross_both",
    label_map_ref="Original W24 E104 and Tri-SIG-TIME SSL F0 mappings; truth-side scorer only",
    roles={"L_s":"原合同；本组仅用已授权源 IQ","U_s":"原合同；TX 隐藏","V":"不参与训练"},
    validation_ref="reuse VALIDATED_ONCE source and target handles",
    leo_config_ref="clean and six fixed practical views for test only")
spec["permissions"].update(regime="same-dataset frozen recognizer guidance on generic source-U perturbations",
    query_use="fixed prediction only; target truth after per-row seven-view freeze",
    claim_scope="Historical benchmark exposed; report as developmental comparison, not independent blind confirmation.")
spec["checkpoint"].update(initialization="各侧本域已核实父权重；两单独分支分别重训并冻结后接入同侧融合，门控以同侧通用扰动重新校准。",
    provenance_verdict="待完成各实际参与模块和识别器的逐项同侧来源核验。",
    selection_rule="每行固定最终训练步；低分不取消预登记测试。")
spec["execution"].update(host="N607", launch_owner="当前 Codex 对话",
    gpu_policy="每 GPU 最多一个本运行训练/预测 worker，总容量计入其他 owner；先核实实际空闲显存。",
    remote_run_root=root, remote_log_root=root,
    local_artifact_root="project:/local_artifacts/"+run,
    launch_command=None,
    stop_rule="输入合同或权重来源错误、非有限训练、输出碰撞、烟测失败、预测/评分无法闭合时停止受影响行并保留产物。")
spec["metrics_plan"].update(metric_names=["accuracy","six-scene mean","low urban","paired repairs/harms/net","95% paired interval","RX/TX/day","training cost","B1 latency"],
    dimensions=["dataset","method","scene","receiver","TX","date where available"])
rows=[]
for dataset in ("lora","wisig"):
    for method in ("physical","gain","fusion"):
        row = dict(spec["rows"][0])
        row.update(row_id=dataset+"_"+method, method=method, purpose="candidate",
            config_ref=None, resolved_config_ref=None,
            data_overrides={"dataset":dataset,"source":"same-dataset U_s","source_augmentation":"generic"},
            seeds={"model":None,"split":392005 if dataset=="lora" else 2026092701,
                   "data":None,"augmentation":None,"support":None,"evaluation":2026114681},
            seed_notes="具体模型、源抽样及通用扰动种子在发布前固定；support 不适用。",
            scenario=views, optimizer=None, lr=None, epochs=None, budget_ref=None,
            output_root=root+"/"+dataset+"/"+method, log_path=None, command=None,
            expected_artifacts=["source fit", "frozen weights", "seven-view frozen predictions", "independent truth-last scores"])
        rows.append(row)
spec["rows"]=rows
spec["expected_artifacts"]=["six independent fits", "six frozen prediction matrices", "six truth-last scores", "paired comparison report"]
spec["notes"]=["DRAFT: 尚未发布；训练命令、预算、seed、完整祖先和自动评分链待实现及核实。"]
p.write_text(json.dumps(spec, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
