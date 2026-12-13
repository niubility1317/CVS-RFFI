# LoRa 正式 STAR B 校相相对谱三种子验证 2026092703

固定已指定的校相相对谱模型。复用 02 已评分记录，01 与 03 从零训练。保持原配方和模型，批量读取统计量以减少同步。

## 预登记

本行模型种子 2026092703，从零训练。完整输入 2×8192，校相后拼接 8×128 个相对频谱点，内部 2×9216。固定 lora_rx5_main_v1:392005，源 L/U/V 为 2800、25200、12000 包，隐藏 U 真值。保留原 STAR B 联合分类头、配对采样、双 BN、源端星地增强和普通双置信度 PL 0.95。Adam 主学习率 0.0005，L16/U32，175 步 × 200 轮。第 80 轮冻结教师，源 V 校温，第 81 轮起 PL，第 151 至 200 轮参数平均。

单行预测 15 台未见接收机各 2000 个 clean 包。全部冻结后独立评分。02 参考种子已经公开评分，未继承任何权重。三行完整后报告各行及均值和样本标准差，标明复用行。历史基准已暴露，目标得分不参与选模。

执行提交 7586d38977acead1306aa5469a0647807f839bb7。28 项定向测试和独立 P0/P1 审查通过。见[执行配置](experiment.json)和[状态记录](events.jsonl)。N607 独占本任务的一组候选卡 1、3、5、7，仅使用其中一张，按共享授权核实空闲至少 7500 MiB。仅在本 run 的源数据协议、真实源 smoke、训练进程、非有限 loss 或冻结预测技术错误时停止；保留所有其他 owner 与历史产物。

    "C:/Users/lh594/.conda/envs/ssr-gpu/python.exe" -u -m experiments.pamf_lora_main.star_b_iq8192_e200_delivery publish --repo "E:/codex/home/worktrees/lora-pamf-tri-tuning/standard_ce_baselines_20261010" --output "E:/type10-7/local_artifacts/20261213-phase1-lora-star8192-aligned-e200-pl095-s2026092703-r01/release" --context "E:/type10-7/local_artifacts/lora_main_20261121/phase1_runtime_source.json" --ssh-config "E:/type10-7/tools/n607_ssh_config" --variant aligned-s03-fast

    "C:/Users/lh594/.conda/envs/ssr-gpu/python.exe" -u -m experiments.pamf_lora_main.star_b_iq8192_e200_report --root "E:/type10-7" --repo "E:/codex/home/worktrees/lora-pamf-tri-tuning/standard_ce_baselines_20261010" --ssh-config "E:/type10-7/tools/n607_ssh_config" --dataset "G:/SAVE/数据集/F_Research_20261126/FULL wisig/Radio Frequency Fingerprint LoRa Dataset With Multiple Receivers" --variants aligned-s01-fast aligned-s03-fast

## 启动核验

N607 VERIFIED。单归档传输、远端编译、真实源 L16/U32 权重回读通过。控制器 PID 3504624，训练 PID 3505104，GPU 3。已核对父子关系、工作目录、命令、显存与增长日志。前 1 轮平均 19.96 秒，完整耗时以训练收尾为准。

独立评分器 PID 34480。三行全部完成后汇总至 `E:/type10-7/local_artifacts/20261213-phase1-lora-star8192-aligned-e200-pl095-s2026092702-r01/readout/three-seed-validation.json`。见[启动记录](E:/type10-7/local_artifacts/20261213-phase1-lora-star8192-aligned-e200-pl095-s2026092703-r01/launch_readback.json)和[发布记录](E:/type10-7/local_artifacts/20261213-phase1-lora-star8192-aligned-e200-pl095-s2026092703-r01/release/submit.json)。

## 自动评分完成

200 轮训练完成；源训练 2800/2800（100.00%），源验证 10746/12000（89.55%）。冻结 15 个目标接收机的 30000 条 clean 预测后独立评分：27056/30000（90.19%），Macro-F1 90.17%。PL 启用后接受/曝光 307104/672000。结果为单种子；目标基准此前已暴露。
