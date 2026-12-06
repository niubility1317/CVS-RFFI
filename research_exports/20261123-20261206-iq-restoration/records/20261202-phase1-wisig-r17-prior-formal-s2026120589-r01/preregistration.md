# WiSig R17 三段先验正式七景

## 候选和矩阵

候选固定为通过预登记筛查的 20261202-phase1-wisig-r17-prior-target-s2026120589-r01 第 1,200 步权重。通过的独立评分、训练身份、恢复器、识别器和默认头全部锁定。按既有数据合同覆盖全部 7 台登记测试接收机、168,000 个物理包。矩阵为 clean、practical_high、practical_mid、practical_low_suburban、practical_high_urban、practical_mid_urban、practical_low_urban。原生 [B,2,256] 注册七景 IQ，两个连续物理 ID 分片后按原顺序合并。原 Tri-SIG-TIME SSL F0 默认头，复用全量直通、DURA v1 Graph/RR 和源训练匹配实增益的盲判决。正式推理只计算候选，不重读其他恢复器、目标标签和目标统计。

## 执行、冻结和独立评分

N607 GPU 7 和 1，每张卡仅一个本 run worker，启动至少 8,192 MiB 空闲，FP32、TF32 关闭。每个 worker 按 512、256、128 依次以无查询真实源包确认显存及批量复现，选择其通过的首个预登记批量。Git 1ece61e47f023d167fff059d033803e18c8840d9。工作目录 n607-project:/releases/20261202-phase1-wisig-r17-prior-formal-s2026120589-r01-release。命令 <host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_stationary_prior_formal dispatch n607-project:/releases/20261202-phase1-wisig-r17-prior-formal-s2026120589-r01-release/runtime.json。不可覆盖输出 n607-project:/runs/20261202-phase1-wisig-r17-prior-formal-s2026120589-r01。按接收机或连续物理行分片，冻结所有注册单元。预计记录各分片批量、峰值显存、预测时长、完整盲预测及冻结状态。如数据合同、真实源预测、原生接口或正式矩阵完整性失败，停止对应 run 并保留现有输出。

两侧正式预测均完整冻结后，才启动独立 CPU 模式 experiments.pamf_lora_main.dura_real_gain_stationary_prior_formal 中的 score-lora 和 score-wisig。标签与匹配控制在评分侧用物理顺序连接，报告逐景准确率、六景等权均值、低城区、Clean、同包改对改错、按接收机分层配对区间、TX、接收机及日期分组。副表排除本目标已登记的当前及之前七个筛查面板共 7,400 包。全量历史基准已有曝光，副表也保留这一说明。最终判断分别要求正式六景、低城区和 Clean 均达到强对照，再审阅逐场景及接收机退化。

[WiSig 晋级评分](../20261202-phase1-wisig-r17-prior-target-s2026120589-r01/artifact/readback/screen-score.json) · [WiSig 冻结训练来源](<project:\local_artifacts\20261202-phase1-wisig-r17-prior-target-s2026120589-r01\readback\fit.json>)
