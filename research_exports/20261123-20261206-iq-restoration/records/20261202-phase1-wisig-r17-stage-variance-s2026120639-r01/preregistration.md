# WiSig Practical 逐段方差校准

## 候选结构与原权限

每段 R17 从逐包原 R07 方差、当前观测残差、反投影、原实增益差、阶段位置等计算整包有效方差。倍率限于 0.25 至 4，零初始化保持原方差。三段先验中心按同段有效方差构造。合法源 clean 经 R07 投影，与受扰观测差的功率一半作每个实坐标的方差目标。Clean 的目标倍率为 1，原源 Clean 校准限制推理修正强度。方差损失权重 0.20，Clean 组内权重 0.25。训练沿用源会话加权、MAP 先验目标和识别保持。运行时只输入逐包 IQ。

从 20261202-phase1-wisig-r17-session-risk-s2026120619-r01 所用的合法共同父版重新训练，保持种子 2026120619、6,480 个合法源 U、15 个会话、两 Practical 配对和同一源信道生成规则。固定 R02、R07、原生实增益和 Tri-SIG-TIME SSL F0 默认头。更新 R17 三段先验、实增益频带头和方差头，共 1,200 步、batch 15。先验学习率 0.00003，两个新头各 0.0008。冻结 Tri-SIG-TIME SSL F0 提供软分布，无硬伪标签、源 U 真 TX、源 V、目标 IQ、目标真值及统计进入训练。匹配种子版本仅作为独立评价对照，同时使用上一版正式 R17 和已登记的 DURA、实增益及直通。

## 固定筛查和晋级

复用 20261202-phase1-wisig-r17-session-risk-s2026120619-r01 的完整盲 ID 面板，在 7-14 的 1200 包上测试 Clean 和 practical_low_urban。两侧面板和历史全量已曝光，本轮用于同一物理包归因。两侧盲预测固定后由 CPU 独立评分。相对匹配 DURA 和实增益分别要求低城区净增至少 12 包、两半各至少 4 包、Clean 最多净减 3 包。保留同包变化、区间和分组。达到晋级门槛才启动全接收机七景。

## 执行

N607 GPU 7，沿用匹配种子实验设备，空闲至少 8,192 MiB，FP32、TF32 关闭。Git 64a60bc7ac73760f6ea75d7c54eacc327d0269b2。CWD n607-project:/releases/20261202-phase1-wisig-r17-stage-variance-s2026120639-r01-release。命令 <host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_stage_variance_run dispatch n607-project:/releases/20261202-phase1-wisig-r17-stage-variance-s2026120639-r01-release/runtime.json。独立输出 n607-project:/runs/20261202-phase1-wisig-r17-stage-variance-s2026120639-r01。预期真实源包烟测、训练日志、冻结权重、B1 时延、两景盲预测和独立评分。设备、数据、实际梯度或冻结产物完整性失败时停止对应实验并保留已有材料。
