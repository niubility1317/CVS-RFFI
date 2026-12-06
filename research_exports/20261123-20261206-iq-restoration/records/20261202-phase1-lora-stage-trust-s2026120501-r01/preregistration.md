# LoRa Practical 逐级校准恢复

## 候选和训练

逐级实增益恢复仍使用原 R02、R07 和三段 R17。新增逐包修正强度来自 R07 的两条残差、方差和归一化短时相关性。对源 clean 和两份匹配 Practical 特征拟合带岭项的线性判别方向。各源会话每五包留一，合计 770 包校准，以各源会话 clean 分数 95% 分位的最大值定参考线。方向使用其余 3,070 个源物理包。训练与部署都从同一实际 IQ 计算特征并用同一连续强度函数。

复用合法源配对缓存 20261201-phase1-lora-unified-source-coverage-s2026120361-r02 的 3,840 个 U 包，父版权重固定于 20261201-phase1-unified-inherited-fusion-source-s2026120171-r02 和其实际归档。固定 W24 E104 原默认头提供同包 clean 软分布。更新 32 频带调节器，采用原版同包一致性、困难视图和 Clean 保持损失。只计算数据集已固定的强分支以减少无用参考输出和分类骨干前向。AdamW 0.0008，固定 960 步、batch 4、种子 2026120501。新头独立训练，保持各自原生接口。无硬伪标签、源 U 真 TX、源 V、目标 IQ、目标真值或目标统计进入训练或校准。

## Clean 和低城区

复用 RTL-6 的 400 个开发包，和上一版无校准的逐级实增益在同包比较。 历史全量结果已有曝光。固定面板种子 2026120381，只预测 Clean 和 practical_low_urban 的 400 包。两侧预测均冻结后独立 CPU 真值评分。较 DURA 和原实增益各要求低城区总净增至少 4 包，两个半区各至少 2 包，Clean 最多净减 1 包。保留同包配对区间与分组。达到阈值才扩展至该数据集全接收机 Clean 加六种 Practical。

## 执行

Git c36ad0407c49687c59ea21eb9e7e56d33dfc910b，N607 GPU 0，空闲至少 8,192 MiB，FP32 且 TF32 关闭。CWD n607-project:/releases/20261202-phase1-lora-stage-trust-s2026120501-r01-release。命令 `<host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_stage_trust_run dispatch n607-project:/releases/20261202-phase1-lora-stage-trust-s2026120501-r01-release/runtime.json`。独立输出 n607-project:/runs/20261202-phase1-lora-stage-trust-s2026120501-r01。记录真实源包烟测、校准分布、训练和冻结权重、B1 成本、两景盲预测与独立评分。数据权限、有效梯度、原生 I/Q 或配对预测完整性失败时终止对应 run，保留产物。
