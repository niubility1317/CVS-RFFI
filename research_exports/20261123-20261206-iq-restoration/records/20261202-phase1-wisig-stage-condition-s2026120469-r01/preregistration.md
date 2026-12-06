# WiSig Practical 逐级实增益先验

## 候选

共享 32 频带实增益调节器，调节每一级 R17 先验输入和两步共轭梯度更新。输入仅为当前包 IQ。WiSig 从R02 粗恢复开始，保持原生接口 float32 [B,2,256] 及冻结 Tri-SIG-TIME SSL F0 默认头。LoRa 相对原实增益的 IQ 改变量范数受 20% 上限约束。WiSig 零初始化输出须与归档继承版 R17 后验逐元素相等。两侧各自训练一份新模块，原生实增益及三段 R17 等父版权重保持冻结。假设是较早进入先验的实增益信息会减少低城区的同包错判。

## 合法源训练

使用缓存 20261201-phase1-wisig-unified-source-coverage-s2026120369-r02 的 6,480 个合法 U 源包和每包两条同源 Practical 模拟观测。源分组为 15 组，每组 432 包。固定 AdamW 学习率 0.0008 和 900 步，batch 15，种子 2026120469。新模块零初始化末层。冻结 Tri-SIG-TIME SSL F0 原默认头给出同包 clean 的软分布。训练使用双观测一致性、最难观测损失、原强分支保持、Clean 波形保持及 Clean 直通软分布保持。无硬伪标签、源 U 真 TX、源 V、目标 IQ、目标真值或目标统计。原统一恢复权重来源 20261201-phase1-unified-inherited-fusion-source-s2026120171-r02，完全匹配已核对归档 20261201-phase1-unified-inherited-routing-formal-s2026120191-r01。DURA v1.0 只作评分侧同包对照。

## 审查矩阵

20-1 有 24,000 个合规物理包。排除本目标三组共 2,600 包，再从其中固定取 1,200 包。 历史完整七景已曝光。本轮使用与本目标既有小面板分离的包，作配对验证。固定接收机 index-7，种子 2026120469。预测范围为 Clean、practical_low_urban。两侧均冻结后各自独立接入评分真值。对 DURA 和原实增益分别要求低城区总净增至少 12 包、两半各净增至少 4 包、Clean 最多净损 3 包。报告直通、两个主要对照及归档统一版、同包改对改错、配对 95% 区间和可用分组。达到筛查标准才扩展全接收机的 Clean 加六种 Practical。

## 发布

Git `aaea0945a1aae3a7ac87922e4a6ffc873140d4d1`。N607 GPU 3，至少 8,192 MiB 空闲，FP32、TF32 关闭。工作目录 `n607-project:/releases/20261202-phase1-wisig-stage-condition-s2026120469-r01-release`。命令 `<host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_stage_conditioning_run dispatch n607-project:/releases/20261202-phase1-wisig-stage-condition-s2026120469-r01-release/runtime.json`。独立输出 `n607-project:/runs/20261202-phase1-wisig-stage-condition-s2026120469-r01`。应产生源真实无查询 smoke、训练日志、fit.json、冻结 model.pt、已定两景预测和 B1 源包实测时延。若权限、匹配来源、真实烟测、有效梯度或两景预测完整性失败，停止对应 run 并保留产物。
