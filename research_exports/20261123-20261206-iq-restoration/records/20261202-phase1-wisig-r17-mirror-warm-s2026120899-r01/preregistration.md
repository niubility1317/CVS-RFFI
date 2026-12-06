# WiSig 镜像频点反演粗参考 Practical 筛查

## 机制和来源

保留 256 点原生 float32 I/Q，冻结 Tri-SIG-TIME SSL F0，初值使用增强粗参考。固定 R07 的主项、镜像项和反射 FIR。由当前包的 R07 输出在频域形成成对的正、负频点 2×2 反演，输入是精确时变 R07 对原 R02 粗输出的残差。采用正值镜像对称正则和逐频点实增益，把反演的修正与原生实增益方向合并，修正的范数最多为原 R02 粗参考的 25%。增强的 R02 粗参考进入各段先验。后续使用原时变 R07 反射前向及精确伴随，两步 CG 暖余量复用。LoRa 的实增益初值保留，WiSig 的增强粗参考也作为初值。同权重关闭粗参考替换为消融。

源冻结初始化为已经核验的数据合同和未污染来源 20261201-phase1-unified-inherited-fusion-source-s2026120171-r02。本轮不加载固定 WiSig DURA v1.0 或其派生权重。R02、R07 和原生实增益部件冻结，拟合三段 R17 先验、共享实增益调节和新增镜像频谱头。仅复用 6480 个合法源 U 的两组 Practical 模拟接收和同包 clean，以及已经核准的冻结默认头软分布。种子 2026120899、批量 30、720 步末次固定。损失含成对软分布保持、源 MAP 先验目标和粗参考回归，无 U 真 TX、硬伪标签、源 V 或目标数据进入训练、拟合、选模。

## 实际冻结测试

14-7（index-2） 是历史正式测试出现最大接收机退化的代表。固定使用旧面板种子 2026120789 的 600 个已登记物理包。本轮唯一困难场景固定为 Practical 低郊区，因为同接收机历史正式和逐级回放均记录到明显退化；同时检查 clean。面板和原全量测试有历史曝光，实际候选仅在权重和原默认头固定后生成盲预测。两侧全部预测和消融固定后独立 CPU 连接真值。报告直通、同口径 DURA 和实增益、候选、同权重消融、冻结实增益分支、原正式 R17、配对区间和 TX／日期分组。

低郊区相对每个匹配恢复对照净增至少 6 包、两个固定半区各至少增 2 包，clean 相对强对照最多净减 1 包。达到时先用完全相同冻结权重复核低城区与 clean，再按原标准升级完整七景。数据、权重、设备、真实源检查或预测出现系统技术故障时，停止本 run 并保留已有结果。

## 发布

提交 e88eade105b823d6eda63f5f96a4dfecac27a422。N607 GPU 7，至少空闲 8192 MiB，FP32、TF32 关闭。工作目录 n607-project:/releases/20261202-phase1-wisig-r17-mirror-warm-s2026120899-r01-release。实际命令 <host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_mirror_warm_run dispatch n607-project:/releases/20261202-phase1-wisig-r17-mirror-warm-s2026120899-r01-release/runtime.json。独立输出 n607-project:/runs/20261202-phase1-wisig-r17-mirror-warm-s2026120899-r01。

本地发布命令 project:/local_envs/phase1-cu128/Scripts/python.exe -m experiments.pamf_lora_main.dura_real_gain_mirror_warm_run publish --repo n607-project:/dura-real-gain-fusion/CVS-RFFI-repo --output project:\local_artifacts\20261202-phase1-wisig-r17-mirror-warm-s2026120899-r01\release --context project:\local_artifacts\20261202-phase1-wisig-r17-mirror-warm-s2026120899-r01\context.json --ssh-config project:/tools/n607_ssh_config --dataset wisig

预期真正权重的无目标检查、同权重消融、冻结权重、单包时延、两景盲预测及独立评分。20 个聚焦本地用例和一次独立 P0/P1 复核通过。
