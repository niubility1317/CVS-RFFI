# wisig 冻结融合逐接收机源域核对

只读复用 20261202-phase1-wisig-r17-practical-flow-s2026121099-r01 从合法源 U 训练并冻结的两步恢复版本。零新增训练、超参数拟合或权重选择。使用原默认冻结识别头。并列输入直通、已有强对照和同次候选未编辑锚点。单独加载固定 DURA v1.0 Graph-RR 和匹配 WiSig 纯实增益。

三个视图为 Clean、Practical 低城区和低郊区。同物理包、固定顺序、完整源域预测冻结后才用独立 CPU 读取源标签。源 RX 为 1, 3, 4, 6, 8。既有 source V Full 缓存全量，每台源 RX 360 包，每个 RX 与日期 120 包。正式目标用 Residual，差异并列报告。 固定种子 2026121109。报告全组和逐接收机正确数、改对改错、净差与 95% 物理包配对重采样区间。以描述性源 V 复核对照此前同模型历史风险面板。源样本和正式目标样本均在各自角色，可能存在历史曝光。没有新的晋级规则或目标访问。归档正式最差接收机数据和同版既有风险面板保持只读。

N607 普通账户。GPU 1，至少 6,144 MiB。 Git 026e9ebe03de6519a154808f8f84e3978ea10f67。FP32，现有数值策略。工作目录 \home\<host-user>\2510044040\CV-SincNet\releases\20261202-phase1-wisig-practical-flow-source-rx-audit-s2026121109-r04-release。启动命令 <host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_source_receiver_audit dispatch \home\<host-user>\2510044040\CV-SincNet\releases\20261202-phase1-wisig-practical-flow-source-rx-audit-s2026121109-r04-release/runtime.json。唯一输出 \home\<host-user>\2510044040\CV-SincNet/runs/20261202-phase1-wisig-practical-flow-source-rx-audit-s2026121109-r04。

首个预测进程先完成 2 包合法源 U 的真实权重检查，随后读 V IQ。若协议、数据、实际默认头、资源或预测完整性故障，则退出该 run 并保留证据。预期产物为 source-predictions.npz、source-predictions-frozen.json、panel.json、source-score.json 与预测日志。独立打分命令在同一发布目录使用 CUDA_VISIBLE_DEVICES='' 和 <host-home>/.conda/envs/CVS-RFFI/bin/python -m experiments.pamf_lora_main.dura_real_gain_source_receiver_audit score \home\<host-user>\2510044040\CV-SincNet\releases\20261202-phase1-wisig-practical-flow-source-rx-audit-s2026121109-r04-release/runtime.json。

两次 WiSig 发布先后在真实源权重检查阶段出现历史归档导入冲突，均未读源 V IQ。新入口先单独绑定冻结 Graph-RR 包，再按原候选归档加载候选和对照。沿用上一版固定物理包、场景和步骤。新增训练和目标访问均为 0。

r03 退出原因是环境中 experiments.__path__ 为命名空间对象。修复后的同一归档来源和导入顺序已在 N607 通过 CPU 实际解析，保持其余配置与全部源物理 ID 不变。
