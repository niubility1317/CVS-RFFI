# WiSig 联合训练 R02、R07 和实增益先验

本轮使用 `20261202-phase1-wisig-supervised-front-s2026121449-r01` 和 Git `72310d2e5b819c15fd7b791509b547eb69a13b31`。对照原合法统一融合父版，固定源数据与训练细节。保留 LoRa 已通过三项正式指标的 R07 短回波版和全部原产物。

## 结构与训练

沿用原生 2×256 的 WiSig 双侧短回波与三段 R17 实增益展开，训练 R02、R07、已有三段先验、实增益条件头和四个回波缩放量。用冻结原 R02／R07 副本计算 Clean 保护信号，使训练和部署的判断路径一致。近 Clean 的回退仍混回原生实收 IQ。同权重还原原前端的消融仅复位 R02 和 R07，保留训练好的先验、实增益和回波参数。另保留无回波、无 Clean 保护，以及冻结完整 R17 的真实判决。

使用 WiSig Main 合法源 U 的 6,480 个物理包、15 个接收机和日期组及固定同包 Clean／两次 Practical 观测。沿用此前明确授权的源 Clean 教师软分布和同一恢复后波形前向，教师为冻结 Tri-SIG-TIME SSL F0 默认头。继承只从已核验的原 R02、R07、R17 和原生实增益。训练只访问该源 U 配对。硬伪标签为零，源 U 真 TX、源 V、目标 IQ、真值或统计均不进拟合。此前正式候选和 R69 只作对照。
保留原软身份会话和三个阶段的 MAP 中心损失，增加归一化粗恢复误差（0.08）、同包前向误差（0.12）和逐包方差（0.01）。固定 AdamW 900 步、批量 30、训练种子 2026120619。R02、R07 的学习率均为 0.00002，先验 0.00003，实增益条件头 0.0008，回波缩放 0.004。按最后一步冻结。

## 固定实测与晋级

在盲索引 index-2 的 24,000 个注册包中排除上一轮及本线程多次使用的 `20261202-phase1-wisig-echo-identity-s2026121429-r01` 精确 600 包，种子 2026121449 无放回另抽 600 包在 Clean 和 practical_low_suburban 实测。历史全部 24,000 包属于已曝光正式总体。本轮抽样与排除面板无重叠。候选、消融和匹配对照严格同包。全部新预测冻结后独立连接真值，核验硬件接收机 14-7，报告两个固定分半、配对区间、TX 和日期。
晋级要求相对匹配 DURA 和实增益的低郊区分别净增至少 6 包，两个半区各净增至少 2 包，Clean 各至多净少 1 包。达到后才扩展 WiSig 正式七景。LoRa 路径和权重与此前完整正式评分相同。按两侧正式成绩与分组表现判断总目标。

## 执行登记

N607 普通账号。GPU 7，启动时至少可用 8,192 MiB。FP32、TF32 关闭；不可覆盖 CWD `n607-project:/releases/20261202-phase1-wisig-supervised-front-s2026121449-r01-release`、输出 `n607-project:/runs/20261202-phase1-wisig-supervised-front-s2026121449-r01` 和本机 `project:/local_artifacts/20261202-phase1-wisig-supervised-front-s2026121449-r01`。运行 `<host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_supervised_front_run dispatch n607-project:/releases/20261202-phase1-wisig-supervised-front-s2026121449-r01-release/runtime.json`。
一次发布包校验和、远端编译与真实源包烟测。核验所属 PID、命令、CWD、GPU 和日志增长。只因实际数据权限、非有限数值或系统性执行失败停止本 run，保留历史和其他 owner 产物。
期望冻结权重、训练与时延记录、新旧面板关系、冻结盲预测和独立配对评分。
