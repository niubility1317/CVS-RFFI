# WiSig 14-7 冻结前端四组合诊断

本轮 `20261202-diagnostic-wisig-front-factorial-s2026121459-r01`，Git `ce3ee49a1eae9041cc6bf3c7c151f88c050b335a`。目标是解释上一轮联合训练在同权重还原原前端后多判对 41 包的现象。使用 `20261202-phase1-wisig-supervised-front-s2026121449-r01` 的已冻结合法源权重、同一批 600 个物理包、原生 2×256 IQ、同一份冻结默认头和原配对视图。该面板已曝光。本次不训练、不调阈值、无候选晋级。

固定四种组合，每种同一 Clean 与 practical_low_suburban。组合包括 R02／R07 均原始、仅 R02 为新拟合、仅 R07 为新拟合和两者均新拟合。每种均保留相同三段 R17 先验、正实增益、回波参数及冻结的 Clean 判据。旧前端来自已在上一次源域拟合中冻结的原模块，不引入 R69 或历史获胜模型权重。预测先做真实源包烟测。

两次已有端点的全部 2,400 个预测必须在两景逐值复现。固定新矩阵后，由独立 CPU 接入原标签。按同一 R07 条件报告更换 R02 的效应，按同一 R02 条件报告更换 R07 的效应。两千次同包重采样计算交互和配对区间，配置中仅记录原分组，保留逐 TX／日期。

N607 GPU 7，至少 8,192 MiB。远端 CWD `n607-project:/releases/20261202-diagnostic-wisig-front-factorial-s2026121459-r01-release`，输出 `n607-project:/runs/20261202-diagnostic-wisig-front-factorial-s2026121459-r01`，本地 `project:/local_artifacts/20261202-diagnostic-wisig-front-factorial-s2026121459-r01`。命令 `<host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_front_factorial dispatch n607-project:/releases/20261202-diagnostic-wisig-front-factorial-s2026121459-r01-release/runtime.json`。一次传输比对、编译、真实源烟测和启动核验。无非本 run 的停止。技术故障保留部分产物。
