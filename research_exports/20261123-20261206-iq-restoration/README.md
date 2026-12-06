# LoRa 与 WiSig IQ 恢复研究归档

归档区间为 **2026-11-23 至 2026-12-06**，按关联实验编号日期和方法谱系识别，包含 LoRa W24 原生恢复、WiSig 物理恢复、DURA 与实增益融合、同构 IQ 恢复、相关识别器及数据参照、消融、复验、失败和计划记录。文件与远端分支按截至 2026-12-06T20:40:22+08:00 的可读取证据归档。登记、结果报告和原始产物定位彼此独立。

- [研究成果与主要结果](highlights.md)
- [完整逐项清单](inventory.csv) · [每个文件的来源和 GitHub 原件](files.csv)
- [代码来源分支](source_branches.csv) · [登记引用的执行提交](execution_revisions.csv)
- [原始产物存储引用](storage_references.csv) · [保留在原存储的文本证据计数](held_back.csv)
- [DURA 可编辑图稿](figures/README.md)

共收录 **1543 个记录组**，其中 **1530 个**来自实验登记或报告目录，另有 **13 个**只能定位到独立产物目录。共收录 **12363 份可公开研究文件或图稿**，包含 88 份不同内容的历史版本及 10 张 SVG。文件数量与实验次数分别统计。每条运行的状态与结论以归档中的实际报告和评估证据为准。

源代码按执行提交或原研究分支的不可变 GitHub 链接访问，各分支保留自己的实现与历史。版本不同的同名文本用 `variants/vN/` 保存。报告中的 `project:/`、`n607-project:/`、`paper-export:/` 和 `worktree:/` 是既有存储的定位符。原始 IQ、权重、逐包真值与预测、原始日志和运行凭据留在项目原存储。公开版提供实验设定、聚合评分、配对诊断、分组和工程开销等证据。

## 按实验编号日期浏览

| 日期 | 记录数 |
| --- | ---: |
| [2026-11-23](by-date/20261123.md) | 64 |
| [2026-11-24](by-date/20261124.md) | 139 |
| [2026-11-25](by-date/20261125.md) | 132 |
| [2026-11-26](by-date/20261126.md) | 73 |
| [2026-11-27](by-date/20261127.md) | 44 |
| [2026-11-28](by-date/20261128.md) | 330 |
| [2026-11-29](by-date/20261129.md) | 77 |
| [2026-11-30](by-date/20261130.md) | 182 |
| [2026-12-01](by-date/20261201.md) | 87 |
| [2026-12-02](by-date/20261202.md) | 195 |
| [2026-12-03](by-date/20261203.md) | 64 |
| [2026-12-04](by-date/20261204.md) | 11 |
| [2026-12-05](by-date/20261205.md) | 17 |
| [2026-12-06](by-date/20261206.md) | 128 |

## 登记状态快照

| 状态 | 记录数 |
| --- | ---: |
| ANALYZED | 838 |
| ARTIFACTS_COMPLETE | 17 |
| FAILED | 63 |
| PARTIAL | 5 |
| PLANNED | 30 |
| PREDICTED | 2 |
| PREDICTIONS_COMPLETE | 6 |
| QUEUED | 11 |
| REPLACED | 30 |
| RUNNING | 64 |
| STOPPED | 11 |
| TRAINING_COMPLETE | 34 |
| UNREGISTERED_SNAPSHOT | 432 |

## 实验代码和原始研究分支

| GitHub 来源 | 归档所用提交 |
| --- | --- |
| [codex/dura-real-gain-fusion-20261128](https://github.com/niubility1317/CVS-RFFI/tree/758df7548687bd4f75fcd250e32c667d6b044258) | `758df7548687` |
| [codex/dura-real-gain-relative-map-replication-20261203](https://github.com/niubility1317/CVS-RFFI/tree/826c3b719ecbe202619728680e3c32bf920526fd) | `826c3b719ecb` |
| [codex/lora-dura-identity-action-20261124](https://github.com/niubility1317/CVS-RFFI/tree/a2fa434bbab08b13aa7c91e99ec182cf1e851b47) | `a2fa434bbab0` |
| [codex/lora-dura-performance-20261126](https://github.com/niubility1317/CVS-RFFI/tree/586b5a32ee5ec3b1a9f722e9187823f6d9917b3a) | `586b5a32ee5e` |
| [codex/lora-dura-stage-supervision-20261124](https://github.com/niubility1317/CVS-RFFI/tree/a8df16832f403e1a93fa304cfde7809cc8b40ae4) | `a8df16832f40` |
| [codex/lora-external-training-audit-20261122](https://github.com/niubility1317/CVS-RFFI/tree/34447ae374b2482f7360e5caf7eb37b5b295706b) | `34447ae374b2` |
| [codex/lora-pamf-tri-tuning-20261125](https://github.com/niubility1317/CVS-RFFI/tree/0d5a7415155a4e1761b451735744ef9e9a59cf36) | `0d5a7415155a` |
| [codex/lora-w24-chirp-components-20261126](https://github.com/niubility1317/CVS-RFFI/tree/c25627b150393611292238335541cf3081654ee3) | `c25627b15039` |
| [codex/lora-wisig-packet-dura-20261127](https://github.com/niubility1317/CVS-RFFI/tree/9cc26dcb3c4b310b29071962325b8ec0912d1891) | `9cc26dcb3c4b` |
| [codex/paired-restoration-comparison-20261203](https://github.com/niubility1317/CVS-RFFI/tree/df773dd22aaeb35b307d9f951ed43c1ff7fbf9a4) | `df773dd22aae` |
| [codex/pamf-advisor-supplements-20261124](https://github.com/niubility1317/CVS-RFFI/tree/a3295f8ef498656b13b4eff6aee19a99ce7dcc14) | `a3295f8ef498` |
| [codex/pamf-paper-full-cohort-20261204](https://github.com/niubility1317/CVS-RFFI/tree/58de71d6201fa348241cae9a4ebb0fdc0e3a27f4) | `58de71d6201f` |
| [codex/pamf-wisig-branch-style-20261124](https://github.com/niubility1317/CVS-RFFI/tree/3b8ee3c680a5baaee6553bc2d912f66ab271ae93) | `3b8ee3c680a5` |
| [codex/pamf-wisig-preamble-bcd-20261125](https://github.com/niubility1317/CVS-RFFI/tree/038d569b14e620db0fa30db9c74a8116087c3cab) | `038d569b14e6` |
| [codex/shared-iq-restoration-20261203](https://github.com/niubility1317/CVS-RFFI/tree/8d103b8e6220698376646566def31c7a00015610) | `8d103b8e6220` |
| [codex/unified-dual-branch-upgrade-20261201](https://github.com/niubility1317/CVS-RFFI/tree/1c6d180c5c08fbdd1c22bbb5a056b1f57473cad5) | `1c6d180c5c08` |
| [codex/unified-r17-prior-formal-4800-20261202](https://github.com/niubility1317/CVS-RFFI/tree/6e1f6b415258b1c9601b567d4562021d891ce320) | `6e1f6b415258` |
| [codex/unified-restoration-20261130](https://github.com/niubility1317/CVS-RFFI/tree/89e52b3e94b98a09542b841d9e4c8c5cb93b8780) | `89e52b3e94b9` |
| [codex/wisig-blind-dura-stress-20261125](https://github.com/niubility1317/CVS-RFFI/tree/d4ff55a9170f03fbdaeaeee8ca3d0f9795728a0d) | `d4ff55a9170f` |
| [codex/wisig-channel-estimation-20261125](https://github.com/niubility1317/CVS-RFFI/tree/23750e559782077f467a2d899ab99c4301a31763) | `23750e559782` |
| [codex/wisig-dura-hardmix-20261126](https://github.com/niubility1317/CVS-RFFI/tree/794fe15bf653fc3a4c810389f37e6337c553fbae) | `794fe15bf653` |
| [codex/wisig-lora-recovery-comparison-20261124](https://github.com/niubility1317/CVS-RFFI/tree/79f7f89e25556c83ea83bfcb04d472f2a6964c54) | `79f7f89e2555` |
| [codex/wisig-r69-screen-audit-20261128](https://github.com/niubility1317/CVS-RFFI/tree/f40f9448c5afcbbb0fd7ba2bb034fa60782ed050) | `f40f9448c5af` |
| [codex/wisig-receiver-recovery-20261123](https://github.com/niubility1317/CVS-RFFI/tree/6766a75b34fd42f6b9ff76cff74d1e74599c0a84) | `6766a75b34fd` |
| [work/cvs-active](https://github.com/niubility1317/CVS-RFFI/tree/b9c5ae5f55b7ad029d0a1214ac11d5c375a344ab) | `b9c5ae5f55b7` |
