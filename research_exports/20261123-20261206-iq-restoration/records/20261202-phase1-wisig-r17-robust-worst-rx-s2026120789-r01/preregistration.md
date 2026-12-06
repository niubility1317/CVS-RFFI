# WiSig 历史最差接收机的 Practical 冻结诊断

## 固定选择

类别加权 4,800 步和三段 R17 正式结果相对 DURA 分别下降 10.1625 和 8.7944 个百分点。历史盲清单已核实硬件 14-7 对应登记索引 2。 从 14-7（登记索引 2） 的 24,000 登记物理包中按固定种子 2026120789 无放回抽 600 包，在 Clean 和 practical_low_urban 生成同包预测。选择依据为已曝光的全量正式逐接收机六景。主筛查使用另一台接收机。本诊断独立登记，结果只用于分组与风险诊断，沿用原晋级和正式验收规则。

## 权重、发布和评分

只读复用 20261202-phase1-wisig-r17-robust-likelihood-s2026120769-r01 已冻结的 600 步权重及源训练合同，等父 run 进入 PREDICT 或预测冻结后启动。恢复器的稳健似然开关共用权重、当前包和原默认头。输入和匹配对照沿用各自原生协议。新增训练为 0，各 GPU 以独立目录运行。两侧本诊断全部预测固定后独立 CPU 评分，报告准确率、每个匹配对照的同包改对和改错、区间及分组；当前两景矩阵保留历史曝光状态。

Git adab4ba0e5080c2982fdb3a28cb525c1b20c8ea6，N607 GPU 2，空闲至少 8,192 MiB，FP32，TF32 关闭。CWD n607-project:/releases/20261202-phase1-wisig-r17-robust-worst-rx-s2026120789-r01-release，命令 <host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_robust_likelihood_run dispatch n607-project:/releases/20261202-phase1-wisig-r17-robust-worst-rx-s2026120789-r01-release/runtime.json。独立输出 n607-project:/runs/20261202-phase1-wisig-r17-robust-worst-rx-s2026120789-r01。预期真实源包无目标检查、两景预测、开关读出、冻结状态、时延和独立评分。设备、权重、数据或盲预测不完整时停止对应诊断并保留已有产物。相关本地检查与独立 P0/P1 复核通过。
