# WiSig 的 I/Q 残差精度矩阵

## 方法和固定来源

独立 run `20261203-phase1-wisig-iq-residual-precision-s2026120329-r01`，代码 `9b67dbf43ff9930ab8a9684108080c7118da1a53`。测试在 DURA 每段求解中，是否可利用当前包残差的 I/Q 相关性改善物理一致性。每段求 (r=y-A(x))，将相邻不重叠的复数差分分为前后两半，分别计算功率加权的归一化二阶复矩。差分功率以各半区均值的四倍截断。对两半的复矩取均值，乘两者方向余弦的非负部分。将得到的复共轭项系数限幅为 0.35。用实自伴随因子同时变换观测与 R07 正向和伴随，保持原精度的平均特征值及原标量方差。共用同一 R17 先验、逐频实增益、短回波、三段各两步 CG 和最终保护。候选为一套固定公式，零新增拟合。

与未加权父版加载完全相同的 `20261202-phase1-wisig-echo-identity-s2026121429-r01` 已登记末步参数。复核真实源证据与 checkpoint 记录一致，沿用各自合法 R02／R07／R17 和实增益来源。历史 DURA v1.0 仅作匹配外部对照。使用原生 float32 [B,2,256]，I 在第 0 通道 和冻结 Tri-SIG-TIME SSL F0 原默认头。训练、校准、识别器训练读取、硬伪标签和源真 TX 访问均为零。历史父版训练权限及真实成本从 `model-source.json` 提取。两侧共享同一精度计算，本轮独立于正在执行的观测残差实增益与 Clean 选路。

## 两场景实测

14-7（index-2）的 800 包，Clean 与 Practical 低郊区。固定种子 2026120329，排除此对话最近五份物理面板共 3,600 包，包括上一轮 20261203-phase1-wisig-prior-time-grid-s2026120319-r01。 只声明与具名开发面板互斥，旧正式总体已有曝光。两场景采用完全相同物理包，与匹配直通、DURA、实增益及未加权同权重父版比较。完整两侧预测冻结后独立 CPU 真值评分，报告同包修复、损害、净收益、固定两半和 2,000 次配对区间，包含分组。

晋级要求困难场景相对两个正式对照分别净多至少 8 包，固定两半分别净多至少 3 包，Clean 各最多净少 2 包。达到晋级线的侧冻结同一配置后补齐全接收机七景。失败路径保留原结果。技术停止规则限定本 run 的数据契约、数值、设备或预测不完整。

## 执行

N607 普通账户，GPU 5，起始至少 8,192 MiB。独立 CWD `n607-project:/releases/20261203-phase1-wisig-iq-residual-precision-s2026120329-r01-release` 和独立产物 `n607-project:/runs/20261203-phase1-wisig-iq-residual-precision-s2026120329-r01`。派发 `<host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_iq_residual_precision_run dispatch n607-project:/releases/20261203-phase1-wisig-iq-residual-precision-s2026120329-r01-release/runtime.json`。一次发布归档 SHA 对照和一次远端编译，先用真实源输入验证原生 I/Q 与两份恢复器再读取测试观测。保存 PID、CWD、GPU、日志、两景冻结预测、父权重证明、源 B1、独立评分。保留其他 owner 和历史产物。
