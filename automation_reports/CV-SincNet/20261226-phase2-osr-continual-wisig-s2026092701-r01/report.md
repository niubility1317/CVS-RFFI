# 持续注册开集拒识 · 留接收机首次配对

- run_id：`20261226-phase2-osr-continual-wisig-s2026092701-r01`
- group_id：`phase2-osr-continual-wisig`；类别：`cvs`；阶段：`Phase2-OSR-source-development`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

保持原 R42 提名，比较八个身份验证与更新规则。检验移除一条最强支持后的条件解释量能否降低本轮新误收。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

尚无结果。按预登记artifact逐项记录路径和缺项；保留每row与RX/day/TX/scene/K/seed的对应关系。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## 首轮预登记

这是源端留设备、留接收机的开集开发验证。主输入为原始受扰记录，随后同样本支持和查询均经 DURA。两路同一 seed 和原 R42，不重排身份。每路 4 个阶段 × 8 个拒识规则，预定的 64 行全部固定后独立评分。主方法 robust_local，同时检查两个输入下各阶段 C、R 均至少 90%，B−A 至多 2 个百分点。未全过时停止扩种子，继续源端机制研究。主要机制假设为相对未扣单条影响的 schur，局部版本在末阶段提高未知拒识且额外正确接收损失不超过 2 个百分点，并使每次固定未知误收增量不超过 2 个百分点。分别列出失败项。

### 角色和继承

研究标识 OSR-01。已查阅项目总索引、SCALR R17B MIX03 记录及恢复器交接，未发现可直接复用的同划分开集行。N607 工作目录为 `/home/szu2070436088/2510044040/CV-SincNet/releases/20261226-phase2-osr-continual-wisig-s2026092701-r01-release`，运行命令为 `env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=.:code /home/szu2070436088/.conda/envs/CVS-RFFI/bin/python -u -m experiments.osr.launch`。代码 `373c0592324427d03639aa7cd205e6a31dc1a89c` 已推送核验。使用共享 runtime/phase2_gpu/OSR.json 与 gpu-N.lock，首轮按 raw→DURA 依次核实显存。卡 0、1 优先，余量足时可用 0–7，争用时本线新任务优先。在跑进程保持，技术停止规则和输出位置见 experiment.json。

- 祖先为原 R42 MIX16 r07 发布目录中的 runtime.json，原始提交 706635d22019774a5076966d31eb83a6cc6fc614。PAMF 来自 20261027 原三视图 REPL、固定局部重排、联合默认头 s2026092701 FINAL50，DURA 来自 R69 E20 stage2/native_map_prior/final.pt，原图复用引擎。R42 读取 r07/sources/s2026092701 的 source_orbit_cca.npz 与 source_selection.json，继承 r40 源残差映射，不读父任务的测试输入。F0 两份契约均为源 RX 索引 1/3/4/6/8、日 1/2/3，6300/56700/27000，U 标签隐藏。已核对父源冻结记录、训练角色和权重路径，运行时按原加载器检查完整契约和源身份。G 只用原 L/U，源映射无目标读取，全部冻结。六类外设备未加入该训练链。
- RX 1-20 不在基础训练、三池、历史开发 24-1/3-2 和正式 24-18 中。Full eq1 已有 158 个成员验证结果和 N607 的 20 包上传记录。四种 compact 按原始 float64 逐行排除，单元内再去重。原六类以外事先排除 21 个 OE、3 个源验证、4 个正式和 4 个新开发非旧身份。在 3 月 8/15/23 日各至少 350 条且独立 RX 24-12 在 8 日至少 5 条的剩余设备共 30 台，按 2026122601 排列，前 20 台以 5/5/10 注册，后 10 台全程未知。可能与历史其他任务同 TX，当前 RX 与物理记录另设。未断言全历史未曝光。
- 支持只取 3 月 8 日每类 5 条，15、23 日各取每台 24 条查询，固定 MIX 六场景，单条单次叠加。额外 RX 24-12 同 8 日每类 5 条 clean 资料只由离线构建端计算 FFT96 归一化均值，按与当期已注册中心的最大余弦，取未知身份最相似的四分之一（向上取整）。该分组衡量谱形相似性，有接收机偏差。注册器只逐批获取当前支持。查询标签、记录映射及近邻集合在 private/，完全隔离。

### 数学假设及消融

R42 按原三折物理留出规则拟合。冻结 C4、C8 两支各占一半，每支身份与三组 SIG 各占一半，组成 512 维单位向量。对照用候选中心余弦、类内协方差向球形收缩 50% 后的预测马氏距离，以及相对全库球形背景的每维高斯对数密度比。mixture 对全库密度等权求和，区分已知成员与特定候选。输出同时保留原判决前全类分数、候选和其余已注册类的相对密度证据。这些量未经概率校准。

令 K 为支持的 RBF 核，带宽分母为两倍类内总方差。P=(K+0.1I)⁻¹，b=Pk，v=1.1−kᵀPk。由分块求逆，去掉候选整类 c 时方差增加 Δc=b_cᵀ(P_cc)⁻¹b_c。移除一条支持 j 时增量为 b_j²/P_jj。schur 取 log(1+Δc/v)。为减弱偶然匹配，主线从 Δc 扣除类内最大单条增量后再变换。保留下来的贡献对应去掉最强单条后其余支持提供的额外解释。RBF 核若对退化样本缺乏区分，整体分数仍会重叠。

每次轮流留出每类同序号一条支持，以真实类的折外分数 5% 分位设门限。robust_fixed 沿用六类初始门限，robust_global 全库重新校准，robust_local 再加 K/(K+10) 倍类中位数与库中位数之差。各类使用同一公式。此处每轮完整重建核与受影响统计，局部指判据按类调整。该启发式没有跨日期保形保证。

依据 [SCOD](https://arxiv.org/abs/2403.16916) 区分已知错分和未知误收，依据[注册库不确定性建模](https://arxiv.org/abs/2408.14229)保留库竞争及身份不确定度。与[射频分类加孪生比较](https://arxiv.org/abs/2501.15391)和[少样本开放射频识别](https://ieeexplore.ieee.org/document/10960433/)不同，本轮固定注册器，用整类删除和单样本删除的差量检验条件证据。仅在同一类宏权重下检验 AUROC ≥ C×R。另报告保持 C 与 B−A 约束时所有同分整组阈值可达到的 R 上限，只输出上限，禁回流门限。P0 的必要 AUROC 为 0.81，P1 为 0.9025。

### 验证与交接

4 项聚焦测试通过。独立合成输入审查核对真实信道函数、原 R42 物理拟合、隔离字段和逐条分数，未发现阻碍实验的 P0/P1。入口为 experiments.osr.verifier.Verifier.register / load / verify_one，支持格式为新增类数 × 5 × 512，提名是 R42 当前零基列号。每阶段保留 verifier-N.npz 与 r42-support-N.npz。B1 预热两次后 10 次合成信号 GPU 同步计时，含该路径的全部计算，另记拟合时间、峰值与状态字节。预测只读，后续版本需独立发布。

发布包 525354 B，SHA-256 `1a7c850d75f4219d85f0d09836ae78ec4f0b4af78379b1133adc5fabf2c8b353`，传输与编译 VERIFIED。

## 技术停止

FAILED。控制进程 1243711 已退出，started.json 记录匹配的工作目录。run.log 在 full_data.legacy_reference 第 49 行引发 UnboundLocalError。capsule/ 和 private/ 为空，尚无预测。已用无交集 compact 样例复现，原目录保留；同矩阵由 r02 接替。
