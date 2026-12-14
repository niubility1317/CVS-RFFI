# CVS项目场景与数据协议

## 双数据集样本与识别器隔离（2026-12-15）

两个数据集只共用算法实现。WiSig 仅使用 WiSig 样本、配对缓存、归一化、恢复器父权重和 WiSig Main 三视图 PAMF。LoRa 仅使用 LoRa 样本、配对缓存、归一化、恢复器父权重和 LoRa Full 六段 E112 PAMF。该约定覆盖教师、伪标签、联合训练、直接增强对照及各自的测试读出。禁止跨侧混合批次、样本、统计量或模型权重。

## 双数据集协同波形恢复与 PAMF 联合研究（2026-12-14）

按用户指定的新路线，WiSig Main 与 LoRa Full 共用恢复结构，各自独立训练。每侧只用该侧合法源 L_s、U_s 的地面 IQ 独立模拟 Full practical，训练可用配对原包、同步坐标、无新增噪声观测和信道作用监督。R0 精确反演限源域诊断。U_s 发射机真值始终隐藏。源 V 和目标均不参与拟合。测试时恢复器只取单包 IQ，禁止跨测试包统计、真值或仿真参数输入。

R3 保持恢复器训练与识别器独立。R6 允许本侧同合同冻结 PAMF 的特征与软预测监督。R9 在独立副本上联合更新恢复器、PAMF 骨干和默认头，可用本侧 L_s 真值以及 U_s 配对和伪监督。保留匹配直接增强对照。冻结参照为 WiSig Main 三视图 2026092701 和 LoRa 六段同构 E112 2026092702。历史模型保留原身份。主比较报告冻结头前端收益，联合系统、识别器变化和交互增益另列。

每个预登记训练行在冻结后直接执行本侧原有全量 Clean 和六种 practical，按相同物理顺序固定所有预测，随后独立评分。测试基准已有开发曝光，目标结果不回流挑选、修改或重训。

## LoRa 补充实验的恢复器适配（2026-12-14）

沿用 LoRa Full 的 5 台源接收机和 15 台测试接收机物理划分，固定补充实验星地增强 PAMF 2026092702 E112、原默认头、六块 W24 输入与该行源域归一化。沿用该补充实验的源域识别器指导配方，允许在本域 U 的 clean 与自主生成的 full practical 配对上计算冻结 E112 的伪类别、特征一致性和恢复保护损失。仅更新新建恢复器。禁止使用 U 真值、源 V 或目标输入和统计拟合。预测仅以当前包 IQ 为输入，恢复器推理不加载识别器，另用固定识别器评价。对已有曝光的测试集，所有预登记输出和七景预测完整冻结后在独立评分端读取真值，结果不参与调参、挑选输出分支或模型。原 V18 及历史 E104 均保留原身份。

## PAWR-Net V18 跨信道与 KRI 单接收机试验（2026-12-14）

按用户指定将 V18 固定为最终恢复网络。既有 DURA v1.0、原生实增益和旧定版 PAWR-Net 保留为历史对照。允许分别在 WiSig 和 LoRa 上用非 practical 的模拟噪声和多径重新拟合恢复网络，保持原有源域与目标域角色，识别器冻结。各信道的训练抽样、测试抽样与权重独立。不将已曝光的目标集称为新盲测。

KRI 使用用户指定的 ORACLE 原始 IQ 归档，唯一源为 8 ft 的 run1。16 个发射机各取 2,000 个按时间排序、互不重叠的帧前导，前 1,400 个在设备内以固定随机序分为 140 个有标签 L 和 1,260 个隐藏身份 U，后 600 个作为源 V。源内的三个连续采集时段仅作为 Hybrid 的关系分组，均来自同一接收机和同一次采集，不能声称跨天或跨接收机。其他距离 run1 不使用。用户指定 11 个距离的 run2 各自测试，按预定的 256 个均匀时间位置每个设备各取一帧，共 4,096 帧每距离，所有场景共用相同帧。以 5 MS/s 采集，按 5/4 插值以匹配 20 点周期的参考描述符，6.25 MS/s 和 2.45 GHz 用于 practical 仿真。报告同距跨次和换距跨次结果。不同记录共用发射波形，按记录及设备解释统计。

KRI 识别器采用单源 Hybrid，同时训练原默认头。只读本侧 L 身份和 U 波形，恢复器配对监督只读本域源 IQ 及仿真信道。与 11 月 28 日权限相同，仅允许本域冻结识别器在本域源 U 上生成决策伪标签和干预收益，不读取隐藏 TX 真值。训练、调参禁用源 V、run2 观测及结果。独立评分器在每行全部预测固定后读取对应目标真值。KRI 与另外两侧不传递任何权重、阈值或样本。

## R168 模拟器信息测试特例（2026-12-07）

用户授权在 LoRa 原生 Full 与 WiSig Main Full 已有 Phase1 测试基准上，以固定物理包子集测试原版 R168。重放器可用同包加扰前的地面 IQ 和原模拟配置还原星地叠加过程，逐包核对存档的受扰 IQ。R168 仅接收受扰 IQ、模拟器精确减扰项和精确接收算子。两套识别器及默认头均沿用已冻结源域版本。Clean 与六种 Practical 同包比较，预测全部固定后独立读取测试真值。此次证据属于已曝光目标基准上的模拟器辅助诊断，仍按 IQ-only 契约报告常规测试，目标结果不参与训练、调参或选模。

## 共用 DURA 与实增益方法的源域教师授权（2026-11-28）

用户明确授权当前 LoRa／WiSig 共用恢复方法在各自合法源 U 的模拟受扰／clean 配对上使用各自冻结识别器及原默认头作教师：LoRa 使用同合同 W24 E104，WiSig 使用同合同 Tri-SIG-TIME SSL F0。教师输出可生成门控训练的伪标签；教师及默认头保持冻结，训练不读源 U 的真实 TX、源 V、目标 IQ、目标真值或目标统计。此项只适用于当前共用恢复研发，必须标为识别器指导训练并披露教师祖先、伪标签、训练和推理成本；未扩展其他任务的数据权限。共享方法、预算、筛查与已曝光背景见 `docs/goals/SHARED_DURA_REALGAIN_TEACHER_PROPOSAL_20261128.md`。正式预测固定后独立 truth-last 评分，原恢复器和历史产物保持。

## LoRa 多接收机外部主对比

用户指定 IEEE DataPort LoRa 多接收机数据作为独立 Phase1 迁移基准。源池来自发布方的训练归档，选取 B200-1、B200 mini-1、B210-1、PLUTO-1 和 RTL-1。目标池采用测试归档其余 15 台接收机的受控采集记录。源域取相同固定划分的 7% 标注训练、63% 隐藏 TX 标签训练及 30% 源验证。采集文件没有逐包日期，源域以单采集批次编码，不据此声称跨天泛化。同一源类别内各接收机按共同包序号分配角色，以降低相同发射事件横跨训练和验证角色的风险。

所有识别器从零训练。PAMF 使用确定的 LoRa 输入与参考响应，参数和伪标签策略只根据源域注册规则和源验证选择。DURA 在相同源契约下，以源 L/U 的 IQ 和确定的 practical 星地信道配对训练，保持对 TX 标签、识别器及目标数据隔离。目标按原始接收和六个 practical 星地情景独立预测，使用相同物理记录配对，不把模拟星地结果表述成实测。原始接收指额外星地模拟之前的地面接收观测。固定预测后独立评分，原测试归档的标签由评分侧读取。

LoRa 输入修正试验沿用原接收机及物理角色，以固定序号子集做单种子配对。源 L/V 在各源 RX 和已见标签内取子集，U 只按源接收机取固定盲样本。目标按原盲序号取子集，已评分历史目标作为开发读出。新版从 1 MS/s 完整前导生成对齐的 practical 信号，再提取中心 chirp，不沿用旧权重。用相同物理包核对原始接收和六景 practical。模型和阈值选择基于源数据，目标预测固定后由独立程序接入原始测试标签。

### LoRa W24 恢复与 PAMF 联合训练特例

用户明确授权独立的 LoRa 恢复器与 PAMF W24 联合训练对照。使用原 E104 和同契约源域冻结恢复器作为共同初始化。允许在合法源 L_s IQ 上使用真实 TX 标签的交叉熵并向恢复器反传，也允许在联合组更新 PAMF 骨干和原默认分类头。固定 E104 指导恢复以及固定恢复器训练 PAMF 都作为匹配对照。U_s 仅用合法 IQ 和同条源 IQ 的独立通用扰动配对，训练不读取 U_s TX、源 V、目标、已登记 practical 数据或仿真精确分量。冻结后再做独立源 V 七景评分。原性能目标仍以固定 E104 的正式 Full 同包分数验收，联合更新 PAMF 的识别结果另列。

用户随后授权单独的 clean 伪标签消融。冻结 E104 从合法 U_s 的 clean IQ 生成高置信伪标签，作为同包通用受扰、恢复后输入的训练目标。U_s 的发布方 TX 标签仍保持隐藏，训练代码校验 U_s 元数据不含标签字段。真标签联合组仍只用 L_s 的 TX 标签。源域结论分列给出。

同包表征保真对照沿用冻结 E104。仅对合法源 U_s 的 clean 输入及该包的通用受扰恢复输出比较 E104 原前向返回的包级表征。clean 表征停梯度，E104 权重和默认头不更新，优化仅影响恢复器。该距离不使用 U_s 的真实或伪类别，原有伪标签交叉熵仍只读取置信度满足门槛的 clean 预测。源验证仅在训练冻结后独立评分，正式 Full 的推理路径不变。

LoRa 另登记 residual practical 重训设置。沿用相同物理包、源目标划分和六条对齐的 chirp，由 1 MS/s 原始前导的真实邻接上下文重采样，在 256 kHz 上对每个 1 ms chirp 使用 post-sync、无均衡的 residual 快照。同包共享几何和接收机硬件，各 chirp 残差独立采样。补偿 8 个低速率采样的固定数值延迟后保留原 clean 时间坐标，并按包定标。该设置和原 1 MHz 连续 full practical 各自登记。G 在本路线 L/U 上从零重训并冻结，F 只在冻结后加载作同物理行对照，测试标签在预测全量冻结后独立使用。

LoRa PAMF W24 的中心 384 点及首尾各 24 个 1 MS/s 原生点来自同一条接收波形。单独登记的原生全前导 Full practical 视图沿用原物理 ID、六景、接收会话及同包种子规则。对全部 8,192 个录制点执行连续 post-sync/no-EQ 模拟，录制范围之外取零边界，补偿已登记数值滤波延迟后裁回 8,192 点。Raw clean 保持原记录。该视图与历史只保留六条中心窗的 Full practical 存档分开计量。原六条中心窗 LoRa 恢复器接入时，只把修正量写回对应 chirp 内侧，保留实收原生边界。现有 256 kHz Residual 存档继续按原接口使用，另行登记原生 Residual 输入口径后方可评测 W24。

### LoRa 原生 Residual W24 源域候选

候选标识 `native_residual_w24_v1`。沿用已登记 LoRa 物理包、源角色、六个 practical profiles 和 post-sync/no-EQ Residual 作用。按 1 MS/s 对每个包的八条 chirp 分别生成接收 IQ。同包共享几何和接收机硬件，各 chirp 使用独立的快照种子。快照的中心记录为 1 ms，两侧各保留 12 µs 相邻输出，同一个冻结信道及连续的短时随机过程覆盖该快照及其两侧。补偿 31 个原生采样的确定性 FIR 数值延迟。卷积使用原始记录重叠上下文，记录之外取零。按 256 kHz 参考噪声带宽折算 1 MHz 注入噪声功率，接收质量代理保留 256 kHz 参考带宽。Raw clean 保持原记录。生成后的 8,192 点通过与原生 Full 相同的 W24 提取流程，恢复器与识别器只接收 IQ。

此候选先限定在源域盲预测和独立 V 评分。已有 256 kHz Residual 资产和结论保留原登记。目标范围、源证据、匹配 R69 对照及正式矩阵需独立登记。

已登记首轮未见接收机盲测，沿用上述候选仿真链路，15 台接收机各固定取 200 个物理包，clean 加六景。共享冻结星地增强 W24 E104。三条读出为直通、原冻结 256 kHz Residual R69 门控半量和固定 40,000 步 W24 DURA。R69 从同一份原生实收包提取登记的中间六窗，经原门限和原实收投影更新后，仅写回中间六条 chirp 的内侧，首尾原生采样保持。预测和 truth-last 评分在独立进程中，依据盲顺序逐包配对。该矩阵独立于历史六窗 Residual 和原生 Full 全量正式成绩。

正式原生矩阵复用原物理顺序，覆盖 15 台未见接收机、每台 2,000 包、原生 Full 和 `native_residual_w24_v1`。三份星地增强 W24 的模型种子为 2026092701、2026092702、2026092703，均由原训练规则在源域冻结。固定 40,000 步 W24 DURA、同一门限及半量中心更新，两路线各算一次接收 IQ 和各读出的修正，再交给三个冻结识别器。Full 同评直通、固定 DURA 半量和固定复响应半量，原生 Residual 同评直通和前述原冻结 R69 门控半量。两路全部预测固定后统一独立 truth-last 评分。历史六窗指标和旧 Tri-set 指标仅按原登记并列保留。

后续恢复臂使用全包输入。任何名为恢复的候选读出均对当前包执行冻结恢复网络，并将其输出交给冻结识别器。若既有矩阵将 clean 固定为直通，该项按直通对照报告。LoRa 新一轮使用星地增强 W24 E104 单种子，固定相同 30,000 个物理包、Full 与原生 Residual 两路线和相同 40,000 步权重。新恢复臂在 clean 与全部六景无条件执行半量中心更新，首尾使用实收原生 IQ。Full 六景均值和低强度城区目标分别为 87% 和 80%。已有门控矩阵及历史匹配对照按原登记执行和标示。

## Phase2 R42 派生的无目标旧类 support 直接注册（2026-11-02，用户授权）

用户要求对比两种直接注册：旧类识别分别使用冻结 Tri-SIG-TIME SSL 分类头，或使用冻结的源域 L_s 旧类原型；目标端仅使用新类 support，不执行 B，不读取或拟合目标旧类 support，实际目标标签为旧类 0、新类 N×K。原 R42 的平衡 support 门控及全类 support 拟合不适用，该实验必须称为 R42 派生变体，记录替代机制，不改标或覆盖原 R42。

复用相同冻结源模型、DURA v1.0、合法三池与预先固定 split；自然 query 保留原 split 的旧类 support 排除项，以与已完成对照逐记录配对，不能将未使用的旧 support 重放到 query 或统计为已使用标签。新类 support raw/DURA 分开；query raw/DURA 分开，同一记录的 query 逐条独立。源原型仅由冻结 F/源编码器处理合法标注 L_s 后按旧类聚合，禁止从目标数据获取或按目标成绩选择。两种注册决策使用源固定的核规则及明确登记的旧/新分数规则，不用目标 query 或其真值拟合、调参或选候选。预测全固定后独立 truth-last；已有原生 CIL raw 预测/评分直接复用。此前目标结果已暴露，此为开发评估，不称新独立盲测。

## 本轮 Phase2 MILKR 同记录 query 融合（2026-10-31，用户明确授权）

仅适用于本轮 MILKR 优化的新 run。用户明确允许 query 融合原始 received 与 DURA 输出，并要求保留仅 DURA 输出对照。support 仍严格区分 S0（只用 raw）和 S1（只用 DURA 输出），不得跨两组混入处理视图或增加物理 K／标签。既有实验定义、产物和其他 owner 的健康任务不变。

每条 canonical query 仍只有一份既定星地 received IQ。允许对这同一记录计算 raw 和冻结 DURA 的输出，并按目标访问前固定的算法融合；这不是重抽信道、第二次观测或扩大 query 权限。Q0 表示 raw，QG（兼容记录名 Q1）表示仅 DURA 输出，QF（机器记录名 Q2）表示同记录 raw／DURA 融合。三路均须逐记录独立，不得用 query 批次统计、真值、真实 old/new 角色、类别数量或配额更新模型、阈值、权重、选择或状态。融合参数／规则只能由合法源数据或当前 support 决定并在目标预测前固定。

新版主验收仍为全部预定 K／N 格、两种 support 下 Q0 较匹配原版 Q0 至少提高 5 个百分点，并要求 QF 高于同状态 Q0。QG 必须完整保留并单列；新 QG 与原版 QG 是匹配输入对照，QF 与原版 QG 的差必须注明输入路径改变，不得冒充同输入配对收益。早期角点通过不替代最终全部 K／N；所有预登记三路预测固定后，独立 truth-last 才可连接真值，结果不回流本 run 选择或调参。

## Phase2 当前 PAMF 固定 Tri-SIG-TIME SSL（2026-10-30，用户最新更正）

用户再次明确本轮PAMF使用Tri-SIG-TIME SSL。当前PAMF A固定为三视图SIG-TIME＋原版REPL全部机制＋固定局部排列[0,5,3,6,2,1,4,7]，不得以普通PL或仅有三视图结构的模型替代。按既定四seed预算优先复用原20261027三视图完整源模型，完整核对其源合同、祖先与实际方法。原固定日程为13L＋7轮普通PL前缀＋30轮完整REPL，U权重6；该定义覆盖下方误将PAMF纳入统一中期普通PL的部分。

外部对比方法仍保留各自完整监督目标＋默认clean/星地拼接增强0.68＋中期普通PL0.95/权重1。复用PAMF按原完整源配方继承（satellite_concat=false，原As槽保留），不追溯修改权重或把增强/SSL条件说成完全一致。B/C、DURA四格、三池/接收机与query权限不变。错误PAMF普通PL任务及其开销保留并排除当前主方法；健康外部worker保持。当前矩阵见 `configs/pamf_phase2_group1_trisigtime_20261030.json`。

## Phase2 第一比较组发布与源域拼接增强（2026-10-30，用户最新授权）

用户已要求“按设计发布实验矩阵”，并明确所有对比方法源训练默认采用 clean＋星地拼接增强。本条授权新的第一组 run，不恢复此前停止的旧队列。A 保留各方法自己的完整监督目标，从首轮使用拼接增强，并在固定训练中期加入阈值0.95/权重1的普通PL；纯度量方法以距离softmax筛选且保留原度量损失，不新造分类头。

拼接视图复用既有源端 practical residual/post_sync/noeq 默认实现及固定日程。分类方法附加TX CE0.68，纯度量/原型方法附加原度量/原型分类项0.68；U仍使用普通clean源伪标签，不添加一致性或EMA。源端三景40/35/25、30%→60%→80%日程、25MHz/2.462GHz与目标端r10六分量/2.45GHz分别披露，不改写已制备目标received或用目标数据生成A增强。源增强是合法源IQ的模拟视图，不是提前接触目标域。

本组按A→B比较域适应、A→C比较注册；PAMF另记录B→C过程和DURA四格。原生不适用/未绑定行明确保留，不用通用B10、任意骨干或输出扩展代替。三池、当前support、query隔离、固定源选模/预算、checkpoint完整来源和truth-last保持。主矩阵见 `configs/pamf_phase2_group1_release_20261030.json`；实际运行状态只以新run产物与独立进程核实为准。

## Phase2 第一比较组：A/B/C 与普通伪标签口径（2026-10-30，用户最新设计要求）

本条仅适用于用户重新设计的第一比较组。A 指各方法自己的源域训练，B 指旧类目标域适应，C 指新类注册；源训练冻结后的零适应测试另称 A0，避免与此前 A=零适应评估混淆。域适应方法只比较 A→B，注册方法只比较 A→C，PAMF 另报告 A→B→C 的部署流程。不为闭集域适应方法增加新类头，也不为注册方法预插入通用 B 微调；历史组合实验保留原身份。

本组 A 保留各方法原有完整有标签监督目标，只在训练中期加入普通硬伪标签。原有分类概率用于分类方法；纯度量方法采用距离 softmax 最大概率≥0.95，不增加可训练分类头，接受的伪标签进入原度量损失。中心、距离尺度、温度及日程只用源端定义并在目标访问前固定。U_s 的 TX 真值始终隐藏，目标 IQ、support、统计与 query 不进入 A 或其祖先。此为本组明确的普通 PL 训练变体，不将历史 REPL 权重、纯监督权重或晚期开启 PL 的权重静默改标。

B 只开放当前旧类 support。C 的共同可用标注额度为旧类 support 与当前新类 support；每种方法按其原生机制实际消费并逐项报告旧/新目标标签数，不能把“可用额度相同”写成“实际使用标签数相同”。原生 CIL 所需 source-only 教师、Fisher、原型或记忆按原例外声明。PAMF local_ridge 的直接 C 需要所有已注册类的正 K support，不得用额外源原型或新分类头掩盖此条件。

现有 MILKR 在冻结 F 后，由当前 support 完整重新拟合 C，不继承 B 的核系数、带宽或中心化状态。相同 F、support、处理路径和配置下，A→C 与 A→B→C 终态相同；后者只增加先提供 B 旧类服务的流程，须分别报告 B 与 C 的增量成本，不宣称终态有额外的历史适应收益。

DURA 四情形是 support/raw-or-restored × query/raw-or-restored。冻结同一 DURA v1.0，support 标志在 B/C 一致；两种 query 路径共享同一 support 拟合状态。恢复器不在目标端训练，P0 仍为星地 received 而非 clean。query 逐样本只读，预测固定后独立 truth-last。

用户先前“停止训练”继续有效。本次仅设计，不自动恢复旧队列，不启动训练、预测、评分或资源测量；三池 VALIDATED_ONCE 数据直接复用。矩阵和预算见 `docs/PAMF_PHASE2_GROUP1_DESIGN_20261030.md`。

## Phase2 全外部方法与本轮双进程口径（2026-10-29，用户最新明确）

用户明确要求将原总表的外部对比全部接入相同三池数据并启动，原生方法和组合扩展逐阶段区分。本轮 Phase2 核心＋外部合计每 GPU 两个训练／预测 worker，其他 owner 的进程另计；此项覆盖下方“计入可见既有进程”的旧口径。启动前仍核实实际剩余显存，绝不停止、修改、重启其他 owner。统一调度仅接管本轮旧核心 CPU 父调度器，健康 GPU worker 保持 PID、代码、CWD、命令和输出；后续核心任务仍使用原发布版本。

已匹配源契约的 Phase1 权重直接复用，缺失方法只按相同合法源角色从头补齐原定完整预算。外部源训练不接收目标数据句柄；进入 B 前必须完成实际 checkpoint 的 source-only 无 query smoke。原闭集 DA 方法原生 C 为 N/A，原生输出扩展 FT100／NCM／JointCE100 单列项目组合；原始 CSIL MATLAB/Fisher 和 Tweak M10 的既有不可绑定项仍为 N/A，不能用 corefix／M1 冒充。P1 使用核心完全相同的冻结 DURA 缓存；其生产任务完成后才允许读取，不独立重做恢复或训练 G。详细执行矩阵见 `docs/PAMF_PHASE2_EXTERNAL_THREEPOOL_EXECUTION_20261029.md`。

## Phase2 三池正式实验启动授权（2026-10-29，用户最新要求）

用户要求检查三池制作进度，完成后核验互斥划分、support/query及星地信道，准备好直接启动Phase2；覆盖下方本轮身份训练/预测/评分暂停约定。输入仍为r10三物理池、原六旧类/二十新类、全补集query且每类至少150、pool内多组随机划分与独立信道；不改变科学数据权限或历史记录。所有方法进入B之前只使用同一合法源域，Phase1合规权重及冻结DURA直接复用，不因Full目标扩容重复源训练。

本轮允许N607各GPU最多两个训练/预测进程，启动前核实实际剩余显存，计入可见既有及本队列尚未初始化CUDA的进程，不停止/重启/修改其他owner。先source-only真实checkpoint无query smoke，再只用离线数据端核验已完成数据，之后首个单seed/RX/pool/episode配对单元闭合即自动展开预登记固定复现矩阵。不同pool/episode/K状态独立初始化；MILKR各C仍独立重拟合而不继承B核参数。每个评分单元P0/P1及预登记K/N/arm预测全部固定后独立truth-last；目标成绩不控制调参、候选或重复采样。首批核心矩阵与外部原生/组合链路分别登记，不将核心消融充作外部方法，也不把尚未接入的完整方法写成已经启动。


## Phase2 三个互斥物理池与池内重复任务（2026-10-29，用户最新指定）

用户在同池重采样基础上要求原始数据先分成互斥物理池，并明确“四套不行就三套”，每 RX/TX 的最小 query 至少150。本轮固定三个物理池P01/P02/P03，按RX/TX/day分层随机且尽量等分；池间原始记录不重叠，三池并集覆盖原六旧类＋原二十新类的全部合法目标记录。不把“最小150”解释为只取150：每个任务仍抽K条/类support，其余本池已注册类记录全部作query。原最小四日池590；三池最小196、K20时query最小176；四池不能满足150，故未启动四/五池数据作业。

每池内部保留多组事前固定support/query重采样：综合8组，low suburban/mid urban/low urban各5组。每组重新抽support并有独立星地实现；同组内K前缀嵌套且received相同，方法/model seed/P0P1严格配对。池内跨组允许原记录重复和角色转换；池间互斥。已由r09数据工厂合法生成的逐组received可按原始物理身份分片复用，精确保留观测值与ID，不额外重生成或将复制计为新观测。

各pool/episode/K/model seed独立从匹配冻结源bundle初始化，仅本任务内B→C衔接；源L/U/V、原类别次序、阶段隔离、query不拟合、独立truth-last、冻结DURA和历史产物保护保持。统计先汇总池内重复，再报告三池差异与模型seed变异；三池是记录互斥，不声称设备、接收机、日期或历史暴露独立。本条覆盖下方r09“全基准只有一个物理池”的部分，保留其逐组重新叠加、全补集query及状态重置约定；不改写Phase3。


## Phase2 同池重采样与逐套重新叠加（2026-10-29，用户最新更正）

用户明确取消本轮 Phase2 跨套物理互斥、全局固定 support/query 及单物理记录全基准仅叠加一次的要求。每个目标 RX/TX 使用同一实际 Full eq 样本池；每套从池内无放回随机抽取 K 条/类 support，该套剩余全部记录作为 query。不同套、不同 K 允许同一原始记录角色转换，不再为互斥配额缩小 query、排除旧 compact 或重选高覆盖新类。5000只是示例，按每个池的真实大小执行；源六类、source RX/day、L_s/U_s/V 与冻结源模型及其合法祖先不变。该更正仅作用于本 Phase2 episodic 基准，不改写 Phase3 或历史数据身份。

每套为同一原始池独立重采样场景/几何/信道/噪声，单条原始记录在同一套内仅有一份固定 received；P0/P1及全部方法/模型seed共享该套的观测和划分。为匹配 K 曲线，同一套内采用同一随机排列的 K 前缀和同一信道，query为各 K 自身的补集；跨 K 适应状态独立。每套/每 K 均从同一合法冻结 source bundle 重新初始化，禁止把其他套或 K 的target标签、适应参数、原型、BN状态或评分反馈带入。B仅开放当前旧类support，C再开放当前新类support，未来类别输入保持阶段隔离。

query真值在当前任务中始终不进入拟合；跨套曾为query的记录允许在另一独立任务中成为合法support。query仅逐样本面对全部已注册类；禁止query统计/配额拟合或借任务间身份重用路由候选。所有事前固定套次均报告，不按结果重采信道、挑套或调参；复用原始记录的多套仿真不写成更多独立物理数据或独立盲测。原r08互斥数据保留为已完成且被用户更正替代的历史产物。

## Full WiSig Phase2 数据制作授权（2026-10-29，用户最新要求）

用户已授权根据完整数据继续分析分配、上传 N607 并制作实验数据，覆盖下方“暂不构建”的部分；身份训练、身份预测和评分仍暂停。只读下载验证已通过，Full 优先扩充目标端，源六类、源 RX/day、L_s/U_s/V 及可复用 Phase1 权重身份保持。

本轮 Full 基准按原始 float64 IQ 在同 RX/TX/date 内精确匹配旧 compact。新 support 排除 ManySig、ManyTx、ManyRx、SingleDay 的并集，保守保护其历史 query 角色；所有新观测另排除整个 ManyTx，避免已知历史 Phase2 received 重新生成。其他历史 Phase1/compact 记录可以继续仅作 query，此为明确命名的新 Full 基准，不声称独立盲测或穷尽全项目历史暴露；旧 received 与结果保持原身份。

按实际排除后的数量固定新20类及独立到达顺序，不按 IQ 质量或性能挑选。物理数据组互斥，每个物理记录在本轮只生成一次 practical residual。日期按实际容量尽量均衡，不把固定日期配额强加于缺量单元；综合概率不随 TX、旧新类或 support/query 改变。各 N 注册阶段只提供已注册 query，各行只提供实际 K 条/类 support，未开放类别及额外 support 候选不进入该行读取器。共享 query 不计独立重复。具体数量、seed、文件布局与当前预算见 r08 配置和本轮数据准备记录。

## 本对话独立 PAMF 半监督改为识别器直接泛化（2026-10-26）

用户明确撤下本对话的 DURA 配合研发路线。后续本路线训练仅使用合法源域 clean IQ 及同一物理记录叠加星地信道的衍生视图；不使用 DURA 恢复 IQ、权重、输出、教师或恢复器协同损失，也不以恢复后性能作为新方法筛选条件。新正式评价使用冻结 F 原默认头直接识别 clean 与已声明的六种 practical IQ，不新增恢复器读出。现有仅用 clean/As 的健康 F 训练保持，已登记旧 run 的只读评估收尾及已生成 DURA 结果保留为历史，不据其重选新路线。本条仅约束本对话独立研发，不改变其他 owner 的任务或项目固定 DURA 版本。

L_s/U_s/V、原物理 ID、源/目标 RX/day/TX、U_s 的 TX 隐藏与已知 RX 标签权限不变。同一物理记录的多个信道视图仍属于同一角色。V 不参与梯度或持久状态更新，目标不参与掩码、参数、候选或 epoch 选择；预测全部固定后独立 truth-last 评分。现有匹配监督与普通 PL 权重及完成预测复用，不重复训练对照。新方法与指标、矩阵和资源安排在独立目标及实验记录中固定。

## 本轮 Full 四格 practical residual 与泛化统计（2026-10-23）

用户已授权按 `EXTERNAL_FULL_PRACTICAL_RESIDUAL_2X2_DESIGN_20261023.md` 发布。四种外部方法仅 Full，保留原生目标/默认头/预算；新增信道增强与普通 PL 的 2×2，增强关闭时用原 L IQ 维持辅助 CE 剂量。增强启用时只用 low suburban/mid urban/low urban，条件概率 .40/.35/.25，最大预算进度 0/.20/.45 对应施加概率 .30/.60/.80；实际引擎为 practical ResidualChannel residual/post_sync/noEQ。该明确无信道控制覆盖历史“星地测试必须开启增强”的默认，不删除旧产物。

原日期 D1–D3 保持。F1/F2 源 RX 分别改为 [0,1,2,5,7] 和 [0,3,9,10,11]，其余原合同保持；新 RX 的 F/G 均需匹配全部祖先。冻结测试分为源 RX 的 D0 未见日诊断、目标 RX 的 D1–D3 跨 RX、目标 RX 的 D0 双跨。各 row 三类、raw/匹配 G、七景决策全部固定后独立 truth-last。D0 比训练日期早，不声明未来 D3 外推。取消固定 L1080/V5400、独立 chrono 训练及 m5 新源数量点。

外部普通 PL 不用 EMA/复杂门控；最终原生 T1 继续自身 EMA/原 U 机制。新增匹配 PAMF 监督关闭 U/EMA；无信道同时关闭 As 和拼接变换。缓存仅共享合法同表示、同物理 ID、同轮/阶段/场景/session/seed 的固定 FP32 IQ，不共享学生目标，不扩展任何源/目标权限。不以目标结果调参、选模、重排或选择性重跑。

## PAMF 新半监督方法研发的授权范围（2026-10-23）

### 本轮 Tri 伪标签离线诊断的 U 真值例外（2026-11-16）

用户明确允许本轮 Tri 梯度冲突研究在相关模型训练冻结后，由独立离线评分程序读取对应 `U_s` 的 TX 真值，与训练时保存的逐样本伪标签及接受状态关联，计算正确率及分组诊断。训练仍只能读取原有无标签 `U_s` 输入；训练过程、梯度、EMA、状态、验证和选模均不得读取真值或离线评分结果。离线结果仅供诊断，不用于训练或选模；历史未记录逐样本伪标签的训练不能声称已还原当时的伪标签正确率。此例外仅适用于本轮已获授权的独立离线诊断，不改变数据划分、测试权限、其他项目或下列一般隐藏原则。

用户明确要求研发适合 PAMF 的新半监督方法，超过其匹配监督版和普通伪标签版。因此，本次独立 PAMF 半监督研究允许源域自身 EMA、软伪标签、同一源物理记录的物理信道视图一致性，以及仅由可见 L_s 标签建立的跨接收机身份参考；下方“仅普通 PL”的历史方法限制不适用于本次研究。该例外不更改既有对照或已固定默认模型，也不解封 U_s 的 TX 标签。新方法、权重和增强规则在目标访问前登记；监督骨架、默认头及训练成本须匹配披露。

源/目标接收机、物理 ID、L_s/U_s/V 角色及其互斥边界保持。V 仅作不更新状态的源域验证和诊断；EMA、原型及其统计只可由合法训练角色更新。不得以目标测试结果修改超参数、候选顺序、权重或选择性重跑；预测全部固定后独立 truth-last 评分。性能目标与显卡/种子安排保存于本次目标和实验记录，不作为新增数据权限。

版本：2026-08-24
协议模式：`p2_min_v1`

## 文件职责

本文件只定义CVS-RFFI/CV-SincNet的科学场景、数据集合、数据生成、Phase1/Phase2边界、Stage2-A/B/C权限和可声明范围。活动性能目标、当前候选方法、实验矩阵、seed、资源上限、N607操作、Git流程和实验结论均由独立文档管理。

一次性Phase2数据builder/validator实现边界见[PHASE2_DATA_VALIDATION_APPENDIX.md](PHASE2_DATA_VALIDATION_APPENDIX.md)。

## 项目场景与集合

CVS研究天基RFFI中的弱标注跨接收机域泛化，以及部署到目标卫星接收机域后的少样本域适应与新类注册。WiSig/ManySig是地面代理数据，LEO弱信道叠加是物理启发的部署压力代理，不等价于真实在轨验证。

### N607实验承载角色

N607是大规模训练、Phase2方法实验、125稳定性screen、独立确认矩阵和资源审计的主要计算与证据承载面。它不是`R_s`或`R_t`中的接收机，不是source/target数据来源，不是卫星实体，也不产生任何Phase2协议例外。代码与协议先在本地Git承载面修改和验证，SSH、环境、GPU、launcher、日志与报告操作由`AGENTS.md`管理。

```text
x = R_d(H_d * T_y(s)) + n
R_t ∩ R_s = ∅
Y_old ∩ Y_new = ∅
Y_unknown ∩ (Y_old ∪ Y_new) = ∅
```

`T_y`是身份来源，`H_d`是传播/星地信道扰动，`R_d`是接收机响应。Phase1出现过的TX在Phase2只能是旧类。

## Phase1地面数据

Phase1是weak-label/semi-supervised source-domain DG：

```text
L_s = {(x_i,y_i,d_i): receiver(x_i) ∈ R_s}
U_s = {(x_j,d_j): receiver(x_j) ∈ R_s, y_j hidden or unavailable}
rho_label ≤ 0.1
```

当前统一划分语义为相对source全池`L_s/U_s/V=0.07/0.63/0.30`：有TX标签训练集、无TX标签训练集和单一source validation。三个角色均不得包含`R_t`，物理样本ID两两不交。`V`可用于source侧校准、阈值冻结和checkpoint选择，但不得反向传播、更新EMA、prototype、normalization或其他持久状态；不得再把`V`拆成`V_cal/V_select`等方法角色。Phase1可使用source clean与卫星增强训练，但这不授予Phase2访问这些样本或派生状态的权限。

## Phase2最小数据协议

### 单物理样本单LEO接收观测

每个clean/raw物理IQ在进入Phase2前只允许叠加一次随机LEO弱信道：

```text
received_i = H(c_i,seed_i)(clean_i)
c_i ∈ {leo_clear_weak,leo_low_elev_weak,leo_rain_weak}
```

一个稳定`physical_sample_id`只能绑定一个场景、一个随机信道实现和一份固定接收IQ。禁止由同一物理样本生成多场景、多随机实现或多LEO状态副本。三场景物理ID两两不交；单场景support/query物理ID不交。

`K-shot`表示每类K个互不重复的物理support。由固定接收IQ计算的均衡、FFT、归一化或其他数学表征不增加K，不得调用LEO模拟器、恢复clean或生成第二份LEO观测。support计算view可参与状态更新；query计算view只能用于当前逐样本推理，不能更新任何状态或参与选择。

### 允许输入与禁止输入

Phase2运行时采用穷尽式白名单，只允许读取：`p2_min_v1`、`VALIDATED_ONCE`固定目标域LEO received IQ及匹配的`capsule_id/split_id`；当前row合法target support标签、必要注册类别表和无query真值/角色split；地面预先计算、随checkpoint上传并保持不可变的类原型及必要类别映射；冻结checkpoint和预登记算法配置。

除此之外，不得读取、构造或恢复任何地面source/clean样本、源域数据加载器、source replay/cache、源域特征、样本级embedding、源域统计量、源域BatchNorm状态、伪源域样本、生成式源数据、可还原源样本的中间信息或其他外部source状态。不得读取query真值、query角色、真实query batch类别集合/数量或其他query反馈。

地面类原型只能作为不可训练的类别锚点和冻结判决依据；不得反向更新、在线重估、追加源域信息，或扩展为D92式协方差、LDA、持久分类头、样本级记忆或类条件源域统计。缺少合规原型时不得回读地面样本重建。

### query只测试

每个query独立面对全部已注册类别。禁止query真值/角色、真实query batch类别集合或数量、每类配额、标签排序/分块以及Hungarian、optimal transport或其他跨query全局重排。预测artifact先冻结，独立scorer之后才连接真值；评分结果不得回流。

### 一次验证、跨方法复用

数据builder完成唯一观测、物理ID、集合和禁止成员检查后输出最小句柄：

```text
protocol_schema = p2_min_v1
phase2_data_status = VALIDATED_ONCE
capsule_id = <content identity>
split_id = <receiver/TX/scenario/K/support-query identity>
single_leo_observation = true
clean_source_runtime_access = false
query_fit_access = false
query_decision_policy = per_sample_all_registered_classes
```

只有固定接收IQ字节、物理ID、receiver/TX集合、scenario、K、support/query划分或协议schema变化才重验。候选、adapter、超参数、epoch、原型规则、method lock、模型状态和资源预算变化不使data capsule失效。hash、签名、allowlist、访问账本和pre-open检查由builder/validator一次性自动完成，见[PHASE2_DATA_VALIDATION_APPENDIX.md](PHASE2_DATA_VALIDATION_APPENDIX.md)。

## Stage2权限

本节及前述Phase2最小数据协议只约束Stage2主方法及其内部候选。CSIL、MoPC-HR等外部论文对比方法可按原论文完整流程使用base/source数据、历史统计、训练批次和评估流程，也不受主方法资源预算约束。正式对比默认要求全部新类注册及新类评测样本叠加并记录LEO星地信道；经用户显式要求，可另跑仅用于归因的matched无LEO新类诊断，保持方法、物理样本ID、support/query划分、K-shot、seed和旧类评测条件不变，只替换同一新类物理记录的未叠加IQ。该诊断必须标为`DIAGNOSTIC_NEW_CLASS_NO_LEO_NON_FORMAL`并与正式LEO结果隔离，不能用于CVS卫星场景性能声明、方法晋级或Stage2协议有效性证明。对比方法须披露权限差异，其结果不能作为主方法协议合规证据。

| 阶段 | target信息 | 任务 |
|---|---|---|
| Stage2-A | 无target TX标签 | zero-label target reference/diagnostic |
| Stage2-B | `Y_old`的K-shot support标签 | 旧类目标域适应与校准 |
| Stage2-C | `Y_old∪Y_new`的K-shot support标签 | 同一目标域内旧类适应与新类注册 |
| Phase3 | 未注册类仅作独立评估 | unknown rejection备用扩展 |

Stage2-C中旧类适应和新类注册同等重要；注册前/后旧类比较必须来自同一row、同一query和同一推理规则。具体性能门槛、确认矩阵和资源限制属于独立目标文档。

floor评价覆盖全部实际注册类，不使用预选难类清单。算法、loss、校准与更新规则必须对类标签置换保持同一形式；禁止按具体TX/class ID设置白名单、专属分支、专属权重、专属阈值或专属超参数。可以从每类合法support估计半径、不确定度或权重，但全部类别必须采用同一公式和同一超参数生成规则。

## 声明边界

可以声明CVS研究弱标注跨接收机DG、LEO压力下旧类少样本适应与新类注册。不能把WiSig称为真实卫星数据，不能把LEO模拟称为真实在轨验证，不能把source-only DG称为few-shot适应，也不能把旧类提升、unknown拒识或协议无效结果当作新类注册成功。

## Checkpoint训练数据一致性与继承污染禁令

本节约束正式CVS主方法的完整模型来源，覆盖Phase1初始化、恢复训练、教师蒸馏、特征提取、模型融合及Phase2/Phase3所用基座。数据权限约束整个产生流程，不能只检查本轮训练配置。旧报告中的“成熟基座”“固定基线”、默认checkpoint路径或历史可加载记录均不授予复用权限。

1. **禁止跨训练划分继承。**用于初始化或续训的checkpoint，其产生流程必须与本次预登记的Phase1数据契约一致：数据集及版本、raw/equalized与物理记录映射、source/target接收机与日期、TX集合及标签映射、L_s/U_s/V比例和各角色实际物理样本ID、划分算法及影响划分的seed。仅数据集文件名、split名称、样本数或比例相同，不构成一致。任一不一致即禁止用于该正式run；无污染但训练集不同，也不能作为匹配初始化或严格同条件基线。
2. **物理样本身份优先。**复制文件、改路径、重编号、换seed、重新归一化、切片或叠加新的LEO信道，不会消除底层物理IQ的历史归属。衍生视图必须追溯原始物理记录；不得把同一记录的不同视图放入互斥角色。只改变模型随机初始化seed且实际数据契约不变，不算数据划分改变。
3. **禁令追溯所有继承来源。**核对直接checkpoint及其全部上游预训练、resume、warm-start、teacher/EMA、蒸馏、集成与融合来源。部分加载骨干、丢弃分类头、冻结参数、只取embedding、重新训练adapter或重置optimizer，均不能解除既有污染。原型、归一化统计、阈值和其他随模型继承的持久状态同样受限；未知祖先不能默认视为从零训练。
4. **禁止历史目标暴露与测试选模。**任一上游使用当前target的物理样本（有标签或无标签）、统计量、伪标签，或其指标参与训练、校准、早停、checkpoint选择、候选排序、超参数调整及选择性重跑，该来源及其后代均不得用于当前干净泛化结论。仅检查“本轮不反向传播目标标签”不够。历史源域V若转为当前target，同样构成污染。任何测试集选模（包括含测试指标的joint_safe）均不满足source-only选模要求；即使旧测试集与当前target不同也不得作为合规来源。模型完全冻结后的独立最终评分本身不等于训练污染，但其结果不得再参与选择或反馈研发。
5. **缺证据即禁止使用。**加载前依据实际生效配置、数据索引/可复现划分、训练和选模记录核对来源，禁止只相信launcher默认值、文件名或口头声明。当前数据契约、每个继承来源及选模依据、差异和结论写入现有run报告即可，无需另建签名、哈希链或审批系统。无法确认实际物理ID或祖先来源时记为CHECKPOINT_PROVENANCE_UNVERIFIED；不一致记为CHECKPOINT_DATA_CONTRACT_MISMATCH；已证实目标参与训练或选择记为CHECKPOINT_TARGET_CONTAMINATED。三者均禁止该来源进入正式run，不得先跑后补证据。
6. **恢复路径与比较边界。**无合规checkpoint时，仅可在已有训练授权内按本次数据契约从零训练，并只以单一source V或预登记固定轮次选模；不能私自改变训练集、目标集或借用旧权重节省预算。共享初始化的消融使用同一合规checkpoint；从零训练的对比固定数据划分，披露训练随机性。公平比较还须披露预训练/续训总预算，不能把历史额外训练隐去。改变合法数据契约后须重新判断checkpoint适用性。
7. **不得追认或洗白污染结果。**发现问题后保留原checkpoint、日志和结果，在受影响报告中标明来源及后代范围；污染结果记为PROTOCOL_INVALID_FOR_CLEAN_GENERALIZATION，来源不明结果记为PROTOCOL_VALIDITY_UNVERIFIED，不进入正式有效结果汇总、晋级或干净泛化对比。产物完整不代表协议有效；共享污染源也不能抵消污染。既有运行的停机、删除、覆盖或重跑仍遵守原授权，不由本条自动授权。
8. **阶段权限不互相替代。**Phase2/Phase3继承的地面基座必须匹配预登记Phase1契约，而非要求其训练集等于target support；合法Stage2 support适配保持原权限，query始终不得参与拟合或选择。外部论文方法的显式权限例外不能用于给CVS主方法洗白，也不自动豁免训练/测试污染披露。只有用户明确另立跨数据预训练研究时，才可作为单独任务披露权限差异，不能标为本契约下的匹配source-only实验。

此项是现有输入权限检查的一部分。VALIDATED_ONCE只证明数据capsule自身已验证，不证明任意checkpoint均适用；换checkpoint只需核对其与现有契约及历史来源的兼容性，不触发未改变数据capsule的重复builder验证。相同来源与契约已有可复用核对结论时直接引用；来源、契约或新污染证据改变才重查受影响部分。
## 星地测试与普通PL的当前训练约定（2026-10-19）

用户最新要求：凡正式比较包含星地信道测试，训练须使用默认clean＋satellite拼接式星地增强。full与自身CE使用相同增强；卫星视图仅承载TX交叉熵，权重0.68，不附加星地一致性损失。本条覆盖此前“关闭训练增强仍默认进行星地测试”的后续正式比较约定；既有产物保留并标为无增强历史对照，不追溯改写。

本轮外部方法统一从首个训练batch启用拼接辅助CE，保留原生最大预算、源V选模和早停；这是用户授权自行判断的日程适配，须与Core90历史E80启用区分。默认LEO_WEAK场景及分阶段视图概率继承4.3节，并按固定最大训练预算的相对进度缩放；当前默认测试仍为clean及六种practical，不恢复旧的三LEO最终测试要求。

用户要求涉及半监督时仅使用普通置信度PL，并保留监督对照。U_s只提供源域IQ，不导出TX真值；当前联合训练模型以不更新持久状态的前向生成硬伪标签，超过固定阈值才计入伪标签CE。不使用EMA教师、近邻批次门控、强一致性或另训分类头。阈值、权重、无标签batch比例及实际接受率属于各run预登记；不得根据目标分数更改。源/目标物理ID、V权限、默认头和truth-last规则保持。

用户已授权撤下尚未开始GPU训练的旧扩展部分并重新发布；正在训练的行和已完成产物保留。具体run、矩阵及资源预算在独立执行报告登记，不写入本协议。

## 用户指定全标签 80/20 监督参考（2026-10-12）

用户明确授权单独的全标签监督参考：保持当前ManySig源RX索引1/3/4/6/8、源day1/2/3和全部6TX，源池按TX/RX/day/eq内sig_i排序，前80%全部有标签训练，后20%仅验证；L_s/U_s/V=0.8/0/0.2。该诊断例外不替代默认弱标注7/63/30协议，不解封任何旧run的U标签。源角色与目标物理ID必须不交，目标不参与训练或选模，prediction全部固定后独立truth-last评分。改变划分必须从零训练；不得继承旧权重。结果只作为固定训练预算下的全标签参考，不构成伪标签算法的数学上限；与弱标注比较披露划分和曝光差异。


## 用户指定历史 ADV3B02 划分比较（2026-10-12）

本次用户明确要求当前 E20 纯 CE＋网络内部门控＋cos 使用历史 `ADV3B02_CORE90_SOFT_E200` 的数据配置和 seed392002，并明确只测 clean。该单次历史比较沿用 ManySig 的全部 6 个 TX，源 RX 索引0至6、源 day0/1，按每个 TX/RX/day/eq 内 sig_i 排序，前10%为 L_s、中间70%为 U_s、末20%为 V，数量8400/58800/16800。实际训练池标注率为12.5%，作为用户指定的历史协议例外单独披露，不替代当前统一7/63/30和训练池10%标注协议。

固定 E20 后自动 clean 测试三个互不相交集合：未见 day2/3×已见 RX0至6（84000），已见 day0/1×未见 RX7至11（60000），未见 day2/3×未见 RX7至11（60000）。三个集合均与全部源角色物理ID不交；全部预测固定后由独立 scorer 连接 truth。训练从零开始，不继承当前划分 E20 或历史 ADV3B02 权重；U_s标签隐藏，V只监测，不以目标成绩选模或重跑。该已暴露历史基准比较不声明新的独立盲测；训练成本、损失和架构差异分别披露。

## 后续探索实验默认纯CE基线（2026-10-10）

- 用户为加快训练，要求后续探索实验基线只使用纯CE，关闭半监督和星地信道增强。新探索基线保留当前身份网络结构及分类头，只以合法有标签源域L_s的clean IQ计算身份交叉熵；label_smoothing=0。只使用L_s不等于解封U_s标签或扩大有标签数据比例，V仅验证，数据契约保持。
- 基线关闭U_s训练、伪标签、EMA教师及教师前向/更新、伪标签置信度/邻近批次/强增强一致门控、无标签熵损失和130+70半监督阶段；关闭卫星视图生成、clean+satellite拼接及其CE/一致性损失。基线不默认附加其他随机增强、多视图前向、GRL、正交、互信息、原型、域损失或L/T/R辅助网络。
- 保留身份网络中的时频/PA/参考响应结构、分类头和cosine学习率日程；优化器与weight decay属于优化设置，按本次配置显式记录。纯CE指损失目标，不要求改成线性分类器或删除身份网络内部融合。新的待研究机制只加入对应变体，和同训练预算的纯CE基线对照。
- 新探索launcher必须实际关闭无用教师、无标签迭代、增强生成和辅助前向，不能仅把loss权重设零后仍执行昂贵分支。日志及resolved config核对实际执行状态。未指定的新epoch/seed预算不自行缩减；速度收益需实测，不预先承诺倍数。
- 此项是探索实验训练默认的明确例外，覆盖历史默认半监督/星地拼接配方；当前健康任务和历史实验保持原配置，不重新训练。训练关闭信道增强不改变测试：仍按既有约定自动测试clean及六种practical，prediction固定后独立truth-last评分。

版本：2026-09-08
协议模式：`p2_min_v1`

## 1. 文件职责

所有CVS、外部对比、联邦、诊断与独立评估均使用[实验管理skill](../.agents/skills/experiment-management/SKILL.md)及[统一登记规范](EXPERIMENT_MANAGEMENT.md)。每次启动的名称、说明、实际数据契约、seed角色、矩阵、模型来源及存储位置保存在对应run记录，通过[实验总索引](../experiment_registry/README.md)查找；本文件继续只定义科学语义，不保存活动seed清单或性能排名。登记是既有预登记的一部分，不新增数据验证或审批，也不改变外部对比方法的显式权限例外。

本文件只定义CVS-RFFI/CV-SincNet的科学场景、数据集合、数据生成、Phase1/Phase2/Phase3边界、Stage2-A/B/C权限、Phase3部署期协同输入及可声明范围。

本文件不保存活动性能目标、当前候选方法、实验矩阵、seed清单、epoch/参数/显存上限、优化路线、N607操作、Git流程或某次实验结论。这些内容分别属于独立目标文档、方法设计、实验报告和`AGENTS.md`。

协议的稳定Git镜像相对路径为[PROJECT_PROTOCOL.md](PROJECT_PROTOCOL.md)；一次性Phase2数据builder/validator实现边界见[PHASE2_DATA_VALIDATION_APPENDIX.md](PHASE2_DATA_VALIDATION_APPENDIX.md)。`项目.md`始终定义科学语义，临时隔离worktree不另行成为协议权威。当前Phase1修订的隔离Git分支为`codex/phase1-mirage-owdg-20260817`，当前核验提交为`ab047abc`，其中实现提交为`50cf8fde`。最终集成前，主检出中的上述Git镜像可能仍是旧文本；只有最终集成后，匹配的Git正文才在主检出可见。本文件定义语义，后两份文档分别承担Git承载和实现说明，不额外创造数据权限。

## 2. 项目场景

CVS的主场景是：

> 天基射频指纹识别中的地面弱标注跨接收机域泛化、目标接收机域少样本适应与新类注册，以及部署阶段多接收节点协同的未知拒识、匿名实体关联和可信确权。

项目采用“地面训练、星上部署”。Phase1在地面学习开放世界就绪的发射机身份表征并封存checkpoint及类原型；Phase2只使用目标接收机已经接收到的LEO弱信道IQ、合法support标签、随checkpoint上传并冻结的类原型及类别映射、冻结checkpoint和预登记算法配置，完成旧类域适应与新类注册；Phase3发生在部署阶段，每个接收节点先形成冻结的本地身份、域、质量和拒识证据，再由协同推理完成unknown拒识、anonymous entity关联和可信确权。Phase3不替代Phase2，也不得把unknown query直接转成Stage2-C support。

Phase3是正式研究阶段，不是Phase2的同义改名。项目当前是否已经实现Phase3、是否完成真实在轨多星验证以及是否达到具体性能门槛，只能由对应Git实现、实验报告和完整artifact证明；阶段定义本身不构成完成声明。

WiSig/ManySig是地面代理数据，不是真实卫星数据；LEO弱信道叠加是物理启发的部署压力代理，不等价于真实在轨验证。

### 2.1 N607实验承载角色

N607是CVS-RFFI/CV-SincNet大规模训练、Phase2方法实验、125稳定性screen、独立确认矩阵和资源审计的主要计算与证据承载面。N607不是`R_s`或`R_t`中的接收机，不是source/target数据来源，不是卫星实体，也不构成clean/source访问、query拟合或其他Phase2协议的例外。所有代码与协议修改先在本地Git承载面完成并验证，再按`AGENTS.md`规定同步到N607；具体SSH、环境、GPU、launcher、日志和报告操作只由`AGENTS.md`及实验报告管理。

## 3. 观测模型与集合

接收IQ抽象为：

```text
x = R_d(H_d * T_y(s)) + n
```

- `T_y`：发射机硬件非理想性，是身份来源。
- `H_d`：传播或星地信道，是域扰动。
- `R_d`：接收机链路响应，是跨接收机偏移。
- `n`：噪声。

接收机集合：

```text
R_s = source training receivers
R_t = target receiver domain
R_t ∩ R_s = ∅
```

发射机集合：

```text
Y_old = Phase1已见发射机
Y_new = Phase1未见、Phase2注册发射机
Y_unknown = 未注册发射机
Y_old ∩ Y_new = ∅
Y_unknown ∩ (Y_old ∪ Y_new) = ∅
```

在Phase1出现过的TX在Phase2只能是旧类，不能重命名为新类。

## 4. Phase1地面开放世界就绪表征协议

Phase1是weak-label/semi-supervised source-domain DG，不是部署few-shot：

```text
L_s = {(x_i,y_i,d_i): receiver(x_i) ∈ R_s}
U_s = {(x_j,d_j): receiver(x_j) ∈ R_s, y_j hidden or unavailable}
rho_label = |L_s| / (|L_s| + |U_s|) ≤ 0.1
```

当前统一划分语义为相对source全池`L_s/U_s/V=0.07/0.63/0.30`：有TX标签训练集、无TX标签训练集和单一source validation。三个角色均不得包含`R_t`。`L_s`、`U_s`与`V`可以共享source已知TX身份，但物理样本ID在所有角色间必须两两不交。`V`可用于source侧校准、阈值冻结和checkpoint选择，但不得反向传播、更新EMA、prototype、normalization或其他持久状态；不得再把`V`拆成`V_cal/V_select`等方法角色。需要研究标注率时，可使用`rho_label∈{0.005,0.01,0.02,0.05,0.1}`，但不得改变集合含义。

Phase1可以使用source数据的clean与卫星信道增强视图训练；这不授予Phase2或Phase3部署期推理读取这些样本、样本级派生状态或训练期scorer结果的权限。Phase1具体模型、loss、训练轮数和选择规则属于方法/实验文档，不写入本协议。

### 4.1 Phase1职责与输出

Phase1只在地面训练，不执行多接收节点消息传递、anonymous track维护或真实运营身份确权。它优化底层射频特征提取器，使身份表征具备TX可分性、跨接收机稳定性、LEO弱信道鲁棒性、类内紧致和类间margin，并降低未见TX上的过度置信，为后续距离、能量、尾部分布或不确定性拒识提供可用几何。

Phase1可以重新训练Sinc或时域前端、频域及PA分支、卷积层、`z_id`身份表征、`z_dom`域扰动表征、normalization、projection、fusion以及prototype、radius、energy和不确定性输出。具体启用哪些组件由独立方法设计冻结，本协议不要求一个候选同时堆叠全部机制。

Phase1最终交付：

```text
开放世界就绪的特征提取器
已注册类基础几何
类别半径／能量／尾部分布先验
接收质量与域不确定性输出
不可变deployment bundle
```

这些输出只是Phase3本地证据提取的底层输入，不等于已经完成真实unknown拒识、多节点协同或可信确权。

### 4.2 Source-only proxy unknown研发边界

`proxy_train`只由`L_s`生成。它是相对当前episode注册类别表的source代理角色，而非真实未见TX；训练proxy可参与拒识相关反向传播。`U_s`不生成proxy，因为训练过程不可读取其TX真值。

validation proxy只由单一`V`生成，可用于source侧校准、阈值冻结和模型选择。validation proxy不得反向传播，不得更新EMA、prototype、normalization或其他持久状态。source proxy指标只能写作代理未知研发性能，不能替代真实target unknown性能。

target unknown TX身份与source训练/validation TX身份必须互斥。任何target角色，包括target-known与target unknown，均不得用于训练、校准、选模、候选重排（`CANDIDATE_RERANK`）或触发选择性重跑。模型、几何与阈值在target访问前冻结；预测artifact先封存，独立scorer之后才能连接truth。真实unknown结论只来自这一次性、role/truth-blind的target评估，不反馈研发。

target-known与target-unknown在连接角色或truth前，必须对每个物理样本采用相同的单物理样本单LEO weak观测规则，并使用相同预处理、模型前向和决策规则；不得依据known/unknown角色改变scene、seed、处理路径或阈值。

Phase1不得读取目标接收机query真值，不得使用Phase3后续确认的unknown作为训练数据，不得把source proxy unknown指标写成Phase3真实unknown结果，也不得输出真实运营身份或`registration_authorized`。上述内容完全冻结后，允许对预注册的单一候选开展一次性、role/truth-blind、零适配的`R_t`LEO弱信道确认性评测；registered与unknown必须同样遵守单物理样本单观测、scene/seed分配和预测先封存规则。独立scorer只能在预测封存后评分；结果仅可用于该冻结候选的预先声明确认记录或下一阶段准入，不得用于候选重排、阈值或模型调整、重训、重跑选择或任何反馈。该单节点确认也不构成Phase3运营unknown、协同、anonymous entity、可信确权或`registration_authorized`声明。

### 4.3 Phase1星地信道增强默认

自2026-08-21起，新建Phase1训练默认严格复用`ADV3B02_CORE90_SOFT_E200`的拼接式星地信道增强：每个clean训练批次生成一个卫星视图批次并执行`clean+satellite`拼接，卫星视图只承载TX交叉熵监督（`concat_sat_ce_only=true`、`lambda_sat_cls=0.68`、`lambda_sat_cons=0`），不默认启用其他星地一致性损失或其他星地增强族。训练及其最终星地信道测试的默认场景族固定为`LEO_WEAK`：

```text
leo_clear_weak
leo_low_elev_weak
leo_rain_weak
```

默认视图日程为E1–40使用`leo_clear_weak,p=0.30`，E41–90使用`leo_low_elev_weak,leo_rain_weak,p=0.60`，E91–200使用三场景并集`p=0.80`；严格复用Core90时，卫星辅助CE从E80开始计入训练总损失。最终测试必须分别报告三种LEO弱场景；clean测试继续作为无星地增强的对照，不能替代任一LEO弱信道结果。`mixed_orbit`及其他星地场景仅保留为历史复现、已声明对照或诊断性压力测试，必须在命令和报告中显式指定，不能再作为默认训练或测试路径。该默认不追溯改写历史命令、checkpoint、日志或已启动实验。

#### 4.3.1 HCF-DG专用单前向例外

经用户于2026-08-30明确冻结，HCF-DG及其A0–A12 matched实验不继承本节的`clean+satellite`拼接双前向默认。HCF-DG在每个主训练batch进入共享身份主干前，固定将70%样本保持clean、30%样本替换为一次`mixed_orbit`接收视图；每个样本只保留一个训练输入位置，整个batch只执行一次共享身份主干前向。增强参数同时形成receiver/day/channel因子化中的channel标签。该例外只适用于显式`phase1_method=hcfdg`的独立入口，不改变ADV3B02、ADV3B03、历史复现或其他新Phase1方法的默认行为。

HCF-DG的clean/satellite成对一致性默认关闭；若后续独立消融启用，只允许每4个optimizer step在25%的batch样本上计算，并单独报告资源增量。无论训练使用何种`mixed_orbit`实现，最终checkpoint仍必须分别报告clean、`leo_clear_weak`、`leo_low_elev_weak`和`leo_rain_weak`，不得用`mixed_orbit`聚合指标替代三个正式LEO弱场景。

### 4.4 Checkpoint训练数据一致性与继承污染禁令

本节约束正式CVS主方法的完整模型来源，覆盖Phase1初始化、恢复训练、教师蒸馏、特征提取、模型融合及Phase2/Phase3所用基座。数据权限约束整个产生流程，不能只检查本轮训练配置。旧报告中的“成熟基座”“固定基线”、默认checkpoint路径或历史可加载记录均不授予复用权限。

1. **禁止跨训练划分继承。**用于初始化或续训的checkpoint，其产生流程必须与本次预登记的Phase1数据契约一致：数据集及版本、raw/equalized与物理记录映射、source/target接收机与日期、TX集合及标签映射、L_s/U_s/V比例和各角色实际物理样本ID、划分算法及影响划分的seed。仅数据集文件名、split名称、样本数或比例相同，不构成一致。任一不一致即禁止用于该正式run；无污染但训练集不同，也不能作为匹配初始化或严格同条件基线。
2. **物理样本身份优先。**复制文件、改路径、重编号、换seed、重新归一化、切片或叠加新的LEO信道，不会消除底层物理IQ的历史归属。衍生视图必须追溯原始物理记录；不得把同一记录的不同视图放入互斥角色。只改变模型随机初始化seed且实际数据契约不变，不算数据划分改变。
3. **禁令追溯所有继承来源。**核对直接checkpoint及其全部上游预训练、resume、warm-start、teacher/EMA、蒸馏、集成与融合来源。部分加载骨干、丢弃分类头、冻结参数、只取embedding、重新训练adapter或重置optimizer，均不能解除既有污染。原型、归一化统计、阈值和其他随模型继承的持久状态同样受限；未知祖先不能默认视为从零训练。
4. **禁止历史目标暴露与测试选模。**任一上游使用当前target的物理样本（有标签或无标签）、统计量、伪标签，或其指标参与训练、校准、早停、checkpoint选择、候选排序、超参数调整及选择性重跑，该来源及其后代均不得用于当前干净泛化结论。仅检查“本轮不反向传播目标标签”不够。历史源域V若转为当前target，同样构成污染。任何测试集选模（包括含测试指标的joint_safe）均不满足source-only选模要求；即使旧测试集与当前target不同也不得作为合规来源。模型完全冻结后的独立最终评分本身不等于训练污染，但其结果不得再参与选择或反馈研发。
5. **缺证据即禁止使用。**加载前依据实际生效配置、数据索引/可复现划分、训练和选模记录核对来源，禁止只相信launcher默认值、文件名或口头声明。当前数据契约、每个继承来源及选模依据、差异和结论写入现有run报告即可，无需另建签名、哈希链或审批系统。无法确认实际物理ID或祖先来源时记为CHECKPOINT_PROVENANCE_UNVERIFIED；不一致记为CHECKPOINT_DATA_CONTRACT_MISMATCH；已证实目标参与训练或选择记为CHECKPOINT_TARGET_CONTAMINATED。三者均禁止该来源进入正式run，不得先跑后补证据。
6. **恢复路径与比较边界。**无合规checkpoint时，仅可在已有训练授权内按本次数据契约从零训练，并只以单一source V或预登记固定轮次选模；不能私自改变训练集、目标集或借用旧权重节省预算。共享初始化的消融使用同一合规checkpoint；从零训练的对比固定数据划分，披露训练随机性。公平比较还须披露预训练/续训总预算，不能把历史额外训练隐去。改变合法数据契约后须重新判断checkpoint适用性。
7. **不得追认或洗白污染结果。**发现问题后保留原checkpoint、日志和结果，在受影响报告中标明来源及后代范围；污染结果记为PROTOCOL_INVALID_FOR_CLEAN_GENERALIZATION，来源不明结果记为PROTOCOL_VALIDITY_UNVERIFIED，不进入正式有效结果汇总、晋级或干净泛化对比。产物完整不代表协议有效；共享污染源也不能抵消污染。既有运行的停机、删除、覆盖或重跑仍遵守原授权，不由本条自动授权。
8. **阶段权限不互相替代。**Phase2/Phase3继承的地面基座必须匹配预登记Phase1契约，而非要求其训练集等于target support；合法Stage2 support适配保持原权限，query始终不得参与拟合或选择。外部论文方法的显式权限例外不能用于给CVS主方法洗白，也不自动豁免训练/测试污染披露。只有用户明确另立跨数据预训练研究时，才可作为单独任务披露权限差异，不能标为本契约下的匹配source-only实验。

此项是现有输入权限检查的一部分。VALIDATED_ONCE只证明数据capsule自身已验证，不证明任意checkpoint均适用；换checkpoint只需核对其与现有契约及历史来源的兼容性，不触发未改变数据capsule的重复builder验证。相同来源与契约已有可复用核对结论时直接引用；来源、契约或新污染证据改变才重查受影响部分。

### Phase1 有标签源内部开发折（2026-10-15）

当预登记要求 V 只作健康诊断时，可在原 L_s 内固定物理样本互斥的训练/开发子集；不得把 U_s 或 V 移入训练，也不增加可见 TX 标签。划分算法、seed、实际物理 ID 和用途必须在首次训练前固定。L_dev 仅用于无更新的源强度校准、候选及组合选择，不参与 CE、伪标签、EMA、归一化或其他持久模型状态更新；训练仅使用 L_train，仍称外层 L_s 的内部开发协议，不改变外层 source/target 或固定测试 IQ。V 不再拆分。

该内部分折是实际训练数据契约的一部分。所有匹配消融使用相同 L_train/L_dev；完整 L_s 上训练的历史权重曾见过开发物理样本，不能作为该折的初始化、教师或严格匹配基线。新模型从零训练或从已核实相同内部分折来源继续；历史完整 L_s 模型可作明确标注的冻结操作诊断，不得把 L_dev 宣称为全历史未见盲测。正式 target 指标不参与内部折、强度、候选、组合或扩种子的选择。

### 4.3.2 Phase1最终测试默认更新（2026-10-10）

用户明确要求后续每次训练完成自动测试，星地环境只测六种practical。对后续新发布Phase1实验，最终测试默认采用clean对照加`practical_high`、`practical_mid`、`practical_low_suburban`、`practical_high_urban`、`practical_mid_urban`、`practical_low_urban`，覆盖4.3及4.3.1中默认必须追加三种LEO弱场景的最终测试要求。训练增强配置不因此改变，Phase2固定received IQ、support/query及单物理样本单观测规则保持。

固定对比row训练完成并按预登记规则冻结后，由发布队列自动接续测试；涉及跨候选源域选择时先完成必要source-only选择。逐row所有预登记视图预测固定后独立truth-last评分，测试结果不回流其他训练或选模。既有健康运行和历史实验保持各自已冻结计划；用户明确指定的测试范围优先。

### Phase1 源接收机未见日期的冻结诊断（2026-10-19）

跨日期诊断可以在已用于源训练的RX上，选择从未进入该模型L_s／U_s／V的日期进行冻结评估。该集合不定义为主任务的未见接收机R_t，须明确标为source-RX unseen-date diagnostic，与未见RX主测试分别报告。全部诊断物理ID与该模型全部源角色互斥，模型和默认头冻结后只预测，不校准、适配、更新状态或选模；本row全部预登记预测固定后独立truth-last评分。

改变训练日期或源接收机集合时使用独立数据契约及从零模型，不继承其他划分权重。此诊断不改变现有Phase1未见接收机主任务的R_s∩R_t=∅，也不改变Phase2输入权限或当前健康实验。

## 5. Phase2最小数据协议

### 5.1 单物理样本单LEO接收观测

每个clean/raw物理IQ记录在进入Phase2前只允许进行一次随机LEO弱信道叠加：

```text
received_i = H(c_i, seed_i)(clean_i)
c_i ∈ {leo_clear_weak, leo_low_elev_weak, leo_rain_weak}
```

对每个稳定`physical_sample_id`，只能绑定一个`c_i`、一个随机`seed_i`和一份固定`received_i`。禁止把同一clean/raw物理样本复制后分别叠加多种场景、多个随机信道实现或多个LEO状态，再作为多份support/query进入Phase2。

三种LEO场景用于评估不同接收条件；同一matched实验切片中，三个场景的物理样本ID集合必须两两不交。单场景内support与query的物理样本ID也必须不交。

### 5.2 K-shot与接收后计算view

`K-shot`表示每个已注册类别有K个互不重复的物理support样本。由同一固定接收IQ计算的均衡、裁剪、相位/幅度归一化、FFT或其他确定性/随机数学表征仍属于同一个物理样本，不增加K。

接收后计算view必须满足：

- 输入只能是固定、已封存的`received_i`；
- 不得调用LEO信道模拟器，不得恢复clean参考，不得产生第二个LEO观测；
- support view可以参与适配、注册和状态更新；
- query view只用于该query的逐样本推理，不得更新模型、原型、阈值、温度、门控、候选选择、早停或回滚状态。

### 5.3 Phase2允许输入

Phase2运行时采用穷尽式白名单，只允许读取：

1. `p2_min_v1`、`VALIDATED_ONCE`固定目标域LEO received IQ及其匹配的`capsule_id/split_id`；
2. 当前row合法target support标签、必要注册类别表和不含query真值/角色的split；
3. 地面预先计算、随checkpoint上传并在Phase2保持不可变的类原型、必要类别映射，以及符合5.3.2节的量化聚合Phase1分布摘要；
4. 冻结checkpoint和预登记算法配置。

除此之外，Phase2不得读取、构造或恢复任何地面source/clean样本、源域数据加载器、source replay、source cache、未按5.3.2节联合冻结的源域特征或统计量、样本级embedding、源域BatchNorm状态、伪源域样本、生成式源数据、可还原源样本的中间信息、dataset构建路径或能够影响决策的其他外部source状态。不得读取query真值、query角色、真实query batch类别集合/数量或其他query反馈。

#### 5.3.1 冻结类原型边界

白名单内的地面类原型只能作为不可训练的类别锚点和冻结判决依据。Phase2不得对其反向更新、在线重估、追加源域信息，或由类原型在线拟合D92式协方差、LDA、持久分类头、样本级记忆、类条件源域统计或其他可训练判决状态。符合5.3.2节的量化聚合Phase1分布摘要不是由Phase2扩展类原型得到的状态。类原型和该摘要均不增加K、不生成第二个LEO view，也不能替代Stage2-B/C的合法target support。缺少合规原型或摘要时，Phase2不得回读地面样本重建。

#### 5.3.2 量化聚合Phase1分布摘要

经2026-08-30用户明确授权，`p2_min_v1`允许一个可选的量化聚合Phase1分布摘要随checkpoint联合冻结并上传。该摘要只能在Phase1地面阶段由多个source物理样本或多个source接收域聚合产生，运行时保持不可训练、不可追加、不可在线重估。允许成员穷尽为：int8域×类聚合中心及有效槽mask，或其int8类中心、int8低秩域残差方向、int8域系数和int8类半径压缩形式，以及反量化所需的FP16尺度；如方法预登记确有需要，可增加不含BatchNorm运行状态的FP16全局逐特征location/scale。类别、域和特征维度映射必须随摘要冻结。

摘要不得包含source/clean IQ、样本级embedding、逐样本索引、可访问source数据的路径、源域BatchNorm状态、生成式源样本或能够恢复单个物理样本的信息。Phase2只能按预登记公式将摘要用作固定分布锚点、确定性虚拟特征点或normalization参考；不得对摘要反向传播，不得将反量化结果持久化为新的源特征库，也不得用query更新、选择或校准摘要。

该可选摘要不改变target received IQ、物理ID、receiver/TX集合、scenario、K或support/query划分，因此不使匹配的`VALIDATED_ONCE`数据capsule失效，也不触发数据重验证。未携带该摘要的既有`p2_min_v1`bundle仍然合法；需要该摘要的方法必须在运行前核对其与checkpoint、类别映射和特征schema一致。

### 5.4 query只用于测试

Phase2 predictor的状态只能由Phase1 bundle和注册support决定。每个query必须独立面对全部已注册类别；禁止访问或利用：

- query真值以及真实old/new/unknown角色；
- 真实query batch类别集合或各类数量；
- 每类query配额、标签排序或分块；
- Hungarian、optimal transport、global quota或其他跨query全局重排。

预测必须先形成不可变预测artifact；之后独立scorer才可按opaque query ID连接真值并计算指标。scorer输出不得回流到适配、注册、阈值、选择、排序或重跑决策。

### 5.5 一次验证、跨方法复用

Phase2数据builder完成唯一观测、物理ID互斥、support/query互斥、接收机/TX集合和禁止成员检查后，输出：

```text
protocol_schema = p2_min_v1
phase2_data_status = VALIDATED_ONCE
capsule_id = <content identity>
split_id = <receiver/TX/scenario/K/support-query identity>
single_leo_observation = true
clean_source_runtime_access = false
query_fit_access = false
query_decision_policy = per_sample_all_registered_classes
```

研发和评估流程只核对以上最小句柄并直接运行。只有以下数据事实变化时才重做数据验证：固定接收IQ字节、物理ID、receiver/TX集合、scenario分配、K、support/query划分或协议schema。

候选方法、adapter、超参数、epoch、原型更新规则、method lock、checkpoint推理状态、资源预算或报告格式变化，不得使数据capsule失效，也不得触发重新追溯clean/source构建过程。若验证失败，只修复直接失败的数据项；其他`VALIDATED_ONCE`切片继续实验。

hash、签名、allowlist、访问账本和pre-open检查由数据builder/validator一次性自动完成，详见Git承载面的`docs/PHASE2_DATA_VALIDATION_APPENDIX.md`。它们是实现证据，不在每个方法目标或实验报告中重复展开。

## 6. Stage2阶段权限

| 阶段 | 可用target信息 | 任务 | 不可声明 |
|---|---|---|---|
| Stage2-A | 无target TX标签；可有无标签LEO接收IQ | zero-label target-domain reference/diagnostic | 旧类few-shot适应、新类identity accuracy |
| Stage2-B | `Y_old`的K-shot target support标签 | 旧类目标域适应与校准 | 新类注册性能 |
| Stage2-C | `Y_old∪Y_new`的K-shot target support标签 | 在同一目标域同时完成旧类适应和新类注册 | 缺少任一侧时的完整Stage2-C成功 |
| Phase3 | 多接收节点冻结本地证据、未注册类观测及合法外部确权上下文 | 部署期unknown拒识、anonymous entity关联、可信确权与注册授权 | 直接用unknown query训练/更新Phase2，或以unknown结果替代旧类/新类结果 |

Stage2-C中的旧类适应与新类注册是同等任务；旧类注册前/后必须来自同一row、同一旧类query和同一推理规则。具体指标门槛与确认矩阵属于独立目标文档。

以上Phase2数据权限、query访问和逐样本决策约束只用于Stage2主方法及其内部候选的合法性与晋级判定，不限制为论文复现和性能比较而运行的外部对比方法。CSIL、MoPC-HR等对比方法可按原论文完整训练/增量流程访问其所需的base/source数据、历史统计、训练批次和评估流程，也不受Stage2主方法资源预算约束。正式对比方法默认必须继承的项目数据条件是：凡作为新类注册或新类评测输入的样本均须叠加并明确记录LEO星地信道；其他`p2_min_v1`限制不作为对比方法结果有效性的门禁。经用户显式要求，可以另跑仅用于归因的matched无LEO新类诊断：保持方法、物理样本ID、support/query划分、K-shot、seed和旧类评测条件不变，只把新类support/query换成同一物理记录的未叠加IQ。该结果必须标为`DIAGNOSTIC_NEW_CLASS_NO_LEO_NON_FORMAL`，与正式LEO结果隔离，不能用于CVS卫星场景性能声明、方法晋级或Stage2协议有效性证明。对比结果必须标明其数据与训练权限，不能反向用作Stage2主方法满足协议的证据。

floor是面向全部实际注册类的通用下界评价，不是预选难类清单。任何算法、loss、校准或更新规则必须对类标签置换保持同一形式；禁止按具体TX/class ID设置白名单、专属分支、专属权重、专属阈值或专属超参数。允许从各类合法support自适应估计半径、不确定度或权重，但所有类必须使用同一公式和同一超参数生成规则。

## 7. Phase3部署期多接收节点协同协议

### 7.1 单节点本地证据

每个接收节点部署同一冻结或合法适配后的Phase1特征提取器。节点`m`只根据当前已接收IQ形成：

```text
z_id^(m)       发射机身份表征
z_dom^(m)      接收机／信道域表征
q^(m)          观测质量与可靠性
d_class^(m)    到各注册身份的距离
e_unknown^(m)  本地未知能量或拒识分数
p_local^(m)    本地已注册身份预测
```

本地证据必须先成为不可变artifact，之后才能进入协同推理。单节点决策只能是`registered identity`、`unknown`或`defer`。本地预测不得读取query真值、真实old/new/unknown角色、其他query的真实类别构成、类别配额或独立scorer结果。

正式Phase3未知类拒识同样必须在LEO弱星地信道下评估。registered query与unknown query均须在连接真值或角色前，按与Phase2相同的单物理样本单观测原则，将每个接收记录固定为且仅固定为一份`leo_clear_weak`、`leo_low_elev_weak`或`leo_rain_weak`接收IQ；方法只能读取该固定`received_i`。禁止只给unknown叠加弱信道而让registered query使用clean，禁止依据真实known/unknown角色选择scene或seed，也禁止由同一物理接收记录生成多scene、多随机实现后挑选或融合。clean unknown只能作为隔离的matched诊断，必须标为`DIAGNOSTIC_UNKNOWN_NO_LEO_NON_FORMAL`，不得用于正式拒识指标、候选晋级或CVS卫星场景声明。

若对已冻结Phase1 bundle开展单节点目标域确认性unknown评测，registered与unknown均须在连接真值或角色前，按本节相同的单物理样本单LEO观测、scene／seed分配和三scene物理ID两两不交规则构建；候选及其unknown决策规则／阈值必须已由source-only冻结，全部预测artifact封存后才可由独立scorer评分。该评测零训练、零适配、零更新、零调参和零重试反馈，只能报告冻结bundle的单节点确认性指标，不构成Phase3多节点协同、anonymous entity、可信确权或注册授权结果。

### 7.2 协同输入与决策边界

Phase3可以融合各节点冻结的本地证据，以及与当前观测合法绑定的卫星可见性、时间窗、频率、波束、轨迹、位置约束和历史anonymous track。融合位置可以在星间链路、星座协同节点或地面网关，但必须在报告中明确。

正式协同方法必须显式处理接收机响应差异、传播/SNR差异、节点缺失或延迟、本地预测冲突、同一发射事件的多节点观测、跨过境匿名实体关联以及同源或高度相关证据的重复计权。简单平均、多数投票和选择最高置信节点只能作为基线，不能单独代表完整Phase3方法。

任何registered query被reject或defer，都必须在对应已注册类准确率中按错误计数。Phase3不得通过全部拒绝规避身份识别责任。

### 7.3 事件、接收与shot计数

Phase3区分物理发射事件与节点接收记录：

```text
一个emission_event_id
多个satellite_reception_id
仍然只计为一个shot
```

只有能够证明来自同一物理发射事件的多节点接收记录，才能作为严格same-event协同证据。不同时间、不同物理发射或无法建立事件绑定的记录不得拼接成一个K-shot样本。若现有数据不是同步多接收机采集，必须标为“多接收节点代理协同”，不得声称真实在轨同步多星验证。

### 7.4 Anonymous entity、可信确权与Stage2-C交接

被拒识的观测只能先关联为`anonymous_entity_id`，该ID表示多个观测可能来自同一物理射频链，不是最终语义身份。可信确权至少输出候选物理身份、证据来源、证据独立性、冲突标志、标签置信度、有效期和`registration_authorized`。

只有`registration_authorized=true`后，系统才能为获批身份重新采集K个独立物理发射事件作为新类support。历史unknown query保持为不可变检测证据，不得追溯改成support。新support按`p2_min_v1`形成新的`split_id`并完成对应数据验证后，交由Stage2-C执行旧类适应、新类注册、全部已注册类统一竞争以及遗忘/floor评价。

### 7.5 多节点数量与因果归因

活动目标可以在独立目标文档中冻结`N_sat`、receiver、seed、K和新类规模。协议要求至少保留`N_sat=1`单节点基线，并在任何协同收益声明中报告具体节点数、节点子集选择规则、缺失节点处理和证据相关性控制。

同时改变Phase1底层表征和Phase3协同方法时，必须使用同一输入口径分别评价：

```text
A：原Phase1基座+单节点
B：新Phase1特征提取器+单节点
C：原Phase1基座+多节点协同
D：新Phase1特征提取器+多节点协同
```

由`B-A`估计底层表征贡献，由`C-A`估计协同推理贡献，由`D-B-C+A`估计交互贡献。不得只比较A和D后把全部收益归因于协同推理。

## 8. 数据集角色与声明边界

- WiSig/ManySig可作为terrestrial proxy benchmark、source receiver family或目标接收机代理域。
- `R_t`必须与`R_s`不相交；当现有合法目标接收机覆盖不足时，可使用未进入Phase1的其他接收机/数据子集，但仍须满足集合与唯一观测协议。
- target-old、target-new与正式unknown query必须来自已定义的目标接收机域，并使用同一LEO弱信道生成与场景分配口径；不得用clean unknown替代正式拒识输入。
- 具体文件路径、样本数量、receiver/TX清单和hash属于数据资产登记表，不写入场景协议。
- 实验记录引用实际数据资产/物理ID/角色划分与配置来源，分别记录model、split、data、augmentation、support和evaluation seed；共享数据契约跨方法复用，不因登记或索引更新重复验证。历史缺证据字段保持未知，artifact完成与协议有效性分别记录；管理索引不进入训练、query决策或目标驱动选择。

可以声明CVS研究的是地面弱标注跨接收机DG、LEO压力下少样本旧类适应与新类注册，以及部署阶段多接收节点代理协同的Phase3方法。不能把WiSig称为真实卫星数据，不能把LEO模拟称为真实在轨验证，不能把非同步多接收机代理称为真实同步多星验证，不能把source-only DG称为few-shot适应，也不能把source proxy unknown、旧类提升、unknown拒识或协议无效结果当作新类注册成功。

## 项目资料管理入口（2026-09-16）

代码、报告、冒烟测试、临时文件及归档的查询与整理，先读[统一导航](../PROJECT_NAVIGATION.md)和[资料管理技能](../.agents/skills/project-file-management/SKILL.md)。当前清单、历史治理库桥接及恢复映射见[资料管理](project_governance/README.md)。先查现有索引，处理前核实当前路径/引用；保留代码镜像、独立变体和有追溯价值的冒烟证据，不凭同名、日期或tmp命名批量删除。实验管理及科学协议继续按原规则执行。
