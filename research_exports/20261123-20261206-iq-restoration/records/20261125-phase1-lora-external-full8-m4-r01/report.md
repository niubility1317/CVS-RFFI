# LoRa 四种对照的 384 点全前导与首尾特征

- run_id：`20261125-phase1-lora-external-full8-m4-r01`
- group_id：`phase1-pamf-lora-transfer`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

原 10 类、5 个源接收机的同一物理划分，单个模型种子 2026092702。全部从随机初始化，输入每包 8 个 chirp × 384 个复点。从各方法自己的逐 chirp 特征计算均值与首尾相对中间 6 个 chirp 的差分并联合训练；使用各自原生分类及辅助目标。全程无星地增强，固定四行只评 clean。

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

## 正式发布读回

N607 四行运行 VERIFIED。归档传输、编译与真实源 smoke 已核实。SDG 物理 GPU0，RIEI GPU1，DRIFT-v2 GPU2，IB-RFF GPU4。四条训练日志均已产出轮次。独立评分器等待四个冻结模型的 clean 盲预测。

首次发布的本机查询在 GitHub 443 连接阶段失败。N607 未生成 release 或 run。后续复用已经独立读回的 upstream OID，打包时从本地再次验证 HEAD 一致，按同一登记上传。远端实际代码仍以登记 commit 为准。N607 PyTorch 1.11 的旧签名仅用于读取自身在固定路径生成的阶段 checkpoint。

## 预测衔接故障

独立读回为 FAILED，仅预测调度器因 Python 3.8 导入了含 zip(strict=True) 的训练模块退出。IB-RFF 原训练冻结 10310/12000，尚未读取目标记录。RIEI、DRIFT-v2、SDG 原 worker 的身份和活跃状态已核对，训练及已有产物保留。新不可覆盖评估接续各原冻结模型。

四个源训练均已完成并按原标准冻结。评分交付在接续 run 20261125-phase1-lora-external-full8-clean-predict-m4-r02 中 VERIFIED；原预测调度器故障记录保持。
