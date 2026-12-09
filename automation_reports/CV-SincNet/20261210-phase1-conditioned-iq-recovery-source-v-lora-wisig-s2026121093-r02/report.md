# 共享结构恢复器的冻结默认头源 V 七景识别验证

- run_id：`20261210-phase1-conditioned-iq-recovery-source-v-lora-wisig-s2026121093-r02`
- group_id：`conditioned-iq-recovery`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

冻结八个本机同侧恢复器；N607 上复用 r98 已核验源 V 面板，各侧五接收机每机 60 包。按同包 raw、仅前端修正、线性反演和四候选比较。预测全场景固定后独立 CPU 真值评分，源 V 只参与测试。 初次准备阶段因为未加载固定归档模块退出；没有接触标签。技术替代使用独立路径、原物理面板及冻结全部八份模型。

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

## 技术状态

两侧300物理包七景准备完整。历史激活函数尝试修改Python隐式命名空间路径而在分类头初始化失败，没有预测及评分。实收输入只读复用于r03/r04。
