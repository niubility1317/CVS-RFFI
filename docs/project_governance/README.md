# 项目资料管理

本入口整合2026年8月的资料治理数据库和2026年9月的实验登记体系。整理采用稳定路径加分类索引：代码/报告/实验产物已有相互引用，保留有用资料的原路径；只对已确认的缓存和冗余生成文件执行回收。

## 查询

在项目根目录，使用已验证的`ssr-gpu` Python：

```text
python -X utf8 tools/project_files.py find smoke --limit 20
python -X utf8 tools/project_files.py find DAOT --category report_or_reference_keep
python -X utf8 tools/experiment_registry.py search DAOT
python -X utf8 tools/project_files.py legacy status
```

`find`读取[current.json](current.json)指向的本机SQLite，返回匹配总数与路径；它是盘点时快照，当前存在性需核实，并结合[处理清单](20260916/cleanup_manifest.json)。独立克隆可查版本化`files.csv.gz`，或用scan生成自己的SQLite；本机旧库和绝对路径不能假设在克隆存在。

```text
python -X utf8 tools/project_files.py scan --database local_artifacts/project_file_management/NEW_DATE/inventory.sqlite --report-dir docs/project_governance/NEW_DATE
```

扫描跳过Git内部和reparse目标，不越界扫描或远端操作；新日期避免覆盖历史盘点。扫描后核对errors/boundaries再更新current.json。

## 当前整理资料

- [本次结论与保留理由](20260916/REPORT.md)
- [全量目录统计](20260916/directory_map.csv)、[盘点摘要及扫描边界](20260916/inventory_summary.json)、[完整文件表](20260916/files.csv.gz)
- [代码归属及镜像差异](20260916/code_ownership.csv)、[Git工作树状态](20260916/git_worktrees.json)
- [报告与参考资料目录](20260916/reports.csv.gz)、[冒烟/测试资料目录](20260916/smoke_and_tests.csv.gz)
- [清理与恢复映射](20260916/cleanup_manifest.json)
- [实验登记体系](../../experiment_registry/README.md)

## 历史资料系统

2026年8月扫描入口位于本机`code/snapshots/project_governance_20260813_wt/docs/project_governance/latest.json`，SQLite位于`local_artifacts/project_governance/PGOV_20260818T062450Z/governance.sqlite`。旧扫描记有619283个asset记录；这是历史记录数，不是当前文件数或独立实验数。桥接命令只开放status/find/experiment/repo/review查询；旧CLI在本机status输出COMPLETE且返回码为1，判断应同时读JSON和实际文件。

## 归档与恢复

当前恢复包位于`local_artifacts/project_file_management/20260916/`。`removed_caches.zip`保存已移除缓存的相对路径；只恢复需要的单个文件，先检查原路径是否已有新文件，禁止直接覆盖新结果。`artifacts.jsonl.gz`和`facts.jsonl.gz`是上一轮被替代的生成索引，清单记录原路径；gzip解压可恢复。正式实验索引仍为`experiment_registry/`。

清单里的大小为逻辑字节，Windows压缩、稀疏文件和分配单元会影响实际磁盘空间；不把逻辑减少量当作实测磁盘释放量。

## 2026-10-12 历史实验日志清理

已完成本机与 N607 历史大日志无损压缩和冗余原文件回收。见[清理报告](20261012_cleanup/REPORT.md)、[处理摘要](20261012_cleanup/cleanup_manifest.json)及[逐路径恢复映射](20261012_cleanup/path_changes.json.gz)。历史原始路径需结合本次映射查找；2026-09-16 全量盘点继续作为原快照保留。

2026-10-12 后续按“2026-09-01 前且失去参考意义”清理旧冗余产物，见[永久清理报告](20261012_retirement/REPORT.md)。仅日期久远不构成删除理由；第一阶段恢复映射须结合永久删除清单使用。

后续只读清点见[2026-10-12 候选及保留依据](20261012_remaining_audit/REPORT.md)。本轮只列归档去重和缓存候选，没有新增删除；旧文件盘点与永久清理增量继续保留。

## 2026-10-27 本机与 N607 清理

已授权清理缓存、合成测试输出和少量可重建临时副本；逐项记录及独立读回见[清理记录](20261027_cleanup/REPORT.md)。实验数据、权重和历史证据继续保留。

## 2026-10-27 后续深度清理

继续核查并清理已确认可重建的合成测试输出及少量重复源归档，见[后续清理记录](20261027_cleanup_deepening/REPORT.md)。

## 2026-10-27 历史资料再核查

继续核查早期资料并记录一次纠正性恢复，见[历史资料清理记录](20261027_cleanup_historical/REPORT.md)。

## 2026 年 4 至 9 月历史资料核查

旧临时文件和重复产物的核查、清理及恢复方法见[专项清理记录](20261027_cleanup_apr_sep/REPORT.md)。

## 2026-11-30 本机根目录及缓存清理

旧实验操作脚本恢复包、可再生缓存处理及逐项记录见[本次报告](20261130_cleanup/REPORT.md)。

## 2026-11-30 历史模型与输出继续清理

旧权重、预测、交付暂存副本及恢复映射见[后续清理报告](20261130_cleanup_continued/REPORT.md)。

## 2026-11-30 旧实验数据与权重深度清理

旧特征权重、数据缓存、归档和登记临时文件的清理与恢复见[深度清理报告](20261130_cleanup_deep/REPORT.md)。

## 2026-11-30 旧探索发布包与权重继续清理

发布包无损压缩、重复权重清理及逐项恢复方法见[本轮清理报告](20261130_cleanup_deep_r02/REPORT.md)。

## 2026-11-30 旧数据包与临时归档继续清理

旧数据包、历史发布压缩和重复实验输入的清理及恢复方法见[本轮清理报告](20261130_cleanup_deep_r03/REPORT.md)。

2026-12-17 N607 发布包副本、训练增强缓存及重复权重处理见[清理和恢复记录](20261217_n607/REPORT.md)。

2026-12-17 N607 历史数据、旧权重与大型日志处理见[深度清理记录](20261217_deep/REPORT.md)。

2026-12-18 N607 已完成实验的训练缓存、断点和历史报告去重见[清理记录](20261218_deep/REPORT.md)。

2026-12-18 N607 旧版 MoPC、已用完的旧缓存和发布副本见[旧版本专项清理](20261218_deep_r02/REPORT.md)。

2026 年 12 月 29 日 N607 近期实验的训练缓存、断点和探索权重清理见[处理范围与逐文件记录](20261229_n607/REPORT.md)。

2026 年 12 月 29 日 N607 年度排查、指定对比版本及 819 个保留候选见[处理明细](20261229_year/REPORT.md)。

2026 年 12 月 29 日全年清理确认清单及发布目录补扫见[年度清单](20261229_annual_review/REPORT.md)。
