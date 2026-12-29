# 项目统一导航

## 从哪里找

| 需求 | 入口 |
|---|---|
| 实验名称、说明、状态证据、数据/seed、配置、模型与输出 | [实验总索引](experiment_registry/README.md) |
| 代码、报告、冒烟、临时文件、归档的路径与用途 | [资料管理](docs/project_governance/README.md) |
| 数据协议、方法权限、truth-last边界 | [项目协议](项目.md)；Git克隆见[协议镜像](docs/PROJECT_PROTOCOL.md) |
| 当前执行流程、控制面责任 | [职责映射](tools/optimizer_control_manifest.md) |
| 启动实验 | [实验管理技能](.agents/skills/experiment-management/SKILL.md)、[CVS执行技能](.agents/skills/cvs-experiment-workflow/SKILL.md) |
| 资料整理、去重与归档 | [资料管理技能](.agents/skills/project-file-management/SKILL.md) |

## 存储职责

- `code/`、`tools/`、`tests/`、`configs/`：当前本地源码、工具、测试、配置。`github_publish/CVS-RFFI-repo/`是Git发布承载面，镜像不按冗余文件删除。
- `code/snapshots/`及其他Git工作树：历史/并行开发变体，先看分支与未提交修改；目录名字不代表可删除。
- `automation_reports/CV-SincNet/<run_id>/`：实验登记与报告；`experiment_registry/`负责快速定位。
- `docs/`、`analysis/`、`paper/`、`paper_reproduction/`、`RFFI少样本学习/`：项目文档、分析、论文和复现资料，按资料清单查询。
- `local_artifacts/`、`remote_artifacts/`、`logs/`、`runs/`、`outputs/`：本地产物/远端证据副本；不凭日期或名字推断有效性。
- `releases/`、`release_archives/`、`release_artifacts/`、`release_packages/`、`runner_staging/`：发布和恢复材料，删除前确认保留副本及调用路径。
- `.codex_tmp/`、`tmp/`、`analysis_tmp/`和根目录`tmp_*`：待按用途检索的一次性工具与证据，不能整目录清空。

新对话先查入口与命中记录，无需重新递归扫描整个工作区。

历史大日志已在 2026-10-12 完成无损压缩，原路径恢复映射见[本机与 N607 清理报告](docs/project_governance/20261012_cleanup/REPORT.md)。

2026-09-01 前无参考意义的旧产物清理及索引精简见[本机与 N607 永久清理报告](docs/project_governance/20261012_retirement/REPORT.md)。日期不是唯一筛选条件；已删除压缩件以新清单为准。

后续旧产物专项清点（无新增删除）见[归档去重与缓存候选](docs/project_governance/20261012_remaining_audit/REPORT.md)。

2026-10-27 本机与 N607 已授权缓存及临时文件清理，见[清理记录](docs/project_governance/20261027_cleanup/REPORT.md)。

同日继续深度核查及增量清理见[后续清理记录](docs/project_governance/20261027_cleanup_deepening/REPORT.md)。

同日较早历史资料核查及纠正性恢复见[历史资料清理记录](docs/project_governance/20261027_cleanup_historical/REPORT.md)。

2026 年 4 至 9 月历史资料专项核查与清理见[专项清理记录](docs/project_governance/20261027_cleanup_apr_sep/REPORT.md)。

2026-11-30 根目录及测试缓存清理见[本次清理记录](docs/project_governance/20261130_cleanup/REPORT.md)。

2026-11-30 历史模型与输出去重及旧路径恢复映射见[后续清理记录](docs/project_governance/20261130_cleanup_continued/REPORT.md)。

2026-11-30 旧实验数据与权重深度清理见[深度清理记录](docs/project_governance/20261130_cleanup_deep/REPORT.md)。

2026-11-30 旧探索发布包无损压缩与重复权重清理见[本轮清理记录](docs/project_governance/20261130_cleanup_deep_r02/REPORT.md)。

2026-11-30 旧数据包、临时归档及重复实验输入继续清理见[本轮清理记录](docs/project_governance/20261130_cleanup_deep_r03/REPORT.md)。

2026-12-17 N607 发布包副本、训练增强缓存及重复权重处理见[清理和恢复记录](docs/project_governance/20261217_n607/REPORT.md)。

2026-12-17 N607 历史数据、旧权重与大型日志处理见[深度清理记录](docs/project_governance/20261217_deep/REPORT.md)。

2026-12-18 N607 已完成实验的训练缓存、断点和历史报告去重见[清理记录](docs/project_governance/20261218_deep/REPORT.md)。

2026-12-18 N607 旧版 MoPC、已用完的旧缓存和发布副本见[旧版本专项清理](docs/project_governance/20261218_deep_r02/REPORT.md)。

2026-12-18 N607 10 月和 11 月历史实验、旧发布副本及 STAR-RFFI 记录压缩见[清理与恢复说明](docs/project_governance/20261218_deep_r03/REPORT.md)。

2026 年 12 月 29 日 N607 近期实验的训练缓存、断点和探索权重清理见[处理范围与逐文件记录](docs/project_governance/20261229_n607/REPORT.md)。

2026 年 12 月 29 日 N607 年度排查、指定对比版本及 819 个保留候选见[处理明细](docs/project_governance/20261229_year/REPORT.md)。

2026 年 12 月 29 日全年清理确认清单及发布目录补扫见[年度清单](docs/project_governance/20261229_annual_review/REPORT.md)。
