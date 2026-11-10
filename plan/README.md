# 迁移过程与验证归档

日常训练与评价从 [算法迁移与使用说明](../ALGORITHM_MIGRATION.md) 开始。当前交付和变更清单见 [迁移完成报告](../MIGRATION_CLOSEOUT.md)。

归档保留原位置、原内容和相对路径，方便对应报告、哈希与日志。

| 用途 | 归档位置 |
|---|---|
| 自动化回归、Oracle、Golden 与 Provenance | [测试夹具说明](../tests/fixtures/boundary/README.md)、`tests/test_*.py`、`tests/s1_support.py`、`tests/fixtures/boundary/`。这些属于测试交付。 |
| 参考采集 | [S1 采集工具](../tests/capture_s1_reference.py)。已冻结的参考供日常测试使用，采集工具仅用于来源复查。 |
| 阶段设计与分析 | [迁移计划](migration_plan.md)、[任务记录](task_plan.md)、[调研笔记](notes.md)、[PCPO 专项分析](pcpo_analysis.md)。 |
| 各阶段报告 | [S1](s1_report.md)、[S2](s2_report.md)、[S3](s3_report.md)、[S4](s4_report.md)。阶段输出、结果 JSON 和变更前快照一并保留。 |
| S4 验证证据 | [运行摘要](s4/summary.json)、[标量检查](s4/scalar_checks.json)、[资产清单](s4/assets.json)、[测试输出](s4/test_output.txt)，以及 `plan/s4/` 中的运行记录、失败及重试、配置副本和哈希。 |
| 一次性 Smoke 工具 | [S4 包装器](../tools/run_s4_smoke.py)、[S4 启动脚本](s4/suite_executor.py)。路径保持原样以供审计。它们使用本机路径和旧 smoke 输出目录，重复执行会写入历史证据并可能触发自动续训。 |
| 最终审查与收尾 | [S4 后最终审查](../FINAL_REVIEW.md)、[收尾测试输出](migration_closeout_test_output.txt)。 |
| 暂停方案 | [S5 计划](S5_PLAN.md) 作为历史设计记录。 |

`log/s4_smoke/` 下的本地模型、仿真文件和原始运行日志保留在原处，由 Git 忽略。正式实验使用独立的配置、权重和日志目录。
