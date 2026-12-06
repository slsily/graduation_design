# FREA 算法迁移完成报告

> 历史归档：2026-11-27 已移除三个 legacy 策略及其运行配置。本文保留迁移时的结论和证据；当前可用策略以 [使用说明](ALGORITHM_MIGRATION.md) 为准。

**交付完成。** 三个旧版策略已集成到当前 FREA Baseline，另提供论文 Band 式 (4)(5) 的核心实现。收尾复跑 52/52 项通过，真实运行覆盖沿用已审核的 S4 CARLA 记录。S5 工程方案归档暂停。

## 旧版对照

| 旧版实现 | 当前策略 | 最终核对 |
|---|---|---|
| `fppo_adv_band.py` | `fppo_adv_band_legacy` | 带内奖励朝零边界增加，带外为截断二次惩罚。保留可重复 entry、逐步 stay 和未按 terminal 清零的 potential。2000 轮课程以前 40% 为 warm，保留第 800 轮权重跳变及带宽、惩罚权重和辅助项变化。带外两侧的尺度随带宽取 0.5 倍和 1 倍。 |
| `fppo_adv_pcpo.py` | `fppo_adv_pcpo_legacy` | 保留距离代理、0.01 偏移、不可行常数 −0.1、负号且分离梯度的障碍项、安全转移的内在奖励及 `old‖new` 采样 KL。沿用 tau=20、alpha=0.3、beta=1、delta=0.01，三项权重为 0.1、0.1、0.005。此策略没有 Band 课程。 |
| `fppo_adv_pcpo_band.py` | `fppo_adv_pcpo_band_legacy` | 保留上述 PCPO 与 Band 辅助项。组合课程固定带宽和带外尺度为 0.5、带内权重为 1.2，前 40% 带外权重均为 0.6，后段分别变为 0.4 和 1.0。 |
| 论文 Band 式 (4)(5) | `fppo_adv_band_paper_core` | 带宽 0.5，中心三角奖励、带外线性惩罚，权重 (1, 0.5, 2)。奖励在 GAE 前叠加，课程、辅助奖励和 PCPO 均关闭。 |

从旧项目读取的三个策略源文件、对应的三份训练 YAML 和 PPO 依赖，SHA-256 均与 [S1 Provenance](tests/fixtures/boundary/provenance.json) 一致。依据旧源码、显式配置和固定 rollout 对照，**在约定的三条历史策略计算范围内未发现遗漏**。旧 `pcpo_eta` 和 KL 系数在新配置中拆成独立权重，默认值保持历史计算。课程通过局部参数计算，旧源码中训练时直接覆盖成员的效果由显式端点复现。固定输入对照按数值容差验证，已知 float64 常数构造存在微小差异。[S2 参数对照](plan/s2_report.md) · [S3 更新对照](plan/s3_report.md)

旧项目的 v2 成本 Critic、成本预算、解析 KL、pro 变体、环境规则奖励和额外指标属于独立方法或实验环境改动。完整论文 PCPO 的约束定义、梯度路径及 KL 方向与历史实现不同，未纳入本次迁移。历史训练曲线、发表结果及性能复现仍需独立实验。[PCPO 专项分析](plan/pcpo_analysis.md)

## 变更清单

以迁移前 Git 基线 `aaeb060` 为比较点，工作区包含 4 个已跟踪文件修改和 101 个未跟踪新增文件。S1–S4 的逐文件路径见 [最终审查附录](FINAL_REVIEW.md#附录-a审查前全部-git-变更逐文件清单)。下表按用途列出最终交付和收尾差异。

| 类别 | 文件与改动 |
|---|---|
| 算法 | 新增 `frea/scenario/scenario_policy/rl/boundary_objectives.py` 和 `fppo_boundary.py`，分别负责数学计算与共用 FPPOAdv 训练流程。修改 `frea/scenario/__init__.py` 注册四个新策略。原 FPPOAdv、PPO、环境奖励、RolloutBuffer 与 HJR 文件沿用基线。 |
| 配置 | `frea/scenario/config/fppo_adv_{band_legacy,pcpo_legacy,pcpo_band_legacy,band_paper_core}_{train,eval}.yaml` 共八份。收尾更新过时注释，移除关闭目标的参数及 fixed 模式未用的比例项，保留有效值。Band-only 的 fixed 值供可选尺度切换使用，paper core 的共用尺度和校验字段仍由解析器读取。 |
| 入口与忽略规则 | `scripts/run.py` 保留 S4 的三个配置参数声明修正。`.gitignore` 排除 `/log/s4_smoke/`。 |
| 测试与参考 | `tests/test_boundary_objectives.py`、`tests/test_boundary_rollout.py`、`tests/test_boundary_s2.py`、`tests/test_boundary_s3.py`、`tests/test_boundary_s4.py`、`tests/test_fppo_baseline_regression.py`、`tests/s1_support.py`，以及 `tests/fixtures/boundary/` 中的 rollout、Golden、Provenance、采集元数据、11 份快照和说明。保留 `tests/capture_s1_reference.py` 供来源复查。 |
| 文档 | 修改 `README.md` 的迁移入口和 Baseline 评价配置文件名。更新 `ALGORITHM_MIGRATION.md`，新增本报告及 `plan/README.md`。 |
| 历史记录及工具 | 保留 `FINAL_REVIEW.md`、`plan/` 内 S1–S4 报告及证据、S5 计划、`tools/run_s4_smoke.py` 和 `plan/s4/suite_executor.py`。按用途在索引归档，保留原路径以对应证据。新增 `plan/migration_closeout_test_output.txt`。 |

本轮只修改了八份新增 YAML 和使用文档，新增收尾报告、归档索引及测试输出。收尾前后受保护的 92 个文件哈希一致，覆盖算法文件、测试夹具、阶段报告和 Smoke 工具。历史模型和实验数据保留原位置。

## 配置与运行

从 [使用说明](ALGORITHM_MIGRATION.md#策略与配置) 选择五种策略之一的训练与评价 YAML。共同入口为 `python -B -m scripts.run`，训练使用 `--mode train_scenario`，评价使用 `--mode eval --eval_obj cbv`。使用说明给出可切换五种策略的完整命令、CARLA/HJR 前置条件及 checkpoint 路径规则。

## 验证结果

- **本轮复跑。** 在已验证的本机 FREA Python 环境执行 `python -B -m unittest discover -s tests -v`，设置 `NUMBA_CACHE_DIR` 为工作区 `.cache/numba`。**52 项全部通过，0 失败、0 错误、0 跳过，用时 14.369 秒，退出码 0。** 覆盖 Baseline、数学 Oracle、课程边界、固定 rollout 更新、四类转移、配置/CLI、临时 checkpoint 往返及真实 RolloutBuffer。[本轮原始输出](plan/migration_closeout_test_output.txt)
- **S4 已完成的真实运行。** CARLA 0.9.13 下，Town02/Expert 五种策略及 Town05/PlanT 的 legacy 组合共六组。每组训练 3 轮，至少一次 Actor 参数更新，加载第 3 轮 checkpoint 后完成单场景评价。两次 CARLA 初始化超时经独立服务重试通过。收尾复查了六条证据记录，未重新启动 CARLA。[S4 报告](plan/s4_report.md) · [运行摘要](plan/s4/summary.json)

## 正式实验注意事项

- **评价前逐地图核对 CBV checkpoint。** 现有加载器缺权重时可初始化随机模型继续评价。核对策略、目录、轮次、训练 Ego、Seed、HJR 和日志。出现缺权重或运行异常时，丢弃该次结果。退出码零不能单独作为运行成功的依据。
- **区分续训与独立实验。** 原训练会从目录中自动加载最近轮次。新实验用空的权重目录并记录实际 YAML。Smoke 的 3 轮模型仅用于证据，连续地图重载和长程稳定性超出本次验证范围。
- **使用准确的实验标签。** legacy 在当前 Baseline 环境奖励下运行，应记录为迁移版本。历史 PCPO 障碍项对 Actor 梯度为零。paper Band core 的覆盖范围是式 (4)(5)。

Git 暂存区为空。当前工作区作为待确认的迁移交付。
