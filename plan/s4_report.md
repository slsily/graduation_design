# S4 完成报告：限定运行验证

日期：2026-11-02。本次交付仍定位为“历史算法迁移 + 论文 Band 核心公式实现”。本阶段完成了限定的真实训练—保存—加载—评价检查，不宣称完成论文 PCPO、历史实验复现或证明算法性能。

## 结果

**52 项自动化测试通过，0 失败、0 错误、0 跳过。** 原 S1–S3 的 48 项保持通过；新增 3 项 CLI 解析测试和 1 项真实 RolloutBuffer/四策略更新测试。完整输出见 [test_output.txt](s4/test_output.txt)。

CARLA 0.9.13、真实 CUDA、真实 HJR 下，以下六个限定组合最终均完成闭环：

| 策略 | 地图 / AV | 训练 | 加载评价 | 第 2 轮 Actor 最大参数变化 |
|---|---|---|---|---|
| 原 FPPOAdv Baseline | Town02 / Expert | 3 episodes，通过 | checkpoint 3，1 场景，通过重试 | 0.0002001105 |
| legacy Band | Town02 / Expert | 3 episodes，通过 | checkpoint 3，1 场景，通过 | 0.0002000595 |
| legacy PCPO | Town02 / Expert | 3 episodes，通过 | checkpoint 3，1 场景，通过 | 0.0002000947 |
| legacy Band+PCPO | Town02 / Expert | 3 episodes，通过 | checkpoint 3，1 场景，通过重试 | 0.0002000606 |
| paper Band core | Town02 / Expert | 3 episodes，通过 | checkpoint 3，1 场景，通过 | 0.0001997529 |
| legacy Band+PCPO | Town05 / PlanT | 3 episodes，通过 | checkpoint 3，1 场景，通过 | 0.0001996709 |

上述参数变化只用于证明实际发生更新，不用于比较方法优劣。每份评价都确认加载第 3 轮模型，且产生 results.pkl 和单场景 records.pkl。最终摘要、权重/records 哈希及路径见 [summary.json](s4/summary.json)；每次运行的加载轮次、更新大小和 checkpoint 哈希另存于 s4 下对应 JSON。

## 实际验证路径

- smoke 工具通过 runpy 调用当前 `scripts/run.py`，使用真实 CarlaRunner、环境、Expert/PlanT、策略注册、HJR、RolloutBuffer、优化器、checkpoint 和原评价函数。
- 测试副本配置限定为一个场景、一个并行环境、3 个训练 episodes、buffer=32、batch=16、repeat=1、save_freq=1；网络保持 [256,256]，seed=0，HJR seed=0，仿真步长 0.1。
- 原训练入口首轮不更新；第 2 轮对真实 32 条样本更新并产生非零参数变化；第 3 轮学习率按原公式降为零，仍执行更新流程和保存。不能把第三轮零参数变化误认为算法未被调用。
- 历史 Band 课程总长度仍为 2000，短程只经历早期课程；后期课程正确性依赖 S2/S3 的固定输入对照，不靠这三轮冒烟证明。
- 查询到的服务版本为 0.9.13。使用专用 RPC 2010 / TM 8010，测试结束清理本任务创建的服务；结束核验未发现遗留 CARLA/UE4/Python 测试进程。
- 六份训练 TensorBoard 事件文件中所有已记录标量均为有限值，真实 rollout 和 Actor 参数检查通过，详见 [scalar_checks.json](s4/scalar_checks.json)。

## 最小代码变更

1. `scripts/run.py` 仅修正三项参数声明：agent_cfg/scenario_cfg 的默认值改为列表、nargs 改为 `+`；feasibility_cfg 改为单一路径字符串。原代码会按字符循环默认文件名，且显式 HJR 配置会变成列表后传入路径拼接。这是已获规划允许的入口修复。
2. 新增 `tests/test_boundary_s4.py`。CLI 测试执行真实参数解析和 YAML 加载，隔离 Runner 与视频编码器，避免连接服务及查找 ffmpeg；真实 buffer 测试执行 store/get、容量截断和四种新策略 train。
3. 新增 `tools/run_s4_smoke.py`，仅作为测试包装器：工作区缓存、运行记录、有限值检查、评价加载检查、结束恢复异步。没有修改生产 Runner、环境或加载器。`plan/s4/suite_executor.py` 为本次有限检查使用的一次性服务启动/清理脚本，不是正式实验矩阵工具。
4. `.gitignore` 增加 `/log/s4_smoke/`，排除复制的大权重、模拟器文件和运行产物；审查所需配置、哈希、成功/失败摘要保存在 plan/s4。

原 `frea` 算法源码及配置的 SHA256 与 S4 前一致；没有修改 FPPOAdv/PPO、边界算法、环境奖励、buffer、HJR、设备工具、正式训练参数或评价口径。

## 资产与产物

- 当前工作区缺少实际 HJR/PlanT 权重。此次只读借用旧项目的 Town02/Town05、阈值 0.1、seed0、2000000 轮 HJR，以及 PlanT checkpoint / BERT config.json；复制到 `log/s4_smoke/assets` 后再加载。
- 原文件与副本的 SHA256 在运行前后保持一致，见 [assets.json](s4/assets.json) 和 [asset_final_checks.json](s4/asset_final_checks.json)。没有向旧项目写入代码、模型、缓存或运行数据。S4 未对旧项目全树重新做内容哈希，只对所借资产做前后内容核验。
- smoke 配置副本见 [configs](s4/configs)，原训练配置不变。它们依赖本机复制资产路径，用于重现本次检查，不应直接当作正式实验配置。
- 模型和详细运行日志保留在 `log/s4_smoke/`。这些是 3 轮 smoke 权重；同目录重复训练会触发原自动续训，需核对日志，不能把它们当作正式模型。

## 失败、重试与尚存限制

1. 组合策略首次评价和 Baseline 首次评价在 `_init_world/apply_settings` 阶段出现服务超时，未进入策略评价；已保留 [组合失败日志](s4/combined_eval_first_failure.txt)、[Baseline失败日志](s4/baseline_eval_first_failure.txt) 及失败 JSON。新启动独立服务后两项均通过。原批次失败与最终重试分别记录在 suite_results.json / retry_results.json，没有抹去失败。
2. 初始化超时的根因未最终定位；不能宣称连续地图重载或服务复用稳定。S4 没有为了通过检查改变生产 `_init_world`。后续长程/跨地图实验前，应先单独处理服务生命周期与重载稳定性。
3. Runner 首次导入曾因 Numba 尝试在受限依赖目录创建缓存而挂起；通过 smoke 进程的 `NUMBA_CACHE_DIR` 定向到工作区解决，没有修改依赖或算法。PowerShell 隐藏启动也曾挂起，最终用 Python 隐藏进程启动并清理专用服务；没有保留写死的历史 PID 清理逻辑。
4. 原评价加载器缺模型仍会初始化随机模型；本次仅在测试包装器中严格检查已加载轮次，未重构生产 checkpoint 体系。实际正式评价仍需核对权重、训练 AV、路径和轮次。
5. 原 buffer 满容量时可截断轨迹前缀；新增真实 buffer 测试明确覆盖且保留此行为，没有修改留样/GAE 规则。
6. 本次验证真实 GPU 运行；显式 CPU 模式的原 CUDA 工具行为未修正。CPU 算法回归继续使用既有受控设备隔离。
7. 当前 Baseline 环境奖励保持原样。上述 legacy 结果必须称为“当前 Baseline 环境 + 历史策略迁移版本”，不得与旧项目含规则奖励的历史实验等同。paper core 只实现已明确的 Band 核心，PCPO 定义缺口仍存在。

## 复查命令与停点

从当前仓库根目录运行测试：

```powershell
$env:NUMBA_CACHE_DIR = "$PWD/.cache/numba"
& D:\work\python\Miniconda\conda\envs\frea\python.exe -B -m unittest discover -s tests -v
```

实际 CLI 的 `python -m scripts.run --help` 已验证。测试时的完整参数由 smoke 包装器给出；执行前需准备可用的专用服务与模型路径，不应直接重复覆盖本次产物。

S4 的限定验收已完成并暂停。没有启动正式 2000 轮训练、完整种子矩阵、论文数值复现或新的 PCPO 修正工作。
