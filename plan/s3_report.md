# S3 完成报告（暂停，未进入 S4）

日期：2026-11-02。目标：接入历史算法迁移策略与论文Band核心，保持当前Baseline环境。未运行CARLA，未宣称完整论文PCPO或历史实验复现。

## 变更

- 新增 `frea/scenario/scenario_policy/rl/fppo_boundary.py`：`FPPOBoundary(FPPOAdv)`共享train，四个薄子类；动作、网络、两种GAE、优化器、学习率和checkpoint存取复用现有体系。训练流程仅加入S2分项reward、历史intrinsic以及历史barrier/KL。
- 修改 `frea/scenario/__init__.py`：增加四个新注册项，原五个键和原FPPOAdv类不变。
- 八个S2配置仅更新首行说明为S3已接线；逐字节还原该注释后，SHA256与S3前一致，配置值未变。
- 新增 `tests/test_boundary_s3.py`：9项集成测试；沿用S1/S2固定来源、golden和纯函数，没有重新生成参考输出。
- 更新 `ALGORITHM_MIGRATION.md`、migration_plan及阶段状态。

注册项与类：

| policy_type | 类 |
|---|---|
| fppo_adv_band_legacy | FPPOAdvBandLegacy |
| fppo_adv_pcpo_legacy | FPPOAdvPCPOLegacy |
| fppo_adv_pcpo_band_legacy | FPPOAdvPCPOBandLegacy |
| fppo_adv_band_paper_core | FPPOAdvBandPaperCore |

name必须与policy_type一致；不同策略使用S2独立model_path。支持配置开关消融，但改变模式/参数后的结果须称为配置变体，不能仍声称是完整历史profile。

## 测试结果

**48项通过，0失败、0错误、0跳过**：原39项 + S3新增9项，Baseline原7项均通过。

环境：已有frea环境，Python3.8.20、PyTorch1.13.1+cu117；测试CPU，未修改依赖。完整输出：[s3_test_output.txt](s3_test_output.txt)；结构化结果：[s3_test_results.json](s3_test_results.json)。

```powershell
& D:\work\python\Miniconda\conda\envs\frea\python.exe -B -m unittest discover -s tests -v
```

| 用例 | 验证内容 |
|---|---|
| test_real_registry_config_names_and_inherited_methods | 实际包/registry导入，四类初始化，name/路径正确，action/可行性GAE/save/load继承原方法，train/eval模式 |
| test_full_legacy_update_matches_historical_golden | 三策略与S1冻结golden对比reward、两种GAE、critic target、切换优势、裁剪后梯度、一步参数、关键loss、buffer reset |
| test_all_intermediates_gradients_parameters_and_adam_state_match | 三策略×轮次1/799/800/1400，每次连续2个小批次更新，比较logprob/ratio、GAE/target/优势、loss、裁剪前后梯度、每步参数及Adam状态；配置和内部副本均不被train改写 |
| test_disabled_mechanisms_match_actual_baseline | Band与PCPO全关时完整训练计算及两次更新与当前Baseline一致 |
| test_paper_core_reward_and_actor_update_use_equation_four | 真实新策略reward等于base+独立论文公式oracle，Actor参数更新与Baseline不同且梯度有限 |
| test_checkpoint_roundtrip_actions_parameters_and_optimizers | 四策略更新后保存到临时目录，用未包装的新实例加载；actor/critic、两个Adam状态、确定动作、轮次和文件名匹配；只写测试临时文件 |
| test_feasibility_model_receives_no_gradient_or_update | 含可训练参数的合成HJR在四策略train中grad为None、参数不变 |
| test_mismatched_config_policy_name_is_rejected | 错配注册名与配置直接报错 |
| test_actual_import_baseline_action_matches_frozen | 实际包导入的原FPPOAdv动作与冻结参考一致 |

数值比较沿用atol=1e-6、rtol=1e-5，没有为了通过差分而扩大容差。旧日志的effective self字段和部分诊断日志不是等价验收API：新课程用局部字典，日志记录core/辅助项与effective参数；loss和实际更新仍比较。

## 算法行为

- Band奖励先加入reward，再计算GAE及critic target；可行性GAE复用原方法；两种优势分别使用原std语义标准化。
- 历史PCPO的intrinsic加到reward advantage，然后使用原FPPOAdv的safe-to-safe切换。其他三类转移使用可行性优势。
- actor loss保留历史负号、detach的barrier及old||new采样KL。未替换cost critic、未增加解析KL或early-stop。
- 课程有效参数只从S2函数返回并通过已有writer记录；训练不改写配置。
- 训练更新次数、随机采样、SmoothL1、entropy、梯度裁剪及Adam保持原流程。保留原小batch/不足一次更新限制，不夹入v2修正。

## 文件与资产核验

S3开始前对已有源码/配置和S1fixtures取哈希；结束只发现预期的registry修改、八个配置说明注释修改，无其他已有文件变化。原PPO、FPPOAdv、S2纯函数、HJR、环境、Runner、buffer及S1固定参考都未变化。

旧项目41,395文件的路径集合、大小和mtime_ns一致，测试仍启用旧目录写拦截；该证据是元数据核验，不代表大型模型逐字节哈希。临时checkpoint测试不使用旧模型/实验目录。摘要与开始前源码哈希见s3_before.json。

文件核验脚本第一次误用文本换行归一化后的字节计算配置哈希，未通过断言；改为原始字节还原注释后，八份配置哈希全部一致。此为核验脚本问题，无配置参数或算法测试失败。

## 限制与下一阶段

1. 本轮真实导入包与registry，但没有执行CLI/Runner/CARLA交互；实际GPU、世界切换、buffer/环境集成仍待S4。
2. CPU测试在进程内临时屏蔽cuda可用性，以绕过既存CUDA工具优先上GPU行为。没有修改设备工具，不能据此认证显式CPU运行的真实CLI行为。
3. checkpoint沿用原PPO格式：缺模型时仍会重新初始化；不自动核验Band/PCPO配置语义。独立路径和类name有助于隔离，但真实评估前必须核对加载文件与轮次，不能把随机初始化结果当评估结果。此项没有在S3擅自重写加载器。
4. 测试使用合成8步rollout、[8,8]网络与HJR替身；不认证发表实验数值。连续两次小批次更新的等价不等于完整随机多轮训练等价。
5. 论文PCPO的定义缺口保留；legacy仍是历史计算迁移版本，当前Baseline环境奖励与旧项目规则奖励不同。

S3已完成，暂停等待审核。未经用户明确同意不进入S4，不启动CARLA训练/评价。
