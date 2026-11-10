# S1 完成报告（暂停，未进入 S2）

日期：2026-11-02。定位：历史算法迁移 + 论文 Band 核心公式实现；本阶段仅建立测试基准，不宣称完整实现论文 PCPO或历史实验复现。

## 结果

25项通过，0失败、0错误、0跳过；其中Baseline回归7项全部通过。运行环境：Python 3.8.20，PyTorch 1.13.1+cu117，CPU。使用已有frea环境，未安装或修改依赖。

完整输出：[s1_test_output.txt](s1_test_output.txt)；机器可读结果：[s1_test_results.json](s1_test_results.json)。

只新增tests、根目录算法说明文档并更新plan；git diff对既有受跟踪文件为空。未修改生产算法、配置、环境或旧项目，未运行CARLA，未开始S2。

## 文件与覆盖范围

- `tests/test_fppo_baseline_regression.py`（7项）：当前Baseline reward GAE、terminated/truncated、距离跨阈值可行性GAE、四类优势切换含零、确定动作与空CBV、固定完整train与冻结源码/golden的一步更新、原registry键保留。
- `tests/test_boundary_objectives.py`（12项）：paper Band手算；两旧Band分段/clip；两旧PCPO约束；barrier数值/导数；intrinsic绝对值与安全门控；断图数学核与真实train障碍缩放对照；真实train关闭intrinsic对照；KL方向/梯度；课程0/799/800/2000轮；快照哈希；旧目录写拦截。
- `tests/test_boundary_rollout.py`（6项）：三旧策略完整train的golden回归与确定性；paper/legacy Band经GAE→标准化→四类切换→逐样本Actor梯度；非安全步奖励向前传播；跨轨迹标准化间接耦合；真实Actor参数梯度与PPO clipping饱和。
- `tests/s1_support.py`：受控源码加载、CPU适配、合成HJR、固定网络/rollout、trace捕获、独立标量oracle及旧目录保护。
- `tests/capture_s1_reference.py`：显式--write才能生成固定参考；测试本身不会重写expected。
- `tests/fixtures/boundary/`：源快照、provenance、rollout、golden、capture_metadata及README。
- `ALGORITHM_MIGRATION.md`：Baseline/legacy/paper core区别、迁移环境标记和PCPO限制。

## Band Actor路径的实测结论

固定初始参数和rollout下，Band改变奖励GAE与critic target；SS样本的最终优势和Actor梯度发生改变，SU/US/UU各自的局部Actor梯度保持使用原可行性优势。仅改变一个SU步reward时，其本步Actor梯度不变，但前面的SS步GAE增量为gamma*lambda，SS梯度发生变化。另一个轨迹原始GAE不变，却因整个batch标准化产生SS优势变化。真实Actor网络参数梯度也改变；上界clip饱和的正优势样本局部梯度为0。

这里的逐样本梯度在固定log-ratio处隔离测量，真实网络共享参数会将各样本贡献求和；不能将非SS本步被屏蔽延伸成多轮训练完全不受Band影响。

## 历史数据来源与 SHA256

源快照为原文件逐字节复制，测试执行其原class/function AST，不导入旧仓库。三个策略使用旧PPO依赖；Baseline使用当前PPO依赖。完整路径见provenance。合成rollout不是历史运行数据，golden仅记录固定CPU测试条件下的旧计算。

| 来源 | 原始路径 | SHA256 |
|---|---|---|
| baseline_ppo | `D:\work\cug\paper\FREA\frea\scenario\scenario_policy\rl\ppo.py` | `e71fe37d226b9ff7630004d10790c3b033f254ecdaa8985e16dd995d70e8a132` |
| baseline_fppo | `D:\work\cug\paper\FREA\frea\scenario\scenario_policy\rl\fppo_adv.py` | `fa19e5b3798ccc8fd73829650d9febf0ce27580e2de4faed054fb765769ccc3d` |
| net | `D:\work\cug\paper\FREA\frea\gym_carla\net.py` | `bb7b87b699a6f0ac6b274abe163c8e505cdf612ce077cb0df9d05039cfb92aef` |
| base_policy | `D:\work\cug\paper\FREA\frea\scenario\scenario_policy\base_policy.py` | `fc0907dd13148573c394024490ddf7ba5d1d565f4bc1ed01544358c0e55ea6fa` |
| legacy_ppo | `D:\work\cug\paper\FREA-main\FREA-main\frea\scenario\scenario_policy\rl\ppo.py` | `160bbb3e278af5436fdbf47a021c62da6da299993333c40eb52b72dabbab3d26` |
| band | `D:\work\cug\paper\FREA-main\FREA-main\frea\scenario\scenario_policy\rl\fppo_adv_band.py` | `d284eb7cf9a5ce064b31621960b7b99b64db03ef3634d60883a3b2ec32f1d258` |
| pcpo | `D:\work\cug\paper\FREA-main\FREA-main\frea\scenario\scenario_policy\rl\fppo_adv_pcpo.py` | `c2da63a3d754a5d9b39ed701ece56132ed907dc930f7bd91f2f5f60819788eb7` |
| combined | `D:\work\cug\paper\FREA-main\FREA-main\frea\scenario\scenario_policy\rl\fppo_adv_pcpo_band.py` | `e019121fc20791603f40e6cef2527d42847373ef2098374b05b0c8c607ffc1ed` |
| band_config | `D:\work\cug\paper\FREA-main\FREA-main\frea\scenario\config\fppo_adv_train_band.yaml` | `eeadb9c64732ddc80c6d208317677f273d50160a930a062ca67f0dc1d8a6961b` |
| pcpo_config | `D:\work\cug\paper\FREA-main\FREA-main\frea\scenario\config\fppo_adv_train_pcpo.yaml` | `19dee2a5aa694be4131419241fc61529fb77b12ba252ab5f6aeb98c92f2b29f4` |
| combined_config | `D:\work\cug\paper\FREA-main\FREA-main\frea\scenario\config\fppo_adv_train_pcpo_band.yaml` | `5a44944de956be9406ed21c4254ce7cd29588c113817130ba7a3c609172065c6` |

| 固定数据 | SHA256 |
|---|---|
| rollout.json | `490c3f205e9210974c6853e01d6fa6c4e832aba1f96677fc6b8e67439a9f6fb6` |
| golden.json | `a4f33d895572cf6c1a201330aa4a7b06d9f548bc4b11cff137a3833d985f8e6b` |
| provenance.json | `d1aaf77be128996f402e561e97d42f882c0b74f6c0f4f17ff2fbc5f04e3b2b69` |

## 文件保护的证据

测试只执行本工作区的快照/当前源码class定义；没有旧脚本入口、旧模块导入、模型存取或外部子进程。Python audit hook拒绝旧目录内的写open及rename/remove/mkdir等操作，写探针确认在触盘前抛出PermissionError。`-B`及dont_write_bytecode防止pycache。

最后一轮完整测试前后，旧项目41,395个文件的路径集合、大小及mtime_ns一致；11份原始源/配置的SHA256全部匹配。未对全部大型模型逐字节重算哈希：全树检查是元数据核验，结合写拦截与受控执行支持本次未修改旧资产的结论，不冒充全树内容哈希证明。

## 尚无法建立可靠oracle / 验证边界

1. **完整论文PCPO**：edge_distance量纲/计算、负裕量延拓、策略相关期望估计器、intrinsic精确公式及KL冲突未闭合。现有测试验证历史计算与明确数学性质，不能提供论文一致PCPO的唯一expected。
2. **历史实验结果**：当前旧源码没有与发表表格建立可信版本/权重/配置链；无论文原始rollout输入。当前合成fixtures不能被称为历史实验参考数据。
3. **真实环境等价**：本轮保留B环境奖励；未运行CARLA/真实HJR。未来legacy运行必须标为迁移版本，不能与含规则惩罚的O实验直接等同。
4. **包/设备/资产集成**：AST加载隔离了package imports和CUDA设备工具；registry只做静态键检查。未验证真实CLI、CPU/GPU切换、checkpoint存取、buffer裁切/留样、断点续训以及多轮训练一致性。这些不是本次Baseline计算回归失败，而是未测试范围。
5. **新实现等价**：S2/S3尚未开始，没有新生产策略可比。本轮建立的是冻结reference及数学基准；之后须加入新旧对比，不能把当前通过结果当作迁移已经完成。

## 停点

S1已完成并暂停。等待用户审核本报告，未经明确批准不进入S2、不创建生产boundary_objectives或新策略配置。

## 用例名称索引

### test_boundary_objectives.py

- `test_paper_band_hand_values`
- `test_legacy_band_and_combined_hand_values`
- `test_constraint_uses_distance_and_unsafe_constant`
- `test_extended_barrier_value_and_derivative`
- `test_intrinsic_absolute_advantage_and_safe_gate`
- `test_detached_barrier_changes_loss_not_actor_gradient`
- `test_real_legacy_train_barrier_is_gradient_disconnected`
- `test_real_legacy_train_intrinsic_changes_actor_gradient`
- `test_sample_kl_direction_and_live_gradient`
- `test_actual_train_schedule_boundaries`
- `test_snapshot_hashes`
- `test_old_tree_write_guard`

### test_boundary_rollout.py

- `test_three_historical_train_bodies_match_frozen_outputs`
- `test_repeated_reference_is_deterministic`
- `test_band_through_gae_switch_and_actor_all_four_transitions`
- `test_unsafe_step_reward_propagates_to_previous_safe_step`
- `test_normalization_can_couple_trajectories_without_gae_crossing`
- `test_actual_actor_parameter_gradient_and_clipping`

### test_fppo_baseline_regression.py

- `test_reward_gae_termination_and_truncation`
- `test_feasibility_gae_distance_crossing`
- `test_switch_all_four_cases_including_zero`
- `test_deterministic_action_matches_frozen_baseline`
- `test_existing_registry_keys_remain_available`
- `test_current_train_matches_frozen_golden`
- `test_current_train_matches_frozen_body`

文档位置说明：仓库现有.gitignore忽略整个docs目录，故简短算法说明放在根目录ALGORITHM_MIGRATION.md，避免说明文档在后续版本管理中被遗漏；未修改.gitignore。
