# 算法迁移与使用说明

本次交付为三个历史策略的算法迁移，以及论文 Band 式 (4)(5) 的核心实现。五种策略均沿用当前 FREA Baseline 的环境奖励。使用 legacy 的实验应标记为“当前 Baseline 环境 + legacy 策略”。

## 策略与配置

从 `frea/scenario/config/` 选择同一行的训练与评价配置。

| 策略 | 训练 YAML | 评价 YAML | 算法定位 |
|---|---|---|---|
| Baseline | `fppo_adv_train.yaml` | `fppo_adv_eval.yaml` | 原 FPPOAdv |
| legacy Band | `fppo_adv_band_legacy_train.yaml` | `fppo_adv_band_legacy_eval.yaml` | 旧版边界奖励、辅助奖励及 Band-only 课程 |
| legacy PCPO | `fppo_adv_pcpo_legacy_train.yaml` | `fppo_adv_pcpo_legacy_eval.yaml` | 旧版距离约束、障碍项、内在奖励和采样 KL |
| legacy Band+PCPO | `fppo_adv_pcpo_band_legacy_train.yaml` | `fppo_adv_pcpo_band_legacy_eval.yaml` | 旧版 PCPO 与 Band，使用组合版课程 |
| paper Band core | `fppo_adv_band_paper_core_train.yaml` | `fppo_adv_band_paper_core_eval.yaml` | 论文中心三角奖励与带外线性惩罚，固定带宽 |

四个新增策略通过 [策略注册表](frea/scenario/__init__.py) 接入 [共享训练流程](frea/scenario/scenario_policy/rl/fppo_boundary.py)，独立的 [目标函数与课程计算](frea/scenario/scenario_policy/rl/boundary_objectives.py) 供训练和测试复用。每个策略使用独立的 `model_path`。课程端点以 YAML 的 `*_warm` 和 `*_late` 为准，计算结果写入 TensorBoard 的 `band/effective_*`。配置仅列出该策略所需的目标参数，启用另一种目标时应选用对应配置。

Band 奖励先加入环境奖励，再计算 GAE 和 Critic target。FPPOAdv 仅在 safe-to-safe 转移选用当步奖励优势，其余三类选用可行性优势。Band 奖励仍可经 GAE 和批次标准化间接改变其他样本的 Actor 更新。

历史 PCPO 的约束使用车辆距离代理，当前不可行时使用常数 `-0.1`。负号障碍项经过 `detach`，对 Actor 梯度为零。内在奖励和 `old‖new` 采样 KL 仍影响更新。论文使用几何裕量与 `new‖old` KL，完整论文 PCPO 未实现。[PCPO 分析](plan/pcpo_analysis.md)

## 训练与评价

在项目根目录使用已有的 FREA 运行环境，先启动 CARLA，并为配置覆盖的地图准备路线和同 Seed、同阈值的 HJR 权重。示例使用 Expert、Seed 0、默认 rule-based CBV 筛选和本地 CARLA 的 RPC/TM 端口 2000/8000。五种策略共用以下命令，切换时将 `$policy` 设置为表中配置文件去掉 `_train.yaml` 或 `_eval.yaml` 的前缀。

```powershell
$policy = 'fppo_adv_band_legacy'
python -B -m scripts.run --mode train_scenario --agent_cfg expert.yaml --scenario_cfg "${policy}_train.yaml" --feasibility_cfg HJR.yaml --seed 0 --port 2000 --tm_port 8000
python -B -m scripts.run --mode eval --eval_obj cbv --eval_mode analysis --agent_cfg expert.yaml --pretrain_ego expert --scenario_cfg "${policy}_eval.yaml" --feasibility_cfg HJR.yaml --seed 0 --port 2000 --tm_port 8000
```

两条命令按需分别执行。评价前先检查权重，默认配置会处理 Town02 和 Town05。若评价使用与训练不同的 Ego，`--agent_cfg` 选择评价车辆，`--pretrain_ego` 指定训练 CBV 时使用的 Ego。使用 PlanT 时还需准备其模型资产。

## 权重、续训和结果核对

- 训练沿用自动续训。加载到权重时恢复 Actor、Critic 和两个优化器，从下一轮继续。要从头训练，为该次运行选择空的 `model_path`，并让对应的评价配置指向同一个目录。`--output_dir` 控制日志目录。
- 评价按 `model_path/<训练Ego>_<CBV筛选>_seed<Seed>/Scenario9_<Town>/model.<policy_type>.cbv.<轮次>.torch` 查找权重。原加载器扫描目录中的 `*.torch` 选择最大轮次，再按策略名拼出文件名。每个目录只放本次策略的权重，并逐地图核对目录、文件名、轮次和加载日志。
- 缺少 CBV 权重会出现 `No scenario policy ... model found`，之后可能用随机模型继续评价。出现此提示时丢弃该次评价结果。权重内没有配置身份校验，应将实际 YAML 与权重配对保存。原 CLI 还可能打印运行异常后返回零，需检查失败日志及评价产物。
- 正式比较时记录策略、配置、Seed、地图、训练与评价 AV、HJR 和 CBV 权重来源。冒烟权重只有 3 轮训练，留作运行证据。S4 有两次 CARLA 初始化超时，换独立服务后成功，连续重载和长程稳定性仍待验证。

收尾测试、历史运行证据和工具位置见 [迁移完成报告](MIGRATION_CLOSEOUT.md) 与 [归档索引](plan/README.md)。
