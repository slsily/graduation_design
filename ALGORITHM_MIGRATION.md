# 算法迁移与使用说明

当前提供 FREA Baseline、论文 Band 核心版、PCPO 可行性代理版和 Band+PCPO 可行性代理版。三个 legacy 策略及其运行配置已移除。历史实验报告和冻结参考仅供审计。

## 策略与配置

从 `frea/scenario/config/` 选择同一行的训练与评价配置。

| 策略 | 训练 YAML | 评价 YAML | 算法定位 |
|---|---|---|---|
| Baseline | `fppo_adv_train.yaml` | `fppo_adv_eval.yaml` | 原 FPPOAdv |
| paper Band core | `fppo_adv_band_paper_core_train.yaml` | `fppo_adv_band_paper_core_eval.yaml` | 论文中心三角奖励与带外线性惩罚，固定带宽 |
| PCPO proxy | `fppo_adv_pcpo_proxy_train.yaml` | `fppo_adv_pcpo_proxy_eval.yaml` | 基于冻结 HJR 和车身净距的可行性代理 |
| Band+PCPO proxy | `fppo_adv_pcpo_band_proxy_train.yaml` | `fppo_adv_pcpo_band_proxy_eval.yaml` | Paper Band core 与 PCPO proxy 组合 |

三个扩展策略通过 [策略注册表](frea/scenario/__init__.py) 接入 [共享训练流程](frea/scenario/scenario_policy/rl/fppo_boundary.py)，每个策略使用独立的 `model_path`。PPO 和 FPPO-RS 仍保留原有配置。

Band 奖励先加入环境奖励，再计算 GAE 和 Critic target。FPPOAdv 仅在 safe-to-safe 转移选用当步奖励优势，其余三类选用可行性优势。Band 奖励仍可经 GAE 和批次标准化间接改变其他样本的 Actor 更新。

PCPO proxy 为实验性可行性代理实现；完整论文式 (6) 的 LFR 几何距离尚未集成。历史 PCPO 差异见 [PCPO 分析](plan/pcpo_analysis.md)。

## 训练与评价

在项目根目录使用已有的 FREA 运行环境，先启动 CARLA，并为配置覆盖的地图准备路线和同 Seed、同阈值的 HJR 权重。示例使用 Expert、Seed 0、默认 rule-based CBV 筛选和本地 CARLA 的 RPC/TM 端口 2000/8000。上述四种策略共用以下命令，切换时将 `$policy` 设置为表中配置文件去掉 `_train.yaml` 或 `_eval.yaml` 的前缀。

```powershell
$policy = 'fppo_adv_band_paper_core'
python -B -m scripts.run --mode train_scenario --agent_cfg expert.yaml --scenario_cfg "${policy}_train.yaml" --feasibility_cfg HJR.yaml --seed 0 --port 2000 --tm_port 8000
python -B -m scripts.run --mode eval --eval_obj cbv --eval_mode analysis --agent_cfg expert.yaml --pretrain_ego expert --scenario_cfg "${policy}_eval.yaml" --feasibility_cfg HJR.yaml --seed 0 --port 2000 --tm_port 8000
```

两条命令按需分别执行。评价前先检查权重，默认配置会处理 Town02 和 Town05。若评价使用与训练不同的 Ego，`--agent_cfg` 选择评价车辆，`--pretrain_ego` 指定训练 CBV 时使用的 Ego。使用 PlanT 时还需准备其模型资产。

## CBV 评价指标

`--mode eval --eval_mode analysis` 在各地图的 `results.pkl` 中附加两个百分比。设 `F` 为有效的（场景、记录帧、受控 CBV）集合，两项均使用 `|F|` 为分母。

- `CbvBand = 100 × count(−eval_band_eps ≤ Vh ≤ 0) / |F|`。带宽来自评价 YAML 的 `eval_band_eps`，省略时为 0.5。训练参数 `band_eps` 和课程不参与该计算。
- `CbvInfea = 100 × count(Vh > 0) / |F|`。同一帧有多辆受控 CBV 时，每辆贡献一个样本。短轨迹照常纳入，车辆再次受控时计入对应帧。未记录或未受控的间隔不补帧。

有 `is_cbv_selected_stage` 字典时以其真值项为准，空字典表示该帧没有受控 CBV。否则按该帧的 `CBVs_id` 回退，这是旧版 v2.1 的代码口径。若有 `cbv_selected_step`，沿用旧 v2.1 每个场景按车辆应用最后记录的选中步，过滤更早帧。当前记录默认没有这些专用阶段字段，因此使用逐帧 `CBVs_id`，无需修改环境记录。

有限的 `ego_vh` 优先。当前日志通常只有 `ego_CBV_obs`，其 3×6 行序为 Ego、目标 CBV、零填充，每行依次为相对 x、y、框长宽、相对 yaw、纵向速度。使用该地图在评价中已经加载并切为 `eval` 的 HJR，在模型设备上关闭梯度批量推理。推理使用 `--feasibility_cfg`、`--seed` 及 HJR 配置的距离阈值确定权重。没有加载权重时不会调用随机初始化的 HJR。无法获得有限 Vh 的候选项计入 `cbv_missing_vh_frames`。无有效帧时，两项为 Python `None`，显示为 `N/A`。

跨策略比较时，每个地图应使用相同的 HJR 配置、Seed 和 checkpoint 文件，并统一 `eval_band_eps`。各地图按其对应冻结 HJR 单独计分。计分器信任记录中已有的有限 Vh，因此外部记录需核对其 HJR 来源。历史结果可用原 `records.pkl`、对应权重和 `get_cbv_rates` 独立重算至新输出位置。

```python
{
    'CbvBand': 2.247191011235955,
    'CbvInfea': 0.5617977528089888,
    'eval_band_eps': 0.5,
    'cbv_valid_frames': 178,
    'cbv_missing_vh_frames': 0,
}
```

以上五项附在原有 AV 计分字段之后，两个率已经是百分数。该示例来自 Town02/Expert 的 legacy PCPO 冒烟记录回放。

## 权重、续训和结果核对

- 训练沿用自动续训。加载到权重时恢复 Actor、Critic 和两个优化器，从下一轮继续。要从头训练，为该次运行选择空的 `model_path`，并让对应的评价配置指向同一个目录。`--output_dir` 控制日志目录。
- 评价按 `model_path/<训练Ego>_<CBV筛选>_seed<Seed>/Scenario9_<Town>/model.<policy_type>.cbv.<轮次>.torch` 查找权重。原加载器扫描目录中的 `*.torch` 选择最大轮次，再按策略名拼出文件名。每个目录只放本次策略的权重，并逐地图核对目录、文件名、轮次和加载日志。
- 缺少 CBV 权重会出现 `No scenario policy ... model found`，之后可能用随机模型继续评价。出现此提示时丢弃该次评价结果。权重内没有配置身份校验，应将实际 YAML 与权重配对保存。原 CLI 还可能打印运行异常后返回零，需检查失败日志及评价产物。
- 正式比较时记录策略、配置、Seed、地图、训练与评价 AV、HJR 和 CBV 权重来源。冒烟权重只有 3 轮训练，留作运行证据。S4 有两次 CARLA 初始化超时，换独立服务后成功，连续重载和长程稳定性仍待验证。

收尾测试、历史运行证据和工具位置见 [迁移完成报告](MIGRATION_CLOSEOUT.md) 与 [归档索引](plan/README.md)。

## PCPO 可行性裕量代理

fppo_adv_pcpo_proxy 和 fppo_adv_pcpo_band_proxy 是独立实验策略。前者只增加 PCPO 代理，后者复用式 (4)(5) 的 Paper Band Core。两者通过冻结 HJR 和车身包围盒净距构造无量纲裕量，包含延拓对数障碍、已观测段成本梯度和正向 KL。论文式 (6) 的 LFR 几何距离仍属于独立对照。参数定义、数据前置条件和跨平台复验入口见 [PCPO 验证说明](tools/pcpo_validation/README.md)。

使用 Expert 训练和评价组合策略的命令如下。仅运行 PCPO 时，将两个配置文件名中的 pcpo_band_proxy 改为 pcpo_proxy。

    python -m scripts.run --mode train_scenario --agent_cfg expert.yaml --scenario_cfg fppo_adv_pcpo_band_proxy_train.yaml --feasibility_cfg HJR.yaml --seed 0
    python -m scripts.run --mode eval --agent_cfg expert.yaml --scenario_cfg fppo_adv_pcpo_band_proxy_eval.yaml --feasibility_cfg HJR.yaml --pretrain_ego expert --seed 0

正式评价前，核对日志实际加载了本策略、地图和 Seed 对应的权重。两个代理策略有各自的模型目录，并沿用 PPO 的 checkpoint 格式与续训规则。上述训练配置使用项目原有的正式训练轮数。限定运行可使用 PCPO 验证说明中的冒烟命令。
