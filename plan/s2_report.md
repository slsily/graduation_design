# S2 完成报告（暂停，未进入 S3）

日期：2026-11-02。定位仍为“历史算法迁移 + 论文 Band 核心公式实现”。本轮只完成独立函数与配置，不宣称完整实现论文 PCPO、历史实验复现或新策略训练接线。

## 完成项

- 新增 `frea/scenario/scenario_policy/rl/boundary_objectives.py`：历史贴边/二次Band、论文中心/线性Band、显式课程求值、entry/stay/potential、历史g/延拓barrier/intrinsic/采样KL及配置开关。
- 新增8份完整扁平YAML：`fppo_adv_band_legacy`、`fppo_adv_pcpo_legacy`、`fppo_adv_pcpo_band_legacy`、`fppo_adv_band_paper_core` 各一份train和eval。原Baseline配置保留。
- 新增 `tests/test_boundary_s2.py`，14项S2测试；不改S1测试和冻结fixtures/golden。
- 更新 `ALGORITHM_MIGRATION.md` 与plan的授权范围、状态。

没有新增 `fppo_boundary.py`，没有修改registry、PPO/FPPOAdv、Runner、buffer、环境奖励、HJR或设备工具。新配置头明确写明等待S3，当前不能直接作为有效的训练入口。

## 测试结果

**39项全部通过，0失败、0错误、0跳过**：S1原25项 + S2新增14项；Baseline原7项全部通过。环境沿用Python 3.8.20 / PyTorch 1.13.1+cu117，实际测试CPU。

完整输出：[s2_test_output.txt](s2_test_output.txt)；机器可读结果：[s2_test_results.json](s2_test_results.json)。

```powershell
& D:\work\python\Miniconda\conda\envs\frea\python.exe -B -m unittest discover -s tests -v
```

| 测试组 | 实际覆盖 |
|---|---|
| 配置4项 | train/eval算法参数一致、4个独立模型目录；课程0/1/799/800/801/1400/2000轮对照旧train；越界轮次clamp；配置字典不变；端点可改；warm边界跳变；非法参数拒绝 |
| Band5项 | float32/float64、1D/列向量/空输入的legacy分段对照；论文奖励独立手算；两个旧策略核心+辅助项总reward及GAE对比；重复entry、无上限stay、保留terminal potential；开关和shape检查 |
| PCPO5项 | 两旧类的g/barrier/intrinsic数值对照；barrier连续性/导数；最终loss负号与detach；KL old||new及独立权重；intrinsic开关及通过FPPOAdv的safe-to-safe门控；shape/非法tau检查 |

Band总reward与GAE比较使用S1冻结旧class的真实train输出，输入、网络与轨迹均同S1；没有重生成golden。新模块通过直接文件加载执行其真实imports/函数，不走CARLA相关包初始化。S3仍需用完整新策略验证loss、梯度与参数更新，本轮未提前创建该策略。

## 保留的历史行为

1. Band-only课程前期eps=1，后期降至0.8；warmup末尾wb接近1.5，进入后期回到1.2。组合课程保持eps=.5并使用自身权重曲线。
2. 课程全部端点在YAML显式列出；`resolve_band_parameters`返回局部参数，不回写配置或策略字段。`band_scale_mode`明确fixed或eps_ratio。历史配置的`band_w`等固定值在启用课程时只是初始/constant-mode值，有效值来自显式端点。
3. entry允许重复从过安全侧进入；stay无累计上限；potential不按terminated清零。辅助项开关可独立关闭，但关闭后属于变体，不再是完整历史profile。
4. PCPO保留距离proxy与不可行常数、barrier的负号及detach、可行性优势绝对值intrinsic、采样old||new KL。权重拆为barrier=.1、intrinsic=.1、KL=.005；delta=.01只作为intrinsic门控偏移，不隐式控制KL权重。
5. 配置版intrinsic仅门控当前状态；测试已经验证“reward advantage加bonus→原FPPOAdv安全转移切换”与旧PCPO结果一致。S3必须沿用这一调用顺序。

## 论文 Band core 的边界

配置使用式(4)的中心三角峰、带外线性罚；eps=.5，(wb,wc,wi)=(1,.5,2)为论文表V候选。关闭课程、entry/stay/potential和PCPO。不宣称包含论文IV-A未明确的辅助项，也不宣称该组参数与发表主实验的实际运行配置已建立来源等价。

## 等价性及验证限制

- 等价在CPU合成rollout与数值容差范围内验证，不承诺跨设备逐位相等。历史不安全替代常数由默认float32张量创建，而新函数使用输入dtype；float64测试容差为atol=1e-8、rtol=1e-6，float32训练合同不变。
- 低层reward函数预期接收resolve过的参数；非法参数校验覆盖配置入口，不新增通用schema框架。PCPO只支持none/legacy，未引入v2成本critic或几何裕量候选。
- 保留当前Baseline环境奖励。后续运行须标为“当前Baseline环境+迁移策略”，不能与旧环境实验直接等同。
- GPU、CLI、CARLA、新策略checkpoint/多轮训练不在S2验收内。

## 文件保护

S2开始前记录当前`frea`源码/配置和S1 fixtures的SHA256，结束逐一核对：**既有文件均未变**。旧项目41,395个文件的路径集合、大小及mtime_ns无变化；测试继续使用旧目录写拦截。旧全树为元数据核验，不冒充大型模型的逐字节哈希证明。

对照摘要及开始前哈希保留于 `s2_before.json`；该文件的旧项目明细在比较完成后压缩为计数与结论，避免保留无必要的数万行清单。S1来源与golden哈希保持原值。

## 停点

S2已完成，等待用户审核。下一阶段S3才接入新策略/注册并开展完整新旧train对比；本轮不自动继续。
