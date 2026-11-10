# FREA 核心算法迁移计划（收敛版，待审核）

更新：2026-11-02。本文替代上一版实施范围；此前源码索引保留在 [notes.md](notes.md)。S1–S4均已获阶段授权并完成限定验收，现暂停。最新证据与限制见 [s4_report.md](s4_report.md)。

## 1. 目标与三个对象

以当前 FREA 为基础，规范迁移小论文相关 Band、PCPO、Band+PCPO 的算法模块、命名和配置，先建立可核验的算法基础。本轮不承担完整论文数值复现。

| 对象 | 定义 | 本轮处理 |
|---|---|---|
| B：当前 Baseline | `D:/work/cug/paper/FREA` 的 FPPOAdv/PPO、环境、buffer、HJR、原配置 | 原路径保留，作为回归基准，不为统一架构重写 |
| O：旧项目实际实现 | `D:/work/cug/paper/FREA-main/FREA-main` 中早期 Band/PCPO 三个类 | 固定输入计算等价迁移；明确标记 `legacy`，不声称是论文精确实现或发表实验版本 |
| P：论文公式对应算法 | 所给 PDF 式 (3)–(8) 和 IV-A 实现描述 | 可确定部分独立实现/测试；冲突或缺定义部分仅提供候选，不混入 legacy |

旧项目 v2 是 O 内的后续修正版本，只作为对照证据，不作为 P 的替代定义。本轮不导入 v2 成本 critic、指标系统或训练工程。

**已确认的总交付定位：历史算法迁移 + 论文 Band 核心公式实现。** 不宣称完整实现论文 PCPO，不宣称复现历史实验。

**交付范围：** 保留 B；增加三个 legacy 策略；增加可独立验证的论文 Band 核心模式。论文 PCPO 在定义闭合之前不提供名为“论文一致”的可运行实现。S4有限验证已完成，后续完整实验与独立修正需另行批准。

## 2. 最小结构与文件改动

不建新注册框架、通用插件系统或多层策略基类。使用现有 registry、PPO 网络、FPPOAdv 方法和扁平 YAML。

### 必须新增/修改

| 文件（相对当前 FREA） | 具体改动 |
|---|---|
| 新增 `frea/scenario/scenario_policy/rl/boundary_objectives.py` | 一个小型纯 tensor 模块：历史/论文 Band 函数、显式课程参数求值、entry/stay/potential、历史 g/barrier/intrinsic/采样 KL。函数名称带语义，不引入通用 Objective 抽象 |
| 新增 `frea/scenario/scenario_policy/rl/fppo_boundary.py` | `FPPOBoundary(FPPOAdv)` 仅覆盖新策略 train；三个薄子类区分 Band/PCPO/组合。继承 Vh 查询、可行性 GAE、action、网络、优化器、save/load；不修改 FPPOAdv 的原 train |
| 修改 `frea/scenario/__init__.py` | 仅增加 `fppo_adv_band_legacy`、`fppo_adv_pcpo_legacy`、`fppo_adv_pcpo_band_legacy` 三个注册项；论文 Band 候选另用 `fppo_adv_band_paper_core` 明确标记 |
| 新增 `frea/scenario/config/fppo_adv_{band,pcpo,pcpo_band}_legacy_{train,eval}.yaml` | 展开为六个完整文件，显式列出实际参数与课程；使用独立 model_path。Baseline 直接使用已有 fppo_adv_train/eval.yaml |
| 新增 `frea/scenario/config/fppo_adv_band_paper_core_{train,eval}.yaml` | 两个论文核心候选配置，调用相同 Band 策略类的明确模式；只实现式 (4)(5)，辅助项关闭并在文件头声明不代表 IV-A 全部实现/历史实验 |
| 新增 `tests/test_boundary_objectives.py` | 手算 reward、课程、barrier/intrinsic、梯度性质；不需要 CARLA |
| 新增 `tests/test_boundary_rollout.py` | 同 batch、权重、索引、优化器状态的新旧差分与一次更新比较 |
| 新增 `tests/test_fppo_baseline_regression.py` | B 的动作、GAE、优势切换、训练更新和配置/注册兼容 |
| 新增 `tests/fixtures/boundary/` | 最少量合成 rollout、初始权重/期望值和来源说明；不复制旧仓库或实验数据集 |

Baseline 独立配置直接复用已有文件，不为它新增包装策略。论文 Band 注册项可指向同一薄类，但必须从配置读取并核对唯一策略名，避免 class.name、model_path、checkpoint 文件名错配。只有少数固定键/模式检查，不另建配置框架。

### 条件修改：出现证据后再做

- `scripts/run.py`：已有入口显式传 agent/scenario 参数可用时不改；若核心冒烟被既存参数类型问题阻塞，只修对应 argparse 类型，补默认/显式传参回归。保留 `eval`，不移入 `eval_0`、复杂 dry-run 或新 CLI。
- `frea/util/torch_util.py`：只有测试/运行证明显式 CPU 被忽略并阻塞必要验证时才独立修复，附设备回归；不能顺带改变随机性或其他设备逻辑。
- 其他基础文件若发现必须修改，先给出阻塞证据和最小补丁范围，不能把本表解释为广泛重构授权。

### 本轮不改，后续再议

PPO/FPPOAdv 源码、net、HJR 学习目标/观测维度、Runner、buffer 留样规则、环境 reward、CBV 选择、TM 端口、checkpoint 通用格式、logger、原评价与绘图都保持现状。

Manifest、全实验矩阵、复杂 CLI、自动续训改造、评价 v2.1、规则奖励/pro 变体、nuScenes、成本 critic、解析 KL/early-stop、完整三种子复现均移出核心交付。无删除文件任务。后续论文 PCPO 如获批准，再决定是否需要独立 `pcpo_objectives.py`；本轮不预建空模块。

## 3. 算法迁移合同：可等价与候选分开

| 机制 | 等价迁移内容 | 论文差异/候选 |
|---|---|---|
| FPPOAdv | 复用 B 当前/下一状态同时安全时取 reward advantage，否则取 feasibility advantage；沿用 GAE 与标准化顺序 | 对应式 (3)，是继承机制 |
| Band 核 | O 带内 `wb*(1+v/eps)`；过安全/不可行侧分别用归一化、截断二次惩罚；v=next_Vh | P 式 (4) 带内中心三角峰、两端零、带外线性；独立 `paper_center_linear` |
| Band 辅助 | O 从 `Vh(s)<-eps` 进入带时奖励（可重复）；每个带内 next step 给 stay；势函数差分照旧，无额外 terminal 修正 | P IV-A 提及 entry/stay 未给公式/参数；potential 未明确；不能把 O 或 v2 上限机制认定为 P |
| Band 课程 | O Band-only 与组合不同的显式 schedule，保留 phase 边界行为 | P 固定 epsilon=.5，动态带宽在未来工作中出现；legacy schedule 不用于 paper_core |
| PCPO | O 的 g、延拓 barrier 数值与负号、intrinsic、采样 KL、梯度路径全部保留 | P 缺失边界距离/不可行域处理/策略梯度估计器；不能仅改名字称符合 P |
| 组合 | 先 shaping reward、计算 GAE/target、分别标准化、safe-to-safe 加 intrinsic、PPO+旧 loss 附加项 | 复用组件但采用 O 组合自身 schedule，不能套 Band-only schedule 后称等价 |

**等价范围仅是给定输入的算法计算。** O 环境另加规则惩罚，当前 B 没有；保留 B 环境意味着完整仿真训练不自动与 O 等价。固定 rollout 时将旧 reward 原样作为输入验证算法，CARLA 时标记“B 环境 + 迁移策略”。同理不迁移 O 的 eval_0、指标修正、seed 解析和 buffer 改动。

继承/提取公共逻辑前，先核对三旧类与 B 的运算顺序、张量形状、std 的 unbiased、随机采样次数、clip/梯度裁剪。保留实际差异，不因代码看起来重复就归并。若测试发现统一 train 造成分支行为偏差，允许局部显式分支，不扩展成更复杂框架。

## 4. PCPO 三方核对与梯度解释

详细来源与推导见 [pcpo_analysis.md](pcpo_analysis.md)。本节给迁移决策结论。

| 项目 | O 早期 | P 论文 | O v2 |
|---|---|---|---|
| 约束 | `g=d_min-d-0.01`；当前 Vh>0 时替为 -0.1；按 g<=0 满足理解 | `m=min(edge_dist,d-d_min)`，m>=0 安全 | `g=归一化折扣不可行成本代理-budget`，g<=0 满足 |
| barrier | g<=-1/tau² 用 -log(-g)/tau，否则线性延拓；loss **减** eta*B | -beta*log(m+delta)，loss **加** eta_c*E[phi]；IV-A 又称延拓但未定义 | 同类延拓；loss **加** weight*B(g_theta) |
| actor 梯度 | barrier 为常数，梯度0；intrinsic 通过 PPO ratio 影响更新；sample KL 有梯度 | 必须明确随策略变化的期望/代理；文中未给采样估计器 | 全 rollout 的 live ratio 使约束代理依赖 actor，cost advantage 固定 |
| KL | old 动作样本上 mean(log pi_old-log pi_theta)，估计 old||new，系数 .5*delta | KL(pi_theta||pi_old)，反向 | 解析 Gaussian old||new，另加 early-stop |
| intrinsic | safe-to-safe 的 reward advantage 加 eta*sigmoid(alpha*(delta+g))*tanh(beta*abs(A_feas)/(clamp(-g,eps)+eps)) | 第 IV-A 提及但精确表达缺失 | 真实 cost advantage 的改善方向筛选，默认关闭 |

不能把旧 PCPO 简化成“没有作用”：虽然 barrier 项没有策略梯度，intrinsic 与 KL 均改变优化；PPO clipping 也会影响 intrinsic 的实际梯度贡献。旧 barrier 的负号不因本轮看到问题就改正，否则不再等价。

不能只删 detach：g 在 no_grad 中由已采样状态/距离算出，且固定 batch 没有策略→下一状态的可微路径；即使让 g.requires_grad=True，actor 仍与它断开。

不能用成本 critic 宣称完成 P：v2 改了受约束量、预算单位、优势来源、KL 方向和内在奖励，属于独立修正方法。论文 PCPO 的候选包括几何罚项的策略梯度估计，或 v2 的期望成本预算；二者须明确方法差异，不默认实装。

## 5. 配置：保留计算，但取消隐式覆盖

沿用扁平 YAML。每个 legacy 配置保存实际默认值和课程，测试锁定“原文件+代码默认+train 覆盖”最终效果。新函数 `resolve_band_parameters(config, episode)` 返回本轮局部有效值，不回写 config 或永久修改 self.band_*；日志用已有 writer 记录实际值，不新增 Manifest。

| 类别 | 配置合同 |
|---|---|
| 身份 | policy_type、唯一策略 name、独立 model_path；legacy 与 paper_core 名称/目录不能混用 |
| Band 固定项 | band_mode、band_eps、band_w/far_w/inf_w、far_scale/inf_scale、惩罚 clip 上限、entry/stay/potential 开关及系数 |
| 课程 | band_schedule=none/legacy_band/legacy_combined；max_epochs、warmup_ratio、phase 内所有端点系数显式列出。小型专用求值函数，不做通用调度器 |
| PCPO | pcpo_mode=legacy；tau/eta/delta/alpha/beta/数值eps；g 的距离偏移0.01、不可行替代值-0.1；barrier/intrinsic/KL 开关与独立权重，历史配置赋原有效值 |
| KL | legacy_sample_old_new；历史 kl_weight=.5*.01=.005。delta 仍作为原门控偏移，不再隐式兼任新权重；历史 profile 验证转换值一致 |
| 训练基础 | gamma=.98、lambda=.98、std 默认语义、PPO clip=.2、entropy=.01、batch=256、repeat=4、lr=3e-4，均保持原算法行为 |

旧 Band-only schedule 需忠实保留的例子：warmup 前 eps=1.0，wb 从1.2升至1.5；进入下一阶段时 wb 回到1.2，是实际不连续切换，不能“平滑修复”。后期 eps 1.0→0.8；far_scale=.5*eps；组合 schedule 不改变 YAML eps、却覆盖权重。两个 profile 分别表达，不把相同字段名当相同运行参数。

切换为 constant、关闭辅助项、改变 KL/barrier 系数均是可配置实验，**只有完整历史 profile** 具有等价迁移验收；其余组合标记为变体。paper_core 配置固定 eps=.5，Band 核式 (4)，无课程/辅助/PCPO；权重建议 (1,.5,2) 来自论文表 V，说明为公式候选参数，不声称是发表主实验的已证实参数。

## 6. 实施阶段：测试先行，再接训练

S1–S4阶段工作已完成；后续完整训练、论文数值复现及新算法修正不自动启动。

| 阶段 | 具体文件/工作 | 验收标准 |
|---|---|---|
| S1 建立基准与测试 oracle | 新增 tests 三文件的初始用例与 fixtures；只读提取 O 三类计算、B FPPOAdv；必要时测试进程隔离依赖 | 手算 Band/GAE/PCPO；冻结输入、参数、优化器与小批次索引；B 与 O reference 可重复执行。未建可靠 oracle 不进入 S2 |
| S2 迁移纯函数与配置值 | 新增 boundary_objectives.py；准备六个 legacy YAML 和 paper_core 两个 YAML；补参数解析测试 | legacy g/barrier/intrinsic/shaping 与 reference 相符；schedule 起点、warm边界前后、终点相符；config 调用前后不变；paper reward 的独立公式测试通过 |
| S3 接入三策略 | 新增 fppo_boundary.py，registry 仅增键；完成固定 rollout 对比 | 分项 reward、两种 GAE、critic target、混合优势、ratio、loss、actor/critic 梯度、一次更新参数一致；两个机制关闭时与 B 固定 rollout 一致；原配置/注册与checkpoint存取回归通过 |
| S4 小规模运行验证 | 不预定修改 Runner/environment；必要时仅做第2节条件补丁；测试各配置的初始化、已有 save/load、一次合成更新，然后 CARLA 冒烟 | 先通过全部 CPU/受控设备测试；Baseline/Band/PCPO/组合独立运行；独立模型目录无误加载；Town02/Expert 短训练→保存→评价，条件具备再Town05/PlanT；无新增 NaN/维度错/调用错 |
| 后续独立任务 | 论文 PCPO 补定义、算法修正与消融、指标迁移、完整论文复现 | 单独方案/授权，不是当前核心迁移退出条件 |

S4 CARLA 使用已有参数显式指定 config/seed/设备等；短程运行采用临时 smoke 配置或现有 train_episode 设置的独立副本，不为 smoke 新造运行系统。若既存 save_freq/续训逻辑影响极短运行，先设计能触发保存的测试轮次；仍不能验证时报告阻塞，不扩大修改范围。

## 7. 具体测试与等价边界

1. **纯函数先行**：paper Band 取 eps=.5、(wb,wc,wi)=(1,.5,2)，输入 [-1,-.5,-.25,0,.25]，输出 [-.25,0,1,0,-.5]；legacy 用其实际 scale、clip、schedule 分别手算。safe 包含零；验证 next_Vh 而非 current_Vh。
2. **历史 PCPO 的正确验收是保留现状**：只改变 detached barrier 系数，loss 数值变化，actor 梯度不变；intrinsic、KL 改变时，在非退化测试样本上 actor 梯度变化。无梯度不是测试漏检，而是明确记录的历史行为。将来修正分支才要求有效、正确方向的约束梯度。
3. **固定 rollout**：从 buffer.get 契约构造输入，涵盖四种可行性转移、真终止/截断、两条轨迹、进入/退出目标带；用相同初始网络与旧 logprob、相同采样索引、同 std 约定、同 gradient clipping 和 optimizer state。以三种旧 train 实际调用顺序生成参考，不能只对比纯函数。
4. **Band Actor 路径专项**：分别覆盖 SS、SU、US、UU；对比分项 reward→原始 GAE→标准化→优势切换→逐样本 log-ratio 梯度→真实 Actor 参数梯度。验证非 SS 本步 reward 优势被屏蔽，但 GAE 向前传播及批次标准化可间接影响 SS；增加 PPO clip 饱和样本，避免把优势变化直接等同参数变化。
5. **分层比较**：先逐项中间量，再 loss、梯度、actor/critic 更新；CPU float32 初始容差 atol=1e-6、rtol=1e-5，误差需定位不能直接放宽。固定 reward 的等价不证明环境等价；固定 rollout 也不证明论文表格复现。
6. **Baseline 回归**：原 FPPOAdv 保持原类；已有 standard/ppo/fppo_rs/fppo_adv 注册不变；原显式 CLI/config 仍可用；动作、GAE、混合优势、一次更新一致；HJR 不参与 actor backward。仅新增项关闭后“看起来像 B”不够，必须做实际差分。
7. **形状与旧限制**：保持 batch 1D/观测 flatten 的实际契约；测试不同合法长度与 std 行为。N=1/不足一次更新等旧路径不支持的情况记录为限制，不顺便套用 v2 unbiased=False/max(1,updates)。短轨迹留样、最后buffer刷新、跨轮checkpoint RNG恢复留到后续。
8. **oracle 独立性**：测试期直接使用已哈希的旧源码或必要的带来源参考摘录，与新实现独立；旧项目不写 pycache/log/checkpoint。避免新函数同时生成 expected。CPU/CARLA 缺依赖用局部测试隔离，不能悄悄替换算法。

## 8. 真正需要决定的事项与可以自行解决的事项

### 范围已确认，后续独立决定

- 已确认：历史算法迁移 + 论文 Band core；旧策略在当前 Baseline 环境运行时统一称为“迁移版本”，不与旧环境实验结果直接等同。
- 论文 PCPO 的完整实现不是本次完成声明；若后续要求实现，须先补齐几何裕量、延拓、梯度估计器和 KL 合同。
- S1–S4均已获阶段授权；S4完成后暂停，等待用户决定后续工作。

### 可进一步分析/测试解决，无需用户决策

- 三个旧策略的准确默认值、课程、覆盖时点、内在奖励计算次序、barrier/KL 梯度：读取源码、固定输入和 autograd 对比解决。
- 显式 schedule 怎样保留旧行为、命名/目录如何避免串模型、FPPOAdv哪些方法能继承：由实现与回归测试确定。
- std、dtype/device、随机小批次、loss reduction、组合与单模块的实际差异：由差分测试确定，不凭变量名猜测。
- CLI 是否必须修、旧参数能否正常进入训练：到 S4 通过最小验证决定，不预先扩范围。

### 不阻塞本轮、以后再确认

原论文实验版本/三种子日志/HJR hash、完整实验预算、历史指标或 corrected 指标、成本预算和 v2 消融等，属于历史数值复现或独立修正任务。本轮只标记证据缺口，不以这些材料缺失阻塞可确定的算法迁移。

## 9. 交付与停点

核心交付是少量算法代码、明确的配置 profile、纯函数/rollout/Baseline 三层测试及一次有限运行验证；全部变更说明要区分“等价迁移”“公式候选”“既存限制”。不把算法修正夹在命名清理里，不将 O 当前状态认定为论文发表版本。

S4完成后停在限定训练/评价和报告阶段。算法语义简要说明见 `ALGORITHM_MIGRATION.md`，各阶段实测结果见 `plan/s1_report.md` 至 `plan/s4_report.md`。
