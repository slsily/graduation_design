# 最终代码审查：FREA 算法迁移至 S4

日期：2026-11-02。基准提交：`aaeb0601cc4d189dd5547f68d8d22e2070de9e1c`（当前 HEAD，迁移开始前的工作区基线）。本报告覆盖 S1–S4 全部已跟踪修改与未跟踪新增文件，未以“git diff 为空”漏掉新增代码。

**审查结论：建议将当前版本保留为后续算法开发的基础快照；暂不建议直接作为无人值守正式科研实验与论文结果产出的发布版本。** 没有发现需要在本轮重写算法的证据，但模型加载保护、配置身份、失败退出、可复现环境和使用文档仍有正式实验阻塞项。

本阶段只新增本报告。没有修复代码或修改配置、既有模型与实验数据，没有启动 CARLA、训练或重新生成 golden。用户单独批准了临时测试文件；复跑只允许临时 checkpoint 和随即删除的 Numba 写权限探针。

## 1. 证据分级与审查方法

- **V：本轮重新验证**：Git 清单、文件/资产哈希、配置对比、52 项测试、禁止读取 smoke 证据后的测试、已有 S4 产物对应关系。
- **H：已有运行证据复核**：S1–S4 日志、JSON、checkpoint、records、TensorBoard 核验摘要。本轮重新核对文件哈希与记录，但没有重跑真实模拟器。
- **S：静态判断**：加载器和 CLI 错误分支、环境/README 差异、配置覆盖语义、移植性、服务生命周期风险。未将这些分支全部动态触发。

参考：`plan/s1_report.md` 至 `plan/s4_report.md`、`plan/pcpo_analysis.md`、`tests/fixtures/boundary/provenance.json`、`ALGORITHM_MIGRATION.md`。报告中的风险分级：P1=正式实验前必须阻断或控制；P2=明确条件下必须处理；P3=整理建议。没有认定 P0 问题。

## 2. Git 变更范围与授权核查

审查开始时共 **99 个变更文件：3 个已跟踪文件修改、96 个新增未跟踪文件，无当前项目删除文件**。迁移尚无新的提交，HEAD 仍是基线提交；本报告会成为第 100 个变更文件。

| 分类 | 数量 | 内容与授权依据 |
|---|---:|---|
| 算法/注册 | 3 | 两个新增算法模块，现有 registry 增加四项；S2/S3 范围 |
| 正式策略配置 | 8 | 四种迁移目标的 train/eval YAML；Baseline 原配置复用，S2/S3 范围 |
| 测试/fixtures | 24 | 六个测试文件、辅助/捕获脚本、冻结源码和固定输入输出；S1–S4 范围 |
| 工具 | 2 | `tools/run_s4_smoke.py` 与 `plan/s4/suite_executor.py`，用于有限运行验证 |
| 文档/证据 | 60 | 算法说明、阶段计划/报告、哈希、运行摘要和 smoke 配置副本 |
| 入口/忽略规则 | 2 | 三个 argparse 声明修正、S4 产物目录忽略 |

三份已跟踪文件的实际 diff：

1. `frea/scenario/__init__.py`：8 行新增，导入并注册四个薄策略类，原五个键与类保持。
2. `scripts/run.py`：3 行替换，agent/scenario 配置默认列表与 nargs 修正，HJR 参数恢复单路径语义；不增加复杂 CLI。
3. `.gitignore`：3 行新增，忽略 `/log/s4_smoke/`。

**V/S：未发现超出阶段目的的大规模修改。** S4 的入口修复有具体运行阻塞依据；缓存、记录和服务清理在测试包装器内完成，没有移入生产环境/奖励。两个 smoke 工具是有限验收辅助，不是先前降优先级的完整研究实验矩阵。文档与证据文件偏多，后续可以归档，但不是未经授权的算法扩展。完整逐文件清单在附录 A。

### 旧项目完整性

旧项目 `D:/work/cug/paper/FREA-main/FREA-main` 当前有 41,395 个文件。本轮重新验证的 11 份 S1 参考源码/配置与冻结快照 SHA256 全部一致；S4 借用的 4 份 HJR/PlanT 资产原文件与副本 SHA256 也一致。S2/S3 的历史元数据对照记录显示其当时路径集合、大小和 mtime 未变化。

**没有发现本次迁移写入旧项目的证据；已固定的源码/资产可确认未变。不能声称拥有旧项目全树的迁移前内容哈希证明。** 旧项目 Git 本身存在多项修改、删除和重命名，属于待分析旧实现的既有状态，不能把其当前 dirty 状态归因于本次迁移，也不能称旧项目 Git 为干净。没有足够原始全树快照把每一项旧 Git 差异重新作时间归属。

## 3. 最终项目目录结构

下列展示完整一级结构及迁移相关展开；原 AV、场景 XML/JSON、图片等未变内容折叠，精确变更文件见附录 A。

```text
FREA/
├── .gitignore
├── README.md / requirements.txt / setup.py / LICENSE  [原文件]
├── ALGORITHM_MIGRATION.md                            [新增]
├── FINAL_REVIEW.md                                   [本轮报告]
├── scripts/run.py                                    [最小参数修复]
├── frea/
│   ├── carla_runner.py                               [原文件]
│   ├── agent/                                       [原 AV 与配置]
│   ├── feasibility/                                 [原 HJR 与配置]
│   ├── gym_carla/                                   [原环境、网络、buffer]
│   ├── scenario/
│   │   ├── __init__.py                               [新增注册]
│   │   ├── scenario_policy/rl/
│   │   │   ├── ppo.py / fppo_adv.py / fppo_rs.py      [原文件]
│   │   │   ├── boundary_objectives.py                [S2]
│   │   │   └── fppo_boundary.py                      [S3]
│   │   ├── config/                                  [原配置 + 八份新 YAML]
│   │   └── scenario_data/、tools/、manager/等          [原目录]
│   └── util/                                        [原工具]
├── tests/
│   ├── test_boundary_objectives.py / test_boundary_rollout.py
│   ├── test_fppo_baseline_regression.py
│   ├── test_boundary_s2.py / test_boundary_s3.py / test_boundary_s4.py
│   ├── s1_support.py / capture_s1_reference.py
│   └── fixtures/boundary/                            [来源、rollout、golden、11 份快照]
├── tools/run_s4_smoke.py                             [新增；其他原工具保留]
├── plan/                                            [计划、证据、S1–S4 报告]
│   └── s4/configs/、运行 JSON、suite_executor.py 等
├── eval_analysis/                                   [原离线评价]
├── log/                                             [原历史输出]
│   └── s4_smoke/                                    [被忽略：复制资产、模型、真实日志]
└── .cache/                                          [被忽略：本机缓存]
```

`.git/`、`.idea/` 等本机/版本控制目录不作为交付源码。先前创建而被忽略的空 docs 目录也不是新文档入口。

## 4. 五种策略配置与算法定位

以下 stem 均位于 `frea/scenario/config/`，分别有 `_train.yaml` / `_eval.yaml`。五组 train/eval 的差异只有 `save_freq`，算法参数保持一致；五个 model_path 互不相同。新增四组使用自己的类 name 和模型文件名。

| 策略/配置 stem | 算法定位 | 实际 Band / PCPO | 评价解释 |
|---|---|---|---|
| `fppo_adv` | 原 Baseline | 原 FPPOAdv 安全转移优势切换，无新 Band/PCPO | 原始参考路径 |
| `fppo_adv_band_legacy` | 历史 Band 计算迁移 | 带内朝 0 增大，带外截断二次惩罚；显式 legacy_band 课程及 entry/stay/potential | 当前 Baseline 环境下的迁移版本 |
| `fppo_adv_pcpo_legacy` | 历史 PCPO 计算迁移 | 距离 proxy、不可行常数、负号/detach barrier、intrinsic、old||new 采样 KL | 不能称完整论文 PCPO |
| `fppo_adv_pcpo_band_legacy` | 历史组合计算迁移 | 同时启用两模块，使用独立 legacy_combined 课程，不套 Band-only 课程 | 不能与旧环境实验直接等同 |
| `fppo_adv_band_paper_core` | 论文 Band 核心式 (4)(5) | 中心三角峰、带外线性罚；eps=.5，权重(1,.5,2)，课程/辅助/PCPO关闭 | 只覆盖明确核心，不覆盖未定义辅助项/论文 PCPO |

**V/S：配置完整足以在当前架构实例化，不等于一份新克隆已具备资产和运行环境。** 新 YAML 中的禁用 PCPO 参数、paper 模式不用的 quadratic scale/clip 字段，以及 eps_ratio 模式不用的 fixed scale 是惰性字段，不会参与当前计算；它们使配置统一但也增加阅读负担，应在说明中标清活跃字段。

课程没有隐式改写：`boundary_objectives.py:23` 从 YAML 的 warm/late 端点求局部值；`fppo_boundary.py:27` 保存配置副本，train 不回写。启用课程时，固定 `band_w` 等被端点曲线有意替代，不是“改固定值即可改变整条课程”。Band-only 在 warmup 交界的 wb 跳变是保留旧行为，已测试；不是平滑错误修正。

## 5. 算法实现审查

### Baseline 保留（V）

原 `ppo.py`、`fppo_adv.py`、网络、HJR、buffer、环境 reward 文件与 Git 基线保持一致；原 FPPOAdv 注册仍直接指向原类。七项 Baseline 回归通过。新共享 train 在关闭新增机制后与原计算的两次更新一致；不据此推断所有随机长程轨迹完全相同。

### 三个 legacy（V/H/S）

固定真实类引用、相同初始参数/输入和小批次索引下：奖励、两种 GAE、critic target、混合优势、ratio、loss、裁剪前后梯度、参数和 Adam 状态，在轮次 1/799/800/1400 的两次更新对照通过，默认一步还对照 S1 golden。课程边界/末期和辅助项另有纯函数测试。比较容差保持 atol=1e-6、rtol=1e-5；已知 float64 不可行常数构造与旧 float32 常数存在微小差别，报告已明确，不声称逐位一致。

参考是冻结的旧项目源码，不是已证实与发表实验一一对应的版本。旧环境规则奖励未迁移，当前结果始终是“当前 Baseline 环境 + 历史计算策略迁移”。完整长期训练、随机状态续训和旧实验数值等价没有得到证明。

### paper Band core（V/S）

`boundary_objectives.py:80` 对 next_Vh 实现式(4)：带内 wb*(1-|v+eps/2|/(eps/2))，过安全侧 -wc*(|v|-eps)，不可行侧 -wi*v；中心峰值、两端零、带外线性正确。`fppo_boundary.py:52` 后将分项加入 base reward，再在第 63–64 行计算 GAE/critic target，对应式(5)。独立标量 oracle 和真实新策略测试通过。

Actor 仍使用 FPPOAdv 的当前/下一都安全切换；非 SS 本步屏蔽奖励优势，但 GAE 与批次标准化可间接影响其他 SS 样本，相关四类转移/梯度测试通过。不能将“带外奖励没有进入本步优势”解释成“完全无训练影响”。

### 历史 PCPO 限制的披露（V/S）

距离 g、Vh>0 时常数 -0.1、barrier 负号且 detach、intrinsic 使用可行性优势绝对值、KL 方向 old||new 全部按历史保留。barrier 本身不更新 Actor，intrinsic 和采样 KL 会影响更新；已有隔离测试支持这一点。模块 docstring、类名 legacy、配置说明、算法说明和专项报告都没有将它包装成论文一致实现。**无需为保留历史身份而在本次审查擅改该算法。** 若后续要求论文 PCPO，须新方案、新名称和独立验证。

## 6. 测试复现、独立性与 S4 证据

### 本轮复跑（V）

给出的环境和命令在当前机器可复现：

```powershell
$env:NUMBA_CACHE_DIR = "$PWD/.cache/numba"
& D:\work\python\Miniconda\conda\envs\frea\python.exe -B -m unittest discover -s tests -v
```

本轮用同一 unittest discover 流程加只读审计保护执行，**52/52 通过，0失败、0错误、0跳过**；标准测试输出记录运行约 8.1 秒。242 个受保护文本文件复核无哈希变化，Numba 临时探针未遗留。只有用户允许的临时 checkpoint 创建/删除。

进一步禁止读取 `log/s4_smoke/` 和 `plan/s4/` 后仍 52/52 通过，证明测试不需要历史 smoke 模型、日志或摘要。禁止读取旧项目全部内容时先出现 1 项导入错误：本机 editable 安装的 pkg_resources 读取旧项目 egg-info。只放行 `frea.egg-info/PKG-INFO` 与 `entry_points.txt` 元数据读取、继续禁止旧算法/数据和所有 smoke 读取后，52/52 再次通过（约 8.4 秒）。这是环境安装路径依赖，不是用 smoke expected 冒充测试。

限制：S1 AST 引用、HJR 替身、小网络、CPU 隔离是有意的受控测试；S4 CLI 测试隔离 Runner/视频编码器，不验证录像功能。52 项不是完整 CARLA、设备、异常加载和正式实验矩阵覆盖。未运行构建安装、第三方依赖扫描或新环境认证，不标为这些检查通过。

### S4 对应关系（V/H）

本轮重算并匹配 **12 个 checkpoint、6 份 records、4 份资产原件/副本哈希**；六组训练摘要都有非零 Actor 更新，评价记录均为第3轮，与保存路径/策略名/AV/地图对应。results.pkl 路径存在；原 TensorBoard 摘要六份事件文件无非有限标量。本轮没有重新计算所有分数或重跑模拟器。

| 有界组合 | 训练/评价证据 | 第2轮最大参数变化 |
|---|---|---:|
| Baseline / Town02 / Expert | 3 episodes + checkpoint3 / 1场景 | 0.0002001105 |
| legacy Band / Town02 / Expert | 同上 | 0.0002000595 |
| legacy PCPO / Town02 / Expert | 同上 | 0.0002000947 |
| legacy组合 / Town02 / Expert | 同上 | 0.0002000606 |
| paper core / Town02 / Expert | 同上 | 0.0001997529 |
| legacy组合 / Town05 / PlanT | 同上 | 0.0001996709 |

三轮 smoke 的 buffer32/batch16/repeat1 不等于正式配置；第3轮学习率为0，不应把该轮参数不变记作失败，也不以 smoke 数值排名。两次初始化超时和成功重试分别保留，`suite_results.json` 的 Baseline 首次失败与 `retry_results.json` 的成功须联合解读。训练/评价现场未给每次 load 另记内容哈希，因此本轮确认的是现存文件与路径/轮次链的吻合，不是当时加载瞬间的独立密码学证明。

## 7. 尚存问题与风险等级

| ID/等级 | 位置与问题 | 证据/影响 | 正式实验要求 |
|---|---|---|---|
| R1 / P1 | `ppo.py:229–257` 缺 checkpoint 时重新初始化，Runner eval 未检查 continue_episode | S；可正常产出随机策略评价，smoke 包装器的防护未进正式入口 | 评价缺模型必须失败，验证加载策略/地图/AV/轮次，并覆盖缺失/错配分支 |
| R2 / P1 | `ppo.py:214` 只保存网络/优化器，无目标配置身份；`fppo_boundary.py:25` 只核对类名与policy_type | S；同策略改带宽、课程、权重或开关后仍可能用同目录自动续训/评价；复制改名的同结构模型也可加载 | 配置/权重身份可核验，变体隔离目录，fresh/resume明确；不必为此引入大型Manifest系统 |
| R3 / P1 | `scripts/run.py:91–99` 异常被收集打印，无非零退出；正常结束也没有统一finally释放世界 | S/H；批量任务可能把失败当成功，同步服务状态影响后续；smoke另有捕获和清理，不代表正式CLI已修复 | 运行失败可被调度器识别；完成/异常清理与跨地图/新客户端验证 |
| R4 / P1 | `README.md:59–85` 推荐CARLA0.9.16/Python3.11，requirements含torch2.4.1；实测是0.9.13/Python3.8.20/torch1.13.1 | V/S；不是已认证的同一环境，新研究人员无法照README重现S4；默认模型目录也缺本机smoke资产 | 明确一个支持且复测的环境，补资产安装位置、迁移入口、训练/加载步骤；README链接新说明 |
| R5 / P2 | `tests/s1_support.py:54` current=True 使用provenance绝对原路径；本机editable元数据也指向旧仓库 | V/S；搬家后可能失败，或读旧副本而非新克隆的Baseline | 当前源码相对ROOT定位；保留历史绝对路径只作来源；用干净环境验证无旧安装依赖 |
| R6 / P2 | `torch_util.py:203` CUDA只看GPU可用性，未服从显式CPU；checkpoint加载也未统一map_location | S/H；当前CPU回归靠测试隔离，不能推广到真实CPU CLI/跨设备恢复 | 如果声称CPU支持，先修正并动态验证；否则明确限定GPU运行 |
| R7 / P2 | policy seed同时经args覆盖HJR seed；resume未保存RNG/算法状态，自动找最新轮次扫描所有*torch | S；多种子实验可能更换可行性定义；混目录会选到无对应策略文件后触发R1 | 多种子前固定HJR来源/哈希；限定候选文件；明确续训等价边界 |
| R8 / P2 | 服务初始化两次超时；原buffer轨迹裁切/短样本规则、首轮不训与末轮零LR保留 | H/S；长程及跨地图稳定性尚未认证，训练数据分布受旧规则影响 | 长程前做持续服务/跨地图验证并锁定采样协议；修正须独立变体，不能混入legacy等价声明 |
| R9 / P2 | `.gitignore`只新增S4目录忽略；普通新`log/eval/.../records.pkl`未普遍忽略，且基线已有跟踪的pkl | V/S；S4大权重被正确排除，但未来新评价原始产物仍可误加入Git | 明确源码与研究产物仓库边界；不要因本报告擅删基线已跟踪数据 |
| R10 / P3 | 文档/证据60份，绝对路径、历史PID、一次性suite脚本和重复阶段摘要 | S；增加交付噪声、工具可移植性弱 | 保留必要provenance、失败证据与最终摘要；可将阶段档案归档，PID记录不当配置 |

R1/R3/R6等含继承自基线的问题；本报告不把它们误说成此次迁移新引入的算法缺陷，但它们会影响正式实验可靠性。没有发现三个legacy或paper Band核心在已覆盖合同内的新增数值回归。

### 模型隔离的准确结论

默认五组 model_path、类名、文件名不同，**静态上可避免正常默认路径下直接串策略**；S3仅证明每类各自save/load往返，未证明恶意/人工错配拒绝。`fnmatch('*torch')` 的“最新轮次”扫描未按策略名过滤，目录一旦混放就存在错误候选；文件内也没有policy/config身份验证。因此不能写成“不同策略绝不可能错载”。

## 8. 交付质量与正式实验前门槛

模块划分保持克制：新纯函数文件约11个函数、一个共享train和四个薄类，没有引入cost critic、配置框架或额外模型体系。新train与原FPPOAdv有必要流程重复，以避免侵入基线；旧源码快照用于oracle，不是生产重复策略。未发现 TODO 占位或生产调试分支；smoke日志打印、AST加载和Monkeypatch只在工具/测试边界内。

README未更新为迁移入口，`ALGORITHM_MIGRATION.md`适合了解语义和限制，但缺少一套面向新环境的正式运行教程；fixtures README还保留早期“不调用save/load”的范围描述，而完整S3测试会在临时目录调用存取。应明确该描述只适用于S1参考执行器，避免误读。现有说明足以供熟悉本机环境的人继续开发，不足以独立研究人员直接接手正式实验。

建议正式实验前按以下顺序处理，并在后续获授权时再实施：

1. 解决R1–R3：评价模型必须存在/身份正确，变体与续训明确，异常退出与清理可靠。
2. 解决R4及交付入口：统一经过复测的依赖环境、资产位置、五种配置运行方法和结果标记。
3. 按计划实验范围处理R6–R8：固定HJR，多种子与设备协议，跨地图/持续服务稳定性，采样与续训限制。
4. 修正R5可移植性并在干净安装复跑测试；确定R9研究产物管理规则；确认所有新源码/config/tests实际纳入版本快照。
5. 以legacy标签开展后续实验；如果要宣称完整论文PCPO，先补定义并建立独立修正方案。不得仅因52项通过而换掉legacy数学含义。

**建议状态：算法迁移基础快照可保留；正式实验发布需先完成上述门槛。** 本次未自行修复、删除、提交或启动后续实验，等待用户审核。

## 附录 A：审查前全部 Git 变更逐文件清单

以下由审查时的 Git 清单生成。M=已跟踪修改，A?=新增但尚未git add；这是99份迁移文件，不包含本报告自身。忽略目录里的本机smoke产物不算Git新增。


### CLI and ignore rules (2)

- M `.gitignore`
- M `scripts/run.py`

### Algorithm and registry (3)

- M `frea/scenario/__init__.py`
- A? `frea/scenario/scenario_policy/rl/boundary_objectives.py`
- A? `frea/scenario/scenario_policy/rl/fppo_boundary.py`

### Documentation and evidence (60)

- A? `ALGORITHM_MIGRATION.md`
- A? `plan/migration_plan.md`
- A? `plan/notes.md`
- A? `plan/pcpo_analysis.md`
- A? `plan/s1_report.md`
- A? `plan/s1_test_output.txt`
- A? `plan/s1_test_results.json`
- A? `plan/s2_before.json`
- A? `plan/s2_report.md`
- A? `plan/s2_test_output.txt`
- A? `plan/s2_test_results.json`
- A? `plan/s3_before.json`
- A? `plan/s3_report.md`
- A? `plan/s3_test_output.txt`
- A? `plan/s3_test_results.json`
- A? `plan/s4/asset_final_checks.json`
- A? `plan/s4/assets.json`
- A? `plan/s4/baseline_eval_first_failure.json`
- A? `plan/s4/baseline_eval_first_failure.txt`
- A? `plan/s4/before.json`
- A? `plan/s4/carla_launcher_pid.txt`
- A? `plan/s4/carla_python_launcher_pid.txt`
- A? `plan/s4/cli_help.txt`
- A? `plan/s4/combined_eval_first_failure.txt`
- A? `plan/s4/configs/HJR_smoke.yaml`
- A? `plan/s4/configs/Scenario9_Town02_smoke.json`
- A? `plan/s4/configs/Scenario9_Town05_smoke.json`
- A? `plan/s4/configs/fppo_adv_band_legacy_eval.yaml`
- A? `plan/s4/configs/fppo_adv_band_legacy_train.yaml`
- A? `plan/s4/configs/fppo_adv_band_paper_core_eval.yaml`
- A? `plan/s4/configs/fppo_adv_band_paper_core_train.yaml`
- A? `plan/s4/configs/fppo_adv_eval.yaml`
- A? `plan/s4/configs/fppo_adv_pcpo_band_legacy_Town05_plant_eval.yaml`
- A? `plan/s4/configs/fppo_adv_pcpo_band_legacy_Town05_plant_train.yaml`
- A? `plan/s4/configs/fppo_adv_pcpo_band_legacy_eval.yaml`
- A? `plan/s4/configs/fppo_adv_pcpo_band_legacy_train.yaml`
- A? `plan/s4/configs/fppo_adv_pcpo_legacy_eval.yaml`
- A? `plan/s4/configs/fppo_adv_pcpo_legacy_train.yaml`
- A? `plan/s4/configs/fppo_adv_train.yaml`
- A? `plan/s4/configs/plant_smoke.yaml`
- A? `plan/s4/fppo_adv_band_legacy_eval.json`
- A? `plan/s4/fppo_adv_band_legacy_train.json`
- A? `plan/s4/fppo_adv_band_paper_core_eval.json`
- A? `plan/s4/fppo_adv_band_paper_core_train.json`
- A? `plan/s4/fppo_adv_eval.json`
- A? `plan/s4/fppo_adv_pcpo_band_legacy_Town05_plant_eval.json`
- A? `plan/s4/fppo_adv_pcpo_band_legacy_Town05_plant_train.json`
- A? `plan/s4/fppo_adv_pcpo_band_legacy_eval.json`
- A? `plan/s4/fppo_adv_pcpo_band_legacy_train.json`
- A? `plan/s4/fppo_adv_pcpo_legacy_eval.json`
- A? `plan/s4/fppo_adv_pcpo_legacy_train.json`
- A? `plan/s4/fppo_adv_train.json`
- A? `plan/s4/retry_results.json`
- A? `plan/s4/scalar_checks.json`
- A? `plan/s4/scenario_selection.json`
- A? `plan/s4/suite_results.json`
- A? `plan/s4/summary.json`
- A? `plan/s4/test_output.txt`
- A? `plan/s4_report.md`
- A? `plan/task_plan.md`

### Strategy configs (8)

- A? `frea/scenario/config/fppo_adv_band_legacy_eval.yaml`
- A? `frea/scenario/config/fppo_adv_band_legacy_train.yaml`
- A? `frea/scenario/config/fppo_adv_band_paper_core_eval.yaml`
- A? `frea/scenario/config/fppo_adv_band_paper_core_train.yaml`
- A? `frea/scenario/config/fppo_adv_pcpo_band_legacy_eval.yaml`
- A? `frea/scenario/config/fppo_adv_pcpo_band_legacy_train.yaml`
- A? `frea/scenario/config/fppo_adv_pcpo_legacy_eval.yaml`
- A? `frea/scenario/config/fppo_adv_pcpo_legacy_train.yaml`

### Smoke tools (2)

- A? `plan/s4/suite_executor.py`
- A? `tools/run_s4_smoke.py`

### Tests and frozen fixtures (24)

- A? `tests/capture_s1_reference.py`
- A? `tests/fixtures/boundary/README.md`
- A? `tests/fixtures/boundary/capture_metadata.json`
- A? `tests/fixtures/boundary/golden.json`
- A? `tests/fixtures/boundary/provenance.json`
- A? `tests/fixtures/boundary/rollout.json`
- A? `tests/fixtures/boundary/sources/band.txt`
- A? `tests/fixtures/boundary/sources/band_config.txt`
- A? `tests/fixtures/boundary/sources/base_policy.txt`
- A? `tests/fixtures/boundary/sources/baseline_fppo.txt`
- A? `tests/fixtures/boundary/sources/baseline_ppo.txt`
- A? `tests/fixtures/boundary/sources/combined.txt`
- A? `tests/fixtures/boundary/sources/combined_config.txt`
- A? `tests/fixtures/boundary/sources/legacy_ppo.txt`
- A? `tests/fixtures/boundary/sources/net.txt`
- A? `tests/fixtures/boundary/sources/pcpo.txt`
- A? `tests/fixtures/boundary/sources/pcpo_config.txt`
- A? `tests/s1_support.py`
- A? `tests/test_boundary_objectives.py`
- A? `tests/test_boundary_rollout.py`
- A? `tests/test_boundary_s2.py`
- A? `tests/test_boundary_s3.py`
- A? `tests/test_boundary_s4.py`
- A? `tests/test_fppo_baseline_regression.py`

Total reviewed migration files: 99. This report is additional.
