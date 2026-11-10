# S5 实施计划：正式实验前的工程可靠性加固

2026-11-02，待审核。本轮只制定计划；未修改业务代码、配置、模型、旧项目或Git提交。S5定位为加载、退出、清理与可移植性加固，继续保留“历史算法迁移 + 论文Band核心公式实现”的算法身份。

## 1. 固定 S1–S4：快照与提交边界

当前HEAD仍为 `aaeb0601cc4d189dd5547f68d8d22e2070de9e1c`；已跟踪修改仅 `.gitignore`、`frea/scenario/__init__.py`、`scripts/run.py`，算法、配置、测试与报告大部分尚未跟踪。建议**先固定一个可运行的S1–S4源码快照，再做S5补丁**，避免把加固前后结果混为一版。

| 归属 | 建议明确纳入快照的文件 | 处理 |
|---|---|---|
| 正式算法/配置 | `frea/scenario/scenario_policy/rl/{boundary_objectives,fppo_boundary}.py`，registry；八份 `fppo_adv_{band_legacy,pcpo_legacy,pcpo_band_legacy,band_paper_core}_{train,eval}.yaml` | 保持内容，作为S5算法回归基线；原Baseline文件自然随仓库保留 |
| 正式入口/测试 | 当前 `.gitignore`、`scripts/run.py`；`tests/test_boundary_objectives.py`、`test_boundary_rollout.py`、`test_fppo_baseline_regression.py`、`test_boundary_s2.py`、`test_boundary_s3.py`、`test_boundary_s4.py`、`s1_support.py` | 固定52项测试及当前行为，不重新生成expected |
| 必须保留的Oracle/Golden/Provenance | `tests/fixtures/boundary/{README.md,rollout.json,golden.json,provenance.json,capture_metadata.json,sources/*.txt}`；`tests/capture_s1_reference.py` | 11份原始源码/配置快照、来源哈希、独立数学oracle与golden缺一不可；绝对路径仅作历史来源，不再用作当前源码定位 |
| 必须保留的审查/验收证据 | `ALGORITHM_MIGRATION.md`、`FINAL_REVIEW.md`、`plan/{migration_plan,notes,pcpo_analysis,s1_report,s2_report,s3_report,s4_report,task_plan}.md`；S1–S3测试输出/结果、S2/S3前置源码哈希摘要；`plan/s4`中的configs、资产哈希、summary、每次运行JSON、失败日志、suite/retry结果、scalar_checks、测试输出、场景选择、before摘要 | 文本证据保留，不将运行错误从记录中抹除。精确逐文件范围以FINAL_REVIEW附录A为核对表 |
| 阶段工具与低价值记录 | `tools/run_s4_smoke.py`、`plan/s4/suite_executor.py`、`plan/s4/{carla_launcher_pid,carla_python_launcher_pid}.txt`、`cli_help.txt` | 工具保留为阶段档案并标明一次性/本机路径；PID仅历史记录，不作为未来清理依据。暂不移动/删除，避免破坏引用 |
| 运行产物/大资产 | `log/s4_smoke/`、`.cache/`、已忽略模型目录 | 继续保留本机原件但不加入源码Git；发布包另附资产清单/哈希，不强行纳入Git |
| 原有模型/实验数据 | 基线已跟踪的 `log/eval/*.pkl` 等，以及旧项目所有内容 | 不删除、不移走、不改写；新增忽略规则不用于追溯移除这些历史文件 |

**建议提交边界（现在不执行git add/commit/tag）：**

1. 提交A：S1–S4正式算法、八份配置、入口修复、全部测试与必要fixtures、算法说明。保证该提交本身可执行测试。
2. 提交B：阶段报告、FINAL_REVIEW、完整小型文本证据、历史smoke工具；不包含模型/records大文件。A/B连续完成后再建议建立 `migration-s1-s4` 标签，标记的是完整源码+证据状态。
3. S5每个实施阶段单独提交；不要把S5修改折入加固前快照。`plan/S5_PLAN.md`属于S5规划记录。

如用户偏好一个快照提交，可合并A/B；不建议在此时进行目录搬迁或删除。实施P0阶段先核对清单、引用和哈希，提交/标签须用户明确授权。

## 2. 核心设计合同

### R1：Fresh / Resume / Eval

新增一个明确训练加载选项（建议 `--training_mode fresh|resume`，默认fresh），以及单个地图的显式 `--checkpoint_path`。执行模式仍用现有 `--mode train_scenario|train_agent|eval|collect_feasibility_data`，不重命名eval。

| 行为 | Checkpoint要求 | 网络/优化器/轮次 | 输出保护 |
|---|---|---|---|
| Fresh | 不读训练目标checkpoint；若同时给resume文件则报参数冲突 | 使用构造时新模型、空优化器；从原首轮编号1开始 | 目标地图模型目录已有checkpoint时拒绝覆盖，要求改目录；不自动删除 |
| Resume | 必须显式选文件，或显式选择“当前策略精确文件模式下的latest”；找不到/损坏/身份冲突直接失败 | 恢复网络、优化器、已完成轮次；不退回Fresh；总预算不大于已完成轮次时报错 | 在已核验身份的目录继续，保存新轮次 |
| Eval | 默认必须指定文件；若支持latest，必须显式选择并打印最终绝对路径/哈希 | 加载网络用于评价，不依赖恢复优化器；不得初始化随机模型继续 | 模型只读；失败不生成被标记为成功的评价结果 |

Fresh只针对**当前训练目标**，不代表HJR/冻结对手可随机初始化。所有模式使用的HJR、冻结学习策略、PlanT都须加载成功。Expert和DummyPolicy无需checkpoint，不能用“continue_episode必须大于0”粗暴检查所有AV。

训练Baseline仍可从零开始；曾经依赖“找到即自动续训”的旧命令将改为显式resume，这是有意的接口行为变化，须文档和测试覆盖。PPO/FPPOAdv的优势、GAE、loss、更新次数和采样语义均不改变。

主要落点：`frea/util/checkpoint.py`扩展轻量路径/加载收据工具；`scenario/scenario_policy/rl/ppo.py`仅存取行为；`carla_runner.py`仅加载顺序与角色；`scripts/run.py`参数。`agent/rl/ppo.py`与`feasibility/HJ_Reachability.py`只在对应加载角色需要时增加同样的严格结果/路径记录，不改train。PlanT现有原生加载保留，以明确文件成功加载收据标识，而不强迫其采用CBV checkpoint格式。

### R2：轻量 Metadata 与配置指纹

保留原 `policy/value/policy_optim/value_optim` 顶层键，仅新增 `metadata`，新格式schema_version=1。必要字段：

```text
schema_version, algorithm_id, algorithm_contract_version
objective_config, objective_sha256, architecture
map, scenario_id, training_av, policy_seed, completed_episode
hjr: {model_id, checkpoint_sha256, min_dis_threshold, M, state_shape}
training_settings, provenance_status / parent_checkpoint_sha256
```

- 算法标识明确 `fppo_adv`、三个legacy、paper_core；算法contract版本独立于文件schema。HJR身份通过实际文件内容哈希，不依赖绝对路径或文件名冒充身份；无HJR算法明确记null。
- objective白名单包括网络/观测/动作定义、gamma/GAE/PPO关键参数、**启用机制的有效Band/PCPO配置**和课程全部端点，不只保存当前轮有效值。禁用机制的惰性字段不进入目标指纹。哪些键参与指纹应有一个小型、可审查的表，不能散落在多个加载器。
- 指纹使用排序键的规范JSON与SHA256；列表/数字类型统一、拒绝NaN/Inf。排除ROOT_DIR、绝对资产路径、日志目录、save_freq、mode及渲染参数，保证跨目录与train/eval可比较。
- Eval严格比较算法、目标指纹、架构、训练AV、地图、模型seed及HJR；Resume额外比较训练超参数。总训练轮次可明确延长，但不把“改预算”当作逐步等价续训，学习率将按已有总预算公式计算。S5不承诺保存全部模拟器/RNG状态以实现逐位续训。
- 评价AV可以与训练AV不同：`pretrain_ego`指训练AV，当前agent_cfg指受测AV；受测AV不作为禁止跨栈评价的目标指纹字段。地图/训练AV/策略seed不匹配不能靠允许旧格式来绕过。
- Runner先解析/加载该地图的HJR及冻结AV、取得身份，再核验待训练/评价策略；只是加载次序变化，不能改变rollout或优化公式。

**旧格式兼容建议：**

1. 新格式且身份不符/metadata损坏/版本未知：总是失败，兼容开关不得跳过。
2. 无metadata旧格式：默认严格拒绝正式Resume/Eval；显式 `--allow_legacy_checkpoint` + 明确文件路径才可加载。保留原网络/优化器键；不改写旧文件，不宣称已验证其历史算法参数。
3. 兼容加载收据标为 `legacy_unverified`，记录源哈希、用户提供的配置断言与缺失字段；下一次另存的新checkpoint保留未核实父来源，不把补填字段当作历史事实。不能生成“已严格验证”的结果标签。
4. 既有HJR/PlanT作为外部冻结资产，可按已知原生格式+显式路径/哈希加载，不要求它们先重写为CBV metadata格式。旧Baseline模型继续有显式兼容通道。

保存使用同目录临时文件后原子替换；加载先验证候选/metadata再修改模型与优化器，避免失败后留下部分恢复状态。latest仅匹配 `model.<当前策略>.<model_type>.<轮次>.torch`，不扫描任意torch文件。

### R3：失败状态与 CARLA 资源清理

- `scripts/run.py`提供小型main返回码：正常0、运行失败非零、KeyboardInterrupt明确中断状态（建议130）；默认首次失败即停止，不以打印异常代替失败。构造Runner也纳入try/finally。
- runner提前初始化可清理资源句柄；close幂等，允许部分初始化；正常完成、加载失败、运行错误、Ctrl+C均进入finally。cleanup错误不覆盖最初异常；若正常运行后清理失败也返回非零。
- 构造中失败不能留下无法获取的半初始化对象：在类构造内部回收已创建资源，或将有副作用初始化置于可由finally持有的实例阶段；选择最小补丁，不重写Runner框架。
- 只清理本次创建/注册的actor、sensor、writer、renderer等，检查现有VectorWrapper/CarlaDataProvider的清理边界，必要时作小补丁。记录并恢复本任务改变的世界同步/步长等设置，地图切换前释放上一个世界的任务资源；不得把外部新设置盲目覆盖回去。
- 正式CLI只连接外部CARLA服务，不自动启动或结束服务。S4工具只可关闭自己创建并仍可确认归属的Popen进程树；不按进程名、旧PID文本、端口号杀进程。Ctrl+C也清理，强制终止/机器掉电无法保证finally，应文档说明。
- 清理RPC有限超时；至多明确的有限重试并保留原因，不无限重试、不重试后继续假装原任务成功。S5不承诺彻底修复UE4地图重载根因，验收真实连续切图；若仍失败，标为环境阻塞，不通过吞异常绕开。

### R4/R5：真实环境与可移植性

S4证据已验证CARLA0.9.13、Python3.8.20、PyTorch1.13.1+cu117。本轮仅只读查询到同一已有环境的主要安装版本：numpy1.24.4、gym0.23.1、pygame2.3.0、lightning1.6.0rc0、transformers4.38.0、numba0.58.1、distance3d0.8.0、tensorboard2.14.0、PyYAML6.0；**这不是新环境安装成功证明**。实施时导出S4实际环境记录并检查安装来源，尤其预发布包是否可重新取得。

- 建议先把S4实测组合设为“经验证环境”；README现有CARLA0.9.16/Python3.11/torch2.4.1描述为“未验证迁移环境”，不混装两套依赖。升级验证另立任务。
- `setup.py`目前只声明Python>=3.11且packages仅列frea，与实测及完整打包不一致；按批准环境修正声明/包发现/必要配置资产收集，禁止把模型和实验数据打包。新增一个S4环境依赖记录/约束文件，不无依据把当前全环境当可安装锁文件。
- `tests/s1_support.py`当前源码从ROOT+仓库相对路径读取；provenance历史绝对路径原样保留作来源。冻结源码只从fixtures读取，审查hook不再依赖旧目录存在。
- README补五组策略定位、资产配置位置、Fresh/Resume/Eval与旧格式示例、HJR固定方式、退出码、输出目录和支持范围；模型/数据不自动下载到旧项目。
- 新克隆验证分两级：临时干净源码副本（不带.git/旧目录/smoke产物）在现有环境用当前项目正确安装后复跑，排除源码绝对路径；再在独立新环境安装并复跑。第二级若依赖获取受限，只能报告阻塞，不标为通过。禁止修改全局旧editable安装来让测试通过。

## 3. 少量实施阶段与验收

以下全部待批准；每个阶段独立回归并汇报，不自动扩大成完整实验矩阵。

| 阶段 | 修改文件与原因 | 兼容性影响 | 新增测试 / 退出标准 |
|---|---|---|---|
| P0：成果清单冻结 | 文本清单/哈希，核对第一节A/B边界；保留现有fixtures与阶段证据 | 不改源码/模型、不搬目录；不自动提交 | 原52项及当前资产哈希基准保存；Oracle/Golden无变化；没有模型/大产物进入暂存区。提交须另获授权 |
| P1：加载与身份（R1/R2） | util/checkpoint.py；scenario/rl/ppo.py仅I/O；scripts/run.py；carla_runner.py仅加载角色/顺序；HJR及agent PPO仅加载收据；新增tests/test_checkpoint_contract.py | 初始训练仍可用；自动续训变显式resume；旧模型显式兼容，新模型身份冲突硬失败 | Fresh不读旧模型且不覆盖；Resume/Eval缺失/损坏/错名/错图/错AV/错seed/错HJR/错目标失败；精确latest；旧格式显式兼容；旧文件哈希不变；新元数据roundtrip；异目录指纹一致；禁用惰性参数不误拒；架构/活跃参数改变被拒。原算法loss/梯度回归不变 |
| P2：退出与清理（R3） | scripts/run.py、carla_runner.py；env_wrapper.py/provider只在所有权审查证明必要时修改；S4smoke工具移除已由生产实现覆盖的补丁；新增tests/test_run_lifecycle.py | 失败现在产生非零退出；清理更严格，不修改环境reward/留样规则 | 真实子进程断言0/非零/130；构造一半失败、HJR失败、rollout失败、保存失败、Ctrl+C、close重复调用；原始异常不丢；外部服务不被终止；本任务actor/settings释放。先fake客户端，再专用服务下两镇连续验证 |
| P3：可移植交付（R4/R5） | README、ALGORITHM_MIGRATION、setup.py、批准的环境记录/依赖文件、tests/s1_support.py和可移植性测试；.gitignore仅补新实验产物规则 | 修复Python声明/安装入口，历史来源路径保留但不执行；已跟踪数据不删除 | 随机目录的源码副本可安装/导入/52项+新增测试通过；旧目录和smoke读取被拒仍通过；源码包包含子模块/YAML、无模型；真实CLI帮助与五策略配置可读；新环境安装证据单列；受控真实Fresh→Resume→Eval及一次失败退出闭环 |

P1测试不能为了通过而mock掉metadata验证或放宽冲突条件；可mockCARLA以测业务错误分支。P2不能以测试包装器代替正式入口修复。P3临时目录允许测试资产，原有模型和数据维持只读。

## 4. 硬边界与最终完成标准

不修改 `boundary_objectives.py`、FPPOAdv/PPO train数学、GAE/标准化、环境reward、RolloutBuffer采样/留样或HJR学习目标。`fppo_boundary.py`若需传递metadata，只可新增配置读取接口且有算法差分证明；优先把身份工具放在I/O层。Baseline需要适配的仅加载/运行语义，不改它的对照算法。

不新增通用调度器、云实验平台、完整矩阵或大型Manifest。只保留轻量metadata、加载收据、退出状态和必要文档。R6设备语义、R7固定HJR可在加载/README边界解决；不顺带实现随机状态逐位恢复或训练改进。

S5完成必须同时满足：加固前算法数值回归不变；各加载模式有明确且强制执行的合同；旧格式可在有标记条件下继续使用；失败与中断可识别；资源所有权可验证；新目录/新安装验证分级报告；明确哪些环境实际跑通。任何真实CARLA持续故障必须作为未完成项，不以纯函数测试替代。

## 5. 待批准的三个设计选择

1. **训练默认与评价选择**：建议Fresh默认、已有模型目录拒绝覆盖；Resume/Eval必须显式文件或显式latest。接受旧“自动发现即续训”命令需要调整，但保留Baseline从零训练能力。
2. **旧格式兼容**：建议严格为默认，旧CBV模型仅通过明确路径+allow_legacy_checkpoint使用并标记legacy_unverified；新版metadata冲突不可绕过。若希望默认兼容旧Baseline文件，需要明确哪些角色/场景允许，并保留未核实标记，不能默默通过。
3. **环境目标**：建议先交付S4已测的0.9.13/Python3.8/PyTorch1.13组合及可重建记录，把现有现代环境标为未验证；不在S5顺带升级CARLA/PyTorch。若选现代环境作为正式目标，需增加迁移兼容与真实运行验证预算。

以上可在批准S5计划时一并确认；提交A/B和标签操作另需明确授权，本轮不执行。其余指纹字段、包定位、清理细节由源码分析与测试落实，发现超出上述边界的必要修改再给出证据。
