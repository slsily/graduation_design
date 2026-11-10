# S1 测试参考说明

这些文件只用于测试，不是待注册的生产算法。S1 不实现 S2 的 boundary_objectives 或新策略。

- `sources/*.txt`：11份逐字节快照，包含当前 Baseline PPO/FPPOAdv/net/BasePolicy，旧项目 PPO/Band/PCPO/组合策略及三个训练 YAML。`.txt` 避免普通 Python 导入执行。
- `provenance.json`：原绝对路径、快照相对路径、逐文件 SHA256。旧策略代表抓取时的实际源码，不证明其对应发表实验版本。
- `rollout.json`：手工构造的8步、两轨迹 buffer.get 输入。SS/SU/UU/US各两例，含真终止与截断；24维观测、2维动作、3x6可行性观测。不是从旧实验日志提取的数据。
- `golden.json`：冻结源码在该输入上的计算记录：shaped rewards、两种GAE、critic target、切换优势、loss日志、裁剪后梯度、更新后参数、有效Band参数及buffer reset。
- `capture_metadata.json`：生成环境、上述输入/输出/来源文件哈希。

网络：使用原ActorPPO/CriticPPO类，测试隐藏层[8,8]、每个可训练参数按 `(arange%13-6)*.01` 赋值，非训练归一化参数保留原初始化。Adam初始state为空；batch=8、repeat=1，固定索引 `[7,0,4,1,6,2,5,3]`，默认episode=1。该初始状态配方及完整更新后参数用于回归，未加载真实checkpoint。

HJR为固定Vh查询替身：取fixture观测[0,0]；阈值=.1、M=18。不验证真实HJR权重或推理。train的函数体和类定义通过AST原样加载；跳过模块imports/top-level，因此不验证包导入/CLI。CUDA在测试局部设为CPU恒等适配，未修改项目设备工具。网络/GAE/优化器使用真实PyTorch运算。

独立数学oracle来自标量公式/手算：GAE、paper Band、legacy Band分段、barrier、intrinsic和KL；golden则是历史行为特征记录，不是独立证明。S2/S3须将新实现与这些固定参考对比；不得在改实现后自动重生成expected使测试通过。

运行（仓库根目录，已有frea环境）：

```powershell
& D:\work\python\Miniconda\conda\envs\frea\python.exe -B -m unittest discover -s tests -v
```

仅在明确审查参考变更时，才手动运行 `tests/capture_s1_reference.py --write`。unittest不调用该命令，不写fixtures。`s1_support.py`校验快照哈希、禁用字节码，并设置旧目录写操作audit拦截；不调用save_model/load_model，也不启动旧脚本或CARLA。文件安全检查详见plan/s1_report.md。
