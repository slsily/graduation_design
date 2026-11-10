# PCPO 专项分析：历史等价迁移与论文候选的边界

日期：2026-11-02。支持收敛版 migration_plan.md。本页只分析，不批准算法修正。P 指用户提供论文第3页式(6)–(8)、第5页IV-A；O 指旧项目；B 指当前基线。源码定位见 notes.md。下述梯度结论来自调用链和数学推导，本轮未运行 autograd 实验，实施时须测试证实。

## 1. 旧版真实计算，而非注释中的公式编号

主要来源：O `frea/scenario/scenario_policy/rl/fppo_adv_pcpo.py`：

- `_compute_constraint_g`（约39行）
- `_extended_log_barrier`（约46行）
- `_compute_constraint_intrinsic_reward`（约60行）
- `get_surrogate_advantages`（约100行）
- `train`（约122行，barrier约174行，actor loss约215行）

组合 `fppo_adv_pcpo_band.py` 有对应实现；需分别对照，不能只测PCPO单类。旧注释写“论文Eq.3/5/7/8”与提供的小论文编号不一致，因此不把注释当公式对应证据。

### 约束变量

```text
g = d_min - d_ego_cbv - 0.01
if Vh(current_state) > 0:
    g = -0.1
```

这里名为 edge_dis 的局部变量实际上等于 HJR 的 min_dis_threshold，不是估计的边界距离。g 的计算主要依赖包围盒间距；当前不可行时被常数替代，丢失程度信息。旧延拓障碍按 g<=0 视作满足，因此把不可行状态设置成 -0.1 并不直接表达“违规为正”；这不是论文正负号整体翻转就能解释的变化。

### 延拓障碍

令 t=tau，a=-1/t²：

```text
B(g) = -log(-g)/t,                        g <= a
     = t*g - log(1/t²)/t + 1/t,           g > a
```

数值实现对 -g 加 clamp。理想分段在 a 处函数值与一阶导连续；log分支导数 `-1/(t*g)>0`，线性分支导数 t。对于正值违约的 g，最小化正权重 B 会向降低 g 的方向施压；这个性质不等于当前旧代码已经产生这种策略梯度。

### 内在奖励与策略优势

旧代码传给 cost_advantage 形参的是**已经标准化的可行性优势 A_feas**，不是独立成本 critic 的优势。

```text
bonus = 1[Vh(s)<=0] * sigmoid(alpha*(delta+g))
        * tanh(beta*abs(A_feas)/(clamp(-g, min=eps)+eps))
A_used = A_reward + eta*bonus,  当前和下一状态都可行
       = A_feas,              其他情况
```

它不区分 A_feas 的正负，两种方向都可能拿到正 bonus；safe-to-safe 条件来自最终优势切换。作为固定 rollout 优势，bonus 本身不需要对 actor 可微，也能经 PPO ratio 形成策略梯度。不能因为它在 no_grad 中计算就认为无作用。

### actor loss 与梯度路径

```text
rho = exp(log pi_theta(a|s) - old_logprob)
L_actor = -mean(min(rho*A_used, clip(rho)*A_used)) - entropy_weight*entropy
          - eta*mean(B(g)).detach()
          + 0.5*delta*mean(old_logprob - log pi_theta(a|s))
```

- g、B和优势在 no_grad 中计算；B另有detach。因此 `d[-eta*B]/dtheta=0`。它会改变记录的loss数值，不直接改变actor更新。
- intrinsic改动 A_used，再由rho、clip分支影响梯度；不能把旧PCPO等同于原FPPOAdv。
- 采样KL项梯度为 `-0.5*delta*mean(grad log pi_theta)`（旧logprob作为固定数据），通常在有限样本上可非零；在旧新策略完全相同且精确取期望时，KL的一阶梯度为零，测试应避免仅据该退化点判无效。
- 旧loss中的barrier负号，在当前断图状态下只是常数符号；若后来让g依赖theta却保留负号，就可能鼓励g增大。因此“修梯度”还必须审查目标符号，不能零散改动。

## 2. KL 方向与动作分布

O采样来自旧策略：

```text
E_{a~pi_old}[log pi_old(a|s)-log pi_theta(a|s)] = KL(pi_old || pi_theta)
```

等号指给定状态的理想期望；代码是有限batch估计，可以出现负数，不等于解析KL。P式(8)写 `KL(pi_theta || pi_old)`，方向相反。不能用相同“kl”变量名声称一致。

B `net.py::ActorPPO` 的get_action从高斯取样，logprob在tanh前动作上计算；get_logprob_entropy使用同一高斯，环境动作转换另用tanh。若做解析KL，必须明确是在这套分布上，不能混用环境裁剪后的动作概率。历史迁移保留既有动作/logprob契约，不另改采样。

v2的gaussian_kl明确是解析old||new，与旧采样估计在理想目标方向上相同，但数值/梯度方差不同；它仍不等于P的new||old。v2独立KL权重和target_kl早停也是新增行为。

## 3. 论文描述不能唯一确定可训练 PCPO

P定义：`m=min(edge_distance,d-d_min)`，m>=0安全；`phi=-beta*log(m+delta)`；`L=L_PPO+eta_c*E[phi]+eta_KL*KL(new||old)`。

需要补齐的不是代码语法，而是算法定义：

1. edge_distance按什么状态度量计算？Vh是值函数，-Vh有符号但不能未经标定视为米制距离；与d-d_min取min的尺度也要明确。
2. m<=-delta时log无定义；IV-A说extended barrier，却未给其与式(7)的关系。
3. E[phi]的采样分布、折扣、当前/下一状态范围是什么？若直接取固定batch罚值，actor梯度为零。需给策略梯度估计器或可微状态转移路径。
4. IV-A的intrinsic公式未列出；tau/eta/delta/alpha/beta与方法公式、敏感性表的beta/eta_c没有可靠一一对应。

已能独立得出的结论：旧实现与正文约束不一致；v2与正文也不一致。不能独立得出的结论：哪一份代表发表实验的真实实现、作者希望的几何约束估计器是什么。

## 4. v2 的真实改动及其边界

来源：O `util/boundary_objective.py::{cost_gae,discounted_cost_statistics,constraint_surrogate,extended_log_barrier,gaussian_kl,safe_intrinsic_bonus}`，及 `fppo_boundary_v2.py::FPPOBoundaryV2.train`。

```text
c_t = 1[Vh(s_next)>0]
J_old = (1-gamma) * mean_over_trajectories(discounted cost return with truncation bootstrap)
w_t = (1-gamma)*gamma^t / number_of_trajectories
g_theta = J_old + sum(w_t*(rho_theta-1)*A_cost_t) - budget
L_actor += barrier_weight*B(g_theta)
```

cost critic估计cost return，cost GAE给出固定 A_cost。**真正接通actor的是rho_theta**：`theta→logprob→rho→g_theta→B→loss`，不是仅仅增加了critic。若把新critic输出和罚项再都detach成常数，仍没有约束actor梯度。

J_old不是普通帧不可行率；budget=.1不是每帧10%保证。v2允许时间截断bootstrap，依赖轨迹切分，因而引入buffer/critic/checkpoint等额外合同。这正是本次不把v2整套引入最小迁移的理由。

## 5. 独立修正候选（本轮不实现）

| 候选 | 需要明确的内容 | 不能声称的内容 |
|---|---|---|
| P几何裕量罚项 | edge_distance与单位、不可行域延拓、当前/下一状态、折扣与轨迹目标；用似然比/优势等估计策略相关期望 | 把固定batch的E[phi]直接backward就实现论文 |
| 基于几何罚值的即时代理 | 例如固定样本上mean(rho*phi)可产生梯度，但必须说明只近似给定状态分布下的即时目标；若需长期占用效应还要return/advantage | 仅加rho就自动等价完整论文PCPO或原始PCPO文献 |
| v2折扣不可行成本 | 成本critic、预算单位、全rollout代理、bootstrap及KL合同 | 把它称为式(6)几何裕量的“工程修复” |
| 仅变更KL方向/解析估计 | 明确new||old或old||new及权重，单独消融 | 把统计估计器变更混入legacy等价迁移 |

当前可执行部分：忠实迁移O并标记legacy，用对照测试揭示上述性质；实现P的明确Band核心。论文PCPO的新增方法假设留待独立方案，避免在代码清理时悄悄改变研究问题。
