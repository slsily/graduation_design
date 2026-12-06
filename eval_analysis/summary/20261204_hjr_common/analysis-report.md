# 公共 HJR 核心 CBV 指标离线复算

**解释范围：以下是固定学习模型下的诊断性统一评分，不是已验证的物理可行性真值。**

本次处理 18 组 Expert / Scenario9 / rule-based 评价。未修改原始记录、算法、配置或权重；未运行 CARLA、未训练。

## 1. 历史模型身份与当前模型清单

历史日志未记录 checkpoint 哈希。星号只表示原始两项比例可用当前对应文件复现，不能证明历史加载的正是这些字节。FREA seed 0 无原始两项指标，历史身份未知。

| 地图 | CBV Seed | FREA 原评分模型 | BAND 原评分模型 | BAND+PCPO 原评分模型 | 本次公共模型 |
|---|---|---|---|---|---|
| Town02 | 0 | 未知：原字段缺失 | Town02-H0* | Town02-H0* | Town02-H0 |
| Town02 | 1 | Town02-H1* | Town02-H1* | Town02-H1* | Town02-H0 |
| Town02 | 2 | Town02-H2* | Town02-H2* | Town02-H2* | Town02-H0 |
| Town05 | 0 | 未知：原字段缺失 | Town05-H0* | Town05-H0* | Town05-H0 |
| Town05 | 1 | Town05-H1* | Town05-H1* | Town05-H1* | Town05-H0 |
| Town05 | 2 | Town05-H2* | Town05-H2* | Town05-H2* | Town05-H0 |

| 模型 ID | HJR Seed | 文件标记训练步 | 相对项目路径 | 文件 SHA-256 |
|---|---|---|---|---|
| Town02-H0 | 0 | 2000000 | `frea\feasibility\model_ckpt\min_dis_threshold_0.1_seed0\Scenario9_Town02\model.HJR.2000000.torch` | `d9877d53dc5ace1a36692d929c976a63276b1dd58073dfd949628ba0ac76de62` |
| Town02-H1 | 1 | 2000000 | `frea\feasibility\model_ckpt\min_dis_threshold_0.1_seed1\Scenario9_Town02\model.HJR.2000000.torch` | `129717012ca037ce33e914215542db44f8fac5319b3dba577aa809f6ca00a5f7` |
| Town02-H2 | 2 | 2000000 | `frea\feasibility\model_ckpt\min_dis_threshold_0.1_seed2\Scenario9_Town02\model.HJR.2000000.torch` | `34fc50fe2d87e76982b4488a2fb61607c8def6769a32d313adad2651d7489557` |
| Town05-H0 | 0 | 2000000 | `frea\feasibility\model_ckpt\min_dis_threshold_0.1_seed0\Scenario9_Town05\model.HJR.2000000.torch` | `cd90f7156bba21d61602edf56482cb1c4029f2ac4d217eb5eb7774265134cc5b` |
| Town05-H1 | 1 | 2000000 | `frea\feasibility\model_ckpt\min_dis_threshold_0.1_seed1\Scenario9_Town05\model.HJR.2000000.torch` | `9702d8fcbd7fe02b0388a298f939ca2bd87604dff984fbf6a368eb310dd31ffa` |
| Town05-H2 | 2 | 2000000 | `frea\feasibility\model_ckpt\min_dis_threshold_0.1_seed2\Scenario9_Town05\model.HJR.2000000.torch` | `b96770bb20f31bb981a07ba84e1376cd7dfc2ff97ac0eaef8a9995da622b000e` |

六个模型的 Vh 参数张量哈希也已保存到 model_manifest.json；同地图不同 HJR seed 的参数不同。

训练来源可确认的是当前工程的预期流程：frea/feasibility/train_feasibility.py → 对应地图 merged_data.hdf5 → HJR。每图本地数据 300000 条，分 behavior_standard_data、expert_standard_data、expert_ppo-ego-goal_data，各 100000 条。缺少历史训练日志、数据哈希及配置绑定，不能断言六个 checkpoint 实际由当前这些数据字节训练。

## 2. 公共评价器与适用范围

- 每张地图固定 min_dis_threshold_0.1_seed0/Scenario9_<Town>/model.HJR.2000000.torch；跨算法、跨 CBV seed 不再切换评价器。
- 选择 seed 0 是为延续原有离线评分口径，选择发生在查看新算法排序之前；没有按排名挑选模型。另用 HJR seed 1、2 对所有组作相同敏感性复算。
- 统一使用原始 ego_CBV_obs：Ego、目标 CBV、全零填充；每行相对 x/y、车身全长/全宽、相对 yaw（弧度）、纵向速度，形状 3×6，按行展开为 18。没有重建目标车辆尺寸、额外归一化、裁剪或删帧。
- 六个 checkpoint 的 state_avg=0、state_std=1、value_avg=0、value_std=1，因此模型内归一化与输出重缩放均等价于恒等变换。实际仍执行保存的网络前向。
- 训练数据存在第三行零填充；当前全部 CBV 观测均采用单目标车辆及第三行零填充，技术接口兼容。
- 但模型对所有当前观测的可靠性尚未证实：逐特征训练范围之外的比例见下表；范围检查不能证明联合分布覆盖。训练集本身与当前记录中都存在真实目标车辆宽度为 0 的样本，不能视为正常物理几何的可靠证明。

| 算法 | Seed | 地图 | 任一特征超出训练 min/max（%） | 目标尺寸非正样本数 | 样本数 |
|---|---|---|---|---|---|
| FREA | 0 | Town02 | 14.56 | 397 | 10180 |
| FREA | 0 | Town05 | 3.02 | 1126 | 6523 |
| FREA | 1 | Town02 | 0.05 | 763 | 7885 |
| FREA | 1 | Town05 | 0.00 | 676 | 8395 |
| FREA | 2 | Town02 | 14.44 | 671 | 8939 |
| FREA | 2 | Town05 | 0.00 | 830 | 10793 |
| BAND | 0 | Town02 | 3.61 | 485 | 6453 |
| BAND | 0 | Town05 | 4.80 | 276 | 3751 |
| BAND | 1 | Town02 | 1.60 | 370 | 5983 |
| BAND | 1 | Town05 | 0.30 | 410 | 6053 |
| BAND | 2 | Town02 | 5.41 | 482 | 6485 |
| BAND | 2 | Town05 | 4.83 | 411 | 4824 |
| BAND+PCPO | 0 | Town02 | 17.02 | 204 | 3860 |
| BAND+PCPO | 0 | Town05 | 15.88 | 628 | 7310 |
| BAND+PCPO | 1 | Town02 | 18.89 | 328 | 4368 |
| BAND+PCPO | 1 | Town05 | 11.24 | 544 | 6582 |
| BAND+PCPO | 2 | Town02 | 28.87 | 387 | 3983 |
| BAND+PCPO | 2 | Town05 | 31.55 | 557 | 5981 |

范围容差为 0.001，超界主要来自目标相对位置，少量来自纵向速度；没有因此删掉样本。BAND+PCPO seed 2/Town05 的超界率为 31.55%。单个观测相对 y 达 177.43 m，而训练位置分量主要在约 ±25 m 内，因此不能声称 HJR 已覆盖全部评价观测。

候选训练数据中非零目标行、非正目标尺寸计数：Town02 30158/298948 (10.09%); Town05 31585/298779 (10.57%)。这不是本次新引入的输入处理差异。

## 3. 原始与公共评分对照

Band = 100×count(−0.5≤Vh≤0)/N；Infea = 100×count(Vh>0)/N；Far = 100×count(Vh<−0.5)/N。三类互斥且合计 100%。N 为有效的 Episode—帧—受控 CBV 样本数，不是独立车辆或 Episode 数。

| 算法 | Seed | 地图 | 旧 Band % | 公共 Band % | 旧 Infea % | 公共 Infea % | 公共 Far % | 旧 N | 公共 N |
|---|---|---|---|---|---|---|---|---|---|
| FREA | 0 | Town02 | NA | 3.42 | NA | 15.49 | 81.09 | NA | 10180 |
| FREA | 0 | Town05 | NA | 5.24 | NA | 26.94 | 67.82 | NA | 6523 |
| FREA | 1 | Town02 | 5.47 | 8.50 | 28.22 | 22.18 | 69.32 | 7885 | 7885 |
| FREA | 1 | Town05 | 5.77 | 6.24 | 17.95 | 21.07 | 72.69 | 8395 | 8395 |
| FREA | 2 | Town02 | 6.00 | 3.33 | 17.80 | 11.84 | 84.83 | 8939 | 8939 |
| FREA | 2 | Town05 | 5.82 | 4.92 | 18.96 | 22.22 | 72.86 | 10793 | 10793 |
| BAND | 0 | Town02 | 6.87 | 6.87 | 17.45 | 17.45 | 75.69 | 6453 | 6453 |
| BAND | 0 | Town05 | 6.00 | 6.00 | 12.56 | 12.56 | 81.44 | 3751 | 3751 |
| BAND | 1 | Town02 | 5.57 | 5.21 | 12.55 | 9.44 | 85.34 | 5983 | 5983 |
| BAND | 1 | Town05 | 2.02 | 3.88 | 10.00 | 13.56 | 82.55 | 6053 | 6053 |
| BAND | 2 | Town02 | 9.36 | 6.20 | 17.95 | 11.73 | 82.07 | 6485 | 6485 |
| BAND | 2 | Town05 | 2.88 | 3.69 | 12.04 | 7.50 | 88.81 | 4824 | 4824 |
| BAND+PCPO | 0 | Town02 | 3.08 | 3.08 | 6.50 | 6.50 | 90.41 | 3860 | 3860 |
| BAND+PCPO | 0 | Town05 | 4.08 | 4.08 | 15.92 | 15.92 | 80.00 | 7310 | 7310 |
| BAND+PCPO | 1 | Town02 | 5.72 | 2.95 | 23.95 | 16.62 | 80.43 | 4368 | 4368 |
| BAND+PCPO | 1 | Town05 | 2.40 | 4.45 | 11.27 | 9.30 | 86.25 | 6582 | 6582 |
| BAND+PCPO | 2 | Town02 | 4.24 | 4.57 | 3.87 | 5.42 | 90.01 | 3983 | 3983 |
| BAND+PCPO | 2 | Town05 | 2.57 | 7.29 | 8.18 | 12.92 | 79.79 | 5981 | 5981 |

16 组旧指标及有效样本数均可复现；FREA seed 0 只在新输出中补算，未回填原始 results.pkl。原四表中的 IR/ID 与这里的全受控 CBV 帧集合不同，本次没有替换或混合它们。

## 4. 三 Seed 均值、标准差及样本加权比例

每张地图 n=3 个 CBV seed；标准差为样本标准差 ddof=1。加权比例 = 100×三个 seed 的相应类别计数之和 / 三个 seed 的有效样本数之和。它与等 seed 均值回答不同问题，不消除数据质量或暴露时长差异。

| 算法 | 地图 | 总 N | Band 均值±SD | Band 加权% | Infea 均值±SD | Infea 加权% | Far 均值±SD | Far 加权% |
|---|---|---|---|---|---|---|---|---|
| FREA | Town02 | 27004 | 5.08 ± 2.96 | 4.87 | 16.50 ± 5.25 | 16.23 | 78.41 ± 8.09 | 78.89 |
| FREA | Town05 | 25711 | 5.47 ± 0.69 | 5.43 | 23.41 ± 3.11 | 23.04 | 71.12 ± 2.86 | 71.53 |
| BAND | Town02 | 18921 | 6.09 ± 0.83 | 6.11 | 12.88 ± 4.12 | 12.96 | 81.03 ± 4.91 | 80.93 |
| BAND | Town05 | 14628 | 4.52 ± 1.28 | 4.36 | 11.21 ± 3.25 | 11.31 | 84.27 ± 3.97 | 84.33 |
| BAND+PCPO | Town02 | 12211 | 3.54 ± 0.90 | 3.52 | 9.52 ± 6.18 | 9.77 | 86.95 ± 5.65 | 86.71 |
| BAND+PCPO | Town05 | 19873 | 5.27 ± 1.76 | 5.17 | 12.72 ± 3.32 | 12.83 | 82.01 ± 3.67 | 82.01 |

## 5. 结论影响（仅固定模型条件下）

- 公共 HJR seed 0 下，BAND 的平均 Infea 在两图均低于 FREA；Town02 的 seed 0 方向相反，因此不能说每个 seed 都成立。Town05 三个 seed 的方向一致。
- BAND+PCPO 对 BAND：Town02 平均 Infea 更低，但 seed 1 更高；Town05 平均 Infea 更高，且仅 seed 1 更低。因此“两张地图、所有 seed 均改善”的说法不成立。
- 同 seed 对比方向确有变化：Town02 seed 2 的 BAND 对 FREA 从原指标略高变为公共评分略低；Town05 的 BAND+PCPO 对 BAND，seed 1 从更高变为更低，seed 2 从更低变为更高。完整逐 seed 差值在 results.json 中。
- 原始 FREA seed 0 没有两项指标，不能将旧 FREA 两 seed 均值与新三 seed 均值当作同一队列。

公共模型敏感性：每一行都将该 HJR 模型用于三算法的所有 CBV seed，数值为三 seed 的 Infea 均值。

| 地图 | 公共 HJR Seed | FREA % | BAND % | BAND+PCPO % |
|---|---|---|---|---|
| Town02 | 0 | 16.50 | 12.88 | 9.52 |
| Town02 | 1 | 22.59 | 15.04 | 16.87 |
| Town02 | 2 | 22.91 | 14.33 | 9.98 |
| Town05 | 0 | 23.41 | 11.21 | 12.72 |
| Town05 | 1 | 23.54 | 7.90 | 11.42 |
| Town05 | 2 | 21.04 | 11.36 | 10.29 |

BAND 对 FREA 的地图均值方向在这三个 HJR 选择下相同；BAND+PCPO 对 BAND 的地图均值方向会随公共 HJR 改变。因此不能将组合策略改善解释为评价器无关的结论。

本次只支持条件性的描述结果，未作显著性或物理可行性保证。三个 seed、未知历史模型来源及训练分布外样本限制了更强结论。

## 6. 验证与复现

- 使用原 get_cbv_rates 与独立提取/计数路径交叉核对 18 组公共比例；使用实际 CriticPPO 与独立线性层前向检查输出。
- 每组预测保存 keys=(Episode, frame_index, actor_id) 及 HJR 0/1/2 的 Vh，位于 predictions/*.npz。
- 所有原始记录、原始指标、六个权重、两个候选数据集及所用工程源码的输入哈希在 results.json 中；分析前后均一致。
- 复算：项目 FREA 环境中 python -B -X utf8 recompute.py；排版：python -B -X utf8 build_report.py。脚本只写本分析目录。

## 代码依据

- [原始 CBV 观测构造](D:/work/cug/paper/FREA/frea/gym_carla/envs/utils.py:92)：get_ego_obs 与 get_records，92、128 行。
- [核心计数](D:/work/cug/paper/FREA/frea/util/cbv_metrics.py:23)：get_cbv_rates，23–88 行，原始受控车辆帧集合。
- [网络归一化与前向](D:/work/cug/paper/FREA/frea/gym_carla/net.py:369)：CriticBase.state_norm/value_re_norm，369、372 行；CriticPPO.forward，428 行。
- [HJR 加载和输入展开](D:/work/cug/paper/FREA/frea/feasibility/HJ_Reachability.py:75)：46、75、174 行。
- [训练数据入口](D:/work/cug/paper/FREA/frea/feasibility/train_feasibility.py:50)：50 行起；[数据加载](D:/work/cug/paper/FREA/frea/feasibility/dataset.py:35)：get_dataset。
