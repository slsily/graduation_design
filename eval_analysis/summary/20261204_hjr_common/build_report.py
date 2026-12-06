"""Render the separately stored offline results; never change experiment files."""
from __future__ import annotations
import json
import math
import os
from pathlib import Path
import statistics

import h5py
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
os.environ['MPLCONFIGDIR'] = str(OUT / '.matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DATA = json.loads((OUT / 'results.json').read_text(encoding='utf-8'))
RUNS = DATA['runs']
ALGORITHMS = ['FREA', 'BAND', 'BAND+PCPO']
COLORS = ['#4B6475', '#C48124', '#4769B0']
METRICS = ['band', 'infeasible', 'far_feasible']


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '|' + '|'.join(['---'] * len(headers)) + '|'] +
                     ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])


def f(value):
    return 'NA' if value is None else f'{value:.2f}'


def main():
    extra = []
    for dataset in DATA['candidate_training_data']:
        present_count = invalid_count = 0
        with h5py.File(ROOT / dataset['path'], 'r') as file:
            for group in file.values():
                x = group['obs'][:]
                present = np.any(x[:, 1] != 0, axis=1)
                present_count += int(present.sum())
                invalid_count += int(np.sum(present & np.any(x[:, 1, 2:4] <= 0, axis=1)))
        extra.append(dict(town=dataset['town'], present_target_count=present_count,
                          nonpositive_target_size_count=invalid_count,
                          nonpositive_target_size_pct=100 * invalid_count / present_count))
    DATA['suitability'] = dict(
        technical_input_compatibility=True,
        validated_physical_feasibility_or_full_distribution_coverage=False,
        permitted_interpretation='Conditional fixed learned-model diagnostic comparison, not validated physical feasibility ground truth.',
        reason='Training feature semantics and padding are compatible, but joint support/calibration and exact historical dataset provenance are unverified; marginal range exceedance and degenerate target widths exist.',
        candidate_training_data_size_diagnostics=extra)
    sensitivity = []
    for town in ['Town02', 'Town05']:
        for seed in range(3):
            row = dict(town=town, hjr_seed=seed)
            for algorithm in ALGORITHMS:
                group = [r for r in RUNS if r['town'] == town and r['algorithm'] == algorithm]
                row[algorithm] = statistics.mean(r['sensitivity'][str(seed)]['percentages']['infeasible'] for r in group)
            sensitivity.append(row)
    DATA['sensitivity_seed_mean_infeasible'] = sensitivity
    matched = []
    for a, b in [('BAND', 'FREA'), ('BAND+PCPO', 'BAND')]:
        for town in ['Town02', 'Town05']:
            for seed in range(3):
                ra = next(r for r in RUNS if (r['algorithm'], r['town'], r['seed']) == (a, town, seed))
                rb = next(r for r in RUNS if (r['algorithm'], r['town'], r['seed']) == (b, town, seed))
                old_a, old_b = ra['old_scores'].get('CbvInfea'), rb['old_scores'].get('CbvInfea')
                old_delta = old_a - old_b if old_a is not None and old_b is not None else None
                new_delta = ra['common']['percentages']['infeasible'] - rb['common']['percentages']['infeasible']
                matched.append(dict(a=a, b=b, town=town, seed=seed, old_delta_pp=old_delta,
                                    common_delta_pp=new_delta,
                                    direction_changed=None if old_delta is None else bool(np.sign(old_delta) != np.sign(new_delta))))
    DATA['old_vs_common_paired_direction'] = matched
    (OUT / 'results.json').write_text(json.dumps(DATA, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    (OUT / 'model_manifest.json').write_text(json.dumps(dict(models=DATA['models'],
           candidate_training_data=DATA['candidate_training_data'], suitability=DATA['suitability']),
           ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')

    manifest_rows = [[m['id'], m['seed'], m['episode_from_filename'], f"`{m['path']}`", f"`{m['sha256']}`"] for m in DATA['models']]
    mapping_rows = []
    for town in ['Town02', 'Town05']:
        for seed in range(3):
            mapping_rows.append([town, seed, '未知：原字段缺失' if seed == 0 else f'{town}-H{seed}*',
                                 f'{town}-H{seed}*', f'{town}-H{seed}*', f'{town}-H0'])
    comparison_rows = []
    for r in RUNS:
        new = r['common']['percentages'];old = r['old_scores']
        comparison_rows.append([r['algorithm'], r['seed'], r['town'],
            f(old.get('CbvBand')), f(new['band']), f(old.get('CbvInfea')), f(new['infeasible']),
            f(new['far_feasible']), old.get('cbv_valid_frames', 'NA'), r['common']['valid']])
    summary_rows = []
    for s in DATA['summaries']:
        cells = [s['algorithm'], s['town'], s['total_valid']]
        for key in METRICS:
            cells.append(f"{s[key]['seed_mean_pct']:.2f} ± {s[key]['seed_sample_std_pp']:.2f}")
            cells.append(f(s[key]['weighted_pct']))
        summary_rows.append(cells)
    coverage_rows = [[r['algorithm'], r['seed'], r['town'], f(r['coverage']['outside_any_pct']),
                      r['coverage']['zero_or_negative_target_size'], r['common']['valid']] for r in RUNS]

    text = [
        '# 公共 HJR 核心 CBV 指标离线复算', '',
        '**解释范围：以下是固定学习模型下的诊断性统一评分，不是已验证的物理可行性真值。**', '',
        '本次处理 18 组 Expert / Scenario9 / rule-based 评价。未修改原始记录、算法、配置或权重；未运行 CARLA、未训练。', '',
        '## 1. 历史模型身份与当前模型清单', '',
        '历史日志未记录 checkpoint 哈希。星号只表示原始两项比例可用当前对应文件复现，不能证明历史加载的正是这些字节。FREA seed 0 无原始两项指标，历史身份未知。', '',
        table(['地图', 'CBV Seed', 'FREA 原评分模型', 'BAND 原评分模型', 'BAND+PCPO 原评分模型', '本次公共模型'], mapping_rows), '',
        table(['模型 ID', 'HJR Seed', '文件标记训练步', '相对项目路径', '文件 SHA-256'], manifest_rows), '',
        '六个模型的 Vh 参数张量哈希也已保存到 model_manifest.json；同地图不同 HJR seed 的参数不同。', '',
        '训练来源可确认的是当前工程的预期流程：frea/feasibility/train_feasibility.py → 对应地图 merged_data.hdf5 → HJR。每图本地数据 300000 条，分 behavior_standard_data、expert_standard_data、expert_ppo-ego-goal_data，各 100000 条。缺少历史训练日志、数据哈希及配置绑定，不能断言六个 checkpoint 实际由当前这些数据字节训练。', '',
        '## 2. 公共评价器与适用范围', '',
        '- 每张地图固定 min_dis_threshold_0.1_seed0/Scenario9_<Town>/model.HJR.2000000.torch；跨算法、跨 CBV seed 不再切换评价器。',
        '- 选择 seed 0 是为延续原有离线评分口径，选择发生在查看新算法排序之前；没有按排名挑选模型。另用 HJR seed 1、2 对所有组作相同敏感性复算。',
        '- 统一使用原始 ego_CBV_obs：Ego、目标 CBV、全零填充；每行相对 x/y、车身全长/全宽、相对 yaw（弧度）、纵向速度，形状 3×6，按行展开为 18。没有重建目标车辆尺寸、额外归一化、裁剪或删帧。',
        '- 六个 checkpoint 的 state_avg=0、state_std=1、value_avg=0、value_std=1，因此模型内归一化与输出重缩放均等价于恒等变换。实际仍执行保存的网络前向。',
        '- 训练数据存在第三行零填充；当前全部 CBV 观测均采用单目标车辆及第三行零填充，技术接口兼容。',
        '- 但模型对所有当前观测的可靠性尚未证实：逐特征训练范围之外的比例见下表；范围检查不能证明联合分布覆盖。训练集本身与当前记录中都存在真实目标车辆宽度为 0 的样本，不能视为正常物理几何的可靠证明。', '',
        table(['算法', 'Seed', '地图', '任一特征超出训练 min/max（%）', '目标尺寸非正样本数', '样本数'], coverage_rows), '',
        '范围容差为 0.001，超界主要来自目标相对位置，少量来自纵向速度；没有因此删掉样本。BAND+PCPO seed 2/Town05 的超界率为 31.55%。单个观测相对 y 达 177.43 m，而训练位置分量主要在约 ±25 m 内，因此不能声称 HJR 已覆盖全部评价观测。', '',
        '候选训练数据中非零目标行、非正目标尺寸计数：' + '; '.join(f"{x['town']} {x['nonpositive_target_size_count']}/{x['present_target_count']} ({x['nonpositive_target_size_pct']:.2f}%)" for x in extra) + '。这不是本次新引入的输入处理差异。', '',
        '## 3. 原始与公共评分对照', '',
        'Band = 100×count(−0.5≤Vh≤0)/N；Infea = 100×count(Vh>0)/N；Far = 100×count(Vh<−0.5)/N。三类互斥且合计 100%。N 为有效的 Episode—帧—受控 CBV 样本数，不是独立车辆或 Episode 数。', '',
        table(['算法', 'Seed', '地图', '旧 Band %', '公共 Band %', '旧 Infea %', '公共 Infea %', '公共 Far %', '旧 N', '公共 N'], comparison_rows), '',
        '16 组旧指标及有效样本数均可复现；FREA seed 0 只在新输出中补算，未回填原始 results.pkl。原四表中的 IR/ID 与这里的全受控 CBV 帧集合不同，本次没有替换或混合它们。', '',
        '## 4. 三 Seed 均值、标准差及样本加权比例', '',
        '每张地图 n=3 个 CBV seed；标准差为样本标准差 ddof=1。加权比例 = 100×三个 seed 的相应类别计数之和 / 三个 seed 的有效样本数之和。它与等 seed 均值回答不同问题，不消除数据质量或暴露时长差异。', '',
        table(['算法', '地图', '总 N', 'Band 均值±SD', 'Band 加权%', 'Infea 均值±SD', 'Infea 加权%', 'Far 均值±SD', 'Far 加权%'], summary_rows), '',
        '## 5. 结论影响（仅固定模型条件下）', '',
        '- 公共 HJR seed 0 下，BAND 的平均 Infea 在两图均低于 FREA；Town02 的 seed 0 方向相反，因此不能说每个 seed 都成立。Town05 三个 seed 的方向一致。',
        '- BAND+PCPO 对 BAND：Town02 平均 Infea 更低，但 seed 1 更高；Town05 平均 Infea 更高，且仅 seed 1 更低。因此“两张地图、所有 seed 均改善”的说法不成立。',
        '- 同 seed 对比方向确有变化：Town02 seed 2 的 BAND 对 FREA 从原指标略高变为公共评分略低；Town05 的 BAND+PCPO 对 BAND，seed 1 从更高变为更低，seed 2 从更低变为更高。完整逐 seed 差值在 results.json 中。',
        '- 原始 FREA seed 0 没有两项指标，不能将旧 FREA 两 seed 均值与新三 seed 均值当作同一队列。', '',
        '公共模型敏感性：每一行都将该 HJR 模型用于三算法的所有 CBV seed，数值为三 seed 的 Infea 均值。', '',
        table(['地图', '公共 HJR Seed', 'FREA %', 'BAND %', 'BAND+PCPO %'], [[s['town'], s['hjr_seed'], f(s['FREA']), f(s['BAND']), f(s['BAND+PCPO'])] for s in sensitivity]), '',
        'BAND 对 FREA 的地图均值方向在这三个 HJR 选择下相同；BAND+PCPO 对 BAND 的地图均值方向会随公共 HJR 改变。因此不能将组合策略改善解释为评价器无关的结论。', '',
        '本次只支持条件性的描述结果，未作显著性或物理可行性保证。三个 seed、未知历史模型来源及训练分布外样本限制了更强结论。', '',
        '## 6. 验证与复现', '',
        '- 使用原 get_cbv_rates 与独立提取/计数路径交叉核对 18 组公共比例；使用实际 CriticPPO 与独立线性层前向检查输出。',
        '- 每组预测保存 keys=(Episode, frame_index, actor_id) 及 HJR 0/1/2 的 Vh，位于 predictions/*.npz。',
        '- 所有原始记录、原始指标、六个权重、两个候选数据集及所用工程源码的输入哈希在 results.json 中；分析前后均一致。',
        '- 复算：项目 FREA 环境中 python -B -X utf8 recompute.py；排版：python -B -X utf8 build_report.py。脚本只写本分析目录。',
        '', '## 代码依据', '',
        '- [原始 CBV 观测构造](D:/work/cug/paper/FREA/frea/gym_carla/envs/utils.py:92)：get_ego_obs 与 get_records，92、128 行。',
        '- [核心计数](D:/work/cug/paper/FREA/frea/util/cbv_metrics.py:23)：get_cbv_rates，23–88 行，原始受控车辆帧集合。',
        '- [网络归一化与前向](D:/work/cug/paper/FREA/frea/gym_carla/net.py:369)：CriticBase.state_norm/value_re_norm，369、372 行；CriticPPO.forward，428 行。',
        '- [HJR 加载和输入展开](D:/work/cug/paper/FREA/frea/feasibility/HJ_Reachability.py:75)：46、75、174 行。',
        '- [训练数据入口](D:/work/cug/paper/FREA/frea/feasibility/train_feasibility.py:50)：50 行起；[数据加载](D:/work/cug/paper/FREA/frea/feasibility/dataset.py:35)：get_dataset。',
    ]
    (OUT / 'analysis-report.md').write_text('\n'.join(text) + '\n', encoding='utf-8')

    appendix = ['# 统计附录', '', '只进行描述性汇总；不把车辆帧当独立实验重复。', '',
       'N=3 无法可靠验证分布假设，历史 seed 独立性和来源也未充分记录，因此不运行或声称正式显著性检验。', '',
       'results.json 提供 seed 均值、ddof=1 标准差、条件性 t95 区间和配对差值；t95 区间假设 seed 独立且近似正态，仅作尺度参考，未截断到 [0,100]。', '',
       '配对效应量 Cohen dz = mean(A−B)/sample_SD(A−B)，仅描述性，n=3 不稳定。没有对帧级计数进行二项独立性假设下的区间估计。', '',
       table(['比较 A−B', '地图', 'Seed0 差值pp', 'Seed1 差值pp', 'Seed2 差值pp', '平均差值pp', 'Cohen dz'],
             [[s['a']+' − '+s['b'], s['town'], *[f(v) for v in s['delta_infeasible_pp_by_seed']], f(s['paired_mean_delta_pp']), f(s['paired_cohen_dz'])] for s in DATA['paired_differences']]), '']
    (OUT / 'stats-appendix.md').write_text('\n'.join(appendix), encoding='utf-8')
    figures = OUT / 'figures';figures.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for axis, town in zip(axes, ['Town02', 'Town05']):
        for i, (algorithm, color) in enumerate(zip(ALGORITHMS, COLORS)):
            summary = next(s for s in DATA['summaries'] if (s['algorithm'], s['town']) == (algorithm, town))
            stats = summary['infeasible']
            axis.bar(i, stats['seed_mean_pct'], yerr=stats['seed_sample_std_pp'], color=color, alpha=.4, capsize=4)
            group = [r for r in RUNS if r['algorithm'] == algorithm and r['town'] == town]
            axis.scatter(np.array([i-.1, i, i+.1]), [r['common']['percentages']['infeasible'] for r in group], color=color, zorder=3)
            axis.scatter([i], [stats['weighted_pct']], marker='D', facecolors='white', edgecolors='black', zorder=4)
        axis.set_title(town);axis.set_xticks(range(3), ALGORITHMS);axis.set_ylim(bottom=0)
    upper = math.ceil(max(r['common']['percentages']['infeasible'] for r in RUNS) / 5) * 5
    for axis in axes:
        axis.set_ylim(0, upper)
    axes[0].set_ylabel('CbvInfea (%)')
    fig.suptitle('Common HJR seed 0: learned-proxy scores')
    fig.text(.5, .01, 'Bars: seed mean; error: sample SD (n=3); dots: seeds; diamonds: sample-weighted rate', ha='center', fontsize=9)
    fig.tight_layout(rect=(0,.05,1,.94))
    for ext in ['png','pdf']:fig.savefig(figures/f'common_infea.{ext}', dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharex=True, sharey=True)
    for axis, town in zip(axes, ['Town02','Town05']):
        for algorithm,color in zip(ALGORITHMS,COLORS):
            group=[r for r in RUNS if r['algorithm']==algorithm and r['town']==town and 'CbvInfea' in r['old_scores']]
            axis.scatter([r['old_scores']['CbvInfea'] for r in group], [r['common']['percentages']['infeasible'] for r in group], label=algorithm, color=color)
            for r in group:axis.annotate(str(r['seed']), (r['old_scores']['CbvInfea'], r['common']['percentages']['infeasible']), xytext=(4,3), textcoords='offset points', fontsize=8)
        axis.plot([0,32],[0,32],ls='--',color='.6');axis.set_title(town);axis.set_xlabel('Original CbvInfea (%)')
    axes[0].set_ylabel('Common HJR0 CbvInfea (%)');axes[1].legend(frameon=False)
    fig.suptitle('Changing only the offline evaluator; labels are CBV seeds')
    fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(figures/f'old_vs_common.{ext}', dpi=180)
    plt.close(fig)
    catalog = '''# 图表说明

## common_infea.png / .pdf
- 目的：区分三 seed 波动、等 seed 均值与按车辆帧加权的比例。
- 来源：results.json 的 runs/common 与 summaries。
- 观察：比较必须按地图分开，误差条表示样本标准差，不是显著性。
- 标题/图注必须注明：公共 HJR seed0、学习代理评分、n=3、未验证分布外可靠性。
- 解释边界：不能推导物理不可避免碰撞率或总体算法优劣。

## old_vs_common.png / .pdf
- 目的：显示仅更换离线评价模型时，同一原始轨迹的指标变化。
- 来源：16 组有旧指标的 runs；FREA seed0 不在图中。
- 观察：偏离对角线表示评分口径变化；标签为 CBV seed。
- 解释边界：不是重新执行仿真后的性能变化；不同算法的旧模型可能不同。
'''
    (OUT / 'figure-catalog.md').write_text(catalog, encoding='utf-8')
    plan = OUT / 'task_plan.md'
    p=plan.read_text(encoding='utf-8').replace('- [ ]','- [x]')
    p=p.replace('Inventory and compatibility checks in progress.', 'Completed conditional learned-model diagnostic evaluation; broad physical validity remains unverified. No original experiment files changed.')
    plan.write_text(p,encoding='utf-8')
    notes=OUT/'notes.md'
    with notes.open('a',encoding='utf-8') as file:
        file.write('\n- Empirical range exceedance reaches 31.55%; preserve all samples and limit interpretation to learned-model scores.\n- Nonpositive target widths also exist in candidate training data; do not misclassify this as an evaluation-only preprocessing mismatch.\n- 16 original aggregate rates reproduced; 2 original FREA seed0 groups remain historically unidentified.\n')
    print('Report, model manifest, statistics appendix and two figures written.')


if __name__ == '__main__':
    main()
