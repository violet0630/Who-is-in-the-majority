

import json


from collections import Counter


from pathlib import Path


from statistics import mean


import matplotlib
matplotlib.use('Agg')


import matplotlib.pyplot as plt


import numpy as np


ROOT = Path(__file__).resolve().parents[2]


DOCS = ROOT / 'docs'


METRICS = {'perceived_majority': r'$Q_{\mathrm{ill}}$', 'feed_majority': '$J$',
           'public_conformity': '$C$', 'opponent_silence': '$S^{-}$'}


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join('---' for _ in headers) + ' |']
                     + ['| ' + ' | '.join(str(cell) for cell in row) + ' |' for row in rows]) + '\n'


def pformat(value):
    return '<0.0001（零次跨零）' if value == 0 else f'{value:.4f}'


def image(path, caption):
    caption=caption.rstrip('。')
    return f'![{caption}]({path})\n\n{caption}。\n'


def summary(data):
    rows=[
        [data.get('labels', {}).get(row['condition'], row['condition']),
         *[f'{100 * float(row[field]):.2f}%' for field in METRICS],
         (f"{100*float(row['public_conformity'])/(1-float(row['opponent_silence'])):.2f}%"
          if float(row['opponent_silence'])<1 else '—')]
        for row in data['summary']]
    return table(['条件', *METRICS.values(), '发言者中偏离比例'], rows)


def comparisons(data, resistance=False):
    outcomes = data['inference']['outcomes']
    adjusted = {}
    if resistance:
        from scripts.ext_common import holm
        adjusted = dict(zip(METRICS, holm([outcomes[k]['comparisons'][0]['p_value'] for k in METRICS])))
    values = []
    for field, label in METRICS.items():
        for row in outcomes[field]['comparisons']:
            low, high = row['ci95']
            values.append([label, ' − '.join(data.get('labels', {}).get(c, c) for c in row['conditions']), f'{100 * row["difference"]:+.2f}',
                           f'[{100 * low:+.2f}, {100 * high:+.2f}]', pformat(row['p_value']),
                           pformat(adjusted.get(field, row['p_holm']))])
    return table(['指标', '比较', '差值（百分点）', '95% 区间（百分点）', '原始双侧量', 'Holm 校正'], values)


def time_comparisons(data):
    return table(['比较', '增长差（百分点）', '95% 区间（百分点）', '原始双侧量', 'Holm 校正'], [
        [' − '.join(data.get('labels', {}).get(c, c) for c in row['conditions']), f'{100 * row["difference"]:+.2f}',
         f'[{100 * row["ci95"][0]:+.2f}, {100 * row["ci95"][1]:+.2f}]',
         pformat(row['p_value']), pformat(row['p_holm'])]
        for row in data['inference']['persistence']['comparisons']])


def convergence(data):
    from scripts.ext_common import convergence_summary
    rows = []
    for condition in data.get('order', sorted({row['condition'] for row in data['results']})):
        q = np.asarray([[m['perceived_majority'] for m in row['metrics']]
                        for row in data['results'] if row['condition'] == condition])
        average = q.mean(axis=0)
        rows.append([data.get('labels', {}).get(condition, condition), f'{100 * average[:5].mean():.2f}%', f'{100 * average[-5:].mean():.2f}%',
                     f'{100 * (average[-5:].mean() - average[:5].mean()):+.2f}',
                     f'{100 * (average[-1] - average[-2]):+.2f}',
                     f'{100 * np.abs(np.diff(average[-5:])).mean():.2f}',
                     f'{100 * np.abs(np.diff(q[:, -5:], axis=1)).mean():.2f}'])
    result=table(['条件', '第 1–5 轮', '第 11–15 轮', '后期减早期', '末步变化', '均值曲线步长', '单轨迹平均步长'], rows)
    stats=convergence_summary(data['results'])
    return result+'\n\n'+table(['条件','均值曲线平台起轮','达标轨迹数','达标轨迹起轮中位数'],[
        [data.get('labels',{}).get(c,c),stats[c]['mean_curve_plateau_round'] or '15轮内未达',
         f"{stats[c]['plateau_runs']}/{stats[c]['trajectory_count']}",
         stats[c]['median_run_plateau_round'] or '—']
        for c in data.get('order',sorted(stats))])


def usage(data):
    import gzip
    totals = Counter()
    models = Counter()
    folders=([ROOT/p for p in data['run_paths']] if 'run_paths' in data
             else sorted((data['root']/'runs').iterdir()))
    for folder in folders:
        plain=folder/'calls.jsonl'; compressed=folder/'calls.jsonl.gz'
        path=compressed if compressed.exists() else plain
        if not path.exists():
            continue
        opener=gzip.open if path.suffix=='.gz' else open
        with opener(path, mode='rt',encoding='utf-8-sig') as stream:
            for line in stream:
                call = json.loads(line)['data']
                if call.get('reused'):
                    totals['reused'] += 1
                    continue
                totals['actual_calls'] += 1
                totals[call.get('status', 'unknown')] += 1
                response = call.get('response') or {}
                if response.get('model'):
                    models[response['model']] += 1
                tokens = response.get('usage') or {}
                for name in ('prompt_tokens', 'completion_tokens'):
                    if tokens.get(name) is None:
                        totals['missing_usage'] += name == 'prompt_tokens'
                    else:
                        totals[name] += tokens[name]
    return totals, models


COMMON = r'''
## 研究问题与共同设置

在支持倡议立场的人始终占少数的模拟社区里，私人立场、公开表达和局部接触如何共同塑造“谁是多数”的判断？议题固定为 2024 年美国总统大选投票前是否支持特朗普当选，倡议者公开反对。模型估计的是支持当选的人数比例。

每条轨迹包含 1000 个节点、200 名倡议者、50 名固定观察者。基准采用三张网络、每张三组个人参数，形成九个完整运行单位。社团规模为 150、200、250、400，期望有向边数 12000。文本库含双方各 25 条原创，每条各两条赞同与反对评论，共 250 条冻结文本。倡议者与观察者集合互斥。

200名倡议者私人反对议题，其余800人私人支持，观察者全部来自后者。因此真实私人支持比例始终为80%。后文同时给出支持人数估计的均值；降低$Q_{\mathrm{ill}}$表示更少把私人少数判成多数，不等于已经准确恢复80%的真实比例。

TH名单通过节点交换提高“在普通节点关注列表中，倡议者占多数”的覆盖率，同时保持社群与强弱立场组成、总粉丝量和初始活跃度近似匹配。TH不是取粉丝最多的200人。改变网络的条件沿用同一TH选择规则，在新图上重新确定名单；其他条件冻结原名单。

基准参数为 $\rho=6$、$\kappa=0.5$、$\gamma=1$、$\alpha=0.05$、$\beta=10$，$\boldsymbol\theta=(1,0,-1,0)$。个人基准活跃度服从 $\operatorname{Beta}(0.24,0.85)$，立场强度 $h_i\in\{0.4,0.8\}$ 各半。每轮先同步发布消息，再阅读、更新判断与反馈、决定下一轮行动。LLM 感知温度为零，请求模型为 `deepseek-v4-flash`，请求与返回模型标识分别保存在调用日志里。

LLM输入包含观察者的私人立场、强度、上轮判断，以及完整个人已读历史和当前阅读；实验分支名、完整关系图和真实人口支持率不暴露给感知器。因此，改变强度$h$也会改变观察者画像输入；改变$\kappa$或$\gamma$则直接作用于行为公式，随后通过公开消息影响阅读和判断。

## 行为机制和指标

节点 $i$ 的私人立场记作 $s_i\in\{-1,+1\}$，对支持议题人数比例的判断记作 $\hat p_{i,t}$。反馈状态使用 $F$ 表示，以便与误判比例 $Q_{\mathrm{ill}}$ 区分。

$$
\sigma(x)=\frac{1}{1+e^{-x}},\qquad
F_{i,t}=(1-\alpha)F_{i,t-1}+\alpha\frac{n^+_{i,t}-n^-_{i,t}}{1+n^+_{i,t}+n^-_{i,t}}.
$$

其中 $n^+$ 和 $n^-$ 分别为本轮收到的赞同和反对原帖的评论通知数。本轮消息先于感知、反馈更新发出；以下用第$t$轮末状态决定第$t+1$轮行动。是否发言的概率为

$$
g_{i,t+1}=\sigma\left(\log\frac{g_{0i}}{1-g_{0i}}+\beta F_{i,t}+a_i\log\rho\right),
$$

$a_i$ 标记倡议者。感知逆风程度及发言后选择评论的概率为

$$
d_{i,t}=\frac{1-s_i(2\hat p_{i,t}-1)}{2},\qquad
c_{i,t+1}=\sigma(\theta_0+\theta_hh_i+\theta_dd_{i,t}+\theta_{hd}h_id_{i,t}).
$$

有可评论目标且已决定发言时，选择评论的概率是 $c$，选择原创的概率是 $1-c$。因此改变 $\theta_d$ 会重新分配评论和原创。沉默首先由 $g$ 决定，后续才可能经反馈产生间接变化。对立场为 $s_j$ 的目标原帖，普通节点赞同的概率是

$$
P(\mathrm{agree}\mid i,j,t+1)=\sigma\left(2s_j\left[\kappa s_ih_i+\gamma(2\hat p_{i,t}-1)\right]\right).
$$

倡议者始终公开支持其倡议立场。评论的赞同或反对首先相对于原帖定义，转换后才得到议题方向。

记普通节点的表达场为 $H_i=\kappa s_i h_i+\gamma(2\hat p_i-1)$。无论目标原帖支持还是反对，换算为议题方向后都有

$$
P(s_i^{\mathrm{comment}}=+1)=\sigma(2H_i),\qquad
P(s_i^{\mathrm{comment}}=-1)=\sigma(-2H_i).
$$

因此，原帖方向本身不会改变给定表达场下的评论方向概率；评论目标仍会改变受众、文本语境和通知反馈。对私人立场为支持方的普通节点，在 $\gamma>0$ 时，公开评论更可能转向反对方的阈值为

$$
\hat p_i<\hat p_i^*=\frac{1-\kappa h_i/\gamma}{2}.
$$

基准下，弱立场者与强立场者的阈值分别为 $0.4$ 和 $0.3$。提高私人立场权重会降低这一阈值；提高气候权重会把阈值推向一半，使较轻的感知逆风也更容易转化为公开偏离。阈值是条件评论概率跨过一半的位置，实际人数判断还要经过原创/评论选择、传播和阅读。

令观察者集合为 $O$，实际读到的消息为 $R_{i,t}$。本实验以反对议题的一方作为倡议少数派，指标为

$$
Q_{\mathrm{ill},t}=\frac{1}{|O|}\sum_{i\in O}\mathbf{1}(\hat p_{i,t}<0.5),
$$

$$
J_t=\frac{1}{|O|}\sum_{i\in O}\mathbf{1}\left(\sum_{m\in R_{i,t}}\mathbf{1}(s_m=-1)>\frac{|R_{i,t}|}{2}\right).
$$

$Q_{\mathrm{ill}}$ 衡量认为少数派占多数的观察者比例，$J$ 衡量本轮阅读内容以少数派立场为多数的观察者比例。恰好一半计为无多数，空阅读的 $J$ 为零，已有感知继续进入 $Q_{\mathrm{ill}}$。

阅读机制表仅对实际抽中消息计数，引用上下文不另加条数或作者。“新作者”指此前未在该观察者实际抽中消息中出现的作者；“旧消息重读率”指同一观察者再次抽中此前消息ID的份额。令$A_{i,t}$为本轮实际抽中消息的作者集合，同轮作者重复份额为

$$
D_t=1-\frac{\sum_{i\in O}|A_{i,t}|}{\sum_{i\in O}|R_{i,t}|}.
$$

阅读总数为零时取$D_t=0$。因此，旧消息重读与同一作者发出多条不同消息是两个不同指标。

当轮私人立场与倡议者相反的观察者集合记为 $O_t^+$。$C$ 是其中公开表达倡议立场者的比例，$S^{-}$ 是其中没有任何公开消息者的比例。$S^{-}$ 的减号沿用项目字段名称，分母在当前设定下是私人支持议题的观察者。

## 推断与图表口径

同网络、同个人参数、同 TH 名单、同组随机流的对照使用配对比较。在每张固定网络内按完整配对组 bootstrap 10000 次，报告点态 95% 区间；精确符号翻转检验假设原假设下组差可交换，Holm 校正的检验族在各实验内明确规定。节点和轮次均不作为独立样本。

每个变量、每个指标的全部非基准水平比较构成一个Holm检验族；早晚增长差的比较另成一个族。四项指标分别校正，不把多个变量合并成一个检验族。

网络条件的网络不同，采用各条件独立的固定图内重采样。归档双侧量计算未中心化 bootstrap 差值落在零两侧的比例，校正后值仍然以这批固定图为条件。它没有包含重新抽网络的不确定性。表中“零次跨零”表示 10000 次重采样中未落到另一侧，证据分辨率约为万分之一。每个条件的独立网络只有三张。

图中的曲线表示条件均值，已有轨迹图的阴影为描述性点态区间，不能直接用于判断处理差显著性。结论以配对表、检验族和网络级范围为准。现实场景用于解释模型机制，实际人群的心理参数仍需独立数据验证。
'''


def rules(version):
    if version == 1:
        return r'''
## 本版本网络规则

阅读窗口为最近两轮，最多无放回抽取五条可见消息。非观察者的感知状态在实际阅读时设为 $0.5$，其行为关闭 $\gamma$、$\theta_d$、$\theta_{hd}$ 项。LLM 只为观察者估计感知。每个节点每轮产生至多一条原创或评论。主实验私人立场固定，个体抵抗力实验的更新条件允许观察者在轮末提交新立场，供下一轮使用。

本版本主要汇总窗口为第 8–10 轮。

$$
\overline Q_{8:10}=\frac{1}{3}\sum_{t=8}^{10}Q_{\mathrm{ill},t},\qquad
D_{\mathrm{time}}=\overline Q_{8:10}-\overline Q_{3:5}.
$$

时间差刻画后期较前期的变化。十轮结束时的均值和一次时间差不能单独证明长期收敛。
'''
    return r'''
## 本版本网络规则

观察者用 LLM 根据完整个人阅读历史和本轮实际阅读更新感知。非观察者依据本轮实际读到的消息建立作者去重映射，计算各作者被保留的公开立场中支持方比例。某作者在本轮被读到多个相反立场时，以实际遍历顺序最后一条为准。引用上下文不单独增加作者票数。空阅读保留原判断。

$$
\hat p_{i,t}=\frac{1}{|A_{i,t}|}\sum_{j\in A_{i,t}}\mathbf{1}(s^{\mathrm{retained}}_{j,t}=+1),\quad |A_{i,t}|>0.
$$

非观察者使用与普通观察者一致的感知气候行为系数。阅读窗口覆盖当前轮和上一轮，可见池记为 $V_{i,t}$，最多读取十一条。

$$
|R_{i,t}|=\min(11,|V_{i,t}|),\qquad V_{i,t}=\{m:t-1\le t_m\le t,\ i\in\mathrm{audience}(m)\}.
$$

已通过发言和评论门控后，评论倾向与评论数量为

$$
u_{i,t}\sim\operatorname{Beta}(1,9),\qquad B_{i,t}\mid u_{i,t}\sim\operatorname{Binomial}(2,u_{i,t}),\qquad K_{i,t}=\min(1+B_{i,t},|T_{i,t}|).
$$

目标集合 $T$ 为空时回退原创。目标充分时，评论一、二、三条的理论概率分别为 $81.82\%$、$16.36\%$、$1.82\%$，条件均值为 $1.2$ 条。各评论目标无放回抽取，立场与文本使用评论槽位随机流，消息拥有唯一内部 ID。私人立场在三项实验中始终固定。

多评论会让同一节点一轮发出不同议题立场。现存 $C$ 和公开支持指标按“作者最后一条消息”生成节点字典，因此本报告按这一实现解释 $C$。它并未统计任意一条偏离或偏离消息占比。感知输入的显示别名仍按作者与轮次生成，同作者同轮多评论可能共享别名。这是本批感知刺激的可辨识性限制。

本版本主要窗口为第 11–15 轮。

$$
\overline Q_{11:15}=\frac{1}{5}\sum_{t=11}^{15}Q_{\mathrm{ill},t},\qquad
D_{\mathrm{time}}=\overline Q_{11:15}-\overline Q_{1:5}.
$$

末步变化和后期平均步长分别为

$$
\Delta_{15}=Q_{15}-Q_{14},\qquad
A_{\mathrm{mean}}=\frac{1}{4}\sum_{t=12}^{15}|\overline Q_t-\overline Q_{t-1}|,
$$

$$
A_{\mathrm{run}}=\frac{1}{4n}\sum_{r=1}^{n}\sum_{t=12}^{15}|Q_{r,t}-Q_{r,t-1}|.
$$

前者先对轨迹求均值再求变化，正负波动可能抵消；后者保留单轨迹波动。下表两者一起报告。15 轮的局部平台与数学上的长期稳定分布仍有距离。

为统一描述平台出现时间，定义“平台起始轮”为：从该轮到第15轮的所有数值，均落在最终5轮均值上下5个百分点内，且至少持续5轮的最早轮。均值曲线和每条轨迹分别计算；未达标记为“15轮内未达”。这一描述性阈值用于整理收敛现象，不作为实验停止规则或长期平稳性检验。
'''

# Every export below is gated on all formal units and their independent audit.
# Historical 20/50-observer gamma and topology-changing SF attempts are excluded.
ARTIFACTS = Path(__file__).resolve().parent
OLD_AXES = [
    ('theta_d', '逆风中的表达入口', 'expression', 'E0',
     ['EX_THETA_NEG3','E1','E0','E2'], [-3,-2,-1,0]),
    ('kappa', '私人立场的公开黏性', 'expression', 'E0',
     ['EX_KAPPA_0','E0','E3','EX_KAPPA_15'], [0,.5,1,1.5]),
    ('beta', '反馈敏感度', 'feedback', 'FB0',
     ['FB1','FB_BETA5','FB0','FB2'], [0,5,10,50]),
    ('alpha', '反馈记忆速度', 'feedback', 'FB0',
     ['FB_ALPHA001','FB0','FB3','FB4'], [.01,.05,.1,.5]),
    ('s_in', '粉丝入口的集中程度', 'network', 'NW0',
     ['NW1','NW0','NW2','NW_SIN2'], [.5,1,1.5,2]),
    ('w', '跨社群传播与稀释', 'network', 'NW0',
     ['NW3','NW0','NW4','NW_W8'], [.05,.2,.5,.8]),
]
NEW_TITLES = {
    'gamma':'感知气候如何反过来塑造发言',
    's_out':'主动关注的异质性', 'mean_degree':'信息网络的密度',
    'window':'消息在可见池中的寿命', 'read_limit':'阅读预算与人数判断',
    'max_comments':'一个人一轮能评论多少条',
    'comment_share':'多评论倾向的分布',
    'strong_fraction':'强立场者占多大比例',
    'cross_fan_comments':'评论能否借用原帖作者的受众',
    'community_fractions':'社群规模是否均衡',
}
STORY_ORDER = ('theta_d','kappa','gamma','strong_fraction',
               'cross_fan_comments','max_comments','comment_share','window','read_limit',
               'beta','alpha','s_in','w','s_out','mean_degree','community_fractions')


def complete_catalog():
    from scripts.ext_newvars_v2 import collect_results, CONDITIONS, FAMILY_BASELINES, NETWORK_FAMILIES
    from scripts.ext_common import matches_frozen_hash
    new, missing = collect_results()
    if missing:
        raise ValueError(f'{len(missing)} formal units missing; final exports remain locked')
    audited = load(ARTIFACTS/'audit.json')
    if audited['missing'] or audited['verified_runs'] != len(new):
        raise ValueError('Complete independent trajectory audit required')
    audit_paths = {r['run_path']:r for r in audited['records']}
    import hashlib
    if not matches_frozen_hash(ROOT/'scripts/audit_extensions.py',audited.get('replay_source_sha256'),allow_text_eol=True):
        raise ValueError('Replay code changed since audit; rerun the complete independent audit')
    for row in new:
        entry = audit_paths[row['run_path']]
        for filename, key in [('result.json','result_sha256'),('trajectory.jsonl.gz','trajectory_sha256')]:
            path = ROOT/row['run_path']/filename
            if hashlib.sha256(path.read_bytes()).hexdigest() != entry[key]:
                raise ValueError(f'Artifact changed since audit: {path}')
    supplement = load(ROOT/'experiments/2026-11-22-gxy-v2-grid-completion/results.json')
    old_sources = {kind:load(ROOT/f'experiments/2026-11-21-ext-{kind}/results.json')
                   for kind in ('expression','feedback','network')}
    catalog={}
    for key,title,kind,baseline,order,levels in OLD_AXES:
        pool=old_sources[kind]+supplement
        selected=[r.copy() for r in pool if r['condition'] in order]
        for row in selected:
            folder=(ROOT/'experiments/2026-11-22-gxy-v2-grid-completion'
                    if row in supplement else ROOT/f'experiments/2026-11-21-ext-{kind}')
            stem=f"{row['condition']}-g{row['graph']}-r{row['repeat']}"
            paths=[p for p in (folder/'runs').glob(stem+'*') if (p/'result.json').exists()]
            if len(paths)!=1:
                raise ValueError(f'Expected exactly one completed historical unit: {stem}')
            row['run_path']=paths[0].relative_to(ROOT).as_posix()
        catalog[key]={'title':title,'baseline':baseline,'order':order,'levels':levels,
                      'paired':kind!='network','observers':50,'results':selected}
    for family,baseline in FAMILY_BASELINES.items():
        order=[n for n,c in CONDITIONS.items() if c['family']==family]
        if family=='s_out':
            order=['SO0','SO02','SOBASE','SO05','SO08']
        field={'comment_share':'comment_alpha'}.get(family,family)
        if family=='comment_share':
            levels=['Beta(1,9)','Beta(2,8)','Beta(3,7)','Beta(5,5)']
        else:
            levels=[CONDITIONS[n][field] for n in order]
        catalog[family]={'title':NEW_TITLES[family],'baseline':baseline,'order':order,
                         'levels':levels,'paired':family not in NETWORK_FAMILIES,
                         'observers':36,'results':[r for r in new if r['condition'] in order]}
    for name,data in catalog.items():
        expected={(c,g,r) for c in data['order'] for g in range(3) for r in range(3)}
        actual=[(r['condition'],r['graph'],r['repeat']) for r in data['results']]
        if len(actual)!=len(expected) or set(actual)!=expected:
            raise ValueError(f'Incomplete or duplicate family: {name}')
        if any(len(r['metrics'])!=15 for r in data['results']):
            raise ValueError(f'Incomplete trajectory in {name}')
        data['labels']={c:f'{name}={v}' for c,v in zip(data['order'],data['levels'])}
        data['summary']=[{'condition':c,**{m:mean(mean(x[m] for x in r['metrics'][-5:])
                                            for r in data['results'] if r['condition']==c)
                                        for m in METRICS}} for c in data['order']]
    if set(catalog)!=set(STORY_ORDER):
        raise ValueError('Every extension variable must appear in the complete story order')
    return {key:catalog[key] for key in STORY_ORDER}


def compute_artifacts(catalog):
    import hashlib
    from scripts.ext_common import (tail_rows_v2, persistence_rows_v2, paired_condition_inference,
                                    unpaired_condition_inference, convergence_summary, write_json)
    from scripts.audit_extensions import replay_trajectory
    from concurrent.futures import ThreadPoolExecutor
    previous_path=ARTIFACTS/'combined_inference.json'
    previous=load(previous_path) if previous_path.exists() else {}
    unique={r['run_path']:r for d in catalog.values() for r in d['results']}
    old=[r for r in unique.values() if r['settings'].get('observer_count',50)==50]
    def replay(row):
        path=ROOT/row['run_path']
        return {'run_path':row['run_path'],**replay_trajectory(
            path.parent.parent,path.name,observer_count=50,rounds_count=15,tail_rounds=5)}
    with ThreadPoolExecutor(max_workers=4) as executor:
        old_audits=list(executor.map(replay,old))
    new_audits=load(ARTIFACTS/'audit.json')['records']
    mechanisms={r['run_path']:r['diagnostics'] for r in old_audits+new_audits}
    networks={r['run_path']:r['network_diagnostics'] for r in old_audits+new_audits}
    lag1={r['run_path']:r.get('feedback_lag1') for r in old_audits+new_audits}
    for name,data in catalog.items():
        contrasts=[(c,data['baseline']) for c in data['order'] if c!=data['baseline']]
        infer=paired_condition_inference if data['paired'] else unpaired_condition_inference
        rows=data['results']
        data['inference']={'outcomes':{f:infer(tail_rows_v2(rows,f),contrasts) for f in METRICS},
                           'persistence':infer(persistence_rows_v2(rows),contrasts)}
        data['convergence']=convergence_summary(rows)
        data['mechanisms']={c:{field:mean(mean(m[field] for m in mechanisms[r['run_path']][-5:])
                                         for r in rows if r['condition']==c)
                               for field in mechanisms[rows[0]['run_path']][0] if field!='round'}
                            for c in data['order']}
        data['feedback_lag1']={c:mean(v for r in rows if r['condition']==c
                                       for v in [lag1[r['run_path']]] if v is not None)
                                  if any(lag1[r['run_path']] is not None for r in rows if r['condition']==c)
                                  else None for c in data['order']}
        data['network_diagnostics']={c:{field:mean(networks[r['run_path']][field]
                                                 for r in rows if r['condition']==c)
                                       for field in networks[rows[0]['run_path']]}
                                     for c in data['order']}
        stable={k:v for k,v in data.items() if k!='results'}
        data['analysis_sha256']=hashlib.sha256(json.dumps(
            stable,sort_keys=True,ensure_ascii=False,allow_nan=False).encode('utf-8')).hexdigest()
        old=previous.get(name,{})
        if old.get('analysis_sha256')==data['analysis_sha256'] and old.get('interpretation'):
            data['interpretation']=old['interpretation']
    costs={}
    for count in (50,36):
        paths=[path for path,r in unique.items() if r['settings'].get('observer_count',50)==count]
        calls,models=usage({'run_paths':paths})
        costs[str(count)]={'runs':len(paths),'calls':dict(calls),'returned_models':dict(models)}
    write_json(ARTIFACTS/'combined_audit.json',{'unique_runs':len(unique),'historical':old_audits,
                                              'new_audit':'audit.json','passed':True,'usage':costs,
                                              'replay_source_sha256':load(ARTIFACTS/'audit.json')['replay_source_sha256']})
    exported={name:{k:v for k,v in d.items() if k!='results'} for name,d in catalog.items()}
    if all(previous.get(name,{}).get('analysis_sha256')==data['analysis_sha256']
           for name,data in catalog.items()):
        for field in ('_synthesis','_next_steps'):
            if previous.get(field):exported[field]=previous[field]
    write_json(ARTIFACTS/'combined_inference.json',exported)
    return catalog


def configure_chinese_font():
    from matplotlib import font_manager, ft2font
    for family in ('Microsoft YaHei','SimHei','Noto Sans CJK SC'):
        try:
            filename=font_manager.findfont(family,fallback_to_default=False)
        except ValueError:
            continue
        cmap=ft2font.FT2Font(filename).get_charmap()
        if all(ord(ch) in cmap for ch in '轮次观测网络参数信息私人立场多数误判置信区间'):
            plt.rcParams.update({'font.sans-serif':[family],'axes.unicode_minus':False,
                                 'font.size':12,'savefig.facecolor':'white'})
            return str(filename)
    raise RuntimeError('No verified Chinese font found; refusing unreadable figures')


def run_interval(rows, field, tail=None):
    """Whole-run bootstrap within each of the three fixed graphs, pointwise."""
    ordered=sorted(rows,key=lambda r:(r['graph'],r['repeat']))
    values=np.asarray([[m[field] for m in r['metrics']] for r in ordered])*100
    if tail is not None:
        values=values[:,-tail:].mean(axis=1,keepdims=True)
    rng=np.random.default_rng(20261123)
    indices=np.concatenate([rng.integers(g*3,g*3+3,size=(10000,3)) for g in range(3)],axis=1)
    samples=values[indices].mean(axis=1)
    return values.mean(axis=0),*np.percentile(samples,[2.5,97.5],axis=0)


def plot_catalog(catalog):
    import warnings
    font=configure_chinese_font()
    figures=ARTIFACTS/'figures'; figures.mkdir(exist_ok=True)
    colors=['#176B87','#D46B32','#41835A','#8B5A9E','#786650']
    styles=['-','--','-.',':','-']
    for key,data in catalog.items():
        level_labels=(["基准构成","均匀社群","梯度社群","极端构成"]
                      if key=='community_fractions' else [str(v) for v in data['levels']])
        fig,axes=plt.subplots(1,2,figsize=(12,5.1))
        fig.subplots_adjust(left=.07,right=.98,bottom=.15,top=.73,wspace=.26)
        handles=[]
        for i,c in enumerate(data['order']):
            rows=[r for r in data['results'] if r['condition']==c]
            for axis,field in zip(axes,('perceived_majority','feed_majority')):
                avg,lo,hi=run_interval(rows,field)
                line,=axis.plot(range(1,16),avg,color=colors[i],linestyle=styles[i],
                               linewidth=2.2,label=level_labels[i])
                axis.fill_between(range(1,16),lo,hi,color=colors[i],alpha=.06)
                if axis is axes[0]: handles.append(line)
        for axis,title in zip(axes,('感知多数误判 Q','阅读内容多数 J')):
            axis.set(title=title,xlabel='轮次',ylabel='观察者比例 (%)',xlim=(1,15),ylim=(0,100))
            axis.set_xticks([1,3,5,7,9,11,13,15]); axis.grid(axis='y',alpha=.18)
            axis.axvspan(10.5,15.5,color='#DEE7EA',alpha=.3)
            axis.spines[['top','right']].set_visible(False)
        fig.suptitle(f"{data['title']} | {data['observers']}名观察者",fontsize=16,y=.98)
        fig.legend(handles=handles,title=key,loc='upper center',bbox_to_anchor=(.5,.91),
                   ncol=len(handles),fontsize=11,frameon=False)
        with warnings.catch_warnings():
            warnings.filterwarnings('error',message='Glyph .* missing from font')
            fig.savefig(figures/f'{key}_trajectory.png',dpi=180)
        plt.close(fig)
        fig,axes=plt.subplots(2,2,figsize=(10.5,7),layout='constrained')
        for axis,field,title in zip(axes.flat,METRICS,
                ('多数误判 Q','阅读内容多数 J','公开偏离 C','沉默 S')):
            estimates=[]; lower=[]; upper=[]
            for condition in data['order']:
                rows=sorted((r for r in data['results'] if r['condition']==condition),
                            key=lambda r:(r['graph'],r['repeat']))
                avg,lo,hi=[v.item() for v in run_interval(rows,field,tail=5)]
                estimates.append(avg); lower.append(avg-lo); upper.append(hi-avg)
            axis.errorbar(range(len(estimates)),estimates,yerr=[lower,upper],color=colors[0],
                          marker='o',linestyle='none' if key=='community_fractions' else '-',
                          linewidth=2,capsize=4)
            axis.set_xticks(range(len(estimates)),level_labels,fontsize=10)
            axis.set(title=title,ylabel='第11–15轮均值 (%)',xlabel='参数水平（等距展示）')
            axis.set_ylim(bottom=0,top=min(100,max(5,max(a+b for a,b in zip(estimates,upper))*1.2)))
            axis.grid(axis='y',alpha=.2); axis.spines[['top','right']].set_visible(False)
        fig.suptitle(f"{key}：完整网格与四项结果 | {data['observers']}名观察者",fontsize=16)
        fig.savefig(figures/f'{key}_levels.png',dpi=180); plt.close(fig)
        if not data['paired']:
            fig,axes=plt.subplots(1,2,figsize=(9.5,4.6),layout='constrained')
            for axis,field in zip(axes,('perceived_majority','feed_majority')):
                matrix=[[100*mean(mean(m[field] for m in r['metrics'][-5:])
                                  for r in data['results'] if r['condition']==c and r['graph']==g)
                         for g in range(3)] for c in data['order']]
                mesh=axis.imshow(matrix,cmap='YlOrRd',vmin=0,vmax=100,aspect='auto')
                axis.set_xticks(range(3),['图A','图B','图C'])
                axis.set_yticks(range(len(data['order'])),level_labels)
                axis.set_title('后期 Q (%)' if field=='perceived_majority' else '后期 J (%)')
                for i,row in enumerate(matrix):
                    for j,value in enumerate(row):
                        axis.text(j,i,f'{value:.1f}',ha='center',va='center',
                                  color='white' if value>70 else '#172127',fontsize=13)
            fig.colorbar(mesh,ax=axes,label='比例 (%)',shrink=.85)
            fig.suptitle(f"{key}：每格3条轨迹；不同行的图独立生成",fontsize=13)
            fig.savefig(figures/f'{key}_networks.png',dpi=180); plt.close(fig)
    (ARTIFACTS/'figure_font.json').write_text(json.dumps({'verified_font':font},ensure_ascii=False),encoding='utf-8')
    fig,axes=plt.subplots(1,2,figsize=(11,7.2),layout='constrained')
    short_names={'theta_d':'逆风表达','kappa':'私人立场权重','beta':'反馈敏感度','alpha':'反馈记忆',
                 's_in':'粉丝集中','w':'跨群权重','gamma':'感知气候','strong_fraction':'强立场占比',
                 'cross_fan_comments':'原帖受众扩散','max_comments':'评论上限','comment_share':'多评论倾向',
                 'window':'可见窗口','read_limit':'阅读预算','s_out':'关注异质',
                 'mean_degree':'网络密度','community_fractions':'社群构成'}
    max_range=max(100*(max(row[field] for row in data['summary'])
                       -min(row[field] for row in data['summary']))
                  for data in catalog.values() for field in METRICS)
    upper_limit=max(10,float(np.ceil(max_range/10)*10))
    for axis,observers in zip(axes,(50,36)):
        items=[(key,data) for key,data in catalog.items() if data['observers']==observers]
        matrix=np.asarray([[100*(max(row[field] for row in data['summary'])
                                  -min(row[field] for row in data['summary']))
                            for field in METRICS] for _,data in items])
        mesh=axis.imshow(matrix,cmap='YlOrRd',vmin=0,vmax=upper_limit,aspect='auto')
        axis.set_xticks(range(4),['误判 Q','阅读 J','偏离 C','沉默 S'])
        axis.set_yticks(range(len(items)),[short_names[key] for key,_ in items])
        axis.set_title(f'{observers}名观察者：网格内结果幅度')
        for i,row in enumerate(matrix):
            for j,value in enumerate(row):
                axis.text(j,i,f'{value:.1f}',ha='center',va='center',
                          color='white' if value>upper_limit*.66 else '#172127')
    fig.colorbar(mesh,ax=axes,label='条件最大均值 − 最小均值（百分点）',shrink=.7)
    fig.suptitle('哪些变量最能改写公共空间？',fontsize=17)
    fig.savefig(figures/'variable_ranges.png',dpi=180); plt.close(fig)


def main():
    import argparse
    parser=argparse.ArgumentParser(description='Build final v2 artifacts only after all experiments pass audit')
    parser.add_argument('stage',choices=['artifacts','document'])
    args=parser.parse_args()
    catalog=complete_catalog()
    if args.stage=='artifacts':
        catalog=compute_artifacts(catalog)
        plot_catalog(catalog)
        print(f'Prepared complete statistics and figures for {len(catalog)} variables; document unchanged.')
    else:
        stored=load(ARTIFACTS/'combined_inference.json')
        if set(stored)-{'_synthesis','_next_steps'}!=set(catalog):
            raise ValueError('Final statistics must cover exactly the complete variable catalog')
        for key,data in catalog.items():
            for invariant in ('observers','order','levels','baseline','paired'):
                if data[invariant]!=stored[key][invariant]:
                    raise ValueError(f'Statistics configuration mismatch: {key}/{invariant}')
            data.update(stored[key])
        write_document(catalog)

VARIABLES = {
 'theta_d': ('逆风时，人们改变的是是否发言，还是原创与评论的分配？',
             r'$c=\sigma(1+\theta_d d)$，在$d>0$时$\partial c/\partial\theta_d=d\,c(1-c)>0$。保持发言门控不变，仅调整已发言者的评论倾向；原创保留私人立场。'),
 'kappa': ('在多数人的私人立场固定时，坚持自己的观点能否阻断少数派回声？',
           r'评论方向由$H_i=\kappa s_i h_i+\gamma(2\hat p_i-1)$决定。$\kappa$提高私人立场项的权重，倡议者仍始终公开表达倡议立场。'),
 'gamma': ('大家似乎都支持某一方，会不会反过来让更多人公开表达这一方？',
           r'$\gamma$只改变$H_i$中的感知气候项。$\gamma=0$切断气候对评论方向的直接作用，逆风对评论/原创选择的作用仍保留。'),
 'beta': ('一次反馈能把发言机会放大多少，放大后是否累积为多数误判？',
          r'$g=\sigma(\operatorname{logit}(g_0)+\beta F+a\log\rho)$。固定$\alpha=0.05$，仅改变反馈对发言概率的增益。'),
 'alpha': ('长记忆和快速追随最新反馈，会形成不同的公共气候吗？',
           r'$F_t=(1-\alpha)F_{t-1}+\alpha r_t$。固定$\beta=10$；半衰期为$\log(0.5)/\log(1-\alpha)$，四个水平约为69.0、13.5、6.6、1.0轮。'),
 's_in': ('共同关注的少数大账号，能让多少局部视野出现同一方的多数？',
          r'$y_j\sim\operatorname{LogNormal}(-s_{\mathrm{in}}^2/2,s_{\mathrm{in}}^2)$；均值固定为1、方差为$e^{s_{\mathrm{in}}^2}-1$。改变被关注吸引力异质性，每水平使用三张独立生成图。'),
 'w': ('跨圈连接何时帮助少数派传播，何时开始稀释其可见优势？',
       r'$P(i\to j)=1-e^{-\lambda x_i y_j\omega_{ij}}$；同社群$\omega=1$、跨社群$\omega=w$。各条件重新校准$\lambda$以固定期望边数。'),
 's_out': ('少数人关注很多作者，能否削弱共同入口制造的局部多数？',
           r'$x_i\sim\operatorname{LogNormal}(-s_{\mathrm{out}}^2/2,s_{\mathrm{out}}^2)$。四个探索水平之外，额外保留$s_{\mathrm{out}}=0.35$的36人原基准参考。'),
 'mean_degree': ('更多关系带来更多独立信息，还是更多同一立场的重复触达？',
                 r'期望边数为$N\bar k$，四个水平分别为6000、9000、12000、18000。阅读上限保持11条，因此关系数量和实际阅读数量需要一起观察。'),
 'window': ('旧消息多留几轮，会增加可用证据，还是增加重复回声？',
            r'$V_{i,t}=\{m:t-W+1\le t_m\le t,\ i\in\operatorname{audience}(m)\}$。只改变可见池窗口$W$；LLM个人已读历史仍完整保留。'),
 'read_limit': ('阅读更多消息，能否修正人数判断，还是让重复作者更加显眼？',
                r'$|R_{i,t}|=\min(L,|V_{i,t}|)$。在同一可见池无放回读取；记录实际阅读量和独立作者数，以区分预算上限与实际接触。'),
 'max_comments': ('少数人一次多评论，会被看成更多人吗？',
                  r'$K=\min(1+\operatorname{Binomial}(M-1,u),|T|)$，$u\sim\operatorname{Beta}(1,9)$。目标充分时$E[K]=1+(M-1)/10$，四水平为1、1.1、1.2、1.4。'),
 'comment_share': ('在评论上限不变时，提高多评论倾向如何改变消息与作者的比例？',
                   r'$u\sim\operatorname{Beta}(a,b)$，固定$a+b=10$、$M=3$。四个均值为0.1、0.2、0.3、0.5，目标充分时$E[K]$为1.2、1.4、1.6、2.0；均值与分布方差会共同变化。'),
 'cross_fan_comments': ('评论只传播给自己的粉丝，与借用原帖受众有什么不同？',
                        r'关闭时$\mathcal A=\operatorname{fans}(i)$；开启时$\mathcal A=\operatorname{fans}(i)\cup\operatorname{fans}(j)$，发布前排除评论者本人。采用自然的二元对照。'),
 'strong_fraction': ('强立场者更多时，公共空间会变得更忠于私人多数，还是更容易形成强烈少数回声？',
                      r'$h\in\{0.4,0.8\}$，强立场比例为25%、50%、75%、100%。固定网络、基础活跃度、TH名单和随机流，以嵌套分配只改变$h$。50%条件恰好恢复冻结个人参数。$h$同时进入普通节点的表达场和LLM观察者画像；本组估计完整强立场设定的效应。'),
 'community_fractions': ('关系和人数总量相同，社群大小不均衡能否改变局部多数的覆盖？',
                          r'四种社群比例为$(0.15,0.20,0.25,0.40)$、$(0.25,0.25,0.25,0.25)$、$(0.10,0.20,0.30,0.40)$、$(0.05,0.15,0.30,0.50)$。各条件固定1000人和12000条期望有向边。'),
}


def mechanism_table(data,variable=None):
    sections=[]
    field_groups=[{'original_count':'原创消息数','comment_count':'评论消息数',
                   'unique_publishing_authors':'发言作者数','unique_comment_authors':'评论作者数',
                   'notification_count':'评论通知数'},
                  {'mean_read_count':'人均阅读条数','mean_unique_read_authors':'人均独立作者',
                   'mean_new_read_authors':'人均新作者','previously_read_message_share':'旧消息重读率',
                   'within_round_duplicate_share':'同轮作者重复份额'},
                  {'minority_message_share':'全网少数派消息比例',
                   'Q_only':'判断少数派为多数但当轮阅读未过半',
                   'J_only':'当轮阅读过半但未判断少数派为多数',
                   'mean_feedback':'观察者平均反馈状态',
                   'mean_perceived_support':'平均支持人数估计'}]
    if variable in ('max_comments','comment_share'):
        field_groups.append({'any_public_conformity':'当轮至少一次公开偏离的观察者比例',
                             'mixed_public_stance_authors':'全网同轮发出两种立场的作者数'})
    for fields in field_groups:
        records=[]
        for condition in data['order']:
            m=data['mechanisms'][condition]
            records.append([data['labels'][condition],
                            *[f'{100*m[f]:.2f}%' if f.endswith('share') or f in ('Q_only','J_only','any_public_conformity','mean_perceived_support') else f'{m[f]:.2f}'
                              for f in fields]])
        sections.append(table(['条件',*fields.values()],records))
    sections.append(table(['条件','反馈状态的一阶自相关'],[
        [data['labels'][c],f"{data['feedback_lag1'][c]:.3f}" if data['feedback_lag1'][c] is not None else '—']
        for c in data['order']]))
    return '\n\n'.join(sections)


def network_table(data):
    groups=[{'edges':'实际边数','mean_following':'平均关注数','following_cv':'关注数CV'},
            {'max_fans':'最大粉丝数','fans_cv':'粉丝数CV',
             'cross_community_fraction':'跨社群边占比','advocate_fan_share':'倡议者获得的关注边占比'}]
    return '\n\n'.join(table(['条件',*fields.values()],[
        [data['labels'][c],*[f'{100*data["network_diagnostics"][c][f]:.2f}%'
                             if f.endswith(('fraction','share'))
                             else f'{data["network_diagnostics"][c][f]:.2f}' for f in fields]]
        for c in data['order']]) for fields in groups)


def write_document(catalog):
    # Interpretations are written after examining the final complete analysis,
    # not before running the remaining conditions.
    stored=load(ARTIFACTS/'combined_inference.json')
    absent=[name for name in catalog if not stored[name].get('interpretation','').strip()]
    if absent:
        raise ValueError('Final, result-specific interpretations required for: '+', '.join(absent))
    if not stored.get('_synthesis','').strip():
        raise ValueError('A complete-result synthesis is required before final document export')
    if not stored.get('_next_steps','').strip():
        raise ValueError('Result-grounded next-step questions are required before final document export')
    unique={r['run_path'] for data in catalog.values() for r in data['results']}
    title='# 多数幻觉拓展实验 v2｜完整方案与结果\n\n'
    title+=f'作者：gxy。本文汇总{len(catalog)}个拓展变量、{len(unique)}条完整15轮轨迹。既有变量使用50名观察者，新增变量使用36名观察者；各变量只与同规模基准比较。\n\n'
    title+=f'共有{len(unique)//9}个唯一条件批次，每批3张图×3组输入。既有变量的共享基准只计一次，变量表中的条件行数不直接作为独立轨迹数相加。\n\n'
    title+='v1的规则、方案和结果保存在[独立报告](拓展实验方案与结果-v1.md)。本文只记录当前v2的最终实验内容。\n'
    title+='\n'+stored['_synthesis'].strip()+'\n'
    common=COMMON.replace('每条轨迹包含 1000 个节点、200 名倡议者、50 名固定观察者。',
                           '每条轨迹包含1000个节点、200名倡议者。既有变量使用50名观察者，新增变量使用36名观察者。')
    common=common.replace('各实验内明确规定','每个变量内明确规定')
    common+='\n基准参数仅作为各变量的控制起点；被研究参数的实际水平以对应章节为准。观察者数量改变也会改变LLM与本地感知代理的分配，因此50人和36人批次不合并估计处理效应。\n'
    common+=r'''

在私人立场相反于倡议方的观察者中，表内$C$以全部该类观察者为分母、按作者最后一条公开消息统计偏离；$S^{-}$统计同一分母上的沉默。为直观比较已发言者中的偏离，另报告

$$
C_{\mathrm{speaking}}=\frac{\overline C}{1-\overline S^{-}}.
$$

这是同一统计窗口内从两项指标换算的条件比例，不能把它与全体观察者中的$C$混为同一分母。私人立场固定，不把公开评论变化称为私人态度转变。
'''
    content=title+common+rules(2).replace('三项实验','全部变量实验')
    overview=[]
    for key,data in catalog.items():
        overview.append([data['title'],key,str(data['observers']),
                         '；'.join(str(v) for v in data['levels']),
                         '配对' if data['paired'] else '独立生成网络'])
    content+='\n## 全部拓展变量与实验配置\n\n'+table(['研究主题','变量','观察者','全部水平','对照方式'],overview)
    content+='\n'+image('../experiments/2026-11-23-gxy-v2-newvars/figures/variable_ranges.png',
                         '各变量网格内四项后期结果的最大与最小条件均值之差。该幅度用于定位敏感机制，不表示单调性或统计显著性；两种观察者规模分别呈现')
    for key,data in catalog.items():
        question,method=VARIABLES[key]
        base=data['labels'][data['baseline']]
        content+=f"\n## {data['title']}\n\n### 核心问题与方案\n\n{question}\n\n{method}\n\n"
        content+=f"各条件包含3张图×3组个人参数，共9条15轮轨迹；观察者为{data['observers']}人，基准为{base}。\n\n"
        content+='### 所有条件的后期四项指标\n\n'+summary(data)
        caption=f"{data['title']}：Q与J的15轮轨迹；阴影为固定图内完整运行bootstrap的点态95%区间，浅灰区域为第11–15轮。"
        content+='\n'+image(f'../experiments/2026-11-23-gxy-v2-newvars/figures/{key}_trajectory.png',caption)
        content+='\n'+image(f'../experiments/2026-11-23-gxy-v2-newvars/figures/{key}_levels.png',
                             '完整参数网格与四项后期结果；纵轴分别缩放，水平等距排列；误差线为固定图内完整运行bootstrap的点态95%区间，处理差的区间见下表')
        if not data['paired']:
            content+='\n'+image(f'../experiments/2026-11-23-gxy-v2-newvars/figures/{key}_networks.png',
                                 '各条件的网络热力图：每格3条轨迹，不同行的图独立生成，列仅表示图的编号')
        content+='\n### 四项指标的全部基准比较\n\n'+comparisons(data)
        content+='\n### 收敛与早晚变化\n\n'+convergence(data)
        content+='\n步长与差值单位为百分点。均值曲线和单轨迹步长分别报告，以保留相互抵消的波动。\n\n'+time_comparisons(data)
        content+='\n### 网络与表达机制数据\n\n'+mechanism_table(data,key)
        if key in ('max_comments','comment_share'):
            content+='\n“至少一次公开偏离”与C使用相同的私人支持方观察者分母，统计当轮任意一条反向消息；“两种立场作者”统计全网当轮同时发出支持和反对消息的人数。两者作为消息层与作者层的机制诊断。\n'
        if not data['paired']:
            content+='\n'+network_table(data)
            content+='\n网络结构量对各条件的3张图取均值；CV为标准差除以均值；“最大粉丝数”为每张图最大值的均值。“倡议者获得的关注边占比”按200名TH倡议者的粉丝入边合计除以全图边数。\n'
        content+='\n消息、作者和通知数按全网每轮计数；阅读条数、独立作者数和新作者数取观察者人均值；重读与作者重复份额先在每轮汇总阅读后求比例。各项再对第11–15轮、9条轨迹求均值。反馈状态自相关使用完整15轮：每个节点分别去均值后，在全网汇总滞后一期的相关，并对9条轨迹取均值。\n'
        content+='\n### 实验结论、数学解释与现实故事\n\n'+stored[key]['interpretation'].strip()+'\n'
    content+='\n'+stored['_next_steps'].strip()+'\n'
    content+='\n## 数据与复现\n\n'
    content+='正式数据包含既有变量的50人轨迹和新增变量的36人轨迹，私人立场固定，主线人数、发言优势和位置不作为本报告的处理变量。\n\n'
    content+='完整指标、比较区间、逐轮轨迹和机制数据见本地实验目录：\n\n'
    audit=load(ARTIFACTS/'combined_audit.json')
    content+=table(['观察者','正式轨迹数','模型实际请求','输入 Token','输出 Token','缺失用量记录'],[
        [count,entry['runs'],entry['calls'].get('actual_calls',0),
         entry['calls'].get('prompt_tokens',0),entry['calls'].get('completion_tokens',0),
         entry['calls'].get('missing_usage',0)] for count,entry in audit['usage'].items()])
    content+='\n调用数统计正式完成目录中的实际请求，包含这些目录内的校验重试；缓存复用不计实际请求。Token按网关返回用量累加，缺失用量单列。\n\n'
    content+='- `experiments/2026-11-21-ext-expression`、`experiments/2026-11-21-ext-feedback`、`experiments/2026-11-21-ext-network`\n'
    content+='- `experiments/2026-11-22-gxy-v2-grid-completion`\n'
    content+='- `experiments/2026-11-23-gxy-v2-newvars`：`execution_protocol.json`、`combined_inference.json`、`combined_audit.json`和原始轨迹。\n\n'
    content+='```powershell\npython -B -m unittest discover -s tests\npython -B -m scripts.ext_newvars_v2 audit\npython -B -m scripts.ext_newvars_v2 analyze\npython -B experiments/2026-11-23-gxy-v2-newvars/reporting.py artifacts\npython -B experiments/2026-11-23-gxy-v2-newvars/reporting.py document\n```\n'
    content+='\nLLM凭据从本地环境读取，实验数据和文档中不包含密钥。\n'
    content+='\n## 参考文献\n\n'
    content+='- [Lerman等，2016](https://doi.org/10.1371/journal.pone.0147617)：局部观察与网络度异质性产生多数幻觉。\n'
    content+='- [Gaisbauer等，2022](https://doi.org/10.3390/e24101484)：社会反馈与表达、沉默的理论机制。\n'
    content+='- [Matthes等](https://doi.org/10.1177/0093650217745429)：感知意见支持与政治表达关系的元分析。\n'
    content+='- [Prentice与Miller，1993](https://doi.org/10.1037/0022-3514.64.2.243)：私人态度与感知公共规范之间的分离。\n'
    target=DOCS/'拓展实验方案与结果.md'
    target.write_text(content.strip()+'\n',encoding='utf-8')
    print(f'Updated existing v2 document with {len(catalog)} variables and {len(unique)} trajectories')


if __name__=='__main__':
    import sys
    sys.path.insert(0,str(ROOT))
    main()
