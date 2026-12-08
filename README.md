# Who is in the Majority? 多数幻觉复现与拓展实验

<p align="center">
  <b>为什么少数人的意见会被当成多数人的声音?</b><br>
  2024 美国大选场景下"多数幻觉"(majority illusion)的智能体仿真复现与拓展实验<br>
  中国科学技术大学《复杂系统分析》课程项目 · 刘若凡、龚夏瑜、邹佳怡、王梓童
</p>

## 项目简介

在真实支持者始终占多数的模拟社区(N=1000)中,少数派倡议者(200 人)通过**人数、网络位置、发言积极性**三类操纵,让普通成员误以为倡议者才是多数。网络决定信息来源,LLM 观察者估计社区多数派占比,行为概率决定发言/评论/沉默,形成"网络—信息流—多数感知—公开表达"的动态回路。

主要结果:倡议者位置 TH 比 TL 的末三轮误判高 7.5 个百分点(Holm p=0.1172,方向一致未达显著);人数与发言积极性存在强正向交互(108 条批次三项对比 Holm p=0.0117,24%+ρ6 时误判约 63–78%);v2 十六变量网格(540 条 15 轮轨迹)显示私人立场黏性 κ 是最有力的纠偏杠杆(κ 0→1.5,误判 82.13%→17.82%)。

## 文档导航

| 文档 | 内容 |
|---|---|
| [docs/设计文档.md](docs/设计文档.md) | 整体设计:网络/节点/行为/感知模型、参数依据、指标、架构 |
| [docs/实验记录.md](docs/实验记录.md) | 实验过程与全部结果(主实验一/二、v1/v2 拓展、探索实验) |
| [docs/代码与产物说明.md](docs/代码与产物说明.md) | 代码组织、预设用法、产物归档约定 |
| [docs/答辩内容与产物代码对应.md](docs/答辩内容与产物代码对应.md) | 答辩 PPT 与代码/产物的一一对应 |
| [docs/实验答辩.pdf](docs/实验答辩.pdf) | 答辩演示文稿 |

## 快速开始

```powershell
git clone git@github.com:violet0630/Who-is-in-the-majority.git
cd Who-is-in-the-majority
python -m pip install -e ".[experiments]"
```

**离线跑通任意实验**(观察者本地计数,不需要 API 密钥):

```powershell
python -m scripts.run_experiment run configs/experiments/main1-position.json --output experiments/demo
python -m scripts.run_experiment analyze configs/experiments/main1-position.json experiments/demo
```

**真实 LLM 观察者**:复制 `.env.example` 为 `.env` 填入密钥与网关地址,运行命令加 `--llm`。所有实验(主实验一/二、三项拓展、v2 十六变量网格)都由同一运行器驱动,改一份 `configs/experiments/*.json` 预设即可复现或拓展(预设字段见代码与产物说明)。

**测试**:

```powershell
python -m pytest tests/
```

## 仓库结构

```
majority/     框架包:网络、行为、感知、仿真、分析(参数全部经配置注入)
configs/      实验配置:study/rules_v2/initialized + experiments/ 预设
scripts/      唯一运行器 run_experiment.py
experiments/  实验产物归档(冻结协议、轨迹、调用日志、结果与报告)
docs/         文档与答辩材料
tests/        离线测试
```

## 实验与产物一览

| 实验 | 条件/轨迹 | 主要结果 | 产物 |
|---|---|---|---|
| 主实验一:位置 | TH/TL/U0,27 条 | TH−TL +7.5pp,Holm p=0.1172 | experiments/2026-11-16 |
| 主实验一补充 | 63 条 | +4.92pp,p=0.1441;16/21 组为正 | experiments/2026-11-21-gxy-exp1 |
| 主实验二 v1 | 4k×3ρ,108 条 | +37.01/+19.81/+23.04pp,Holm p=0.0117 | experiments/2026-11-21-gxy-main2 |
| 主实验二 v2 | 36 条 | +47.33/+24.39/+42.89pp(描述性) | experiments/2026-11-25-main2-v2 |
| 探索实验三(均值广播) | 36 条 | +53.04/+28.56/+44.67pp;最高 78.44% | experiments/2026-11-28-main2-observer-mean |
| v1 三项拓展 | 108 条 | 全部未达显著 | experiments/2026-11-20-ext-* |
| v2 十六变量网格 | 60 条件,540 条 | κ:82.13%→17.82%;θd、强立场、评论借道通过校正 | experiments/2026-11-21/22/23 各目录 |

完整结果、统计口径与审计纪律见 [docs/实验记录.md](docs/实验记录.md)。

## 已知缺口

wzt 的"记忆比例法对照"批次(36 条轨迹、0 次 API)只保存在王梓童本地,未入库;数字已记录在实验记录第六节,待补充归档。

## 许可证

[MIT](LICENSE)
