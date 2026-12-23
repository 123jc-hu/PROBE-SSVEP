# PROBE-SSVEP

[English](README.md) | 中文

**PROBE：基于先验的在线贝叶斯外推，用于频段外命令的零校准 SSVEP 解码**（论文审稿中）的代码和每名被试的结果。

把 SSVEP 脑机接口的命令集扩展到已录制频段之外时，新用户不提供校准数据，其他用户也没有在新频率上提供过数据。外推到频段外的模板在基频上准确，在高次谐波上不准确，因此 PROBE 把它们视为不确定的。它有三个模块：

| 模块 | 阶段 | 作用 | 文件 |
|---|---|---|---|
| **UPE**，带不确定性的先验外推 | 离线，用其他用户的数据 | 为每个命令的谐波响应建立高斯群体先验；均值在已见命令上为其他用户谐波增益的平均，在新命令上沿频率直线外推；新命令上的方差由已录制频段内的伪外推估计 | `probe/prior.py` |
| **BTA**，贝叶斯模板适应 | 在线，无标签 | 把这一先验加到宿主解码器 OAECA 的模板系数上 | `probe/bta.py` |
| **MLS**，边际似然打分 | 在线，从第一个试次起 | 用试次在先验下的边际似然为每个命令打分，并从会话中的无标签试次学习用户的偏差，其中一部分为所有命令共有；标准化后与宿主得分相加 | `probe/mls.py` |

调用示例见[英文 README](README.md#use)。

## 内容

| 路径 | 内容 |
|---|---|
| `probe/` | 三个模块、宿主（`oaeca.py`、`oacca.py`、`fbcca.py`）、其他对照方法（`online_ls.py`、`transfer.py`、`pilot.py`）、数据读取（`datasets.py`、`preprocess.py`）和 ZOOB 评测协议（`protocol.py`） |
| `experiments/` | 论文的各项实验，以及由预测生成表、统计和图的脚本 |
| `results/` | 每名被试在每种条件下的准确率和 ITR（`*.csv`），以及由此生成的表、统计和图 |
| `splits/` | Benchmark、BETA 的 10 折被试划分 |
| `tests/` | 合成数据上的测试：训练不含新命令和测试被试，不使用之后的采样点和试次，MLS 及其后验与直接计算的高斯结果一致，BTA 的两种极限情形 |

## 重现表和图

仓库中已有每名被试的结果，这一步不需要 EEG 数据，不到一分钟即可完成：

```bash
pip install -r requirements.txt
python experiments/tables.py         # results/tables/*.tex：表 3–6 和补充材料表 S3–S20
python experiments/statistics.py     # results/statistics.md：正文引用的计数、范围和校正后的 p 值
python experiments/figures.py        # results/figures/*.pdf：图 2–7
python -m pytest tests
```

`results/main.csv`、`baselines.csv`、`ablations.csv`、`demonstration.csv` 的列依次为数据集、窗长（s）、划分、被试、指标，之后每种方法一列。指标包括：新命令在前 40 次呈现（`new_early`）、之后（`new_rest`）和整个会话（`new_all`）的准确率，已见命令的准确率（`seen_all`），整个会话（`itr`）和前 40 次呈现（`itr_early`）的 ITR，以及前 40 次呈现中新命令试次被判为已见命令的比例（`new_as_seen_early`）。`session.csv`、`commands.csv` 是每 20 次呈现的新命令准确率和每个命令的准确率（图 2、图 3），`accepted.csv` 是更新 MLS 先验的试次，`phase.csv`、`frozen_templates.csv`、`calibration.csv`、`templates.csv`、`prior_variance.csv` 是 `mechanism.py` 的输出。

## 运行实验

| 脚本 | 内容 | 论文位置 |
|---|---|---|
| `main.py` | PROBE 及其变体（固定 MLS、δ=0、真实标签、得分不含方差、递减权重、融合权重、实测噪声），FBCCA、OACCA、OAECA 单独使用和加入 MLS，PILOT | 表 3、表 5、表 6，图 2–5，S3、S4、S7、S8、S10、S11 |
| `baselines.py` | 在线 msCCA、msTRCA、TDCA（也加入 BTA 和 MLS），tt-CCA，ott-CCA，CSSFT | 表 3，图 4，S9 |
| `ablations.py` | MLS 得分的组成部分，所用谐波，频段内方差，宿主使用真实标签，源被试数 | 表 4，S5、S6、S11、S14 |
| `demonstration.py` | 用不属于命令的闪烁做示教 | S13 |
| `mechanism.py` | 外推模板的相位与准确率，先验方差与新用户偏差的对比，先验的各项方差 | 6.3 节，图 6、图 7，S6、S7 |
| `timing.py` | 计算耗时 | 6.6 节，S12 |
| `summarize.py` | 把前四个脚本的预测汇总为 `results/*.csv` | |

```bash
export SSVEP_RAW=/path/to/raw SSVEP_CACHE=/path/to/cache     # 默认 data/raw 和 data/cache
python experiments/main.py 16                                # 16 个进程
python experiments/main.py 16 UCSD                           # 只跑一个数据集
```

已完成的被试会跳过，中断后可以直接重新运行。全部实验在 24 线程 CPU 上需要很多个小时，建议先跑最快的 UCSD。不需要 GPU。

## 数据

6 个数据集都是公开的，本仓库不再分发。来源和 `$SSVEP_RAW` 下的文件位置见[英文 README](README.md#data)。

Wearable 数据集中，说明文档标为湿电极的索引实际表现为干电极，反之亦然；`probe/datasets.py` 采用更正后的对应关系。

## 第三方代码与许可

* `probe/oacca.py` 依照 Wong 等的 OACCA MATLAB 代码（https://github.com/edwin465/SSVEP-OACCA，commit `50892d9`），GNU GPL v3.0。
* `probe/online_ls.py` 是 Wang 等的在线 msCCA、msTRCA、TDCA MATLAB 代码的 Python 移植（https://github.com/pikipity/Online-Adaptation-Framework-of-CA-based-SSVEP-Spatial-Filtering-Methods，commit `b87ac31`），MIT 许可，Copyright (c) 2026 Ze Wang，见 `LICENSE-online-adaptation-framework`。

本仓库采用 GNU GPL v3.0（`LICENSE`）。数据集归其作者所有，使用时遵守各自的条款。
