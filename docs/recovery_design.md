# 自主恢复（A11）详细设计

| 项 | 内容 |
|----|------|
| 状态 | 草案 v0.1；未编码 |
| 前置 | [`stress_design.md`](stress_design.md) S1（当前压力水平）、[`respiration_hrv_design.md`](respiration_hrv_design.md) R0–R2（门控 HR / RMSSD）、[`eye_applications_design.md`](eye_applications_design.md) §4（窗口与标签） |
| 范围 | 在一段**已标记的用力或紧张结束之后**，估计心率与 RMSSD 回到事件前水平所需的时间 |
| 性质 | 研究原型，不是医疗器械；不是自主神经病变、恢复能力或心血管风险评分 |

> 全部计算在本机完成。`fusion/config.py` 里的 `LoadConfig.recovery_s` 只决定任务协议休息块有多长，本文测量的是另一件事。

---

## 1. 背景与目标

### 1.1 现状

| 已有 | 它回答的问题 | 它不回答的问题 |
|------|----------------|----------------|
| `StressModel` | 这一窗相对基线紧不紧张 | 紧张结束后多久下来 |
| `LoadModel` | 投入高不高、负荷高不高 | 休息块里生理有没有回去 |
| `FatigueModel` | 眼动上困不困 | 与一次心算后的心率回落无关 |
| 窗口特征 `hr_gated`、`rmssd` | 每 5 s 一个点 | 没有“事件 → 回落”的对象 |

### 1.2 目标

给定事件结束时刻 \(t_e\)，在之后最多 180 s 内输出：

| 字段 | 含义 |
|------|------|
| `hr_return_s` | 门控心率回到事件前中位数 ± 带宽，并保持 15 s 的时刻距 \(t_e\) 的秒数；未回到则为空 |
| `rmssd_return_s` | 同样规则用于 RMSSD（方向相反：回升到事件前水平） |
| `returned` | 两者里至少心率回到，且该段覆盖率合格 |
| `coverage` | 恢复窗内有效窗口占比 |
| `reasons` | 覆盖不足、说话、运动、基线不可用 |

界面文案用“这段结束之后，心率用了约 N 秒回到开始前”，不用“恢复良好 / 自主神经差”。

### 1.3 非目标

- 不估计压力反射灵敏度、心率恢复的临床分级（运动心肺试验的 HRR1）
- 不用一次恢复时间推断体质或疾病
- 不在没有事件标记时从压力曲线里自动“猜峰值”
- 不把恢复分数写进疲劳或压力模型的权重

### 1.4 原则

1. **先有事件，再算恢复。** 事件来自 `task_segment` 的 `phase=end`，或用户按键“开始休息”。没有标记就输出 `no_event`。
2. **对照是这段自己的事件前 60 s**，不是全天基线。全天基线个体差太大，会把“今天本来就快”说成“没恢复”。
3. **失败可见。** 恢复窗覆盖率 &lt; 0.6、说话占比过高、或事件前有效点 &lt; 6，结果为 `None`。
4. **纯函数。** `recovery_from_series(...)` 只吃时间和数值，不碰摄像头。

---

## 2. 能力范围

| 能力 | 预期 | 不承诺 |
|------|------|--------|
| 心算或冷加压之类短时负荷之后，心率回落比继续负荷更短 | 同一人、同一套设置下可比较 | 跨人秒数常模 |
| 覆盖率不够时拒绝输出 | 单测可构造 | 用上一次的秒数填空 |

合成序列验收：阶跃升高后按指数回到基线，`hr_return_s` 落在真值 ± 10 s。噪声大到覆盖率不够时必须是 `None`。

---

## 3. 架构

```
fusion/states/recovery.py    # 纯函数 + RecoveryTracker
fusion/config.py             # RecoveryConfig
scripts/fusion_realtime.py   # 可选 --recovery；事件来自标签或按键
scripts/stress_protocol.py   # S2 落地后，块结束自动成为事件（A11 不实现该脚本）
tests/fusion/test_recovery.py
```

依赖方向：`recovery.py` 只读窗口行或等长序列，不 import `StressModel`。压力协议负责写 `task_segment`；恢复模块只消费它。

实时路径：`fusion_realtime` 已每 5 s 产生 `hr_gated` 与 `rmssd`。`RecoveryTracker` 保存最近 4 分钟的点。出现事件时调用纯函数，把 `RecoveryEstimate` 写入 `windows.csv` 的状态列，并在面板上保持到下一次事件或 180 s 结束。

---

## 4. 算法

### 4.1 输入

每个点：`t`、`hr`、`rmssd`、`hr_cov`、`rmssd_cov`、`speech_ratio`、`motion_ratio`。缺失值保持 `None`，不当作 0。

### 4.2 事件前参照

参照不是休息开始前的那一分钟（那一分钟往往还在用力）。参照是**应激分段开始之前**的 60 秒：`[ref_end - 60 s, ref_end)`，`ref_end` 为该分段的开始时刻。

实时里按 `r` 时没有分段起点，就跳过按键前的 60 秒，用再往前的 60 秒作参照。

取该窗内覆盖率 ≥ 0.6 的点。

- 有效心率点 &lt; 6 → `reasons += ["pre_hr_short"]`，心率结果为空
- 心率参照 = 这些点的中位数 `hr_pre`
- 带宽 = `max(3 bpm, 0.5 * 1.4826 * MAD)`，避免 MAD 为 0 时永远到不了
- RMSSD 同样处理；事件前 RMSSD 点不足则只报告心率

### 4.3 回到带宽

从 \(t_e\) 起向后看，最多 `horizon_s`（默认 180）。

心率“回到”：存在时刻 \(t\)，使得 \([t,\, t+hold_s]\) 内每个有效点都满足 \(|hr - hr_pre| \le band\)，且这段有效点 ≥ 2。`hr_return_s = t - t_e`。取最早的 \(t\)。

RMSSD“回到”：有效点 ≥ `rmssd_pre - band`（只要求回升到事件前水平附近，不要求不超过）。若事件期间 RMSSD 本来就没有低于参照，`rmssd_return_s = 0` 且 `reasons += ["rmssd_not_depressed"]`，避免把“没有掉”说成“瞬间恢复很好”以外的故事——界面此情况显示“这段里 RMSSD 没有明显下降”，不显示 0 秒。

### 4.4 拒绝

恢复窗 \([t_e, t_e+horizon_s]\)：

- 心率有效占比 &lt; `min_coverage` → 心率结果为空，`low_coverage`
- 说话占比 &gt; `max_speech_ratio` → 两者都空，`speech`
- 运动占比 &gt; `max_motion_ratio` → 两者都空，`motion`
- 到 horizon 仍未进入保持段 → 结果为空，`not_returned`（与测量失败分开，面板写“3 分钟内尚未回到事件前”）

`not_returned` 仍然是一次有效观测，置信度按覆盖率给；`low_coverage` 不是观测。

### 4.5 输出

```text
RecoveryEstimate
  event_t: float
  hr_return_s: float | None
  rmssd_return_s: float | None
  hr_pre: float | None
  status: "returned" | "not_returned" | "rejected" | "no_event"
  coverage: float
  reasons: list[str]
  model: "recovery_v1"
```

不输出单一 0–100 恢复分。两个秒数已经可解释；合成一个分会把“没回到”和“没测到”混在一起。

---

## 5. 配置

挂到 `FusionConfig.recovery`：

| 字段 | 默认 | 含义 |
|------|------|------|
| `pre_s` | 60 | 事件前参照窗 |
| `horizon_s` | 180 | 最长观察 |
| `hold_s` | 15 | 必须维持的时间 |
| `min_pre_points` | 6 | 事件前最少有效点 |
| `min_coverage` | 0.6 | 恢复窗覆盖率 |
| `hr_band_bpm` | 3 | 带宽下限 |
| `max_speech_ratio` | 0.25 | 与呼吸率门一致 |
| `max_motion_ratio` | 0.30 | 与呼吸率门一致 |

---

## 6. 事件从哪来

| 来源 | 何时可用 |
|------|----------|
| `labels.jsonl` 里 `kind=task_segment` 且 `detail.phase=end` | 压力协议 S2 或现有 `task_protocol.py` 的块结束 |
| 实时按键 `r` | `fusion_realtime.py --recovery`：用户自己标记“从现在起算休息” |
| 会话开始后的自动猜测 | **不用** |

按键记一条 `LabelRecord(kind="task_segment", value="recovery", detail={"phase": "start"})`。恢复模块把这条的 `t` 当作 \(t_e\)。同一时间只跟踪一段；新事件到来时，上一段若未结束则标 `truncated`。

---

## 7. 界面与存储

`fusion_realtime.py --recovery` 在右侧增加两行：心率回落、RMSSD 回升。无事件时写“按 r 标记休息开始”。字体继续走现有 Pillow 中文路径。

`windows.csv` 在事件完成后的那一行写入 `hr_return_s`、`rmssd_return_s`、`recovery_status`。不要每 5 s 重复刷同一个秒数造成假趋势；未完成前这些列为空。

---

## 8. 测试

`tests/fusion/test_recovery.py`，不需要摄像头。

| 用例 | 期望 |
|------|------|
| 心率 +20 bpm，30 s 后线性回到参照并保持 | `hr_return_s` 在 30±10 s，`returned` |
| 全程保持高心率 | `not_returned`，秒数为空 |
| 一半点为 None | `rejected` / `low_coverage` |
| 事件前只有 2 个点 | `pre_hr_short` |
| 说话占比 0.5 | `speech` |
| RMSSD 事件前就没有下降 | 不把 0 秒显示成“恢复极快”；理由含 `rmssd_not_depressed` |

---

## 9. 隐私

恢复时间和压力标签一样敏感。只写入本机会话目录。导出沿用融合文档：需本人知情同意。不用于考核某人“抗压恢复慢”。

---

## 10. 里程碑

| 阶段 | 交付 | 验收 |
|------|------|------|
| **V0** | 纯函数 + 单测 | §8 全过 |
| **V1** | `--recovery` 按键标记 + 面板 + CSV 列 | 手动心算 60 s 后静坐，能出现一个秒数或明确的 `not_returned` |
| **V2** | 读取 `task_segment` 结束事件 | 依赖压力协议或现有任务协议写出 `phase=end`；不在本文实现协议本身 |

---

## 11. 风险与决策

| 问题 | 决定 |
|------|------|
| 指数拟合半衰期 | 不做主指标。5 s 一点、最多 36 个点，拟合不稳定 |
| 临床 HRR（运动后 1 分钟降多少拍） | 不做。那是运动试验口径，桌面坐姿没有可比负荷 |
| 和压力分合成 | 不合成。压力是水平，恢复是时间 |
| 自动检测压力峰 | 不做。误标事件会制造虚假的“恢复时间” |

---

## 附录. 变更记录

| 版本 | 日期 | 说明 |
|------|------|------|
| v0.1 | 2026-11-13 | 初稿 |
