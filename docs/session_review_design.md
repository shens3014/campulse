# 会话回顾（A14）详细设计

| 项 | 内容 |
|----|------|
| 状态 | 草案 v0.1；未编码 |
| 前置 | `fusion/paths.py`、`bp/paths.py`、`fusion/baseline.py` 的早晚分桶、`scripts/fusion_realtime.py` 写出的 `windows.csv` |
| 范围 | 只读本机已有会话，生成一份本地 HTML 回顾。不新测任何生理量 |
| 性质 | 个人记录，不是趋势诊断，不是给他人看的报告 |

---

## 1. 背景与目标

### 1.1 现状

一次融合会话会留下 `windows.csv`、`summary.json`、`labels.jsonl`。血压会话会留下 `meta.json`（袖带读数、可选的 rPPG 心率和 SQI）。`PersonalBaseline` 在内存和 JSON 里按早晨 / 下午 / 晚上分桶，但没有界面把多天放在一起看。

CamPulse 只在 `localStorage` 里存一份“清醒对照”，测完即丢曲线。

### 1.2 目标

一条命令扫过某个 subject 的融合会话和血压会话，写出一个 HTML 文件：

| 块 | 内容 |
|----|------|
| 融合会话表 | 日期、本地时段（早/午/晚）、时长、心率中位数、RMSSD 中位数、呼吸率中位数、压力水平出现最多的一档、疲劳水平出现最多的一档、窗口覆盖率 |
| 血压会话表 | 日期、袖带 SBP/DBP、该次 rPPG 心率、SQI、模型文件的修改时间（若 `models/bp/<subject>.json` 存在） |
| 早晚对照 | 同一指标在三个时段的中位数，样本会话数 &lt; 3 的时段标“样本少” |
| 空状态 | 没有任何会话时，页面说明该先跑哪条命令，而不是空白表 |

数字旁边保留单位和“个人记录，非诊断”。不画预测、不标红“异常日”。

### 1.3 非目标

- 不上传、不起本地服务器作为默认路径（双击 HTML 即可）
- 不重新跑 rPPG，不读 `face.mp4`
- 不把不同天的 z 分数再拟合成“健康分”
- 不比较不同 subject
- 不在回顾页里改标签或删除文件（删除仍由用户自己移走目录；文档说明路径即可）

---

## 2. 数据来源

只读这些文件。缺文件的会话跳过并在页底列出路径和原因。

| 路径 | 用哪些字段 |
|------|------------|
| `data/fusion/subjects/<id>/<session>/windows.csv` | `t`，以及存在的 `hr_gated`、`rmssd`、`breathing_rate`、`stress_level`、`fatigue_level` 与对应覆盖率列。列缺失则该格为“—” |
| `data/fusion/subjects/<id>/<session>/summary.json` | 若有 `started_at` / 时长就用；没有则用目录名 `fusion_YYYYMMDDTHHMMSSZ` |
| `data/bp/subjects/<id>/session_*/meta.json` | `created_at`、`cuff.sbp`、`cuff.dbp`、`rppg.hr`、`rppg.SQI` |
| `models/bp/<id>.json` | 只显示修改时间，提示袖带校准新旧，不打开系数 |

时段用会话开始时刻的**本地时区**小时，调用与 `fusion.baseline.time_bucket` 相同的切分：5–12 早晨，12–18 下午，其余晚上。不要用 UTC 小时，否则晚上的会话会被划到下午。

目录名是 UTC。展示前转成本地时间，并在表头注明时区。

血压视频和 BVP 波形不进入 HTML。回顾页里不应出现可识别的影像。

---

## 3. 架构

```
fusion/review.py              # 纯函数：目录 → list[SessionRow]
scripts/review_sessions.py    # CLI：写 HTML
tests/fusion/test_review.py   # 临时目录里的假 CSV / meta
```

`SessionRow` 全部是可选标量加 `notes: list[str]`。聚合（中位数、众数）在 `review.py` 完成，HTML 只渲染已经算好的行。这样测试不必解析 HTML。

众数：该会话窗口里出现次数最多的 `stress_level` / `fatigue_level`，并列时取更轻的一档（`normal` 先于 `mild`），并在 notes 里写“两档次数相同”。没有这些列就空着。

中位数只取覆盖率 ≥ 0.6 的窗口。合格窗口 &lt; 3 则该指标为空，notes 写“有效窗口不足”。

---

## 4. HTML

单文件，内联 CSS，无外部字体、无脚本、无网络请求。表格即可，不必上图表库。

页首固定一句：研究原型，个人记录，不能用来判断健康或比较别人。

血压块若模型文件早于最近一次袖带会话超过 14 天，多一行字：“模型文件早于最近的袖带记录，若要估计血压需要重新训练。”这是文件日期提示，不是医学到期日。

CamPulse（可选，同一里程碑的后半）：

- 测量结束时把 `{t, duration, hrMedian, sqiMedian}` 追加到 `localStorage` 键 `campulse.history.v1`，最多 30 条
- 页面底部一张同样口径的表
- 不存视频帧、不存 landmark、不存原始 BVP
- 与 Python 回顾无关，不尝试同步

---

## 5. CLI

```bash
python scripts/review_sessions.py --subject self --html outputs/review.html
```

- 默认不覆盖已有 HTML，除非 `--force`
- stdout 打印会话数和输出路径
- `--subject` 以外的目录不读

---

## 6. 测试

用 `tmp_path` 造两段融合 CSV 和一份 `meta.json`。

| 用例 | 期望 |
|------|------|
| 心率列一半低于覆盖率 | 中位数只用合格行 |
| 无 `stress_level` 列 | 行仍在，压力格为空 |
| 目录名 UTC 晚上、本地也应是晚上 | `time_bucket` 与本地小时一致（测试里固定一个已知偏移或直接喂 `created_at`） |
| 空 subject 目录 | 空行列表，不抛异常 |
| `meta.json` 缺 `cuff` | 该血压会话进入 skipped，不中断其他会话 |

不在测试里读作者自己的 `data/`。

---

## 7. 隐私

HTML 里有多日心率和血压，属于敏感导出。命令默认写到 `outputs/`，该目录应保持不进 git（若尚未忽略，实现时补上 `outputs/*.html`，不要把规则放宽到忽略整个数据目录以外的东西）。

回顾页不嵌入视频路径的可点击文件 URL。

---

## 8. 里程碑

| 阶段 | 交付 | 验收 |
|------|------|------|
| **H0** | `fusion/review.py` + 单测 | §6 |
| **H1** | CLI 写出 HTML | 对一个有 `windows.csv` 的 subject 生成可打开的文件；无数据时有空状态说明 |
| **H2** | CamPulse 本机历史表 | 测完一条后刷新仍在；清站点数据后消失 |

---

## 9. 风险与决策

| 问题 | 决定 |
|------|------|
| 跨天 z 分数“更累了” | 不自动下结论。只展示原始中位数和时段，读者自己看 |
| 重新计算特征 | 不做。回顾与采集时的算法版本保持一致；旧会话缺列就空着 |
| 图表 | 第一版用表。会话通常只有几十行，表比图更不容易夸大趋势 |
| 服务端看板 | 不做 |

---

## 附录. 变更记录

| 版本 | 日期 | 说明 |
|------|------|------|
| v0.1 | 2026-11-13 | 初稿 |
