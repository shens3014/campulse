# 个人疲劳模型（A2 第二阶段）详细设计

| 项 | 内容 |
|----|------|
| 状态 | 草案 v0.1（设计稿；实现按 §14 里程碑 F0–F3） |
| 前置文档 | [`eye_applications_design.md`](eye_applications_design.md) §7（A2 规则指数 + 第二阶段提纲）、[`affect_design.md`](affect_design.md)（个人岭回归与回退范式）、[`eye_tracking_design.md`](eye_tracking_design.md)（眨眼 / PERCLOS / 头姿） |
| 范围 | 在已有 `FatigueModel`（`rule_v1`）之上增加 **KSS 个人岭回归**、训练脚本、实时接入、可选 KSS 刻度输出、离线会话汇总；**不重做** PERCLOS / 眨眼 / 哈欠 / 点头等特征管线 |
| 运行形态 | 并入 `fusion_realtime.py` 的单进程实时管线 + 离线 `train_fatigue_model.py` / 可选会话汇总 |
| 性质 | 研究原型，不是医疗器械；**不是**经验证的驾驶 / 作业安全困倦检测器；输出为**个人、相对、非诊断**的自我觉察指标 |

> 全部推理在本机完成，不上传视频帧或派生特征。

阅读建议：先读 §1.4（与压力 / 负荷的边界）与 §2（能力边界）；要实现看 §3–§8 与 §15（编码清单）；要验证看 §11–§12；伦理约束见 §13。

---

## 1. 背景与目标

### 1.1 现状（A2 已落地）

| 已有能力 | 路径 / 说明 |
|----------|-------------|
| 透明规则疲劳指数 `rule_v1` | `fusion/states/fatigue.py` → `FatigueModel` |
| 特征与权重 | `FatigueConfig`（`fusion/config.py`）：PERCLOS、眨眼时长、睁眼时长、长闭眼率、哈欠、点头、离屏比例、眨眼率；**不含** HR / RMSSD |
| 等级与滞回 | `normal` / `mild` / `marked`；`marked` 需 FI ≥ `marked_th` 且持续 `marked_hold_s` |
| 微睡眠征兆 | `check_microsleep`：单次闭眼 ≥ `microsleep_s` 即时提示 |
| KSS 采集 | `LabelStore.add_kss` / `maybe_prompt_kss`；`fusion_realtime` 已接数字键作答 |
| 模型路径占位 | `fusion/paths.fatigue_model_path` → `models/fusion/<subject>_fatigue.json` |
| `StateEstimate.scale` | 类型已含 `"z" \| "kss" \| "raw"`，规则路径当前写 `"z"` |
| 个人岭回归范式 | `bp/model.py`（血压）、`affect/model.py`（`PersonalAffectModel` / `affect_ridge_v1`）、`scripts/train_affect_model.py` |

融合文档 [`eye_applications_design.md`](eye_applications_design.md) §7.3 已给出第二阶段提纲（KSS ≥ 30、岭回归、`fatigue_ridge_v1`）。**本文将其展开为可编码设计**，原则是 **enhance，不 reinvent**：特征、基线、窗口、标签存储一律复用。

### 1.2 目标

在桌面 RGB + 现有融合管线之上，增加一层**个人相对**的疲劳估计：

| 层 | 输出 | 时间尺度 | 说明 |
|----|------|----------|------|
| L0 规则指数（已有） | FI（z 单位）、`normal`/`mild`/`marked`、贡献特征、微睡眠 | 每 5 s 刷新；微睡眠即时 | **永久保留为回退与对照** |
| L1 个人模型 | 预测 KSS（1–9）或映射后的 FI 等价量 | 同窗口刷新 | 有合格模型且 `enabled` 时优先 |
| L2 可选刻度 | `StateEstimate.scale="kss"` 时界面 / CSV 显示 KSS 映射值 | 同左 | 规则路径也可做单调映射，见 §6.3 |
| L3 离线汇总（可选） | 会话级中位 FI / 预测 KSS、等级时间占比、与 KSS 标签对照 | 会话结束 | `summary.json` 扩展 + 可选脚本 |

### 1.3 非目标

- 重写眨眼状态机、PERCLOS、哈欠 / 点头检测或窗口特征引擎
- 跨人通用的“困倦分类器”或公开数据集微调大模型
- **驾驶、操作机械、值班安全**等需认证的困倦告警；未做场景验证前禁止此类表述（§13）
- 临床睡眠障碍诊断（嗜睡症、睡眠呼吸暂停等）
- 与 A4 负荷、未来 A10 压力合并成单一“不舒服”分数
- 多人场景；只处理一张脸

### 1.4 科学前提与边界（疲劳 ≠ 压力 ≠ 负荷）

**前提一：行为困倦线索 ≠ 主观困倦真值。** PERCLOS、长闭眼、哈欠等与 Karolinska Sleepiness Scale（KSS）相关，但相关强度因人、因情境而异（午饭后、深夜、长时注视屏幕）。规则指数给出可解释的相对偏离；个人模型用自评 KSS 校准方向与权重。

**前提二：生理方向因人而异。** 困倦时 HR / HRV 可升可降。第一阶段规则**故意排除** HR/RMSSD；第二阶段个人模型才允许它们作为候选特征，由交叉验证决定是否保留。

**前提三：三维正交（产品语义必须分开）。**

| 能力 | 主要回答的问题 | 主标签 / 量表 | 主信号族 | 易混淆点 |
|------|----------------|---------------|----------|----------|
| **A2 疲劳** | 我有多困 / 多想睡？ | KSS 1–9 | 眼睑闭合、眨眼变慢、哈欠、点头、离屏 | 无聊、低投入也会离屏 |
| **A4 负荷** | 任务有多吃力 / 我有多投入？ | NASA-TLX；E×L 象限 | 注视稳定、头静、HR↑ / RMSSD↓（任务态） | 高唤醒≠困倦；低眨眼在视觉任务中常是投入 |
| **A10 压力**（规划中，本文只定边界） | 我有多紧张 / 受胁？ | 可选应激自评；非 KSS | 交感唤醒、负性表情、唇抿等（待设计） | 高 A 可来自压力、兴奋或运动伪影 |

**界面与文档强制区分**：

- A2 文案用“困倦倾向 / 疲劳指数”，不用“压力大”“负荷高”
- A4 文案用“投入 / 负荷”，不用“困了”
- 若未来 A10 上线：A2 与 A10 不得共享同一 `StateEstimate.name`；特征可重叠，**标签与模型文件必须分离**

**设计原则**（对齐融合文档 §1.4 与情绪文档）：

1. **规则先行，个人模型替换**：无模型 / 未 `enabled` / 长期反号 → 一律 `rule_v1`
2. **可解释优先**：规则路径始终能算；个人路径仍输出贡献特征（系数 × 标准化特征）
3. **失败可见**：基线未就绪 → `warming_up`；特征不足 → `insufficient`；不伪造“正常”
4. **纯函数核心 + 薄 I/O**：`PersonalFatigueModel` 只吃特征行与 KSS，便于单元测试
5. **与 affect / bp 同构**：标准化 + 岭回归 + JSON + 留一相关门槛，降低维护成本

---

## 2. 能力范围与精度预期

### 2.1 依赖矩阵

| 能力 | 眼动特征 | 门控 HR/HRV | 个人基线 | KSS 标签 | 成熟度 |
|------|----------|-------------|----------|----------|--------|
| `rule_v1` FI + 等级 | 必需 | 否（面板可显示） | 必需 | 否 | **已可用** |
| 微睡眠提示 | 眨眼事件 | 否 | 否 | 否 | **已可用** |
| `fatigue_ridge_v1` | 必需 | 可选进入特征 | 训练时用原始或 z，见 §5 | ≥ 门槛 | 实验性 |
| KSS 刻度显示 | 同上 | — | — | 映射表或个人模型 | 可选 |
| 离线会话汇总 | 会话 CSV | — | — | 可选对照 | 可选 |

### 2.2 精度预期（个人内）

| 能力 | 预期（正常光照、正脸、桌面） | 主要限制 |
|------|------------------------------|----------|
| 规则 FI 清醒 vs 困倦会话 | 困倦会话中位数更高；Mann–Whitney 单侧 p < 0.05 | 无聊 / 侧躺姿势污染离屏与点头 |
| 规则 FI vs KSS | Spearman ρ ≥ 0.4 | KSS 覆盖窄时相关虚高或虚低 |
| 个人模型 vs KSS | 留一会话 ρ ≥ 0.5 且优于规则才启用 | 标签少、昼夜节律未建模 |
| 清醒会话 `marked` 误报 | ≤ 1 次 / 小时 | 揉眼、打哈欠式深呼吸误触发 |
| 驾驶场景 AUC / 法规合规 | **不宣称** | 未采集驾驶数据；见 §13 |

### 2.3 输入条件

与融合文档 A2 相同：眼动质量门有效帧覆盖率达标；基线段优先 KSS ≤ 3 或 `rest` 分段。个人模型额外要求：标签时间戳前后有可用 `windows.csv` 行（§7）。

---

## 3. 总体架构

### 3.1 代码布局（增量，不新建特征包）

```text
fusion/
  states/
    fatigue.py              # 扩展：注入 PersonalFatigueModel；规则逻辑保持
  model_fatigue.py          # 新增：PersonalFatigueModel（或放 fusion/states/fatigue_model.py）
  config.py                 # FatigueConfig 增加个人模型 / 映射相关字段
  paths.py                  # fatigue_model_path 已存在，无需改语义
  labels.py                 # 已有 KSS；可选增加按会话导出辅助
  types.py                  # StateEstimate 已支持 scale="kss"；必要时扩展 extras

scripts/
  train_fatigue_model.py    # 新增：对齐 train_affect_model.py
  fusion_realtime.py        # 增量：加载 models/fusion/<id>_fatigue.json
  summarize_fatigue.py      # 可选：离线会话汇总

tests/fusion/
  test_fatigue.py           # 已有规则测试；扩展个人路径与回退
  test_fatigue_model.py     # 新增：拟合 / 序列化 / 预测
```

包依赖：`scripts/` → `fusion/`；`PersonalFatigueModel` **不**依赖 `affect/` 或摄像头。可与 `PersonalAffectModel` 共享私有岭回归工具函数（可选重构，非本阶段必需）。

### 3.2 运行时数据流

```mermaid
flowchart TD
  tl[Timeline_eye_rppg_events]
  win[WindowFeatureEngine]
  base[PersonalBaseline]
  lab[LabelStore_KSS]
  rule[FatigueModel_rule_v1]
  pers[PersonalFatigueModel]
  est[StateEstimate]
  ui[Panel_windows_csv_alerts]
  train[train_fatigue_model.py]

  tl --> win
  win --> base
  win --> rule
  win --> pers
  base --> rule
  pers -->|if enabled| est
  rule -->|fallback_or_compare| est
  lab --> train
  win -.->|windows.csv| train
  train -->|JSON_model| pers
  est --> ui
  rule -->|microsleep| ui
```

关键约束：

- **微睡眠路径不经过个人模型**，始终即时、规则驱动。
- 个人模型存在且 `enabled=True` 时，`estimate` 主值来自岭回归；规则 FI 仍可计算用于一致性检查与自动回退。
- 无效窗口产出 `warming_up` / `insufficient`，与现规则一致。

### 3.3 核心接口

```python
class PersonalFatigueModel:
    def __init__(self, subject_id: str = "self", *, alpha: float = 1.0,
                 feature_names: list[str] | None = None): ...
    def fit(self, feature_rows: list[dict[str, float]], kss: list[float], *,
            session_ids: list[str] | None = None,
            min_spearman: float = 0.5,
            require_better_than_rule: bool = True,
            rule_scores: list[float] | None = None) -> dict: ...
    def predict(self, feats: WindowFeatures | dict[str, float]) -> float | None: ...
    def predict_with_contributors(self, feats) -> tuple[float, list[tuple[str, float]]] | None: ...
    def save(self, path: Path) -> Path: ...
    @classmethod
    def load(cls, path: Path) -> "PersonalFatigueModel": ...

class FatigueModel:  # 扩展现有类
    def __init__(self, config=None, personal: PersonalFatigueModel | None = None): ...
    def estimate(self, feats, baseline, *, hour=None) -> StateEstimate: ...
    # check_microsleep 不变
```

`FatigueModel.estimate` 伪代码：

1. 始终尝试 `_rule_estimate` → `est_rule`
2. 若 `personal is not None and personal.is_fitted and personal.enabled`：
   - `kss_hat = personal.predict(...)`
   - 映射等级（§6.2）；`model="fatigue_ridge_v1"`；`scale` 按配置
   - 若与规则长期严重反号 → 回退 `est_rule` 并记日志 / 会话计数
3. 否则返回 `est_rule`（`model="rule_v1"`，`scale="z"` 或配置的映射刻度）

---

## 4. 特征集（复用，不新造）

### 4.1 规则路径（冻结，与现实现一致）

与 `RULE_FEATURES` / `FatigueConfig` 一致：

| 特征 | 方向（疲劳↑） | 默认权重 |
|------|---------------|----------|
| `perclos` | + | 0.25 |
| `blink_dur_mean` | + | 0.15 |
| `opening_s_mean` | + | 0.15 |
| `long_closure_rate` | + | 0.15 |
| `yawn_rate` | + | 0.10 |
| `nod_rate` | + | 0.10 |
| `gaze_offscreen_ratio` | + | 0.05 |
| `blink_rate` | + | 0.05 |

### 4.2 个人模型候选特征

对齐融合文档附录 A 的 A2 列，并允许规则未用的项进入岭回归：

| 特征 | 阶段 | 说明 |
|------|------|------|
| 上表 8 项 | 默认纳入 | 与规则同源，便于对照 |
| `blink_dur_p90` | 默认纳入 | 长尾闭眼 |
| `head_pitch_mean` | 默认纳入 | 低头倾向 |
| `blink_dur_slope` | 若窗口已算则纳入 | 趋势 |
| `hr_gated` | **候选** | 方向由个人学习；覆盖率低时在行内置缺失 |
| `rmssd` | **候选** | 同上 |
| `hr_slope` | 可选 | 若已实现 |

**输入形式（已定）**：训练与预测使用窗口特征的**原始值**（与 `PersonalAffectModel` 一致），由模型内 `mean_` / `scale_` 标准化。  
**不**在岭回归输入端再套一层相对基线的 z：避免基线漂移与训练时基线定义不一致。规则路径仍用 `PersonalBaseline.z`。

缺失值：列中位数填补（拟合时存 `fill`）；某行有效特征数 < `FatigueConfig.min_features` 时该标签样本丢弃。

### 4.3 与 A4 / A10 的特征隔离策略

| 特征 | A2 | A4 | A10（预期） |
|------|----|----|-------------|
| PERCLOS / 长闭眼 / 哈欠 / 点头 | 主 | 否 | 否或极低权 |
| 注视 BCEA / 方向切换 / 投入 E | 否 | 主 | 辅助 |
| HR↑ RMSSD↓ | A2 仅个人模型候选 | 负荷 L 主证据 | 压力主证据候选 |
| 负性 AU / 唇抿 | 否 | 否 | 主（待设计） |

训练脚本默认特征表写死在 `FEATURE_CANDIDATES`；CLI `--features` 可子集，禁止悄悄并入 A4 独有特征除非显式开启实验开关。

---

## 5. `PersonalFatigueModel` 规格

### 5.1 算法

与 `PersonalAffectModel` / `PersonalBPModel` 同构：

1. 设计矩阵 \(X \in \mathbb{R}^{n \times p}\)，列中位数填补 → 列均值 / 标准差标准化  
2. 目标 \(y = \mathrm{KSS} \in \{1,\ldots,9\}\)（保持原始分，**不**中心化到 0）  
3. 岭回归：\( \hat\beta = (X_z^\top X_z + \alpha I)^{-1} X_z^\top (y - \bar y) \)，`alpha` 默认 1.0  
4. 预测 \(\hat y = X_z \hat\beta + \bar y\)，再 `clip` 到 \([1, 9]\)

单输出（与 affect 双头不同）：一个系数向量 `coef_kss_` + `intercept_kss_`。

### 5.2 数据量与多样性门槛

| 条件 | 默认阈值 | 来源 |
|------|----------|------|
| KSS 标签数 | ≥ 30 | 融合文档 §7.3 |
| 独立会话数 | ≥ 6 | 同上 |
| KSS 取值覆盖 | ≥ 4 个不同整数 | 同上；建议刻意采午饭后 / 深夜 |
| 启用相关 | 留一**会话** Spearman ρ ≥ 0.5 | 同上 |
| 优于规则 | 同折上 ρ_personal ≥ ρ_rule + 0.02（可配置） | 防止换模型无收益 |

交叉验证：**按会话留一**（LOSO），不是按单点留一。实现时 `session_ids` 与每条样本对齐；会话数 < 6 时拒绝 `enabled=True`（仍可 `save` 诊断模型，`enabled=false`）。

### 5.3 启用与回退

| 事件 | 行为 |
|------|------|
| 训练后 `enabled=False` | 文件可保存；实时加载后忽略，走规则 |
| 实时 `enabled=True` | `estimate` 用个人预测 |
| 连续 3 个会话：个人预测与规则 FI 映射的 KSS 反号且 \|Δ\| 大 | 自动禁用个人模型，提示重新 `train_fatigue_model.py` |
| 模型 `kind` 不匹配 / 特征名与当前窗口列对不上 | 加载失败 → 规则；打日志 |

“反号”操作定义：将规则 FI 经 §6.3 映射为 `kss_rule`，若 `(kss_hat - 5) * (kss_rule - 5) < 0` 且两者均距 5 超过 1.5，计一次分歧窗口；会话内分歧窗口占比 > 50% 计一次分歧会话。

### 5.4 JSON 文件格式

路径：`models/fusion/<subject_id>_fatigue.json`（`fatigue_model_path`）。

```json
{
  "kind": "fatigue_ridge_v1",
  "subject_id": "self",
  "alpha": 1.0,
  "feature_names": ["perclos", "blink_dur_mean", "opening_s_mean", "long_closure_rate", "yawn_rate", "nod_rate", "gaze_offscreen_ratio", "blink_rate", "blink_dur_p90", "head_pitch_mean", "hr_gated", "rmssd"],
  "mean": [],
  "scale": [],
  "fill": [],
  "coef_kss": [],
  "intercept_kss": 5.0,
  "trained_at": "2026-11-13T00:00:00Z",
  "n_samples": 42,
  "n_sessions": 7,
  "kss_unique": [2, 3, 5, 7, 8],
  "cv_spearman": 0.56,
  "cv_spearman_rule": 0.41,
  "enabled": true,
  "report": {},
  "disclaimer": "Research prototype only. Not a medical device. Not validated for driving or safety-critical drowsiness detection."
}
```

---

## 6. 状态输出与 KSS 刻度

### 6.1 `StateEstimate` 字段约定

| 字段 | `rule_v1` | `fatigue_ridge_v1` |
|------|-----------|-------------------|
| `name` | `"fatigue"` | 同左 |
| `value` | FI（z 合成）或映射 KSS（若开启刻度） | 预测 KSS（若 `scale="kss"`）或映射 FI |
| `scale` | 默认 `"z"`；可选配置为 `"kss"` | 默认 `"kss"` |
| `level` | `normal`/`mild`/`marked`/… | 由预测 KSS 或映射 FI 定级，**滞回逻辑复用** |
| `model` | `rule_v1` | `fatigue_ridge_v1` |
| `contributors` | 加权 z 贡献 top-3 | \|coef × x_z\| top-3 |

**推荐默认（已定）**：

- 规则路径：`value=FI`，`scale="z"`（保持现有 CSV / 面板兼容）
- 个人路径：`value=kss_hat`，`scale="kss"`
- 可选配置 `FatigueConfig.expose_kss_scale: bool`：为规则路径额外写入映射 KSS（见下）；或在 `windows.csv` 增加 `fatigue_kss` 列而不改 `value` 语义

### 6.2 等级阈值（KSS 路径）

| 预测 / 映射 KSS | 等级 | 说明 |
|-----------------|------|------|
| < 6 | `normal` | 对齐“尚清醒—有点累” |
| 6–7 | `mild` | 对应 KSS 困意明显 |
| ≥ 8 持续 `marked_hold_s` | `marked` | 高困倦；滞回同规则 |

阈值放入 `FatigueConfig`（`kss_mild_th=6`、`kss_marked_th=8`），避免魔法数。界面文案仍为“可以考虑休息 / 明显疲劳倾向”，附置信度。

### 6.3 规则 FI → KSS 的可选单调映射

用于：个人模型对照、CSV 统一刻度、回退分歧检测。

暂定分段线性（可配置，标为 heuristic）：

| FI | 映射 KSS |
|----|----------|
| ≤ 0 | 3 |
| 1.0 | 5 |
| 2.0 | 7 |
| ≥ 3.0 | 9 |

中间线性插值，再 `clip` 到 [1, 9]。**验收不以该映射的绝对校准为准**；个人模型的目标是直接拟合真 KSS。

### 6.4 `windows.csv` / `summary.json` 增量

| 列 / 字段 | 说明 |
|-----------|------|
| `fatigue_value` | 主值（依当前 model） |
| `fatigue_scale` | `z` / `kss` |
| `fatigue_level` / `fatigue_conf` | 已有 |
| `fatigue_model` | `rule_v1` / `fatigue_ridge_v1` |
| `fatigue_kss` | 可选：始终写 KSS 刻度（个人预测或 FI 映射） |
| `fatigue_fi` | 可选：始终写规则 FI，便于对照 |
| `summary.states.fatigue` | 增加 `model`、`kss_median`（若有）、`time_in_level`、`n_kss_labels`、`spearman_vs_kss`（会话内有标签时） |

---

## 7. 训练脚本 `scripts/train_fatigue_model.py`

### 7.1 行为（对齐 `train_affect_model.py`）

```bash
python scripts/train_fatigue_model.py --subject self
python scripts/train_fatigue_model.py --subject self --sessions data/fusion/subjects/self/fusion_...
python scripts/train_fatigue_model.py --subject self --min-spearman 0.5
```

流程：

1. 扫描 `data/fusion/subjects/<id>/fusion_*`（及 `task_*` 若含 KSS）中的 `labels.jsonl` + `windows.csv`
2. 对每个 `kind=="kss"` 标签，取 `t` 之前 60 s 内最后一行窗口特征（与 affect 的 SAM 对齐窗口策略一致）
3. 组装 `feature_rows`、`kss`、`session_ids`
4. 检查多样性门槛；不足则退出码 1 并打印缺什么
5. `PersonalFatigueModel.fit`；同时算规则 FI 对照相关（需能从特征行重算或读取 `fatigue_fi` 列）
6. 写入 `fatigue_model_path`；`enabled` 时退出 0，否则 2

### 7.2 标签质量过滤

| 规则 | 处理 |
|------|------|
| KSS 非 1–9 | 丢弃 |
| 作答延迟 > 30 s（若有 `latency_s`） | 默认丢弃（注意力可能已变） |
| 窗口覆盖率均值 < 0.6 | 丢弃 |
| 同秒重复标签 | 保留最后一次 |

### 7.3 数据采集建议（不新建强制范式也可）

| 做法 | 说明 |
|------|------|
| 沿用 `fusion_realtime` KSS 弹窗 | `kss_interval_s` 默认 600；困倦研究时可临时改 300 |
| 刻意会话 | 上午清醒 30 min + 午饭后 / 深夜各 30 min × 多次 |
| 可选轻量协议 | 未来可加 `scripts/fatigue_protocol.py`（静息 / 阅读 / 视频）；**本阶段不阻塞**，F2 再定 |

基线：KSS ≤ 3 的窗口继续进入跨会话静息基线（已有 `PersonalBaseline` 逻辑）。

---

## 8. 实时集成 `fusion_realtime.py`

### 8.1 加载

在构造 `FatigueModel` 处（现约于加载 `PersonalAffectModel` 旁）：

1. `path = fatigue_model_path(subject)`
2. 若文件存在：`PersonalFatigueModel.load`；校验 `kind == "fatigue_ridge_v1"`
3. `FatigueModel(fusion_cfg, personal=...)`
4. 面板显示当前 `fatigue_model` 与是否 `enabled`

CLI：无需新开关即可自动启用；可选 `--no-personal-fatigue` 强制规则（便于 A/B）。

### 8.2 面板

| 元素 | 内容 |
|------|------|
| 主读数 | FI 或 KSS（标明刻度） |
| 等级色条 | 绿 / 黄 / 橙 |
| 模型角标 | `rule` / `personal` |
| top-3 | 贡献特征 |
| KSS 弹窗 | 已有；帮助文案强调自评困倦而非压力 |

### 8.3 与情绪 / 负荷面板共存

- A9 在疲劳 ≥ mild 时把“低落”显示为“疲惫”（已有设计）——个人疲劳模型只改变 A2 输入等级，不改 A9 公式
- A4 不读取 A2 的 `value` 作为负荷；禁止把预测 KSS 喂给 LoadModel

---

## 9. 可选离线汇总

`scripts/summarize_fatigue.py --session <dir>` 或会话结束时写入 `summary.json`：

| 指标 | 计算 |
|------|------|
| `fi_median` / `kss_pred_median` | 有效窗口 |
| `time_in_level` | 占比 |
| `microsleep_count` | 已有 alerts |
| `kss_labels` | 列表或计数 |
| `spearman_fi_kss` / `spearman_pred_kss` | 标签 ≥ 5 时 |

用途：自我回顾、训练前快速看标签覆盖；**不**生成“医学报告”措辞。

---

## 10. 配置增量（`FatigueConfig`）

在现有字段上追加（默认保持行为不变）：

| 字段 | 默认 | 含义 |
|------|------|------|
| `personal_min_labels` | 30 | 训练门槛 |
| `personal_min_sessions` | 6 | 同上 |
| `personal_min_kss_unique` | 4 | 同上 |
| `personal_min_spearman` | 0.5 | 启用门槛 |
| `personal_require_better` | True | 需优于规则 |
| `kss_mild_th` / `kss_marked_th` | 6 / 8 | 个人路径等级 |
| `expose_kss_scale` | False | 规则路径是否写 `fatigue_kss` |
| `write_dual_scores` | True | CSV 同时写 `fatigue_fi` 与 `fatigue_kss`（有则写） |
| `disagree_sessions_to_disable` | 3 | 自动回退 |
| `label_lookback_s` | 60.0 | 训练对齐窗口 |

规则权重与 `mild_th` / `marked_th` / `microsleep_s` **不改默认值**，保证 F0 回归通过。

---

## 11. 测试与验证

### 11.1 单元测试（无需摄像头）

| 模块 | 用例 |
|------|------|
| `PersonalFatigueModel.fit` | 合成单调特征→KSS，LOSO ρ 高 → `enabled`；标签不足 → 不启用 |
| 序列化 | save/load 预测一致 |
| 缺失列 | 填补后可预测；特征名漂移 → load 或 predict 明确失败 |
| `FatigueModel` 集成 | 无 personal → 与旧 `rule_v1` 逐字段一致（黄金向量） |
| 有 personal enabled | `model` 字段切换；微睡眠仍触发 |
| 回退 | 模拟反号会话计数 → 禁用 |
| FI→KSS 映射 | 端点与单调性 |
| 与 A4 隔离 | LoadModel 单测不依赖 fatigue personal |

### 11.2 实测验证（沿用融合文档 §7.5 并加强）

| 测试 | 方法 | 通过标准 |
|------|------|----------|
| 会话间区分 | 清醒 vs 困倦各 ≥ 3×30 min | 规则 FI：困倦中位更高，p < 0.05 |
| KSS 相关（规则） | ≥ 30 标签 | Spearman ≥ 0.4 |
| KSS 相关（个人） | LOSO | ≥ 0.5 且 ≥ 规则 |
| 误报 | 清醒会话 | `marked` ≤ 1 / 小时 |
| 压力混淆（冒烟） | 短时心算压力段（A9 范式压力段） | A2 不应系统升至 `marked`；A4 L 可升高——记录到附录 |
| 负荷混淆 | 2-back 高投入 | 眨眼率下降不应单独把 A2 打成 marked（规则对 blink_rate 权重本就低；个人模型若学到错误方向，CV 应拒绝启用） |

验证数据：`data/fusion/eval/fatigue/`；结果写入本文附录 C。

---

## 12. 依赖与性能

**不新增第三方依赖**（numpy 岭回归即可，与 affect/bp 相同）。

| 负载 | 预估 |
|------|------|
| 个人模型 predict | ≪ 1 ms / 次（每 5 s） |
| 训练脚本 | 数十标签秒级完成 |

目标：开启个人疲劳模型后相对纯规则，帧率无可见下降。

---

## 13. 隐私、伦理与合规

在融合文档 §19、情绪文档 §13 基础上，针对疲劳特别强调：

| 约定 | 做法 |
|------|------|
| 全部本机 | 模型与标签只在本机；无网络上传 |
| 非医疗 | CLI、面板、JSON `disclaimer`、文档统一声明 |
| **非驾驶 / 非安全关键** | 禁止“可用于开车防瞌睡”“替代职业健康监护”等表述；微睡眠提示旁固定“仅供自我觉察，未经验证用于驾驶或作业安全” |
| 无责任声称 | 未完成场景验证前，不提供“困倦告警 API”给第三方安全系统 |
| 与压力 / 绩效切割 | 不得将疲劳分数用于考核、监控他人、推断工作态度 |
| 敏感数据 | KSS 与窗口特征同属敏感；导出需同意；`--forget` 类删除应覆盖 `*_fatigue.json` 与含 KSS 的会话（可复用主体删除流程） |
| 法规意识 | 生物识别与健康相关推断在多地属敏感处理；本项目仅限本人研究 / 自我觉察 |

---

## 14. 里程碑（F0–F3）

> 命名说明：融合总文档亦有 F1–F5；此处 **F0–F3 专指个人疲劳增强**。实现任务卡请写「疲劳个人 F0」以免与总览 F2（规则疲劳已完成）混淆。

| 阶段 | 交付 | 验收 |
|------|------|------|
| **F0 契约冻结** | 确认 `rule_v1` 黄金测试；`FatigueConfig` / `StateEstimate` 字段扩展草案落地；文档本文件合入 | 现有 `tests/fusion/test_fatigue*.py` 全绿；行为与增强前一致 |
| **F1 个人模型核** | `PersonalFatigueModel`；`train_fatigue_model.py`；单元测试 | 合成数据启用逻辑正确；真实目录无标签时退出码明确 |
| **F2 实时接入** | `FatigueModel` 注入；`fusion_realtime` 加载；CSV / summary / 面板；双分数列；自动回退 | 有模型 enabled 时 `fatigue_model` 列正确；`--no-personal-fatigue` 回到规则；微睡眠不变 |
| **F3 验证与汇总** | 清醒/困倦协议数据；§11.2 指标；可选 `summarize_fatigue.py`；附录 C | 规则 ρ≥0.4；个人达启用门槛或明确记录未达原因；伦理文案上线 |

顺序理由：F0 防止回归；F1 可纯离线开发；F2 依赖 F1 文件格式稳定；F3 需要真实 KSS 积累，可与日常使用并行。

---

## 15. 编码实现清单（给实现者）

按依赖顺序勾选；每项尽量小 PR。

### F0

- [ ] 通读本文件 + `fusion/states/fatigue.py` + `FatigueConfig` + `LabelStore` KSS API
- [ ] 固化规则黄金用例（固定 `WindowFeatures` + `PersonalBaseline` 假数据 → 期望 FI / level）
- [ ] 扩展 `FatigueConfig` 默认值（§10），`FusionConfig` 序列化往返测试
- [ ] （可选）`StateEstimate` 增加文档字符串说明 `scale`/`model` 语义；避免破坏 dataclass 的调用方

### F1

- [ ] 新增 `fusion/model_fatigue.py`（或约定路径）：`FEATURE_CANDIDATES`、`PersonalFatigueModel`
- [ ] 实现 `_ridge`、填补、标准化、`fit` / `predict` / `predict_with_contributors` / `save` / `load`
- [ ] LOSO Spearman；`enabled` 条件含多样性 + ρ + 优于规则
- [ ] `tests/fusion/test_fatigue_model.py`
- [ ] `scripts/train_fatigue_model.py`：扫会话、KSS 对齐 60 s、退出码 0/1/2
- [ ] README 或融合文档 §7.3 链到本文；训练命令一行示例

### F2

- [ ] `FatigueModel.__init__(..., personal=None)`；拆 `_rule_estimate`
- [ ] 个人路径等级与滞回（复用 `_marked_since`）
- [ ] 分歧计数与自动 `enabled` 运行时关闭（会话级；持久化策略：仅内存或写 sidecar，默认内存 + 日志）
- [ ] `fusion_realtime.py`：load JSON；`--no-personal-fatigue`
- [ ] `windows.csv` 写 `fatigue_model` / 可选 `fatigue_fi` / `fatigue_kss` / `fatigue_scale`
- [ ] `summary.json` 扩展
- [ ] 面板角标与 disclaimer 短句
- [ ] 回归：无模型文件时字节级行为与 F0 一致

### F3

- [ ] 采集清单：清醒 / 困倦会话与 KSS 覆盖检查脚本（可做 `train_fatigue_model.py --dry-run`）
- [ ] 跑通一人 ≥ 6 会话训练；记录 appendix C
- [ ] 压力段 / 2-back 冒烟，确认与 A4 不互相覆盖文案
- [ ] 可选 `summarize_fatigue.py`
- [ ] 删除路径确认 `*_fatigue.json` 可被主体清理流程覆盖

### 明确不要做

- [ ] 不要复制一套 PERCLOS/哈欠检测
- [ ] 不要把 NASA-TLX 当疲劳标签
- [ ] 不要默认把 HR/RMSSD 加回 `rule_v1`
- [ ] 不要在未验证前加“驾驶模式”UI

---

## 16. 风险与决策

### 16.1 风险

| 风险 | 影响 | 缓解 |
|------|------|------|
| KSS 标签不足 / 取值挤在 3–5 | 无法启用个人模型 | 规则长期可用；训练脚本诊断覆盖 |
| 午后低唤醒被标成压力 | 产品语义混乱 | §1.4 文案；A10 独立 |
| 个人模型过拟合哈欠伪影 | 误报 marked | LOSO + 优于规则；微睡眠独立 |
| FI↔KSS 映射不准 | 双刻度对照误解 | 映射标 heuristic；个人路径直接拟合 KSS |
| 被用于驾驶追责场景 | 伦理与法律风险 | §13；disclaimer 强制 |
| 与 affect 个人模型维护分叉 | 重复代码 | 同构 API；日后可抽 `fusion/ridge.py` |

### 16.2 已定决策

| 问题 | 决定 | 理由 |
|------|------|------|
| 规则指数 | 永久保留并作回退 | 可解释、零标签可用 |
| 监督信号 | 仅 KSS（本阶段） | LabelStore 已有；融合文档已定 |
| 模型形式 | 单头岭回归 → KSS | 与 bp/affect 一致，可测 |
| 生理特征 | 只进个人模型候选 | 方向因人而异 |
| 默认 `value` 语义 | 规则=FI(z)；个人=KSS | 兼容旧 CSV + 对用户直观 |
| 新依赖 | 无 | 环境已够 |
| 驾驶用途 | 明确不做 | 无验证、高责任 |

### 16.3 待定

1. 是否引入简明 `fatigue_protocol.py`（阅读致倦 vs 静息）加速标签多样性  
2. 运行时禁用个人模型是否写回 JSON 的 `enabled=false`  
3. 昼夜节律（hour-of-day）是否作为特征进入第三阶段  
4. A10 压力文档立项后，是否共享 `arousal_physio` 但强制分面板

---

## 附录 A. 与前置文档的条款映射

| 本文 | 融合文档 / 代码 |
|------|-----------------|
| §4.1 规则特征 | `eye_applications_design.md` §7.2；`fatigue.py` `RULE_FEATURES` |
| §5 个人模型 | 融合文档 §7.3（展开） |
| §6 输出 | 融合文档 §7.4；`StateEstimate` |
| §11 验证 | 融合文档 §7.5 |
| 训练 UX | 对标 `affect_design.md` §7.6、`train_affect_model.py` |
| 路径 | `fusion/paths.fatigue_model_path` |

## 附录 B. 术语

| 术语 | 含义 |
|------|------|
| KSS | Karolinska Sleepiness Scale，1–9 主观困倦 |
| PERCLOS | 眼睛闭合超过某阈值的时间占比（本仓库 P80 等实现） |
| FI | 规则疲劳指数（个人基线 z 的加权和） |
| LOSO | Leave-One-Session-Out 交叉验证 |
| `rule_v1` | 当前透明规则模型名 |
| `fatigue_ridge_v1` | 个人岭回归模型 kind |
| A4 负荷 | 投入 E × 生理/行为负荷 L，非困倦 |
| A10 压力 | 规划中的紧张 / 应激能力，非本里程碑交付 |

## 附录 C. 实测结果

（F3 验收后填写：被试、会话数、ρ_rule、ρ_personal、误报率、压力/负荷混淆冒烟结论）

## 附录 D. 变更记录

| 版本 | 变更 |
|------|------|
| v0.1 | 初稿：在已有 A2 `rule_v1` 上设计个人 KSS 岭回归；训练脚本与实时接入；KSS 刻度与双分数；与 A4/A10 边界；伦理（非驾驶责任）；F0–F3 与编码清单 |
