# 压力状态（A10）详细设计

| 项 | 内容 |
|----|------|
| 状态 | 草案 v0.1；**S0–S1 已落地**（`fusion/states/stress.py`、`fusion_realtime.py --stress`、`tests/fusion/test_stress.py`）；S2 仅完成 `sam_stress` 标签探针，`stress_protocol.py` 未实现；S3–S4（验证、`PersonalStressModel`、`train_stress_model.py`）未开始 |
| 前置文档 | [`eye_applications_design.md`](eye_applications_design.md)（融合层 A1–A8）、[`affect_design.md`](affect_design.md)（A9 效价 × 唤醒）、[`eye_tracking_design.md`](eye_tracking_design.md) |
| 范围 | 一等公民 Stress 状态：透明规则指数 → 个人岭回归；与疲劳（A2）、认知负荷（A4）、情绪 `unpleasant_activated`（A9）可区分 |
| 运行形态 | 并入 `fusion_realtime.py` 的单进程实时管线 + 离线压力范式脚本 |
| 性质 | 研究原型，不是医疗器械；输出为**个人、相对、非诊断**的自我觉察指标；**不是**临床焦虑 / 抑郁筛查或诊断 |

> 全部推理在本机完成，不上传视频帧或派生特征。

阅读建议：先读 §1.4（科学前提与边界），它决定了全文的取舍；只想知道“能做到什么程度”看 §2；要实现看 §3–§7 与附录 E；要验证看 §8 与 §12；伦理边界看 §13。

---

## 1. 背景与目标

### 1.1 现状

| 已有能力 | 与压力状态的关系 |
|----------|------------------|
| 门控 HR / RMSSD / SDNN（`fusion/gated_hr.py`，A1） | 急性压力的核心生理通道；`GatedHRV` 产出 `lf_hf`，S0 起已写入 `windows.py` 的 w60 窗口 |
| `pnn50` | S0 起门控 HRV 路径统一计算并写入窗口；`bp/features.py` 掩蔽路径也改用门控值 |
| 共享 `arousal_physio`（`fusion/states/arousal.py`） | A4 负荷 L 与 A9 唤醒 A 共用；Stress 复用同一生理唤醒合成，避免三套口径 |
| 疲劳指数（A2，`fusion/states/fatigue.py`） | 困倦 / 低唤醒，与急性压力**方向相反**，用于互斥与情境修正 |
| 投入度 × 负荷（A4，`fusion/states/load.py`） | 标签 `tense_distracted` 与压力有重叠，但 A4 回答的是“注意力是否在任务上 + 生理是否激活”，不是“主观压力” |
| 效价 × 唤醒（A9，`fusion/states/affect.py`） | 象限 `unpleasant_activated` ≈ “紧张、烦躁”，与压力重叠；Stress 需要更长时窗、更强生理权重，并可在无表情时独立工作 |
| 窗口特征、个人基线、标签（`fusion/windows.py`、`baseline.py`、`labels.py`） | 状态层直接复用；新增压力特征与探针 |
| `task_protocol.py` / `affect_protocol.py` 中的 `arith` / `stress` 段 | 压力诱发可复用心算与限时反馈块，扩展为 TSST 式协议 |
| `PersonalBaseline`、`FusionConfig`、`StateEstimate`、`bp/model.py` 岭回归 JSON | 配置、输出类型、第二阶段个人模型路线已成型 |

环境中已有 `numpy` / `scipy` / 门控 HRV / 岭回归链路，因此**第一阶段不需要任何新模型文件或新依赖**。压力状态默认不依赖 blendshape；开启 `--affect` 时把负效价作为可选证据。

### 1.2 目标

在一路普通 RGB 摄像头上，本机实时输出可解释的**个人相对压力状态**，从可靠到实验性排列：

| 层 | 输出 | 时间尺度 | 说明 |
|----|------|----------|------|
| L0 生理就绪 | 门控覆盖率、HRV 是否就绪、`warming_up` / `insufficient` | 每 5 s | 失败可见，不静默猜测 |
| L1 压力指数 S | 连续 z 分数（个人基线相对）+ 前三贡献特征 | 每 5 s 刷新；特征以 w60 为主 | 本文核心；规则版或岭回归版 |
| L2 等级标签 | `low` / `elevated` / `high`（及失败态） | 连续 2 步（10 s）一致才切换 | 滞回，避免闪烁 |
| L3 与邻态关系 | 相对 A2 / A4 / A9 的一致性标志 | 同步 | 用于面板解释与消歧，不单独当结论 |

### 1.3 非目标

- **临床焦虑障碍、广泛性焦虑、惊恐发作、抑郁障碍的筛查、诊断或预后**
- 测谎、面试筛选、员工监控、考勤 / 绩效绑定
- 跨人通用的“压力真值”或常模分；所有模型都是**个人模型**
- 皮质醇、皮肤电（EDA）、连续血压等需要额外传感器的金标准替代
- 慢性压力 / burnout 的医学评估（PSS 仅作自评标签，不作诊断）
- 多人场景；只处理画面中一张脸
- 语音压力分析；本设计不使用麦克风（说话只作为伪影门控）
- 替代 A2 疲劳、A4 负荷或 A9 情绪；它们保持独立输出，Stress 读取其上下文

### 1.4 科学前提与设计原则

**前提一：压力 ≠ 唤醒，也 ≠ 负效价。**  
生理唤醒升高可以是兴奋、运动、咖啡因、认知努力或威胁评估（Lazarus & Folkman 的评价理论；Russell 圆环模型）。负效价可以是悲伤（低唤醒）或愤怒 / 焦虑（高唤醒）。因此 Stress 定义为：

> **个人基线之上的、带威胁 / 需求评估色彩的激活态**：高生理唤醒 + 副交感抑制迹象（低 RMSSD / 高 LF/HF）+（可选）负效价 + 情境允许；并与疲劳、单纯任务投入、单纯愉快兴奋可区分。

**前提二：急性实验室压力与日常“紧张”部分可测，慢性心理病理不可测。**  
TSST（Trier Social Stress Test）类范式与心算能可靠抬高 HR、压低 HRV（Kirschbaum et al., 1993；后续大量 rPPG / PPG 复现）。本仓库只做**个人内、诱发对照下的相对变化**，不做群体诊断阈值。

**前提三：通道信息量不同。**

| 证据 | 对急性压力 | 主要混淆 |
|------|------------|----------|
| HR ↑、RMSSD ↓、LF/HF ↑ | 较强 | 运动、说话、兴奋、认知负荷、咖啡因 |
| 负效价（A9 V） | 中等（区分兴奋 vs 威胁） | 独处表情稀少；说话污染 |
| 头动 / 面部活动 ↑ | 弱–中 | 说话、手势、疲劳点头 |
| PERCLOS / 哈欠 / 长闭眼 | **反向**：提示疲劳而非急性压力 | — |
| 高投入度 E（A4） | 中性–混淆：专注努力也可激活 | 需结合效价与任务类型 |

**与邻态的显式区分**（实现与 UI 都必须遵守）：

| 状态 | 典型模式 | Stress 如何处理 |
|------|----------|-----------------|
| A2 疲劳 `mild`/`marked` | 高 PERCLOS、长眨眼、哈欠；唤醒常偏低 | 疲劳 ≥ mild 时**下调** S，或改标 `fatigue_dominant`；不输出 `high` |
| A4 `high_load_engaged` / `focused` | 高 E + 高或中 L；多为任务努力 | 若效价非负且任务为 n-back / reading，标为 `effort_like` 证据，S 权重降低 |
| A4 `tense_distracted` | 低 E + 高 L | 作为 Stress 的**支持线索**（注意力涣散 + 激活），但不足以单独定级 |
| A9 `unpleasant_activated` | V− 且 A+ | 与 Stress 高度重叠；Stress 可独立于表情存在，A9 用于加强或解释 |
| A9 `pleasant_activated` | V+ 且 A+ | **兴奋 / 愉悦激活**，应压低 Stress（同为高唤醒但效价相反） |

**设计原则**（沿用融合文档 §1.4 与 affect §1.4，并补充）：

1. **生理优先，表情可选**：无 `--affect` 时 Stress 仍可用；有 affect 时负效价提高置信度与特异性。
2. **共享唤醒，不复制公式**：生理唤醒分量走 `arousal_physio`；Stress 在其上叠加 HRV 抑制项、效价项与情境门。
3. **失败可见**：覆盖率不足、HRV 未就绪、离屏、说话过重 → `warming_up` / `insufficient` / `away` / `talking`，而不是给出虚假 `low`。
4. **透明规则先行，个人模型替换**：权重标“暂定”；PSS / SAM-stress 标签达标后用岭回归替换（同 `bp/`、A2、A4、A9）。
5. **非诊断措辞**：界面用“相对压力倾向 / 生理激活偏高”，禁用“你有焦虑症 / 你抑郁了”。
6. **纯函数核心**：`StressModel.estimate` 只吃 `WindowFeatures` + `PersonalBaseline` + `StressContext`，便于合成特征单元测试。

---

## 2. 能力范围与精度预期

### 2.1 依赖矩阵

| 能力 | 眼动 | 门控 rPPG / HRV | `--affect` | 个人基线 | 自评标签 | 成熟度 |
|------|------|-----------------|------------|----------|----------|--------|
| L0 就绪 / 失败态 | 推荐 | **必需** | 否 | 否 | 否 | 可用（复用现有门控） |
| L1 规则指数 S | 推荐（情境） | **必需** | 可选 | **必需** | 否 | 第一阶段目标 |
| L2 等级标签 | 推荐 | **必需** | 可选 | **必需** | 否 | 第一阶段目标 |
| 与 A2/A4/A9 消歧 | A2/A4 开 | 是 | A9 开时更强 | 是 | 否 | 第一阶段 |
| 个人岭回归 | 同规则 | 同规则 | 可选特征 | 是 | **PSS / SAM-stress** | 第二阶段 |
| `lf_hf` / `pnn50` 窗口特征 | 否 | 需暴露 | 否 | 是 | 否 | S0 增量 |

### 2.2 精度预期

| 能力 | 预期表现（正常光照、正脸、50–60 cm、坐姿少动） | 主要限制 |
|------|-----------------------------------------------|----------|
| 静息 vs 心算 / TSST 式压力段 | 个人内窗口级 AUC ≥ 0.70（规则版）；岭回归后 Spearman ρ(S, 标签) ≥ 0.40 | 说话、体动、兴奋混淆；HRV 需 ≥ 60 s |
| `elevated`/`high` 在压力段时间占比 | 显著高于静息段（配对检验 p < 0.05，≥ 5 次会话） | 基线过短或覆盖率低时失败态增多 |
| 与疲劳段区分 | 困倦会话中 `high` 误报率 ≤ 15%（在疲劳 ≥ mild 的窗口） | 疲劳晚期偶发 HR 上升 |
| 与愉快激活区分 | 愉悦视频段中，有 affect 时 Stress `high` ≤ 10% | 无 affect 时特异性下降，靠情境与验收说明 |
| 绝对“临床压力分” | **不支持** | 无诊断标签、无常模、无医学器械流程 |

**为什么不追求“焦虑准确率”**：公开焦虑 / 抑郁分类多依赖临床访谈或问卷常模，与桌面 rPPG 场景分布不同；本文验收全部采用**个人内诱发范式**（§8、§12）。

### 2.3 输入条件

在眼动 / 融合文档输入条件基础上：

| 项 | 要求 |
|----|------|
| 姿态 | 坐姿相对静止；头姿 \|yaw\|/\|pitch\| 满足眼动质量门；剧烈摆头时门控覆盖率下降，Stress 应进入 `insufficient` |
| HRV | 会话开始后约 60 s 才有稳定 RMSSD；此前只允许弱化的 HR-only 指数或 `warming_up` |
| 说话 | 窗口内 `speech_ratio` 过高时降低置信度；超过阈值输出 `talking`（与 A9 对齐） |
| 离屏 | A4 `away` 或 `gaze_offscreen_ratio` 过高 → `away`，不估压力 |
| 可选表情 | `--affect` 且中性脸可用时，才把效价计入规则；否则权重为 0 |

---

## 3. 总体架构

### 3.1 代码布局

```text
fusion/                     # 增量修改
  config.py                 # 新增 StressConfig；FusionConfig.stress
  types.py                  # StressLevel、StressContext（或放 states/stress.py）
  gated_hr.py               # GatedHRV 增加 pnn50；保持 lf_hf
  windows.py                # 暴露 lf_hf、pnn50（及 _cov）；可选 stress 派生特征
  labels.py                 # LabelKind 增加 pss / sam_stress；探针 API
  states/
    arousal.py              # 不改口径；Stress 调用 arousal_physio
    stress.py               # 新增 StressModel → StateEstimate（§7）
    fatigue.py / load.py / affect.py   # 只读上下文，不反向依赖 stress

scripts/
  fusion_realtime.py        # --stress 开关、面板、按键探针
  stress_protocol.py        # 静息 vs TSST 式 / 心算压力范式（§8）
  train_stress_model.py     # 可选：从会话汇总训练 stress_ridge_v1

tests/fusion/               # 或 tests/stress/
  test_stress_state.py      # 合成 WindowFeatures 驱动
  test_stress_windows.py    # lf_hf / pnn50 暴露

models/stress/              # gitignore；个人模型 JSON
data/fusion/subjects/<id>/stress_<UTC>/   # 范式会话
```

包依赖方向：`scripts/` → `fusion/states/stress.py` → `fusion/states/arousal.py` + `fusion/baseline` + 窗口特征。`stress` **不**依赖 `affect/` 包本身；只通过窗口特征名与 `StressContext` 读取效价 / 标签。`fatigue` / `load` / `affect` 状态模型不 import `stress`（避免环）。

### 3.2 运行时数据流

```mermaid
flowchart TD
  hub[CaptureHub]
  eye[EyeTracker]
  rppg[rPPG_BVP]
  gate[ArtifactMask_gated_HRV]
  tl[Timeline]
  win[WindowFeatureEngine]
  base[PersonalBaseline]
  fat[FatigueModel_A2]
  load[LoadModel_A4]
  aff[AffectStateModel_A9]
  ctx[StressContext]
  st[StressModel]
  ui[Panel_storage_labels]

  hub --> eye
  hub --> rppg
  eye --> tl
  rppg --> gate
  gate --> win
  tl --> win
  win --> base
  win --> fat
  win --> load
  win --> aff
  win --> st
  base --> st
  fat --> ctx
  load --> ctx
  aff --> ctx
  ctx --> st
  st --> ui
```

关键约束：

- **单次窗口计算**：`lf_hf` / `pnn50` 在 `WindowFeatureEngine` 与 `rmssd`/`sdnn` 同一 `gated_hrv` 调用中写入，禁止为 Stress 再跑一遍峰检测。
- **上下文只读**：`StressContext` 由 `fusion_realtime`（或协议脚本）在调用 `estimate` 前组装；`StressModel` 不实例化其他 StateModel。
- **开关默认关**：未传 `--stress` 时零额外 UI；窗口仍可计算 `lf_hf`/`pnn50`（成本可忽略），或仅在 `--stress` 时写入——实现选后者更清晰（见 §6）。

### 3.3 核心接口

```python
@dataclass
class StressConfig:
    # 见 §5；挂在 FusionConfig.stress
    ...

@dataclass
class StressContext:
    face_present: bool = True
    task_segment: str | None = None
    fatigue_level: str | None = None          # normal/mild/marked/warming_up/...
    load_label: str | None = None             # focused/tense_distracted/...
    engagement_z: float | None = None
    load_z: float | None = None
    affect_label: str | None = None
    valence_z: float | None = None
    arousal_z: float | None = None            # A9 的 A；可与 physio 对照
    affect_enabled: bool = False

class StressModel:
    def __init__(
        self,
        config: FusionConfig | StressConfig | None = None,
        personal: "PersonalStressModel | None" = None,
    ): ...
    def estimate(
        self,
        feats: WindowFeatures,
        baseline: PersonalBaseline,
        *,
        context: StressContext | None = None,
        hour: int | None = None,
    ) -> StateEstimate: ...
    def reset(self) -> None: ...
```

输出统一为现有 `StateEstimate`：

| 字段 | Stress 约定 |
|------|-------------|
| `name` | `"stress"` |
| `value` | 压力指数 S（z），失败态为 `None` |
| `scale` | `"z"`；个人模型阶段仍用 z（标签标准化后预测），不引入临床量表分作为 `scale` |
| `level` | 见 §7.4 |
| `confidence` / `coverage` | §7.5 |
| `contributors` | 前三 `(feature, signed_contribution)` |
| `model` | `rule_v1` 或 `stress_ridge_v1` |

### 3.4 对现有模块的增量修改（一览）

| 文件 | 修改 | 兼容性 |
|------|------|--------|
| `fusion/gated_hr.py` | `GatedHRV` 增加 `pnn50: float \| None`；在 clean IBI 上算 \(pNN50\) | 旧调用方忽略新字段即可；构造处补默认 `None` |
| `fusion/windows.py` | 在 HRV 块写入 `lf_hf`、`pnn50`（及覆盖率语义与 `_fv`） | 新列；旧消费者不读则无影响 |
| `fusion/config.py` | `StressConfig` + `FusionConfig.stress` + `from_dict` mapping | 缺省字段用 default_factory |
| `fusion/labels.py` | `LabelKind` 增加 `"pss"`、`"sam_stress"`；`add_pss` / `add_sam_stress` / 探针超时 API | 旧 kind 不变 |
| `fusion/states/stress.py` | 新文件 | — |
| `scripts/fusion_realtime.py` | `--stress`；面板；按键；组装 `StressContext` | 默认关闭 |
| `scripts/stress_protocol.py` | 新文件，复用 `task_protocol` 基础设施 | — |
| `tests/...` | 合成特征与 HRV 单元测试 | — |

可选后续（不阻塞 S1）：`PersonalStressModel` 可放在 `fusion/states/stress_model.py` 或 `fusion/stress_model.py`，结构对齐 `affect/model.py` / `bp/model.py`。

---

## 4. 特征层增量

### 4.1 门控 HRV：暴露 `lf_hf`，补齐 `pnn50`

`gated_hrv` 现状（已实现）：

- 产出 `rmssd`、`sdnn`、`n_clean_ibi`、`lf_hf`、`coverage`
- `lf_hf` 仅在 `coverage >= hrv_lfhf_min_coverage`（默认 0.85）且 IBI 数足够时计算
- **未**计算 `pnn50`

**新增 `pnn50`**：

\[
\mathrm{pNN50} = \frac{\#\{\lvert \mathrm{NN}_{i+1}-\mathrm{NN}_i\rvert > 50\,\mathrm{ms}\}}{\#\{\text{相邻 clean NN 对}\}}
\]

- 与 RMSSD 相同，只使用**时间上原本相邻且均 clean** 的 IBI 对
- 单位：比例 [0, 1]（窗口特征字典中也可用 0–100 百分比，但需与 `bp/features.py` 对齐；**建议统一为 [0, 1]**，在 `meta` 注明 `pnn50_unit=ratio`）
- IBI 对不足时返回 `None`

`GatedHRV` 建议字段顺序：

```text
rmssd, sdnn, n_clean_ibi, lf_hf, pnn50, coverage, t_end
```

### 4.2 窗口特征（`windows.py`）

在现有 `rmssd` / `sdnn` 写入处同步：

| 特征 | 窗口 | 来源 | 覆盖率规则 |
|------|------|------|------------|
| `lf_hf` | w60 | `gated_hrv.lf_hf` | 与 HRV 相同；`None` 时 `_fv` 置空 |
| `pnn50` | w60 | `gated_hrv.pnn50` | 同上 |

**何时计算**：建议**始终**随 HRV 计算（开销可忽略），以便无 `--stress` 时也能离线分析；面板与状态只在 `--stress` 时实例化 `StressModel`。

可选派生（第一阶段可不做，留给个人模型特征表）：

| 特征 | 含义 |
|------|------|
| `hr_rmssd_conflict` | \(\mathrm{z}(\mathrm{HR}) - \mathrm{z}(\mathrm{RMSSD})\) 的窗口值（高 HR + 低 RMSSD 同向压力） | 
| `stress_speech_ratio` | 复用 `speech_ratio`，不单列 |

### 4.3 复用特征（不新算）

| 特征 | 在 Stress 中的角色 |
|------|-------------------|
| `hr_gated` | 唤醒 / 压力 + |
| `rmssd` / `sdnn` | 副交感抑制：压力时预期 ↓ |
| `lf_hf` | 交感相对优势：压力时预期 ↑ |
| `pnn50` | 与 RMSSD 同向；冗余但可提高稳健性 |
| `head_speed_mean` | 辅助激活；说话时慎用 |
| `blink_rate` | 情境依赖；压力下常 ↑，视觉任务下可能 ↓ |
| `perclos` / `yawn_rate` / `long_closure_rate` | **反向证据**（疲劳） |
| `speech_ratio` | 降级置信度 |
| `expr_valence_mean` 等 | 仅 `--affect`；负向支持压力 |
| `facial_activity_med` | 经 `arousal_physio` 进入唤醒项 |

---

## 5. 配置（`StressConfig`）

挂在 `FusionConfig.stress`，风格对齐 `FatigueConfig` / `LoadConfig` / `AffectConfig`。

```python
@dataclass
class StressConfig:
    enabled_by_default: bool = False

    # --- Stage-1 rule weights (provisional) ---
    weight_arousal_physio: float = 0.35   # shared composite
    weight_rmssd: float = 0.20            # sign − on z（低 RMSSD → 高 S）
    weight_lf_hf: float = 0.15            # sign +
    weight_pnn50: float = 0.10            # sign −
    weight_hr_gated: float = 0.10         # 额外 HR；与 physio 部分重叠，权重宜低
    weight_valence: float = 0.15          # sign − on valence_z；affect 关闭则跳过
    weight_head_speed: float = 0.05       # sign +
    # 显式不纳入第一阶段：perclos（只做门控）、pupil_resid（实验性）

    # --- Levels (z units) ---
    elevated_th: float = 0.7
    high_th: float = 1.5
    high_hold_s: float = 30.0            # 进入 high 需连续保持
    label_stable_steps: int = 2          # 刷新步数

    # --- Fail-visible / gating ---
    min_features: int = 3
    hrv_ready_s: float = 60.0
    speech_ratio_partial: float = 0.4    # 降权
    speech_ratio_block: float = 0.8      # → talking
    offscreen_away_th: float = 0.7       # 对齐 LoadConfig
    min_gated_coverage: float = 0.5

    # --- Context modifiers (multipliers on S or conf) ---
    fatigue_mild_scale: float = 0.5
    fatigue_marked_block: bool = True    # marked → fatigue_dominant
    pleasant_activated_scale: float = 0.4
    effort_task_scale: float = 0.7       # 0back/2back/reading + 非负效价
    tense_distracted_boost: float = 1.1  # 轻度加强，避免主导

    # --- Probes ---
    sam_stress_interval_s: float = 900.0
    sam_stress_timeout_s: float = 10.0
    pss_after_protocol: bool = True

    # --- Personal model ---
    ridge_alpha: float = 1.0
    min_labeled_windows: int = 120
    min_protocol_sessions: int = 6
    enable_rho: float = 0.40
    enable_sign_agree_frac: float = 0.70
```

`FusionConfig.from_dict` 的 `mapping` 增加 `"stress": StressConfig`。

---

## 6. 窗口与基线约定

- 压力指数主特征使用 **w60**（与 HRV 一致）；刷新步长仍为 `WindowsConfig.step_s`（5 s）。
- `PersonalBaseline`：与 A2/A4/A9 共用；基线段优先取任务 `rest` / 会话前静息，要求被试相对放松。
- 新特征 `lf_hf`、`pnn50` 必须进入基线统计键集合；基线未就绪时 `estimate` 返回 `warming_up`。
- `coverage < min_feature_coverage`（默认 0.6）的特征值视为缺失（现有 `_fv` 行为）。

---

## 7. 压力状态层（`fusion/states/stress.py`）

### 7.1 Stage-1 规则指数

先计算共享生理唤醒（与 A4/A9 同函数）：

```python
ar = arousal_physio(
    feats, baseline,
    load_cfg=..., affect_cfg=...,
    hour=hour,
    blink_sign=blink_sign_from_context(...),
    include_experimental=False,
    hrv_ready=session_t >= cfg.hrv_ready_s,
)
```

再在规则特征上合成 S：

\[
S_{\mathrm{raw}} = \frac{\sum_i w_i\, s_i\, z_i}{\sum_i w_i}
\]

| 特征 / 项 | 方向 \(s_i\) | 默认权重 | 条件 |
|-----------|--------------|----------|------|
| `arousal_physio` 输出 z | + | `weight_arousal_physio` | 可用则计入；本身已含 HR、RMSSD 等 |
| `rmssd`（再次显式） | − | `weight_rmssd` | HRV 就绪；强调副交感抑制 |
| `lf_hf` | + | `weight_lf_hf` | 非空 |
| `pnn50` | − | `weight_pnn50` | 非空 |
| `hr_gated` | + | `weight_hr_gated` | 覆盖率足够 |
| `valence_z` 或窗口 `expr_valence_mean` 的 z | − | `weight_valence` | `context.affect_enabled` |
| `head_speed_mean` | + | `weight_head_speed` | `speech_ratio` 低于 partial |

> **关于双重计入 RMSSD/HR**：`arousal_physio` 已含二者。Stage-1 仍保留较小的显式 `rmssd`/`hr_gated`/`lf_hf` 权重，是为了让“HRV 抑制”在解释贡献里可见，并在 `lf_hf` 可用时提高特异性。个人模型阶段由岭回归重学，允许系数为 0。文档与单元测试需锁定这一合成定义，防止与 A9 的 A 数值被误当成 Stress。

**情境修正**（在 \(S_{\mathrm{raw}}\) 之后）：

| 条件 | 动作 |
|------|------|
| `fatigue_level == marked` 且 `fatigue_marked_block` | 不输出高压力；`level=fatigue_dominant`，`value` 可保留但 UI 灰显 |
| `fatigue_level == mild` | \(S \leftarrow S \cdot\) `fatigue_mild_scale` |
| `affect_label == pleasant_activated` | \(S \leftarrow S \cdot\) `pleasant_activated_scale` |
| 任务 ∈ `{0back,2back,reading}` 且（无 affect 或 `valence_z ≥ 0`） | \(S \leftarrow S \cdot\) `effort_task_scale`（努力激活 ≠ 压力） |
| `load_label == tense_distracted` | \(S \leftarrow S \cdot\) `tense_distracted_boost` |
| `load_label == away` 或离屏 | 直接 `away` |
| `speech_ratio > speech_ratio_block` | `talking` |
| `speech_ratio > speech_ratio_partial` | 去掉 `head_speed`；置信度 × \((1 - 0.5 r_s)\) |

### 7.2 与 A9 `unpleasant_activated` 的关系

| 场景 | 预期 |
|------|------|
| 两者皆高 | 一致：面板可显示“压力倾向（与紧张情绪一致）” |
| Stress 高、A9 中性 | 常见于面无表情的桌面压力；**允许**，不强制降级 |
| Stress 低、A9 `unpleasant_activated` | 可能短时表情或低生理覆盖；Stress 不抬高，避免表情噪声主导 |
| A9 `pleasant_activated` | 强制下调 S（§7.1） |

Stress **不是** A9 象限的别名；禁止实现成 `if affect_label == unpleasant_activated: level=high`。

### 7.3 与 A4 `tense_distracted` 的关系

`tense_distracted` = 低投入 + 高负荷。它是压力的**弱支持证据**，不是充分条件：走神 + 咖啡因 / 兴奋也可接近该象限。因此只做 `tense_distracted_boost`，且 `contributors` 中可出现 `context:tense_distracted`，但权重不得超过主生理项。

### 7.4 等级标签（失败可见）

| `level` | 条件 | 界面文字（示例） |
|---------|------|------------------|
| `warming_up` | 基线未就绪或会话 < `hrv_ready_s` 且关键特征不足 | 校准中 |
| `insufficient` | 可用特征 < `min_features`，或门控覆盖率过低 | 信号不足 |
| `away` | 人脸丢失 / 离屏 | 不在座位 |
| `talking` | 说话占比过高 | 说话中，暂不可靠 |
| `fatigue_dominant` | 疲劳 marked 门控 | 疲劳为主，不解读为压力 |
| `low` | \(S <\) `elevated_th` | 相对放松 |
| `elevated` | `elevated_th` ≤ \(S <\) `high_th` | 相对紧张 |
| `high` | \(S ≥\) `high_th` 且持续 ≥ `high_hold_s` | 压力偏高（仅供参考） |

**稳定性**：

- 标签需连续 `label_stable_steps`（默认 2）一致才切换
- `high` 额外要求时间保持 `high_hold_s`，避免单窗口尖峰
- 从 `high` 回落可更快（进入 `elevated`/`low` 不要求 hold），减少“卡在 high”
- `value`（S）可用时间常数 ~15 s 的指数平滑仅用于显示；原始 S 写入 `windows.csv`

### 7.5 置信度与可解释性

\[
\mathrm{conf} = \mathrm{clip}\big(
  0.4\cdot\mathrm{cov}
  + 0.3\cdot n_{\mathrm{used}}/n_{\mathrm{total}}
  + 0.3\cdot\mathrm{agree}
\big), 0, 1\big)
\cdot (1 - 0.5\, r_s)
\cdot m_{\mathrm{ctx}}
\]

- `cov`：所用特征覆盖率均值  
- `agree`：`arousal_physio` 符号与（若有）A9 `arousal_z` 同号为 1，异号为 0；无 A9 时取 0.5；若 `valence` 计入且为负，再与高 S 同向则 agree 向 1 靠拢（实现可用简单规则）  
- `m_ctx`：疲劳 mild 时 ×0.8 等  
- `conf < 0.3`：UI 只显示灰色“不确定”，不强调 `elevated`/`high`  
- 始终展示前三贡献特征，例如 `rmssd −1.1, lf_hf +0.8, arousal_physio +0.6`

### 7.6 Stage-2：个人岭回归

| 项 | 设计 |
|----|------|
| 标签 | ① SAM-stress 1–9（§8.2）；② 协议结束后 PSS-10 总分（可选，会话级）；窗口标签取探针前 60 s 特征 |
| 模型 | 标准化 + 岭回归 + JSON，对齐 `bp/model.py` / `affect/model.py`；预测连续压力分，再映射到与规则相同的 level 阈值（或在标签空间拟合后反标准化） |
| 特征 | 附录 A 全部压力相关特征 + `arousal_physio` 各分量（若拆出）+ 可选 affect 特征；**不含**临床问卷文本 |
| 数据量 | ≥ `min_protocol_sessions`（6）次压力范式，或 ≥ `min_labeled_windows`（120）个 SAM-stress，先到为准 |
| 启用条件 | 留一会话 CV：Spearman ρ ≥ `enable_rho`，且与规则指数同号的会话占比 ≥ `enable_sign_agree_frac` |
| 文件 | `models/stress/<subject_id>_stress.json`，`kind = "stress_ridge_v1"` |
| 回退 | 连续 3 个会话与规则长期反号 → 自动回退 `rule_v1` 并提示重采标签 |

```python
class PersonalStressModel:
    def fit(self, X: np.ndarray, y: np.ndarray, feature_names: list[str]) -> dict: ...
    def predict(self, feats: WindowFeatures) -> float | None: ...
    def save(self, path: Path) -> None: ...
    @classmethod
    def load(cls, path: Path) -> "PersonalStressModel": ...
```

---

## 8. 标签与压力诱发范式

### 8.1 范式脚本（`scripts/stress_protocol.py`）

复用 `task_protocol.py` 的采集枢纽、中灰 UI、会话落盘结构；块设计对标简化 TSST + 心算（**不做真实公众演讲观众**，避免伦理过度）：

| 段 | 建议时长 | 内容 | 目标 |
|----|----------|------|------|
| 静息基线 `rest` | 3–5 min | 中灰十字，安静坐姿 | 低 S |
| 准备说明 | 30 s | 告知接下来有计时与表现反馈 | 轻度预期 |
| 心算压力 `arith_stress` | 3 min | 限时连续减 13（或 7）；答错短促提示并重置；可选倒计时条 | 高 S |
| 演讲想象 / 口述 `speech_prep`（可选） | 2 min | 要求看镜头准备 1 min 自我介绍，再限时口述；**本机、无上传、可跳过** | 社会评价压力近似 |
| 恢复 `rest` | 3 min | 中灰十字或缓慢呼吸提示 | S 回落 |
| 问卷 | — | SAM-stress；可选 PSS-10 | 标签 |

CLI 示例：

```bash
python scripts/stress_protocol.py --subject self --camera 0 \
  --blocks rest,arith_stress,rest \
  --block-s 180

python scripts/stress_protocol.py --subject self --camera 0 \
  --blocks rest,arith_stress,speech_prep,rest --with-pss
```

约定：

- 任务分段写入 `LabelStore.add_task`，段名纳入 A4 命名空间，新增：`arith_stress`、`speech_prep`（`affect_protocol` 已有 `stress`，语义对齐为压力诱发，实现时统一文档别名表）
- 与 `task_protocol` 的 `arith` 区别：`arith_stress` **强制**负面反馈 / 限时压力；普通 `arith` 仍可用于纯负荷
- 被试可随时 `s` 跳过、`q` 结束；禁止侮辱性反馈文案
- `--stress` 逻辑在协议内默认开启（写 windows 状态列）

### 8.2 自评量表

| 量表 | 形式 | 触发 |
|------|------|------|
| SAM-stress | 1–9（1 毫无压力，9 极度紧张 / 有压力） | 范式每段结束；日常 `--stress` 下每 `sam_stress_interval_s` 弹一次 |
| SAM 效价 / 唤醒 | 可选，复用 A9 | 若同时 `--affect`，可一次弹三题或复用已有 SAM |
| PSS-10 | 10 题 0–4，会话总分 | 协议结束可选；**会话级标签**，用于趋势，不直接当窗口回归的唯一 y |

`labels.jsonl` 示例：

```json
{"t": 920.1, "kind": "sam_stress", "value": 7, "latency_s": 2.1}
{"t": 1100.0, "kind": "pss", "value": 18, "detail": {"items": [2,1,3,2,1,2,2,1,2,2], "version": "pss10_v1"}}
```

`LabelStore` 增量：

- `LabelKind` 增加 `"sam_stress"`、`"pss"`
- `add_sam_stress` / `add_pss`
- `maybe_prompt_sam_stress` / `resolve_sam_stress` / `skip_sam_stress_if_timeout`（镜像 KSS/SAM API）

**为什么不用临床结构化访谈**：超出口头与合规边界；日常探针必须秒级完成。

---

## 9. 脚本与 CLI

### 9.1 实时：`scripts/fusion_realtime.py --stress`

```bash
python scripts/fusion_realtime.py --camera 0 --subject self --stress
python scripts/fusion_realtime.py --camera 0 --subject self --stress --affect
```

行为：

- 加载 `FusionConfig.stress`；实例化 `StressModel`；若存在 `models/stress/<subject>_stress.json` 则尝试个人模型
- 每窗口组装 `StressContext`（来自 Fatigue/Load/Affect 最新估计）
- 面板：S 数值与火花线、level、置信度、前三贡献、HR/RMSSD/LF-HF 只读小字、与 A2/A4/A9 一致性提示
- 按键建议：`p` 弹出 SAM-stress；`m` 仍为手动标记
- 前 60 s：`warming_up`；基线不足同 A2

### 9.2 范式与训练

```bash
python scripts/stress_protocol.py --subject self --camera 0 --blocks rest,arith_stress,rest
python scripts/train_stress_model.py --subject self   # S3+；可选独立脚本
```

### 9.3 离线（可选，S2+）

可扩展 `analyze_affect_video.py` 或新增 `analyze_stress_video.py`：在有 rPPG 的视频上重放窗口与规则 S；无摄像头标签时只做特征导出。不阻塞 S1。

---

## 10. 存储与数据格式

### 10.1 目录

```text
data/fusion/subjects/<subject_id>/
  fusion_<UTC>/                 # --stress 时 windows/summary 增列
  stress_<UTC>/                 # stress_protocol 会话
    windows.csv
    labels.jsonl
    summary.json
    protocol_results.json

models/stress/
  <subject_id>_stress.json      # stress_ridge_v1
```

`data/`、`models/` 已被 `.gitignore` 忽略。

### 10.2 `windows.csv` 新增列

| 列 | 说明 |
|----|------|
| `lf_hf` / `lf_hf_cov` | w60 |
| `pnn50` / `pnn50_cov` | w60，ratio |
| `stress_z` | S（原始，未显示平滑） |
| `stress_level` | §7.4 |
| `stress_conf` | [0, 1] |
| `stress_top3` | JSON 字符串 |
| `stress_model` | `rule_v1` / `stress_ridge_v1` |

### 10.3 `summary.json` 新增

```json
{
  "states": {
    "stress": {
      "model": "rule_v1",
      "stress_median": 0.1,
      "time_in_level": {
        "low": 0.55,
        "elevated": 0.20,
        "high": 0.05,
        "warming_up": 0.08,
        "insufficient": 0.05,
        "talking": 0.04,
        "away": 0.02,
        "fatigue_dominant": 0.01
      },
      "rest_vs_stress_auc": null,
      "calibrated_personal": false
    }
  }
}
```

### 10.4 默认不存逐帧生物特征

与 affect 相同：默认只存窗口聚合与标签；不新增逐帧压力 CSV。

---

## 11. 依赖与性能

### 11.1 依赖

**不新增第三方依赖。** LF/HF 已用 `scipy.signal.welch`；岭回归用 numpy（同 `bp`）。

### 11.2 性能预算

| 负载 | 预估 |
|------|------|
| `pnn50` 计算 | ≪ 0.1 ms / 窗口 |
| `StressModel.estimate` | < 1 ms / 5 s |
| 面板 | 可忽略 |

开启 `--stress` 后不应导致眼动帧率额外下降；与 `--affect` 同时开时瓶颈仍在 blendshape / rPPG，不在 Stress。

---

## 12. 测试与验证

### 12.1 单元测试（无需摄像头）

| 模块 | 用例 |
|------|------|
| `gated_hrv` / `pnn50` | 合成规则 IBI：已知相邻差 → 期望 pNN50；全差 ≤50 ms → 0；不足 IBI → None |
| `windows` | mock `gated_hrv` 返回含 `lf_hf`/`pnn50` → 特征字典出现且 coverage 门控正确 |
| `StressModel` 规则 | 高 HR + 低 RMSSD + 高 lf_hf → `elevated`/`high`；基线未就绪 → `warming_up`；特征不足 → `insufficient` |
| 疲劳门控 | `fatigue_level=marked` → `fatigue_dominant`，不出现 `high` |
| 愉悦激活 | `pleasant_activated` → S 明显下降 |
| 努力任务 | `task_segment=2back` 且 valence≥0 → S 被 `effort_task_scale` 缩放 |
| 说话 / 离屏 | → `talking` / `away` |
| 标签稳定 | 单步尖峰不切换 `high`；需 hold |
| 与 `arousal_physio` | 回归：同一 feats 下调用不抛错；贡献可解释 |

### 12.2 实测验证

| 能力 | 方法 | 通过标准 |
|------|------|----------|
| 特征暴露 | 实时 2 min 静息 | `windows.csv` 中 `lf_hf`/`pnn50` 在覆盖率足够时非空比例合理 |
| 诱发区分 | §8.1 ≥ 5 次会话 | 压力段 vs 静息段窗口 AUC(S) ≥ 0.70 |
| 标签相关 | 同上 | S 与 SAM-stress Spearman ≥ 0.40（规则版尽力；个人模型必须达到） |
| 疲劳区分 | 困倦晚间会话 | 疲劳 ≥ mild 窗口 `high` 率 ≤ 15% |
| 愉悦混淆 | 有 `--affect` 的愉悦视频段 | `high` ≤ 10% |
| 稳定性 | 中性静息 10 min | 标签切换 ≤ 3 次 / 分；`low` 为主 |
| 性能 | 开 `--stress` | 帧率相对基线下降 ≈ 0 |

验证数据：`data/fusion/eval/stress/`；结果写入附录 C。

---

## 13. 隐私、伦理与合规

在眼动 §10、融合 §19、affect §13 基础上强调：

| 约定 | 做法 |
|------|------|
| 非医疗 | CLI、面板、文档固定声明：研究原型，**不能**用于焦虑 / 抑郁诊断、治疗决策或急救 |
| 全部本机 | 无网络推理；演讲段视频不上传、默认不落盘原视频 |
| 仅限自用 | 禁止用于监控员工、学生、面试者 |
| 措辞 | “相对压力倾向”“生理激活偏高（个人基线）”；禁止“你有焦虑症” |
| 敏感推断 | 压力 / 情绪推断在部分法域属于高度敏感；二次开发需自行合规（欧盟 AI 法案对工作场所情绪识别的限制等） |
| 同意与删除 | 导出需知情同意；提供 `--forget` 或文档说明删除 `models/stress` 与 `stress_*` 会话目录 |
| PSS | 仅作自评研究标签；不提供临床解释常模告警 |

---

## 14. 里程碑

| 阶段 | 交付 | 验收 |
|------|------|------|
| **S0 特征打通** | `GatedHRV.pnn50`；`windows.py` 写入 `lf_hf`、`pnn50`；单元测试；`StressConfig` 挂入 `FusionConfig`（可先空转） | 实时会话 CSV 可见新列；旧测试全过；无 `--stress` 行为不变 |
| **S1 规则状态** | `fusion/states/stress.py`；`StressContext`；失败可见 level；`--stress` 面板与 `windows`/`summary` 状态列 | §12.1 规则单测全过；手动静息 vs 心算可肉眼区分 |
| **S2 标签与范式** | `LabelStore` 探针；`stress_protocol.py`；段名与落盘 | 跑通 1 次完整协议；`labels.jsonl` 含 `sam_stress` |
| **S3 验证与消歧** | 按 §12.2 收 ≥5 会话；实现疲劳 / 愉悦 / 努力情境修正的实测报告 | AUC ≥ 0.70；附录 C 首填；混淆用例达标 |
| **S4 个人模型** | `stress_ridge_v1` 训练 / 加载 / 回退；可选 `train_stress_model.py` | §7.6 启用条件；回退路径可测 |

顺序理由：S0 不依赖 UI，可与其他工作并行；S1 依赖 S0 与现有 A2/A4；S2 为 S3/S4 提供标签；S4 必须在标签累积之后。

---

## 15. 风险与决策

### 15.1 风险

| 风险 | 影响 | 缓解 |
|------|------|------|
| 认知负荷 / 兴奋与压力混淆 | 假阳性 | 效价门控、努力任务降权、`pleasant_activated` 降权；验收分情境 |
| 疲劳时 HR 变异 | 假阳性 | `fatigue_dominant` / mild 缩放 |
| LF/HF 在短窗口不稳、rPPG 噪声 | 特征空洞 | 高覆盖率门；缺失则降权而非填 0；失败可见 |
| 无表情时特异性下降 | 只能反映“激活” | 文档诚实；鼓励 `--affect`；个人模型 |
| 被当成医疗设备 | 法律与伤害风险 | §13；UI 文案；非目标写死 |
| 与 A9 面板互相矛盾 | 用户困惑 | §7.2 关系表；一致性提示而非强制合一 |
| 说话 / 运动伪影 | HRV 失真 | 门控 + talking 态 |
| 个人模型过拟合 | 误导 | 留一会话 CV；反号回退 |

### 15.2 已定决策

| 问题 | 决定 | 理由 |
|------|------|------|
| 输出类型 | `StateEstimate`（与 A2 同） | 复用面板与存储，不新造平行类型 |
| 生理唤醒 | 调用 `arousal_physio`，不复制公式 | 防止 A4/A9/A10 口径分叉 |
| 与 A9 关系 | 独立状态；重叠时解释，不别名 | unpleasant_activated ≠ 可部署的压力定义 |
| 表情 | 可选增强，非必需 | 桌面独处表情稀少 |
| Stage-1 | 透明加权 z 指数 | 与 A2/A4/A9 路线一致 |
| Stage-2 | 个人岭回归 + JSON | 同 bp/affect |
| 临床诊断 | 明确不做 | 伦理与能力边界 |
| 新依赖 | 不新增 | 现有栈足够 |
| `pnn50` 单位 | 窗口层用 [0,1] ratio | 与 z 分数、覆盖率一致；写入 meta |

### 15.3 待定

1. `speech_prep` 段是否默认纳入协议，还是仅 `--social-eval` 显式开启（伦理与依从性）  
2. PSS-10 是否值得做窗口级插值，或仅会话级元数据  
3. 是否把 `sdnn` 显式纳入规则权重（与 RMSSD 高度相关）  
4. 日常 SAM-stress 弹窗默认 15 min 是否过频  

---

## 附录 A. 压力特征字典（并入 `fusion_features_v2`）

| 特征 | 窗口 | 来源 | 单位 | 用于 |
|------|------|------|------|------|
| `hr_gated` | w10 | A1 | bpm | S、唤醒 |
| `rmssd` | w60 | A1 | ms | S（−） |
| `sdnn` | w60 | A1 | ms | 第二阶段 |
| `lf_hf` | w60 | §4.1 | 比值 | S（+） |
| `pnn50` | w60 | §4.1 | [0,1] | S（−） |
| `arousal_physio` | （合成） | `arousal.py` | z | S（+） |
| `head_speed_mean` | w30 | 现有 | °/s | S（+，弱） |
| `blink_rate` | w60 | 现有 | 次/分 | 经 physio / 情境 |
| `speech_ratio` | w30 | 现有 | [0,1] | 置信度 |
| `gated_coverage` | w10 | A1 | [0,1] | 失败可见 |
| `expr_valence_mean` | w30 | A9 | [-1,1] | 可选 S（−） |
| `perclos` / `yawn_rate` | w60/w300 | A2 | — | 仅情境门，不进加权和 |

## 附录 B. 术语

| 术语 | 含义 |
|------|------|
| 急性压力 | 分钟级威胁 / 需求评估引起的生理心理反应 |
| TSST | Trier Social Stress Test，经典实验室社会评价压力范式 |
| RMSSD | 相邻正常心搏间期差的均方根，副交感相关 |
| LF/HF | 心率变异低频与高频功率比；解释有争议，本文仅作个人内相对特征 |
| pNN50 | 相邻 NN 间期差 > 50 ms 的比例 |
| PSS-10 | Perceived Stress Scale 10 项，主观压力自评 |
| SAM-stress | 本设计采用的 1–9 单题压力探针 |
| 失败可见 | 不可靠时显式输出失败态，而非沉默给出正常值 |

## 附录 C. 实测结果

（各里程碑验收后填写）

## 附录 D. 变更记录

| 版本 | 变更 |
|------|------|
| v0.1 | 初稿：A10 Stress 一等公民；与 A2/A4/A9 区分；Stage-1 规则指数（唤醒 + HRV 抑制 + 可选负效价 + 情境）；Stage-2 个人岭回归；`StressConfig` / `StressModel` / `--stress` / LabelStore / 范式；S0–S4；非诊断伦理约束；实现清单 |

## 附录 E. 实现清单（另一 Agent 可单独按此编码）

> 目标：不读聊天记录、只读本文与现有代码即可完成 S0–S2；S3–S4 需数据。

### E.1 S0 — 特征与配置

1. **`fusion/gated_hr.py`**
   - [ ] `GatedHRV` 增加字段 `pnn50: float | None = None`
   - [ ] 在 clean 相邻 IBI 对上计算 pNN50（ms 差 > 50）；无对则 `None`
   - [ ] 所有 `GatedHRV(...)` 构造处补齐参数
   - [ ] 单测：规则 IBI 序列

2. **`fusion/windows.py`**
   - [ ] 在现有 `rmssd`/`sdnn` 赋值旁增加：
     - `values["lf_hf"] = _fv(hrv.lf_hf, hrv.coverage, min_cov)`
     - `values["pnn50"] = _fv(hrv.pnn50, hrv.coverage, min_cov)`
   - [ ] 确认 CSV 导出遍历 `values` 时自动带上新键（若有白名单则更新白名单）

3. **`fusion/config.py`**
   - [ ] 新增 `@dataclass StressConfig`（字段见 §5）
   - [ ] `FusionConfig.stress: StressConfig = field(default_factory=StressConfig)`
   - [ ] `from_dict` 的 `mapping` 增加 `"stress": StressConfig`

4. **导出**
   - [ ] 如有 `fusion/__init__.py` / `fusion/states/__init__.py` 需要的符号，S1 再导出 `StressModel`

5. **测试**
   - [ ] `tests/fusion/test_stress_hrv_features.py`（或并入现有 gated_hr 测试）
   - [ ] 跑现有 `pytest` 确保无回归

### E.2 S1 — `StressModel` 与实时开关

1. **`fusion/states/stress.py`**（新文件）
   - [ ] 定义 `StressContext` dataclass（§3.3）
   - [ ] 实现 `StressModel.__init__`：接受 `FusionConfig | StressConfig`
   - [ ] 实现失败态短路径：`away` / `warming_up` / `insufficient` / `talking` / `fatigue_dominant`
   - [ ] 调用 `arousal_physio` + 规则表加权（§7.1）
   - [ ] 情境缩放（§7.1 表）
   - [ ] level 映射 + `high_hold_s` + `label_stable_steps`（实例状态）
   - [ ] 返回 `StateEstimate(name="stress", ...)`
   - [ ] `reset()` 清 hold / stable 状态
   - [ ] **禁止** `if affect_label == "unpleasant_activated": return high`

2. **`scripts/fusion_realtime.py`**
   - [ ] `add_argument("--stress", action="store_true")`
   - [ ] 当 `args.stress`：创建 `StressModel`；每窗口构建 `StressContext`（从 fatigue/load/affect 最新结果；无 affect 则 `affect_enabled=False`）
   - [ ] 面板绘制 S、level、conf、top3
   - [ ] 将 `stress_*` 写入窗口行 / summary（对齐 fatigue 写法）

3. **测试**
   - [ ] 合成 `WindowFeatures` + 假 `PersonalBaseline`（或最小可用 baseline 夹具）覆盖 §12.1 主路径

### E.3 S2 — 标签与范式

1. **`fusion/labels.py`**
   - [ ] `LabelKind` 增加 `"sam_stress"`、`"pss"`
   - [ ] `add_sam_stress`、`add_pss`
   - [ ] `maybe_prompt_sam_stress` / `resolve_sam_stress` / `skip_sam_stress_if_timeout`
   - [ ] 实时循环接键 `p`（或文档选定键）

2. **`scripts/stress_protocol.py`**
   - [ ] 仿 `task_protocol.py`：参数、中灰 UI、采集会话目录
   - [ ] blocks：`rest`、`arith_stress`（限时+错误反馈）、可选 `speech_prep`、恢复 `rest`
   - [ ] 段结束 SAM-stress；`--with-pss` 收集 PSS-10
   - [ ] 写入 `protocol_results.json` + 复用 fusion 落盘
   - [ ] 帮助文本声明非医疗、可跳过

### E.4 S3 — 验证（研究流程，可不改核心算法）

1. [ ] 按 §8 收集 ≥5 会话  
2. [ ] 离线脚本或 notebook：静息 vs 压力段 AUC、Spearman  
3. [ ] 填写附录 C  
4. [ ] 若努力任务假阳性高：调 `effort_task_scale` / 权重并记录变更于附录 D  

### E.5 S4 — 个人模型

1. [ ] 实现 `PersonalStressModel`（拷贝 `bp/model.py` 或 `affect/model.py` 模式）  
2. [ ] `StressModel.estimate` 在个人模型 `enabled` 时优先预测，并做反号回退计数  
3. [ ] `models/stress/<id>_stress.json` 读写；`kind=stress_ridge_v1`  
4. [ ] 可选 `scripts/train_stress_model.py`：扫描 `stress_*` 会话 + labels 训练  
5. [ ] 单测：fit → predict → save → load；回退逻辑  

### E.6 明确不要做的事

- [ ] 不要添加网络 API / 云端推理  
- [ ] 不要输出“焦虑症 / 抑郁症”标签或风险评分常模  
- [ ] 不要让 A9 象限直接覆盖 Stress level  
- [ ] 不要在未门控的原始 BVP 上算压力  
- [ ] 不要新增第三方依赖包  
- [ ] 不要默认保存原始视频或逐帧脸图  

### E.7 建议实现顺序（文件级）

```text
1. gated_hr.py (pnn50)
2. windows.py (lf_hf, pnn50)
3. config.py (StressConfig)
4. states/stress.py (rule_v1)
5. fusion_realtime.py (--stress)
6. labels.py (sam_stress, pss)
7. stress_protocol.py
8. tests
9. (later) PersonalStressModel + train script
```

---

## 附录 F. 与邻态对照速查

| 问题 | 看谁 |
|------|------|
| 我是不是困了？ | A2 fatigue |
| 我是否在任务上、负荷高不高？ | A4 engagement × load |
| 我情绪愉快还是不愉快、激活还是平静？ | A9 valence × arousal |
| 我相对基线是否处于“有压力的激活”？ | **A10 stress** |

四者可同时为真或互相门控；矛盾时优先信任失败可见态与贡献特征，而不是单一标签断言。
