# 呼吸率与丰富 HRV（R 系列）详细设计

| 项 | 内容 |
|----|------|
| 状态 | 草案 v0.1；**R0–R2 已落地**（`GatedHRV.pnn50`、`gated_respiration`、窗口键 `pnn50` / `lf_hf` / `breathing_rate`、`fusion_realtime` 面板、`tests/fusion/test_respiration_hrv.py`）；R3（消融对照、`eval_respiration.py`、真人引导呼吸验证）未开始。§1.1 描述的是落地前现状 |
| 前置文档 | [`eye_applications_design.md`](eye_applications_design.md)（A1 门控 HR/HRV、A4 负荷）、[`affect_design.md`](affect_design.md)（唤醒 A 的生理来源） |
| 范围 | 把门控 BVP 上的**呼吸率**与更完整的 **HRV 时域/频域指标**提升为融合窗口一等特征，为后续压力 / 紧张状态（A4 负荷 L 的延伸）打基础 |
| 运行形态 | 并入 `fusion_realtime.py` 的单进程实时管线；离线可由 `WindowFeatureEngine` / `gated_hrv` 复算 |
| 性质 | 研究原型，**不是**医疗器械；输出为个人、相对、非诊断的自我觉察生理指标 |

> 全部推理在本机完成，不上传 BVP、IBI 或派生特征。界面与文档一律使用「估计呼吸率 / HRV 指标」，禁止「呼吸暂停 / 心律失常 / 焦虑诊断」等措辞。

阅读建议：先读 §1.4（科学前提），它决定了方法取舍；只想知道“能做到什么程度”看 §2；要实现看 §3–§7；要验证看 §8 与 §12；编码代理按 §16 清单执行。

---

## 1. 背景与目标

### 1.1 现状

| 已有能力 | 与本设计的关系 |
|----------|----------------|
| A1 伪影掩蔽（`fusion/artifacts.py`） | 说话、头动、眨眼等已标成掩蔽区间；呼吸与 LF/HF 必须在高覆盖率下才输出 |
| `fusion/gated_hr.py` → `GatedHR` / `GatedHRV` | 门控 HR；HRV 已算 `rmssd`、`sdnn`、`lf_hf`、`n_clean_ibi`、`coverage`，但 **未算 pNN50 / 呼吸率**，且 `lf_hf` **未进入窗口特征** |
| `fusion/windows.py` → `WindowFeatureEngine` | w60 已写 `rmssd` / `sdnn`；**缺少** `breathing_rate`、`pnn50`、`lf_hf` |
| `bp/features.py` 特征表 | 已声明 `sdnn` / `rmssd` / `pnn50` / `lf_hf` / `breathingrate`；`breathingrate` / `pnn50` 仍依赖上游 heartpy 字典，门控路径不重算 |
| open-rppg `get_prv` + heartpy | 无门控路径可出 `breathingrate`、`pnn50`、`LF/HF`；与 A1「只剔除、不插值」策略不一致 |
| A4 负荷 L（`fusion/states/load.py`） | 第一阶段主要用 HR↑ / RMSSD↓；更丰富的 HRV + RR 是压力维度的自然扩展输入 |
| 情绪唤醒 A（`affect` / `arousal_physio`） | 与 A4 共享生理唤醒口径；本设计补齐特征，不另开第三套算法 |

融合文档 §6.5 已写明：「呼吸率、LF/HF 需要等间隔重采样，掩蔽后可靠性下降，只在 `w60` 覆盖率 ≥ 0.85 时输出」——本文把该约定落成可实现的接口与验收标准。

### 1.2 目标

在一路普通 RGB 摄像头 + 现有 rPPG / 门控管线上，本机实时（每 5 s 刷新、w60 窗口）输出：

| 特征 | 含义 | 时间尺度 | 说明 |
|------|------|----------|------|
| `breathing_rate` | 估计呼吸率（次/分） | w60（可配置 w120） | 来自 RSA / heartpy / 频谱，经覆盖率门控 |
| `pnn50` | \|ΔIBI\| > 50 ms 的比例 | w60 | 时域副交感指标；与 RMSSD 相关但更稳健于个别离群 |
| `lf_hf` | LF/HF 功率比 | w60 | 频域；**仅高覆盖率**时输出 |
| `rmssd` / `sdnn` | （已有） | w60 | 保持现状，仅补质量元数据一致性 |
| 质量元数据 | `hrv_coverage`、`n_clean_ibi`、方法标签、失败原因 | 同窗口 | 失败可见，不做静默瞎猜 |

这些特征进入 `WindowFeatures.values`，供 A4 / 情绪唤醒 / 未来压力状态模型消费；本文**不**定义完整压力诊断模型（见 §1.3）。

### 1.3 非目标

- 医疗级呼吸监测（胸带 / 鼻气流级精度）、睡眠呼吸暂停筛查、COPD 等任何临床用途
- 心电图级 HRV 诊断、心律失常检测、自主神经疾病诊断
- 用单一 LF/HF 断言「交感 / 副交感平衡」或「焦虑水平」（见 §1.4）
- 替换现有门控 HR 算法或改变「HRV 只剔除、不插值」原则
- 新增重型依赖或模型文件（继续使用已有 `heartpy` / `scipy` / `numpy`）
- 麦克风音频呼吸检测；本设计只用 BVP / IBI 派生量
- 多人场景；与 `num_faces=1` 一致

### 1.4 科学前提与设计原则

**前提一：rPPG 呼吸率是间接估计。** 呼吸通过呼吸性窦性心律不齐（RSA）、胸腹运动引起的光路调制等进入面部 BVP。桌面摄像头下，主要可用线索是 **IBI 序列中的 0.1–0.5 Hz 调制**（约 6–30 次/分）。这不是气流计；说话、屏息、不规则呼吸会显著破坏可估计性。

**前提二：HRV 指标对伪影极敏感。** 一个错误的心搏峰可以毁掉 RMSSD / pNN50；LF/HF 还要求相对完整的等间隔重采样。因此：

- 时域（RMSSD、SDNN、pNN50）：**只剔除相交掩蔽的 IBI，不插值**
- 频域（LF/HF）与呼吸率：在干净 IBI（或干净 BVP）上重采样；覆盖率不足则输出 `None`
- 绝不在掩蔽段上「补假心搏」再算 HRV

**前提三：LF/HF 解释脆弱。** 文献对 LF/HF 作为「交感/副交感比值」有大量争议；短时 60 s 窗口的频域分辨率有限。本项目将 `lf_hf` 标为**实验性辅助特征**，UI 与状态层不得单独用它下结论。

**前提四：呼吸率与压力相关但非充分。** 浅快呼吸常见于紧张，也可能来自说话、运动后恢复、主观屏息。状态层必须结合覆盖率、说话占比、头动，以及个人基线 z 分数。

**设计原则**（沿用融合文档 §1.4，并补充）：

1. **门控优先**：所有新特征只在 A1 掩蔽之后计算；与 `gated_hrv` 共用峰检与干净 IBI。
2. **失败可见**：覆盖率不足、说话过多、运动过大时输出 `None` + `reasons`，面板显示 `n/a` 或灰色，不沿用陈旧值装成实时（呼吸率不做 HR 式 stale 回填）。
3. **方法可消融**：呼吸率支持 RSA 频谱 / heartpy /（可选）BVP 低频谱三条路径，配置可切换并写入元数据。
4. **一等公民**：进入 `WindowFeatureEngine` 与 `windows.csv`，而不是只在 `rppg_summary.json` 里偶发出现。
5. **为压力打基础，但不提前实现压力诊断**：本文交付特征与质量门；压力状态模型另立文档（或并入 A4 第二阶段）。
6. **纯函数核心**：`gated_respiration` / 扩展后的 `gated_hrv` 只吃 `BvpSeries` + `IntervalSet` + 配置，便于合成 BVP 单测。

---

## 2. 能力范围与精度预期

### 2.1 依赖矩阵

| 输出 | 门控掩蔽 | 干净 IBI 数 | 覆盖率门槛 | heartpy | 成熟度 |
|------|----------|-------------|------------|---------|--------|
| `rmssd` / `sdnn` | 必需 | ≥ `hrv_min_ibi`（默认 30） | `min_feature_coverage`（窗口层） | 峰检可选 | 已有 / 保持 |
| `pnn50` | 必需 | ≥ `hrv_min_ibi` | 同上 | 否（自算） | 本文新增 |
| `lf_hf` | 必需 | ≥ `hrv_min_ibi` | ≥ `hrv_lfhf_min_coverage`（默认 0.85） | 否（Welch） | 算法已有，窗口暴露新增 |
| `breathing_rate`（RSA / heartpy） | 必需 | ≥ `rr_min_ibi`（默认 40） | ≥ `rr_min_coverage`（默认 0.85） | heartpy 路径需要 | 本文新增 |
| `breathing_rate`（BVP 谱，可选） | 推荐 | 不强制 IBI | ≥ `rr_min_coverage` | 否 | 实验性 |

### 2.2 精度预期

| 能力 | 预期表现（正常光照、正脸、50–60 cm、安静坐姿） | 主要限制 |
|------|-----------------------------------------------|----------|
| 呼吸率（静息、规律腹式） | 与胸带 / 手动计数 MAE ≤ 2 次/分；个人内相关 ρ ≥ 0.7 | 说话、叹息、屏息、不规则呼吸 |
| 呼吸率（桌面自然使用） | 有值窗口占比因人而异；说话段应大量变 `None` | 覆盖率与说话门 |
| pNN50 | 与门控 RMSSD 同窗口 Spearman ≥ 0.8（合成与真人） | 峰检误差、短窗口 |
| LF/HF | 与 open-rppg `get_prv` 在无掩蔽长窗上相对误差中位 ≤ 20% | 60 s 分辨率粗；掩蔽后常空 |
| 说话鲁棒性 | 朗读段有效 `breathing_rate` 输出率 ≤ 20%（应拒绝） | MAR 说话检测漏检时会误报 |
| 运动鲁棒性 | 主动摇头段覆盖率 ↓，特征变 `None`，不出现突变尖峰 | 与 A1 掩蔽质量绑定 |

**验收口径一律个人内、诱发范式**（静息呼吸节律 vs 节拍器引导呼吸；静息 vs 心算），不宣称跨人通用准确率。

### 2.3 输入条件

在融合文档 §2 / 眼动文档输入条件基础上：

| 项 | 要求 |
|----|------|
| 窗口长度 | 呼吸率与 LF/HF 默认 **≥ 60 s**；可选 120 s 提高频谱稳定 |
| 覆盖率 | LF/HF、呼吸率默认 ≥ 0.85；时域 pNN50 随窗口 `min_feature_coverage` |
| 姿态 / 距离 | 与 A1 相同；侧脸与过远导致 BVP SQI 下降时整窗降级 |
| 行为 | 安静、少说话；说话与大幅度头动视为预期失败模式（§6） |

---

## 3. 总体架构

### 3.1 代码布局

```text
fusion/
  gated_hr.py              # 扩展 GatedHRV：+pnn50；新增 gated_respiration / GatedRespiration
  windows.py               # WindowFeatureEngine：暴露 breathing_rate / pnn50 / lf_hf
  config.py                # PhysioFeaturesConfig（或 WindowsConfig 子字段）+ GatingConfig 对齐
  types.py                 # 如需：WindowFeatures 文档化新键（FeatureValue 已是通用字典）

bp/
  features.py              # 门控路径填 pnn50 / breathingrate；与融合口径对齐（可选同步）

scripts/
  fusion_realtime.py       # 面板显示 RR / pNN50 / LF/HF + 质量提示
  # 可选后续：eval_respiration.py（对照节拍器 / 胸带）

tests/fusion/
  test_gated_hr.py         # 扩展：pnn50、lf_hf 门控
  test_respiration.py      # 合成 BVP / 合成 IBI → 呼吸率
  test_windows.py          # 窗口键存在与覆盖率降级
```

包依赖方向不变：`scripts/` → `fusion/` →（可选）`bp/` 仅在会话特征提取时反向调用 `gated_*`。`gated_hr.py` **不**依赖 `windows.py`。

### 3.2 运行时数据流

```mermaid
flowchart TD
  hub[CaptureHub]
  rppg[rPPG_BvpSeries]
  eye[EyeTracker]
  art[artifact_intervals]
  mask[IntervalSet]
  ghr[gated_hr]
  ghrv[gated_hrv_extended]
  grr[gated_respiration]
  win[WindowFeatureEngine]
  base[PersonalBaseline]
  load[LoadState_A4]
  aff[Affect_arousal]
  ui[fusion_realtime_panel]

  hub --> rppg
  hub --> eye
  eye --> art
  art --> mask
  rppg --> ghr
  rppg --> ghrv
  rppg --> grr
  mask --> ghr
  mask --> ghrv
  mask --> grr
  ghr --> win
  ghrv --> win
  grr --> win
  win --> base
  win --> load
  win --> aff
  win --> ui
  ghr --> ui
```

关键约束：

- **峰检只做一次**（每个 w60 步）。`gated_hrv` 与 `gated_respiration` 共享干净 IBI 列表，避免 heartpy 双倍开销。
- 呼吸率**不做** stale 回填：覆盖率一掉就变 `None`，避免把一分钟前的 RR 当成当前值。
- 无效结果仍占用窗口键（`FeatureValue(None, coverage)`），保持 `windows.csv` 列稳定。

### 3.3 核心接口（设计目标）

```python
@dataclass
class GatedHRV:
    rmssd: float | None
    sdnn: float | None
    pnn50: float | None          # 新增；比例 [0, 1]
    n_clean_ibi: int
    lf_hf: float | None          # 已有；窗口将暴露
    coverage: float
    t_end: float | None = None

@dataclass
class GatedRespiration:
    breathing_rate_bpm: float | None   # 次/分
    method: Literal["rsa_welch", "heartpy", "bvp_welch", "none"]
    coverage: float
    n_clean_ibi: int
    reasons: list[str]                 # low_coverage / insufficient_ibi / speech_ratio / ...
    peak_hz: float | None              # 谱峰频率，调试用
    t_end: float | None = None

def gated_hrv(...) -> GatedHRV: ...
def gated_respiration(
    bvp: BvpSeries,
    mask: IntervalSet,
    config: FusionConfig | PhysioFeaturesConfig | GatingConfig | None = None,
    *,
    t_end: float | None = None,
    window_s: float | None = None,
    clean_ibi_s: np.ndarray | None = None,  # 可选：复用 gated_hrv 的干净 IBI
) -> GatedRespiration: ...
```

`WindowFeatureEngine.step` 在 w60 分支写入：

| 键 | 来源 |
|----|------|
| `rmssd` / `sdnn` | 已有 |
| `pnn50` | `GatedHRV.pnn50` |
| `lf_hf` | `GatedHRV.lf_hf`（覆盖率门在 `gated_hrv` 内） |
| `breathing_rate` | `GatedRespiration.breathing_rate_bpm` |
| `hrv_n_clean_ibi` | 可选元数据特征（coverage=1.0） |
| `hrv_coverage` | 可选；或复用已有 `gated_coverage` 语义并在文档中区分 w10/w60 |

### 3.4 对现有模块的增量修改

| 文件 | 修改 | 兼容性 |
|------|------|--------|
| `fusion/gated_hr.py` | `GatedHRV` 增 `pnn50`；实现 `_pnn50`；抽出 `_clean_ibis` 供呼吸复用；新增 `gated_respiration` | 旧调用方忽略新字段即可；若用位置参数构造 `GatedHRV` 需改为关键字（实现时全文替换） |
| `fusion/windows.py` | w60 写入新键；呼吸失败时 `FeatureValue(None, cov)` | 旧测试只断言部分键则仍可通过 |
| `fusion/config.py` | 新增 `PhysioFeaturesConfig`，挂到 `FusionConfig.physio` | 默认值保持现有 HRV 行为 |
| `bp/features.py` | 门控分支填充 `pnn50`、`breathingrate` | 特征列名不变 |
| `scripts/fusion_realtime.py` | 面板行：RR、pNN50、LF/HF、拒绝原因摘要 | 默认开启显示；无值时 `n/a` |
| `tests/fusion/*` | 合成信号单测 | — |

---

## 4. 算法设计

### 4.1 干净 IBI 提取（共用）

与现有 `gated_hrv` 一致：

1. 取 `[t_end - window_s, t_end)` 的 BVP，带通 `bandpass_low_hz`–`bandpass_high_hz`（默认 0.5–3.0 Hz，心搏带）。
2. 峰检：优先 heartpy `process(..., high_precision=True, clean_rr=True)` 的 `peaklist`；失败则局部极大值 + 不应期 0.35 s。
3. 对每个峰间期 \(IBI_i = t_{i+1}-t_i\)：若区间与伪影 `mask` 相交则丢弃。
4. **不插值**。得到 `clean_ibi_s: list[float]` 与并列的 `clean_flags`（用于 RMSSD 邻接约束）。

生理合理范围门（默认，可配）：

| 检查 | 默认 | 动作 |
|------|------|------|
| IBI ∉ [0.33, 2.0] s（约 30–180 bpm） | 丢弃该 IBI | 计入拒绝，不进入 clean |
| 相邻 IBI 相对变化 > 20%（可选） | 标记为可疑 | 默认**不**启用强滤波，避免与 heartpy `clean_rr` 双重苛刻；配置 `ibi_rel_jump_reject` |

### 4.2 pNN50

\[
\mathrm{pNN50} = \frac{\#\{\,|IBI_{k+1}-IBI_k| > 50\,\mathrm{ms}\,\}}{\#\{\text{相邻且双干净的 IBI 对}\}}
\]

- 只在**时间上原本相邻**且两侧 IBI 均干净的对上计算（与 RMSSD 同一邻接定义）。
- 分母 < `pnn50_min_pairs`（默认 15）时输出 `None`。
- 单位：比例 \[0, 1\]（面板可显示为百分比）。**不**输出 0–100 整数，以免与覆盖率混淆。

### 4.3 LF/HF（保持并暴露）

现有 `_lf_hf`：

1. 对干净 IBI（秒）做累积时间戳 → CubicSpline → 4 Hz 重采样。
2. Welch：LF ∈ [0.04, 0.15) Hz，HF ∈ [0.15, 0.4) Hz，返回 LF/HF。
3. 仅当 `coverage >= hrv_lfhf_min_coverage` 且 `n_clean_ibi >= hrv_min_ibi`。

本文变更：**不改公式**；在 `WindowFeatureEngine` 写入 `lf_hf`；UI 标注「实验性」。

### 4.4 呼吸率：三条路径

生理频带默认 **0.1–0.5 Hz**（6–30 次/分）。低于 0.1 Hz 易与慢漂移混淆；高于 0.5 Hz 在成人静息少见且易与残留运动混叠。配置允许放宽到 `rr_band_hz=(0.08, 0.6)` 做消融。

#### 路径 A — RSA Welch（默认主路径）`rsa_welch`

1. 输入：干净 IBI（秒）序列及其累积时间。
2. 若 `n_clean_ibi < rr_min_ibi` 或 `coverage < rr_min_coverage` → `None`。
3. CubicSpline 重采样到 `rr_resample_hz`（默认 4 Hz），与 LF/HF 一致。
4. （可选）对重采样序列再做一次 0.1–0.5 Hz 带通，抑制残余极低频。
5. Welch PSD，在带内取峰值频率 \(f^*\)；
6. \(\mathrm{breathing\_rate\_bpm} = 60 \cdot f^*\)。
7. 质量启发式（失败则 `None` 并记 reason）：
   - 带内峰值功率 / 带总功率 < `rr_min_peak_frac`（默认 0.25）→ `weak_spectral_peak`
   - 带内功率过平（峰值不突出）→ 同上
   - 结果 Outside `[rr_min_bpm, rr_max_bpm]`（默认 6–30）→ `out_of_band`

#### 路径 B — heartpy `breathingrate`

1. 在**未掩蔽占优**的窗口上，对带通 BVP 调 `hp.process`；读取 `measures['breathingrate']`。
2. heartpy 的 breathingrate 单位为 **Hz**（实现时核对当前依赖版本；写入 bpm 前乘 60）。
3. 仅当覆盖率 ≥ `rr_min_coverage`；掩蔽样本策略：
   - **推荐**：覆盖率够高时对短间隙插值后再跑 heartpy（仅用于呼吸估计，**不**把插值 IBI 写回 HRV 时域）；或
   - 仅在 `coverage == 1` 时启用（更严）。
4. 作为与路径 A 的对照；配置 `rr_method="heartpy"` 或 `rr_method="auto"` 时在 A 失败后回退。

#### 路径 C — BVP 低频谱（实验性）`bvp_welch`

1. 对 BVP **不做** 0.5–3 Hz 心搏带通，改为 0.1–0.5 Hz 带通（或先低通再去除心搏谐波）。
2. 掩蔽样本：短间隙可三次样条插值（同 gated HR 的 `interp_max_gap_s`）；长间隙则 Lomb-Scargle 或直接放弃。
3. Welch 取峰 → bpm。
4. 桌面 rPPG 上该路径常被头动污染，**默认关闭**；仅用于消融与研究开关 `--rr-bvp-spectrum`。

#### 路径选择策略（`rr_method`）

| 值 | 行为 |
|----|------|
| `rsa_welch` | 只用路径 A（默认） |
| `heartpy` | 只用路径 B |
| `bvp_welch` | 只用路径 C |
| `auto` | A → 若 `weak_spectral_peak` 则试 B；仍失败则 `None`（不自动用 C，除非显式允许） |

多路径同时算出时，可在调试 JSON 中保留 `breathing_rate_alt`，但窗口一等特征只保留一个主值，避免基线维度爆炸。

### 4.5 与 `bp/features.py` 的对齐

| 列名（bp） | 融合窗口键 | 门控后填充策略 |
|------------|------------|----------------|
| `breathingrate` | `breathing_rate` | `gated_respiration(...).breathing_rate_bpm`；注意 bp 历史列名无下划线 |
| `pnn50` | `pnn50` | `GatedHRV.pnn50` |
| `lf_hf` | `lf_hf` | 已部分对齐；统一键名 `lf_hf`（heartpy 字典侧仍接受 `LF/HF`） |
| `rmssd` / `sdnn` | 同名 | 保持 |

`FEATURE_NAMES` 不必改名，以免打断已训练的 BP 个人模型；融合层使用更清晰的 `breathing_rate`。

---

## 5. 配置

### 5.1 推荐：`PhysioFeaturesConfig`

挂在 `FusionConfig.physio: PhysioFeaturesConfig`。与 `GatingConfig` 中已有的 `hrv_*` 字段**职责划分**：

- `GatingConfig`：掩蔽规则、HR/HRV **共享**门槛（`hrv_min_ibi`、`hrv_lfhf_min_coverage`、带通、fps）
- `PhysioFeaturesConfig`：呼吸率专用、pNN50 专用、UI/方法开关
- `WindowsConfig`：窗口长度与 `step_s`、`min_feature_coverage`（通用）

```text
PhysioFeaturesConfig
  # 总开关
  enable_respiration: bool = True
  enable_pnn50: bool = True
  enable_lf_hf_feature: bool = True   # 写入 WindowFeatures；计算仍可在 gated_hrv 内

  # 呼吸率
  rr_method: "rsa_welch" | "heartpy" | "bvp_welch" | "auto" = "rsa_welch"
  rr_window_s: float = 60.0           # 可设 120；Engine 取 max(w60, rr_window_s) 切片
  rr_band_hz: (0.1, 0.5)
  rr_min_bpm: float = 6.0
  rr_max_bpm: float = 30.0
  rr_resample_hz: float = 4.0
  rr_min_coverage: float = 0.85
  rr_min_ibi: int = 40
  rr_min_peak_frac: float = 0.25
  rr_max_speech_ratio: float = 0.25   # 窗口内说话占比超此值 → 拒绝
  rr_max_motion_ratio: float = 0.30   # 头动/平移伪影占比超此值 → 拒绝
  rr_allow_bvp_fallback: bool = False

  # pNN50
  pnn50_threshold_ms: float = 50.0
  pnn50_min_pairs: int = 15

  # 与 GatingConfig 对齐的只读默认（实现时可直接读 gating，不必复制）
  # hrv_lfhf_min_coverage、hrv_min_ibi
```

若希望减少配置对象数量，允许把上述字段**扁平并入** `WindowsConfig`，但文档与代码注释须标明「生理特征」分组，避免与 yawn/nod 阈值混杂。**禁止**把呼吸门槛塞进 `FatigueConfig` / `LoadConfig`。

### 5.2 与现有默认的兼容

| 现有 | 本文 |
|------|------|
| w60 只出 rmssd/sdnn | 默认额外出 pnn50/lf_hf/breathing_rate；可用开关关闭 |
| `hrv_lfhf_min_coverage=0.85` | 呼吸率默认同值 |
| HR stale 回填 | 呼吸率 / LF/HF / pNN50 **不** stale |
| heartpy 可选失败回退峰检 | 保持 |

---

## 6. 质量门与失败模式

### 6.1 失败原因标签（`reasons`）

| 标签 | 条件（默认） | 影响 |
|------|--------------|------|
| `low_coverage` | coverage < `rr_min_coverage`（或 LF/HF 门槛） | RR、LF/HF → None；时域仍可按较低门槛尝试 |
| `insufficient_ibi` | n_clean_ibi < 阈值 | 全部 HRV/RR → None |
| `insufficient_pairs` | 邻接干净对数 < `pnn50_min_pairs` | 仅 pNN50 → None |
| `speech_ratio` | 窗口内说话掩蔽时长 / 窗长 > `rr_max_speech_ratio` | RR → None；LF/HF 建议同样拒绝；RMSSD 仍可算但状态层降置信度 |
| `motion_ratio` | 头旋+平移等运动类掩蔽占比 > `rr_max_motion_ratio` | RR → None |
| `weak_spectral_peak` | 谱峰不显著 | RR → None |
| `out_of_band` | bpm 越界 | RR → None |
| `sqi_low` | 可选：同窗 `sqi_gated` < 0.3 | RR/LF/HF → None |
| `warmup` | 会话开始后不足一个 `rr_window_s` | 全部 → None |

说话与运动比例由 `artifact_intervals` 的规则名聚合：`speech` 计入 speech；`head_rotation` / `face_translation` / `eye_movement` 计入 motion。眨眼掩蔽不单独拒绝呼吸（已反映在 coverage）。

### 6.2 典型场景预期

| 场景 | 期望 |
|------|------|
| 安静静息、规律呼吸 | RR、RMSSD、pNN50 有值；LF/HF 常有值 |
| 朗读 / 通话 | `speech_ratio` 触发；RR 为 `n/a`；面板提示「说话中」 |
| 频繁转头、姿势调整 | coverage ↓ 或 `motion_ratio`；RR/LF/HF 空 |
| 节拍器 10 次/分引导呼吸 | RR 靠近 10；用于验收 |
| 屏息 20 s | 谱峰变弱或越界 → None，而不是卡在旧值 |
| 剧烈咬牙 / 嚼口香糖 | 可能抬高 MAR 被标 speech，或 BVP 变形；宁空勿错 |

### 6.3 状态层消费约定（为压力打基础）

未来压力 / 紧张指数若使用本特征，必须：

1. 使用个人基线 z 分数，不用原始 bpm / 比值的绝对阈值做跨人判断；
2. `breathing_rate` 或 `lf_hf` 为 `None` 时降低置信度或回退到 HR + RMSSD（与 A4 现逻辑一致）；
3. 高 `speech_ratio` 窗口不参与压力标签训练。

本文不实现该指数，只锁定特征语义，避免日后口径分叉。

---

## 7. UI：`fusion_realtime.py`

### 7.1 面板布局（增量）

在现有 HR / SQI / coverage 块之后、疲劳 / 负荷块之前，增加「Physio w60」小节：

```text
HR (gated): 72.3 bpm
coverage: 0.91
── Physio (w60) ──
RR: 14.2 /min          # 或 n/a (speech)
RMSSD: 42 ms
pNN50: 18%
SDNN: 55 ms
LF/HF: 1.3 (exp.)      # 实验性标记
HRV cov: 0.88  ibi: 52
```

规则：

- 任一值为 `None`：显示 `n/a`，灰色；若有主因，括号内显示缩短标签（`speech` / `low_cov` / `motion`）。
- `LF/HF` 后缀 `(exp.)` 或面板底注「LF/HF experimental」。
- 顶栏已有 `NOT a medical device`；本小节不新增恐吓式文案，但 CLI `--help` 与文档声明非医疗。
- 可选：`--show-physio` 默认 True；`--no-physio` 隐藏以保持旧面板高度。

### 7.2 数据来源

实时循环中 `WindowFeatureEngine.step` 已每 5 s 产出窗口；面板读取最近一次 `WindowFeatures`：

- 不要在 UI 线程再次跑 heartpy；
- 调试时可把 `GatedRespiration.method` / `reasons` 写入底部一行小字或 `rppg_stats` 扩展字段。

### 7.3 存储

`windows.csv` 新增列（均附 `_cov`）：

`breathing_rate`, `pnn50`, `lf_hf`，（可选）`hrv_n_clean_ibi`

`summary.json` 会话汇总建议增加：

```json
{
  "physio": {
    "breathing_rate_median": 14.1,
    "breathing_rate_valid_frac": 0.62,
    "pnn50_median": 0.17,
    "lf_hf_median": 1.2,
    "rr_reject_hist": {"speech_ratio": 0.21, "low_coverage": 0.11, "weak_spectral_peak": 0.06}
  }
}
```

---

## 8. 测试计划（合成 BVP）

### 8.1 合成信号生成器

放在 `tests/fusion/conftest.py` 或 `tests/fusion/synth_bvp.py`：

\[
y(t) = \sin(2\pi f_{hr} t) \cdot \bigl(1 + m \sin(2\pi f_{rr} t)\bigr) + \epsilon
\]

| 参数 | 典型值 | 用途 |
|------|--------|------|
| \(f_{hr}\) | 1.2 Hz（72 bpm） | 心搏 |
| \(f_{rr}\) | 0.25 Hz（15 次/分） | RSA 调制 |
| \(m\) | 0.15–0.3 | 调制深度 |
| \(\epsilon\) | 高斯噪声 σ=0.05 | 稳健性 |
| fps | 30 | 与配置一致 |
| 时长 | ≥ 70 s | 满足 w60 |

另构：**阶跃 IBI 序列**（已知 RR 间隔列表）直接测 `_pnn50` / `_lf_hf` / RSA，绕过峰检。

### 8.2 用例表

| 用例 | 输入 | 期望 |
|------|------|------|
| `test_pnn50_known_ibi` | 手工 IBI 含已知超 50 ms 差 | pNN50 误差 < 1e-6 |
| `test_rmssd_sdnn_regression` | 现有合成 | 与旧值一致（防回归） |
| `test_lf_hf_high_coverage` | 无掩蔽长窗 | `lf_hf` 为有限正值 |
| `test_lf_hf_low_coverage_none` | 30% 样本掩蔽 | `lf_hf is None` |
| `test_rr_rsa_approx` | \(f_{rr}=0.25\) | `breathing_rate` ∈ 13–17 |
| `test_rr_rejects_speech` | 高 speech 掩蔽占比 | `breathing_rate is None`，`speech_ratio` in reasons |
| `test_rr_rejects_low_coverage` | coverage 0.5 | None |
| `test_windows_keys` | Engine.step 合成 Timeline | 键含 `breathing_rate`/`pnn50`/`lf_hf` |
| `test_no_stale_rr` | 前窗有值、后窗掩蔽 | 后窗必须 None |
| `test_heartpy_path_optional` | 同合成，`rr_method=heartpy` | 有值或 skip（若环境无 heartpy） |

不要求真人胸带数据作为 CI 门槛；真人协议见 §12。

---

## 9. API 与版本

### 9.1 特征版本

| 版本串 | 含义 |
|--------|------|
| `fusion_features_v1` | 现有（含 rmssd/sdnn，无 RR/pnn50/lf_hf 窗口键） |
| `fusion_features_v2` | 情绪特征并入后的版本（affect 附录 A） |
| `fusion_features_v3` | **本文**：+ `breathing_rate` + `pnn50` + `lf_hf`（+ 可选元数据键） |

`PersonalBaseline` 的 `feature_version` 升级时：旧基线缺少新键则对新键做「不足样本」处理，不崩溃；文档提示用户积累新基线窗口。

### 9.2 公共 Python API

稳定表面（供脚本与状态模型）：

- `fusion.gated_hr.gated_hrv`
- `fusion.gated_hr.gated_respiration`（新）
- `fusion.windows.WindowFeatureEngine.step`
- `FusionConfig.physio`（新）

内部函数（`_lf_hf`、`_pnn50`、`_rsa_breathing_rate`）以下划线开头，测试可导入，但不保证跨版本稳定。

### 9.3 CLI

```bash
# 默认显示生理块
python scripts/fusion_realtime.py --camera 0 --subject self

# 关闭呼吸估计（仍保留 rmssd/sdnn）
python scripts/fusion_realtime.py --camera 0 --subject self --no-respiration

# 消融
python scripts/fusion_realtime.py --rr-method heartpy
python scripts/fusion_realtime.py --rr-method rsa_welch --rr-window-s 120
```

实现时把 flag 映射到 `PhysioFeaturesConfig`，不要在脚本里散落魔法数。

---

## 10. 隐私、伦理与合规

在融合文档 §19、情绪文档 §13 基础上补充：

| 约定 | 做法 |
|------|------|
| 非医疗 | 文档标题、面板、`README` 片段明确：估计呼吸率与 HRV **不能**用于呼吸疾病、心脏疾病或精神障碍的诊断、监护或急救决策 |
| 措辞 | 使用「估计呼吸率」「HRV 指标」「个人相对变化」；禁止「呼吸异常」「焦虑发作」「自主神经失衡」等断言 |
| LF/HF | 始终标实验性；不解释为临床交感/副交感诊断 |
| 本机 | BVP/IBI/特征不上传 |
| 敏感生理 | HRV/呼吸同属健康相关推断；导出需同意；不得用于监控他人出勤、压力考核 |
| 法规 | 不注册为二类医疗器械；二次开发若宣称医疗用途需自行合规 |
| 删除 | 沿用融合会话删除流程；基线 JSON 中的新特征随 `--forget` / 会话清理一并处理 |

---

## 11. 性能预算

| 步骤 | 预算 | 备注 |
|------|------|------|
| 峰检（heartpy） | 已计入现有 w60 HRV | 呼吸路径必须复用 IBI，禁止二次 process |
| RSA Welch + pNN50 | < 5 ms / 步（60 s @ 30 fps） | 纯 numpy/scipy |
| 窗口总步 | 保持融合文档 < 20 ms 量级 | 若超支，将 heartpy 峰检结果缓存于 Engine 状态 |

---

## 12. 验证协议（真人，非 CI）

| 项目 | 协议 | 通过标准 |
|------|------|----------|
| 呼吸率静息 | 坐姿安静 3 min，手动或胸带计数 | MAE ≤ 2 次/分（有值窗口） |
| 引导呼吸 | 节拍器 10 / 15 / 20 次/分各 2 min | 各段中位 RR 与目标差 ≤ 2 |
| 说话拒绝 | 朗读 3 min | 有效 RR 窗口占比 ≤ 20% |
| pNN50 / RMSSD | 与胸带同窗相关 | Spearman ≥ 0.7（有胸带时） |
| 性能 | 开 physio vs 关 | 帧率下降 ≤ 1 fps |

结果写入附录 C；不作为开源 CI 红线。

---

## 13. 里程碑 R0–R3

| 阶段 | 交付 | 验收 |
|------|------|------|
| **R0 接口与 pNN50 / lf_hf 暴露** | 扩展 `GatedHRV.pnn50`；`WindowFeatureEngine` 写 `pnn50`、`lf_hf`；配置骨架 `PhysioFeaturesConfig`；单测 | 现有 gated HR 测试全过；新键在合成无掩蔽窗上非空；低覆盖率时 `lf_hf is None` |
| **R1 呼吸率 RSA** | `gated_respiration`（`rsa_welch`）；说话/运动/覆盖率拒绝；窗口键 `breathing_rate`；合成 RR 测试 | §8.2 RSA 与拒绝用例通过 |
| **R2 UI 与持久化** | `fusion_realtime` 面板；`windows.csv` / `summary.json`；CLI 开关；`bp/features.py` 对齐填充 | 手工跑实时：安静有 RR，说话变 n/a；CSV 列存在 |
| **R3 对照与硬化** | heartpy / auto 消融；可选 `eval_respiration.py`；真人引导呼吸小样本；性能缓存峰检 | §12 引导呼吸达标或记录偏差；附录 C 首填；决定默认 `rr_method` 是否保持 `rsa_welch` |

顺序理由：R0 把已算未暴露的量先变成一等特征，风险最低；R1 才引入新频谱逻辑；R2 依赖 R1 才有可展示值；R3 用数据锁定默认，避免过早优化 heartpy 路径。

**明确不在 R0–R3**：完整「压力分数」状态机、医疗声明、麦克风呼吸、跨人常模。

---

## 14. 风险与决策

### 14.1 风险

| 风险 | 影响 | 缓解 |
|------|------|------|
| 说话被漏检 | 假呼吸率 | MAR 规则 + coverage；状态层降权；验收朗读段 |
| 60 s 频谱分辨率粗 | RR 偏差、LF/HF 不稳 | 可选 120 s；弱峰拒绝；LF/HF 标实验性 |
| heartpy 版本差异 | breathingrate 单位/空值行为变化 | 主路径自研 RSA；heartpy 仅对照；测版本钉扎 |
| 与情绪/A4 重复解释 | 用户看到 RR↓ 又被标「低落」 | UI 分区；压力模型另文；共享 None 时降置信度 |
| 基线版本分裂 | 旧 baseline 缺键 | feature_version=v3；缺键跳过 |
| 被当作医疗监护 | 伦理法律风险 | §10 措辞与面板声明 |
| 双重 heartpy 拖垮实时 | 掉帧 | IBI 复用 + 缓存 |

### 14.2 已定决策

| 问题 | 决定 | 理由 |
|------|------|------|
| 呼吸主路径 | RSA Welch on clean IBI | 与门控「不插值」一致；不依赖 heartpy 呼吸实现细节 |
| HRV 时域 | 只剔除不插值 | 延续 §6.5 |
| 呼吸失败 | 输出 None，不 stale | 避免陈旧 RR 误导压力判断 |
| LF/HF | 暴露但标实验性 | 已有实现；解释脆弱 |
| 配置 | 独立 `PhysioFeaturesConfig`（可扁平进 Windows） | 与 yawn 等窗口启发式分离 |
| 压力模型 | 本文件不做 | 先把特征做对 |
| 新依赖 | 不新增 | heartpy/scipy 已在环境中 |

### 14.3 待定

1. 默认 `rr_window_s` 用 60 还是 120（R3 数据决定）
2. `auto` 是否纳入默认，或仅调试
3. 是否在 A4 `load_z` 第二阶段正式纳入 `breathing_rate` z 分数及权重
4. pNN50 面板默认显示百分数还是比例

---

## 15. 实现检查清单（编码代理）

按顺序执行；每步可单独 PR。设计已定，**本清单之外勿发挥**（尤其不要实现压力诊断分数）。

### R0

- [ ] 在 `fusion/config.py` 增加 `PhysioFeaturesConfig`，并挂到 `FusionConfig.physio`
- [ ] 扩展 `GatedHRV`：字段 `pnn50: float | None`；更新所有构造点为关键字参数
- [ ] 实现 `_pnn50(clean_flags, ibi_s, threshold_ms, min_pairs) -> float | None`
- [ ] `gated_hrv` 返回 pNN50；保持 rmssd/sdnn/lf_hf 行为不变
- [ ] `WindowFeatureEngine` w60：写入 `pnn50`、`lf_hf`（用 `_fv` / 既有 coverage 逻辑；lf_hf 尊重函数内已有门槛）
- [ ] 更新 `tests/fusion/test_gated_hr.py`、`test_windows.py`
- [ ] 确认旧测试通过

### R1

- [ ] 实现 `GatedRespiration` + `gated_respiration`（默认 `rsa_welch`）
- [ ] 从 `gated_hrv` 抽出可复用的干净 IBI 获取（避免双峰检）；Engine 内先 hrv 后 respiration 传 `clean_ibi_s`
- [ ] 实现 speech/motion 比例拒绝（读 mask 规则或 `artifact_intervals` 报告）
- [ ] `WindowFeatureEngine` 写 `breathing_rate`
- [ ] 新增 `tests/fusion/test_respiration.py`（§8.2）
- [ ] 弱峰 / 越界 / 低覆盖率用例

### R2

- [ ] `fusion_realtime._draw_panel` 增加 Physio 行与 `n/a` 原因
- [ ] CLI：`--no-respiration`、`--rr-method`、可选 `--rr-window-s`
- [ ] `windows.csv` / `summary.json` 字段
- [ ] `bp/features.py` 门控分支填充 `pnn50` 与 `breathingrate`
- [ ] 手动烟雾：安静 vs 朗读

### R3

- [ ] `rr_method=heartpy` 与 `auto` 路径 + 测试（可 pytest.importorskip）
- [ ] 峰检结果在 Engine 步内缓存
- [ ] （可选）`scripts/eval_respiration.py` 读节拍器标注
- [ ] 附录 C 记录小样本结果；若 60 s 偏差大，提案改默认 120 s（先改文档再改默认值）

### 全局约束（每步自检）

- [ ] 无医疗措辞写入 UI 字符串
- [ ] 呼吸率无 stale
- [ ] 不新增 pip 依赖
- [ ] 不实现压力总分 / 焦虑标签
- [ ] 中文用户可见文案若新增，与英文面板现有风格一致（当前面板为英文短标签，保持英文即可，与 `NOT a medical device` 一致）

---

## 附录 A. 特征字典（并入 `fusion_features_v3`）

| 特征 | 窗口 | 来源 | 单位 | 用于 |
|------|------|------|------|------|
| `breathing_rate` | w60（或 `rr_window_s`） | §4.4 | 次/分 | 未来压力、唤醒辅助、面板 |
| `pnn50` | w60 | §4.2 | [0, 1] | A4/唤醒辅助、面板 |
| `lf_hf` | w60 | §4.3 | 无量纲比 | 实验性；面板 |
| `rmssd` / `sdnn` | w60 | 已有 §6.5 | ms | A2/A4/唤醒 |
| `hrv_n_clean_ibi` | w60 | §4.1 | 计数 | 质量、调试（可选） |
| `hrv_coverage` | w60 | §4.1 | [0, 1] | 质量（可选；或文档标明复用 `gated_coverage` 的 w60 语义） |

每个特征在 CSV 中附 `<name>_cov`。当值为 `None` 时 cov 仍写实际覆盖率，便于事后分析「因门槛拒绝」vs「无数据」。

## 附录 B. 术语

| 术语 | 含义 |
|------|------|
| RSA | 呼吸性窦性心律不齐：吸气时心率加快、呼气时减慢，使 IBI 呈呼吸频段调制 |
| IBI / RR 间期 | 相邻心搏峰间隔（本文 IBI 用秒；展示 RMSSD 等用毫秒） |
| pNN50 | 相邻 IBI 差绝对值 > 50 ms 的比例 |
| RMSSD | 相邻 IBI 差的均方根，短时副交感相关 |
| SDNN | IBI 标准差 |
| LF / HF | HRV 频域低/高频带功率；LF/HF 为其比值 |
| Welch | 分段平均周期图法，用于功率谱估计 |
| 覆盖率 coverage | 窗口内未被伪影掩蔽的样本比例 |
| 次/分 | 呼吸率单位；等于 Hz × 60 |

## 附录 C. 实测结果

（R3 验收后填写：引导呼吸 MAE、说话拒绝率、性能、默认方法决策）

## 附录 D. 变更记录

| 版本 | 变更 |
|------|------|
| v0.1 | 初稿：把门控呼吸率与 pNN50/LF/HF 提升为融合窗口一等特征；RSA/heartpy/BVP 三路径；PhysioFeaturesConfig；说话/运动失败模式；fusion_realtime 展示；合成测试；R0–R3 里程碑；伦理非医疗约束；编码代理检查清单 |
